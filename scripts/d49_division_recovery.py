#!/usr/bin/env python
"""D49: division recovery as a post-layer on the stack's final graph, measured
cross-embryo with the official metric.

The stack's own safe-division rule (add_safe_divisions_postlink) proposes a
second daughter for a single-child parent from the ORPHANS of the next frame
(nodes with no predecessor), under geometry gates tuned on the public board,
a DeepCenter veto on the orphan's point, a symmetry gate and caps. D48 shows
which gate rejects the TRUE pairs. This script re-runs the same candidate
generation on the FINAL submission graph -- what a wrapper would see -- under
a small set of pre-specified gate configurations, adds the edges, and scores
each film with the official metric before and after. Nothing is fitted per
film; a configuration is chosen on one embryo's films and reported on the
other's (both directions), and every configuration's adjJ delta is shown next
to its divJ delta because an added edge lives in the edge term too.

The DeepCenter veto is ported from the notebook (max of the sigmoid heatmap
in a z±1, pooled-xy±2 window at the orphan's point; TTA over flips, and rot90
when the pooled frame is square). Use the PUBLIC checkpoint (44b6-only) to
keep 6bba out-of-sample for the veto, or ours (all 199) to reproduce what the
shipped stack would do.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from biohub.data import SCALE, SCALE_ARR, open_volume, read_frame, estimated_n_nodes  # noqa: E402
from biohub.deepcenter import get_deepcenter, pool_frame_xy, normalize_dynamic_range  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from tracking_cellmot.metrics import evaluate as _evaluate, per_sample_metrics, summarise  # noqa: E402


@dataclass(frozen=True)
class Gate:
    name: str
    parent_max: float = 9.0          # parent -> orphan, um
    existing_child_max: float = 10.0  # parent -> its linked child, um
    sister_min: float = 0.0           # orphan <-> linked child, um
    sister_max: float = 14.0
    sym_tau: float | None = 0.6       # |child_dist - parent_dist| / mean <= tau; None = off
    diverge_um: float | None = 2.25   # grandchildren must be this much further apart than the sisters; None = off
    mutual_nn: bool = True            # orphan must be the linked child's nearest orphan
    veto_thr: float | None = 0.25     # DeepCenter max-in-window >= thr; None = off
    frame_frac_cap: float = 0.0076    # at most this fraction of single-child parents per frame
    global_frac_cap: float = 0.00375  # at most this fraction of edges per film


STACK = Gate("stack")   # the shipped rule, replayed on the final graph (should add ~nothing: it already ran)


class Veto:
    """DeepCenter heatmap scores at points, with the notebook's TTA and window."""

    def __init__(self, weights: str, zarr_dir: Path, device: str = "cuda", tta: bool = True):
        self.dc = get_deepcenter(weights, device)
        self.zarr_dir = zarr_dir
        self.device = device
        self.tta = tta
        self._vol: dict[str, object] = {}
        self._heat: dict[tuple[str, int], np.ndarray] = {}

    @torch.no_grad()
    def heatmap(self, ds: str, t: int) -> np.ndarray:
        key = (ds, t)
        if key in self._heat:
            return self._heat[key]
        if ds not in self._vol:
            self._vol[ds] = open_volume(self.zarr_dir / f"{ds}.zarr")
        frame = read_frame(self._vol[ds], t)
        img = normalize_dynamic_range(pool_frame_xy(frame, self.dc.pool), self.dc.cfg)
        x = torch.from_numpy(img[None, None]).to(self.device)
        model = self.dc.model
        logits = model(x)
        if self.tta:
            acc = logits.clone(); nv = 1
            for dims in [(-1,), (-2,), (-2, -1)]:
                acc = acc + model(x.flip(dims)).flip(dims); nv += 1
            if x.shape[-1] == x.shape[-2]:
                for k in (1, 3):
                    acc = acc + torch.rot90(model(torch.rot90(x, k, dims=(-2, -1))), -k, dims=(-2, -1)); nv += 1
                acc = acc + model(x.transpose(-1, -2)).transpose(-1, -2); nv += 1
                at = torch.rot90(x, 1, dims=(-2, -1)).transpose(-1, -2)
                acc = acc + torch.rot90(model(at).transpose(-1, -2), -1, dims=(-2, -1)); nv += 1
            logits = acc / nv
        h = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
        if len(self._heat) > 256:
            self._heat.pop(next(iter(self._heat)))
        self._heat[key] = h
        return h

    def score(self, ds: str, t: int, zyx: np.ndarray, win_z: int = 1, win_yx: int = 2) -> float:
        h = self.heatmap(ds, t)
        p = self.dc.pool
        z = int(round(float(zyx[0]))); y = int(round(float(zyx[1]) / p)); x = int(round(float(zyx[2]) / p))
        z0, z1 = max(0, z - win_z), min(h.shape[0], z + win_z + 1)
        y0, y1 = max(0, y - win_yx), min(h.shape[1], y + win_yx + 1)
        x0, x1 = max(0, x - win_yx), min(h.shape[2], x + win_yx + 1)
        patch = h[z0:z1, y0:y1, x0:x1]
        return float(patch.max()) if patch.size else float("nan")


def film_graph(sub: pd.DataFrame, ds: str):
    g = sub[sub.dataset == ds]
    nodes = g[g.row_type == "node"]
    edges = g[g.row_type == "edge"]
    nid = nodes.node_id.astype(int).to_numpy()
    tzyx = nodes[["t", "z", "y", "x"]].to_numpy(float)
    order = {int(i): k for k, i in enumerate(nid)}
    e = np.array([[order[int(s)], order[int(d)]] for s, d in zip(edges.source_id, edges.target_id)
                  if int(s) in order and int(d) in order], dtype=np.int64).reshape(-1, 2)
    return tzyx, e


def propose(ds: str, tzyx: np.ndarray, e: np.ndarray, gate: Gate, veto: Veto | None, log: list[dict] | None = None) -> np.ndarray:
    """Return the edges to add (index pairs into tzyx) under `gate`."""
    n = len(tzyx)
    outdeg = np.bincount(e[:, 0], minlength=n) if len(e) else np.zeros(n, int)
    indeg = np.bincount(e[:, 1], minlength=n) if len(e) else np.zeros(n, int)
    child_of = {}
    for s, d in e:
        if outdeg[s] == 1:
            child_of[int(s)] = int(d)
    succ_of = defaultdict(list)
    for s, d in e:
        succ_of[int(s)].append(int(d))
    t_all = tzyx[:, 0].astype(int)
    pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all):
        by_t[int(t)].append(i)
    added: list[tuple[int, int]] = []
    global_cap = max(1, int(round(max(1, len(e)) * gate.global_frac_cap)))
    used_t: set[int] = set(); used_s: set[int] = set()
    for t in sorted(by_t):
        nxt = by_t.get(t + 1, [])
        if not nxt:
            continue
        sources = [i for i in by_t[t] if outdeg[i] == 1 and t_all[child_of[i]] == t + 1
                   and np.linalg.norm(pos[i] - pos[child_of[i]]) <= gate.existing_child_max]
        orphans = [j for j in nxt if indeg[j] == 0 and j not in used_t]
        if not sources or not orphans:
            continue
        otree = cKDTree(pos[orphans])
        frame_cap = max(1, int(round(len(sources) * gate.frame_frac_cap)))
        props = []
        for i in sources:
            c = child_of[i]
            child_dist = float(np.linalg.norm(pos[i] - pos[c]))
            nn_j = orphans[int(otree.query(pos[c])[1])] if gate.mutual_nn else None
            for k in otree.query_ball_point(pos[i], gate.parent_max):
                j = orphans[k]
                parent_dist = float(np.linalg.norm(pos[i] - pos[j]))
                sister = float(np.linalg.norm(pos[c] - pos[j]))
                if sister > gate.sister_max or sister < gate.sister_min:
                    continue
                if gate.mutual_nn and j != nn_j:
                    continue
                if gate.diverge_um is not None:
                    s1, s2 = succ_of.get(c, []), succ_of.get(j, [])
                    if len(s1) != 1 or len(s2) != 1 or t_all[s1[0]] != t + 2 or t_all[s2[0]] != t + 2:
                        continue
                    gd = float(np.linalg.norm(pos[s1[0]] - pos[s2[0]]))
                    if gd - sister < gate.diverge_um:
                        continue
                if gate.sym_tau is not None:
                    denom = max((child_dist + parent_dist) / 2.0, 1e-6)
                    if abs(child_dist - parent_dist) / denom > gate.sym_tau:
                        continue
                vs = float("nan")
                if gate.veto_thr is not None and veto is not None:
                    vs = veto.score(ds, t + 1, tzyx[j, 1:])
                    if not (vs >= gate.veto_thr):
                        continue
                props.append((parent_dist + 0.15 * sister, i, j, parent_dist, sister, child_dist, vs))
        props.sort()
        n_frame = 0
        for _, i, j, pd_, sd, cd, vs in props:
            if len(added) >= global_cap or n_frame >= frame_cap:
                break
            if j in used_t or i in used_s:
                continue
            added.append((i, j)); used_t.add(j); used_s.add(i); n_frame += 1
            if log is not None:
                log.append(dict(dataset=ds, t=t, src=i, dst=j, parent_dist=round(pd_, 2), sister=round(sd, 2),
                                child_dist=round(cd, 2), veto=round(vs, 3) if vs == vs else None))
    return np.array(added, dtype=np.int64).reshape(-1, 2)


def score(tzyx, e, geff) -> dict:
    er = _evaluate(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), scale=SCALE, max_distance=7.0)
    return per_sample_metrics(er, estimated_n_nodes(geff), 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--gt-dir", default=str(ROOT / "data/train"))
    ap.add_argument("--weights", default=str(ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt"),
                    help="DeepCenter checkpoint for the veto (default: the PUBLIC 44b6-only model)")
    ap.add_argument("--gates", default="stack", help="comma-separated gate names from GATES, or 'all'")
    ap.add_argument("--out", default=str(ROOT / "work/d49_division_recovery.csv"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    sub = pd.read_csv(args.submission)
    stems = sorted(sub.dataset.astype(str).unique())
    if args.only:
        stems = [s for s in stems if s in set(args.only.split(","))]
    gt_dir = Path(args.gt_dir)
    veto = Veto(args.weights, gt_dir) if torch.cuda.is_available() else None
    names = list(GATES) if args.gates == "all" else args.gates.split(",")
    gates = [GATES[n] for n in names]

    base_rows, rows, logs = [], [], []
    # film-major so the veto's heatmap cache serves every gate of a film
    for ds in stems:
        geff = gt_dir / f"{ds}.geff"
        if not geff.exists():
            continue
        tzyx, e = film_graph(sub, ds)
        b = score(tzyx, e, geff); b["dataset"] = ds; base_rows.append(b)
        for gate in gates:
            log = []
            add = propose(ds, tzyx, e, gate, veto, log)
            for r in log:
                r["gate"] = gate.name
            logs.extend(log)
            e2 = np.vstack([e, add]) if len(add) else e
            r = score(tzyx, e2, geff); r["dataset"] = ds; r["gate"] = gate.name; r["added"] = len(add)
            rows.append(r)
        if veto is not None:
            veto._heat.clear(); veto._vol.pop(ds, None)
    print(f"base: {len(base_rows)} films", {k: round(v, 4) for k, v in summarise(base_rows).items() if k in ("score", "adj_edge_jaccard", "division_jaccard")})
    for gate in gates:
        grows = [r for r in rows if r["gate"] == gate.name]
        for emb in ("44b6", "6bba", "all"):
            sel = [r for r in grows if emb == "all" or r["dataset"].startswith(emb)]
            bsel = [r for r in base_rows if emb == "all" or r["dataset"].startswith(emb)]
            s, b = summarise(sel), summarise(bsel)
            tp = sum(r["division_tp"] for r in sel) - sum(r["division_tp"] for r in bsel)
            fp = sum(r["division_fp"] for r in sel) - sum(r["division_fp"] for r in bsel)
            print(f"  {gate.name:14s} {emb:4s} films={len(sel):3d} added={sum(r['added'] for r in sel):5d}  "
                  f"dScore={s['score']-b['score']:+.4f} dAdjJ={s['adj_edge_jaccard']-b['adj_edge_jaccard']:+.4f} "
                  f"dDivJ={s['division_jaccard']-b['division_jaccard']:+.4f}  divTP{tp:+d} divFP{fp:+d}")
    out = Path(args.out)
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(base_rows).to_csv(out.with_name(out.stem + "_base.csv"), index=False)
    pd.DataFrame(logs).to_csv(out.with_name(out.stem + "_added.csv"), index=False)
    print("wrote", out)


GATES: dict[str, Gate] = {
    "stack": STACK,
    # one gate off at a time, everything else as shipped
    "nosym": replace(STACK, name="nosym", sym_tau=None),
    "nodiv": replace(STACK, name="nodiv", diverge_um=None),
    "nonn": replace(STACK, name="nonn", mutual_nn=False),
    "noveto": replace(STACK, name="noveto", veto_thr=None),
    "nocap": replace(STACK, name="nocap", frame_frac_cap=1.0, global_frac_cap=1.0),
    # the geometry-only proposal with the veto as the only learned gate
    "geo+veto": replace(STACK, name="geo+veto", sym_tau=None, diverge_um=None, frame_frac_cap=1.0, global_frac_cap=1.0),
    "geo+veto+nn": replace(STACK, name="geo+veto+nn", sym_tau=None, diverge_um=None, frame_frac_cap=1.0, global_frac_cap=1.0, mutual_nn=True),
    "geo+veto+sis7": replace(STACK, name="geo+veto+sis7", sym_tau=None, diverge_um=None, frame_frac_cap=1.0, global_frac_cap=1.0, sister_min=7.0),
    "geo-only": replace(STACK, name="geo-only", sym_tau=None, diverge_um=None, veto_thr=None, frame_frac_cap=1.0, global_frac_cap=1.0),
}


if __name__ == "__main__":
    main()
