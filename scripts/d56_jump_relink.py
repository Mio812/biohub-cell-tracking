#!/usr/bin/env python
"""D56 / J: jump-aware relink as a post-layer on the stack's final graph.

Per frame transition t -> t+1 of a film (positions only, like E):
  1. global shift = the mode of the displacement vectors between every node at t
     and every node at t+1 within R um (3D histogram, 1 um bins, refined by the
     mean of the vectors inside the winning bin's neighbourhood);
  2. support = fraction of nodes at t whose nearest node at t+1 AFTER subtracting
     the shift is within `gate` um;
  3. if |shift| > `min_shift` and support > `min_support`, the transition is a
     jump: match nodes at t to nodes at t+1 by shift-compensated MUTUAL nearest
     neighbour within `gate`; for every matched pair (a, m): drop a's outgoing
     edges and m's incoming edge, add a -> m.  Unmatched nodes keep their edges
     unless their target was claimed.
Scored with the official metric before/after, per embryo, per film.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def estimate_shift(pa: np.ndarray, pb: np.ndarray, R: float = 25.0, bin_um: float = 1.0):
    """Mode of displacement vectors a->b within R (um). Returns (shift, n_votes_in_mode, n_a)."""
    if len(pa) < 5 or len(pb) < 5:
        return np.zeros(3), 0, len(pa)
    tb = cKDTree(pb)
    vecs = []
    for i, p in enumerate(pa):
        for j in tb.query_ball_point(p, R):
            vecs.append(pb[j] - p)
    if not vecs:
        return np.zeros(3), 0, len(pa)
    v = np.asarray(vecs)
    q = np.floor(v / bin_um).astype(np.int64)
    keys, counts = np.unique(q, axis=0, return_counts=True)
    k = keys[np.argmax(counts)]
    # refine: mean of the vectors within the winning bin +- 1 bin
    inside = np.all(np.abs(q - k) <= 1, axis=1)
    shift = v[inside].mean(0)
    return shift, int(counts.max()), len(pa)


def relink_film(tzyx: np.ndarray, e: np.ndarray, min_shift: float, min_support: float, gate: float, R: float,
                log: list | None = None, ds: str = "") -> np.ndarray:
    n = len(tzyx)
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    edges = {(int(s), int(d)) for s, d in e}
    out_of = defaultdict(set); in_of = {}
    for s, d in edges:
        out_of[s].add(d); in_of[d] = s
    for t in sorted(by_t):
        A = by_t[t]; B = by_t.get(t + 1, [])
        if len(A) < 5 or len(B) < 5:
            continue
        pa, pb = pos[A], pos[B]
        shift, votes, _ = estimate_shift(pa, pb, R)
        mag = float(np.linalg.norm(shift))
        if mag <= min_shift:
            continue
        tb = cKDTree(pb); ta = cKDTree(pa + shift)
        d_ab, j_ab = tb.query(pa + shift)                 # nearest b for each shifted a
        d_ba, i_ba = ta.query(pb)                         # nearest shifted a for each b
        support = float((d_ab <= gate).mean())
        if support <= min_support:
            if log is not None: log.append(dict(dataset=ds, t=t, shift=mag, support=support, applied=0, changed=0))
            continue
        changed = 0
        for ia, (dist, jb) in enumerate(zip(d_ab, j_ab)):
            if dist > gate or i_ba[jb] != ia:            # mutual nearest after compensation
                continue
            a, m = A[ia], B[jb]
            if m in out_of[a]:
                continue                                 # the stack already has it
            # drop a's outgoing edges and m's incoming edge, add a->m
            for d in list(out_of[a]):
                edges.discard((a, d)); in_of.pop(d, None)
            out_of[a] = set()
            if m in in_of:
                s0 = in_of[m]; edges.discard((s0, m)); out_of[s0].discard(m)
            edges.add((a, m)); out_of[a].add(m); in_of[m] = a; changed += 1
        if log is not None: log.append(dict(dataset=ds, t=t, shift=mag, support=support, applied=1, changed=changed,
                                            sz=float(shift[0]), sy=float(shift[1]), sx=float(shift[2])))
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--gt-dir", default=str(ROOT / "data/train"))
    ap.add_argument("--min-shift", type=float, default=4.0)
    ap.add_argument("--min-support", type=float, default=0.5)
    ap.add_argument("--gate", type=float, default=3.5)
    ap.add_argument("--R", type=float, default=25.0)
    ap.add_argument("--out", default=str(ROOT / "work/d56_jump_relink.csv"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    sub = pd.read_csv(args.submission); gt = Path(args.gt_dir)
    stems = sorted(sub.dataset.unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    base_rows, new_rows, logs = [], [], []
    for ds in stems:
        tzyx, e = film_graph(sub, ds)
        b = score(tzyx, e, gt / f"{ds}.geff"); b["dataset"] = ds; base_rows.append(b)
        e2 = relink_film(tzyx, e, args.min_shift, args.min_support, args.gate, args.R, logs, ds)
        r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; r["n_edges_before"] = len(e); r["n_edges_after"] = len(e2); new_rows.append(r)
    lg = pd.DataFrame(logs); lg.to_csv(Path(args.out).with_name(Path(args.out).stem + "_log.csv"), index=False)
    ap_ = lg[lg.applied == 1] if len(lg) else lg
    print(f"transitions with |shift| > {args.min_shift}: {len(lg)}; applied (support > {args.min_support}): {len(ap_)} in {ap_.dataset.nunique() if len(ap_) else 0} films; edges changed: {int(ap_.changed.sum()) if len(ap_) else 0}")
    for emb in ("44b6", "6bba", "all"):
        sb = [r for r in base_rows if emb == "all" or r["dataset"].startswith(emb)]; sn = [r for r in new_rows if emb == "all" or r["dataset"].startswith(emb)]
        B, N = summarise(sb), summarise(sn)
        tp = sum(r["edge_tp"] for r in sn) - sum(r["edge_tp"] for r in sb); fp = sum(r["edge_fp"] for r in sn) - sum(r["edge_fp"] for r in sb)
        dtp = sum(r["division_tp"] for r in sn) - sum(r["division_tp"] for r in sb); dfp = sum(r["division_fp"] for r in sn) - sum(r["division_fp"] for r in sb)
        print(f"  {emb:4s} films={len(sb):3d}: score {B['score']:.4f} -> {N['score']:.4f} ({N['score']-B['score']:+.4f})  adjJ {N['adj_edge_jaccard']-B['adj_edge_jaccard']:+.4f}  "
              f"divJ {N['division_jaccard']-B['division_jaccard']:+.4f}  edgeTP {tp:+d} edgeFP {fp:+d}  divTP {dtp:+d} divFP {dfp:+d}")
    per = pd.DataFrame({"dataset": [r["dataset"] for r in base_rows], "before": [r["adj_edge_jaccard"] for r in base_rows], "after": [r["adj_edge_jaccard"] for r in new_rows]})
    per["delta"] = per.after - per.before
    print(f"per-film adjJ delta: worse by >0.005 in {int((per.delta < -0.005).sum())} films, better by >0.005 in {int((per.delta > 0.005).sum())}; min {per.delta.min():+.4f} max {per.delta.max():+.4f}")
    print(per.sort_values("delta").head(5).round(4).to_string()); print(per.sort_values("delta").tail(5).round(4).to_string())
    pd.DataFrame(new_rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
