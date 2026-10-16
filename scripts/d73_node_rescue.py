#!/usr/bin/env python
"""D73: node rescue at the stack's track ends -- a second detector fills the holes the stack left.

The metric makes this cheap: an edge whose endpoint is not matched to GT is unlabelled (never an
FP), and an added node costs only 0.1 x its share of N_est in the count factor; a rescued TRUE node
returns its GT edges as TP (about 2 per node). Break-even precision ~15%.

Phase 1 (GPU): for every interior track end a (no successor, t < T-1) look at t+1: DeepCenter
local maxima above `floor` (public 44b6-only checkpoint by default: 6bba films are out-of-sample)
that lie farther than `r_min` um from every stack node of t+1 and within `gate` um of the
predicted position a + v (v = a's last step, zero for a track of one node). The nearest free peak
is claimed (one per end, one end per peak). New node r at the peak, edge a -> r; with `fill`, a
track start s at t+2 (no predecessor) within `gate` of r + (r - a) also gets r -> s.
Phase 2 (CPU pool): official metric per film for each variant; rescued edges labelled by the
official matching (TP / FP / unlabelled); the artefact-free variant skips ends whose transition is
a frozen frame or a measured global jump (> 4 um).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, open_volume, read_frame  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

VARIANTS = {  # name: (floor, gate_um, r_min_um, fill) -- r_min >= 7 um keeps a rescued node from stealing an existing node's GT match (7-um matching)
    "f10r5": (0.10, 6.0, 5.0, False),
    "f20r5": (0.20, 6.0, 5.0, False),
    "f10r7": (0.10, 6.0, 7.0, False),
    "f20r7": (0.20, 6.0, 7.0, False),
    "f35r7": (0.35, 6.0, 7.0, False),
}


def bad_transitions(ds: str) -> set:
    bad = set()
    shp = ROOT / f"work/shifts/{ds}.npz"
    if shp.exists():
        v = np.load(shp)["v"]; bad |= {int(t) for t in np.where(np.linalg.norm(v, axis=1) > 4.0)[0]}
    fz = pd.read_csv(ROOT / "work/d57_frozen_gap.csv"); fz = fz[(fz.dataset == ds) & fz.frozen]
    return bad | set(fz.t.astype(int))


def rescue_film(ds: str, tzyx, e, dc, floor_min: float, out_dir: Path):
    """Compute, for every variant, the rescued nodes/edges of one film; save to out_dir/ds.npz."""
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
    pred = {int(d): int(s) for s, d in e}
    arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T = int(arr.shape[0])
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    ends_by_t = defaultdict(list)
    for i in np.where((outdeg == 0) & (t_all < T - 1))[0]: ends_by_t[int(t_all[i])].append(int(i))
    starts_by_t = defaultdict(list)
    for i in np.where(indeg == 0)[0]: starts_by_t[int(t_all[i])].append(int(i))
    # peaks per frame t+1 where ends exist at t (floor_min = the lowest variant floor)
    peaks = {}
    for t in sorted(ends_by_t):
        fr = read_frame(arr, t + 1)
        c, v = dc.peaks(fr, floor_min)
        peaks[t + 1] = (c, v)
    res = {}
    for name, (floor, gate, r_min, fill) in VARIANTS.items():
        new_nodes = []; new_edges = []; node_t = []; end_of = []
        for t in sorted(ends_by_t):
            c, v = peaks[t + 1]; keep = v >= floor
            c, v = c[keep], v[keep]
            if len(c) == 0: continue
            cm = c * SCALE_ARR
            nb = by_t.get(t + 1, [])
            if nb:
                d, _ = cKDTree(pos[nb]).query(cm, k=1)
                free = d > r_min
                c, v, cm = c[free], v[free], cm[free]
            if len(c) == 0: continue
            tree = cKDTree(cm); claimed = set()
            for a in ends_by_t[t]:
                vel = (pos[a] - pos[pred[a]]) if a in pred else np.zeros(3)
                p = pos[a] + vel
                dd, jj = tree.query(p, k=min(3, len(cm)))
                dd = np.atleast_1d(dd); jj = np.atleast_1d(jj)
                for d_, j_ in zip(dd, jj):
                    if d_ > gate: break
                    if int(j_) in claimed: continue
                    claimed.add(int(j_))
                    r = n + len(new_nodes)
                    new_nodes.append([t + 1, *c[int(j_)]]); node_t.append(t + 1); end_of.append(a)
                    new_edges.append((a, r))
                    if fill:
                        S = starts_by_t.get(t + 2, [])
                        if S:
                            p2 = cm[int(j_)] + (cm[int(j_)] - pos[a])
                            d2, k2 = cKDTree(pos[S]).query(p2, k=1)
                            if d2 <= gate: new_edges.append((r, int(S[int(k2)])))
                    break
        res[name] = (np.array(new_nodes, dtype=np.float64).reshape(-1, 4), np.array(new_edges, dtype=np.int64).reshape(-1, 2), np.array(end_of, dtype=np.int64))
    np.savez_compressed(out_dir / f"{ds}.npz", **{f"{k}_nodes": v[0] for k, v in res.items()}, **{f"{k}_edges": v[1] for k, v in res.items()},
                        **{f"{k}_ends": v[2] for k, v in res.items()}, n_ends=sum(len(x) for x in ends_by_t.values()), n_nodes=n)
    return {k: (len(v[0]), len(v[1])) for k, v in res.items()}


def label_edges(tzyx_aug, e_aug, gt_path, new_edges):
    """TP / FP / unlabelled counts of the rescued edges under the official matching."""
    pred_g = to_tracksdata(tzyx_aug, e_aug); gt_g = gt_to_tracksdata(gt_path)
    ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    gedges = {(int(r["source_id"]), int(r["target_id"])) for r in gt_g.edge_attrs().iter_rows(named=True)}
    tp = fp = un = 0; matched_new = 0
    for a, b in new_edges:
        ga, gb = p2g.get(int(a)), p2g.get(int(b))
        if ga is None or gb is None: un += 1
        elif (ga, gb) in gedges: tp += 1
        else: fp += 1
    return tp, fp, un


def score_film(args):
    sub_path, ds, res_dir = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); n = len(tzyx)
    z = np.load(Path(res_dir) / f"{ds}.npz"); gt = ROOT / f"data/train/{ds}.geff"
    bad = bad_transitions(ds); t_all = tzyx[:, 0].astype(int)
    rows = {}
    r = score(tzyx, e, gt); r.update(dataset=ds, n_added=0, tp=0, fp=0, un=0); r["score"] = summarise([r])["score"]; rows["base"] = r
    for name in VARIANTS:
        nn, ee, ends = z[f"{name}_nodes"], z[f"{name}_edges"], z[f"{name}_ends"]
        for clean in (False, True):
            if clean:
                keep_node = np.array([t_all[a] not in bad for a in ends], bool)
                if len(nn) and not keep_node.all():
                    old_ids = np.arange(n, n + len(nn))[keep_node]; remap = {int(o): n + i for i, o in enumerate(old_ids)}
                    nn2 = nn[keep_node]; ee2 = []
                    for a, b in ee:
                        a2 = remap.get(int(a), int(a)) if a >= n else int(a); b2 = remap.get(int(b), int(b)) if b >= n else int(b)
                        if (a >= n and int(a) not in remap) or (b >= n and int(b) not in remap): continue
                        ee2.append((a2, b2))
                    nn, ee = nn2, np.array(ee2, dtype=np.int64).reshape(-1, 2)
            tz = np.vstack([tzyx, nn]) if len(nn) else tzyx
            ea = np.vstack([e, ee]) if len(ee) else e
            r = score(tz, ea, gt); tp, fp, un = label_edges(tz, ea, gt, ee)
            r.update(dataset=ds, n_added=len(nn), tp=tp, fp=fp, un=un); r["score"] = summarise([r])["score"]
            rows[name + ("c" if clean else "")] = r
    return ds, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--weights", default=str(ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt"))
    ap.add_argument("--res", default=str(ROOT / "work/d73_rescue"))
    ap.add_argument("--out", default=str(ROOT / "work/d73_node_rescue.csv"))
    ap.add_argument("--phase", default="both", choices=["rescue", "score", "both"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    res_dir = Path(args.res); res_dir.mkdir(parents=True, exist_ok=True)
    sub = pd.read_csv(args.submission)
    stems = sorted(sub.dataset.astype(str).unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    if args.limit: stems = stems[:args.limit]
    if args.phase in ("rescue", "both"):
        from biohub.deepcenter import get_deepcenter
        dc = get_deepcenter(args.weights, "cuda")
        floor_min = min(v[0] for v in VARIANTS.values())
        print(f"DeepCenter {args.weights} epoch {dc.epoch} pool {dc.pool}; {len(stems)} films", flush=True)
        import time
        for i, ds in enumerate(stems):
            if (res_dir / f"{ds}.npz").exists(): continue
            t0 = time.time(); tzyx, e = film_graph(sub, ds)
            stats = rescue_film(ds, tzyx, e, dc, floor_min, res_dir)
            print(f"[{i+1}/{len(stems)}] {ds}: {len(tzyx)} nodes; rescued " + " ".join(f"{k}:{v[0]}" for k, v in stats.items()) + f"; {time.time()-t0:.0f}s", flush=True)
    if args.phase in ("score", "both"):
        names = ["base"] + [k + s for k in VARIANTS for s in ("", "c")]
        with Pool(args.workers) as pool:
            results = []
            for i, (ds, rows) in enumerate(pool.imap_unordered(score_film, [(args.submission, ds, str(res_dir)) for ds in stems])):
                results.append((ds, rows)); b = rows["base"]["score"]
                print(f"[{i+1}/{len(stems)}] {ds}: base {b:.4f} " + " ".join(f"{k} {rows[k]['score']-b:+.4f}" for k in names if k != "base"), flush=True)
        flat = [{"policy": k, **r} for ds, rows in results for k, r in rows.items()]
        df = pd.DataFrame(flat); df.to_csv(args.out, index=False)
        print("\n== summary (official summarise per embryo; delta vs base; 'c' = artefact-free transitions only) ==")
        for emb in ("all", "44b6", "6bba"):
            sel = df if emb == "all" else df[df.dataset.str.startswith(emb)]
            base = summarise(sel[sel.policy == "base"].to_dict("records"))
            print(f"\n{emb}: {sel.dataset.nunique()} films, base {base['score']:.5f} (adjJ {base['adj_edge_jaccard']:.5f})")
            for k in names[1:]:
                rk = sel[sel.policy == k]; s = summarise(rk.to_dict("records"))
                per = rk.set_index("dataset").score - sel[sel.policy == "base"].set_index("dataset").score
                print(f"  {k:9s} {s['score']-base['score']:+.5f}  adjJ {s['adj_edge_jaccard']-base['adj_edge_jaccard']:+.5f}  added nodes {int(rk.n_added.sum()):,}  "
                      f"rescued edges TP {int(rk.tp.sum())} FP {int(rk.fp.sum())} unlabelled {int(rk.un.sum())}  films +/-: {int((per > 0).sum())}/{int((per < 0).sum())} worst {per.min():+.4f}")


if __name__ == "__main__":
    main()
