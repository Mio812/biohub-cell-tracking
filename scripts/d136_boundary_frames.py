#!/usr/bin/env python
"""D136: are cells missed at a film's first / last frames, and would extending tracks there hit GT cells? (diagnostic)

On the dl9 stack graph of all 199 films: predicted nodes per frame (relative to the film's median), tracks that START at
t=1 (a cell present at t=1 with no node at t=0 near it) and tracks that END at t=T-2; for each, is there a GT node at the
missing frame within 7 um of the extrapolated position (constant position and constant velocity)?
"""
from __future__ import annotations
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR, read_gt  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"

def one(a):
    ds, path = a; tz, e = film_graph(pd.read_csv(path), ds); T = int(tz[:, 0].max()) + 1
    t_all = tz[:, 0].astype(int); pos = tz[:, 1:] * SCALE_ARR
    pred = {int(d): int(s) for s, d in e}; succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    cnt = np.bincount(t_all, minlength=T)
    ids, g, _ = read_gt(ROOT / f"data/train/{ds}.geff"); gt_t = g[:, 0].astype(int); gpos = g[:, 1:] * SCALE_ARR
    gtree = {t: cKDTree(gpos[gt_t == t]) for t in (0, T - 1) if (gt_t == t).any()}
    ptree = {t: cKDTree(pos[t_all == t]) for t in (0, T - 1) if (t_all == t).any()}
    out = {"dataset": ds, "T": T, "n0": int(cnt[0]), "n1": int(cnt[1]), "nmid": float(np.median(cnt[5:T - 5])), "nlast": int(cnt[T - 1]), "nlast1": int(cnt[T - 2])}
    for side, t_have, t_miss, cond in (("start", 1, 0, lambda i: i not in pred), ("end", T - 2, T - 1, lambda i: not succ.get(i))):
        cand = [i for i in np.where(t_all == t_have)[0] if cond(int(i))]
        hit_c = hit_v = nearpred = 0
        for i in cand:
            p = pos[i]
            nxt = succ.get(int(i)) if side == "start" else ([pred[int(i)]] if int(i) in pred else [])
            v = (pos[nxt[0]] - p) if nxt else np.zeros(3)
            q_c = p; q_v = p - v                 # position at the missing frame: constant / constant-velocity extrapolation
            if t_miss in ptree and ptree[t_miss].query(q_c, k=1)[0] <= 4.0: nearpred += 1   # a predicted node is already there
            if t_miss in gtree:
                hit_c += gtree[t_miss].query(q_c, k=1)[0] <= 7.0; hit_v += gtree[t_miss].query(q_v, k=1)[0] <= 7.0
        out[f"{side}_cand"] = len(cand); out[f"{side}_gt_hit_const"] = int(hit_c); out[f"{side}_gt_hit_vel"] = int(hit_v); out[f"{side}_pred_near"] = int(nearpred)
    return out

if __name__ == "__main__":
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p: r = pd.DataFrame(p.map(one, [(d, J87) for d in f87] + [(d, J112) for d in f112]))
    r.to_csv(ROOT / "work/d136_boundary.csv", index=False)
    print(f"predicted nodes per frame, sum over 199 films: t=0 {r.n0.sum():,} | t=1 {r.n1.sum():,} | middle median x199 {r.nmid.sum():,.0f} | t=T-2 {r.nlast1.sum():,} | t=T-1 {r.nlast.sum():,}")
    for side in ("start", "end"):
        c = r[f"{side}_cand"].sum()
        print(f"{side}: tracks {'starting at t=1' if side == 'start' else 'ending at t=T-2'}: {c:,}; a predicted node already within 4 um at the missing frame: {r[f'{side}_pred_near'].sum():,}; "
              f"GT node within 7 um at the missing frame: constant {r[f'{side}_gt_hit_const'].sum():,} / velocity {r[f'{side}_gt_hit_vel'].sum():,}")
    e = pd.read_parquet(ROOT / "work/d135_errors.parquet"); gt = e[e.kind == "gt"]
    per = gt.groupby("dataset").apply(lambda G: pd.Series({"gt_edges": len(G), "fn": int((G.cls != "TP").sum())}))
    fpn = e[e.kind == "fp"].groupby("dataset").size(); per["fp"] = fpn.reindex(per.index).fillna(0).astype(int)
    per["J"] = (per.gt_edges - per.fn) / (per.gt_edges + per.fp)
    print("\nworst 10 films by edge J (>= 100 GT edges):"); print(per[per["gt_edges"] >= 100].sort_values("J").head(10).to_string(float_format=lambda x: f"{x:.3f}"))
