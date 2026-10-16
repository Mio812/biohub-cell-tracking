#!/usr/bin/env python
"""D139: anatomy of the near misses (unmatched GT node, unclaimed predicted node 7-9 um away) on the dl9 graph, 199 films.
1. offset decomposition pred - GT: |dz| vs |dxy| (um)
2. track consistency: is the near-miss pred node's track predecessor matched to the GT node's predecessor? (same cell)
3. direct test of 3-point smoothing along predicted tracks (pos <- mean of prev, self, next): GT nodes matched before/after
   (Hungarian 7 um, the scorer's own matcher) -- rescued vs broken.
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
from biohub.data import SCALE, SCALE_ARR, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402
J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"

def matched(tz, e, geff):
    ma = _matched_node_attrs(_match_full(to_tracksdata(tz, e), gt_to_tracksdata(geff), SCALE, 7.0))
    return dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))

def one(a):
    ds, path = a; tz, e = film_graph(pd.read_csv(path), ds); geff = ROOT / f"data/train/{ds}.geff"
    p2g = matched(tz, e, geff); g2p = {g: p for p, g in p2g.items()}
    ids, g, gedges = read_gt(geff); go = {int(i): k for k, i in enumerate(ids)}; gpred = {go[int(d)]: go[int(s)] for s, d in gedges}
    pos = tz[:, 1:] * SCALE_ARR; gpos = g[:, 1:] * SCALE_ARR; t_all = tz[:, 0].astype(int)
    pred = {int(d): int(s) for s, d in e}; succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    claimed = set(p2g); trees = {}; near = []
    for k in range(len(g)):
        if k in g2p: continue
        t = int(g[k, 0])
        if t not in trees:
            idx = np.where(t_all == t)[0]; trees[t] = (idx, cKDTree(pos[idx]))
        idx, tr = trees[t]
        for dd, jj in zip(*tr.query(gpos[k], k=min(6, len(idx)))):
            p = int(idx[jj])
            if p in claimed: continue
            if 7.0 <= dd < 9.0:
                off = pos[p] - gpos[k]
                same = (p in pred and k in gpred and p2g.get(pred[p]) == gpred[k])
                near.append((abs(off[0]), float(np.linalg.norm(off[1:])), same))
            break
    # 3-point smoothing along single-child chains
    sm = tz.copy()
    for i in range(len(tz)):
        a_ = pred.get(i); b_ = succ[i][0] if len(succ.get(i, [])) == 1 else None
        if a_ is not None and b_ is not None and len(succ.get(a_, [])) == 1:
            sm[i, 1:] = (tz[a_, 1:] + tz[i, 1:] + tz[b_, 1:]) / 3.0
    p2g_s = matched(sm, e, geff)
    before = set(p2g.values()); after = set(p2g_s.values())
    return near, len(after - before), len(before - after), len(g)

if __name__ == "__main__":
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p: res = p.map(one, [(d, J87) for d in f87] + [(d, J112) for d in f112])
    near = pd.DataFrame([x for r in res for x in r[0]], columns=["dz", "dxy", "same_track"])
    print(f"near misses (7-9 um, unclaimed pred node): {len(near):,}")
    print(f"   |dz|: median {near.dz.median():.2f} um, share |dz| > 5 um {float((near.dz > 5).mean()):.1%} | |dxy|: median {near.dxy.median():.2f} um, share > 5 um {float((near.dxy > 5).mean()):.1%}")
    print(f"   pred node's predecessor matched to the GT node's predecessor (same cell, this frame off): {int(near.same_track.sum()):,} ({near.same_track.mean():.1%})")
    print(f"3-point track smoothing: GT nodes newly matched {sum(r[1] for r in res):,}, newly unmatched {sum(r[2] for r in res):,} (of {sum(r[3] for r in res):,})")
