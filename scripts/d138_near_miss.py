#!/usr/bin/env python
"""D138: unmatched GT nodes on the dl9 graph (199 films) -- how far is the nearest predicted node in the same frame?
Near misses (7-9 um) are what better localisation (e.g. smoothing along tracks) could recover; > 10 um or none is detection."""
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

def one(a):
    ds, path = a; tz, e = film_graph(pd.read_csv(path), ds); geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tz, e), gt_to_tracksdata(geff), SCALE, 7.0))
    matched_g = set(ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()); matched_p = set(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list())
    ids, g, _ = read_gt(geff); pos = tz[:, 1:] * SCALE_ARR; gpos = g[:, 1:] * SCALE_ARR; t_all = tz[:, 0].astype(int)
    trees = {}; out = []
    for k in range(len(g)):
        if k in matched_g: continue
        t = int(g[k, 0])
        if t not in trees:
            idx = np.where(t_all == t)[0]; trees[t] = (idx, cKDTree(pos[idx]) if len(idx) else None)
        idx, tr = trees[t]
        if tr is None: out.append((ds, np.inf, np.inf)); continue
        d, j = tr.query(gpos[k], k=1)
        dfree = np.inf                                    # nearest predicted node NOT already matched to another GT node
        for dd, jj in zip(*tr.query(gpos[k], k=min(6, len(idx)))):
            if int(idx[jj]) not in matched_p: dfree = float(dd); break
        out.append((ds, float(d), dfree))
    return out, len(g)

if __name__ == "__main__":
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p: res = p.map(one, [(d, J87) for d in f87] + [(d, J112) for d in f112])
    df = pd.DataFrame([r for rr, _ in res for r in rr], columns=["dataset", "d_any", "d_free"]); n = sum(x for _, x in res)
    print(f"GT nodes {n:,}; unmatched {len(df):,} ({len(df) / n:.2%})")
    for lo, hi in ((0, 7), (7, 8), (8, 9), (9, 10), (10, 15), (15, np.inf)):
        s = df[(df.d_free >= lo) & (df.d_free < hi)]
        print(f"   nearest UNCLAIMED predicted node {lo:>4}-{hi:<4} um: {len(s):5,}")
    print(f"   (nearest predicted node of any kind within 7 um but already claimed by another GT node: {int((df.d_any < 7).sum()):,})")
