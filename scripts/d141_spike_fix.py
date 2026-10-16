#!/usr/bin/env python
"""D141: spike-only correction along predicted tracks (diagnostic). A node in a single-child chain whose position deviates
from the midpoint of its predecessor and successor by more than X um is moved to that midpoint; nothing else changes.
GT nodes matched (Hungarian 7 um, the scorer's matcher) before/after, and the official edge TP/FP, for X in 2..6 um."""
from __future__ import annotations
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402
J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"
XS = (2.0, 3.0, 4.0, 5.0, 6.0)

def nmatched(tz, e, geff):
    ma = _matched_node_attrs(_match_full(to_tracksdata(tz, e), gt_to_tracksdata(geff), SCALE, 7.0))
    return set(ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list())

def one(a):
    ds, path = a; tz, e = film_graph(pd.read_csv(path), ds); geff = ROOT / f"data/train/{ds}.geff"
    pred = {int(d): int(s) for s, d in e}; succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    mid = np.full((len(tz), 3), np.nan); dev = np.full(len(tz), 0.0)
    for i in range(len(tz)):
        p = pred.get(i); n = succ[i][0] if len(succ.get(i, [])) == 1 else None
        if p is None or n is None or len(succ.get(p, [])) != 1: continue
        mid[i] = (tz[p, 1:] + tz[n, 1:]) / 2.0; dev[i] = float(np.linalg.norm((tz[i, 1:] - mid[i]) * SCALE_ARR))
    base_m = nmatched(tz, e, geff); r0 = score(tz, e, geff); r0["dataset"] = ds; out = {"base": (len(base_m), 0, 0, r0)}
    for x in XS:
        sm = tz.copy(); sel = dev > x; sm[sel, 1:] = mid[sel]
        m = nmatched(sm, e, geff); r = score(sm, e, geff); r["dataset"] = ds
        out[x] = (len(m), len(m - base_m), len(base_m - m), r, int(sel.sum()))
    return out

if __name__ == "__main__":
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p: res = p.map(one, [(d, J87) for d in f87] + [(d, J112) for d in f112])
    b = summarise([r["base"][3] for r in res])
    print(f"base: GT matched {sum(r['base'][0] for r in res):,} | 199-film score {b['score']:.5f} (edge-level, J2 graph, no M)")
    for x in XS:
        s = summarise([r[x][3] for r in res])
        print(f"  spike > {x:.0f} um: nodes moved {sum(r[x][4] for r in res):7,} | GT newly matched {sum(r[x][1] for r in res):4,}, lost {sum(r[x][2] for r in res):4,} | score {s['score'] - b['score']:+.5f}")
