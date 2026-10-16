#!/usr/bin/env python
"""D94: the other half of the edge budget -- the 3,261 GT edges we do NOT predict.

Adding a true edge is worth +1/D = +1.44e-5 (TP up, FN down, the denominator unchanged), slightly more
than removing a false one. The question is how many of them are reachable: a GT edge (ga -> gb) can only
be added when BOTH endpoints are matched by predicted nodes, and it is cheap to add when the source has
no successor and the target no predecessor (a plain gap). Categories:
  gap        : both matched, source free (no successor), target free (no predecessor)  -> add, no conflict
  src_busy   : the source already links somewhere else                                  -> a relink, not an add
  dst_busy   : the target already has a parent                                          -> a relink
  both_busy  : both ends already committed                                              -> a swap
  unmatched  : one or both endpoints have no predicted node within 7 um                 -> detection, closed (D73-75)
For the reachable ones it also records the step length and whether the pair is within the linker's gate.
"""
from __future__ import annotations
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, read_gt
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
from d73_node_rescue import bad_transitions
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs


def one(ds):
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = [(gorder[int(s)], gorder[int(d)]) for s, d in gedges]
    bad = bad_transitions(ds)
    pos = tzyx[:, 1:] * SCALE_ARR; t_all = tzyx[:, 0].astype(int)
    n = len(tzyx)
    outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
    E = {(int(s), int(d)) for s, d in e}
    gt_t = gtzyx[:, 0].astype(int)
    rows = []
    for ga, gb in gE:
        pa, pb = g2p.get(ga), g2p.get(gb)
        if pa is not None and pb is not None and (pa, pb) in E: continue      # already a TP
        t = int(gt_t[ga])
        if pa is None or pb is None:
            rows.append((ds, t, "unmatched", np.nan, int(pa is None) + int(pb is None), t in bad, -1, -1))
            continue
        cat = ("gap" if outdeg[pa] == 0 and indeg[pb] == 0 else
               "src_busy" if indeg[pb] == 0 else "dst_busy" if outdeg[pa] == 0 else "both_busy")
        step = float(np.linalg.norm(pos[pb] - pos[pa]))
        rows.append((ds, t, cat, step, 0, t in bad, int(outdeg[pa]), int(indeg[pb])))
    return rows


def main():
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, films)
    df = pd.DataFrame([r for rr in res for r in rr], columns=["ds", "t", "cat", "step", "n_unmatched", "bad", "outdeg_src", "indeg_dst"])
    df.to_parquet(ROOT / "work/d94_missing.parquet", index=False)
    D = 69216; gain = 1.0 / D
    print(f"GT edges we do not predict: {len(df):,} (the scorer's edge FN)")
    for cat, g in df.groupby("cat"):
        line = f"  {cat:10s} {len(g):6,} ({len(g)/len(df):5.1%})  oracle ΔJ if all added {len(g)*gain:+.4f}  at artefact transitions {g.bad.mean():5.1%}"
        if cat != "unmatched":
            line += f"  step median {g.step.median():.2f} um, within 7 um {(g.step <= 7).mean():.0%}, within 4 um {(g.step <= 4).mean():.0%}"
        print(line)
    gap = df[df.cat == "gap"]
    if len(gap):
        near = gap[gap.step <= 7]
        print(f"\nthe clean pool (both endpoints matched, both ends free): {len(gap):,}; within 7 um {len(near):,} -> oracle ΔJ {len(near)*gain:+.4f}")
        print(f"  of those, at artefact transitions {near.bad.mean():.0%}; artefact-free {int((~near.bad).sum()):,} -> ΔJ {int((~near.bad).sum())*gain:+.4f}")


if __name__ == "__main__":
    main()
