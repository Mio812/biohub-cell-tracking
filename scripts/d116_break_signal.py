#!/usr/bin/env python
"""D116: can a track-level signal tell which edges to retarget?

D115: for false edges whose true target is present and free, the true target is the nearest free node to the
source in 98 % of cases (median one free node within 8 um), oracle +0.0044 artefact-free. Finding the target is
easy; knowing WHICH edges to move is the problem, since many true edges also have an unrelated free node nearby.

Candidate set (test-time computable): every stack edge s -> d (s single-child, artefact-free transition) whose
source has a free node d' (no predecessor) at t+1 within 8 um. Label: 1 if s -> d' is the GT edge (a retarget
would fix it), 0 otherwise. Features, all without GT:
  dist_d, dist_d2            : step to the current target / to the free candidate
  fwd_d, fwd_d2              : forward track length (frames) from d and from d2
  bwd_s                      : backward track length into s
  d2_first                   : d2 is a track START (always, it is free) - its track length is fwd_d2 + 1
  n_free8                    : free nodes within 8 um of s
Reports how the positives separate from the negatives, and the precision of simple rules.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

GATE = 8.0


def one(ds):
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    bad = bad_transitions(ds); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    n = len(tzyx)
    succ = defaultdict(list); pred = {}
    for s, d in e: succ[int(s)].append(int(d)); pred[int(d)] = int(s)
    outdeg = np.bincount(e[:, 0], minlength=n)

    def fwd(i):
        L = 0; cur = i
        while len(succ.get(cur, ())) == 1 and L < 200: cur = succ[cur][0]; L += 1
        return L

    def bwd(i):
        L = 0; cur = i
        while cur in pred and L < 200: cur = pred[cur]; L += 1
        return L

    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    ftrees = {}
    rows = []
    for s, d in e:
        s, d = int(s), int(d)
        t = int(t_all[s])
        if t in bad or outdeg[s] != 1: continue
        if t + 1 not in ftrees:
            fr = np.array([i for i in by_t.get(t + 1, []) if i not in pred])
            ftrees[t + 1] = (fr, cKDTree(pos[fr]) if len(fr) else None)
        fr, tree = ftrees[t + 1]
        if tree is None: continue
        dd, jj = tree.query(pos[s], k=1)
        if dd > GATE: continue
        d2 = int(fr[jj])
        gs, gd, g2 = p2g.get(s), p2g.get(d), p2g.get(d2)
        label = int(gs is not None and g2 is not None and (gs, g2) in gE)
        cur_tp = int(gs is not None and gd is not None and (gs, gd) in gE)
        rows.append(dict(dataset=ds, label=label, cur_tp=cur_tp,
                         dist_d=float(np.linalg.norm(pos[d] - pos[s])), dist_d2=float(dd),
                         fwd_d=fwd(d), fwd_d2=fwd(d2), bwd_s=bwd(s),
                         n_free8=len(tree.query_ball_point(pos[s], GATE))))
    return rows


def main() -> None:
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, films)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_parquet(ROOT / "work/d116_break.parquet", index=False)
    pos_, neg = df[df.label == 1], df[df.label == 0]
    print(f"candidate edges (artefact-free, single-child source, a free node within {GATE} um): {len(df):,}")
    print(f"  retarget would FIX (s -> d2 is the GT edge): {len(pos_)}; current edge is a TP (a retarget would BREAK it): {int(neg.cur_tp.sum())}")
    for f in ("dist_d", "dist_d2", "fwd_d", "fwd_d2", "bwd_s", "n_free8"):
        print(f"  {f:8s} fix median {pos_[f].median():6.2f} | others median {neg[f].median():6.2f}")
    D = 62805 + 3150 + 3261
    fix, brk = (1 + 0.9074) / D, 2.0 / D
    print("\n  simple rules (value = fixes x 2.76e-5 - broken TPs x 2.9e-5; unlabelled moves are neutral):")
    rules = {
        "fwd_d <= 2 and fwd_d2 >= 10": (df.fwd_d <= 2) & (df.fwd_d2 >= 10),
        "fwd_d <= 5 and fwd_d2 >= 20": (df.fwd_d <= 5) & (df.fwd_d2 >= 20),
        "fwd_d < fwd_d2 - 10": df.fwd_d < df.fwd_d2 - 10,
        "fwd_d < fwd_d2 - 20": df.fwd_d < df.fwd_d2 - 20,
        "fwd_d == 0 and fwd_d2 >= 5": (df.fwd_d == 0) & (df.fwd_d2 >= 5),
    }
    for nm, m in rules.items():
        s = df[m]; nf = int(s.label.sum()); nb = int(s.cur_tp.sum())
        print(f"    {nm:30s} fires {len(s):5d}: fixes {nf:4d}, breaks a TP {nb:4d}  -> value {nf * fix - nb * brk:+.5f}")


if __name__ == "__main__":
    main()
