#!/usr/bin/env python
"""D105: when M adds a fork, is there actually a choice of second daughter, and is "nearest" the right one?

The policy picks the NEAREST valid orphan (within 12 um of the parent, sister distance 4-16 um). That rule
predates the detector. This asks three things on the 87-film bed, using the deployed setting
(widez out-of-fold scores, theta 0.65 and 0.70, veto 0.4):

  1. among the parents M forks, how many have MORE THAN ONE candidate orphan at all?
  2. when there is a choice, how often is the nearest one the GT daughter?
  3. would ranking by the detector's score at the orphan, or by sister symmetry, do better?

If most parents have exactly one candidate, the ranking rule cannot matter and the question closes.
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
from biohub.data import SCALE, SCALE_ARR  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

R_UM, S_MIN, S_MAX = 12.0, 4.0, 16.0


def one(args):
    ds, theta, cand, full = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    outdeg = np.bincount(e[:, 0], minlength=n)
    pred = {int(d): int(s) for s, d in e}
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {t: (np.array(v), cKDTree(pos[np.array(v)])) for t, v in by_t.items() if len(v)}

    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    gt_g = gt_to_tracksdata(geff)
    gsucc = defaultdict(list)
    for r in gt_g.edge_attrs().iter_rows(named=True): gsucc[int(r["source_id"])].append(int(r["target_id"]))

    rows = []
    for p in range(n):
        if outdeg[p] != 1: continue
        sc = cand.get(p)
        if sc is None or sc < theta: continue
        c = succ[p][0]; t = int(t_all[p])
        ids, tree = trees.get(t + 1, (np.array([]), None))
        if tree is None: continue
        opts = []
        for j in tree.query_ball_point(pos[p], R_UM):
            d2 = int(ids[j])
            if d2 == c or d2 in pred: continue
            sis = float(np.linalg.norm(pos[d2] - pos[c]))
            if not (S_MIN <= sis <= S_MAX): continue
            opts.append((d2, float(np.linalg.norm(pos[d2] - pos[p])), sis, float(full.get(d2, np.nan))))
        if not opts: continue
        g = p2g.get(p); want = set()
        if g is not None and len(gsucc.get(g, [])) >= 2:
            want = {g2p.get(k) for k in gsucc[g]} - {None}
        truth = [o[0] for o in opts if o[0] in want]
        rows.append(dict(dataset=ds, parent=p, n_opts=len(opts), has_truth=bool(truth),
                         nearest=min(opts, key=lambda o: o[1])[0],
                         best_score=max(opts, key=lambda o: (-1 if np.isnan(o[3]) else o[3]))[0],
                         most_symmetric=min(opts, key=lambda o: abs(o[2] - np.linalg.norm(pos[c] - pos[p]) * 2))[0],
                         truth=truth[0] if truth else -1))
    return rows


def main() -> None:
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    for theta in (0.65, 0.70):
        with Pool(8) as pool:
            res = pool.map(one, [(ds, theta, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}) for ds in films])
        df = pd.DataFrame([r for rr in res for r in rr])
        multi = df[df.n_opts > 1]
        print(f"θ {theta}: {len(df)} forks added, {len(multi)} of them had MORE THAN ONE candidate orphan "
              f"({len(multi) / max(len(df), 1):.0%}); option counts {df.n_opts.value_counts().sort_index().to_dict()}")
        t = df[df.has_truth]
        print(f"   forks where a GT daughter is among the options: {len(t)}")
        if len(t):
            for rule in ("nearest", "best_score", "most_symmetric"):
                print(f"     rule {rule:15s} picks the GT daughter {int((t[rule] == t.truth).sum())} / {len(t)}")
        tm = multi[multi.has_truth]
        if len(tm):
            print(f"   ... restricted to the {len(tm)} with a real choice:")
            for rule in ("nearest", "best_score", "most_symmetric"):
                print(f"     rule {rule:15s} picks the GT daughter {int((tm[rule] == tm.truth).sum())} / {len(tm)}")
        df.to_csv(ROOT / f"work/d105_orphan_choice_{theta}.csv", index=False)


if __name__ == "__main__":
    main()
