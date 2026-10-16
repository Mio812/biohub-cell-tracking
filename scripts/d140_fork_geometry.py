#!/usr/bin/env python
"""D140: the dl9 ticket's remaining forks at annotated cells on all 199 films, TP vs FP, by geometry (diagnostic).

Forks = predicted nodes with 2 children in the final dl9 graph (J2 -> M 0.70 -> veto 0.4). Each fork is labelled by the
official division scorer (tp_forks / fp_forks of score_divisions). Features: sister distance, parent->child distances (min,
max, ratio), forward track length of each child (short/long), parent M score, frame, origin (added by M vs the base's own).
Reports whether any single feature separates the FP forks from the TP forks without losing TPs.
"""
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
from d49_division_recovery import film_graph  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from tracking_cellmot.division_metrics import score_divisions  # noqa: E402
J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"

def one(a):
    ds, path, sc = a; tz, e0 = film_graph(pd.read_csv(path), ds)
    e1, _, _ = add_forks(tz, e0, sc, 0.70, "orphan"); e, _ = veto(tz, e1, sc, 0.4, 0.5, "short")
    s0 = {(int(x), int(y)) for x, y in e0}
    pg = to_tracksdata(tz, e); gg = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
    ds_scores = score_divisions(pg, gg, SCALE, 7.0)
    tp_f, fp_f = set(ds_scores.tp_forks), set(ds_scores.fp_forks)
    pos = tz[:, 1:] * SCALE_ARR; succ = defaultdict(list)
    for x, y in e: succ[int(x)].append(int(y))
    def fwd(i):
        L = 0; cur = i
        while len(succ.get(cur, ())) == 1 and L < 200: cur = succ[cur][0]; L += 1
        return L
    rows = []
    for p, kids in succ.items():
        if len(kids) != 2 or (p not in tp_f and p not in fp_f): continue
        a_, b_ = kids; da, db = (float(np.linalg.norm(pos[k] - pos[p])) for k in kids)
        fa, fb = fwd(a_), fwd(b_)
        rows.append(dict(dataset=ds, label="TP" if p in tp_f else "FP", sister=float(np.linalg.norm(pos[a_] - pos[b_])),
                         d_min=min(da, db), d_max=max(da, db), fwd_min=min(fa, fb), fwd_max=max(fa, fb), score=sc.get(p, np.nan),
                         t=int(tz[p, 0]), origin="M" if any((p, k) not in s0 for k in kids) else "base"))
    return rows

if __name__ == "__main__":
    s = pd.concat([pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet"), pd.read_parquet(ROOT / "work/k953_nd112/mscores_J_alldata.parquet")])
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in s.groupby("dataset")}
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p: df = pd.DataFrame([r for rr in p.map(one, [(d, J87, smap.get(d, {})) for d in f87] + [(d, J112, smap.get(d, {})) for d in f112]) for r in rr])
    df.to_csv(ROOT / "work/d140_forks.csv", index=False)
    print(df.groupby(["label", "origin"]).size().to_dict())
    for f in ("sister", "d_min", "d_max", "fwd_min", "fwd_max", "score"):
        tp, fp = df[df.label == "TP"][f], df[df.label == "FP"][f]
        print(f"  {f:8s} TP median {tp.median():7.2f} [p10 {tp.quantile(.1):6.2f}, p90 {tp.quantile(.9):6.2f}] | FP median {fp.median():7.2f} [p10 {fp.quantile(.1):6.2f}, p90 {fp.quantile(.9):6.2f}]")
    print("\n  one-feature cuts that remove >= 3 FP forks while keeping every TP fork:")
    found = False
    for f in ("sister", "d_min", "d_max", "fwd_min", "fwd_max", "score"):
        tp, fp = df[df.label == "TP"][f].dropna(), df[df.label == "FP"][f].dropna()
        lo, hi = tp.min(), tp.max()
        below, above = int((fp < lo).sum()), int((fp > hi).sum())
        if below >= 3 or above >= 3: found = True; print(f"    {f}: FP below the lowest TP ({lo:.2f}) {below}, above the highest TP ({hi:.2f}) {above}")
    if not found: print("    none")
