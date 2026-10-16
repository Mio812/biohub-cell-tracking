#!/usr/bin/env python
"""D90: can the stack's FALSE edges be found without a new model?

The metric's arithmetic makes this the largest remaining lever. On the 87-film bed the stack (E+ -> J2)
has TP 62,805 / FP 3,150 / FN 3,261 labelled edges, edge J 0.9074. Removing one FP edge raises J by
TP/(D(D-1)) = +1.31e-5; removing one TP edge lowers it by 1/D = -1.45e-5 (the GT edge becomes an FN).
So a veto pays as soon as **more than 52.4 % of what it removes is false**, against a base rate of 4.8 %.
Removing 1,000 edges at 70 % precision is +0.005 on the score -- the whole remaining gap to gold.

This script labels every labelled edge TP/FP and computes model-free features that might rank them:
  step        : |pos[d] - pos[s]| in um
  resid       : |displacement - local consensus displacement| (median over the k nearest sources at t)
  resid_rel   : resid / local median |displacement|
  margin_s    : dist(s,d) - dist(s, nearest OTHER node at t+1)        (negative = a closer alternative exists)
  margin_d    : dist(s,d) - dist(nearest OTHER node at t, d)
  dens        : distance to the nearest other node at t (crowding)
  bad         : the transition is a frozen/jump artefact (D73)
For each feature it reports the precision among the top-k and the resulting delta on the edge Jaccard,
so a mechanism only proceeds if some ranking clears the 52.4 % break-even by a margin.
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
from biohub.data import SCALE, SCALE_ARR, read_gt
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
from d73_node_rescue import bad_transitions
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs

K = 12


def one(ds):
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    g2p = {g: pp for pp, g in p2g.items()}
    gsucc = defaultdict(list); gpred = {}
    for a, b in gE: gsucc[a].append(b); gpred[b] = a
    # the scorer's exact validity rule: pred_valid = out_valid(source) OR in_valid(target), where
    # out_valid(p) = p matched a GT node with an OUTGOING gt edge, in_valid(p) = ... INCOMING gt edge.
    gt_out = {a for a, _ in gE}; gt_in = {b for _, b in gE}
    bad = bad_transitions(ds)
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    n = len(tzyx); outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {t: (np.array(v), cKDTree(pos[np.array(v)])) for t, v in by_t.items() if len(v)}
    # per-frame edge list for the consensus displacement
    edges_by_t = defaultdict(list)
    for s, d in e: edges_by_t[int(t_all[s])].append((int(s), int(d)))
    rows = []
    for t, lst in edges_by_t.items():
        src = np.array([s for s, _ in lst]); dst = np.array([d for _, d in lst])
        disp = pos[dst] - pos[src]
        ids_t, tree_t = trees[t]
        # consensus displacement: median displacement of the K nearest sources (by source position)
        stree = cKDTree(pos[src])
        kk = min(K + 1, len(src))
        _, nb = stree.query(pos[src], k=kk)
        nb = np.atleast_2d(nb)
        cons = np.median(disp[nb], axis=1)
        resid = np.linalg.norm(disp - cons, axis=1)
        local_mag = np.median(np.linalg.norm(disp[nb], axis=2), axis=1)
        step = np.linalg.norm(disp, axis=1)
        # nearest OTHER node at t+1 from s, and nearest OTHER node at t from d
        idsB, treeB = trees.get(t + 1, (np.array([]), None))
        for k in range(len(src)):
            s, d = int(src[k]), int(dst[k])
            gs, gd = p2g.get(s), p2g.get(d)
            out_valid = gs is not None and gs in gt_out
            in_valid = gd is not None and gd in gt_in
            if not (out_valid or in_valid): continue     # not a valid predicted edge: removing it changes nothing
            # the scorer charges an edge as FP when EITHER endpoint matches and it is not a GT edge
            kind = ("both" if (out_valid and in_valid) else ("src" if out_valid else "dst"))
            gs_succ = len(gsucc.get(gs, [])) if gs is not None else -1
            gs_succ_matched = int(sum(1 for x in gsucc.get(gs, []) if x in g2p)) if gs is not None else -1
            gd_pred_matched = int(gpred.get(gd, -1) in g2p) if gd is not None else -1
            if treeB is not None and len(idsB) > 1:
                dd, jj = treeB.query(pos[s], k=min(3, len(idsB)))
                alt = [float(x) for x, j in zip(np.atleast_1d(dd), np.atleast_1d(jj)) if int(idsB[j]) != d]
                margin_s = step[k] - (alt[0] if alt else 99.0)
            else: margin_s = 99.0
            dd2, jj2 = tree_t.query(pos[d], k=min(3, len(ids_t)))
            alt2 = [float(x) for x, j in zip(np.atleast_1d(dd2), np.atleast_1d(jj2)) if int(ids_t[j]) != s]
            margin_d = step[k] - (alt2[0] if alt2 else 99.0)
            dd3, _ = tree_t.query(pos[s], k=min(2, len(ids_t)))
            dens = float(np.atleast_1d(dd3)[-1])
            rows.append((ds, t, (gs is not None and gd is not None and (gs, gd) in gE), kind, gs_succ, gs_succ_matched, gd_pred_matched,
                         float(step[k]), float(resid[k]), float(resid[k] / max(local_mag[k], 0.5)),
                         margin_s, margin_d, dens, t in bad, int(outdeg[s]), int(indeg[d])))
    return rows


def evaluate(df):
    TP = int(df.tp.sum()); FP = int((~df.tp).sum())
    FN = 3261  # bed total from the official scorer
    D = TP + FP + FN
    gain_fp = TP / (D * (D - 1)); loss_tp = 1.0 / D
    print(f"labelled edges {len(df):,}: TP {TP:,}, FP {FP:,} ({FP/len(df):.1%}); edge J {TP/D:.4f}")
    print(f"break-even precision {loss_tp/(gain_fp+loss_tp):.1%}  (remove 1 FP: {gain_fp:+.2e}; remove 1 TP: {-loss_tp:+.2e})")
    print(f"\nranking quality (higher = more suspicious), top-k precision and the resulting edge-J delta:")
    feats = [("resid", False), ("resid_rel", False), ("step", False), ("margin_s", False), ("margin_d", False), ("dens", True)]
    for f, asc in feats:
        s = df.sort_values(f, ascending=asc)
        line = f"  {f:10s}"
        for k in (250, 500, 1000, 2000):
            top = s.head(k); nfp = int((~top.tp).sum()); ntp = k - nfp
            dj = nfp * gain_fp - ntp * loss_tp
            line += f" | top{k}: {nfp/k:5.1%} FP, ΔJ {dj:+.5f}"
        print(line)


def main():
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, films)
    df = pd.DataFrame([r for rr in res for r in rr],
                      columns=["ds", "t", "tp", "kind", "gs_succ", "gs_succ_matched", "gd_pred_matched",
                               "step", "resid", "resid_rel", "margin_s", "margin_d", "dens", "bad", "outdeg_s", "indeg_d"])
    df.to_parquet(ROOT / "work/d90_edges.parquet", index=False)
    fp = df[~df.tp]; tp = df[df.tp]
    print(f"\nFP decomposition ({len(fp):,} false edges of {len(df):,} valid predicted edges):")
    for k, g in fp.groupby("kind"):
        print(f"  {k:5s}: {len(g):6,}", end="")
        if k in ("both", "src"):
            print(f"  GT source's track continues: {(g.gs_succ>0).mean():5.1%}  and that GT successor IS matched by some predicted node: {(g.gs_succ_matched>0).mean():5.1%}  (so a RELINK could convert FP->TP)", end="")
        if k == "dst":
            print(f"  GT target's predecessor is matched: {(g.gd_pred_matched>0).mean():5.1%}", end="")
        print()
    print(f"  at artefact transitions: {fp.bad.mean():.1%} (TP {tp.bad.mean():.1%})")
    evaluate(df)
    print(f"\nFP at artefact transitions {fp.bad.mean():.1%} (TP {tp.bad.mean():.1%});"
          f" FP step median {fp.step.median():.2f} um vs TP {tp.step.median():.2f};"
          f" FP resid median {fp.resid.median():.2f} vs TP {tp.resid.median():.2f}")
    print(f"FP from a fork source {(fp.outdeg_s>=2).mean():.1%} (TP {(tp.outdeg_s>=2).mean():.1%})")


if __name__ == "__main__":
    main()
