#!/usr/bin/env python
"""D66 / R: a learned edge re-scorer ON the stack's graph -- our learning over their output.

Part 1 (build): for every film of the anatomy output, candidate pairs (a at t, b at t+1) =
the stack's own edges plus every non-edge within R um; positions-only features:
  step (dz, dy, dx, |d|), residual to the local consensus motion of a's k nearest nodes'
  stack edges, |consensus|, distance rank of b among a's candidates and of a among b's,
  number of candidates within 5 um for a and for b, is_stack_edge, is_ours (our linker),
  a out-degree / b in-degree in the stack, a's track age, b's forward length,
  global image shift |v| at the transition (from the cached J shifts) and the residual
  after it, frozen-transition flag.
Label from the official matching: 1 if both endpoints are matched and the GT has the
edge, 0 if both matched and it does not, -1 unlabelled.

Part 2 (fit/apply): gradient boosting, cross-embryo (train 6bba -> test 44b6, and the
reverse); replacement policy per source node: keep the stack's edge if its score >= t_keep,
else move to the best-scoring free candidate if its score >= t_add; scored with the
official metric on the test embryo's films.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from d65_e_variants import our_links  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

FEATS = ["dz", "dy", "dx", "dist", "res_cons", "cons_mag", "rank_ab", "rank_ba", "n_cand_a", "n_cand_b",
         "is_stack", "is_ours", "a_outdeg", "b_indeg", "a_age", "b_fwd", "shift_mag", "res_shift", "frozen", "dist2_a", "dist2_b"]


def build_film(ds: str, tzyx, e, R: float = 8.0, k: int = 12, shifts=None, frozen_t=None, with_labels=True):
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
    succ = defaultdict(list); pred = {}
    for s, d in e: succ[int(s)].append(int(d)); pred[int(d)] = int(s)
    stack_edges = {(int(s), int(d)) for s, d in e}
    ours, _ = our_links(tzyx)
    age = np.zeros(n, np.int32); fwd = np.zeros(n, np.int32)
    for t in sorted(by_t):
        for i in by_t[t]: age[i] = age[pred[i]] + 1 if i in pred else 0
    for t in sorted(by_t, reverse=True):
        for i in by_t[t]: fwd[i] = (max(fwd[s] for s in succ[i]) + 1) if succ[i] else 0
    # labels
    # labels per SOURCE node: if a is matched to a GT node whose successors are ALL matched, then the
    # true successor set T_a is known and every candidate (a, b) is labelled 1 if b in T_a else 0.
    true_succ = {}
    if with_labels:
        pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
        ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
        p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
        g2p = {g: p for p, g in p2g.items()}
        gsucc = defaultdict(list)
        for r in gt_g.edge_attrs().iter_rows(named=True): gsucc[int(r["source_id"])].append(int(r["target_id"]))
        for a, ga in p2g.items():
            kids = gsucc.get(ga, [])
            if kids and all(gk in g2p for gk in kids):
                true_succ[a] = {g2p[gk] for gk in kids}
    rows = []
    for t in sorted(by_t):
        A = np.array(by_t[t]); B = np.array(by_t.get(t + 1, []))
        if len(A) == 0 or len(B) == 0: continue
        pa, pb = pos[A], pos[B]; ta, tb = cKDTree(pa), cKDTree(pb)
        # consensus motion of a's k nearest nodes with stack edges
        has_edge = np.array([len(succ[int(a)]) >= 1 for a in A]); disp = np.zeros((len(A), 3))
        for i, a in enumerate(A):
            if has_edge[i]: disp[i] = pos[succ[int(a)][0]] - pos[a]
        cons = np.zeros((len(A), 3))
        if has_edge.sum() >= 3:
            te = cKDTree(pa[has_edge]); de = disp[has_edge]
            _, nb = te.query(pa, k=min(k, int(has_edge.sum())))
            nb = np.atleast_2d(nb)
            cons = np.median(de[nb], axis=1)
        v = shifts[t] if (shifts is not None and t < len(shifts)) else np.zeros(3)
        smag = float(np.linalg.norm(v)); fro = int(frozen_t is not None and t in frozen_t)
        n5a = np.array([len(x) for x in ta.query_ball_point(pa, 5.0)]) - 1
        n5b = np.array([len(x) for x in tb.query_ball_point(pb, 5.0)]) - 1
        cand = ta.query_ball_point(pa, R) if False else tb.query_ball_point(pa, R)
        # second-nearest distances for ambiguity
        d2a = tb.query(pa, k=2)[0]; d2b = ta.query(pb, k=2)[0]
        for i, a in enumerate(A):
            a = int(a)
            cset = set(int(B[j]) for j in cand[i]) | set(succ[a])
            if not cset: continue
            dists = {b: float(np.linalg.norm(pos[b] - pos[a])) for b in cset}
            order = sorted(cset, key=lambda b: dists[b])
            for rk, b in enumerate(order):
                d = pos[b] - pos[a]
                # rank of a among b's candidates (by distance)
                jb = int(np.where(B == b)[0][0])
                rank_ba = int((np.linalg.norm(pa - pos[b], axis=1) < dists[b]).sum())
                label = (int(b in true_succ[a]) if a in true_succ else -1) if with_labels else -1
                rows.append((ds, t, a, b, float(d[0]), float(d[1]), float(d[2]), dists[b], float(np.linalg.norm(d - cons[i])), float(np.linalg.norm(cons[i])),
                             rk, rank_ba, int(n5a[i]), int(n5b[jb]), int((a, b) in stack_edges), int((a, b) in ours), int(outdeg[a]), int(indeg[b]),
                             int(age[a]), int(fwd[b]), smag, float(np.linalg.norm(d - v)), fro, float(d2a[i, 1] if d2a.ndim > 1 else 99), float(d2b[jb, 1] if d2b.ndim > 1 else 99), label))
    cols = ["dataset", "t", "a", "b"] + FEATS + ["label"]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--out", default=str(ROOT / "work/d66_pairs.parquet"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    sub = pd.read_csv(args.submission)
    stems = sorted(sub.dataset.unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    fz = pd.read_csv(ROOT / "work/d57_frozen_gap.csv"); fz = fz[fz.frozen]
    frozen = {ds: set(g.t.astype(int)) for ds, g in fz.groupby("dataset")}
    parts = []
    for i, ds in enumerate(stems):
        tzyx, e = film_graph(sub, ds)
        sh = np.load(ROOT / f"work/shifts/{ds}.npz")["v"] if (ROOT / f"work/shifts/{ds}.npz").exists() else None
        df = build_film(ds, tzyx, e, shifts=sh, frozen_t=frozen.get(ds, set()))
        parts.append(df)
        print(f"[{i+1}/{len(stems)}] {ds}: {len(df):,} pairs, labelled {int((df.label >= 0).sum()):,} (pos {int((df.label == 1).sum()):,})", flush=True)
    allp = pd.concat(parts, ignore_index=True)
    for c in FEATS: allp[c] = allp[c].astype(np.float32)
    allp.to_parquet(args.out, index=False)
    print("total", len(allp), "labelled", int((allp.label >= 0).sum()), "pos", int((allp.label == 1).sum()), "->", args.out)


if __name__ == "__main__":
    main()
