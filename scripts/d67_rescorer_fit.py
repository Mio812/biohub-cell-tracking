#!/usr/bin/env python
"""D67: fit the edge re-scorer cross-embryo and apply it as a replacement policy, scored with
the official metric.

Policy per source node a (single-child sources only; forks untouched):
  s_stack = score of the stack's edge (a -> c) if it exists
  b* = the best-scoring candidate (a -> b) that is FREE: b has no stack predecessor, or its
       predecessor's edge scores below t_keep
  keep the stack's edge if s_stack >= t_keep;
  else if b* exists and score(b*) >= t_add and score(b*) > s_stack: replace (a -> b*), dropping
       b*'s old incoming edge if any;
  else keep the stack's edge (never remove without a replacement: E already does the pure veto).
Thresholds (t_keep, t_add) chosen on the TRAINING embryo by the official metric over a 3x3 grid,
then applied to the test embryo. Both directions reported.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d66_edge_rescorer import FEATS as FEATS_ALL  # noqa: E402
import os
FEATS = [f for f in FEATS_ALL if f not in ("shift_mag", "res_shift", "frozen")] if os.environ.get("R_NO_IMAGE", "1") == "1" else FEATS_ALL
APP = ["peak_a", "mean_a", "contrast_a", "compact_a", "dc_a", "peak_b", "mean_b", "contrast_b", "compact_b", "dc_b", "peak_diff", "compact_diff", "dc_min"]
if os.environ.get("R_APP", "0") == "1": FEATS = FEATS + APP
from tracking_cellmot.metrics import summarise  # noqa: E402


def fit(df):
    m = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=300, l2_regularization=1.0, min_samples_leaf=40, random_state=0)
    lab = df[df.label >= 0]
    m.fit(lab[FEATS].to_numpy(np.float32), lab.label.to_numpy(int)); return m


def apply_policy(tzyx, e, pairs: pd.DataFrame, t_keep: float, t_add: float):
    n = len(tzyx); outdeg = np.bincount(e[:, 0], minlength=n)
    edges = {(int(s), int(d)) for s, d in e}; out_of = defaultdict(set); in_of = {}
    for s, d in edges: out_of[s].add(d); in_of[d] = s
    sc = {(int(a), int(b)): float(p) for a, b, p in zip(pairs.a, pairs.b, pairs.prob)}
    by_a = defaultdict(list)
    for a, b, p in zip(pairs.a, pairs.b, pairs.prob): by_a[int(a)].append((float(p), int(b)))
    changed = 0
    for a, cands in by_a.items():
        if outdeg[a] >= 2: continue
        c = next(iter(out_of[a])) if out_of[a] else None
        s_stack = sc.get((a, c), 0.0) if c is not None else 0.0
        if c is not None and s_stack >= t_keep: continue
        best = None
        for p, b in sorted(cands, reverse=True):
            if b == c: continue
            if p < t_add or p <= s_stack: break
            pre = in_of.get(b)
            if pre is None or sc.get((pre, b), 1.0) < t_keep:
                best = (p, b); break
        if best is None: continue
        p, b = best
        if c is not None: edges.discard((a, c)); in_of.pop(c, None); out_of[a].discard(c)
        pre = in_of.get(b)
        if pre is not None: edges.discard((pre, b)); out_of[pre].discard(b)
        edges.add((a, b)); out_of[a].add(b); in_of[b] = a; changed += 1
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2), changed


def eval_films(sub, films, pairs, t_keep, t_add):
    gt = ROOT / "data/train"; base, rows = [], []; ch = 0
    for ds in films:
        tzyx, e = film_graph(sub, ds); b = score(tzyx, e, gt / f"{ds}.geff"); b["dataset"] = ds; base.append(b)
        e2, c = apply_policy(tzyx, e, pairs[pairs.dataset == ds], t_keep, t_add); ch += c
        r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; rows.append(r)
    B, N = summarise(base), summarise(rows)
    tp = sum(r["edge_tp"] for r in rows) - sum(r["edge_tp"] for r in base); fp = sum(r["edge_fp"] for r in rows) - sum(r["edge_fp"] for r in base)
    per = np.array([r["adj_edge_jaccard"] for r in rows]) - np.array([r["adj_edge_jaccard"] for r in base])
    return N["score"] - B["score"], tp, fp, ch, per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "work/d66_pairs.parquet"))
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    args = ap.parse_args()
    df = pd.read_parquet(args.pairs); sub = pd.read_csv(args.submission)
    df["embryo"] = df.dataset.str[:4]
    lab = df[df.label >= 0]
    print("features:", FEATS)
    print(f"pairs {len(df):,}; labelled {len(lab):,} (pos {int(lab.label.sum()):,}); stack edges labelled {int(((lab.is_stack == 1)).sum()):,} correct {lab[lab.is_stack == 1].label.mean():.3f}")
    for tr, te in (("6bba", "44b6"), ("44b6", "6bba")):
        m = fit(df[df.embryo == tr])
        te_df = df[df.embryo == te].copy(); te_df["prob"] = m.predict_proba(te_df[FEATS].to_numpy(np.float32))[:, 1]
        tl = te_df[te_df.label >= 0]
        auc = roc_auc_score(tl.label, tl.prob); auc_stack = roc_auc_score(tl[tl.is_stack == 1].label, tl[tl.is_stack == 1].prob) if tl[tl.is_stack == 1].label.nunique() > 1 else float("nan")
        print(f"\ntrain {tr} -> test {te}: AUC all {auc:.3f}; AUC on the stack's own edges (is it wrong?) {auc_stack:.3f}")
        # thresholds chosen on the TRAINING embryo (its own films, its own predictions -- in-sample for the model but out-of-sample for the test)
        tr_df = df[df.embryo == tr].copy(); tr_df["prob"] = m.predict_proba(tr_df[FEATS].to_numpy(np.float32))[:, 1]
        tr_films = sorted(tr_df.dataset.unique()); te_films = sorted(te_df.dataset.unique())
        best = None
        for t_keep in (0.3, 0.5, 0.7):
            for t_add in (0.5, 0.7, 0.9):
                d, tp, fp, ch, per = eval_films(sub, tr_films, tr_df, t_keep, t_add)
                print(f"   train-embryo grid t_keep={t_keep} t_add={t_add}: {d:+.5f} (TP {tp:+d} FP {fp:+d}, {ch} changed, worst film {per.min():+.4f})")
                if best is None or d > best[0]: best = (d, t_keep, t_add)
        d, tp, fp, ch, per = eval_films(sub, te_films, te_df, best[1], best[2])
        print(f"   => TEST {te} with t_keep={best[1]} t_add={best[2]}: {d:+.5f}  edgeTP {tp:+d} edgeFP {fp:+d}  changed {ch}  films worse >0.002: {int((per < -0.002).sum())}  min {per.min():+.4f}")


if __name__ == "__main__":
    main()
