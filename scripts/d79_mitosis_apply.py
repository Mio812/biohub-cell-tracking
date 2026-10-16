#!/usr/bin/env python
"""D79 part 3: turn detector scores into forks on the stack's graph and score with the official metric.

Per film (held-out embryo, cross-embryo scores from rows_scored.parquet):
  parents = single-child nodes p with score >= theta (score column: score_xemb, or score_cv)
  second daughter d2 at t+1 within R um of p, d2 != linked child c, sister distance |d2 - c| in
  [s_min, s_max]:
    policy "orphan": only nodes with no predecessor;
    policy "steal":  orphans first, else a node owned by q where |q - d2| <= steal_um (a near-duplicate
                     detection of the daughter at frame t) and q is not a fork; q -> d2 is removed.
  nearest such d2 to p wins; one fork per parent; a d2 is used once.
Scored per film with the official metric; per embryo; theta grid reported (pre-declared choice =
the theta at which the TRAINING embryo's CV precision among annotated nodes is 0.3, when available).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

R_UM, S_MIN, S_MAX, STEAL_UM = 12.0, 4.0, 16.0, 3.0


def add_forks(tzyx, e, node_scores: dict, theta: float, policy: str):
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    outdeg = np.bincount(e[:, 0], minlength=n); pred = {int(d): int(s) for s, d in e}
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {}
    E = {(int(s), int(d)) for s, d in e}; used = set(); added = 0; stolen = 0
    parents = sorted([(sc, p) for p, sc in node_scores.items() if sc >= theta and outdeg[p] == 1], reverse=True)
    for sc, p in parents:
        t = int(t_all[p]); c = succ[p][0]
        if t + 1 not in trees:
            ids = np.array(by_t.get(t + 1, [])); trees[t + 1] = (ids, cKDTree(pos[ids]) if len(ids) else None)
        ids, tree = trees[t + 1]
        if tree is None: continue
        cand = tree.query_ball_point(pos[p], R_UM)
        best = None
        for j in cand:
            d2 = int(ids[j])
            if d2 == c or d2 in used: continue
            sis = float(np.linalg.norm(pos[d2] - pos[c]))
            if not (S_MIN <= sis <= S_MAX): continue
            dist = float(np.linalg.norm(pos[d2] - pos[p]))
            q = pred.get(d2)
            if q is None:
                key = (0, dist)
            elif policy == "steal" and outdeg[q] == 1 and float(np.linalg.norm(pos[q] - pos[d2])) <= STEAL_UM:
                key = (1, dist)
            elif policy == "steal_any" and outdeg[q] == 1:
                key = (1, dist)                       # any owned node; orphans still preferred
            elif policy == "steal_still" and outdeg[q] == 1 and float(np.linalg.norm(pos[q] - pos[d2])) <= 0.5 * dist:
                key = (1, dist)                       # the owner sits where d2 is (stationary owner), p is far
            elif policy == "steal_only" and outdeg[q] == 1:
                key = (0, dist)                       # owned and orphans on equal footing (nearest wins)
            else:
                continue
            if best is None or key < best[0]: best = (key, d2, q)
        if best is None: continue
        (_, d2, q) = best
        if q is not None: E.discard((q, d2)); stolen += 1
        E.add((p, d2)); used.add(d2); added += 1
    return np.array(sorted(E), dtype=np.int64).reshape(-1, 2), added, stolen


def one(args):
    sub_path, ds, scores, thetas, policies, exclude_bad = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    if exclude_bad:
        from d73_node_rescue import bad_transitions
        bad = bad_transitions(ds); t_all = tzyx[:, 0].astype(int)
        scores = {p: sc for p, sc in scores.items() if int(t_all[p]) not in bad}
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; r["added"] = 0; r["stolen"] = 0; out["base"] = r
    for pol in policies:
        for th in thetas:
            e2, added, stolen = add_forks(tzyx, e, scores, th, pol)
            r = score(tzyx, e2, gt); r["dataset"] = ds; r["added"] = added; r["stolen"] = stolen; out[f"{pol}@{th}"] = r
    return ds, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--scored", default=str(ROOT / "work/d79/rows_scored.parquet"))
    ap.add_argument("--score-col", default="score_xemb")
    ap.add_argument("--thetas", default="0.5,0.7,0.9,0.97")
    ap.add_argument("--policies", default="orphan,steal")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exclude-bad", action="store_true", help="skip parents at frozen/jump transitions (artefact-free reading)")
    args = ap.parse_args()
    rows = pd.read_parquet(args.scored); rows = rows[rows[args.score_col].notna()]
    thetas = [float(x) for x in args.thetas.split(",")]; policies = args.policies.split(",")
    films = sorted(rows.dataset.unique())
    jobs = [(args.submission, ds, dict(zip(g.node.astype(int), g[args.score_col].astype(float))), thetas, policies, args.exclude_bad) for ds, g in rows.groupby("dataset")]
    with Pool(args.workers) as pool:
        res = dict(pool.map(one, jobs))
    keys = ["base"] + [f"{p}@{t}" for p in policies for t in thetas]
    df = pd.DataFrame([{"policy": k, **res[ds][k]} for ds in films for k in keys]); df.to_csv(ROOT / "work/d79_apply.csv", index=False)
    for emb in ("44b6", "6bba", "all"):
        sel = [d for d in films if emb == "all" or d.startswith(emb)]
        if not sel: continue
        base = summarise([res[d]["base"] for d in sel])
        print(f"\n{emb}: {len(sel)} films, base {base['score']:.5f} (divJ {base['division_jaccard']:.4f}, div TP/FP/FN {base['division_tp']}/{base['division_fp']}/{base['division_fn']})")
        for k in keys[1:]:
            s = summarise([res[d][k] for d in sel]); added = sum(res[d][k]["added"] for d in sel); stolen = sum(res[d][k]["stolen"] for d in sel)
            etp = sum(res[d][k]["edge_tp"] for d in sel) - sum(res[d]["base"]["edge_tp"] for d in sel); efp = sum(res[d][k]["edge_fp"] for d in sel) - sum(res[d]["base"]["edge_fp"] for d in sel)
            print(f"  {k:12s} {s['score']-base['score']:+.5f}  divJ {s['division_jaccard']-base['division_jaccard']:+.4f} (div TP {s['division_tp']-base['division_tp']:+d} FP {s['division_fp']-base['division_fp']:+d})  "
                  f"adjJ {s['adj_edge_jaccard']-base['adj_edge_jaccard']:+.5f} (edge TP {etp:+d} FP {efp:+d})  forks added {added} (stolen {stolen})")


if __name__ == "__main__":
    main()
