#!/usr/bin/env python
"""D110: "swap" instead of "steal" for owned second daughters.

Steal (take d2 from its current parent q) is negative in every artefact regime (D109): it leaves q without a
successor and is usually wrong. D91 found the stack's mislinks are PERMUTATIONS, not gaps: when a correct
target is claimed, the claiming edge is itself false 95 % of the time. So when the high-scoring parent p's
second daughter d2 is owned by q, the consistent repair is a two-edge swap:

    q -> d2   becomes   p -> d2  and  q -> d2'

where d2' is an ORPHAN at t+1 near q, so q stays connected. If no such d2' exists, nothing is done.

Measured in counts by artefact regime on top of the shipped M (orphan, theta 0.70) + deployed veto (0.4),
valued at the D82 hidden density, so the verdict does not depend on subset size.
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
from biohub.data import SCALE_ARR  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402

R_UM, S_MIN, S_MAX = 12.0, 4.0, 16.0


def swap_forks(tzyx, e, scores, theta, q_gate):
    """After orphan-M, try swaps for high-scoring single-child parents whose second daughter is owned."""
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    E = {(int(s), int(d)) for s, d in e}
    outdeg = np.bincount(e[:, 0], minlength=n)
    pred = {int(d): int(s) for s, d in e}
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {t: (np.array(v), cKDTree(pos[np.array(v)])) for t, v in by_t.items() if len(v)}
    used = set(); swaps = 0
    parents = sorted([(sc, p) for p, sc in scores.items() if sc >= theta and outdeg[p] == 1], reverse=True)
    for sc, p in parents:
        c = succ[p][0]; t = int(t_all[p])
        ids, tree = trees.get(t + 1, (np.array([]), None))
        if tree is None: continue
        best = None
        for j in tree.query_ball_point(pos[p], R_UM):
            d2 = int(ids[j])
            if d2 == c or d2 in used: continue
            q = pred.get(d2)
            if q is None or q == p or outdeg[q] != 1: continue          # only OWNED daughters of a single-child q
            if not (S_MIN <= float(np.linalg.norm(pos[d2] - pos[c])) <= S_MAX): continue
            # q needs a replacement: an orphan at t+1 near where q is, not d2, not already used
            alt = None
            for jj in tree.query_ball_point(pos[q], q_gate):
                d3 = int(ids[jj])
                if d3 in (d2, c) or d3 in used or d3 in pred: continue
                dist = float(np.linalg.norm(pos[d3] - pos[q]))
                if alt is None or dist < alt[0]: alt = (dist, d3)
            if alt is None: continue
            key = float(np.linalg.norm(pos[d2] - pos[p]))
            if best is None or key < best[0]: best = (key, d2, q, alt[1])
        if best is None: continue
        _, d2, q, d3 = best
        E.discard((q, d2)); E.add((p, d2)); E.add((q, d3))
        pred[d2] = p; pred[d3] = q
        used.update((d2, d3)); swaps += 1
    return np.array(sorted(E), dtype=np.int64).reshape(-1, 2), swaps


def one(args):
    ds, cand, full = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    gt = ROOT / f"data/train/{ds}.geff"
    e_m, _, _ = add_forks(tzyx, e, cand, 0.70, "orphan")
    out = {}
    e_v, _ = veto(tzyx, e_m, full, 0.4, 0.5, "short")
    out["ref"] = score(tzyx, e_v, gt); out["ref"]["swaps"] = 0
    for th in (0.85, 0.95):
        for qg in (4.0, 6.0):
            e_s, sw = swap_forks(tzyx, e_m, cand, th, qg)
            e_sv, _ = veto(tzyx, e_s, full, 0.4, 0.5, "short")
            r = score(tzyx, e_sv, gt); r["swaps"] = sw; out[(th, qg)] = r
    return ds, out


def main() -> None:
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"]
    films = sorted(split.index)
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    with Pool(8) as pool:
        res = dict(pool.map(one, [(ds, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}) for ds in films]))
    regimes = [("light <5%", [f for f in films if split[f] < 0.05]),
               ("mid 5-15%", [f for f in films if 0.05 <= split[f] < 0.15]),
               ("heavy >=15%", [f for f in films if split[f] >= 0.15]),
               ("all", films)]
    V_TP, V_FP, E_TP, E_FP = 0.0004, 0.0002, 1.44e-5, 1.31e-5
    for th in (0.85, 0.95):
        for qg in (4.0, 6.0):
            print(f"\n== swap, parent theta {th}, q replacement gate {qg} um (on top of shipped v6)")
            for nm, sel in regimes:
                ref = [res[f]["ref"] for f in sel]; cur = [res[f][(th, qg)] for f in sel]
                dtp = sum(r["division_tp"] for r in cur) - sum(r["division_tp"] for r in ref)
                dfp = sum(r["division_fp"] for r in cur) - sum(r["division_fp"] for r in ref)
                etp = sum(r["edge_tp"] for r in cur) - sum(r["edge_tp"] for r in ref)
                efp = sum(r["edge_fp"] for r in cur) - sum(r["edge_fp"] for r in ref)
                sw = sum(r["swaps"] for r in cur)
                val = dtp * V_TP - dfp * V_FP + etp * E_TP - efp * E_FP
                print(f"  {nm:12s} swaps {sw:4d} | div TP {dtp:+3d} FP {dfp:+3d} | edge TP {etp:+4d} FP {efp:+4d} | value {val:+.4f}")


if __name__ == "__main__":
    main()
