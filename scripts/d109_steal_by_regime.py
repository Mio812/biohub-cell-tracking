#!/usr/bin/env python
"""D109: was "steal" closed by the artefact films?

D82 closed the steal policy (take a second daughter that is currently owned by another track) on the whole bed:
+4 division TP for +43 FP. D103 then showed that the extra false forks of a looser policy fall mostly on
artefact-heavy films, which the hidden set barely contains. So steal is re-measured here BY REGIME, in COUNTS
(division TP/FP and edge TP/FP deltas), never as a subset aggregate - a subset aggregate on 29 films inflates
every division-driven difference (the D104 lesson).

Deployed setting: widez out-of-fold scores, theta 0.70, the D100 full fork-score map for the veto (0.4).
Policies from d79_mitosis_apply: orphan (shipped), steal_any, steal_still.
Valued at the hidden density registered in D82: +1 division TP ~ +0.0004, -1 division FP ~ +0.0002, and one
edge TP / FP ~ -1.44e-5 / +1.31e-5 (whole-bed D), so the verdict does not depend on the subset's size.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402

POLICIES = ("orphan", "steal_any", "steal_still")
THETAS = (0.70, 0.85, 0.95)


def one(args):
    ds, cand, full = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    gt = ROOT / f"data/train/{ds}.geff"
    out = {}
    for th in THETAS:
        for pol in POLICIES:
            e_m, added, stolen = add_forks(tzyx, e, cand, th, pol)
            e_v, _ = veto(tzyx, e_m, full, 0.4, 0.5, "short")
            r = score(tzyx, e_v, gt); r["added"] = added; r["stolen"] = stolen
            out[(th, pol)] = r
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
    for th in THETAS:
        print(f"\n== theta {th}: steal minus orphan, in counts, valued at the hidden density")
        for nm, sel in regimes:
            ref = [res[f][(th, 'orphan')] for f in sel]
            for pol in POLICIES[1:]:
                cur = [res[f][(th, pol)] for f in sel]
                dtp = sum(r["division_tp"] for r in cur) - sum(r["division_tp"] for r in ref)
                dfp = sum(r["division_fp"] for r in cur) - sum(r["division_fp"] for r in ref)
                etp = sum(r["edge_tp"] for r in cur) - sum(r["edge_tp"] for r in ref)
                efp = sum(r["edge_fp"] for r in cur) - sum(r["edge_fp"] for r in ref)
                st = sum(r["stolen"] for r in cur)
                val = dtp * V_TP - dfp * V_FP + etp * E_TP - efp * E_FP
                print(f"  {nm:12s} {pol:11s} stolen {st:4d} | div TP {dtp:+3d} FP {dfp:+3d} | edge TP {etp:+4d} FP {efp:+4d} | value {val:+.4f}")


if __name__ == "__main__":
    main()
