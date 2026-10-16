#!/usr/bin/env python
"""D132: the deployed M and C cells on the 112 no-division films (after work/run_d130.sh), and J2's effect there.

Reads work/k953_nd112/{submission_base112, submission_J112, submission_M112, submission_C112}.csv (M and C are the deployed
cells run locally by work/run_d132.sh) and scores each on the 112 films: edge J, division FP (all FP here), node ratio.
Also reports how many videos C flagged (a false alarm on unseen films would replace a good video with our fallback).
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402
D = ROOT / "work/k953_nd112"
STAGES = {"base": D / "submission_base112.csv", "+J": D / "submission_J112.csv", "+J+M(deployed)": D / "submission_M112.csv", "+J+M+C": D / "submission_C112.csv"}

def one(args):
    ds, = args; out = {}
    for k, p in STAGES.items():
        tz, e = film_graph(pd.read_csv(p), ds); r = score(tz, e, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds; out[k] = r
    return ds, out

def main():
    films = sorted(pd.read_csv(STAGES["base"], usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = dict(pool.map(one, [(ds,) for ds in films]))
    for emb in ("all", "44b6", "6bba"):
        sel = [f for f in films if emb == "all" or f.startswith(emb)]
        line = f"{emb:4s} ({len(sel):3d}):"
        for k in STAGES:
            s = summarise([res[f][k] for f in sel]); line += f" | {k} {s['score']:.5f} (divFP {s['division_fp']})"
        print(line)
    j = pd.DataFrame([{"dataset": f, "dTP": res[f]["+J"]["edge_tp"] - res[f]["base"]["edge_tp"], "dFP": res[f]["+J"]["edge_fp"] - res[f]["base"]["edge_fp"]} for f in films])
    print(f"J2 on the 112: edge TP {j.dTP.sum():+d}, FP {j.dFP.sum():+d}; films where J2 loses: {int(((j.dTP - j.dFP) < 0).sum())}")

if __name__ == "__main__":
    main()
