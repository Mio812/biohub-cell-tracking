#!/usr/bin/env python
"""D88: how far can the fork veto be pushed? Sweep theta_v x theta_kid on the bed (E+ -> J2 -> M at the deployed theta,
then the veto) with the deployed out-of-fold score set. The bed sees the WHOLE cost of a veto (every GT division of the
87 films is scored, so a lost TP shows up) and only part of the benefit (forks at unmatched parents are charged as FP by
the scorer through the cross-component / malformed rules, but the bed's score set covers annotated parents plus a 3%
sample). Registered rule: ship the largest theta_v with division TP loss 0 and bed total not more than 0.0005 below the
current setting (0.1 / 0.5).

  D88_SCORES=work/d79wz/rows_scored.parquet D88_THETA=0.70 python scripts/d88_veto_sweep.py
"""
from __future__ import annotations
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score
from d79_mitosis_apply import add_forks
from d80_fork_veto import veto
from tracking_cellmot.metrics import summarise

THETA_V = [0.1, 0.2, 0.3, 0.4, 0.5]
THETA_KID = [0.5, 0.7]


def one(args):
    ds, scores, theta = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; r["removed"] = 0; out["base"] = r
    e_m, _, _ = add_forks(tzyx, e, scores, theta, "orphan")
    r = score(tzyx, e_m, gt); r["dataset"] = ds; r["removed"] = 0; out["M"] = r
    for tv in THETA_V:
        for tk in THETA_KID:
            e_v, removed = veto(tzyx, e_m, scores, tv, tk, "short")
            r = score(tzyx, e_v, gt); r["dataset"] = ds; r["removed"] = removed; out[f"{tv}/{tk}"] = r
    return ds, out


def main():
    path = ROOT / os.environ.get("D88_SCORES", "work/d79wz/rows_scored.parquet")
    theta = float(os.environ.get("D88_THETA", 0.70))
    rows = pd.read_parquet(path); rows = rows[rows.score_ens.notna()]
    jobs = [(ds, dict(zip(g.node.astype(int), g.score_ens.astype(float))), theta) for ds, g in rows.groupby("dataset")]
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    films = sorted(res)
    print(f"scores {path.name}, M theta {theta}, {len(films)} films")
    keys = ["M"] + [f"{tv}/{tk}" for tv in THETA_V for tk in THETA_KID]
    b = summarise([res[d]["base"] for d in films])
    ref = None
    for k in keys:
        s = summarise([res[d][k] for d in films]); rem = sum(res[d][k]["removed"] for d in films)
        a44 = summarise([res[d][k] for d in films if d.startswith("44b6")]); b44 = summarise([res[d]["base"] for d in films if d.startswith("44b6")])
        a6 = summarise([res[d][k] for d in films if d.startswith("6bba")]); b6 = summarise([res[d]["base"] for d in films if d.startswith("6bba")])
        if k == "0.1/0.5": ref = s["score"]
        mark = "" if ref is None else f"  vs current {s['score'] - ref:+.5f}"
        print(f"  {k:9s} {s['score'] - b['score']:+.5f}  44b6 {a44['score'] - b44['score']:+.5f} 6bba {a6['score'] - b6['score']:+.5f}  "
              f"div TP {s['division_tp'] - b['division_tp']:+d} FP {s['division_fp'] - b['division_fp']:+d}  forks vetoed {rem}{mark}")
    pd.DataFrame([{"policy": k, **res[d][k]} for d in films for k in ["base"] + keys]).to_csv(ROOT / "work/d88_sweep.csv", index=False)


if __name__ == "__main__":
    main()
