#!/usr/bin/env python
"""D101: score one anatomy arm against the shipped configuration on the 87 GT films.

Usage:  python scripts/d101_knob_arm.py --arm work/anatomy_det955_out/submission.csv --name det955

Reports the official metric for the arm and for `work/anatomy_out/submission.csv` (the shipped 0.965 /
0.48 configuration), per embryo and split by artefact load, plus the per-film paired difference with its
standard error on a 141-video private-like draw and the probability the sign flips. The registered bar
(D99): a knob ships only when the winning direction is DOWNWARD, the total is >= +0.002 and neither
embryo is below +0.001.
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def one(args):
    sub_path, ds = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds)
    r = score(tzyx, e, ROOT / f"data/train/{ds}.geff")
    r["dataset"] = ds; r["n_nodes"] = len(tzyx); r["n_edges"] = len(e)
    r["bad_frac"] = len(bad_transitions(ds)) / max(int(tzyx[:, 0].max()) + 1, 1)
    return r


def table(rows, films):
    return {e: summarise([r for r in rows if e == "all" or r["dataset"].startswith(e)]) for e in ("all", "44b6", "6bba")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--baseline", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    films = sorted(pd.read_csv(args.arm, usecols=["dataset"]).dataset.unique())
    base_films = set(pd.read_csv(args.baseline, usecols=["dataset"]).dataset.unique())
    films = [f for f in films if f in base_films]
    with Pool(args.workers) as pool:
        arm = pool.map(one, [(args.arm, ds) for ds in films])
        ref = pool.map(one, [(args.baseline, ds) for ds in films])
    A, R = table(arm, films), table(ref, films)
    print(f"{len(films)} films   |   shipped config vs {args.name}")
    for e in ("all", "44b6", "6bba"):
        print(f"  {e:5s} shipped {R[e]['score']:.5f}  {args.name} {A[e]['score']:.5f}   delta {A[e]['score'] - R[e]['score']:+.5f}"
              f"   (adjJ {A[e]['adj_edge_jaccard'] - R[e]['adj_edge_jaccard']:+.5f}, divJ {A[e]['division_jaccard'] - R[e]['division_jaccard']:+.4f})")
    na, nr = sum(r["n_nodes"] for r in arm), sum(r["n_nodes"] for r in ref)
    ea, er = sum(r["n_edges"] for r in arm), sum(r["n_edges"] for r in ref)
    print(f"  nodes {nr:,} -> {na:,} ({(na - nr) / nr:+.2%});  edges {er:,} -> {ea:,} ({(ea - er) / er:+.2%})")
    da = pd.DataFrame(arm).set_index("dataset"); dr = pd.DataFrame(ref).set_index("dataset")
    per = pd.Series([summarise([da.loc[f].to_dict()])["score"] - summarise([dr.loc[f].to_dict()])["score"] for f in films], index=films)
    se = per.std() / np.sqrt(141)
    print(f"  per film: mean {per.mean():+.5f}, sd {per.std():.4f}, up {int((per > 1e-9).sum())} / down {int((per < -1e-9).sum())};"
          f" SE on 141 videos {se:.5f}; P(sign flips on private) {norm.cdf(0, abs(per.mean()), max(se, 1e-9)):.3f}")
    heavy = [f for f in films if dr.loc[f, "bad_frac"] >= 0.05]
    light = [f for f in films if dr.loc[f, "bad_frac"] < 0.05]
    for nm, sel in (("artefact-light", light), ("artefact-heavy", heavy)):
        if not sel: continue
        a2 = summarise([da.loc[f].to_dict() for f in sel]); r2 = summarise([dr.loc[f].to_dict() for f in sel])
        print(f"  {nm:15s} ({len(sel)} films): {a2['score'] - r2['score']:+.5f}")
    tot, e44, e6 = A["all"]["score"] - R["all"]["score"], A["44b6"]["score"] - R["44b6"]["score"], A["6bba"]["score"] - R["6bba"]["score"]
    ok = tot >= 0.002 and e44 >= 0.001 and e6 >= 0.001
    print(f"\n  registered bar (>= +0.002 total, >= +0.001 each embryo, downward direction only): {'PASS' if ok else 'FAIL'}"
          f"  [total {tot:+.5f}, 44b6 {e44:+.5f}, 6bba {e6:+.5f}]")
    pd.DataFrame(arm).to_csv(ROOT / f"work/d101_{args.name}_films.csv", index=False)


if __name__ == "__main__":
    main()
