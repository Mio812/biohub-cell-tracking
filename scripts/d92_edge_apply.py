#!/usr/bin/env python
"""D92 part 3: apply the learned edge veto to the bed's graphs and price it with the official scorer.

For every candidate edge (consensus residual >= 2 um) the out-of-fold model gives P(this edge is a true
positive). Edges below a threshold are removed. Two variants are reported because removing an edge can
also break a division:
  plain    : remove every candidate below the threshold
  keepfork : never remove an edge whose source has two children (those are the M cell's business)
Reported per embryo, and twice: all transitions, and with candidates at frozen/jump transitions left
alone (the artefact-free reading the hidden set actually resembles -- under 2 % of its frames are
artefacts against 13 % here). Registered bar: total >= +0.002, artefact-free >= +0.0015, both embryos
>= +0.001.
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto as fork_veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

M_THETA, M_THETA_V = 0.70, 0.4        # the shipped v6 setting (widez detector)


def one(args):
    sub_path, ds, drops, thetas, m_scores = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    if m_scores is not None:                      # measure ON TOP of what v6 ships: E+ -> J2 -> M -> fork veto
        e, _, _ = add_forks(tzyx, e, m_scores, M_THETA, "orphan")
        e, _ = fork_veto(tzyx, e, m_scores, M_THETA_V, 0.5, "short")
    n = len(tzyx); outdeg = np.bincount(e[:, 0], minlength=n)
    E = [(int(s), int(d)) for s, d in e]
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; r["removed"] = 0; out["base"] = r
    for th in thetas:
        for variant in ("plain", "keepfork", "plain_af", "keepfork_af"):
            af = variant.endswith("_af")
            keep_fork = variant.startswith("keepfork")
            rm = {(s, d) for (s, d), p, bad in drops if p < th and not (keep_fork and outdeg[s] >= 2) and not (af and bad)}
            if not rm:
                rr = dict(out["base"]); rr["removed"] = 0; out[f"{variant}@{th}"] = rr; continue
            e2 = np.array([[s, d] for s, d in E if (s, d) not in rm], dtype=np.int64).reshape(-1, 2)
            rr = score(tzyx, e2, gt); rr["dataset"] = ds; rr["removed"] = len(rm); out[f"{variant}@{th}"] = rr
    return ds, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=str(ROOT / "work/d92/rows_scored.parquet"))
    ap.add_argument("--submission", default=str(ROOT / "work/c_local/submission_EJ87.csv"))
    ap.add_argument("--thetas", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--col", default="p_tp")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--with-m", action="store_true", help="apply M (theta 0.70) + fork veto (0.4) first, i.e. measure on the v6 graph")
    ap.add_argument("--m-scores", default=str(ROOT / "work/d79wz/rows_scored.parquet"))
    args = ap.parse_args()
    msc = {}
    if args.with_m:
        mr = pd.read_parquet(args.m_scores); mr = mr[mr.score_ens.notna()]
        msc = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in mr.groupby("dataset")}
    rows = pd.read_parquet(args.scored); rows = rows[rows[args.col].notna()]
    thetas = [float(x) for x in args.thetas.split(",")]
    jobs = [(args.submission, ds, list(zip(zip(g.src.astype(int), g.dst.astype(int)), g[args.col].astype(float), g.bad.astype(bool))), thetas,
             msc.get(ds) if args.with_m else None)
            for ds, g in rows.groupby("dataset")]
    with Pool(args.workers) as pool:
        res = dict(pool.map(one, jobs))
    films = sorted(res)
    keys = [f"{v}@{t}" for t in thetas for v in ("plain", "keepfork", "plain_af", "keepfork_af")]
    pd.DataFrame([{"policy": k, **res[d][k]} for d in films for k in ["base"] + keys]).to_csv(ROOT / "work/d92_apply.csv", index=False)
    base = {e: summarise([res[d]["base"] for d in films if e == "all" or d.startswith(e)]) for e in ("all", "44b6", "6bba")}
    etp = lambda k: sum(res[d][k]["edge_tp"] for d in films); efp = lambda k: sum(res[d][k]["edge_fp"] for d in films)
    print(f"{len(films)} films, base {base['all']['score']:.5f} (edge TP/FP {etp('base')}/{efp('base')})")
    for k in keys:
        line = f"  {k:16s}"
        for e in ("all", "44b6", "6bba"):
            sel = [d for d in films if e == "all" or d.startswith(e)]
            s = summarise([res[d][k] for d in sel])
            line += f" {e} {s['score'] - base[e]['score']:+.5f}"
        s = summarise([res[d][k] for d in films]); rm = sum(res[d][k]["removed"] for d in films)
        line += (f" | removed {rm:5d}  edge TP {etp(k) - etp('base'):+5d} FP {efp(k) - efp('base'):+5d}"
                 f"  div TP {s['division_tp'] - base['all']['division_tp']:+d} FP {s['division_fp'] - base['all']['division_fp']:+d}")
        print(line)


if __name__ == "__main__":
    main()
