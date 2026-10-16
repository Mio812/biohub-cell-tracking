#!/usr/bin/env python
"""D104: how solid is theta 0.65 over 0.70 on the artefact-light regime?

D103 passed its registered bar: on the 29 artefact-light films (the regime the hidden set is in) theta 0.65
with the deployed veto gives +0.01749 against 0.70's +0.01447, and it is also +0.00065 better on the full
bed. The light subset is small, so this prints what actually moves: the per-film paired difference with its
standard error, the division TP/FP counts, and how many films carry the gain.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def one(args):
    ds, sub_path, cand, full = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    out = {}
    for th in (0.65, 0.70):
        e_m, added, _ = add_forks(tzyx, e, cand, th, "orphan")
        e_v, rm = veto(tzyx, e_m, full, 0.4, 0.5, "short")
        r = score(tzyx, e_v, gt); r["dataset"] = ds; r["added"] = added; r["vetoed"] = rm
        out[th] = r
    return ds, out


def main() -> None:
    sub_path = str(ROOT / "work/c_local/submission_EJ87.csv")
    films = sorted(pd.read_csv(sub_path, usecols=["dataset"]).dataset.unique())
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    with Pool(8) as pool:
        res = dict(pool.map(one, [(ds, sub_path, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}) for ds in films]))
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"].to_dict()
    light = [f for f in films if split[f] < 0.05]
    for nm, sel in (("all 87", films), ("artefact-light 29", light)):
        a = summarise([res[f][0.65] for f in sel]); b = summarise([res[f][0.70] for f in sel])
        per = pd.Series([summarise([res[f][0.65]])["score"] - summarise([res[f][0.70]])["score"] for f in sel], index=sel)
        se141 = per.std() / np.sqrt(141)
        print(f"{nm}: θ0.65 − θ0.70 = {a['score'] - b['score']:+.5f}"
              f"  | div TP {b['division_tp']} → {a['division_tp']}, FP {b['division_fp']} → {a['division_fp']}"
              f"  | forks added {sum(res[f][0.70]['added'] for f in sel)} → {sum(res[f][0.65]['added'] for f in sel)}")
        print(f"    per film: mean {per.mean():+.5f}, sd {per.std():.4f}, up {int((per > 1e-9).sum())}, down {int((per < -1e-9).sum())},"
              f" unchanged {int((per.abs() <= 1e-9).sum())}; SE on 141 videos {se141:.5f};"
              f" P(sign flips) {norm.cdf(0, abs(per.mean()), max(se141, 1e-12)):.3f}")
        nz = per[per.abs() > 1e-9].sort_values(ascending=False)
        if len(nz):
            print(f"    films that move: {', '.join(f'{f.split(chr(95))[0]}…{v:+.4f}' for f, v in nz.items())}")


if __name__ == "__main__":
    main()
