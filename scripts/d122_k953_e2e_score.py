#!/usr/bin/env python
"""D122: consistency check -- the DEPLOYED J/M/C cells run locally on the new base (work/k953_e2e) vs the D121 emulation.

The deployed M uses the all-data ensemble (in-sample for these 87 films), so it should score at or somewhat above the
out-of-fold emulation (k953+J+M in work/d121_k953_noE.csv); a LOWER score would mean the deployed code path differs.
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

SUB = ROOT / "work/k953_e2e/submission_C87.csv"


def one(ds):
    tzyx, e = film_graph(pd.read_csv(SUB), ds)
    r = score(tzyx, e, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds
    return r


def main() -> None:
    films = sorted(pd.read_csv(SUB, usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: rows = pool.map(one, films)
    dep = {r["dataset"]: r for r in rows}
    emu = {r["dataset"]: r for r in pd.read_csv(ROOT / "work/d121_k953_noE.csv").query("variant == 'k953+J+M'").to_dict("records")}
    v6 = {r["dataset"]: r for r in pd.read_csv(ROOT / "work/d120_v6_old_perfilm.csv").query("variant == 'v6'").to_dict("records")}
    for g, sel in (("all", films), ("44b6", [f for f in films if f.startswith("44b6")]), ("6bba", [f for f in films if f.startswith("6bba")])):
        a, b, c = (summarise([d[f] for f in sel]) for d in (dep, emu, v6))
        print(f"  {g:5s}: deployed {a['score']:.5f} (div {a['division_tp']}/{a['division_fp']}/{a['division_fn']}) | "
              f"OOF emulation {b['score']:.5f} (div {b['division_tp']}/{b['division_fp']}/{b['division_fn']}) | v6 {c['score']:.5f}")
    pd.DataFrame(rows).to_csv(ROOT / "work/d122_k953_e2e.csv", index=False)


if __name__ == "__main__":
    main()
