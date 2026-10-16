#!/usr/bin/env python
"""D131: is the ANALYSIS code (d79 add_forks + d80 veto, scores from d118 crops) the same function as the DEPLOYED M cell?

Every bed number for M and the veto was computed with the analysis code. The deployed cell has its own crop extraction,
candidate gate and veto. Test: score the 87-film J graph with the deployed all-data ensemble through the analysis crops,
apply add_forks(0.70, orphan) + veto(0.4, kid 0.5, short), and compare edge sets with the deployed cell's own output on the
same input (work/k953_e2e/submission_M87.csv, the M cell run locally with the same weights). Any difference is reported with
the score of the parent involved, to separate threshold-margin noise from a logic difference.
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
from d130_full199 import score_all_data  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

J87 = ROOT / "work/k953_noE/submission_J87.csv"; DEP = ROOT / "work/k953_e2e/submission_M87.csv"


def one(args):
    ds, sc = args
    tz, e = film_graph(pd.read_csv(J87), ds); tzd, ed = film_graph(pd.read_csv(DEP), ds)
    assert len(tz) == len(tzd) and np.allclose(tz, tzd), ds
    e1, _, _ = add_forks(tz, e, sc, 0.70, "orphan"); e2, _ = veto(tz, e1, sc, 0.4, 0.5, "short")
    a = {(int(s), int(d)) for s, d in e2}; b = {(int(s), int(d)) for s, d in ed}
    only_a = sorted(a - b); only_b = sorted(b - a)
    gt = ROOT / f"data/train/{ds}.geff"
    ra = score(tz, e2, gt); ra["dataset"] = ds; rb = score(tz, ed, gt); rb["dataset"] = ds
    detail = [("analysis_only", s, d, sc.get(s)) for s, d in only_a] + [("deployed_only", s, d, sc.get(s)) for s, d in only_b]
    return ds, len(a), len(b), detail, ra, rb


def main() -> None:
    cache = ROOT / "work/k953_noE/mscores_J_alldata.parquet"
    if cache.exists(): s = pd.read_parquet(cache)
    else:
        print("  scoring the 87-film J graph with the deployed all-data ensemble ...", flush=True)
        s = score_all_data(J87); s.to_parquet(cache, index=False)
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in s.groupby("dataset")}
    films = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, [(ds, smap.get(ds, {})) for ds in films])
    n_same = sum(1 for r in res if not r[3]); diffs = [x + (r[0],) for r in res for x in r[3]]
    print(f"films with IDENTICAL edge sets (analysis code vs deployed cell): {n_same} of {len(res)}")
    print(f"differing edges: {len(diffs)} (analysis-only {sum(d[0] == 'analysis_only' for d in diffs)}, deployed-only {sum(d[0] == 'deployed_only' for d in diffs)})")
    for d in diffs[:12]:
        print(f"   {d[4]} {d[0]:14s} {d[1]} -> {d[2]}  parent score {d[3] if d[3] is None else round(d[3], 4)}")
    A = summarise([r[4] for r in res]); B = summarise([r[5] for r in res])
    print(f"official score, 87 films: analysis code {A['score']:.5f} (div {A['division_tp']}/{A['division_fp']}/{A['division_fn']}) | "
          f"deployed cell {B['score']:.5f} (div {B['division_tp']}/{B['division_fp']}/{B['division_fn']})")


if __name__ == "__main__":
    main()
