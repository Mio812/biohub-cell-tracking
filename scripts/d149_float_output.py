#!/usr/bin/env python
"""D149: what does the base's final integer rounding cost? Restore the float (V1284-refined) coordinates of detection-derived
nodes from each film's edge_cache npz ('coords' and 'admitted') where exactly one cached coordinate in the same frame rounds
to the output node; other nodes stay integer. Same edges (dl9 stack = J2 graph + deployed M via m_deployed). Score all 199
films pooled, per embryo, integer vs float. Registered rule in docs/FINAL_CHECKLIST.md (D149)."""
from __future__ import annotations

import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from m_deployed import m_deployed  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

SETS = [(ROOT / "work/k953_noE/submission_J87.csv", ROOT / "work/anatomy_k953_out/edge_cache", ROOT / "work/k953_noE/mscores_J_alldata.parquet"),
        (ROOT / "work/k953_nd112/submission_J112.csv", ROOT / "work/anatomy_k953_nd112_out/edge_cache", ROOT / "work/k953_nd112/mscores_J_alldata.parquet")]


def float_map(npz):
    d = np.load(npz); rows = [d["coords"].astype(np.float64)]
    if "admitted" in d and d["admitted"].ndim == 2 and d["admitted"].shape[1] == 4: rows.append(d["admitted"].astype(np.float64))
    c = np.concatenate(rows); m = defaultdict(list)
    for r in c:
        m[(int(round(r[0])), int(np.round(r[1])), int(np.round(r[2])), int(np.round(r[3])))].append(r[1:])
    return m


def one(args):
    ds, path, cache_dir, sc = args
    tz, e = film_graph(pd.read_csv(path), ds); e, _, _ = m_deployed(tz, e, sc)
    fm = float_map(cache_dir / f"{ds}.npz")
    tf = tz.copy(); n_rest = n_amb = 0
    for i in range(len(tz)):
        k = (int(tz[i, 0]), int(round(tz[i, 1])), int(round(tz[i, 2])), int(round(tz[i, 3])))
        hits = fm.get(k, [])
        if len(hits) == 1: tf[i, 1:] = hits[0]; n_rest += 1
        elif len(hits) > 1: n_amb += 1
    gt = ROOT / f"data/train/{ds}.geff"
    ri = score(tz, e, gt); ri["dataset"] = ds; rf = score(tf, e, gt); rf["dataset"] = ds
    return ds, ri, rf, len(tz), n_rest, n_amb


def main() -> None:
    jobs = []
    for path, cache_dir, sp in SETS:
        s = pd.read_parquet(sp); smap = {d: dict(zip(g.node.astype(int), g.p.astype(float))) for d, g in s.groupby("dataset")}
        jobs += [(d, path, cache_dir, smap.get(d, {})) for d in sorted(pd.read_csv(path, usecols=["dataset"]).dataset.unique())]
    with Pool(8) as p: res = p.map(one, jobs)
    n = sum(r[3] for r in res); nr = sum(r[4] for r in res); na = sum(r[5] for r in res)
    print(f"199 films: nodes {n:,}; float restored {nr:,} ({nr / n:.1%}); ambiguous {na:,}; left integer {n - nr:,}")
    films = [r[0] for r in res]; I = {r[0]: r[1] for r in res}; F = {r[0]: r[2] for r in res}
    for g, sel in (("all 199", films), ("44b6", [f for f in films if f.startswith("44b6")]), ("6bba", [f for f in films if f.startswith("6bba")])):
        a = summarise([I[f] for f in sel]); b = summarise([F[f] for f in sel])
        print(f"  {g:8s}: integer {a['score']:.5f} -> float {b['score']:.5f} ({b['score'] - a['score']:+.5f}) | edge TP {sum(I[f]['edge_tp'] for f in sel):,} -> {sum(F[f]['edge_tp'] for f in sel):,}")
    light = set(pd.read_csv(ROOT / "work/d133_badfrac199.csv").query("light").dataset)
    a = summarise([I[f] for f in films if f in light]); b = summarise([F[f] for f in films if f in light])
    print(f"  light 70: integer {a['score']:.5f} -> float {b['score']:.5f} ({b['score'] - a['score']:+.5f})")


if __name__ == "__main__":
    main()
