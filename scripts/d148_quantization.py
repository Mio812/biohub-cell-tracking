#!/usr/bin/env python
"""D148: what is voxel rounding worth? The live outputs are integer voxels (z step 1.625 um). Upper-bound test: add
uniform +-0.5 voxel noise to the dl9 stack's coordinates (the size of a rounding error) and score all 199 films; if even
that barely moves the score, removing the rounding (were sub-voxel positions available) cannot be worth a submission."""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from m_deployed import m_deployed  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402
J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"

def one(a):
    ds, path, sc, seed = a; tz, e = film_graph(pd.read_csv(path), ds); e, _, _ = m_deployed(tz, e, sc)
    gt = ROOT / f"data/train/{ds}.geff"; rng = np.random.default_rng(seed)
    r0 = score(tz, e, gt); r0["dataset"] = ds; out = [r0]
    for k in range(2):
        tp = tz.copy(); tp[:, 1:] += rng.uniform(-0.5, 0.5, size=(len(tz), 3)); r = score(tp, e, gt); r["dataset"] = ds; out.append(r)
    zo = tz.copy(); zo[:, 1] += rng.uniform(-0.5, 0.5, size=len(tz)); r = score(zo, e, gt); r["dataset"] = ds; out.append(r)
    return out

if __name__ == "__main__":
    s = pd.concat([pd.read_parquet(ROOT / "work/k953_noE/mscores_J_alldata.parquet"), pd.read_parquet(ROOT / "work/k953_nd112/mscores_J_alldata.parquet")])
    smap = {d: dict(zip(g.node.astype(int), g.p.astype(float))) for d, g in s.groupby("dataset")}
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    jobs = [(d, J87, smap.get(d, {}), i) for i, d in enumerate(f87)] + [(d, J112, smap.get(d, {}), 1000 + i) for i, d in enumerate(f112)]
    with Pool(8) as p: res = p.map(one, jobs)
    base = summarise([r[0] for r in res])
    print(f"dl9 stack (deployed M), 199 films: {base['score']:.5f}")
    for k, name in ((1, "+-0.5 voxel all axes, draw 1"), (2, "+-0.5 voxel all axes, draw 2"), (3, "+-0.5 voxel z only")):
        s_ = summarise([r[k] for r in res]); print(f"  {name}: {s_['score']:.5f} ({s_['score'] - base['score']:+.5f})")
