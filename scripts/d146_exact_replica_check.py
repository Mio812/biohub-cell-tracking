#!/usr/bin/env python
"""D146: m_deployed() against the deployed M cell's own output, edge for edge, on all 199 films (all-data scores)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph  # noqa: E402
from m_deployed import m_deployed  # noqa: E402
PAIRS = [(ROOT / "work/k953_noE/submission_J87.csv", ROOT / "work/k953_e2e/submission_M87.csv", ROOT / "work/k953_noE/mscores_J_alldata.parquet"),
         (ROOT / "work/k953_nd112/submission_J112.csv", ROOT / "work/k953_nd112/submission_M112.csv", ROOT / "work/k953_nd112/mscores_J_alldata.parquet")]

def one(a):
    ds, jp, mp, sc = a
    tz, e = film_graph(pd.read_csv(jp), ds); tzd, ed = film_graph(pd.read_csv(mp), ds)
    out, _, _ = m_deployed(tz, e, sc)
    A = {(int(x), int(y)) for x, y in out}; B = {(int(x), int(y)) for x, y in ed}
    return ds, len(A ^ B)

if __name__ == "__main__":
    jobs = []
    for jp, mp, sp in PAIRS:
        s = pd.read_parquet(sp); smap = {d: dict(zip(g.node.astype(int), g.p.astype(float))) for d, g in s.groupby("dataset")}
        jobs += [(d, jp, mp, smap.get(d, {})) for d in sorted(pd.read_csv(jp, usecols=["dataset"]).dataset.unique())]
    with Pool(8) as p: r = p.map(one, jobs)
    bad = [(d, n) for d, n in r if n]
    print(f"films edge-identical to the deployed M cell: {len(r) - len(bad)} of {len(r)}; differing: {bad[:10]}")
