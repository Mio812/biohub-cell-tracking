#!/usr/bin/env python
"""D149b: the dl9 stack with FLOAT node coordinates (the base's writer no longer rounds) vs the shipped INTEGER stack, on the
87 division films. Float graph: anatomy-k953-f87 -> J2 (deployed cell, locally) -> M re-scored out-of-fold on the float graph
-> m_deployed(0.70 / 0.4 / 0.5). Integer graph: the D121 J2 graph with its out-of-fold scores, same m_deployed.
Registered bar (docs/FINAL_CHECKLIST.md, D149b): >= +0.0015 pooled over the 87 films, neither embryo lower, the 29
artefact-light films not lower."""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d118_k953_bed import score_graph  # noqa: E402
from m_deployed import m_deployed  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

JI = ROOT / "work/k953_noE/submission_J87.csv"; SI = ROOT / "work/k953_noE/mscores_J.parquet"
JF = ROOT / "work/k953_f87/submission_J87f.csv"; SF = ROOT / "work/k953_f87/mscores_J87f.parquet"


def one(args):
    ds, path, sc = args
    tz, e = film_graph(pd.read_csv(path), ds); e, na, nd = m_deployed(tz, e, sc)
    r = score(tz, e, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds
    frac = float((np.abs(tz[:, 1:] - np.round(tz[:, 1:])) > 1e-6).any(axis=1).mean())
    return ds, r, frac


def main() -> None:
    if not SF.exists():
        print("  scoring M/veto nodes out-of-fold on the float graph ...", flush=True)
        score_graph(JF).to_parquet(SF, index=False)
    out = {}
    for tag, path, sp in (("integer", JI, SI), ("float", JF, SF)):
        s = pd.read_parquet(sp); smap = {d: dict(zip(g.node.astype(int), g.p.astype(float))) for d, g in s.groupby("dataset")}
        films = sorted(pd.read_csv(path, usecols=["dataset"]).dataset.unique())
        with Pool(8) as p: res = p.map(one, [(d, path, smap.get(d, {})) for d in films])
        out[tag] = {d: r for d, r, _ in res}
        print(f"  {tag}: {len(films)} films, share of nodes with a non-integer coordinate {np.mean([f for _, _, f in res]):.1%}")
    films = sorted(set(out["integer"]) & set(out["float"]))
    light = set(pd.read_csv(ROOT / "work/d133_badfrac199.csv").query("light").dataset)
    groups = [("all 87", films), ("44b6", [f for f in films if f.startswith("44b6")]), ("6bba", [f for f in films if f.startswith("6bba")]),
              ("light 29", [f for f in films if f in light])]
    d = {}
    for g, sel in groups:
        a = summarise([out["integer"][f] for f in sel]); b = summarise([out["float"][f] for f in sel]); d[g] = b["score"] - a["score"]
        print(f"  {g:9s}: integer {a['score']:.5f} -> float {b['score']:.5f} ({d[g]:+.5f}) | edge TP {sum(out['integer'][f]['edge_tp'] for f in sel):,} -> "
              f"{sum(out['float'][f]['edge_tp'] for f in sel):,} | div {a['division_tp']}/{a['division_fp']} -> {b['division_tp']}/{b['division_fp']}")
    ok = d["all 87"] >= 0.0015 and d["44b6"] >= 0 and d["6bba"] >= 0 and d["light 29"] >= 0
    print("\nREGISTERED D149b BAR: " + ("PASS -> build c-m-j-k953-dl9f and ask the user before submitting" if ok else "FAIL -> nothing changes"))


if __name__ == "__main__":
    main()
