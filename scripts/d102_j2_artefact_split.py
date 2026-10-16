#!/usr/bin/env python
"""D102: is J2's bed gain concentrated on artefact frames?

J2 repairs links across image jumps. The bed carries ~13 % artefact transitions, the hidden set under 2 %,
so before spending a sweep on J2's five never-swept constants it is worth knowing how much of its +0.0085
survives on artefact-light films. Compares work/c_local/submission_E87.csv (E+ only) with
submission_EJ87.csv (E+ then J2), officially, split by artefact load and per embryo.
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
from d73_node_rescue import bad_transitions  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def one(args):
    path, ds = args
    sub = pd.read_csv(path); tzyx, e = film_graph(sub, ds)
    r = score(tzyx, e, ROOT / f"data/train/{ds}.geff")
    r["dataset"] = ds
    r["bad_frac"] = len(bad_transitions(ds)) / max(int(tzyx[:, 0].max()) + 1, 1)
    return r


def main() -> None:
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool:
        E = pool.map(one, [(str(ROOT / "work/c_local/submission_E87.csv"), d) for d in films])
        EJ = pool.map(one, [(str(ROOT / "work/c_local/submission_EJ87.csv"), d) for d in films])
    de = pd.DataFrame(E).set_index("dataset"); dj = pd.DataFrame(EJ).set_index("dataset")
    print(f"J2 on {len(films)} films: {summarise(EJ)['score'] - summarise(E)['score']:+.5f}")
    groups = [("artefact-light (<5%)", [f for f in films if de.loc[f, "bad_frac"] < 0.05]),
              ("artefact-mid (5-15%)", [f for f in films if 0.05 <= de.loc[f, "bad_frac"] < 0.15]),
              ("artefact-heavy (>=15%)", [f for f in films if de.loc[f, "bad_frac"] >= 0.15]),
              ("44b6", [f for f in films if f.startswith("44b6")]),
              ("6bba", [f for f in films if f.startswith("6bba")])]
    for nm, sel in groups:
        if not sel: continue
        a = summarise([dj.loc[f].to_dict() for f in sel]); b = summarise([de.loc[f].to_dict() for f in sel])
        print(f"  {nm:24s} ({len(sel):2d} films): {a['score'] - b['score']:+.5f}"
              f"   (adjJ {a['adj_edge_jaccard'] - b['adj_edge_jaccard']:+.5f}, divJ {a['division_jaccard'] - b['division_jaccard']:+.4f})")
    per = pd.Series([summarise([dj.loc[f].to_dict()])["score"] - summarise([de.loc[f].to_dict()])["score"] for f in films], index=films)
    print(f"  per film: up {int((per > 1e-9).sum())}, down {int((per < -1e-9).sum())}, unchanged {int((per.abs() <= 1e-9).sum())};"
          f" best {per.max():+.4f} ({per.idxmax()}), worst {per.min():+.4f}")
    top5 = per.sort_values(ascending=False).head(5)
    print(f"  the top 5 films carry {top5.sum() / per.sum():.0%} of the net per-film gain")
    pd.DataFrame({"E": [summarise([de.loc[f].to_dict()])["score"] for f in films],
                  "EJ": [summarise([dj.loc[f].to_dict()])["score"] for f in films],
                  "bad_frac": [de.loc[f, "bad_frac"] for f in films]}, index=films).to_csv(ROOT / "work/d102_j2_split.csv")


if __name__ == "__main__":
    main()
