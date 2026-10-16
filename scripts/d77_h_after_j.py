#!/usr/bin/env python
"""D77: H's marginal value once J2 is in the chain. Official metric on the 87 GT films for the local
cell outputs E+ (submission_E87), E+ -> J2 (EJ87) and E+ -> H -> J2 (EHJ87); per embryo and per
artefact load (films with < 5 vs >= 5 frozen/jump transitions)."""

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

FILES = {"E+": "submission_E87.csv", "E+J2": "submission_EJ87.csv", "E+HJ2": "submission_EHJ87.csv", "E+H": "submission_EH87.csv"}


def one(args):
    ds, paths = args
    out = {}
    for k, p in paths.items():
        sub = pd.read_csv(p); tzyx, e = film_graph(sub, ds)
        r = score(tzyx, e, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds; r["n_edges"] = len(e); r["score"] = summarise([r])["score"]; out[k] = r
    return ds, out


def main() -> None:
    paths = {k: str(ROOT / "work/c_local" / v) for k, v in FILES.items() if (ROOT / "work/c_local" / v).exists()}
    stems = sorted(pd.read_csv(paths["E+"], usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool:
        res = dict(pool.map(one, [(ds, paths) for ds in stems]))
    df = pd.DataFrame([{"policy": k, **r} for ds in stems for k, r in res[ds].items()]); df.to_csv(ROOT / "work/d77_h_after_j.csv", index=False)
    bad = {ds: len(bad_transitions(ds)) for ds in stems}
    groups = {"all": stems, "44b6": [d for d in stems if d.startswith("44b6")], "6bba": [d for d in stems if d.startswith("6bba")],
              "artefact-light (< 5)": [d for d in stems if bad[d] < 5], "artefact-heavy (>= 5)": [d for d in stems if bad[d] >= 5]}
    for g, sel in groups.items():
        line = f"{g:24s} n={len(sel):2d}"
        ref = summarise([res[d]["E+"] for d in sel])["score"]
        for k in paths:
            s = summarise([res[d][k] for d in sel])["score"]
            per = np.array([res[d][k]["score"] - res[d]["E+"]["score"] for d in sel])
            line += f" | {k} {s:.5f} ({s-ref:+.5f}; films +/- {int((per > 0).sum())}/{int((per < 0).sum())})"
        print(line)
    # the marginal of H given J2, per film
    per = np.array([res[d]["E+HJ2"]["score"] - res[d]["E+J2"]["score"] for d in stems])
    print(f"\nH given J2: per-film mean {per.mean():+.5f} sd {per.std(ddof=1):.4f}; films +/-: {int((per > 0).sum())}/{int((per < 0).sum())}; worst {per.min():+.4f} best {per.max():+.4f}")


if __name__ == "__main__":
    main()
