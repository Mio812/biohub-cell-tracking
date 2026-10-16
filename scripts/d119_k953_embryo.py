#!/usr/bin/env python
"""D119: where does K953's 44b6 deficit come from, and is it resolvable on 21 films?

D118: the rebased stack (0.953 base + E + J2 + M + veto) beats v6 by +0.0124 on the bed (6bba +0.0142, artefact-light
+0.0029) but 44b6 is 0.00136 BELOW v6, which fails one of the registered conditions. Two questions:
  1. is the deficit the new BASE on 44b6 (base vs base) or our layers on it (layer gains old vs new)?
  2. per-film paired differences on 44b6 and 6bba, their standard errors on a 141-video private-like draw, and the
     expected private gain for a realistic embryo mix (the hidden set is the same two embryos; training is 71 / 128).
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


def v6_one(args):
    ds, cand, full = args
    tzyx, e = film_graph(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"), ds)
    e_m, _, _ = add_forks(tzyx, e, cand, 0.70, "orphan")
    e_v, _ = veto(tzyx, e_m, full, 0.4, 0.5, "short")
    r = score(tzyx, e_v, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds
    tz0, e0 = film_graph(pd.read_csv(ROOT / "work/anatomy_out/submission.csv"), ds)
    r0 = score(tz0, e0, ROOT / f"data/train/{ds}.geff"); r0["dataset"] = ds
    return ds, r, r0


def main() -> None:
    k = pd.read_csv(ROOT / "work/d118_k953.csv")
    films = sorted(k.dataset.unique())
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    with Pool(8) as pool:
        res = pool.map(v6_one, [(ds, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}) for ds in films])
    v6 = {ds: r for ds, r, _ in res}; old = {ds: r0 for ds, _, r0 in res}
    kv = {v: {r["dataset"]: r for r in k[k.variant == v].to_dict("records")} for v in k.variant.unique()}
    one_score = lambda r: summarise([r])["score"]
    for emb in ("44b6", "6bba"):
        sel = [f for f in films if f.startswith(emb)]
        agg = lambda d: summarise([d[f] for f in sel])["score"]
        print(f"\n== {emb} ({len(sel)} films)")
        print(f"  base vs base : old {agg(old):.5f}  new {agg(kv['k953']):.5f}  -> new base {agg(kv['k953']) - agg(old):+.5f}")
        print(f"  layers on old: +{agg(v6) - agg(old):.5f}   layers on new: +{agg(kv['k953+E+J+M']) - agg(kv['k953']):.5f}")
        print(f"  final        : v6 {agg(v6):.5f}  k953 stack {agg(kv['k953+E+J+M']):.5f}  -> {agg(kv['k953+E+J+M']) - agg(v6):+.5f}")
        per = pd.Series([one_score(kv["k953+E+J+M"][f]) - one_score(v6[f]) for f in sel], index=sel)
        se141 = per.std() / np.sqrt(141)
        print(f"  per film: mean {per.mean():+.5f}, sd {per.std():.4f}, better {int((per > 1e-9).sum())} / worse {int((per < -1e-9).sum())};"
              f" SE on 141 videos {se141:.5f}; P(sign flips) {norm.cdf(0, abs(per.mean()), max(se141, 1e-12)):.3f}")
        worst = per.sort_values().head(3)
        print("  worst films: " + ", ".join(f"{f} {v:+.4f}" for f, v in worst.items()))
    d44 = summarise([kv["k953+E+J+M"][f] for f in films if f.startswith("44b6")])["score"] - summarise([v6[f] for f in films if f.startswith("44b6")])["score"]
    d6 = summarise([kv["k953+E+J+M"][f] for f in films if f.startswith("6bba")])["score"] - summarise([v6[f] for f in films if f.startswith("6bba")])["score"]
    for share in (0.24, 0.36, 0.50, 0.75, 1.00):
        print(f"  private mix with {share:.0%} 44b6 films: expected {share * d44 + (1 - share) * d6:+.5f}")


if __name__ == "__main__":
    main()
