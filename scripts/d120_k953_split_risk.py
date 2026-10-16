#!/usr/bin/env python
"""D120: K953 stack vs v6 on private-like and public-like draws (D89 method), all films and the hidden-like pool.

D118/D119: on the 87 bed films the rebased stack (0.953 base + E + J2 + M + veto) beats v6 by +0.0124 in aggregate,
+0.0029 on artefact-light films, and is 0.0014 below v6 on 44b6 (21 films) -- a deficit that comes from the new
base (base vs base on 44b6 -0.0023), not from our layers (their gain on 44b6 is +0.0181 on the new base vs
+0.0172 on the old). The hidden set is under 2 % artefact frames, so the aggregate is dominated by films unlike it.

Draws (D89): the hidden set is 199 videos split 58 public / 141 private at random; a draw takes Binomial(n, 87/199)
bed films with replacement (hidden division density), so micro-averaged divJ has the target's denominator.
Pools: all 87 films, and the artefact-light films only (bad_frac < 0.05, the hidden-like regime) -- drawn at the
same count, so the pool restriction does not shrink the denominator. Paired: both configs on the same draw.
Also: base vs base and the layers' gain on the light pool, and a 50 % 44b6 stress mix.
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
from tracking_cellmot.metrics import summarise  # noqa: E402

CACHE = ROOT / "work/d120_v6_old_perfilm.csv"


def v6_one(args):
    ds, cand, full = args
    tzyx, e = film_graph(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"), ds)
    e_m, _, _ = add_forks(tzyx, e, cand, 0.70, "orphan")
    e_v, _ = veto(tzyx, e_m, full, 0.4, 0.5, "short")
    r = score(tzyx, e_v, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds; r["variant"] = "v6"
    tz0, e0 = film_graph(pd.read_csv(ROOT / "work/anatomy_out/submission.csv"), ds)
    r0 = score(tz0, e0, ROOT / f"data/train/{ds}.geff"); r0["dataset"] = ds; r0["variant"] = "old"
    return [r, r0]


def per_film_table(films):
    if CACHE.exists(): return pd.read_csv(CACHE)
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    with Pool(8) as pool:
        res = pool.map(v6_one, [(ds, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}) for ds in films])
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(CACHE, index=False)
    return df


def main() -> None:
    k = pd.read_csv(ROOT / "work/d118_k953.csv"); films = sorted(k.dataset.unique())
    t = pd.concat([k, per_film_table(films)], ignore_index=True)
    R = {v: {r["dataset"]: r for r in g.to_dict("records")} for v, g in t.groupby("variant")}
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"].to_dict()
    light = [f for f in films if split[f] < 0.05]
    agg = lambda v, sel: summarise([R[v][f] for f in sel])["score"]
    print(f"films {len(films)}; artefact-light {len(light)} (44b6 {sum(f.startswith('44b6') for f in light)}, "
          f"6bba {sum(f.startswith('6bba') for f in light)})")
    for name, sel in (("all", films), ("light", light),
                      ("light 44b6", [f for f in light if f.startswith("44b6")]), ("light 6bba", [f for f in light if f.startswith("6bba")])):
        print(f"  {name:10s}: base vs base {agg('k953', sel) - agg('old', sel):+.5f} | layers on old {agg('v6', sel) - agg('old', sel):+.5f}"
              f" | layers on new {agg('k953+E+J+M', sel) - agg('k953', sel):+.5f} | K953 stack - v6 {agg('k953+E+J+M', sel) - agg('v6', sel):+.5f}")

    rng = np.random.default_rng(11); N = 6000
    for pool_name, pool in (("all films", films), ("artefact-light", light), ("light, 50% 44b6", None)):
        pub, priv = [], []
        for _ in range(N):
            out = []
            for n in (58, 141):
                m = rng.binomial(n, 87 / 199)
                if pool is None:
                    a = [f for f in light if f.startswith("44b6")]; b = [f for f in light if f.startswith("6bba")]
                    m44 = rng.binomial(m, 0.5)
                    sel = list(rng.choice(a, size=m44)) + list(rng.choice(b, size=m - m44))
                else:
                    sel = list(rng.choice(pool, size=m))
                out.append(agg("k953+E+J+M", sel) - agg("v6", sel))
            pub.append(out[0]); priv.append(out[1])
        pub, priv = np.array(pub), np.array(priv)
        print(f"\n  pool: {pool_name}")
        print(f"    private-like (141): K953 - v6 {priv.mean():+.5f} ± {priv.std():.5f}; p5 {np.percentile(priv, 5):+.5f}; P(<= 0) {(priv <= 0).mean():.3f}")
        print(f"    public-like  (58) : K953 - v6 {pub.mean():+.5f} ± {pub.std():.5f}; p5 {np.percentile(pub, 5):+.5f}; P(<= 0) {(pub <= 0).mean():.3f}")


if __name__ == "__main__":
    main()
