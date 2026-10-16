#!/usr/bin/env python
"""D121: the rule-compliant K953 candidate (no E) on the bed.

The registered K953 rule admits a layer only if its marginal on the new base is >= 0 on both embryos. D118: E's is
-0.00015 (44b6) / -0.00007 (6bba), so E is out and the compliant stack is 0.953 base -> J2 -> M (widez, 0.70) -> veto 0.4.
Input: work/k953_noE/submission_J87.csv (J2 run locally on the anatomy-k953 base graph, no E before it).
M/veto nodes are re-scored out-of-fold on that graph exactly as in D118. Reported against v6 and against the E-including
stack, per embryo and regime, plus the D120 private-/public-like draws.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d118_k953_bed import one, score_graph  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

J87 = ROOT / "work/k953_noE/submission_J87.csv"


def main() -> None:
    cache = ROOT / "work/k953_noE/mscores_J.parquet"
    if cache.exists(): sc = pd.read_parquet(cache)
    else:
        print("  scoring M/veto nodes on the J graph ...", flush=True)
        sc = score_graph(J87); sc.to_parquet(cache, index=False)
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in sc.groupby("dataset")}
    films = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique())
    jobs = [(ds, {"k953+J": (J87, None), "k953+J+M": (J87, smap.get(ds, {}))}) for ds in films]
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    new = pd.DataFrame([{"variant": k, **res[d][k]} for d in films for k in res[d]])
    new.to_csv(ROOT / "work/d121_k953_noE.csv", index=False)
    t = pd.concat([pd.read_csv(ROOT / "work/d118_k953.csv"), pd.read_csv(ROOT / "work/d120_v6_old_perfilm.csv"), new], ignore_index=True)
    R = {v: {r["dataset"]: r for r in g.to_dict("records")} for v, g in t.groupby("variant")}
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"].to_dict()
    light = [f for f in films if split[f] < 0.05]
    groups = [("all", films), ("44b6", [f for f in films if f.startswith("44b6")]), ("6bba", [f for f in films if f.startswith("6bba")]),
              ("light", light), ("light 44b6", [f for f in light if f.startswith("44b6")]), ("light 6bba", [f for f in light if f.startswith("6bba")])]
    agg = lambda v, sel: summarise([R[v][f] for f in sel])
    ref = {g: agg("v6", sel)["score"] for g, sel in groups}
    print("v6: " + "  ".join(f"{g} {ref[g]:.5f}" for g, _ in groups))
    for v in ("k953", "k953+J", "k953+E+J", "k953+J+M", "k953+E+J+M"):
        line = f"  {v:11s}"
        for g, sel in groups: line += f" | {g} {agg(v, sel)['score'] - ref[g]:+.5f}"
        s = agg(v, films); line += f" | div {s['division_tp']}/{s['division_fp']}/{s['division_fn']}"
        print(line)
    print("  E's marginal after J+M: " + "  ".join(f"{g} {agg('k953+E+J+M', sel)['score'] - agg('k953+J+M', sel)['score']:+.5f}" for g, sel in groups))
    rng = np.random.default_rng(11); N = 6000
    for pool_name, pool in (("all films", films), ("artefact-light", light)):
        pub, priv = [], []
        for _ in range(N):
            out = []
            for n in (58, 141):
                sel = list(rng.choice(pool, size=rng.binomial(n, 87 / 199)))
                out.append(agg("k953+J+M", sel)["score"] - agg("v6", sel)["score"])
            pub.append(out[0]); priv.append(out[1])
        pub, priv = np.array(pub), np.array(priv)
        print(f"  {pool_name:15s} private-like K953(noE) - v6 {priv.mean():+.5f} ± {priv.std():.5f} P(<=0) {(priv <= 0).mean():.3f}"
              f" | public-like {pub.mean():+.5f} ± {pub.std():.5f}")


if __name__ == "__main__":
    main()
