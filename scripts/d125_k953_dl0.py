#!/usr/bin/env python
"""D125: the 0.953 base's DEGRADED mode (every dataset past the repair deadline) against full processing, on the 87 GT films.

Input: work/k953_dl0/submission_base87.csv (anatomy run with BIOHUB_REPAIR_DEADLINE_S = 0) and submission_J87.csv (+ J2, the
deployed cell run locally). M/veto nodes are re-scored out-of-fold on this node set exactly as in D118/D121.
Compared with the full-mode rows (D118 k953, D121 k953+J / k953+J+M) and v6 (D120 cache).

Registered rule (docs/FINAL_CHECKLIST.md, D125, before any number): the K953 ticket becomes a deadline-0 build only if
dl0+J+M >= k953+J+M + 0.002 on the bed total AND neither embryo is below AND artefact-light is not below; otherwise dl9 stays.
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

D = ROOT / "work/k953_dl0"
BASE, J87 = D / "submission_base87.csv", D / "submission_J87.csv"


def main() -> None:
    cache = D / "mscores_J.parquet"
    if cache.exists(): sc = pd.read_parquet(cache)
    else:
        print("  scoring M/veto nodes on the degraded J graph ...", flush=True)
        sc = score_graph(J87); sc.to_parquet(cache, index=False)
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in sc.groupby("dataset")}
    films = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique())
    jobs = [(ds, {"dl0": (BASE, None), "dl0+J": (J87, None), "dl0+J+M": (J87, smap.get(ds, {}))}) for ds in films]
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    new = pd.DataFrame([{"variant": k, **res[d][k]} for d in films for k in res[d]])
    new.to_csv(ROOT / "work/d125_k953_dl0.csv", index=False)
    t = pd.concat([pd.read_csv(ROOT / "work/d118_k953.csv"), pd.read_csv(ROOT / "work/d121_k953_noE.csv"),
                   pd.read_csv(ROOT / "work/d120_v6_old_perfilm.csv"), new], ignore_index=True)
    R = {v: {r["dataset"]: r for r in g.to_dict("records")} for v, g in t.groupby("variant")}
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"].to_dict()
    light = [f for f in films if split[f] < 0.05]
    groups = [("all", films), ("44b6", [f for f in films if f.startswith("44b6")]), ("6bba", [f for f in films if f.startswith("6bba")]),
              ("light", light), ("light44b6", [f for f in light if f.startswith("44b6")]), ("light6bba", [f for f in light if f.startswith("6bba")])]
    agg = lambda v, sel: summarise([R[v][f] for f in sel])
    print("\n  variant       " + " ".join(f"{g:>10s}" for g, _ in groups) + "   div TP/FP/FN (all)")
    for v in ("old", "k953", "dl0", "k953+J", "dl0+J", "v6", "k953+J+M", "dl0+J+M"):
        s = agg(v, films)
        print(f"  {v:12s}  " + " ".join(f"{agg(v, sel)['score']:10.5f}" for _, sel in groups) + f"   {s['division_tp']}/{s['division_fp']}/{s['division_fn']}")
    d = {g: agg("dl0+J+M", sel)["score"] - agg("k953+J+M", sel)["score"] for g, sel in groups}
    print("\n  degraded - full (base alone): " + "  ".join(f"{g} {agg('dl0', sel)['score'] - agg('k953', sel)['score']:+.5f}" for g, sel in groups))
    print("  degraded - full (full stack): " + "  ".join(f"{g} {d[g]:+.5f}" for g, _ in groups))
    ok = d["all"] >= 0.002 and d["44b6"] >= 0 and d["6bba"] >= 0 and d["light"] >= 0
    rng = np.random.default_rng(13); priv = []
    for _ in range(4000):
        sel = list(rng.choice(light, size=rng.binomial(141, 87 / 199)))
        priv.append(agg("dl0+J+M", sel)["score"] - agg("k953+J+M", sel)["score"])
    priv = np.array(priv)
    print(f"  private-like (light pool) degraded - full: {priv.mean():+.5f} ± {priv.std():.5f}, P(<= 0) {(priv <= 0).mean():.3f}")
    print("\nREGISTERED D125 RULE: " + ("PASS -> the K953 ticket becomes a deadline-0 build (submit after 56567153's read)" if ok
                                     else "FAIL -> dl9 (full processing) stays the K953 ticket"))


if __name__ == "__main__":
    main()
