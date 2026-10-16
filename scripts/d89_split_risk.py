#!/usr/bin/env python
"""D89: how much of a public read is split luck, and how broad is the gain?

Three questions, all answered on the bed (87 GT films, out-of-fold scores, E+ -> J2 graphs):

1. TRAVEL TEST (the project's registered instrument): per film, how many films improve, how much of the net
   gain the top five carry. A gain carried by a handful of films measurably did not travel in this competition.
2. PUBLIC-LIKE vs PRIVATE-LIKE DRAWS: the hidden set is 199 videos split 58 public / 141 private at random, so
   a public read and the private score are two disjoint draws of the same quantity. Drawing 58-film and
   141-film sets with the hidden division density (a film is division-bearing with probability 87/199) gives
   the sampling distribution of each and of their DIFFERENCE -- i.e. how much of an observed public step can be
   split luck rather than the layer.
3. SELECTION MARGIN: the sd of the difference between two candidates on a 58-film draw. A public gap smaller
   than this between two of our own candidates is noise, and picking the larger one is selection bias.

Configs compared: base -> v3 (narrow field, M theta 0.85 + veto 0.1) -> v4 (wide, 0.80) -> v5 (widez, 0.70),
plus v6 (widez, 0.70, veto 0.4 = the D88 setting).
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score
from d79_mitosis_apply import add_forks
from d80_fork_veto import veto
from tracking_cellmot.metrics import summarise

CONFIGS = {"v3": ("narrow", 0.85, 0.1), "v4": ("wide", 0.80, 0.1), "v5": ("widez", 0.70, 0.1), "v6": ("widez", 0.70, 0.4)}
PARQUET = {"narrow": "work/d79/rows_scored.parquet", "wide": "work/d79w/rows_scored.parquet", "widez": "work/d79wz/rows_scored.parquet"}


def one(args):
    ds, scoremaps = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    out = {"base": score(tzyx, e, gt)}
    for name, (field, th, tv) in CONFIGS.items():
        sc = scoremaps[field]
        e_m, _, _ = add_forks(tzyx, e, sc, th, "orphan")
        e_v, _ = veto(tzyx, e_m, sc, tv, 0.5, "short")
        out[name] = score(tzyx, e_v, gt)
    for k in out: out[k]["dataset"] = ds
    return ds, out


def main():
    rows = {f: pd.read_parquet(ROOT / p) for f, p in PARQUET.items()}
    films = sorted(rows["narrow"].dataset.unique())
    jobs = []
    for ds in films:
        maps = {f: dict(zip(r[r.dataset == ds].node.astype(int), r[r.dataset == ds].score_ens.astype(float))) for f, r in rows.items()}
        jobs.append((ds, maps))
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    pd.DataFrame([{"policy": k, **res[d][k]} for d in films for k in ["base"] + list(CONFIGS)]).to_csv(ROOT / "work/d89_perfilm.csv", index=False)
    names = list(CONFIGS)

    print("1. TRAVEL TEST (per-film score deltas vs base)")
    per = {}
    sb = {d: summarise([res[d]["base"]]) ["score"] for d in films}
    for k in names:
        d = pd.Series([summarise([res[f][k]])["score"] - sb[f] for f in films], index=films)
        per[k] = d
        pos = d[d > 1e-9]; net = d.sum(); top5 = d.sort_values(ascending=False).head(5).sum()
        print(f"  {k}: films up {len(pos)}, down {(d < -1e-9).sum()}, unchanged {(d.abs() <= 1e-9).sum()}; "
              f"top-5 films carry {top5 / net:.1%} of the net per-film gain; worst film {d.min():+.4f}")

    print("\n2. PUBLIC-LIKE (58) vs PRIVATE-LIKE (141) DRAWS, hidden division density")
    rng = np.random.default_rng(7)
    idx = np.arange(len(films))
    N = 6000
    draws = {k: {"pub": [], "priv": [], "diff": []} for k in names}
    for _ in range(N):
        kpub = rng.binomial(58, 87 / 199); kpriv = rng.binomial(141, 87 / 199)
        ipub = rng.choice(idx, size=kpub); ipriv = rng.choice(idx, size=kpriv)
        bpub = summarise([res[films[i]]["base"] for i in ipub])["score"]; bpriv = summarise([res[films[i]]["base"] for i in ipriv])["score"]
        for k in names:
            gp = summarise([res[films[i]][k] for i in ipub])["score"] - bpub
            gv = summarise([res[films[i]][k] for i in ipriv])["score"] - bpriv
            draws[k]["pub"].append(gp); draws[k]["priv"].append(gv); draws[k]["diff"].append(gp - gv)
    for k in names:
        p = np.array(draws[k]["pub"]); v = np.array(draws[k]["priv"]); d = np.array(draws[k]["diff"])
        print(f"  {k}: public-like gain {p.mean():+.4f} ± {p.std():.4f}; private-like {v.mean():+.4f} ± {v.std():.4f}; "
              f"public − private {d.mean():+.5f} ± {d.std():.4f} (p5 {np.percentile(d, 5):+.4f}, p95 {np.percentile(d, 95):+.4f}); "
              f"P(private gain ≤ 0) {(v <= 0).mean():.3f}")

    print("\n3. SELECTION MARGIN: candidate differences on one 58-film draw")
    for a, b in (("v4", "v3"), ("v5", "v3"), ("v5", "v4"), ("v6", "v5")):
        d = np.array(draws[a]["pub"]) - np.array(draws[b]["pub"])
        print(f"  {a} − {b} on a public-like draw: {d.mean():+.5f} ± {d.std():.4f}  (|difference| < {1.0 * d.std():.4f} is within one sd of split noise)")


if __name__ == "__main__":
    main()
