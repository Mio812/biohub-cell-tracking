#!/usr/bin/env python
"""D147: can the private split shake us out of silver? Our edge over the copied 0.953 base is our layers' gain (public read:
0.966 - 0.953 = +0.013). Distribution of that gain on public-like (58) and private-like (141) draws from all 199 GT films
(the hidden set is 199 videos split 58 / 141), dl9 stack vs the k953 base alone, paired on the same draw."""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402
B112 = ROOT / "work/k953_nd112/submission_base112.csv"

def one(ds):
    tz, e = film_graph(pd.read_csv(B112), ds); r = score(tz, e, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds; return r

if __name__ == "__main__":
    cache = ROOT / "work/d147_base112.csv"
    if cache.exists(): b112 = pd.read_csv(cache)
    else:
        films = sorted(pd.read_csv(B112, usecols=["dataset"]).dataset.unique())
        with Pool(8) as p: b112 = pd.DataFrame(p.map(one, films)); b112.to_csv(cache, index=False)
    base = pd.concat([pd.read_csv(ROOT / "work/d118_k953.csv").query("variant == 'k953'"), b112], ignore_index=True)
    stack = pd.read_csv(ROOT / "work/d130_full199.csv").query("setting == '(0.7, 0.4)'")
    B = {r["dataset"]: r for r in base.to_dict("records")}; S = {r["dataset"]: r for r in stack.to_dict("records")}
    films = sorted(set(B) & set(S)); assert len(films) == 199, len(films)
    light = set(pd.read_csv(ROOT / "work/d133_badfrac199.csv").query("light").dataset)
    rng = np.random.default_rng(29); N = 10000
    for name, pool in (("all 199 films", films), ("artefact-light 70 (hidden-like)", [f for f in films if f in light])):
        pub, priv, diff = [], [], []
        for _ in range(N):
            ip = rng.choice(pool, 58); iv = rng.choice(pool, 141)
            gp = summarise([S[f] for f in ip])["score"] - summarise([B[f] for f in ip])["score"]
            gv = summarise([S[f] for f in iv])["score"] - summarise([B[f] for f in iv])["score"]
            pub.append(gp); priv.append(gv); diff.append(gv - gp)
        pub, priv, diff = map(np.array, (pub, priv, diff))
        print(f"{name}: layers' gain public-like {pub.mean():+.4f} ± {pub.std():.4f} | private-like {priv.mean():+.4f} ± {priv.std():.4f} "
              f"| p1 {np.percentile(priv, 1):+.4f} p5 {np.percentile(priv, 5):+.4f} | private - public {diff.mean():+.4f} ± {diff.std():.4f}")
        for thr in (0.0, 0.003, 0.005):
            print(f"      P(private-like gain < {thr:+.3f}) = {(priv < thr).mean():.4f}")
