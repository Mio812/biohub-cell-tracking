#!/usr/bin/env python
"""D85: private-like bootstrap of v4 (wide-field M at theta 0.80 + veto) against v3 (narrow-field M at 0.85 + veto) and
the base, per film on the E+ -> J2 graphs of the 87 GT films with out-of-fold scores (same method as D81).
Writes work/d85_perfilm.csv."""
from __future__ import annotations
import os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score
from d79_mitosis_apply import add_forks
from d80_fork_veto import veto
from tracking_cellmot.metrics import summarise


def one(args):
    ds, sn, sw = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    b = score(tzyx, e, gt)
    em, _, _ = add_forks(tzyx, e, sn, float(os.environ.get("D85_LO_THETA", 0.85)), "orphan"); ev, _ = veto(tzyx, em, sn, 0.1, 0.5, "short"); v3 = score(tzyx, ev, gt)
    em, _, _ = add_forks(tzyx, e, sw, float(os.environ.get("D85_HI_THETA", 0.80)), "orphan"); ev, _ = veto(tzyx, em, sw, 0.1, 0.5, "short"); v4 = score(tzyx, ev, gt)
    return ds, b, v3, v4


def main():
    rn = pd.read_parquet(ROOT / "work/d79/rows_scored.parquet"); rw = pd.read_parquet(ROOT / os.environ.get("D85_HI", "work/d79w/rows_scored.parquet")); rn = pd.read_parquet(ROOT / os.environ.get("D85_LO", "work/d79/rows_scored.parquet"))
    jobs = []
    for ds, g in rn.groupby("dataset"):
        gw = rw[rw.dataset == ds]
        jobs.append((ds, dict(zip(g.node.astype(int), g.score_ens.astype(float))), dict(zip(gw.node.astype(int), gw.score_ens.astype(float)))))
    with Pool(8) as pool: res = pool.map(one, jobs)
    films = [r[0] for r in res]; B = {r[0]: r[1] for r in res}; V3 = {r[0]: r[2] for r in res}; V4 = {r[0]: r[3] for r in res}
    rows = [{"policy": k, "dataset": ds, **d[ds]} for ds in films for k, d in (("base", B), ("v3", V3), ("v4", V4))]
    pd.DataFrame(rows).to_csv(ROOT / "work/d85_perfilm.csv", index=False)
    emb = np.array([f[:4] for f in films]); rng = np.random.default_rng(0)

    def boot(lo, hi, k_of=None, n=4000):
        g = []
        for _ in range(n):
            k = rng.binomial(141, 87 / 199); idx = rng.integers(0, len(films), size=k) if k_of is None else rng.choice(k_of, size=k)
            g.append(summarise([hi[films[i]] for i in idx])["score"] - summarise([lo[films[i]] for i in idx])["score"])
        return np.array(g)

    for name, lo, hi in (("v3 vs base", B, V3), ("v4 vs base", B, V4), ("v4 vs v3", V3, V4)):
        g = boot(lo, hi); line = f"{name:12s} private-like sets: mean {g.mean():+.4f} sd {g.std():.4f} p5 {np.percentile(g, 5):+.4f} P(<=0) {(g <= 0).mean():.3f}"
        for e in ("44b6", "6bba"):
            gg = boot(lo, hi, np.where(emb == e)[0], 2000); line += f" | all-{e}-like {gg.mean():+.4f} P(<=0) {(gg <= 0).mean():.3f}"
        print(line)
    d = pd.Series([summarise([V4[f]])["score"] - summarise([V3[f]])["score"] for f in films], index=films)
    print(f"v4 - v3 per film: mean {d.mean():+.5f} min {d.min():+.5f} ({d.idxmin()}) max {d.max():+.5f}; films < -0.001: {(d < -0.001).sum()}, < -0.003: {(d < -0.003).sum()}, > 0: {(d > 0).sum()}, < 0: {(d < 0).sum()}")
    s3 = summarise([V3[f] for f in films]); s4 = summarise([V4[f] for f in films]); sb = summarise([B[f] for f in films])
    print(f"bed: base {sb['score']:.5f}  v3 {s3['score'] - sb['score']:+.5f} (div {s3['division_tp']}/{s3['division_fp']})  v4 {s4['score'] - sb['score']:+.5f} (div {s4['division_tp']}/{s4['division_fp']})")
    tp3, fp3 = s3["division_tp"], s3["division_fp"]; tp4, fp4 = s4["division_tp"], s4["division_fp"]

    def priv(tp, fp):   # hidden-density projection: TP scale with GT divisions (106 private vs 151 bed), FP forks with films (141 vs 87)
        TP = 16 + (tp - 23) * 106 / 151; FP = 80 + (fp - 49) * 141 / 87; FN = 106 - TP
        return TP / (TP + FP + FN)

    print(f"hidden-density divJ: v3 {priv(tp3, fp3):.3f} v4 {priv(tp4, fp4):.3f} -> v4 - v3 ~ {0.1 * (priv(tp4, fp4) - priv(tp3, fp3)):+.4f} private")


if __name__ == "__main__":
    main()
