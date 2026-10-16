#!/usr/bin/env python
"""D81: private-like bootstrap of v3 (M + D80 veto) against v2 (M alone) and the base, same method as the
M bootstrap (141-film sets, 87/199 of them division-bearing, drawn with replacement from the 87 GT films,
out-of-fold 3-seed ensemble scores, E+ -> J2 graphs). Writes work/d81_perfilm.csv."""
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

def one(args):
    sub_path, ds, scores, theta = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; out["base"] = r
    e_m, added, _ = add_forks(tzyx, e, scores, theta, "orphan")
    r = score(tzyx, e_m, gt); r["dataset"] = ds; r["added"] = added; out["M"] = r
    e_v, removed = veto(tzyx, e_m, scores, 0.1, 0.5, "short")
    r = score(tzyx, e_v, gt); r["dataset"] = ds; r["added"] = added; r["removed"] = removed; out["MV"] = r
    return ds, out

def boot(b, m, films, rng, n=4000, k_of=None):
    g = []
    for _ in range(n):
        k = rng.binomial(141, 87 / 199)
        idx = rng.integers(0, len(films), size=k) if k_of is None else rng.choice(k_of, size=k)
        g.append(summarise([m.iloc[i].to_dict() for i in idx])["score"] - summarise([b.iloc[i].to_dict() for i in idx])["score"])
    return np.array(g)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=str(ROOT / "work/d79/rows_scored.parquet"))
    ap.add_argument("--theta", type=float, default=0.85)
    ap.add_argument("--out", default=str(ROOT / "work/d81_perfilm.csv"))
    ap.add_argument("--no-boot", action="store_true")
    args = ap.parse_args()
    rows = pd.read_parquet(args.scored); rows = rows[rows.score_ens.notna()]
    jobs = [(str(ROOT / "work/c_local/submission_EJ87.csv"), ds, dict(zip(g.node.astype(int), g.score_ens.astype(float))), args.theta) for ds, g in rows.groupby("dataset")]
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    films = sorted(res)
    df = pd.DataFrame([{"policy": k, **res[d][k]} for d in films for k in ("base", "M", "MV")]); df.to_csv(args.out, index=False)
    b = df[df.policy == "base"].set_index("dataset").loc[films]; m = df[df.policy == "M"].set_index("dataset").loc[films]; mv = df[df.policy == "MV"].set_index("dataset").loc[films]
    for emb in ("all", "44b6", "6bba"):
        sel = [d for d in films if emb == "all" or d.startswith(emb)]
        sb, sm, sv = (summarise([x.loc[d].to_dict() for d in sel]) for x in (b, m, mv))
        print(f"{emb}: n={len(sel)} base {sb['score']:.5f}  M {sm['score']-sb['score']:+.5f}  M+veto {sv['score']-sb['score']:+.5f}  (veto over M {sv['score']-sm['score']:+.5f}; div TP/FP base {sb['division_tp']}/{sb['division_fp']} M {sm['division_tp']}/{sm['division_fp']} MV {sv['division_tp']}/{sv['division_fp']})")
    if args.no_boot: return
    emb = np.array([f[:4] for f in films]); rng = np.random.default_rng(0)
    for name, lo, hi in (("M vs base", b, m), ("M+veto vs base", b, mv), ("veto vs M (v3 vs v2)", m, mv)):
        g = boot(lo, hi, films, rng)
        line = f"{name:22s} private-like 141-film sets: mean {g.mean():+.4f} sd {g.std():.4f} p5 {np.percentile(g,5):+.4f} p95 {np.percentile(g,95):+.4f} P(<=0) {(g<=0).mean():.3f}"
        for e in ("44b6", "6bba"):
            gg = boot(lo, hi, films, rng, n=2000, k_of=np.where(emb == e)[0])
            line += f" | all-{e}-like {gg.mean():+.4f} P(<=0) {(gg<=0).mean():.3f}"
        print(line)
    # per-film tail of the veto (what one film can lose)
    dv = pd.Series([summarise([mv.loc[d].to_dict()])["score"] - summarise([m.loc[d].to_dict()])["score"] for d in films], index=films)
    print(f"veto per film: mean {dv.mean():+.5f} sd {dv.std():.5f} min {dv.min():+.5f} (film {dv.idxmin()}) films < -0.001: {(dv < -0.001).sum()} < -0.003: {(dv < -0.003).sum()} > 0: {(dv > 0).sum()} = 0: {(dv == 0).sum()}")

if __name__ == "__main__":
    main()
