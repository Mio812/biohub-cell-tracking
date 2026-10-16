#!/usr/bin/env python
"""D80: veto the stack's own forks with the mitosis detector. On the bed the stack's forks are 23 TP / 49 FP
(after E+ -> J2) and geometrically indistinguishable (D50); the detector sees appearance. For every fork
parent p (out-degree 2) with an out-of-fold score s(p) < theta_v, drop the farther daughter edge (the
nearer child stays). Combined with M's additions (orphan@theta). Official metric, per embryo."""
from __future__ import annotations
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR
from d49_division_recovery import film_graph, score
from d79_mitosis_apply import add_forks
from tracking_cellmot.metrics import summarise

def veto(tzyx, e, scores, theta_v, theta_kid=None, rule="far"):
    n = len(tzyx); pos = tzyx[:, 1:] * SCALE_ARR
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    fwd = {}
    def _fwd(i):   # forward track length (frames) through single-child chains
        if i in fwd: return fwd[i]
        L = 0; cur = i
        while len(succ.get(cur, ())) == 1 and L < 200: cur = succ[cur][0]; L += 1
        fwd[i] = L; return L
    E = {(int(s), int(d)) for s, d in e}; removed = 0
    for p, kids in list(succ.items()):
        if len(kids) < 2: continue
        s = scores.get(p)
        if s is None or s >= theta_v: continue      # unknown score (unscored node) -> keep
        if theta_kid is not None:                    # an EARLY fork: a child that itself looks like a dividing parent means the division is at t+1 -> keep
            ks = [scores.get(k) for k in kids]
            if any(v is not None and v >= theta_kid for v in ks): continue
        if rule == "far": far = max(kids, key=lambda k: float(np.linalg.norm(pos[k] - pos[p])))
        elif rule == "short": far = min(kids, key=lambda k: (_fwd(k), -float(np.linalg.norm(pos[k] - pos[p]))))   # drop the child with the shorter forward track
        else: far = max(kids, key=lambda k: (float(np.linalg.norm(pos[k] - pos[p])) / 3.0 - _fwd(k) / 20.0))          # far and short combined
        E.discard((p, far)); removed += 1
    return np.array(sorted(E), dtype=np.int64).reshape(-1, 2), removed

def one(args):
    sub_path, ds, scores, theta_add, thetas_v = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; out["base"] = r
    e_m, added, _ = add_forks(tzyx, e, scores, theta_add, "orphan")
    r = score(tzyx, e_m, gt); r["dataset"] = ds; out["M"] = r
    for tv in thetas_v:
        for rule in ("far", "short", "both"):
            e_v, removed = veto(tzyx, e_m, scores, tv, 0.5, rule)
            r = score(tzyx, e_v, gt); r["dataset"] = ds; r["removed"] = removed; out[f"M+veto@{tv}/{rule}"] = r
    return ds, out

def main():
    rows = pd.read_parquet(ROOT / "work/d79/rows_scored.parquet"); rows = rows[rows.score_ens.notna()]
    films = sorted(rows.dataset.unique()); thetas_v = [0.1]
    jobs = [(str(ROOT / "work/c_local/submission_EJ87.csv"), ds, dict(zip(g.node.astype(int), g.score_ens.astype(float))), 0.85, thetas_v) for ds, g in rows.groupby("dataset")]
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    keys = ["M"] + [f"M+veto@{t}/{r}" for t in thetas_v for r in ("far", "short", "both")]
    # how many fork parents even have a score (annotated ones only) -- the rest are untouched
    for emb in ("44b6", "6bba", "all"):
        sel = [d for d in films if emb == "all" or d.startswith(emb)]
        base = summarise([res[d]["base"] for d in sel])
        print(f"\n{emb}: n={len(sel)} base {base['score']:.5f} div {base['division_tp']}/{base['division_fp']}/{base['division_fn']}")
        for k in keys:
            s = summarise([res[d][k] for d in sel]); rem = sum(res[d][k].get("removed", 0) for d in sel)
            etp = sum(res[d][k]["edge_tp"] for d in sel) - sum(res[d]["base"]["edge_tp"] for d in sel); efp = sum(res[d][k]["edge_fp"] for d in sel) - sum(res[d]["base"]["edge_fp"] for d in sel)
            print(f"  {k:20s} {s['score']-base['score']:+.5f}  div TP {s['division_tp']-base['division_tp']:+d} FP {s['division_fp']-base['division_fp']:+d}  adjJ {s['adj_edge_jaccard']-base['adj_edge_jaccard']:+.5f} (edge TP {etp:+d} FP {efp:+d})  forks vetoed {rem}")

if __name__ == "__main__":
    main()
