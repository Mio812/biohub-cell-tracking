#!/usr/bin/env python
"""D107: are the worst films over-detected because the same cell is detected twice?

The 19 bed films below 0.85 carry 22 % of the weight and the worst of them sit at node ratios of +0.19 to
+0.49 with edge FP at 20-28 % of TP against a global 5 %. D52 closed "cap the node count at N_est by
dropping short tracks" (-0.027: it drops real 12-24 frame tracks). This asks a different question that needs
no N_est: how many nodes have another node of the SAME FRAME within a few micrometres, i.e. how much of the
over-count is duplicate detections of one cell?

For each candidate distance it reports the pair count, how it correlates with the film's node ratio and
score, and then an oracle merge: the duplicate with the shorter track is deleted and its edges re-attached
to the survivor, so tracks stay connected. Scored officially, per film and per weight share.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR, estimated_n_nodes  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

DISTS = (1.5, 2.0, 3.0, 4.0)


def track_len(i, succ, pred):
    n = 0; cur = i
    while cur in pred and n < 500: cur = pred[cur]; n += 1
    m = 0; cur = i
    while len(succ.get(cur, ())) == 1 and m < 500: cur = succ[cur][0]; m += 1
    return n + m + 1


def one(args):
    ds, dists = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    gt = ROOT / f"data/train/{ds}.geff"
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    succ = defaultdict(list); pred = {}
    for s, d in e: succ[int(s)].append(int(d)); pred[int(d)] = int(s)
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; r["merged"] = 0; out["base"] = r
    out["n_nodes"] = n
    out["n_est"] = float(estimated_n_nodes(gt))
    for D in dists:
        drop = {}          # duplicate -> survivor
        for t, idx in by_t.items():
            if len(idx) < 2: continue
            arr = np.array(idx); tree = cKDTree(pos[arr])
            for a, b in tree.query_pairs(D):
                i, j = int(arr[a]), int(arr[b])
                if i in drop or j in drop: continue
                li, lj = track_len(i, succ, pred), track_len(j, succ, pred)
                keep, kill = (i, j) if (li, -i) >= (lj, -j) else (j, i)
                drop[kill] = keep
        if not drop:
            rr = dict(out["base"]); rr["merged"] = 0; out[f"merge@{D}"] = rr; continue
        keep_mask = np.ones(n, bool)
        for k in drop: keep_mask[k] = False
        remap = {i: drop.get(i, i) for i in range(n)}
        E = set()
        for s, d in e:
            s2, d2 = remap[int(s)], remap[int(d)]
            if s2 != d2 and t_all[s2] != t_all[d2]: E.add((s2, d2))
        old2new = np.cumsum(keep_mask) - 1
        e2 = np.array([[old2new[s], old2new[d]] for s, d in sorted(E) if keep_mask[s] and keep_mask[d]], dtype=np.int64).reshape(-1, 2)
        rr = score(tzyx[keep_mask], e2, gt); rr["dataset"] = ds; rr["merged"] = len(drop); out[f"merge@{D}"] = rr
    return ds, out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); args = ap.parse_args()
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(args.workers) as pool:
        res = dict(pool.map(one, [(ds, DISTS) for ds in films]))
    base = summarise([res[d]["base"] for d in films])
    w = {d: res[d]["base"]["edge_tp"] + res[d]["base"]["edge_fp"] + res[d]["base"]["edge_fn"] for d in films}
    W = sum(w.values())
    ratio = {d: (res[d]["n_nodes"] - res[d]["n_est"]) / res[d]["n_est"] for d in films}
    per = {d: summarise([res[d]["base"]])["score"] for d in films}
    dup = {d: res[d][f"merge@{DISTS[-1]}"]["merged"] / max(res[d]["n_nodes"], 1) for d in films}
    r1 = np.corrcoef([dup[d] for d in films], [ratio[d] for d in films])[0, 1]
    r2 = np.corrcoef([dup[d] for d in films], [per[d] for d in films])[0, 1]
    print(f"87 films, base {base['score']:.5f}")
    print(f"  duplicate fraction at {DISTS[-1]} um vs node ratio: r = {r1:+.2f};  vs film score: r = {r2:+.2f}")
    worst = sorted(films, key=lambda d: per[d])[:8]
    print("  worst 8 films: dup fraction / node ratio / score")
    for d in worst:
        print(f"    {d}  {dup[d]:6.2%}  {ratio[d]:+.3f}  {per[d]:.4f}")
    print(f"  median film dup fraction {np.median([dup[d] for d in films]):.2%}")
    for D in DISTS:
        k = f"merge@{D}"
        s = summarise([res[d][k] for d in films]); m = sum(res[d][k]["merged"] for d in films)
        etp = sum(res[d][k]["edge_tp"] for d in films) - sum(res[d]["base"]["edge_tp"] for d in films)
        efp = sum(res[d][k]["edge_fp"] for d in films) - sum(res[d]["base"]["edge_fp"] for d in films)
        a44 = summarise([res[d][k] for d in films if d.startswith("44b6")]); b44 = summarise([res[d]["base"] for d in films if d.startswith("44b6")])
        a6 = summarise([res[d][k] for d in films if d.startswith("6bba")]); b6 = summarise([res[d]["base"] for d in films if d.startswith("6bba")])
        print(f"  merge within {D:4.1f} um: {m:6,} nodes merged ({m / sum(res[d]['n_nodes'] for d in films):.2%}) | "
              f"all {s['score'] - base['score']:+.5f}  44b6 {a44['score'] - b44['score']:+.5f}  6bba {a6['score'] - b6['score']:+.5f} | "
              f"edge TP {etp:+,} FP {efp:+,}  div TP {s['division_tp'] - base['division_tp']:+d}")
    pd.DataFrame([{"policy": k, **res[d][k]} for d in films for k in ["base"] + [f"merge@{D}" for D in DISTS]]).to_csv(ROOT / "work/d107_merge.csv", index=False)


if __name__ == "__main__":
    main()
