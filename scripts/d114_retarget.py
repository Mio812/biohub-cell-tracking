#!/usr/bin/env python
"""D114: retarget suspicious edges to a FREE node the model can see - the one edge pool with a gold-sized ceiling.

D113: of the bed's 3,150 false edges only 4 sit in 2-cycles, so local swapping is dead; but 320 (210 at
artefact-free transitions) have their correct target PRESENT AND UNCLAIMED. Fixing one is an FP -> TP
conversion worth ~2.8e-5, so the artefact-free pool is ~+0.0058 as an oracle.

Rule (applied on the shipped v6 graph: E+ -> J2 -> M 0.70 -> deployed veto 0.4, artefact-free transitions only):
  an edge s -> d is SUSPICIOUS when the edge model gives p_tp(s -> d) < tau;
  its RETARGET is the free node d' (no predecessor) at t+1 nearest to s's consensus-predicted position
  (pos[s] + median displacement of the K nearest sources' edges), if within G um and d' != d;
  then s -> d is replaced by s -> d'. Each d' is used once.

Reported per (tau, G): retargets made, how many land on the GT target, and the official score change,
all transitions untouched except artefact-free ones, per embryo.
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
from biohub.data import SCALE, SCALE_ARR, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

K = 12
TAUS = (0.1, 0.2, 0.3, 0.4)
GATES = (2.0, 3.0, 4.0)


def retarget(tzyx, e, ptp, tau, gate, bad):
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    E = {(int(s), int(d)) for s, d in e}
    pred = {int(d): int(s) for s, d in e}
    outdeg = np.bincount(e[:, 0], minlength=n)
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    edges_by_t = defaultdict(list)
    for s, d in e: edges_by_t[int(t_all[s])].append((int(s), int(d)))
    used = set(); moves = []
    for t, lst in edges_by_t.items():
        if t in bad: continue
        src = np.array([s for s, _ in lst]); dst = np.array([d for _, d in lst])
        disp = pos[dst] - pos[src]
        kk = min(K + 1, len(src)); _, nb = cKDTree(pos[src]).query(pos[src], k=kk); nb = np.atleast_2d(nb)
        cons = np.median(disp[nb], axis=1)
        free = [i for i in by_t.get(t + 1, []) if i not in pred]
        if not free: continue
        free = np.array(free); ftree = cKDTree(pos[free])
        for k, (s, d) in enumerate(lst):
            p = ptp.get((s, d))
            if p is None or p >= tau or outdeg[s] != 1: continue
            dd, jj = ftree.query(pos[s] + cons[k], k=1)
            if dd > gate: continue
            d2 = int(free[jj])
            if d2 == d or d2 in used: continue
            moves.append((s, d, d2)); used.add(d2)
    for s, d, d2 in moves:
        E.discard((s, d)); E.add((s, d2))
    return np.array(sorted(E), dtype=np.int64).reshape(-1, 2), moves


def one(args):
    ds, cand, full, ptp = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    e_m, _, _ = add_forks(tzyx, e, cand, 0.70, "orphan")
    e_v, _ = veto(tzyx, e_m, full, 0.4, 0.5, "short")
    bad = bad_transitions(ds)
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e_v), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    out = {"base": score(tzyx, e_v, geff)}
    for tau in TAUS:
        for g in GATES:
            e2, moves = retarget(tzyx, e_v, ptp, tau, g, bad)
            r = score(tzyx, e2, geff)
            r["moves"] = len(moves)
            r["hit"] = sum(1 for s, d, d2 in moves if p2g.get(s) is not None and p2g.get(d2) is not None and (p2g[s], p2g[d2]) in gE)
            r["was_tp"] = sum(1 for s, d, d2 in moves if p2g.get(s) is not None and p2g.get(d) is not None and (p2g[s], p2g[d]) in gE)
            out[(tau, g)] = r
    return ds, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=str(ROOT / "work/d92/rows_scored.parquet"))
    ap.add_argument("--col", default="p_tp")
    args = ap.parse_args()
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    er = pd.read_parquet(args.scored); er = er[er[args.col].notna()]
    emap = {ds: dict(zip(zip(g.src.astype(int), g.dst.astype(int)), g[args.col].astype(float))) for ds, g in er.groupby("dataset")}
    with Pool(8) as pool:
        res = dict(pool.map(one, [(ds, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}, emap.get(ds, {})) for ds in films]))
    base = {e: summarise([res[d]["base"] for d in films if e == "all" or d.startswith(e)]) for e in ("all", "44b6", "6bba")}
    print(f"scores: {Path(args.scored).name}:{args.col}; base (v6 graph) {base['all']['score']:.5f}")
    for tau in TAUS:
        for g in GATES:
            k = (tau, g)
            line = f"  tau {tau:.1f} gate {g:.1f} um |"
            for e in ("all", "44b6", "6bba"):
                sel = [d for d in films if e == "all" or d.startswith(e)]
                s = summarise([res[d][k] for d in sel]); line += f" {e} {s['score'] - base[e]['score']:+.5f}"
            mv = sum(res[d][k]["moves"] for d in films); hit = sum(res[d][k]["hit"] for d in films); wtp = sum(res[d][k]["was_tp"] for d in films)
            s = summarise([res[d][k] for d in films])
            line += (f" | retargets {mv:4d}: landed on the GT target {hit:3d}, broke a TP {wtp:3d}"
                     f" | div TP {s['division_tp'] - base['all']['division_tp']:+d}")
            print(line)


if __name__ == "__main__":
    main()
