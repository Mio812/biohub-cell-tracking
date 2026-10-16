#!/usr/bin/env python
"""D129: a ledger of every action our layers take on the NEW base (the dl9 ticket's bed graph), fork by fork, edge by edge.

J2 : per film, k953+J vs k953 (edge TP / charged FP) -- does J lose anywhere?
M  : every fork it adds, classified against GT: TRUE (parent is a GT dividing cell, both kids match its GT daughters),
     WRONG_KID (parent divides in GT but the chosen orphan is not the other daughter), FALSE (parent matched, does not divide
     in GT), UNANNOTATED (parent unmatched: free for edges, invisible to divJ); added edge TP / charged FP / free
veto: every edge it removes: charged TP (a loss), charged FP (a gain), free; and whether the vetoed fork was a GT division
Also where the added FALSE forks and the removed TP edges sit: last frames, volume border (< 10 um), artefact frames.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, open_volume, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

J87 = ROOT / "work/k953_noE/submission_J87.csv"; B87 = ROOT / "work/k953_local/submission_base87.csv"


def gt_maps(tzyx, e, geff):
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    ids, g, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    gkids = defaultdict(list)
    for a, b in gE: gkids[a].append(b)
    return p2g, gE, gkids, {a for a, _ in gE}, {b for _, b in gE}


def edge_kind(s, d, p2g, gE, gout, gin):
    gs, gd = p2g.get(s), p2g.get(d)
    if not ((gs is not None and gs in gout) or (gd is not None and gd in gin)): return "free"
    return "TP" if (gs is not None and gd is not None and (gs, gd) in gE) else "FP"


def one(args):
    ds, sc = args
    geff = ROOT / f"data/train/{ds}.geff"; bad = bad_transitions(ds)
    shape = open_volume(ROOT / f"data/train/{ds}.zarr").shape
    lim = np.array(shape[1:]) * SCALE_ARR
    out = {"dataset": ds}
    # J2 per film
    for name, path in (("k953", B87), ("k953J", J87)):
        tz, e = film_graph(pd.read_csv(path), ds); m_p2g, m_gE, _, m_out, m_in = gt_maps(tz, e, geff)
        k = Counter(edge_kind(int(s), int(d), m_p2g, m_gE, m_out, m_in) for s, d in e); out[f"{name}_TP"] = k["TP"]; out[f"{name}_FP"] = k["FP"]
    tz, e0 = film_graph(pd.read_csv(J87), ds); T = int(tz[:, 0].max()) + 1; pos = tz[:, 1:] * SCALE_ARR
    e1, _, _ = add_forks(tz, e0, sc, 0.70, "orphan"); e2, _ = veto(tz, e1, sc, 0.4, 0.5, "short")
    s0 = {(int(a), int(b)) for a, b in e0}; s1 = {(int(a), int(b)) for a, b in e1}; s2 = {(int(a), int(b)) for a, b in e2}
    p2g, gE, gkids, gout, gin = gt_maps(tz, e1, geff)          # match on the graph the adds and removals act on
    succ1 = defaultdict(list)
    for a, b in s1: succ1[a].append(b)
    border = lambda i: bool(np.any(pos[i] < 10.0) or np.any(lim - pos[i] < 10.0))
    adds = []
    for p, d2 in sorted(s1 - s0):
        kids = succ1[p]; gp = p2g.get(p)
        if gp is None: cls = "UNANNOTATED"
        elif len(gkids.get(gp, [])) == 2:
            mk = {p2g.get(k) for k in kids}
            cls = "TRUE" if set(gkids[gp]) <= mk else "WRONG_KID"
        else: cls = "FALSE"
        adds.append((cls, edge_kind(p, d2, p2g, gE, gout, gin), int(tz[p, 0]), int(tz[p, 0]) >= T - 3, border(p), int(tz[p, 0]) in bad))
    rems = []
    for p, k in sorted(s1 - s2):
        gp = p2g.get(p); gdiv = gp is not None and len(gkids.get(gp, [])) == 2
        rems.append((edge_kind(p, k, p2g, gE, gout, gin), gdiv, int(tz[p, 0]), int(tz[p, 0]) >= T - 3, border(p), int(tz[p, 0]) in bad))
    out["adds"] = adds; out["rems"] = rems
    return out


def main() -> None:
    sc = pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet")
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in sc.groupby("dataset")}
    films = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, [(ds, smap.get(ds, {})) for ds in films])
    j = pd.DataFrame([{k: v for k, v in r.items() if k not in ("adds", "rems")} for r in res])
    j["dTP"] = j.k953J_TP - j.k953_TP; j["dFP"] = j.k953J_FP - j.k953_FP
    print("J2 on the new base: films changed", int(((j.dTP != 0) | (j.dFP != 0)).sum()), "of", len(j),
          f"| edge TP {j.dTP.sum():+d}, charged FP {j.dFP.sum():+d}")
    worse = j[(j.dTP - j.dFP) < 0]
    print("   films where J2 loses (TP - FP < 0):", len(worse), "->", ", ".join(f"{r.dataset} TP{r.dTP:+d} FP{r.dFP:+d}" for r in worse.itertuples()) or "none")

    A = pd.DataFrame([a + (r["dataset"],) for r in res for a in r["adds"]], columns=["cls", "edge", "t", "last3", "border", "artefact", "dataset"])
    print(f"\nM adds {len(A)} forks: " + ", ".join(f"{k} {v}" for k, v in A.cls.value_counts().items()))
    print("   added edge: " + ", ".join(f"{k} {v}" for k, v in A.edge.value_counts().items()))
    for cls in ("TRUE", "WRONG_KID", "FALSE"):
        s = A[A.cls == cls]
        if len(s): print(f"   {cls:10s}: n {len(s):3d} | in last 3 frames {int(s.last3.sum())} | <10 um from border {int(s.border.sum())} | at artefact frames {int(s.artefact.sum())} | 44b6 {int(s.dataset.str.startswith('44b6').sum())}")
    R = pd.DataFrame([x + (r["dataset"],) for r in res for x in r["rems"]], columns=["edge", "gt_division", "t", "last3", "border", "artefact", "dataset"])
    print(f"\nveto removes {len(R)} edges: " + ", ".join(f"{k} {v}" for k, v in R.edge.value_counts().items())
          + f" | forks that were GT divisions: {int(R.gt_division.sum())}")
    tp = R[R.edge == "TP"]
    if len(tp): print(f"   removed TP edges: {len(tp)} | at GT-division parents {int(tp.gt_division.sum())} | last 3 frames {int(tp.last3.sum())} | border {int(tp.border.sum())} | artefact {int(tp.artefact.sum())} | 44b6 {int(tp.dataset.str.startswith('44b6').sum())}")
    fp = R[R.edge == "FP"]
    print(f"   removed FP edges: {len(fp)} | 44b6 {int(fp.dataset.str.startswith('44b6').sum())}")
    D = 62805 + 3150 + 3261
    print(f"\n   veto edge ledger at bed scale: +{len(fp)} FP removed x 1.31e-5 - {len(tp)} TP lost x 1.44e-5 = {len(fp) * 1.31e-5 - len(tp) * 1.44e-5:+.5f}")
    A.to_csv(ROOT / "work/d129_adds.csv", index=False); R.to_csv(ROOT / "work/d129_removals.csv", index=False)


if __name__ == "__main__":
    main()
