#!/usr/bin/env python
"""D126: teardown of the four graphs for bugs -- old base, K953 base, v6 stack, K953 stack (the dl9 ticket's bed graph).

Per film and per embryo / regime:
  1. coordinate bias: matched pred - GT offset (um) per axis, mean and RMS (a head that shifts one embryo is a bug)
  2. near-duplicate nodes: pairs < 2 um apart in the same frame
  3. long edges (> 12 um) and how many of them are charged false
  4. K953 "new" nodes (no old-base node within 2 um in the same frame): share of nodes and of charged-false edges
  5. edge TP / charged FP / FN per film, K953 stack - v6: are the losses concentrated (bug-like) or diffuse?
Edge labels follow the scorer exactly: charged iff out_valid(source) or in_valid(target); TP iff (gs, gd) is a GT edge.
"""
from __future__ import annotations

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
from d49_division_recovery import film_graph  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

G = {"old": ROOT / "work/anatomy_out/submission.csv", "k953": ROOT / "work/k953_local/submission_base87.csv",
     "v6_in": ROOT / "work/c_local/submission_EJ87.csv", "k953_in": ROOT / "work/k953_noE/submission_J87.csv"}


def graphs_for(ds, cand_old, full_old, sc_new):
    out = {}
    for k in ("old", "k953"):
        out[k] = film_graph(pd.read_csv(G[k]), ds)
    tz, e = film_graph(pd.read_csv(G["v6_in"]), ds)
    e, _, _ = add_forks(tz, e, cand_old, 0.70, "orphan"); e, _ = veto(tz, e, full_old, 0.4, 0.5, "short"); out["v6"] = (tz, e)
    tz, e = film_graph(pd.read_csv(G["k953_in"]), ds)
    e, _, _ = add_forks(tz, e, sc_new, 0.70, "orphan"); e, _ = veto(tz, e, sc_new, 0.4, 0.5, "short"); out["k953stack"] = (tz, e)
    return out


def analyse(ds, tzyx, e, geff, old_pos_by_t=None):
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    gt_out = {a for a, _ in gE}; gt_in = {b for _, b in gE}
    pos = tzyx[:, 1:] * SCALE_ARR; t_all = tzyx[:, 0].astype(int)
    # 1. coordinate offsets of matched nodes
    pm = np.array([p for p in p2g]); gm = np.array([p2g[p] for p in pm])
    off = pos[pm] - gtzyx[gm, 1:] * SCALE_ARR if len(pm) else np.zeros((0, 3))
    # 2. near-duplicates
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    dup = 0
    for t, v in by_t.items():
        if len(v) > 1: dup += len(cKDTree(pos[np.array(v)]).query_pairs(2.0))
    # 3/5. edge labels
    step = np.linalg.norm(pos[e[:, 1]] - pos[e[:, 0]], axis=1) if len(e) else np.zeros(0)
    tp = fp = 0; long_n = long_fp = 0; fp_new = 0; fp_edges_new_denom = 0
    new_node = np.zeros(len(tzyx), bool)
    if old_pos_by_t is not None:
        for t, v in by_t.items():
            ref = old_pos_by_t.get(t)
            if ref is None or not len(ref): new_node[np.array(v)] = True; continue
            d, _ = cKDTree(ref).query(pos[np.array(v)], k=1); new_node[np.array(v)[d > 2.0]] = True
    pred_edges = set()
    for k, (s, d) in enumerate(e):
        s, d = int(s), int(d); pred_edges.add((s, d))
        gs, gd = p2g.get(s), p2g.get(d)
        charged = (gs is not None and gs in gt_out) or (gd is not None and gd in gt_in)
        if not charged: continue
        is_tp = gs is not None and gd is not None and (gs, gd) in gE
        tp += is_tp; fp += (not is_tp)
        if step[k] > 12.0: long_n += 1; long_fp += (not is_tp)
        if not is_tp and (new_node[s] or new_node[d]): fp_new += 1
    fn = len(gE) - tp
    return dict(dataset=ds, n_nodes=len(tzyx), n_matched=len(pm), off_z=float(off[:, 0].mean()) if len(off) else np.nan,
                off_y=float(off[:, 1].mean()) if len(off) else np.nan, off_x=float(off[:, 2].mean()) if len(off) else np.nan,
                rms=float(np.sqrt((off ** 2).sum(1).mean())) if len(off) else np.nan, dup2um=dup, tp=tp, fp=fp, fn=fn,
                long_charged=long_n, long_fp=long_fp, new_nodes=int(new_node.sum()), fp_touching_new=fp_new)


def one(args):
    ds, cand_old, full_old, sc_new = args
    gr = graphs_for(ds, cand_old, full_old, sc_new); geff = ROOT / f"data/train/{ds}.geff"
    tz_o = gr["old"][0]; pos_o = tz_o[:, 1:] * SCALE_ARR
    old_by_t = defaultdict(list)
    for i, t in enumerate(tz_o[:, 0].astype(int)): old_by_t[int(t)].append(pos_o[i])
    old_by_t = {t: np.array(v) for t, v in old_by_t.items()}
    rows = []
    for k, (tz, e) in gr.items():
        r = analyse(ds, tz, e, geff, old_by_t if k in ("k953", "k953stack") else None); r["graph"] = k; rows.append(r)
    return rows


def main() -> None:
    films = sorted(pd.read_csv(G["k953_in"], usecols=["dataset"]).dataset.unique())
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    sc = pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet")
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in sc.groupby("dataset")}
    jobs = [(ds, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}, smap.get(ds, {})) for ds in films]
    with Pool(8) as pool: res = pool.map(one, jobs)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(ROOT / "work/d126_teardown.csv", index=False)
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"].to_dict()
    df["emb"] = df.dataset.str[:4]; df["regime"] = np.where(df.dataset.map(split) < 0.05, "light", "heavy")

    print("1. COORDINATE BIAS of matched nodes (um, pred - GT), node-weighted; RMS = mean 3-D error")
    for (g, emb), s in df.groupby(["graph", "emb"]):
        w = s.n_matched
        print(f"   {g:10s} {emb}: z {np.average(s.off_z, weights=w):+.3f}  y {np.average(s.off_y, weights=w):+.3f}  "
              f"x {np.average(s.off_x, weights=w):+.3f}  RMS {np.average(s.rms, weights=w):.3f}  matched {int(w.sum()):,}")
    print("\n2/3/4. NODES AND EDGES (sums)")
    for (g, emb, reg), s in df.groupby(["graph", "emb", "regime"]):
        print(f"   {g:10s} {emb} {reg:5s}: nodes {s.n_nodes.sum():9,}  dup<2um {s.dup2um.sum():5,}  TP {s.tp.sum():6,}  FP {s.fp.sum():5,}  "
              f"FN {s.fn.sum():5,}  long>12um charged {s.long_charged.sum():4,} (false {s.long_fp.sum():4,})  "
              f"new nodes {s.new_nodes.sum():7,}  FP touching new {s.fp_touching_new.sum():4,}")
    print("\n5. PER FILM, K953 stack - v6 (edge TP / charged FP / FN): concentration of the differences")
    a = df[df.graph == "k953stack"].set_index("dataset"); b = df[df.graph == "v6"].set_index("dataset")
    d = pd.DataFrame({"dTP": a.tp - b.tp, "dFP": a.fp - b.fp, "dFN": a.fn - b.fn, "emb": a.emb, "regime": a.regime})
    d["net"] = d.dTP - d.dFP - d.dFN      # crude: + is better
    for (emb, reg), s in d.groupby(["emb", "regime"]):
        worst = s.sort_values("net").head(3)
        print(f"   {emb} {reg:5s}: films {len(s):2d}  dTP {s.dTP.sum():+5d}  dFP {s.dFP.sum():+5d}  dFN {s.dFN.sum():+5d}  "
              f"better {int((s.net > 0).sum())} / worse {int((s.net < 0).sum())}  | worst: "
              + ", ".join(f"{f} {int(r.net):+d}" for f, r in worst.iterrows()))
    tot = d.net[d.net < 0]; print(f"   losses concentration: worst 3 films carry {tot.sort_values().head(3).sum() / max(tot.sum(), -1):.0%} of all film-level losses")


if __name__ == "__main__":
    main()
