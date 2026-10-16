#!/usr/bin/env python
"""D74: where are the GT nodes the stack never detects? For each unmatched GT node: is its GT
predecessor matched (a hole right after a detected node -- reachable by a rescue at a track end),
is its successor matched (a hole before a detected node), or are both unmatched (a dark stretch)?
Also the run length of consecutive unmatched nodes along each GT track."""
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs

def film(args):
    sub_path, ds = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds)
    pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
    ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
    matched = set(ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list())
    gn = gt_g.node_attrs(attr_keys=["node_id", "t"]); gt_ids = gn["node_id"].to_list(); gt_t = dict(zip(gt_ids, gn["t"].to_list()))
    gpred = {}; gsucc = defaultdict(list)
    for r in gt_g.edge_attrs().iter_rows(named=True): gpred[int(r["target_id"])] = int(r["source_id"]); gsucc[int(r["source_id"])].append(int(r["target_id"]))
    cat = defaultdict(int); runs = []
    for g in gt_ids:
        if g in matched: continue
        p = gpred.get(g); s = gsucc.get(g, [])
        pm = p is not None and p in matched; sm = any(x in matched for x in s)
        if p is None and not s: cat["isolated"] += 1
        elif pm and sm: cat["hole_1"] += 1
        elif pm: cat["after_detected"] += 1
        elif sm: cat["before_detected"] += 1
        else: cat["dark"] += 1
    # run lengths: walk tracks from starts
    starts = [g for g in gt_ids if g not in gpred]
    for g in starts:
        run = 0; cur = g
        while cur is not None:
            if cur in matched:
                if run: runs.append(run); run = 0
            else: run += 1
            nxt = gsucc.get(cur, []); cur = nxt[0] if len(nxt) == 1 else None
        if run: runs.append(run)
    return ds, len(gt_ids), len(gt_ids) - sum(1 for g in gt_ids if g in matched), dict(cat), runs

if __name__ == "__main__":
    sub_path = str(ROOT / "work/anatomy_out/submission.csv")
    stems = sorted(pd.read_csv(sub_path, usecols=["dataset"]).dataset.unique())
    tot = defaultdict(int); n_gt = n_miss = 0; runs = []
    with Pool(8) as pool:
        for ds, ng, nm, cat, r in pool.imap_unordered(film, [(sub_path, ds) for ds in stems]):
            n_gt += ng; n_miss += nm; runs += r
            for k, v in cat.items(): tot[k] += v
    print(f"GT nodes {n_gt:,}; unmatched {n_miss:,} ({n_miss/n_gt:.2%})")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1]): print(f"  {k:16s} {v:6d}  {v/max(n_miss,1):.1%}")
    runs = np.array(runs); print("run lengths of consecutive misses: n", len(runs), "median", np.median(runs), "mean", runs.mean().round(2), "share of missed nodes in runs >= 5:", (runs[runs >= 5].sum() / runs.sum()).round(3), "runs == 1:", (runs == 1).sum())
