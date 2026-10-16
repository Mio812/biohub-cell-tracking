#!/usr/bin/env python
"""D54: where the stack loses its EDGES on the 87 GT films (the term that is 0.94 of the score).
For every GT edge a->b: both endpoints matched? if yes, is the predicted edge there? if not,
what did the stack do with A (pred node of a): no successor (BROKEN), successor elsewhere (WRONG),
and does B have a predecessor (B_OWNED) or none (B_ORPHAN)."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs

sub = pd.read_csv(ROOT / "work/anatomy_out/submission.csv")
tot = Counter(); dist_wrong = []; dist_gt = []
for ds in sorted(sub.dataset.unique()):
    tzyx, e = film_graph(sub, ds); n = len(tzyx)
    pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
    ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {}
    for pp, gg in p2g.items(): g2p.setdefault(gg, pp)
    succ = defaultdict(list); pred = {}
    for s_, d_ in e: succ[int(s_)].append(int(d_)); pred[int(d_)] = int(s_)
    pos = tzyx[:, 1:] * SCALE_ARR
    gpos = {int(r[0]): np.array(r[2:5], float) * SCALE_ARR for r in gt_g.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, "t", "z", "y", "x"]).iter_rows()}
    for row in gt_g.edge_attrs().iter_rows(named=True):
        a, b = int(row["source_id"]), int(row["target_id"])
        A, B = g2p.get(a), g2p.get(b)
        emb = ds.split("_")[0]
        if A is None or B is None:
            tot[(emb, "ENDPOINT_MISSING")] += 1; continue
        if B in succ[A]:
            tot[(emb, "OK")] += 1; continue
        if not succ[A]:
            k = "BROKEN_A_ends"
        else:
            k = "WRONG_A_links_elsewhere"
            dist_wrong.append(float(np.linalg.norm(pos[A] - pos[succ[A][0]]))); dist_gt.append(float(np.linalg.norm(pos[A] - pos[B])))
        k += "|B_orphan" if B not in pred else "|B_owned"
        tot[(emb, k)] += 1
df = pd.Series(tot).unstack(0).fillna(0).astype(int)
df["all"] = df.sum(1); df = df.sort_values("all", ascending=False)
print(df.to_string())
n = df["all"].sum(); print("\nshare of GT edges:"); print((df["all"] / n).round(3).to_string())
if dist_wrong:
    print("\nWRONG links: stack's chosen step median %.2f um vs the true step median %.2f um (n=%d)" % (np.median(dist_wrong), np.median(dist_gt), len(dist_wrong)))
