#!/usr/bin/env python
"""D60: what J left behind. Wrong links per transition on the E+J output, joined with the
image-shift log (|v|, match fraction, agreement, applied) and the GT jump size."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs

def wrong_per_transition(sub):
    rows = []
    for ds in sorted(sub.dataset.unique()):
        tzyx, e = film_graph(sub, ds)
        pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
        ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
        p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list())); g2p = {}
        for pp, gg in p2g.items(): g2p.setdefault(gg, pp)
        succ = defaultdict(list)
        for s_, d_ in e: succ[int(s_)].append(int(d_))
        gpos = {int(r[0]): (int(r[1]), np.array(r[2:5], float) * SCALE_ARR) for r in gt_g.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, "t", "z", "y", "x"]).iter_rows()}
        per = defaultdict(lambda: [0, 0, 0, 0, []])   # n_gt, ok, wrong, broken/missing, gt steps
        for row in gt_g.edge_attrs().iter_rows(named=True):
            a, b = int(row["source_id"]), int(row["target_id"]); t = gpos[a][0]
            per[t][0] += 1; per[t][4].append(float(np.linalg.norm(gpos[b][1] - gpos[a][1])))
            A, B = g2p.get(a), g2p.get(b)
            if A is None or B is None: per[t][3] += 1; continue
            if B in succ[A]: per[t][1] += 1
            elif succ[A]: per[t][2] += 1
            else: per[t][3] += 1
        for t, (n, ok, wr, br, steps) in per.items():
            rows.append(dict(dataset=ds, t=t, n_gt=n, ok=ok, wrong=wr, other=br, gt_step=float(np.median(steps))))
    return pd.DataFrame(rows)

before = wrong_per_transition(pd.read_csv(ROOT / "work/anatomy_out/submission.csv"))
after = wrong_per_transition(pd.read_csv(ROOT / "work/c_local/submission.csv"))     # E+J output
lg = pd.read_csv(ROOT / "work/d59_image_shift_log.csv")
m = before.merge(after, on=["dataset", "t"], suffixes=("_b", "_a")).merge(lg[["dataset", "t", "shift", "match_frac", "agree", "applied", "changed"]], on=["dataset", "t"], how="left")
m["shift"] = m["shift"].fillna(0)
print(f"wrong links: before {int(m.wrong_b.sum())} -> after E+J {int(m.wrong_a.sum())};  ok {int(m.ok_b.sum())} -> {int(m.ok_a.sum())}")
for lo, hi in [(0, 2.5), (2.5, 4), (4, 6), (6, 9), (9, 30)]:
    x = m[(m["shift"] >= lo) & (m["shift"] < hi)]
    print(f"  image shift [{lo:4.1f},{hi:4.1f}): transitions {len(x):5d}  GT edges {int(x.n_gt_b.sum()):6d}  wrong before {int(x.wrong_b.sum()):5d} -> after {int(x.wrong_a.sum()):5d}   ok before {int(x.ok_b.sum())} -> {int(x.ok_a.sum())}")
big = m[m.gt_step_b > 8]
print(f"GT jump transitions (> 8 um): {len(big)}; wrong before {int(big.wrong_b.sum())} -> after {int(big.wrong_a.sum())}; applied on {int(big.applied.fillna(0).sum())}; their match_frac median {big.match_frac.median():.2f}")
na = m[(m["shift"] >= 4) & (m.applied.fillna(0) == 0)]
print(f"|v| >= 4 but NOT applied: {len(na)} transitions, wrong after {int(na.wrong_a.sum())} (agree median {na.agree.median():.2f}, match_frac median {na.match_frac.median():.2f})")
ap_ = m[m.applied.fillna(0) == 1]
print(f"applied: {len(ap_)} transitions, GT edges {int(ap_.n_gt_a.sum())}, ok {int(ap_.ok_b.sum())} -> {int(ap_.ok_a.sum())}, wrong {int(ap_.wrong_b.sum())} -> {int(ap_.wrong_a.sum())}, other {int(ap_.other_b.sum())} -> {int(ap_.other_a.sum())}")
m.to_csv(ROOT / "work/d60_jump_residue.csv", index=False)
