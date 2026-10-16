#!/usr/bin/env python
"""D63 / F: relink after a frozen frame using the pre-freeze velocity.

A frozen transition (t -> t+1 byte-identical) is a dropped acquisition: the next
real frame t+2 is two time steps away, cells move ~2x, and the stack's motion model
-- fed a zero step by the duplicate -- links to short impostors (wrong links 5.9%
and broken 6.4% right after a frozen frame, vs 1.5% / 2.4% elsewhere; D57/D60).
For each node a at t+1 with a two-frame history (a_prev at t is the same position;
a_prev2 at t-1 gives the pre-freeze step v): predicted p = pos_a + k*v. If the
stack's target is within gate of p, leave it; else if an unambiguous node m lies
within gate of p (second-nearest >= ratio x first) and m's nearest prediction is a,
link a -> m (replacing a's edge and m's incoming edge). Applied on top of E+J2.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def postfrozen_relink(tzyx, e, frozen_t: set, k: float = 2.0, gate: float = 3.0, ratio_min: float = 2.0, min_hist_step: float = 0.8):
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    edges = {(int(s), int(d)) for s, d in e}; out_of = defaultdict(set); in_of = {}
    for s, d in edges: out_of[s].add(d); in_of[d] = s
    n_changed = 0; n_added = 0
    for t in sorted(frozen_t):                 # frozen: t -> t+1 identical; relink t+1 -> t+2
        A = by_t.get(t + 1, []); B = by_t.get(t + 2, [])
        if len(A) < 5 or len(B) < 5: continue
        preds = {}                              # a -> predicted position
        for a in A:
            p1 = in_of.get(a)                   # node at t (same place as a)
            if p1 is None or t_all[p1] != t: continue
            p2 = in_of.get(p1)                  # node at t-1
            if p2 is None or t_all[p2] != t - 1: continue
            v = pos[p1] - pos[p2]
            if np.linalg.norm(v) < min_hist_step: continue      # a resting cell: nothing to extrapolate
            preds[a] = pos[a] + k * v
        if len(preds) < 3: continue
        pa = np.array(list(preds.keys())); pp = np.array([preds[a] for a in pa]); pb = pos[B]
        tb = cKDTree(pb); tp = cKDTree(pp)
        d2, j2 = tb.query(pp, k=2); _, back = tp.query(pb)
        for idx, a in enumerate(pa):
            a = int(a); m = int(B[j2[idx, 0]])
            if d2[idx, 0] > gate or back[j2[idx, 0]] != idx: continue
            if d2[idx, 1] / max(d2[idx, 0], 1e-6) < ratio_min: continue
            tgt = next(iter(out_of[a])) if out_of[a] else None
            if tgt == m or len(out_of[a]) >= 2: continue
            if tgt is not None and np.linalg.norm(pos[tgt] - pp[idx]) <= gate: continue   # stack consistent with the prediction
            for d_ in list(out_of[a]): edges.discard((a, d_)); in_of.pop(d_, None)
            out_of[a] = set()
            if m in in_of:
                s0 = in_of[m]; edges.discard((s0, m)); out_of[s0].discard(m)
            edges.add((a, m)); out_of[a].add(m); in_of[m] = a
            n_changed += 1; n_added += int(tgt is None)
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2), n_changed, n_added


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/c_local/submission.csv"), help="E+J2 output")
    ap.add_argument("--k", type=float, default=2.0); ap.add_argument("--gate", type=float, default=3.0); ap.add_argument("--ratio", type=float, default=2.0)
    args = ap.parse_args()
    sub = pd.read_csv(args.submission); gt = ROOT / "data/train"
    fz = pd.read_csv(ROOT / "work/d57_frozen_gap.csv"); fz = fz[fz.frozen]
    frozen = {ds: set(g.t.astype(int)) for ds, g in fz.groupby("dataset")}
    base, rows = [], []; tot_c = tot_a = 0
    for ds in sorted(sub.dataset.unique()):
        tzyx, e = film_graph(sub, ds)
        b = score(tzyx, e, gt / f"{ds}.geff"); b["dataset"] = ds; base.append(b)
        e2, c, a = postfrozen_relink(tzyx, e, frozen.get(ds, set()), args.k, args.gate, args.ratio); tot_c += c; tot_a += a
        r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; rows.append(r)
    print(f"post-frozen relink (k={args.k} gate={args.gate} ratio={args.ratio}): edges changed {tot_c} (of which added to broken tracks {tot_a})")
    for emb in ("44b6", "6bba", "all"):
        sb = [r for r in base if emb == "all" or r["dataset"].startswith(emb)]; sn = [r for r in rows if emb == "all" or r["dataset"].startswith(emb)]
        B, N = summarise(sb), summarise(sn)
        tp = sum(r["edge_tp"] for r in sn) - sum(r["edge_tp"] for r in sb); fp = sum(r["edge_fp"] for r in sn) - sum(r["edge_fp"] for r in sb)
        print(f"  {emb:4s}: {B['score']:.4f} -> {N['score']:.4f} ({N['score']-B['score']:+.4f})  edgeTP {tp:+d} edgeFP {fp:+d}")
    per = np.array([r["adj_edge_jaccard"] for r in rows]) - np.array([r["adj_edge_jaccard"] for r in base])
    print(f"  films worse >0.003: {int((per < -0.003).sum())}, min {per.min():+.4f}, max {per.max():+.4f}")


if __name__ == "__main__":
    main()
