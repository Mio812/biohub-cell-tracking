#!/usr/bin/env python
"""D62: J v2 variants on cached image shifts (work/shifts/<film>.npz), scored on the 87 films.

  v0  coarse shift, gate 3.5, apply only where the stack agrees with <= 50% of matches  (= J as shipped)
  v1  refined shift (local NCC search on 2x-pooled full-res)
  v2  v1 + shift re-estimated as the median displacement of the matched pairs, re-matched
  v3  v2 + a second pass with gate 5.0 for the still-unmatched nodes (mutual)
  v4  v3 + at collective-flow transitions (stack agrees > 50%): replace only the pairs where the
      stack's own target lies > gate from a + v (its link is inconsistent with the measured motion)
      and the compensated match is unambiguous (second-nearest >= 2x the first)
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


def mutual_matches(pa, pb, v, gate, exclude_a=None, exclude_b=None):
    ta = cKDTree(pa + v); tb = cKDTree(pb)
    d_ab, j_ab = tb.query(pa + v, k=2); d_ba, i_ba = ta.query(pb)
    M = []
    for ia in range(len(pa)):
        if exclude_a is not None and ia in exclude_a: continue
        jb = int(j_ab[ia, 0])
        if exclude_b is not None and jb in exclude_b: continue
        if d_ab[ia, 0] <= gate and i_ba[jb] == ia:
            ratio = d_ab[ia, 1] / max(d_ab[ia, 0], 1e-6)
            M.append((ia, jb, float(d_ab[ia, 0]), float(ratio)))
    return M


def relink(tzyx, e, V, variant: str, min_shift=4.0, gate=3.5, gate2=5.0, max_agree=0.5):
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    edges = {(int(s), int(d)) for s, d in e}; out_of = defaultdict(set); in_of = {}
    for s, d in edges: out_of[s].add(d); in_of[d] = s

    def replace(a, m):
        if m in out_of[a] or len(out_of[a]) >= 2: return 0
        for d_ in list(out_of[a]): edges.discard((a, d_)); in_of.pop(d_, None)
        out_of[a] = set()
        if m in in_of:
            s0 = in_of[m]; edges.discard((s0, m)); out_of[s0].discard(m)
        edges.add((a, m)); out_of[a].add(m); in_of[m] = a; return 1

    for t in range(len(V)):
        v = V[t].copy()
        if np.linalg.norm(v) < min_shift: continue
        A = np.array(by_t.get(t, [])); B = np.array(by_t.get(t + 1, []))
        if len(A) < 5 or len(B) < 5: continue
        pa, pb = pos[A], pos[B]
        M = mutual_matches(pa, pb, v, gate)
        if (variant >= "v2" or variant == "v5") and len(M) >= 5:
            v = v + np.median([pb[jb] - pa[ia] - v for ia, jb, _, _ in M], axis=0)
            M = mutual_matches(pa, pb, v, gate)
        if len(M) < 5: continue
        if variant >= "v3" or variant == "v5":
            ea = {ia for ia, *_ in M}; eb = {jb for _, jb, *_ in M}
            M2 = mutual_matches(pa, pb, v, gate2, exclude_a=ea, exclude_b=eb)
            M = M + M2
        agree = float(np.mean([int(B[jb]) in out_of[int(A[ia])] for ia, jb, *_ in M]))
        if agree <= max_agree:
            for ia, jb, *_ in M: replace(int(A[ia]), int(B[jb]))
        elif variant >= "v4" or variant == "v5":
            tb = cKDTree(pb)
            for ia, jb, dist, ratio in M:
                a, m = int(A[ia]), int(B[jb])
                if m in out_of[a] or ratio < 2.0: continue
                # the stack's own target: inconsistent with the measured motion?
                tgt = next(iter(out_of[a])) if out_of[a] else None
                if tgt is not None and np.linalg.norm(pos[tgt] - (pa[ia] + v)) <= gate: continue
                replace(a, m)
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--variants", default="v0,v1,v2,v3,v4")
    args = ap.parse_args()
    sub = pd.read_csv(args.submission); gt = ROOT / "data/train"
    stems = sorted(sub.dataset.unique())
    graphs = {ds: film_graph(sub, ds) for ds in stems}
    shifts = {ds: np.load(ROOT / f"work/shifts/{ds}.npz") for ds in stems}
    base = []
    for ds in stems:
        b = score(*graphs[ds], gt / f"{ds}.geff"); b["dataset"] = ds; base.append(b)
    B = summarise(base)
    print(f"base: {B['score']:.4f}")
    for var in args.variants.split(","):
        rows = []
        for ds in stems:
            tzyx, e = graphs[ds]
            V = shifts[ds]["v"] if var in ("v0", "v5") else shifts[ds]["vr"]
            e2 = relink(tzyx, e, V, var)
            r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; rows.append(r)
        for emb in ("44b6", "6bba", "all"):
            sb = [r for r in base if emb == "all" or r["dataset"].startswith(emb)]; sn = [r for r in rows if emb == "all" or r["dataset"].startswith(emb)]
            Bb, N = summarise(sb), summarise(sn)
            tp = sum(r["edge_tp"] for r in sn) - sum(r["edge_tp"] for r in sb); fp = sum(r["edge_fp"] for r in sn) - sum(r["edge_fp"] for r in sb)
            print(f"  {var} {emb:4s}: {N['score']-Bb['score']:+.4f}  edgeTP {tp:+d} edgeFP {fp:+d}", end="")
        per = np.array([r["adj_edge_jaccard"] for r in rows]) - np.array([r["adj_edge_jaccard"] for r in base])
        print(f"   | films worse >0.003: {int((per < -0.003).sum())}, min {per.min():+.4f}")


if __name__ == "__main__":
    main()
