#!/usr/bin/env python
"""D58 / J2: coherent-motion relink for time-gap jumps, as a post-layer on the stack's graph.

D55-D57: 5.7% of frame transitions are time gaps (often after a frozen, duplicated
frame) where a region of cells moves 5-17 um in one coherent direction; the stack
links each such cell to a 2 um neighbour instead (34% of its wrong links, and most
of the wrong links at the big jumps). Every cell in the moved region shares the
displacement, so it can be found without images: for node a at t, look at the
displacement vectors from a's k spatial neighbours (at t) to every node at t+1
within R; a coherent motion is a 3D-histogram mode supported by most of the
neighbours. If that mode is a large step (> min_jump) with support >= min_support
and the stack's edge from a does not go to the node at a + mode (within gate),
re-link a there (mutual after compensation). Normal transitions have a small mode
and are left alone. Positions only, like E.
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


def coherent_relink(tzyx: np.ndarray, e: np.ndarray, k: int = 12, R: float = 18.0, bin_um: float = 2.0,
                    min_jump: float = 5.0, min_support: float = 0.6, gate: float = 3.5,
                    log: list | None = None, ds: str = "") -> np.ndarray:
    n = len(tzyx)
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    edges = {(int(s), int(d)) for s, d in e}
    out_of = defaultdict(set); in_of = {}
    for s, d in edges: out_of[s].add(d); in_of[d] = s
    for t in sorted(by_t):
        A = np.array(by_t[t]); B = np.array(by_t.get(t + 1, []))
        if len(A) < k + 1 or len(B) < 5: continue
        pa, pb = pos[A], pos[B]
        ta, tb = cKDTree(pa), cKDTree(pb)
        _, nbr = ta.query(pa, k=min(k + 1, len(A)))          # includes self
        cand = tb.query_ball_point(pa, R)                      # candidates at t+1 per node of A
        # per node: mode of neighbour->candidate displacement vectors (one vote per neighbour per bin)
        props = {}                                             # ia -> (target index in B, |mode|, support)
        for ia in range(len(A)):
            bins = defaultdict(set); vecs = defaultdict(list)
            for jn in nbr[ia]:
                p = pa[jn]
                for jb in cand[jn]:
                    v = pb[jb] - p
                    key = tuple(np.floor(v / bin_um).astype(int))
                    bins[key].add(jn); vecs[key].append(v)
            if not bins: continue
            # merge each bin with its 26 neighbours for the vote count (coarse-to-fine)
            best_key, best_votes = None, 0
            keys = list(bins)
            keyset = set(keys)
            for key in keys:
                voters = set()
                for dz in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            kk = (key[0] + dz, key[1] + dy, key[2] + dx)
                            if kk in keyset: voters |= bins[kk]
                if len(voters) > best_votes: best_key, best_votes = key, len(voters)
            support = best_votes / len(nbr[ia])
            allv = []
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        kk = (best_key[0] + dz, best_key[1] + dy, best_key[2] + dx)
                        if kk in vecs: allv.extend(vecs[kk])
            mode = np.mean(allv, axis=0)
            mag = float(np.linalg.norm(mode))
            if mag <= min_jump or support < min_support: continue
            d, jb = tb.query(pa[ia] + mode)
            if d > gate: continue
            props[ia] = (int(jb), mag, support)
        if not props: continue
        # mutual: a target may be claimed by one a only (the closest after compensation)
        claim = {}
        for ia, (jb, mag, sup) in props.items():
            dd = float(np.linalg.norm(pb[jb] - pa[ia]))
            if jb not in claim or dd < claim[jb][1]: claim[jb] = (ia, dd)
        changed = 0; kept = 0
        for jb, (ia, _) in claim.items():
            a, m = int(A[ia]), int(B[jb])
            if m in out_of[a]: kept += 1; continue
            if len(out_of[a]) >= 2: continue                   # never touch a fork
            for d_ in list(out_of[a]): edges.discard((a, d_)); in_of.pop(d_, None)
            out_of[a] = set()
            if m in in_of:
                s0 = in_of[m]; edges.discard((s0, m)); out_of[s0].discard(m)
            edges.add((a, m)); out_of[a].add(m); in_of[m] = a; changed += 1
        if log is not None and (changed or kept):
            mags = [v[1] for v in props.values()]
            log.append(dict(dataset=ds, t=t, n_jump_nodes=len(props), changed=changed, already=kept, mode_mag_median=float(np.median(mags))))
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--gt-dir", default=str(ROOT / "data/train"))
    ap.add_argument("--k", type=int, default=12); ap.add_argument("--R", type=float, default=18.0)
    ap.add_argument("--min-jump", type=float, default=5.0); ap.add_argument("--min-support", type=float, default=0.6)
    ap.add_argument("--gate", type=float, default=3.5)
    ap.add_argument("--out", default=str(ROOT / "work/d58_coherent_relink.csv"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    sub = pd.read_csv(args.submission); gt = Path(args.gt_dir)
    stems = sorted(sub.dataset.unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    base_rows, new_rows, logs = [], [], []
    for ds in stems:
        tzyx, e = film_graph(sub, ds)
        b = score(tzyx, e, gt / f"{ds}.geff"); b["dataset"] = ds; base_rows.append(b)
        e2 = coherent_relink(tzyx, e, args.k, args.R, 2.0, args.min_jump, args.min_support, args.gate, logs, ds)
        r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; new_rows.append(r)
        print(f"  {ds}: adjJ {b['adj_edge_jaccard']:.4f} -> {r['adj_edge_jaccard']:.4f} ({r['adj_edge_jaccard']-b['adj_edge_jaccard']:+.4f})  edges {len(e)} -> {len(e2)}", flush=True)
    lg = pd.DataFrame(logs); lg.to_csv(Path(args.out).with_name(Path(args.out).stem + "_log.csv"), index=False)
    print(f"\ntransitions with coherent jumps: {len(lg)} in {lg.dataset.nunique() if len(lg) else 0} films; edges changed {int(lg.changed.sum()) if len(lg) else 0}, already right {int(lg.already.sum()) if len(lg) else 0}")
    for emb in ("44b6", "6bba", "all"):
        sb = [r for r in base_rows if emb == "all" or r["dataset"].startswith(emb)]; sn = [r for r in new_rows if emb == "all" or r["dataset"].startswith(emb)]
        if not sb: continue
        B, N = summarise(sb), summarise(sn)
        tp = sum(r["edge_tp"] for r in sn) - sum(r["edge_tp"] for r in sb); fp = sum(r["edge_fp"] for r in sn) - sum(r["edge_fp"] for r in sb)
        print(f"  {emb:4s} films={len(sb):3d}: score {B['score']:.4f} -> {N['score']:.4f} ({N['score']-B['score']:+.4f})  adjJ {N['adj_edge_jaccard']-B['adj_edge_jaccard']:+.4f}  divJ {N['division_jaccard']-B['division_jaccard']:+.4f}  edgeTP {tp:+d} edgeFP {fp:+d}")
    per = pd.DataFrame({"dataset": [r["dataset"] for r in base_rows], "before": [r["adj_edge_jaccard"] for r in base_rows], "after": [r["adj_edge_jaccard"] for r in new_rows]}); per["delta"] = per.after - per.before
    print(f"per-film adjJ: worse by >0.003 in {int((per.delta < -0.003).sum())}, better by >0.003 in {int((per.delta > 0.003).sum())}; min {per.delta.min():+.4f} max {per.delta.max():+.4f}")
    pd.DataFrame(new_rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
