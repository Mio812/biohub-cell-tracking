#!/usr/bin/env python
"""D65: E variants on the 87-film GT bed (edge-level statistics, both embryos).

In the 0.947 block the teams are separated by ~0.0002 of exact score, so +0.0005 of
true gain is ~50 ranks. E as shipped: remove a stack edge iff our positions-only
linker (consensus k=12, spacing-ratio gate) would not draw it; never division edges.
On 87 films: edge TP -6 / FP -46, +0.0005. Pre-declared variants:
  E0      as shipped
  Emut    remove only if our linker assigns BOTH endpoints elsewhere (or leaves both unlinked)
  Ek8/Ek16  consensus neighbourhood 8 / 16
  Enull   our linker with an explicit null cost (a tighter linker -> more vetoes)
  E0+gap  E0 then close (track end at t, track start at t+1) pairs our linker draws
          at <= 3 um, unambiguous (2nd/1st >= 2), mutual
Everything scored with the official metric before/after, per embryo."""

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
from biohub.link import link_frames  # noqa: E402
from biohub.pipeline import TrackConfig  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

cfg = TrackConfig()


def our_links(tzyx, k=12, null_cost=None):
    """Our linker's (a -> b) pairs for every consecutive frame pair, as a set of (src_idx, dst_idx)."""
    t_all = tzyx[:, 0].astype(int); by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    ours = set(); gate_of = {}
    for t in sorted(by_t):
        if t + 1 not in by_t: continue
        A = np.array(by_t[t]); B = np.array(by_t[t + 1]); a = tzyx[A, 1:]; b = tzyx[B, 1:]
        if len(a) == 0 or len(b) == 0: continue
        gate = cfg.max_link_dist_um
        if cfg.link_gate_spacing_ratio is not None and len(a) > 3:
            d, _ = cKDTree(a * SCALE_ARR).query(a * SCALE_ARR, k=2); lo, hi = cfg.link_gate_bounds_um
            gate = float(np.clip(cfg.link_gate_spacing_ratio * float(np.median(d[:, 1])), lo, hi))
        gate_of[t] = gate
        m = link_frames(a, b, predicted_a=None, max_dist_um=gate, consensus_k=k, consensus_passes=cfg.consensus_passes,
                        null_cost_um=(cfg.null_cost_um if null_cost is None else null_cost))
        for i, j in m: ours.add((int(A[i]), int(B[j])))
    return ours, gate_of


def apply_E(tzyx, e, ours, mode="E0"):
    n = len(tzyx); outdeg = np.bincount(e[:, 0], minlength=n)
    src_to = defaultdict(set); dst_from = {}
    for s, d in ours: src_to[s].add(d); dst_from[d] = s
    keep = []
    for s, d in e:
        s, d = int(s), int(d)
        if outdeg[s] >= 2: keep.append(True); continue           # never a division edge
        agree = (s, d) in ours
        if mode == "E0":
            keep.append(agree)
        elif mode == "Emut":
            # remove only if our linker put s elsewhere AND d elsewhere (or both unlinked) -- both endpoints disagree
            s_else = (len(src_to[s]) > 0 and d not in src_to[s]) or len(src_to[s]) == 0
            d_else = (d in dst_from and dst_from[d] != s) or d not in dst_from
            keep.append(agree or not (s_else and d_else))
    return e[np.array(keep, bool)]


def e_replace(tzyx, e_orig, e_after, ours):
    """After E0's removals: for each removed stack edge (s, d), add our linker's edge (s, b) if b is an
    orphan in the stack graph (no predecessor) and s has no remaining successor."""
    n = len(tzyx)
    indeg = np.bincount(e_orig[:, 1], minlength=n)
    kept = {(int(a), int(b)) for a, b in e_after}; out_of = defaultdict(set); in_of = {}
    for a, b in kept: out_of[a].add(b); in_of[b] = a
    removed = {(int(a), int(b)) for a, b in e_orig} - kept
    src_to = defaultdict(set)
    for a, b in ours: src_to[a].add(b)
    add = []
    for s, d in removed:
        if out_of[s]: continue
        for b in src_to[s]:
            if indeg[b] == 0 and b not in in_of:
                add.append((s, b)); out_of[s].add(b); in_of[b] = s; break
    return (np.vstack([e_after, np.array(add, dtype=np.int64).reshape(-1, 2)]) if add else e_after), len(add)


def close_gaps(tzyx, e, ours, gate=3.0, ratio_min=2.0):
    n = len(tzyx); outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    ends = [i for i in range(n) if outdeg[i] == 0]; starts_by_t = defaultdict(list)
    for j in range(n):
        if indeg[j] == 0: starts_by_t[int(t_all[j])].append(j)
    add = []; used = set()
    for i in ends:
        S = starts_by_t.get(int(t_all[i]) + 1, [])
        if len(S) < 1: continue
        tree = cKDTree(pos[S]); d, j = tree.query(pos[i], k=min(2, len(S)))
        d = np.atleast_1d(d); j = np.atleast_1d(j)
        if d[0] > gate or (len(d) > 1 and d[1] / max(d[0], 1e-6) < ratio_min): continue
        m = S[int(j[0])]
        if m in used or (i, m) not in ours: continue         # only pairs our linker draws
        add.append((i, m)); used.add(m)
    return np.vstack([e, np.array(add, dtype=np.int64).reshape(-1, 2)]) if add else e, len(add)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--variants", default="E0,Emut,Ek8,Ek16,Enull,E0+gap")
    args = ap.parse_args()
    sub = pd.read_csv(args.submission); gt = ROOT / "data/train"; stems = sorted(sub.dataset.unique())
    graphs = {ds: film_graph(sub, ds) for ds in stems}
    base = []
    for ds in stems:
        b = score(*graphs[ds], gt / f"{ds}.geff"); b["dataset"] = ds; base.append(b)
    cache = {}
    for var in args.variants.split(","):
        rows = []; n_add = 0
        for ds in stems:
            tzyx, e = graphs[ds]
            k = 8 if var == "Ek8" else (16 if var == "Ek16" else 12); nc = 3.0 if var == "Enull" else None
            key = (ds, k, nc)
            if key not in cache: cache[key] = our_links(tzyx, k, nc)
            ours, _ = cache[key]
            e2 = apply_E(tzyx, e, ours, "Emut" if var == "Emut" else "E0")
            if var == "Erep":
                e2, na = e_replace(tzyx, e, e2, ours); n_add += na
            if var.endswith("+gap"):
                e2, na = close_gaps(tzyx, e2, ours); n_add += na
            r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; rows.append(r)
        for emb in ("44b6", "6bba", "all"):
            sb = [r for r in base if emb == "all" or r["dataset"].startswith(emb)]; sn = [r for r in rows if emb == "all" or r["dataset"].startswith(emb)]
            B, N = summarise(sb), summarise(sn)
            tp = sum(r["edge_tp"] for r in sn) - sum(r["edge_tp"] for r in sb); fp = sum(r["edge_fp"] for r in sn) - sum(r["edge_fp"] for r in sb)
            print(f"  {var:7s} {emb:4s}: {N['score']-B['score']:+.5f}  edgeTP {tp:+d} edgeFP {fp:+d}", end="")
        per = np.array([r["adj_edge_jaccard"] for r in rows]) - np.array([r["adj_edge_jaccard"] for r in base])
        print(f"   | worse >0.002: {int((per < -0.002).sum())}, min {per.min():+.4f}" + (f", gaps added {n_add}" if n_add else ""))


if __name__ == "__main__":
    main()
