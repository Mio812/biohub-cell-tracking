#!/usr/bin/env python
"""D64: regional (block-wise) shifts on top of E+J2. At transitions whose GLOBAL shift is
below J2's threshold, a region may still jump (GT median step 5-8 um at 73 such transitions,
9.4% wrong links). Split each volume into 2x2x2 blocks, cross-correlate each block with
the same block of the next frame, and where a block's shift is >= min_shift with a clear
peak, relink the nodes inside that block with the J2 rule (median re-estimate, second pass,
per-pair rule)."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR, open_volume, read_frame  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from d62_jump_relink_v2 import mutual_matches  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

F = 4


def prep(v):
    Z, Y, X = v.shape
    p = v[:, :Y // F * F, :X // F * F].astype(np.float32).reshape(Z, Y // F, F, X // F, F).mean(axis=(2, 4))
    p -= p.mean(); p /= (p.std() + 1e-6)
    return p - gaussian_filter(p, (2, 4, 4))


def block_shift(pa, pb, max_z=8, max_xy=6):
    r = np.fft.fftshift(np.fft.ifftn(np.fft.fftn(pb) * np.conj(np.fft.fftn(pa))).real); c = np.array(r.shape) // 2
    win = r[c[0] - max_z:c[0] + max_z + 1, c[1] - max_xy:c[1] + max_xy + 1, c[2] - max_xy:c[2] + max_xy + 1]
    iz, iy, ix = np.unravel_index(np.argmax(win), win.shape)
    v = np.array([iz - max_z, (iy - max_xy) * F, (ix - max_xy) * F], float) * SCALE_ARR
    zero = r[c[0], c[1], c[2]]
    return v, (float(win.max() / zero) if zero > 0 else float("inf"))


def main() -> None:
    sub = pd.read_csv(ROOT / "work/c_local/submission.csv"); gt = ROOT / "data/train"      # E+J2 output
    base, rows = [], []; n_applied = 0; n_changed = 0
    for ds in sorted(sub.dataset.unique()):
        tzyx, e = film_graph(sub, ds)
        b = score(tzyx, e, gt / f"{ds}.geff"); b["dataset"] = ds; base.append(b)
        Vg = np.load(ROOT / f"work/shifts/{ds}.npz")["v"]
        vol = open_volume(gt / f"{ds}.zarr"); T = vol.shape[0]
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
        prev = prep(read_frame(vol, 0)); Zp, Yp, Xp = prev.shape
        for t in range(T - 1):
            cur = prep(read_frame(vol, t + 1)); pa_, pb_ = prev, cur; prev = cur
            if np.linalg.norm(Vg[t]) >= 4.0: continue                     # J2's territory
            A = np.array(by_t.get(t, [])); B = np.array(by_t.get(t + 1, []))
            if len(A) < 20 or len(B) < 20: continue
            for bz in (0, 1):
                for by in (0, 1):
                    for bx in (0, 1):
                        sl = (slice(bz * Zp // 2, (bz + 1) * Zp // 2), slice(by * Yp // 2, (by + 1) * Yp // 2), slice(bx * Xp // 2, (bx + 1) * Xp // 2))
                        v, ratio = block_shift(pa_[sl], pb_[sl])
                        if np.linalg.norm(v) < 4.0 or ratio < 1.3: continue
                        # nodes of A inside this block (voxel coords)
                        z0, z1 = bz * 32, (bz + 1) * 32; y0, y1 = by * 128, (by + 1) * 128; x0, x1 = bx * 128, (bx + 1) * 128
                        inA = [i for i in A if z0 <= tzyx[i, 1] < z1 and y0 <= tzyx[i, 2] < y1 and x0 <= tzyx[i, 3] < x1]
                        if len(inA) < 8: continue
                        pa, pb = pos[inA], pos[B]
                        M = mutual_matches(pa, pb, v, 3.5)
                        if len(M) >= 5:
                            v = v + np.median([pb[jb] - pa[ia] - v for ia, jb, _, _ in M], axis=0); M = mutual_matches(pa, pb, v, 3.5)
                        if len(M) < 5: continue
                        ea = {ia for ia, *_ in M}; eb = {jb for _, jb, *_ in M}
                        M = M + mutual_matches(pa, pb, v, 5.0, ea, eb)
                        agree = float(np.mean([int(B[jb]) in out_of[int(inA[ia])] for ia, jb, *_ in M]))
                        c = 0
                        if agree <= 0.5:
                            for ia, jb, *_ in M: c += replace(int(inA[ia]), int(B[jb]))
                        else:
                            for ia, jb, dist, ratio_ in M:
                                a, m = int(inA[ia]), int(B[jb])
                                if m in out_of[a] or ratio_ < 2.0: continue
                                tgt = next(iter(out_of[a])) if out_of[a] else None
                                if tgt is not None and np.linalg.norm(pos[tgt] - (pa[ia] + v)) <= 3.5: continue
                                c += replace(a, m)
                        n_changed += c; n_applied += int(c > 0)
        e2 = np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)
        r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; rows.append(r)
        print(f"  {ds}: {b['adj_edge_jaccard']:.4f} -> {r['adj_edge_jaccard']:.4f} ({r['adj_edge_jaccard']-b['adj_edge_jaccard']:+.4f})", flush=True)
    print(f"\nblock relink: {n_applied} block-transitions applied, {n_changed} edges changed")
    for emb in ("44b6", "6bba", "all"):
        sb = [r for r in base if emb == "all" or r["dataset"].startswith(emb)]; sn = [r for r in rows if emb == "all" or r["dataset"].startswith(emb)]
        B, N = summarise(sb), summarise(sn)
        tp = sum(r["edge_tp"] for r in sn) - sum(r["edge_tp"] for r in sb); fp = sum(r["edge_fp"] for r in sn) - sum(r["edge_fp"] for r in sb)
        print(f"  {emb:4s}: {B['score']:.4f} -> {N['score']:.4f} ({N['score']-B['score']:+.4f})  edgeTP {tp:+d} edgeFP {fp:+d}")
    per = np.array([r["adj_edge_jaccard"] for r in rows]) - np.array([r["adj_edge_jaccard"] for r in base])
    print(f"  films worse >0.003: {int((per < -0.003).sum())}, min {per.min():+.4f}, max {per.max():+.4f}")


if __name__ == "__main__":
    main()
