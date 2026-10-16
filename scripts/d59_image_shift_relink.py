#!/usr/bin/env python
"""D59 / J3: image-measured global shifts, then a compensated relink where the stack was fooled.

The field of view jumps by 5-17 um at ~6% of transitions (time gaps, stage glitches,
often paired with a frozen duplicate frame). Positions alone cannot see it: the cell
field is quasi-periodic (NN spacing ~9 um) so a shifted field lands cells on other
cells' old places and every position-only linker -- the stack's, ours -- links each
cell to a 2 um impostor. The image can see it: FFT cross-correlation of band-passed,
4x-pooled consecutive volumes gives the global shift v (b ~ a + v for the same cell).

Per transition: v = image shift; if |v| >= min_shift, match nodes at t to nodes at
t+1 by shift-compensated mutual nearest neighbour (gate um); if the stack already
agrees with most of those matches (collective flow it tracked), leave it; otherwise
replace the stack's edges for the matched nodes (never touching forks).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR, open_volume, read_frame, read_gt  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def _prep(v: np.ndarray, f: int) -> np.ndarray:
    Z, Y, X = v.shape
    p = v[:, :Y // f * f, :X // f * f].astype(np.float32).reshape(Z, Y // f, f, X // f, f).mean(axis=(2, 4))
    p -= p.mean(); p /= (p.std() + 1e-6)
    return p - gaussian_filter(p, (2, 4, 4))


def image_shift(a: np.ndarray, b: np.ndarray, f: int = 4, max_z: int = 8, max_xy_um: float = 24.0):
    """Global translation v (um, z/y/x) with b(x) ~ a(x - v), i.e. a cell at p in a sits at p + v in b.
    Returns (v, peak/zero-lag ratio)."""
    pa, pb = _prep(a, f), _prep(b, f)
    r = np.fft.ifftn(np.fft.fftn(pb) * np.conj(np.fft.fftn(pa))).real   # r[d] = sum_x pb[x] pa[x - d]
    r = np.fft.fftshift(r); c = np.array(r.shape) // 2
    mxy = int(round(max_xy_um / (f * SCALE_ARR[1])))
    win = r[c[0] - max_z:c[0] + max_z + 1, c[1] - mxy:c[1] + mxy + 1, c[2] - mxy:c[2] + mxy + 1]
    iz, iy, ix = np.unravel_index(np.argmax(win), win.shape)
    v_vox = np.array([iz - max_z, (iy - mxy) * f, (ix - mxy) * f], float)
    zero = r[c[0], c[1], c[2]]
    return v_vox * SCALE_ARR, float(win.max() / zero) if zero > 0 else float("inf")


def relink(tzyx, e, shifts: dict, min_shift: float, gate: float, max_agree: float, log: list | None, ds: str):
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    edges = {(int(s), int(d)) for s, d in e}; out_of = defaultdict(set); in_of = {}
    for s, d in edges: out_of[s].add(d); in_of[d] = s
    for t, (v, ratio) in shifts.items():
        mag = float(np.linalg.norm(v))
        if mag < min_shift: continue
        A = np.array(by_t.get(t, [])); B = np.array(by_t.get(t + 1, []))
        if len(A) < 5 or len(B) < 5: continue
        pa, pb = pos[A], pos[B]
        d_ab, j_ab = cKDTree(pb).query(pa + v); d_ba, i_ba = cKDTree(pa + v).query(pb)
        M = [(ia, jb) for ia, (d, jb) in enumerate(zip(d_ab, j_ab)) if d <= gate and i_ba[jb] == ia]
        if len(M) < 5:
            if log is not None: log.append(dict(dataset=ds, t=t, shift=mag, ratio=ratio, n_match=len(M), agree=np.nan, applied=0, changed=0)); continue
        agree = float(np.mean([int(B[jb]) in out_of[int(A[ia])] for ia, jb in M]))
        applied = 0; changed = 0
        if agree <= max_agree:
            applied = 1
            for ia, jb in M:
                a, m = int(A[ia]), int(B[jb])
                if m in out_of[a] or len(out_of[a]) >= 2: continue
                for d_ in list(out_of[a]): edges.discard((a, d_)); in_of.pop(d_, None)
                out_of[a] = set()
                if m in in_of:
                    s0 = in_of[m]; edges.discard((s0, m)); out_of[s0].discard(m)
                edges.add((a, m)); out_of[a].add(m); in_of[m] = a; changed += 1
        if log is not None: log.append(dict(dataset=ds, t=t, shift=mag, ratio=ratio, n_match=len(M), match_frac=len(M) / len(A), agree=agree, applied=applied, changed=changed, vz=v[0], vy=v[1], vx=v[2]))
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--gt-dir", default=str(ROOT / "data/train"))
    ap.add_argument("--min-shift", type=float, default=4.0)
    ap.add_argument("--gate", type=float, default=3.5)
    ap.add_argument("--max-agree", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "work/d59_image_shift.csv"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    sub = pd.read_csv(args.submission); gt = Path(args.gt_dir)
    stems = sorted(sub.dataset.unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    base_rows, new_rows, logs, val = [], [], [], []
    for ds in stems:
        tzyx, e = film_graph(sub, ds)
        vol = open_volume(gt / f"{ds}.zarr"); T = vol.shape[0]
        # GT mean displacement per transition, for validating the detector
        ids, g, gedges = read_gt(gt / f"{ds}.geff"); order = {int(i): k for k, i in enumerate(ids)}
        gt_v = defaultdict(list)
        for s, d in gedges:
            a_, b_ = order[int(s)], order[int(d)]; gt_v[int(g[a_, 0])].append((g[b_, 1:] - g[a_, 1:]) * SCALE_ARR)
        shifts = {}
        prev = read_frame(vol, 0)
        for t in range(T - 1):
            cur = read_frame(vol, t + 1)
            v, ratio = image_shift(prev, cur)
            shifts[t] = (v, ratio)
            if t in gt_v and len(gt_v[t]) >= 5:
                gm = np.mean(gt_v[t], axis=0)
                val.append(dict(dataset=ds, t=t, img=float(np.linalg.norm(v)), gt_mag=float(np.linalg.norm(gm)), cos=float(np.dot(v, gm) / (np.linalg.norm(v) * np.linalg.norm(gm) + 1e-6)), ratio=ratio))
            prev = cur
        b = score(tzyx, e, gt / f"{ds}.geff"); b["dataset"] = ds; base_rows.append(b)
        e2 = relink(tzyx, e, shifts, args.min_shift, args.gate, args.max_agree, logs, ds)
        r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; new_rows.append(r)
        print(f"  {ds}: adjJ {b['adj_edge_jaccard']:.4f} -> {r['adj_edge_jaccard']:.4f} ({r['adj_edge_jaccard']-b['adj_edge_jaccard']:+.4f})  edges {len(e)} -> {len(e2)}", flush=True)
    lg = pd.DataFrame(logs); lg.to_csv(Path(args.out).with_name(Path(args.out).stem + "_log.csv"), index=False)
    va = pd.DataFrame(val); va.to_csv(Path(args.out).with_name(Path(args.out).stem + "_val.csv"), index=False)
    big = va[va.gt_mag > 8]; print(f"\ndetector vs GT (transitions with >= 5 annotated edges): GT jumps > 8 um: {len(big)}; image |v| >= 4 on {int((big.img >= 4).sum())} of them, cos median {big.cos.median():.2f}; "
          f"non-jump (GT < 3): image |v| >= 4 on {(va[va.gt_mag < 3].img >= 4).mean():.3f}")
    ap_ = lg[lg.applied == 1] if len(lg) else lg
    print(f"transitions |v| >= {args.min_shift}: {len(lg)}; applied (stack agreement <= {args.max_agree}): {len(ap_)} in {ap_.dataset.nunique() if len(ap_) else 0} films; edges changed {int(ap_.changed.sum()) if len(ap_) else 0}")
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
