#!/usr/bin/env python
"""First-look EDA: inventory, image statistics, and ground-truth geometry.

Everything here exists to pin down the *physical* priors the detector needs
(nucleus scale, inter-cell spacing, frame-to-frame motion) rather than to
produce plots for their own sake.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from biohub.data import (  # noqa: E402
    SCALE_ARR, estimated_n_nodes, list_samples, open_volume, read_frame, read_gt,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, default=Path("data/train"))
    ap.add_argument("--test-dir", type=Path, default=Path("data/test"))
    ap.add_argument("--max-samples", type=int, default=8)
    args = ap.parse_args()

    for split, d in (("train", args.train_dir), ("test", args.test_dir)):
        if not d.exists():
            print(f"[{split}] missing: {d}")
            continue
        samples = list_samples(d)
        by_embryo: dict[str, int] = defaultdict(int)
        for s in samples:
            by_embryo[s.embryo] += 1
        print(f"\n[{split}] {len(samples)} samples, {len(by_embryo)} embryos")
        for e, n in sorted(by_embryo.items()):
            print(f"    embryo {e}: {n} samples")

    samples = list_samples(args.train_dir)
    if not samples:
        return

    print("\n=== per-sample ===")
    print(f"{'sample':<34} {'shape':<22} {'GT nodes':>9} {'est_total':>10} "
          f"{'ratio':>6} {'edges':>7} {'div':>5}")
    spacings, steps, n_ratio = [], [], []
    dt_all, div_frac, gap_frac = [], [], []
    for s in samples[: args.max_samples]:
        arr = open_volume(s.zarr_path)
        shape = tuple(arr.shape)
        if not s.has_gt:
            print(f"{s.name:<34} {str(shape):<22} {'-':>9}")
            continue
        ids, tzyx, edges = read_gt(s.geff_path)
        est = estimated_n_nodes(s.geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        eidx = np.array([[order[int(a)], order[int(b)]] for a, b in edges]).reshape(-1, 2)
        if len(eidx):
            _, cnt = np.unique(eidx[:, 0], return_counts=True)
        else:
            cnt = np.array([])
        ndiv = int((cnt >= 2).sum()) if len(cnt) else 0
        ratio = len(ids) / est if est == est and est > 0 else float("nan")
        n_ratio.append(ratio)
        print(f"{s.name:<34} {str(shape):<22} {len(ids):>9} {est:>10.0f} "
              f"{ratio:>6.3f} {len(eidx):>7} {ndiv:>5}")

        # --- Decides whether gap-closing and divisions are trunk or post-processing ---
        if len(eidx):
            dt = (tzyx[eidx[:, 1], 0] - tzyx[eidx[:, 0], 0]).astype(int)
            dt_all.append(dt)
            # Second-daughter edges are unreachable by pure 1-to-1 matching, so
            # ignoring divisions costs this fraction of GT edges as FN.
            src, cnt2 = np.unique(eidx[:, 0], return_counts=True)
            div_frac.append((cnt2 - 1).clip(min=0).sum() / len(eidx))
            gap_frac.append(float((dt > 1).mean()))

        for t in np.unique(tzyx[:, 0])[:12]:
            pts = tzyx[tzyx[:, 0] == t][:, 1:] * SCALE_ARR
            if len(pts) > 3:
                d, _ = cKDTree(pts).query(pts, k=2)
                spacings.append(d[:, 1])
        if len(eidx):
            disp = (tzyx[eidx[:, 1], 1:] - tzyx[eidx[:, 0], 1:]) * SCALE_ARR
            steps.append(np.linalg.norm(disp, axis=1))

    if spacings:
        sp = np.concatenate(spacings)
        print(f"\nGT nearest-neighbour spacing (um): median {np.median(sp):.2f}  "
              f"p10 {np.percentile(sp,10):.2f}  p90 {np.percentile(sp,90):.2f}")
    if steps:
        st = np.concatenate(steps)
        print(f"GT per-frame displacement (um):    median {np.median(st):.2f}  "
              f"p90 {np.percentile(st,90):.2f}  p99 {np.percentile(st,99):.2f}  "
              f"max {st.max():.2f}")
    if dt_all:
        dt = np.concatenate(dt_all)
        vals, cnts = np.unique(dt, return_counts=True)
        dist = "  ".join(f"dt={v}:{c/len(dt):.4f}" for v, c in zip(vals, cnts) if c / len(dt) > 1e-4)
        print("")
        print(f"GT edge temporal span:             {dist}")
        print(f"GT edges spanning >1 frame:        {np.mean(gap_frac):.4f}"
              f"   <- if large, gap-closing is TRUNK not post-processing")
        print(f"GT second-daughter edge fraction:  {np.mean(div_frac):.4f}"
              f"   <- edge-Jaccard FN cost of ignoring divisions")

    if n_ratio:
        r = np.asarray(n_ratio)
        print(f"GT labelled / estimated total:     median {np.nanmedian(r):.3f}  "
              f"min {np.nanmin(r):.3f}  max {np.nanmax(r):.3f}   <- GT sparsity")

    s = samples[0]
    arr = open_volume(s.zarr_path)
    f = read_frame(arr, 0)
    print(f"\nframe dtype {f.dtype}  min {f.min()}  max {f.max()}  "
          f"p50 {np.percentile(f,50):.0f}  p99 {np.percentile(f,99):.0f}  "
          f"p99.9 {np.percentile(f,99.9):.0f}")


if __name__ == "__main__":
    main()
