#!/usr/bin/env python
"""D4 - density-balanced effect size for the scale-space peak mode.

Three things, all on one detection pass per setting:

1. **Density-balanced comparison.** scalespace@q=0.80 sits at N/N_true = 1.34
   while projection@q=0.80 sits at 0.98, so their recalls are not comparable.
   We sweep q for both modes, then read each mode's recall *at matched density*
   rather than extrapolating -- the recall/density curve is saturating, so a
   log-linear extrapolation understates the projection baseline near N/N_true=1
   and would flatter the new mode.

2. **Permutation null, not Poisson.** A Poisson null assumes uniformly scattered
   detections. Real detections are clustered (extra peaks pile onto nuclei that
   are already covered), which is why the measured recall/log-density slope is
   0.0177 against a Poisson prediction of 0.195 -- an 11x discrepancy. So chance
   recall is measured by cyclically shifting the detection cloud within the
   volume, which preserves its clustering, and reported as recall minus chance.

3. **Scale histograms.** Whether the extra detections concentrate at the boundary
   scales (index 0 and 5 have only one neighbour in sigma, so they are
   structurally easier to call a maximum) and whether the recovered GT sit at
   different scales than the extra detections. If the extra nodes are noise-scale
   and the recoveries are mid-scale, trimming boundary scales buys back the node
   cost for free.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import (  # noqa: E402
    SCALE_ARR, estimated_n_nodes, list_samples, open_volume, read_frame, read_gt,
)
from biohub.detect import detect_frame  # noqa: E402

GATE_UM = 7.0


def recall_of(det_zyx: np.ndarray, gt_zyx: np.ndarray) -> int:
    if len(det_zyx) == 0 or len(gt_zyx) == 0:
        return 0
    d, _ = cKDTree(det_zyx * SCALE_ARR).query(gt_zyx * SCALE_ARR, k=1)
    return int((d <= GATE_UM).sum())


def chance_recall(det_zyx: np.ndarray, gt_zyx: np.ndarray, shape,
                  rng: np.random.Generator, reps: int) -> float:
    """Recall after cyclically shifting the detection cloud.

    Preserves the point cloud's clustering, unlike a Poisson null.
    """
    if len(det_zyx) == 0 or len(gt_zyx) == 0:
        return 0.0
    tot = 0
    for _ in range(reps):
        off = np.array([rng.integers(s) for s in shape], dtype=float)
        shifted = (det_zyx + off) % np.asarray(shape, dtype=float)
        tot += recall_of(shifted, gt_zyx)
    return tot / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--nms-radius-um", type=float, default=2.0)
    args = ap.parse_args()

    sig = np.geomspace(1.5, 6.0, 7)
    rng = np.random.default_rng(1)
    by: dict[str, list] = {}
    for s in list_samples(ROOT / "data/train"):
        by.setdefault(s.embryo, []).append(s)
    per = max(1, args.samples // len(by))
    pick = [by[e][i] for e in sorted(by)
            for i in rng.choice(len(by[e]), per, replace=False)]

    # Frames are spread across the whole video, not taken from the head: detection
    # density drifts with development, and the first GT-bearing frames gave a
    # ratio 1.5x off the whole-video value.
    work = []
    for si, s in enumerate(pick):
        _, tzyx, _ = read_gt(s.geff_path)
        arr = open_volume(s.zarr_path)
        est_pf = estimated_n_nodes(s.geff_path) / 100.0
        have = np.unique(tzyx[:, 0]).astype(int)
        idx = np.unique(np.linspace(0, len(have) - 1, args.frames).astype(int))
        for t in have[idx]:
            gt = tzyx[tzyx[:, 0] == t][:, 1:]
            if len(gt):
                work.append((read_frame(arr, int(t)), gt, est_pf, si))
    print(f"{len(pick)} samples, {len(work)} GT-bearing frames spread over each video, "
          f"{sum(len(w[1]) for w in work)} GT nodes")

    grid = {
        "projection": [0.60, 0.70, 0.74, 0.80, 0.90],
        "scalespace": [0.70, 0.80, 0.86, 0.90, 0.95],
    }
    curves: dict[str, list] = {}
    print(f"\n{'mode':<12}{'q':>6}{'N/Ntrue':>9}{'recall':>9}{'chance':>9}{'lift':>9}")
    for mode, qs in grid.items():
        rows = []
        for q in qs:
            hit = tot = 0
            ch = 0.0
            per_np = np.zeros(len(pick)); per_nt = np.zeros(len(pick))
            for frame, gt, est_pf, si in work:
                d = detect_frame(frame, sig, response_quantile=q,
                                 nms_radius_um=args.nms_radius_um, peak_mode=mode)
                per_np[si] += len(d.zyx); per_nt[si] += est_pf
                tot += len(gt)
                hit += recall_of(d.zyx, gt)
                ch += chance_recall(d.zyx, gt, frame.shape, rng, args.reps)
            # Per-sample ratios, then their mean: the metric applies the penalty
            # per sample, so a pooled sum/sum ratio is the wrong statistic.
            ok = per_nt > 0
            per_ratio = per_np[ok] / per_nt[ok]
            ratio = float(per_ratio.mean())
            cv = float(per_ratio.std() / per_ratio.mean())
            r, c = hit / tot, ch / tot
            rows.append((q, ratio, r, c, cv))
            print(f"{mode:<12}{q:>6}{ratio:>9.2f}{r:>9.4f}{c:>9.4f}{r-c:>9.4f}{cv:>8.2f}")
        curves[mode] = rows

    def at_density(rows, target):
        """Recall and lift at a target N/N_true, by local linear interpolation."""
        dens = np.array([r[1] for r in rows])
        order = np.argsort(dens)
        dens = dens[order]
        rec = np.array([r[2] for r in rows])[order]
        lift = np.array([r[2] - r[3] for r in rows])[order]
        return (float(np.interp(target, dens, rec)),
                float(np.interp(target, dens, lift)))

    print("\n--- density-balanced comparison ---")
    for target in (1.00, 1.34):
        pr, pl = at_density(curves["projection"], target)
        sr, sl = at_density(curves["scalespace"], target)
        print(f"  at N/Ntrue = {target:.2f}:  projection recall {pr:.4f} (lift {pl:.4f})"
              f"   scalespace recall {sr:.4f} (lift {sl:.4f})"
              f"   delta {sr-pr:+.4f} (lift delta {sl-pl:+.4f})")

    print("\n--- scale histograms at q=0.80 ---")
    extra_sig, recov_sig, base_sig = Counter(), Counter(), Counter()
    for frame, gt, _, _ in work:
        dp = detect_frame(frame, sig, response_quantile=0.80,
                          nms_radius_um=args.nms_radius_um, peak_mode="projection")
        ds = detect_frame(frame, sig, response_quantile=0.80,
                          nms_radius_um=args.nms_radius_um, peak_mode="scalespace")
        for v in dp.sigma_um:
            base_sig[round(float(v), 2)] += 1
        if len(dp.zyx) and len(ds.zyx):
            tp = cKDTree(dp.zyx)
            dd, _ = tp.query(ds.zyx, k=1)
            for v in ds.sigma_um[dd > 0.5]:          # not present in projection
                extra_sig[round(float(v), 2)] += 1
            gp = recall_of(dp.zyx, gt)
            if gp < len(gt):
                dpd, _ = cKDTree(dp.zyx * SCALE_ARR).query(gt * SCALE_ARR, k=1)
                dsd, idx = cKDTree(ds.zyx * SCALE_ARR).query(gt * SCALE_ARR, k=1)
                newly = (dpd > GATE_UM) & (dsd <= GATE_UM)
                for v in ds.sigma_um[idx[newly]]:
                    recov_sig[round(float(v), 2)] += 1

    keys = sorted(set(base_sig) | set(extra_sig) | set(recov_sig))
    ne, nr = max(sum(extra_sig.values()), 1), max(sum(recov_sig.values()), 1)
    nb = max(sum(base_sig.values()), 1)
    print(f"{'sigma_um':>9}{'projection det':>16}{'EXTRA (4D only)':>18}"
          f"{'GT recovered':>15}")
    for k in keys:
        print(f"{k:>9}{base_sig[k]/nb:>16.3f}{extra_sig[k]/ne:>18.3f}"
              f"{recov_sig[k]/nr:>15.3f}")
    lo, hi = keys[0], keys[-1]
    print(f"\nboundary scales ({lo}, {hi}) hold "
          f"{(extra_sig[lo]+extra_sig[hi])/ne:.1%} of the extra detections "
          f"but {(recov_sig[lo]+recov_sig[hi])/nr:.1%} of the recovered GT")
    print(f"total: extra {sum(extra_sig.values())}  recovered GT {sum(recov_sig.values())}")


if __name__ == "__main__":
    main()
