#!/usr/bin/env python
"""Why are GT nodes missed? Sensitivity vs threshold vs peak picking.

Two disciplines this script exists to enforce, both learned the hard way:

1. **Null controls.** With ~313 detections per volume a Poisson null puts the
   median nearest detection at 8.41 um and P(<=15 um) at 98%. Any statistic of
   the form "something exists near the missed GT" is meaningless unless quoted
   against the rate at random locations, which we measure here.

2. **True physical neighbourhoods.** An earlier version took a *box* of
   +/-ceil(7/scale) voxels per axis: +/-8.1 um in z, +/-7.3 um in y/x, with
   corners reaching 13.2 um and 2.8x the volume of the real ellipsoid. That
   inflated every "has a peak within 7 um" rate and produced a result that
   contradicted the measured recall saturation. Neighbourhoods here are true
   7 um ellipsoids in physical space.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import (  # noqa: E402
    SCALE, SCALE_ARR, list_samples, open_volume, read_frame, read_gt,
)
from biohub.detect import _local_max_mask, _quantile_large, dog_stack  # noqa: E402

GATE_UM = 7.0
_MASKS: dict[tuple, torch.Tensor] = {}


def normalise(frame: np.ndarray, dev) -> torch.Tensor:
    vol = torch.as_tensor(frame, device=dev, dtype=torch.float32)
    lo, hi = torch.quantile(vol.flatten(), torch.tensor([0.01, 0.999], device=dev))
    return ((vol - lo) / torch.clamp(hi - lo, min=1e-6))[None, None]


def scale_space_peaks(stack: torch.Tensor, nms_radius_um: float) -> torch.Tensor:
    """4-D (sigma, z, y, x) local maxima, collapsed to a spatial mask."""
    ks = [max(1, int(round(nms_radius_um / s))) * 2 + 1 for s in SCALE]
    spatial = F.max_pool3d(
        stack[:, None], kernel_size=ks, stride=1, padding=[k // 2 for k in ks]
    )[:, 0]
    s_, z_, y_, x_ = stack.shape
    across = F.max_pool1d(
        stack.permute(1, 2, 3, 0).reshape(-1, 1, s_), kernel_size=3, stride=1, padding=1
    ).reshape(z_, y_, x_, s_).permute(3, 0, 1, 2)
    return ((stack >= spatial) & (stack >= across) & (stack > 0)).any(dim=0)


def _ellipsoid(radius_um: float, dev) -> torch.Tensor:
    """Boolean mask of the voxels within ``radius_um`` in *physical* space."""
    key = (radius_um, str(dev))
    if key not in _MASKS:
        rz = int(np.ceil(radius_um / SCALE[0]))
        ry = int(np.ceil(radius_um / SCALE[1]))
        dz = torch.arange(-rz, rz + 1, device=dev, dtype=torch.float32) * SCALE[0]
        dy = torch.arange(-ry, ry + 1, device=dev, dtype=torch.float32) * SCALE[1]
        d2 = dz[:, None, None] ** 2 + dy[None, :, None] ** 2 + dy[None, None, :] ** 2
        _MASKS[key] = d2 <= radius_um ** 2
    return _MASKS[key]


def _window(vol: torch.Tensor, zyx, radius_um: float):
    """Crop ``vol`` to the ellipsoid neighbourhood; returns (values, mask)."""
    m = _ellipsoid(radius_um, vol.device)
    rz, ry = m.shape[0] // 2, m.shape[1] // 2
    z, y, x = (int(v) for v in zyx)
    Z, Y, X = vol.shape
    z0, z1 = max(0, z - rz), min(Z, z + rz + 1)
    y0, y1 = max(0, y - ry), min(Y, y + ry + 1)
    x0, x1 = max(0, x - ry), min(X, x + ry + 1)
    sub = vol[z0:z1, y0:y1, x0:x1]
    mm = m[z0 - (z - rz): z1 - (z - rz),
           y0 - (y - ry): y1 - (y - ry),
           x0 - (x - ry): x1 - (x - ry)]
    return sub, mm


def ball_max(vol: torch.Tensor, zyx, radius_um: float) -> float:
    sub, mm = _window(vol, zyx, radius_um)
    v = sub[mm]
    return float(v.max()) if v.numel() else float("-inf")


def ball_any(mask: torch.Tensor, zyx, radius_um: float) -> bool:
    sub, mm = _window(mask, zyx, radius_um)
    return bool((sub & mm).any()) if sub.numel() else False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--quantile", type=float, default=0.80)
    ap.add_argument("--nms-radius-um", type=float, default=2.0)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sig = np.geomspace(1.5, 6.0, 7)

    rng = np.random.default_rng(1)
    by: dict[str, list] = {}
    for s in list_samples(ROOT / "data/train"):
        by.setdefault(s.embryo, []).append(s)
    per = max(1, args.samples // len(by))
    pick = [by[e][i] for e in sorted(by)
            for i in rng.choice(len(by[e]), per, replace=False)]

    rows, null_rows = [], []
    merge_hits = merge_checked = 0
    for s in pick:
        _, tzyx, _ = read_gt(s.geff_path)
        arr = open_volume(s.zarr_path)
        for t in np.unique(tzyx[:, 0]).astype(int)[: args.frames]:
            gt = tzyx[tzyx[:, 0] == t][:, 1:]
            if not len(gt):
                continue
            vol = normalise(read_frame(arr, t), dev)
            stack = dog_stack(vol, sig)
            best = stack.max(dim=0).values
            peaks3d = _local_max_mask(best, args.nms_radius_um) & (best > 0)
            peaks4d = scale_space_peaks(stack, args.nms_radius_um)
            thr = float(_quantile_large(best[best > 0].float(), args.quantile))
            kept = peaks3d & (best >= thr)
            det = torch.nonzero(kept, as_tuple=False).cpu().numpy().astype(float)
            if not len(det):
                continue
            dnn, nnidx = cKDTree(det * SCALE_ARR).query(gt * SCALE_ARR, k=1)

            for g, d in zip(gt, dnn):
                rows.append((
                    float(d > GATE_UM),
                    ball_max(best, g, GATE_UM),
                    float(ball_max(best, g, GATE_UM) >= thr),
                    float(ball_any(peaks3d, g, GATE_UM)),
                    float(ball_any(peaks4d, g, GATE_UM)),
                ))

            zz, yy, xx = best.shape
            for _ in range(5 * len(gt)):
                p = np.array([rng.integers(zz), rng.integers(yy), rng.integers(xx)],
                             dtype=float)
                null_rows.append((
                    ball_max(best, p, GATE_UM),
                    float(ball_max(best, p, GATE_UM) >= thr),
                    float(ball_any(peaks3d, p, GATE_UM)),
                    float(ball_any(peaks4d, p, GATE_UM)),
                ))

            for k, (g, d, j) in enumerate(zip(gt, dnn, nnidx)):
                if d <= GATE_UM or len(gt) < 2:
                    continue
                others = np.delete(np.arange(len(gt)), k)
                merge_checked += 1
                od = np.linalg.norm((gt[others] - det[j]) * SCALE_ARR, axis=1)
                if od.min() <= GATE_UM:
                    o = others[int(np.argmin(od))]
                    mid = (g + gt[o]) / 2.0
                    if np.linalg.norm((det[j] - mid) * SCALE_ARR) <= 3.0:
                        merge_hits += 1

    a = np.asarray(rows, dtype=float)
    nul = np.asarray(null_rows, dtype=float)
    missed = a[:, 0] > 0.5
    keep = ~missed
    print(f"GT nodes {len(a)}   detected {int(keep.sum())}   missed {int(missed.sum())}"
          f"   miss rate {missed.mean():.3f}   (7 um ELLIPSOID neighbourhoods)")

    print(f"\n{'quantity':<28}{'detected':>10}{'missed':>10}{'null':>10}"
          f"{'missed/null':>13}")
    spec = [("median rmax", 1, 0, "median"),
            ("rmax >= threshold", 2, 1, "mean"),
            ("has a 3-D peak", 3, 2, "mean"),
            ("has a 4-D peak", 4, 3, "mean")]
    for name, ja, jn, how in spec:
        f = np.median if how == "median" else np.mean
        d_, m_, n_ = f(a[keep, ja]), f(a[missed, ja]), f(nul[:, jn])
        ratio = m_ / n_ if n_ else float("nan")
        print(f"{name:<28}{d_:>10.3f}{m_:>10.3f}{n_:>10.3f}{ratio:>13.2f}")

    m = a[missed]
    if len(m):
        has3d, has4d = m[:, 3] > 0.5, m[:, 4] > 0.5
        print(f"\nmissed GT with a 3-D peak within 7 um : {100*has3d.mean():5.1f}%")
        print(f"missed GT with a 4-D peak within 7 um : {100*has4d.mean():5.1f}%"
              f"   <- effect size available to fix #1")
        print(f"  gained by 4-D over 3-D              : "
              f"{100*((~has3d) & has4d).mean():5.1f}% of misses")
        print("\nconsistency check against the recall sweep:")
        print(f"  a maximum-cardinality matcher would match any missed GT that has"
              f" a peak within 7 um once the threshold is removed, so")
        print(f"  predicted recall at q=0  =  1 - {missed.mean():.3f} * "
              f"(1 - {has3d.mean():.3f})  =  {1 - missed.mean()*(1-has3d.mean()):.3f}")
        print(f"  measured recall at q=0   =  0.863   "
              f"(cKDTree, true physical distance)")
    print(f"\nmerge signature (nearest det claimed by another GT and near midpoint): "
          f"{merge_hits}/{merge_checked}")


if __name__ == "__main__":
    main()
