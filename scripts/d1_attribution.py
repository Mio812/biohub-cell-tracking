#!/usr/bin/env python
"""D1 - attribute missed GT nodes to sensitivity / threshold / peak-picking.

Buckets (mutually exclusive), over the GT nodes the scorer failed to match:

  P  rmax >= thr, yet no detection within 7 um  -> peak picking / scale projection
  S  rmax below the matched-GT rmax distribution -> sensitivity: no signal there
  T  rmax comparable to matched but < thr        -> the global quantile threshold

where ``rmax(g)`` is the maximum of the cross-scale DoG response inside a 7 um
ellipsoid around the GT node (7 um because that is the matching gate: the
question is whether any response exists somewhere that could produce a legal
match), and ``thr`` is the volume's own quantile threshold.

``matched(g)`` comes from the real matcher, not a nearest-neighbour proxy:
per frame, weights ``1/(1+d)`` for pairs inside the 7 um gate, -1 elsewhere,
solved with ``linear_sum_assignment(maximize=True)`` and padded pairs stripped --
the same construction as
``tracksdata/metrics/_ctc_metrics.py::_match_single_frame``.

Run at two operating points: q=0.80 (what we would ship) gives the full S/T/P
split; q=0.0 removes the threshold entirely, so T is vacuous by construction and
whatever remains is the irreducible part behind the 0.863 recall saturation.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import (  # noqa: E402
    SCALE, SCALE_ARR, list_samples, open_volume, read_frame, read_gt,
)
from biohub.detect import _local_max_mask, _quantile_large, dog_stack  # noqa: E402

GATE_UM = 7.0
PAD = -1.0


def normalise(frame: np.ndarray, dev) -> torch.Tensor:
    vol = torch.as_tensor(frame, device=dev, dtype=torch.float32)
    lo, hi = torch.quantile(vol.flatten(), torch.tensor([0.01, 0.999], device=dev))
    return ((vol - lo) / torch.clamp(hi - lo, min=1e-6))[None, None]


def real_match(gt_um: np.ndarray, det_um: np.ndarray) -> np.ndarray:
    """Which GT rows the official matcher would match. Returns a bool mask."""
    matched = np.zeros(len(gt_um), dtype=bool)
    if len(gt_um) == 0 or len(det_um) == 0:
        return matched
    d = np.linalg.norm(gt_um[:, None, :] - det_um[None, :, :], axis=2)
    w = np.full(d.shape, PAD, dtype=np.float64)
    inside = d <= GATE_UM
    w[inside] = 1.0 / (1.0 + d[inside])
    if not inside.any():
        return matched
    r, c = linear_sum_assignment(w, maximize=True)
    keep = w[r, c] > PAD
    matched[r[keep]] = True
    return matched


def ball(zyx: np.ndarray, radius_um: float):
    rz = int(np.ceil(radius_um / SCALE[0]))
    ry = int(np.ceil(radius_um / SCALE[1]))
    z, y, x = (int(v) for v in zyx)
    return (slice(max(0, z - rz), z + rz + 1),
            slice(max(0, y - ry), y + ry + 1),
            slice(max(0, x - ry), x + ry + 1))


def run(q: float, pick, dev, sigmas, nms_um: float, s_pct: float) -> None:
    rmax_matched, rows = [], []
    for s in pick:
        _, tzyx, _ = read_gt(s.geff_path)
        arr = open_volume(s.zarr_path)
        for t in np.unique(tzyx[:, 0]).astype(int)[:8]:
            gt = tzyx[tzyx[:, 0] == t][:, 1:]
            if not len(gt):
                continue
            vol = normalise(read_frame(arr, t), dev)
            stack = dog_stack(vol, sigmas)
            best = stack.max(dim=0).values
            peaks = _local_max_mask(best, nms_um) & (best > 0)
            pos = best[best > 0].float()
            thr = float(_quantile_large(pos, q)) if q > 0 else float("-inf")
            kept = peaks & (best >= thr) if q > 0 else peaks
            det = torch.nonzero(kept, as_tuple=False).cpu().numpy().astype(float)
            if not len(det):
                continue

            matched = real_match(gt * SCALE_ARR, det * SCALE_ARR)
            pos_np = pos.cpu().numpy()
            for g, ok in zip(gt, matched):
                rmax = float(best[ball(g, GATE_UM)].max())
                pct = float((pos_np < rmax).mean())
                if ok:
                    rmax_matched.append(rmax)
                rows.append((ok, rmax, pct, thr))

    a_ok = np.array([r[0] for r in rows], dtype=bool)
    rmax = np.array([r[1] for r in rows], dtype=float)
    pct = np.array([r[2] for r in rows], dtype=float)
    thr = np.array([r[3] for r in rows], dtype=float)
    rm = np.asarray(rmax_matched, dtype=float)
    cut = float(np.percentile(rm, s_pct)) if len(rm) else 0.0

    miss = ~a_ok
    n = int(miss.sum())
    label = np.where(
        rmax >= thr, "P",
        np.where(rmax < cut, "S", "T"),
    )
    c = Counter(label[miss].tolist())

    qs = "0.0 (no threshold)" if q <= 0 else f"{q}"
    print(f"\n=== q = {qs}   nms = {nms_um} um ===")
    print(f"GT nodes {len(rows)}   matched {int(a_ok.sum())}   missed {n}   "
          f"miss rate {miss.mean():.3f}   (real matcher, not NN proxy)")
    print(f"matched rmax: median {np.median(rm):.4f}  p{s_pct:.0f} = {cut:.4f} (S cut)")
    if n:
        print(f"missed  rmax: median {np.median(rmax[miss]):.4f}   "
              f"response percentile within volume: median {np.median(pct[miss]):.4f}")
        for k, why in (("S", "SENSITIVITY - no signal; learned detector territory"),
                       ("T", "THRESHOLD - local adaptive threshold"),
                       ("P", "PEAK PICKING - scale projection / NMS")):
            print(f"   {k}: {c.get(k,0):4d}  ({100*c.get(k,0)/n:5.1f}%)   {why}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nms-radius-um", type=float, default=2.0)
    ap.add_argument("--quantiles", type=str, default="0.80,0.0")
    ap.add_argument("--s-percentile", type=float, default=10.0,
                    help="matched-rmax percentile below which a miss counts as S")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sigmas = np.geomspace(1.5, 6.0, 7)

    # Same 12 samples / 96 frames as the recall-vs-count sweep that produced 13.7%.
    rng = np.random.default_rng(1)
    by: dict[str, list] = {}
    for s in list_samples(ROOT / "data/train"):
        by.setdefault(s.embryo, []).append(s)
    pick = [by[e][i] for e in ("44b6", "6bba")
            for i in rng.choice(len(by[e]), 6, replace=False)]
    print(f"{len(pick)} samples, first 8 GT-bearing frames each")

    for q in [float(x) for x in args.quantiles.split(",")]:
        run(q, pick, dev, sigmas, args.nms_radius_um, args.s_percentile)


if __name__ == "__main__":
    main()
