#!/usr/bin/env python
"""D16 - our own detector through D15's harness, so the two curves compare directly.

The matched-budget comparison against the host model has so far been built by
chaining three caliber conversions -- balanced-12 raw to balanced-12 shipped, to
full-weighted shipped, to an inferred full-weighted raw. Every one of those steps
is a place this project has previously lost a factor, and the conclusion has
already reversed twice. So instead of converting, run our detector through the
same frames, the same matching and the same budget definition as the host model,
and read the two recall-versus-budget curves off one plot.

Nothing here is our pipeline: no frame cap, no span filter, no linking. Raw
detections against the labelled ground truth, exactly as D15 measures theirs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import (  # noqa: E402
    SCALE_ARR, estimated_n_nodes, list_samples, open_volume, read_frame, read_gt,
)
from biohub.detect import detect_frame  # noqa: E402

GATE_UM = 7.0


def recall_at(gt_um: np.ndarray, det_um: np.ndarray) -> tuple[float, int]:
    if not len(gt_um) or not len(det_um):
        return 0.0, len(gt_um)
    d = np.linalg.norm(gt_um[:, None, :] - det_um[None, :, :], axis=2)
    ins = d <= GATE_UM
    if not ins.any():
        return 0.0, len(gt_um)
    w = np.full(d.shape, -1.0)
    w[ins] = 1.0 / (1.0 + d[ins])
    r, c = linear_sum_assignment(w, maximize=True)
    return float((w[r, c] > -1.0).sum()), len(gt_um)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--quantiles", type=float, nargs="+",
                    default=[0.60, 0.70, 0.80, 0.85, 0.90, 0.94, 0.97])
    args = ap.parse_args()

    sigmas = np.geomspace(1.5, 6.0, 7)
    samples = list_samples(ROOT / "data/train")
    if args.limit:
        samples = samples[:args.limit]

    QS = args.quantiles
    hit = {q: 0.0 for q in QS}
    ndet = {q: 0 for q in QS}
    tot = 0
    ncell = 0.0
    t0 = time.time()

    for i, s in enumerate(samples, 1):
        arr = open_volume(s.zarr_path)
        ids, tzyx, _ = read_gt(s.geff_path)
        est = estimated_n_nodes(s.geff_path)
        ts = np.linspace(0, arr.shape[0] - 2, args.frames).astype(int)
        for t in ts:
            gi = np.flatnonzero(tzyx[:, 0] == t)
            if not len(gi):
                continue
            vol = read_frame(arr, int(t))
            gt_um = tzyx[gi, 1:] * SCALE_ARR
            for q in QS:
                d = detect_frame(vol, sigmas, device="cuda", nms_radius_um=2.0,
                                 response_quantile=q, subvoxel=False)
                h, n = recall_at(gt_um, d.zyx * SCALE_ARR)
                hit[q] += h
                ndet[q] += len(d.zyx)
            tot += len(gi)
            ncell += est / arr.shape[0]
        if i % 25 == 0:
            print(f"  {i}/{len(samples)}  {(time.time()-t0)/60:.1f} min", flush=True)

    print()
    print(f"{len(samples)} samples x {args.frames} frames, {tot} labelled GT nodes")
    print("OUR DoG detector, raw, same harness as the host measurement")
    print(f"{'quantile':>10}{'detections':>12}{'N/N_true':>10}{'recall':>9}")
    for q in QS:
        print(f"{q:>10.2f}{ndet[q]:>12}{ndet[q]/max(ncell,1):>10.3f}"
              f"{hit[q]/max(tot,1):>9.4f}")
    print()
    print("host model, same harness (D15):")
    for b, r in ((1.188, 0.9095), (1.065, 0.8819), (0.823, 0.8155), (0.737, 0.7901)):
        print(f"{'':>10}{'':>12}{b:>10.3f}{r:>9.4f}")


if __name__ == "__main__":
    main()
