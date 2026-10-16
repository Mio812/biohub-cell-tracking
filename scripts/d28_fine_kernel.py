#!/usr/bin/env python
"""D28 - would a finer pool kernel separate the 12 merged daughter pairs?

D27 found that 12 of the 21 divisions still lost to detection are two newborn
daughters resolved as one peak under the [3,3,3] kernel on the 1.625 um grid.
Before building a local re-detection near candidate forks, this asks whether
the logit map even holds two maxima there: the model is re-run on exactly those
frames and peaks are extracted with the shipped kernel and with finer ones.

    separated  both GT daughters have a distinct peak within 7 um (1-to-1)

Registered before running: >= 8 of 12 separate under some finer kernel -> build
the sidecar; <= 4 -> the logits themselves merge the pair and the kernel is not
the cause. Between: report and price.

Also read for the 4 "filtered" cases: the GT daughter's remaining track length,
which says whether `min_track_span = 3` is what removed the detected node.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.hostdet import HostDetector, zarr_quantiles  # noqa: E402

GATE_UM = 7.0


def peaks_with(logits: torch.Tensor, kernel, thr: float, downsample) -> np.ndarray:
    pooled = F.max_pool3d(logits, kernel_size=kernel, stride=1, padding=[k // 2 for k in kernel])
    prob = torch.sigmoid(logits)
    is_peak = (logits == pooled) & (prob > thr)
    idx = torch.nonzero(is_peak[0, 0], as_tuple=False).float().cpu().numpy()
    return idx * np.asarray(downsample, dtype=float) * SCALE_ARR


def both_matched(gt2: np.ndarray, det_um: np.ndarray) -> bool:
    if len(det_um) < 2:
        return False
    d = np.linalg.norm(gt2[:, None, :] - det_um[None, :, :], axis=2)
    w = np.where(d <= GATE_UM, 1.0 / (1.0 + d), -1.0)
    r, c = linear_sum_assignment(w, maximize=True)
    return bool((w[r, c] > -1.0).sum() == 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d27", type=Path, default=ROOT / "work/d27_out.txt")
    ap.add_argument("--weights", type=Path, default=ROOT / "work/pub/supportpack")
    ap.add_argument("--thr", type=float, default=0.99)
    args = ap.parse_args()

    cases = []
    for line in args.d27.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s+(\S+) t=(\d+) daughter\s+(merged|filtered)", line)
        if m:
            cases.append((m.group(1), int(m.group(2)), m.group(3)))
    merged = [(n, t) for n, t, c in cases if c == "merged"]
    filtered = [(n, t) for n, t, c in cases if c == "filtered"]
    print(f"{len(merged)} merged and {len(filtered)} filtered daughter cases from D27")

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    det = HostDetector(args.weights, device="cpu", threshold=args.thr, tta=True)
    kernels = {"[3,3,3] shipped": [3, 3, 3], "[3,1,1]": [3, 1, 1], "[1,3,3]": [1, 3, 3], "[1,1,1]": [1, 1, 1]}
    sep = {k: 0 for k in kernels}
    dist_pairs = []

    for name, t in merged:
        s = S[name]
        arr = open_volume(s.zarr_path)
        ids, tzyx, edges = read_gt(s.geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges], np.int64).reshape(-1, 2)
        # the division whose daughters live at frame t: parent at t-1 with two children at t
        succ: dict[int, list[int]] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
        pair = None
        for p, kids in succ.items():
            if len(kids) >= 2 and int(tzyx[kids[0], 0]) == t and int(tzyx[kids[1], 0]) == t:
                pair = kids[:2]
                break
        if pair is None:
            print(f"  {name} t={t}: no two-daughter division at that frame (skipped)")
            continue
        gt2 = tzyx[pair, 1:] * SCALE_ARR
        dist_pairs.append(float(np.linalg.norm(gt2[0] - gt2[1])))
        ql, qh, _ = zarr_quantiles(s.zarr_path, arr, True)
        dz, dy, dx = det.downsample
        T = arr.shape[0]
        t0 = t if t < T - 1 else T - 2
        which = 0 if t < T - 1 else 1
        pair_ds = np.stack([read_frame(arr, t0)[::dz, ::dy, ::dx],
                            read_frame(arr, t0 + 1)[::dz, ::dy, ::dx]])
        logits = det._window_logits(pair_ds, ql, qh)[which]
        row = []
        for label, k in kernels.items():
            ok = both_matched(gt2, peaks_with(logits, k, args.thr, det.downsample))
            sep[label] += int(ok)
            row.append(f"{label}:{'Y' if ok else 'n'}")
        print(f"  {name} t={t} sisters {dist_pairs[-1]:.1f} um apart  " + "  ".join(row))

    print()
    print(f"daughter pairs separated, of {len(merged)}:")
    for label in kernels:
        print(f"  {label:16s} {sep[label]:2d}")
    if dist_pairs:
        print(f"sister distance at birth: median {np.median(dist_pairs):.1f} um, "
              f"min {min(dist_pairs):.1f}, max {max(dist_pairs):.1f}  (pool kernel = 5 um)")
    print()
    print("registered: >=8 separate -> build the fine-kernel sidecar near forks; <=4 -> logits merge them, kernel not the cause")

    if filtered:
        print()
        print("filtered cases: GT daughter track length from birth (min_track_span = 3 removes < 3)")
        for name, t in filtered:
            s = S[name]
            ids, tzyx, edges = read_gt(s.geff_path)
            order = {int(i): k for k, i in enumerate(ids)}
            succ = {}
            for a, b in edges:
                succ.setdefault(order[int(a)], []).append(order[int(b)])
            births = [k for p, kids in succ.items() if len(kids) >= 2 for k in kids[:2]
                      if int(tzyx[k, 0]) == t]
            for k in births:
                length, cur = 1, k
                while succ.get(cur) and len(succ[cur]) == 1:
                    cur = succ[cur][0]
                    length += 1
                print(f"  {name} t={t}: daughter GT track continues {length} frame(s)"
                      f"  video ends at t={int(tzyx[:,0].max())}")


if __name__ == "__main__":
    main()
