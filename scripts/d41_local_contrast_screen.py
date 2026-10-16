#!/usr/bin/env python
"""D41 - can a locally-normalised response spend the node budget where the cells are?

The motive is clean and new: matched against missed GT nodes *within the same
frame*, the missed ones are dimmer (intensity quantile 0.53 against 0.76) and
sit in denser neighbourhoods (16.0 um against 22.3), with z and distance to the
volume boundary flat. Local contrast normalisation was closed once on a motive
diagnosis, never on a measurement, and that diagnosis no longer holds.

**The bound, stated before building.** The archive's own saturation sweep:
recall 0.825 at q = 0.80, 0.863 at q = 0 -- so a threshold can buy at most 3.8
points, and 13.7% of GT nodes have no local maximum in the response at any
threshold. A normalisation that divides by a field smooth at the nucleus scale
*preserves* local maxima; it can only re-allocate the budget, not create peaks.
So this mechanism is capped at ~28% of the detection loss, roughly +0.037
edgeJ, and anything claiming more is claiming the divisor is sharp enough to
create maxima -- which is a different and riskier mechanism.

The instrument is tail capture at a matched budget, which is what this project
uses whenever a ranking is at issue: hold the node count fixed, and ask which
ranking captures more GT. Two arms, because they answer different questions:

    rerank   the same peak set, ranked by response / local scale. Pure budget
             re-allocation; bounded by the 3.8 points above.
    repeak   local maxima recomputed on the normalised response. This can
             create peaks the raw surface does not have, and is the only arm
             that can exceed the bound.

Registered before running: at matched budget, an arm must beat the raw ranking
by **>= 2 recall points** to be worth building. Below that it is inside the
noise of the sweep it would replace.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.detect import _box_mean, _local_max_mask, dog_stack  # noqa: E402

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


def peaks_of(resp: torch.Tensor, nms_um: float) -> tuple[torch.Tensor, torch.Tensor]:
    mask = _local_max_mask(resp, nms_um) & (resp > 0)
    idx = torch.nonzero(mask, as_tuple=False)
    return idx, resp[mask]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--windows", type=float, nargs="+", default=[12.0, 20.0, 30.0])
    ap.add_argument("--budget", type=float, default=1.0,
                    help="node budget as a multiple of the raw arm's kept count")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sigmas = np.geomspace(1.5, 6.0, 7)
    samples = list_samples(ROOT / "data/train")[:args.limit]
    arms = ["raw"] + [f"rerank w{w:g}" for w in args.windows] \
                   + [f"repeak w{w:g}" for w in args.windows]
    hit = {a: 0.0 for a in arms}
    kept = {a: 0 for a in arms}
    tot = 0

    for si, s in enumerate(samples, 1):
        arr = open_volume(s.zarr_path)
        ids, tzyx, _ = read_gt(s.geff_path)
        ts = np.linspace(0, arr.shape[0] - 1, args.frames).astype(int)
        for t in ts:
            gi = np.flatnonzero(tzyx[:, 0] == t)
            if len(gi) < 3:
                continue
            gt_um = tzyx[gi, 1:] * SCALE_ARR
            vol = read_frame(arr, int(t))
            v = torch.as_tensor(vol, device=args.device, dtype=torch.float32)
            lo, hi = torch.quantile(v.flatten(), torch.tensor([0.01, 0.999], device=args.device))
            v = (v - lo) / torch.clamp(hi - lo, min=1e-6)
            stack = dog_stack(v[None, None], np.asarray(sigmas, dtype=np.float64))
            resp = stack.max(dim=0).values[0, 0] if stack.dim() == 5 else stack.max(dim=0).values

            idx0, val0 = peaks_of(resp, 2.0)
            if not len(val0):
                continue
            # the raw arm's operating point: the volume-quantile cut at 0.80
            pos = resp[resp > 0]
            thr = torch.quantile(pos.float(), 0.80) if len(pos) else torch.tensor(0.0)
            keep0 = val0 >= thr
            n_budget = max(int(keep0.sum().item() * args.budget), 1)
            order = torch.argsort(val0, descending=True)[:n_budget]
            p = idx0[order].float().cpu().numpy() * SCALE_ARR
            h, n = recall_at(gt_um, p)
            hit["raw"] += h
            kept["raw"] += len(p)
            tot += n

            for w in args.windows:
                scale = _box_mean(resp.abs(), w) + 1e-6
                norm = resp / scale
                # rerank: same peaks, new ranking
                nv = norm[idx0[:, 0], idx0[:, 1], idx0[:, 2]]
                o = torch.argsort(nv, descending=True)[:n_budget]
                p = idx0[o].float().cpu().numpy() * SCALE_ARR
                h, _ = recall_at(gt_um, p)
                hit[f"rerank w{w:g}"] += h
                kept[f"rerank w{w:g}"] += len(p)
                # repeak: local maxima recomputed on the normalised surface
                i2, v2 = peaks_of(norm, 2.0)
                if len(v2):
                    o2 = torch.argsort(v2, descending=True)[:n_budget]
                    p2 = i2[o2].float().cpu().numpy() * SCALE_ARR
                    h2, _ = recall_at(gt_um, p2)
                    hit[f"repeak w{w:g}"] += h2
                    kept[f"repeak w{w:g}"] += len(p2)
        if si % 20 == 0:
            print(f"  {si}/{len(samples)}", flush=True)

    print()
    print(f"{tot} labelled GT nodes, budget matched to the raw arm")
    print(f"{'arm':16s}{'kept':>10}{'recall':>9}{'vs raw':>9}")
    base = hit["raw"] / max(tot, 1)
    for a in arms:
        r = hit[a] / max(tot, 1)
        print(f"{a:16s}{kept[a]:>10}{r:>9.4f}{r-base:>+9.4f}")
    print()
    print("registered: an arm must beat raw by >= 0.02 recall at matched budget to be built.")
    print("bound: the q=0 saturation caps any pure re-ranking at +0.038.")


if __name__ == "__main__":
    main()
