#!/usr/bin/env python
"""D42 - a different response function, screened on the same matched-budget instrument.

The saturation bound that caps every threshold and re-ranking mechanism -- 13.7%
of GT nodes have no local maximum within 7 um at any threshold -- is a statement
about **the DoG response surface**, not about all response surfaces. Changing
the function that produces the maxima is the one route on the 84% detection
bucket that the bound does not reach.

And the failure mode points at a specific change. The within-frame paired
profile says missed cells are dimmer (intensity quantile 0.53 against 0.76) *and
more crowded* (nearest annotated neighbour 16.0 um against 22.3), while NMS was
already cleared as the cause (suppression radii 1.6-2.0 um against 12-15 um
spacing). Dim cell beside a bright one, absorbed into the bright one's peak, is
consistent with both.

DoG is the scale-normalised **Laplacian**, the *trace* of the Hessian, and a
trace fires on ridges: two touching nuclei give one merged maximum. The
**determinant** of the Hessian requires curvature in all three directions, so
the same pair gives two maxima. That is the mechanism this screens.

    blobness_sigma = sigma^6 * (-det H)   where trace H < 0 and det H < 0
    blobness       = max over sigma

sigma^6 is the 3-D scale normalisation (each of the three second derivatives
carries sigma^2). The gate on trace and det selects bright blobs and rejects
saddles and dark structures.

Same instrument as D41 and the same registered bar: at a node budget matched to
the DoG arm, a response function must beat it by **>= 0.02 recall** to be worth
building. Anything less is inside the noise of the sweep it would replace.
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

from biohub.data import SCALE, SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.detect import _local_max_mask, dog_stack, gaussian_blur  # noqa: E402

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


def _d2(v: torch.Tensor, ax: int, h: float) -> torch.Tensor:
    """Second derivative along one axis, in physical units."""
    return (torch.roll(v, 1, ax) - 2.0 * v + torch.roll(v, -1, ax)) / (h * h)


def _dxy(v: torch.Tensor, a: int, b: int, ha: float, hb: float) -> torch.Tensor:
    f = torch.roll(torch.roll(v, -1, a), -1, b) - torch.roll(torch.roll(v, -1, a), 1, b)
    g = torch.roll(torch.roll(v, 1, a), -1, b) - torch.roll(torch.roll(v, 1, a), 1, b)
    return (f - g) / (4.0 * ha * hb)


def hessian_response(vol5: torch.Tensor, sigmas: np.ndarray, mode: str) -> torch.Tensor:
    """Scale-normalised Hessian responses, max over sigma.

    ``mode``:
      ``det``    sigma^6 * (-det H)  gated on trace < 0 and det < 0 -- curvature
                 in all three directions, which separates two touching nuclei
      ``trace``  sigma^2 * (-trace H) -- the scale-normalised Laplacian, i.e.
                 what DoG approximates. **The null control**: built from exactly
                 the same second derivatives on exactly the same z sampling, so
                 if this arm cannot reach DoG's recall the harness is the
                 finding, not the mechanism
      ``det2d``  sigma^4 * det of the in-plane (y, x) block, gated on its trace.
                 Bypasses the z axis entirely, and has an independent prior: the
                 detector's in-plane maxima separated 12 of 12 merged
                 daughter pairs that the isotropic kernel merged
    """
    hz, hy, hx = SCALE
    best = None
    for s in sigmas:
        b = gaussian_blur(vol5, float(s))[0, 0]
        yy, xx = _d2(b, 1, hy), _d2(b, 2, hx)
        yx = _dxy(b, 1, 2, hy, hx)
        if mode == "det2d":
            det2 = yy * xx - yx * yx
            tr2 = yy + xx
            r = (float(s) ** 4) * det2
            r = torch.where((tr2 < 0) & (det2 > 0), r, torch.zeros_like(r))
        else:
            zz = _d2(b, 0, hz)
            tr = zz + yy + xx
            if mode == "trace":
                r = (float(s) ** 2) * (-tr)
                r = torch.where(tr < 0, r, torch.zeros_like(r))
            else:
                zy = _dxy(b, 0, 1, hz, hy)
                zx = _dxy(b, 0, 2, hz, hx)
                det = (zz * (yy * xx - yx * yx)
                       - zy * (zy * xx - yx * zx)
                       + zx * (zy * yx - yy * zx))
                r = (float(s) ** 6) * (-det)
                r = torch.where((tr < 0) & (det < 0), r, torch.zeros_like(r))
        best = r if best is None else torch.maximum(best, r)
    return best


def hessian_blobness(vol5: torch.Tensor, sigmas: np.ndarray) -> torch.Tensor:
    return hessian_response(vol5, sigmas, "det")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sigmas = np.geomspace(1.5, 6.0, 7)
    samples = list_samples(ROOT / "data/train")[:args.limit]
    arms = ["DoG (shipping)", "trace = NULL CTRL", "DoH det3d", "DoH det2d in-plane"]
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
            v = torch.as_tensor(read_frame(arr, int(t)), device=args.device,
                                dtype=torch.float32)
            lo, hi = torch.quantile(v.flatten(), torch.tensor([0.01, 0.999],
                                                              device=args.device))
            v = (v - lo) / torch.clamp(hi - lo, min=1e-6)
            v5 = v[None, None]

            dog = dog_stack(v5, np.asarray(sigmas, dtype=np.float64)).max(dim=0).values
            pos = dog[dog > 0]
            thr = torch.quantile(pos.float(), 0.80) if len(pos) else torch.tensor(0.0)
            m = _local_max_mask(dog, 2.0) & (dog > 0)
            i0 = torch.nonzero(m, as_tuple=False)
            v0 = dog[m]
            if not len(v0):
                continue
            n_budget = max(int((v0 >= thr).sum().item()), 1)
            o = torch.argsort(v0, descending=True)[:n_budget]
            p_dog = i0[o].float().cpu().numpy() * SCALE_ARR
            h, n = recall_at(gt_um, p_dog)
            hit["DoG (shipping)"] += h
            kept["DoG (shipping)"] += len(p_dog)
            tot += n

            for arm, mode in (("trace = NULL CTRL", "trace"),
                              ("DoH det3d", "det"),
                              ("DoH det2d in-plane", "det2d")):
                r = hessian_response(v5, sigmas, mode)
                mm = _local_max_mask(r, 2.0) & (r > 0)
                ii = torch.nonzero(mm, as_tuple=False)
                vv = r[mm]
                if not len(vv):
                    continue
                oo = torch.argsort(vv, descending=True)[:n_budget]
                pp = ii[oo].float().cpu().numpy() * SCALE_ARR
                hh, _ = recall_at(gt_um, pp)
                hit[arm] += hh
                kept[arm] += len(pp)
        if si % 20 == 0:
            print(f"  {si}/{len(samples)}", flush=True)

    print()
    print(f"{tot} labelled GT nodes, budget matched to the DoG arm")
    print(f"{'arm':18s}{'kept':>10}{'recall':>9}{'vs DoG':>9}")
    base = hit["DoG (shipping)"] / max(tot, 1)
    for a in arms:
        r = hit[a] / max(tot, 1)
        print(f"{a:18s}{kept[a]:>10}{r:>9.4f}{r-base:>+9.4f}")
    print()
    print()
    print("NULL CONTROL: the trace arm is the scale-normalised Laplacian, which is what DoG")
    print("approximates, built from the same second derivatives on the same z sampling.")
    print("  near DoG  -> the harness is clean and the det arms are a reading about the mechanism")
    print("  far below -> the harness is the finding; -0.2973 says nothing about Hessian blobness")
    print("registered: a response function must beat DoG by >= 0.02 recall at matched budget.")


if __name__ == "__main__":
    main()
