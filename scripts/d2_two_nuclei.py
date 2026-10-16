#!/usr/bin/env python
"""D2 - effect size of 4-D scale-space maxima, via a controlled two-nucleus test.

Arguing about merging from GT neighbours is hopeless here: only ~0.6% of cells
are labelled, so "the nearest detection to a missed GT belongs to another
labelled GT" essentially never happens. Instead we implant two synthetic nuclei
into real background at a known separation and ask, as a function of that
separation, how often each method resolves two peaks.

  A = current detector: stack.max(dim=0) then 3-D local maxima
  B = 4-D (sigma, z, y, x) scale-space maxima, everything else identical

Blob scale and amplitude are taken from the data, not guessed: we read the scale
the detector actually selects at matched GT positions and the contrast measured
there.

Note on pruning: 4-D maxima keep the merged peak *and* both sub-peaks. We do not
prune. skimage's blob_log overlap rule drops the small-sigma blob and keeps the
large one, which would remove exactly the two nuclei we want and keep the
spurious peak between them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import (  # noqa: E402
    SCALE, SCALE_ARR, list_samples, open_volume, read_frame, read_gt,
)
from biohub.detect import _local_max_mask, dog_stack  # noqa: E402


def normalise(frame: np.ndarray, dev) -> torch.Tensor:
    vol = torch.as_tensor(frame, device=dev, dtype=torch.float32)
    lo, hi = torch.quantile(vol.flatten(), torch.tensor([0.01, 0.999], device=dev))
    return (vol - lo) / torch.clamp(hi - lo, min=1e-6)


def peaks_A(stack: torch.Tensor, nms_um: float) -> torch.Tensor:
    best = stack.max(dim=0).values
    return _local_max_mask(best, nms_um) & (best > 0)


def peaks_B(stack: torch.Tensor, nms_um: float) -> torch.Tensor:
    """4-D scale-space maxima collapsed to a spatial mask."""
    ks = [max(1, int(round(nms_um / s))) * 2 + 1 for s in SCALE]
    spatial = F.max_pool3d(
        stack[:, None], kernel_size=ks, stride=1, padding=[k // 2 for k in ks]
    )[:, 0]
    s_, z_, y_, x_ = stack.shape
    across = F.max_pool1d(
        stack.permute(1, 2, 3, 0).reshape(-1, 1, s_), kernel_size=3, stride=1, padding=1
    ).reshape(z_, y_, x_, s_).permute(3, 0, 1, 2)
    return ((stack >= spatial) & (stack >= across) & (stack > 0)).any(dim=0)


def measure_blob_priors(dev, sigmas, n_samples=6, n_frames=6):
    """Empirical blob scale and contrast at GT positions."""
    from biohub.detect import detect_frame
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(11)
    by: dict[str, list] = {}
    for s in list_samples(ROOT / "data/train"):
        by.setdefault(s.embryo, []).append(s)
    per = max(1, n_samples // len(by))
    pick = [by[e][i] for e in sorted(by) for i in rng.choice(len(by[e]), per, replace=False)]

    scales, amps = [], []
    for s in pick:
        _, tzyx, _ = read_gt(s.geff_path)
        arr = open_volume(s.zarr_path)
        for t in np.unique(tzyx[:, 0]).astype(int)[:n_frames]:
            gt = tzyx[tzyx[:, 0] == t][:, 1:]
            if not len(gt):
                continue
            raw = read_frame(arr, t)
            det = detect_frame(raw, sigmas, response_quantile=0.80, nms_radius_um=2.0)
            if not len(det.zyx):
                continue
            d, idx = cKDTree(det.zyx * SCALE_ARR).query(gt * SCALE_ARR, k=1)
            ok = d <= 7.0
            scales.extend(det.sigma_um[idx[ok]].tolist())
            nv = normalise(raw, dev)
            bg = float(torch.quantile(nv.flatten(), 0.5))
            for g in gt[ok]:
                amps.append(float(nv[int(g[0]), int(g[1]), int(g[2])]) - bg)
    return np.asarray(scales), np.asarray(amps)


def background_crop(dev, shape=(48, 96, 96), kind="real") -> torch.Tensor:
    """Background for the implants.

    ``real`` picks the quietest crop we can find in a real frame, scored on its
    99th percentile rather than its max so one bright speck does not decide it.
    ``flat`` is Gaussian noise matched to that crop's level -- a control that
    removes real structure entirely, so any A-vs-B difference is attributable to
    the peak-finding method alone.
    """
    s = list_samples(ROOT / "data/train")[0]
    vol = normalise(read_frame(open_volume(s.zarr_path), 0), dev)
    best, crop = None, None
    for _ in range(120):
        z = np.random.randint(0, vol.shape[0] - shape[0] + 1)
        y = np.random.randint(0, vol.shape[1] - shape[1] + 1)
        x = np.random.randint(0, vol.shape[2] - shape[2] + 1)
        sub = vol[z:z + shape[0], y:y + shape[1], x:x + shape[2]]
        v = float(torch.quantile(sub.flatten(), 0.99))
        if best is None or v < best:
            best, crop = v, sub.clone()
    if kind == "real":
        return crop
    g = torch.randn(shape, device=dev, dtype=torch.float32)
    return crop.median() + g * crop.std()


def implant(bg: torch.Tensor, sep_um: float, sigma_um: float, amp: float,
            rng: np.random.Generator) -> torch.Tensor:
    """Add two isotropic (in physical space) Gaussian nuclei separated by sep_um."""
    z, y, x = bg.shape
    gz = torch.arange(z, device=bg.device, dtype=torch.float32)[:, None, None] * SCALE[0]
    gy = torch.arange(y, device=bg.device, dtype=torch.float32)[None, :, None] * SCALE[1]
    gx = torch.arange(x, device=bg.device, dtype=torch.float32)[None, None, :] * SCALE[2]
    cz, cy, cx = z / 2 * SCALE[0], y / 2 * SCALE[1], x / 2 * SCALE[2]

    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    off = (sep_um / 2.0) * v

    out = bg.clone()
    for sgn in (+1, -1):
        c = (cz + sgn * off[0], cy + sgn * off[1], cx + sgn * off[2])
        d2 = (gz - c[0]) ** 2 + (gy - c[1]) ** 2 + (gx - c[2]) ** 2
        out = out + amp * torch.exp(-d2 / (2 * sigma_um ** 2))
    return out, off


def count_resolved(mask: torch.Tensor, off: np.ndarray, shape, tol_um: float) -> bool:
    """True when a distinct peak sits near each implanted centre."""
    idx = torch.nonzero(mask, as_tuple=False).float().cpu().numpy()
    if len(idx) == 0:
        return False
    z, y, x = shape
    c = np.array([z / 2 * SCALE[0], y / 2 * SCALE[1], x / 2 * SCALE[2]])
    pts = idx * SCALE_ARR
    hits = []
    for sgn in (+1, -1):
        tgt = c + sgn * off
        d = np.linalg.norm(pts - tgt, axis=1)
        j = int(np.argmin(d))
        hits.append((d[j] <= tol_um, j))
    return hits[0][0] and hits[1][0] and hits[0][1] != hits[1][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--nms-radius-um", type=float, default=2.0)
    ap.add_argument("--tol-um", type=float, default=3.0)
    ap.add_argument("--background", choices=["real", "flat"], default="real")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sigmas = np.geomspace(1.5, 6.0, 7)

    sc, am = measure_blob_priors(dev, sigmas)
    sigma_um = float(np.median(sc)) if len(sc) else 2.5
    amp = float(np.median(am)) if len(am) else 0.3
    print(f"empirical blob prior: selected sigma median {sigma_um:.2f} um "
          f"(p10 {np.percentile(sc,10):.2f}, p90 {np.percentile(sc,90):.2f}, n={len(sc)})")
    print(f"empirical contrast  : median {amp:.3f} (normalised units, n={len(am)})")

    bg = background_crop(dev, kind=args.background)
    print(f"background[{args.background}] {tuple(bg.shape)}  max {float(bg.max()):.3f}  "
          f"p99 {float(torch.quantile(bg.flatten(),0.99)):.3f}  median {float(bg.median()):.3f}")

    rng = np.random.default_rng(5)
    seps = list(range(4, 21))
    print(f"\n{'sep_um':>7}{'A resolved':>12}{'B resolved':>12}{'delta':>8}")
    rowsA, rowsB = [], []
    for sep in seps:
        a_ok = b_ok = 0
        for _ in range(args.repeats):
            vol, off = implant(bg, float(sep), sigma_um, amp, rng)
            stack = dog_stack(vol[None, None], sigmas)
            mA = peaks_A(stack, args.nms_radius_um)
            mB = peaks_B(stack, args.nms_radius_um)
            a_ok += count_resolved(mA, off, bg.shape, args.tol_um)
            b_ok += count_resolved(mB, off, bg.shape, args.tol_um)
        ra, rb = a_ok / args.repeats, b_ok / args.repeats
        rowsA.append(ra); rowsB.append(rb)
        print(f"{sep:>7}{ra:>12.2f}{rb:>12.2f}{rb-ra:>8.2f}")

    def first_at(rows, thr=0.5):
        for s, r in zip(seps, rows):
            if r >= thr:
                return s
        return None

    fa, fb = first_at(rowsA), first_at(rowsB)
    print(f"\nminimum separation resolved >=50% of the time:  A={fa} um   B={fb} um")
    print(f"mean resolve rate over all separations:         A={np.mean(rowsA):.3f}  "
          f"B={np.mean(rowsB):.3f}")
    if fa is not None and fb is not None and fb < fa:
        print("-> B resolves closer pairs: fix #1 has a real effect size.")
    else:
        print("-> B does not resolve closer pairs than A: fix #1 is not worth doing; "
              "look instead at the non-strict `resp >= pooled` comparison in "
              "_local_max_mask and at the max_detections cap.")


if __name__ == "__main__":
    main()
