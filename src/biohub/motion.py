"""Self-supervised inter-frame motion estimation.

A developing embryo is a coherently deforming tissue: consecutive frames are
close to a smooth warp of one another. Estimating that warp removes the bulk of
the association ambiguity *before* any matching is attempted, and — critically
for the private leaderboard — it is computed from the test video itself, so it
carries no parameters fitted to the training embryos (see docs/NOTES.md).

Motion is estimated by phase correlation on a coarse block grid, then
interpolated at arbitrary points. We never need a per-voxel field: the linker
only queries displacements at detection centres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import SCALE


def _hann3d(shape: tuple[int, int, int], device, dtype) -> torch.Tensor:
    win = None
    for n in shape:
        w = torch.hann_window(n, periodic=False, device=device, dtype=dtype)
        win = w if win is None else win[..., None] * w
    return win


def _phase_correlate(a: torch.Tensor, b: torch.Tensor) -> tuple[np.ndarray, float]:
    """Return the (dz, dy, dx) voxel shift taking ``a`` onto ``b``, plus a
    confidence in ``[0, 1]`` (normalised correlation peak height)."""
    win = _hann3d(tuple(a.shape), a.device, a.dtype)
    fa = torch.fft.rfftn(a * win)
    fb = torch.fft.rfftn(b * win)
    cross = fa.conj() * fb
    cross = cross / torch.clamp(cross.abs(), min=1e-8)
    corr = torch.fft.irfftn(cross, s=tuple(a.shape))

    flat = torch.argmax(corr)
    peak = torch.unravel_index(flat, corr.shape)
    peak = np.array([int(p) for p in peak], dtype=np.int64)

    shift = _subpixel(corr, peak)
    # Wrap shifts past the halfway point into negative displacements.
    for i, n in enumerate(corr.shape):
        if shift[i] > n / 2:
            shift[i] -= n

    pk = float(corr.flatten()[flat])
    conf = float(np.clip(pk / (float(corr.std()) * 6.0 + 1e-8), 0.0, 1.0))
    return shift, conf


def _subpixel(corr: torch.Tensor, peak: np.ndarray) -> np.ndarray:
    """Parabolic refinement of an integer correlation peak."""
    out = peak.astype(np.float64)
    for axis in range(3):
        n = corr.shape[axis]
        idx = [int(p) for p in peak]
        i = idx[axis]
        idx[axis] = (i - 1) % n
        left = float(corr[tuple(idx)])
        idx[axis] = (i + 1) % n
        right = float(corr[tuple(idx)])
        centre = float(corr[tuple(int(p) for p in peak)])
        denom = left - 2.0 * centre + right
        if abs(denom) > 1e-12:
            out[axis] = i + 0.5 * (left - right) / denom
    return out


@dataclass
class MotionField:
    """Piecewise displacement field on a regular block grid, in voxels."""

    centres: np.ndarray      # (G, 3) block centre coordinates (z, y, x), voxels
    shifts: np.ndarray       # (G, 3) displacement per block, voxels
    conf: np.ndarray         # (G,) confidence per block
    grid: tuple[int, int, int]

    def at(self, zyx: np.ndarray, power: float = 2.0, eps: float = 1e-6) -> np.ndarray:
        """Interpolate the displacement at arbitrary points.

        Confidence-weighted inverse-distance interpolation over block centres,
        measured in micrometres so the z anisotropy is respected.
        """
        pts = np.asarray(zyx, dtype=np.float64).reshape(-1, 3)
        if pts.size == 0:
            return np.zeros((0, 3))
        s = np.asarray(SCALE)
        d = np.linalg.norm(pts[:, None, :] * s - self.centres[None, :, :] * s, axis=2)
        w = self.conf[None, :] / (d**power + eps)
        tot = w.sum(axis=1, keepdims=True)
        bad = tot[:, 0] <= 0
        out = (w @ self.shifts) / np.clip(tot, 1e-12, None)
        if bad.any():
            out[bad] = self.shifts.mean(axis=0)
        return out


def estimate_motion(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    grid: tuple[int, int, int] = (2, 4, 4),
    overlap: float = 0.5,
    device: str = "cuda",
    min_conf: float = 0.05,
) -> MotionField:
    """Estimate the displacement taking ``frame_a`` onto ``frame_b``.

    Blocks are overlapped so the interpolated field stays smooth. Blocks whose
    correlation peak is weak fall back to the global shift.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    a = torch.as_tensor(np.asarray(frame_a), device=dev, dtype=torch.float32)
    b = torch.as_tensor(np.asarray(frame_b), device=dev, dtype=torch.float32)
    a = a - a.mean()
    b = b - b.mean()

    shape = np.array(a.shape)
    global_shift, global_conf = _phase_correlate(a, b)

    block = (shape / np.array(grid)).astype(int)
    block = np.maximum(block, 8)
    step = np.maximum((block * (1.0 - overlap)).astype(int), 1)

    centres, shifts, confs = [], [], []
    for zi in range(0, max(1, int(shape[0] - block[0]) + 1), int(step[0])):
        for yi in range(0, max(1, int(shape[1] - block[1]) + 1), int(step[1])):
            for xi in range(0, max(1, int(shape[2] - block[2]) + 1), int(step[2])):
                sl = (
                    slice(zi, zi + block[0]),
                    slice(yi, yi + block[1]),
                    slice(xi, xi + block[2]),
                )
                sub_a, sub_b = a[sl], b[sl]
                if min(sub_a.shape) < 8:
                    continue
                sh, cf = _phase_correlate(sub_a, sub_b)
                if cf < min_conf or np.abs(sh).max() > np.array(sub_a.shape).max() / 3:
                    sh, cf = global_shift, max(global_conf, min_conf)
                centres.append([zi + block[0] / 2, yi + block[1] / 2, xi + block[2] / 2])
                shifts.append(sh)
                confs.append(cf)

    if not centres:
        centres = [list(shape / 2)]
        shifts = [global_shift]
        confs = [max(global_conf, min_conf)]

    return MotionField(
        np.asarray(centres, dtype=np.float64),
        np.asarray(shifts, dtype=np.float64),
        np.asarray(confs, dtype=np.float64),
        grid,
    )
