"""The public detection front end, run to its own inference contract.

Weights: the community support pack's ``edge_predictor_best.pth`` (sha256
``12f6881e...``, a 400-epoch snapshot of the host's TemporalUNet3D + detect
head). Pre-trained models are explicitly allowed by the competition, and the
self-developed policy's exposure -- knobs turned on the public leaderboard --
lives in hyper-parameters, not in weights the host trained on the training set.
Nothing downstream of the nodes this module emits is theirs.

The contract, read from their ``predict_unet_transformer.py`` after a harness
that fed the model full-resolution volumes scored it at 0.69 recall:

    input          zarr[t, ::1, ::4, ::4]           (config ``downsample``)
    normalisation  (x - q0.001) / (q0.999 - q0.001), clamped at 0, quantiles
                   from the zarr's ``image_statistics`` attrs
    pool kernel    round(5 um / voxel) per axis on the DOWNSAMPLED voxel,
                   i.e. [3, 3, 3] at 1.625 um isotropic
    peaks          logits == maxpool(logits) and sigmoid > threshold, coordinates
                   mapped back by the downsample factors
    frames         frame t from window (t, t+1) element 0; the last frame from
                   the final window's element 1
    TTA            flip y, x, yx; logits averaged (their default; priced
                   separately, see EDA_FINDINGS)

Run correctly this checkpoint reaches node recall 0.996 at N/N_true 0.96 on the
training set against our DoG detector's 0.889 (D23), and +0.0995 paired score
through our unchanged downstream (v15). The threshold default of 0.99 is ours,
chosen on our downstream: their 0.5 sits at N/N_true 1.19 with recall flat, so
0.99 is strictly dominant and a detection threshold has to be re-defined on the
consumer to mean anything.

The model class is inlined from their repo (CC0) because it is the code that
*is* the weights; only the training-time branch (gradient checkpointing) is
dropped, and it holds no parameters.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import SCALE_ARR

DOWNSAMPLE = (1, 4, 4)
WEIGHTS_NAME = "edge_predictor_best.pth"
CONFIG_NAME = "config.json"


# --- model class, as published --------------------------------------------------

def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
    )


class _TemporalAttention(nn.Module):
    """Per-voxel multi-head self-attention across time."""

    def __init__(self, channels: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, n_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape[:3]
        spatial = x.shape[3:]
        S = math.prod(spatial)
        h = x.reshape(B, T, C, S).permute(0, 3, 1, 2).reshape(B * S, T, C)
        h = self.norm(h)
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h.reshape(B, S, T, C).permute(0, 2, 3, 1).reshape(B, T, C, *spatial)
        return x + h


class TemporalUNet3D(nn.Module):
    """Minimal 3D temporal U-Net: (B, T, C_in, Z, Y, X) -> (B, T, C_out, Z, Y, X)."""

    def __init__(self, in_channels: int = 1, out_channels: int = 32,
                 layers: Sequence[int] = (32, 64, 128),
                 skip_fullres_temporal: bool = True) -> None:
        super().__init__()
        layers = list(layers)
        self.encoder_blocks = nn.ModuleList()
        self.temporal_blocks = nn.ModuleList()
        prev = in_channels
        for i, ch in enumerate(layers):
            self.encoder_blocks.append(_conv_block(prev, ch))
            self.temporal_blocks.append(nn.Identity() if (skip_fullres_temporal and i == 0)
                                        else _TemporalAttention(ch))
            prev = ch
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.upsamples = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        for i in range(len(layers) - 1, 0, -1):
            self.upsamples.append(nn.Upsample(scale_factor=2, mode="trilinear",
                                              align_corners=False))
            self.decoder_blocks.append(_conv_block(layers[i] + layers[i - 1], layers[i - 1]))
        self.head = nn.Conv3d(layers[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[:2]
        x = x.reshape(B * T, *x.shape[2:])
        skips: list[torch.Tensor] = []
        for i, (block, temporal) in enumerate(zip(self.encoder_blocks, self.temporal_blocks)):
            if i > 0:
                x = self.pool(x)
            x = block(x)
            x = temporal(x.reshape(B, T, *x.shape[1:])).reshape(B * T, *x.shape[1:])
            if i < len(self.encoder_blocks) - 1:
                skips.append(x)
        for up, block, skip in zip(self.upsamples, self.decoder_blocks, skips[::-1]):
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        x = self.head(x)
        return x.reshape(B, T, *x.shape[1:])


# --- the contract ----------------------------------------------------------------

def zarr_quantiles(zarr_path: Path | str, arr, from_attrs: bool = True,
                   n_frames: int = 4) -> tuple[float, float, str]:
    """The 0.1% / 99.9% levels their pipeline normalises by.

    Read from the zarr's own ``image_statistics.quantiles`` when present, as
    their script does. Whether the hidden test zarrs carry that attr is
    unverified, so the fallback computes the same two quantiles from a spread of
    frames. Returns which path was taken so a run log shows it.
    """
    if from_attrs:
        try:
            import zarr  # local import: the notebook has it, tests may not
            q = dict(zarr.open(str(zarr_path), mode="r").attrs)["image_statistics"]["quantiles"]
            return float(q["0.001"]), float(q["0.999"]), "attrs"
        except Exception:
            pass
    # Their own fallback (support pack `io.py`): `image.ravel()[::subsample]`
    # over the whole video, then np.quantile. Neither theirs nor any subsample
    # reproduces the stored attrs (a different definition, 8-16% off on the
    # scale), so the point of matching their form is narrower and sufficient:
    # on a zarr without attrs, do what the 0.941 cluster's pipeline does.
    T = arr.shape[0]
    stride = max(1, int(round(T / 8)))
    vals = np.concatenate([np.asarray(arr[int(t), ::2, ::4, ::4]).ravel()
                           for t in range(0, T, stride)])
    lo, hi = np.quantile(vals, [0.001, 0.999])
    return float(lo), float(hi), "computed"


class HostDetector:
    def __init__(self, weights_dir: Path | str, device: str = "cuda",
                 threshold: float = 0.99, tta: bool = True) -> None:
        weights_dir = Path(weights_dir)
        cfg = json.loads((weights_dir / CONFIG_NAME).read_text())
        sd = torch.load(weights_dir / WEIGHTS_NAME, map_location="cpu", weights_only=True)
        net = TemporalUNet3D(in_channels=1, out_channels=cfg["unet_out_channels"],
                             layers=cfg["unet_layers"])
        missing, unexpected = net.load_state_dict(
            {k[5:]: v for k, v in sd.items() if k.startswith("unet.")}, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"host weights do not match the model class: "
                               f"{len(missing)} missing, {len(unexpected)} unexpected")
        head = nn.Conv3d(cfg["unet_out_channels"], 1, 1)
        head.load_state_dict({k[12:]: v for k, v in sd.items() if k.startswith("detect_head.")})
        self.net = net.to(device).eval()
        self.head = head.to(device).eval()
        self.device = device
        self.threshold = threshold
        self.tta = tta
        self.downsample = tuple(int(d) for d in cfg.get("downsample", DOWNSAMPLE))
        vox_ds = SCALE_ARR * np.asarray(self.downsample, dtype=float)
        # The contract's own suppression scale, in micrometres. Everything that
        # needs "how close can two of this detector's peaks be" is expressed as a
        # ratio of it, so it follows the model's contract rather than our data.
        self.pool_kernel_um = float(cfg.get("pool_kernel_um", 5.0))
        self.pool_k = [max(1, int(round(self.pool_kernel_um / s)) | 1) for s in vox_ds]

    def _window_logits(self, pair_ds: np.ndarray, q_low: float, q_high: float) -> list[torch.Tensor]:
        x = torch.from_numpy(pair_ds.astype(np.float32))
        x = ((x - q_low) / (q_high - q_low + 1e-6)).clamp(min=0.0)
        t = x[None, :, None].to(self.device)
        with torch.no_grad():
            feat = self.net(t)
            out = [self.head(feat[:, i]) for i in range(feat.shape[1])]
            if self.tta:
                for dims in ((-1,), (-2,), (-2, -1)):
                    f2 = self.net(t.flip(dims))
                    for i in range(len(out)):
                        out[i] = out[i] + self.head(f2[:, i]).flip(dims)
                out = [o / 4.0 for o in out]
        return out

    FINE_KERNEL = (1, 3, 3)
    FINE_DEDUP_UM = 3.0

    def _extract(self, logits: torch.Tensor, kernel) -> tuple[np.ndarray, np.ndarray]:
        pooled = F.max_pool3d(logits, kernel_size=list(kernel), stride=1,
                              padding=[k // 2 for k in kernel])
        prob = torch.sigmoid(logits)
        is_peak = (logits == pooled) & (prob > self.threshold)
        idx = torch.nonzero(is_peak[0, 0], as_tuple=False)
        score = prob[0, 0][is_peak[0, 0]]
        zyx = idx.float().cpu().numpy() * np.asarray(self.downsample, dtype=float)
        return zyx, score.cpu().numpy().astype(np.float64)

    def _peaks(self, logits: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        return self._extract(logits, self.pool_k)

    def _fine_peaks(self, logits: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Maxima under a kernel that pools in-plane only.

        Two newborn daughters sit 4.7-10 um apart, straddling the 5 um pool
        kernel, and the [3,3,3] extraction resolves 12 of 151 divisions as one
        peak (D27/D28). A [1,3,3] kernel separates all twelve. In-plane maxima
        repeat across z-slices of one nucleus, so they are deduplicated at 3 um,
        best score first. Nothing here enters the graph directly: the fork module
        consults these only next to a parent whose single successor may be a
        merged pair. A kernel of 1 on every axis would be the identity pool and
        is not a peak detector at all.
        """
        zyx, score = self._extract(logits, self.FINE_KERNEL)
        if len(zyx) < 2:
            return zyx, score
        from scipy.spatial import cKDTree
        um = zyx * SCALE_ARR
        # Greedy dedup, best score first. The neighbour lists come from ONE bulk
        # query: as a per-point query inside the loop this cost 0.40 s per frame
        # (2.2 h over a test set, CPU-bound, untouched by the T4); the bulk form
        # is 0.007 s with the identical rule and identical output.
        order = np.argsort(-score)
        keep = np.ones(len(zyx), bool)
        tree = cKDTree(um)
        nbrs = tree.query_ball_point(um, self.FINE_DEDUP_UM)
        for i in order:
            if not keep[i]:
                continue
            for j in nbrs[i]:
                if j != i and score[j] <= score[i]:
                    keep[j] = False
        return zyx[keep], score[keep]

    def detect_video(self, arr, ts: list[int], q_low: float, q_high: float,
                     read_frame, fine: dict | None = None,
                     ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """``{t: (zyx in original voxels, sigmoid score)}`` for the requested frames.

        Pass a dict as ``fine`` to also receive the fine peaks per frame in it.
        """
        dz, dy, dx = self.downsample
        T = arr.shape[0]
        want = set(int(t) for t in ts)
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if T < 2:
            return {t: (np.zeros((0, 3)), np.zeros(0)) for t in want}
        prev = read_frame(arr, 0)[::dz, ::dy, ::dx]
        for t in range(T - 1):
            nxt = read_frame(arr, t + 1)[::dz, ::dy, ::dx]
            need_first = t in want
            need_last = (t == T - 2) and ((t + 1) in want)
            if need_first or need_last:
                lg = self._window_logits(np.stack([prev, nxt]), q_low, q_high)
                for i, tt in ((0, t), (1, t + 1)):
                    if (i == 0 and need_first) or (i == 1 and need_last):
                        out[tt] = self._peaks(lg[i])
                        if fine is not None:
                            fine[tt] = self._fine_peaks(lg[i])
            prev = nxt
            if t + 1 > max(want):
                break
        return out


_DETECTORS: dict[tuple, "HostDetector"] = {}


def get_detector(weights_dir, device: str, threshold: float, tta: bool) -> "HostDetector":
    """One instance per configuration: the weights are loaded once per process,
    not once per sample (199 reloads of 8 MB and 199 device transfers otherwise)."""
    key = (str(weights_dir), device, float(threshold), bool(tta))
    if key not in _DETECTORS:
        _DETECTORS[key] = HostDetector(weights_dir, device=device, threshold=threshold, tta=tta)
    return _DETECTORS[key]


def host_detections(zarr_path: Path | str, arr, ts: list[int], cfg, read_frame,
                    ) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict | None, float, dict]:
    """Entry point used by ``track_sample`` when ``cfg.detector == "host"``.

    Returns ``(detections, fine_peaks, pool_kernel_um, extras)``. Peaks are
    extracted once at ``cfg.host_floor`` and filtered to ``cfg.host_threshold``;
    the floor subset and the ratio ``r = n(>threshold) / n(>floor)`` travel in
    ``extras`` so the under-detection pass can re-track a sample without
    re-inference. ``fine_peaks`` is ``None`` unless the sidecar is on.
    """
    thr = float(cfg.host_threshold)
    floor = min(float(getattr(cfg, "host_floor", thr)), thr)
    det = get_detector(cfg.host_weights_dir, cfg.device, floor, cfg.host_tta)
    q_low, q_high, source = zarr_quantiles(zarr_path, arr, cfg.host_quantiles_from_attrs)
    fine_raw: dict | None = {} if getattr(cfg, "division_fine_peaks", False) else None
    raw = det.detect_video(arr, ts, q_low, q_high, read_frame, fine=fine_raw)
    dets = {t: (z[s > thr], s[s > thr]) for t, (z, s) in raw.items()}
    fine = None if fine_raw is None else {t: (z[s > thr], s[s > thr]) for t, (z, s) in fine_raw.items()}
    n_floor = sum(len(s) for _, s in raw.values())
    n_thr = sum(len(s) for _, s in dets.values())
    r = (n_thr / n_floor) if n_floor else float("nan")
    print(f"  host detector: quantiles {q_low:.1f}/{q_high:.1f} ({source})  "
          f"thr {thr}  floor {floor}  r {r:.3f}  tta {cfg.host_tta}  pool {det.pool_k}"
          f"  fine {'on' if fine is not None else 'off'}", flush=True)
    extras = {"r": r, "floor": floor, "floor_dets": raw, "pool_kernel_um": det.pool_kernel_um}
    return dets, fine, det.pool_kernel_um, extras
