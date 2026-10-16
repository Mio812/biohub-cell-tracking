"""DeepCenter: the public center-heatmap detector, packaged for this pipeline.

The weights are `pilkwang/biohub-deepcenter-unet3d-center-prior-v1` (`best.pt`,
epoch 2 -- the later checkpoint is collapsed). Model, XY pooling and dynamic-range
normalisation below are the public stack's own code, reproduced so the detector
runs here exactly as it runs there (Apache-2.0; see the harmonic-fusion
notebook). Nothing in this file is a tuned constant of theirs: the floor and the
cap are ours and were measured on the held-out embryo (D47).

Why it is here at all: its manifest shows it was trained on 44b6 only and
validated on 6bba, so its behaviour on 6bba is genuinely cross-embryo
out-of-sample -- the first learned detector this project can measure honestly.
On the held-out embryo, at equal count and equal per-frame allocation, its peak
set beats DoG by +0.022 recall; its per-frame *count* corrects DoG's own budget
by +0.051; and its confidence is miscalibrated there, so it must never be cut by
value -- a low floor and a count cap only.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_MODELS: dict = {}


class _ConvBlock3d(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = min(8, out_channels)
        self.block = torch.nn.Sequential(
            torch.nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            torch.nn.GroupNorm(groups, out_channels),
            torch.nn.SiLU(inplace=True),
            torch.nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            torch.nn.GroupNorm(groups, out_channels),
            torch.nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DeepCenterUNet3D(torch.nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 24) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = _ConvBlock3d(in_channels, c1)
        self.down1 = torch.nn.MaxPool3d(2)
        self.enc2 = _ConvBlock3d(c1, c2)
        self.down2 = torch.nn.MaxPool3d(2)
        self.enc3 = _ConvBlock3d(c2, c3)
        self.down3 = torch.nn.MaxPool3d(2)
        self.bottleneck = _ConvBlock3d(c3, c4)
        self.up3 = torch.nn.ConvTranspose3d(c4, c3, 2, stride=2)
        self.dec3 = _ConvBlock3d(c3 * 2, c3)
        self.up2 = torch.nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.dec2 = _ConvBlock3d(c2 * 2, c2)
        self.up1 = torch.nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.dec1 = _ConvBlock3d(c1 * 2, c1)
        self.head = torch.nn.Conv3d(c1, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def pool_frame_xy(volume: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return volume.astype(np.float32, copy=False)
    z, y, x = volume.shape
    y2 = (y // factor) * factor
    x2 = (x // factor) * factor
    cropped = volume[:, :y2, :x2].astype(np.float32, copy=False)
    return cropped.reshape(z, y2 // factor, factor, x2 // factor, factor).mean(axis=(2, 4))


def normalize_dynamic_range(volume: np.ndarray, cfg) -> np.ndarray:
    vol = np.asarray(volume, dtype=np.float32)
    lo = float(np.percentile(vol, float(getattr(cfg, "norm_lo_pct", 50.0))))
    hi = float(np.percentile(vol, float(getattr(cfg, "norm_hi_pct", 99.5))))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(vol, dtype=np.float32)
    ratio = (vol - lo) / (hi - lo)
    return np.clip(ratio, float(getattr(cfg, "norm_clip_lo", -0.5)),
                   float(getattr(cfg, "norm_clip_hi", 6.0))).astype(np.float32)


class DeepCenter:
    def __init__(self, weights: str | Path, device: str) -> None:
        ck = torch.load(Path(weights), map_location=device, weights_only=False)
        if "model_state" not in ck:
            raise ValueError(f"{weights}: no model_state")
        self.cfg = SimpleNamespace(**ck.get("config", {}))
        self.epoch = int(ck.get("epoch", -1))
        self.pool = int(getattr(self.cfg, "pool_factor", 4))
        self.model = DeepCenterUNet3D(base_channels=int(getattr(self.cfg, "base_channels", 24)))
        self.model.load_state_dict(ck["model_state"])
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def heatmap(self, frame: np.ndarray) -> torch.Tensor:
        img = normalize_dynamic_range(pool_frame_xy(frame, self.pool), self.cfg)
        x = torch.from_numpy(img[None, None]).to(self.device)
        return torch.sigmoid(self.model(x))[0, 0]

    @torch.no_grad()
    def peaks(self, frame: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
        """Local maxima of the heatmap above ``floor``, best first, in full-res
        voxel coordinates (pooled XY mapped back to the pixel centre)."""
        h = self.heatmap(frame)
        mx = torch.nn.functional.max_pool3d(h[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
        m = (h == mx) & (h > floor)
        idx = torch.nonzero(m, as_tuple=False).float()
        val = h[m]
        if not len(val):
            return np.zeros((0, 3)), np.zeros(0)
        o = torch.argsort(val, descending=True)
        idx, val = idx[o].cpu().numpy(), val[o].cpu().numpy()
        idx[:, 1] = idx[:, 1] * self.pool + self.pool / 2 - 0.5
        idx[:, 2] = idx[:, 2] * self.pool + self.pool / 2 - 0.5
        return idx.astype(np.float64), val.astype(np.float64)


def get_deepcenter(weights: str | Path, device: str) -> DeepCenter:
    key = (str(weights), device)
    if key not in _MODELS:
        _MODELS[key] = DeepCenter(weights, device)
    return _MODELS[key]
