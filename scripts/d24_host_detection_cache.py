#!/usr/bin/env python
"""D24 - the host detector's nodes for every frame of every sample, cached.

Runs the support-pack checkpoint to its own inference contract (D23: (1,4,4)
downsample, 0.1%/99.9% quantile normalisation from the zarr attrs, [3,3,3] pool
kernel on the downsampled grid, flip-y/x/yx TTA) at **its own defaults** --
``det_threshold = 0.5``, ``det_tta = True`` -- so that no constant of ours is
chosen anywhere in the detection stage.

Frame assignment follows their script: consecutive windows (t, t+1) with stride
1, frame t taken from the window's first element, and the last frame from the
final window's second element.

Output: one ``{name}.npz`` per sample with ``t``, ``zyx`` (original voxel
coordinates) and ``score`` (sigmoid), plus a ``PROVENANCE.json`` naming the
weights by sha256. This is the input to the middle step -- their detections
through our unchanged downstream -- and its timing answers the runtime question
directly rather than by scaling the full-resolution figure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr

ROOT = Path(__file__).resolve().parent.parent
HOST = ROOT / "work/host/cellmot-baseline-artifacts"
sys.path.insert(0, str(HOST / "repo/src"))
sys.path.insert(0, str(ROOT / "src"))

from tracking_cellmot.models import TemporalUNet3D  # noqa: E402

from biohub.data import SCALE_ARR, list_samples, open_volume, read_frame  # noqa: E402

DOWNSAMPLE = (1, 4, 4)
PACK = ROOT / "work/pub/supportpack"


def load_host(weights: Path, cfg_path: Path, device: str):
    cfg = json.loads(cfg_path.read_text())
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    net = TemporalUNet3D(in_channels=1, out_channels=cfg["unet_out_channels"],
                         layers=cfg["unet_layers"], gradient_checkpointing=False)
    missing, unexpected = net.load_state_dict(
        {k[5:]: v for k, v in sd.items() if k.startswith("unet.")}, strict=False)
    assert not missing and not unexpected, (len(missing), len(unexpected))
    head = torch.nn.Conv3d(cfg["unet_out_channels"], 1, 1)
    head.load_state_dict({k[12:]: v for k, v in sd.items()
                          if k.startswith("detect_head.")})
    return net.to(device).eval(), head.to(device).eval(), cfg


def zarr_quantiles(zarr_path: Path) -> tuple[float, float]:
    q = dict(zarr.open(str(zarr_path), mode="r").attrs)["image_statistics"]["quantiles"]
    return float(q["0.001"]), float(q["0.999"])


def window_logits(net, head, pair_ds: np.ndarray, q_low: float, q_high: float,
                  device: str, tta: bool) -> list[torch.Tensor]:
    """Detection logits for both frames of one (t, t+1) window, TTA-averaged."""
    x = torch.from_numpy(pair_ds.astype(np.float32))
    x = ((x - q_low) / (q_high - q_low + 1e-6)).clamp(min=0.0)
    t = x[None, :, None].to(device)
    with torch.no_grad():
        feat = net(t)
        out = [head(feat[:, i]) for i in range(feat.shape[1])]
        if tta:
            for dims in ((-1,), (-2,), (-2, -1)):
                f2 = net(t.flip(dims))
                for i in range(len(out)):
                    out[i] = out[i] + head(f2[:, i]).flip(dims)
            out = [o / 4.0 for o in out]
    return out


def fine_peaks(logits: torch.Tensor, thr: float, kernel=(1, 3, 3), dedup_um: float = 3.0):
    """In-plane maxima, deduplicated -- the fork module's sidecar (see hostdet.py)."""
    from scipy.spatial import cKDTree
    pooled = F.max_pool3d(logits, kernel_size=list(kernel), stride=1, padding=[k // 2 for k in kernel])
    prob = torch.sigmoid(logits)
    is_peak = (logits == pooled) & (prob > thr)
    idx = torch.nonzero(is_peak[0, 0], as_tuple=False)
    score = prob[0, 0][is_peak[0, 0]].cpu().numpy().astype(np.float64)
    zyx = idx.float().cpu().numpy() * np.asarray(DOWNSAMPLE, dtype=float)
    if len(zyx) < 2:
        return zyx, score
    um = zyx * SCALE_ARR
    keep = np.ones(len(zyx), bool)
    tree = cKDTree(um)
    for i in np.argsort(-score):
        if not keep[i]:
            continue
        for j in tree.query_ball_point(um[i], dedup_um):
            if j != i and score[j] <= score[i]:
                keep[j] = False
    return zyx[keep], score[keep]


def peaks(logits: torch.Tensor, pool_k, thr: float):
    pooled = F.max_pool3d(logits, kernel_size=pool_k, stride=1,
                          padding=[k // 2 for k in pool_k])
    prob = torch.sigmoid(logits)
    is_peak = (logits == pooled) & (prob > thr)
    idx = torch.nonzero(is_peak[0, 0], as_tuple=False)
    score = prob[0, 0][is_peak[0, 0]]
    zyx = idx.float().cpu().numpy() * np.asarray(DOWNSAMPLE, dtype=float)
    return zyx, score.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "work/hostdet_400ep")
    ap.add_argument("--threshold", type=float, default=0.5, help="their default")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--fine", action="store_true", help="also cache [1,3,3] fine peaks")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    weights = PACK / "edge_predictor_best.pth"
    net, head, cfg = load_host(weights, PACK / "config.json", args.device)
    vox_ds = SCALE_ARR * np.asarray(DOWNSAMPLE, dtype=float)
    pool_k = [max(1, int(round(float(cfg.get("pool_kernel_um", 5.0)) / s)) | 1)
              for s in vox_ds]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "PROVENANCE.json").write_text(json.dumps({
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights": str(weights.relative_to(ROOT)),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "contract": {"downsample": DOWNSAMPLE, "normalisation": "zarr q0.001/q0.999, clamp>=0",
                     "pool_kernel": pool_k, "pool_kernel_um": float(cfg.get("pool_kernel_um", 5.0)),
                     "det_threshold": args.threshold,
                     "tta": not args.no_tta, "fine_peaks": args.fine},
        "frame_rule": "frame t from window (t,t+1) element 0; last frame from final window element 1",
    }, indent=1), encoding="utf-8")
    print(f"pool_kernel {pool_k}  threshold {args.threshold}  tta {not args.no_tta}", flush=True)

    samples = list_samples(ROOT / "data/train")
    if args.limit:
        samples = samples[:args.limit]
    dz, dy, dx = DOWNSAMPLE
    n_frames = 0
    n_nodes = 0
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        arr = open_volume(s.zarr_path)
        T = arr.shape[0]
        q_low, q_high = zarr_quantiles(s.zarr_path)
        ts, zs, ss = [], [], []
        fts, fzs, fss = [], [], []
        prev = read_frame(arr, 0)[::dz, ::dy, ::dx]
        for t in range(T - 1):
            nxt = read_frame(arr, t + 1)[::dz, ::dy, ::dx]
            out = window_logits(net, head, np.stack([prev, nxt]), q_low, q_high,
                                args.device, tta=not args.no_tta)
            for i, tt in ((0, t), (1, t + 1)):
                if i == 1 and t != T - 2:
                    continue
                zyx, sc = peaks(out[i], pool_k, args.threshold)
                ts.append(np.full(len(zyx), tt)); zs.append(zyx); ss.append(sc)
                if args.fine:
                    fz, fs = fine_peaks(out[i], args.threshold)
                    fts.append(np.full(len(fz), tt)); fzs.append(fz); fss.append(fs)
            prev = nxt
        t_all = np.concatenate(ts) if ts else np.zeros(0)
        z_all = np.vstack(zs) if zs else np.zeros((0, 3))
        s_all = np.concatenate(ss) if ss else np.zeros(0)
        payload = dict(t=t_all.astype(np.int32), zyx=z_all.astype(np.float32),
                       score=s_all.astype(np.float32))
        if args.fine:
            payload.update(ft=(np.concatenate(fts) if fts else np.zeros(0)).astype(np.int32),
                           fzyx=(np.vstack(fzs) if fzs else np.zeros((0, 3))).astype(np.float32),
                           fscore=(np.concatenate(fss) if fss else np.zeros(0)).astype(np.float32))
        np.savez_compressed(args.out / f"{s.name}.npz", **payload)
        n_frames += T
        n_nodes += len(z_all)
        if i % 25 == 0 or i == len(samples):
            el = time.time() - t0
            print(f"  {i}/{len(samples)}  {el/60:.1f} min  {el/max(n_frames,1):.3f} s/frame"
                  f"  {n_nodes/max(n_frames,1):.0f} nodes/frame", flush=True)
    el = time.time() - t0
    print()
    print(f"{len(samples)} samples, {n_frames} frames, {n_nodes} nodes")
    print(f"host inference incl. TTA: {el/max(n_frames,1):.3f} s/frame -> "
          f"{el/60:.1f} min total; 19,900 frames would take {19900*el/max(n_frames,1)/60:.1f} min")


if __name__ == "__main__":
    main()
