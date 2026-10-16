#!/usr/bin/env python
"""D23 - the host detector run the way its own inference script runs it.

D15, D16 and D22 all fed the model full-resolution volumes with mean/std
normalisation and a pool kernel derived from the original voxel size. Reading
`predict_unet_transformer.py` against them, three things are wrong, and they
compound:

    input          full resolution        -> config downsample (1, 4, 4);
                                             `_load_frame` reads zarr[t, ::1, ::4, ::4]
                                             and `encode` documents its input as
                                             "already downsampled"
    normalisation  (x - mean) / std       -> (x - q0.001) / (q0.999 - q0.001),
                                             clamped at 0, quantiles read from the
                                             zarr's own image_statistics attrs
    pool kernel    [3, 13, 13]            -> [3, 3, 3]: after (1,4,4) the voxel is
                                             1.625 um isotropic, and the script
                                             computes the kernel from the
                                             *downsampled* voxel size

The head application was right: `encode` is literally
`detect_head(unet_out[:, i])`.

The symptom that forced the check: at threshold 0.02 the 400ep checkpoint emitted
3.26M peaks over 1,990 frames -- 1,639 per frame -- and still reached only 0.6874
recall. This project's own null control says a random location has a peak within
7 um 94.4% of the time at ~313 detections per volume. A model cannot be that
saturated and that blind at once unless it is being fed wrongly.

Their detection TTA (flip y, x, yx; average logits) is enabled here. It is part of
their published inference path and it can only help them, and it is cheap now that
the volumes are 16x smaller in plane. If our detector still wins with it on, the
conclusion does not depend on having disabled it.

Registered before running, unchanged from D22, against our own raw curve
(N/N_true 0.972 -> 0.8893, 1.210 -> 0.9094, 1.889 -> 0.9180, 3.212 -> 0.9220):

    >= +0.03 at matched budget   the archived conclusion is falsified
    +0.01 .. +0.03               real but partial; price the recall->score
                                 conversion (measured 0.32) before deciding
    <= +0.01                     the conclusion survives; front end stays closed

Fusion, same pass and same rule as D22:

    R_union(at merged budget B) - R_ours_alone(at that same B)
    <= +0.005 closed / +0.005..+0.02 price it / > +0.02 top of the board

with the budget counted after a 3 um merge.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
HOST = ROOT / "work/host/cellmot-baseline-artifacts"
sys.path.insert(0, str(HOST / "repo/src"))
sys.path.insert(0, str(ROOT / "src"))

from tracking_cellmot.models import TemporalUNet3D  # noqa: E402

from biohub.data import (  # noqa: E402
    SCALE_ARR, estimated_n_nodes, list_samples, open_volume, read_frame, read_gt,
)
from biohub.detect import detect_frame  # noqa: E402

GATE_UM = 7.0
MERGE_UM = 3.0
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
    """The 0.1% / 99.9% levels their pipeline normalises by, from the zarr attrs."""
    q = dict(zarr.open(str(zarr_path), mode="r").attrs)["image_statistics"]["quantiles"]
    return float(q["0.001"]), float(q["0.999"])


def host_detect(net, head, pair_ds: np.ndarray, pool_k, q_low: float, q_high: float,
                device: str, tta: bool = True):
    """Their contract: pre-downsampled input, quantile normalisation, [3,3,3] pool."""
    x = torch.from_numpy(pair_ds.astype(np.float32))
    x = ((x - q_low) / (q_high - q_low + 1e-6)).clamp(min=0.0)
    t = x[None, :, None].to(device)                       # (1, W, 1, *spatial)
    with torch.no_grad():
        logits = head(net(t)[:, 0])
        if tta:
            acc = logits.clone()
            for dims in ((-1,), (-2,), (-2, -1)):
                acc += head(net(t.flip(dims))[:, 0]).flip(dims)
            logits = acc / 4.0
        pooled = F.max_pool3d(logits, kernel_size=pool_k, stride=1,
                              padding=[k // 2 for k in pool_k])
        is_peak = (logits == pooled)[0, 0]
        idx = torch.nonzero(is_peak, as_tuple=False)
        score = torch.sigmoid(logits[0, 0][is_peak])
    # Peaks come back on the downsampled grid; map to original voxels, then um.
    coords = idx.float().cpu().numpy() * np.asarray(DOWNSAMPLE, dtype=float)
    return coords, score.cpu().numpy()


def match_mask(gt_um: np.ndarray, det_um: np.ndarray) -> np.ndarray:
    out = np.zeros(len(gt_um), bool)
    if not len(gt_um) or not len(det_um):
        return out
    d = np.linalg.norm(gt_um[:, None, :] - det_um[None, :, :], axis=2)
    ins = d <= GATE_UM
    if not ins.any():
        return out
    w = np.full(d.shape, -1.0)
    w[ins] = 1.0 / (1.0 + d[ins])
    r, c = linear_sum_assignment(w, maximize=True)
    k = w[r, c] > -1.0
    out[r[k]] = True
    return out


def merged_count(tree_h, n_h: int, o_um: np.ndarray, radius: float = MERGE_UM) -> int:
    if tree_h is None or not len(o_um):
        return n_h + len(o_um)
    d, _ = tree_h.query(o_um, k=1)
    return n_h + int((d > radius).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--thresholds", type=float, nargs="+", default=None,
                    help="override the sigmoid threshold grid")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    THR = args.thresholds or [0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99]
    QS = [0.50, 0.60, 0.70, 0.75, 0.80]

    net, head, cfg = load_host(PACK / "edge_predictor_best.pth",
                               PACK / "config.json", args.device)
    # Their rule: kernel from the DOWNSAMPLED voxel size.
    vox_ds = SCALE_ARR * np.asarray(DOWNSAMPLE, dtype=float)
    pool_k = [max(1, int(round(float(cfg.get("pool_kernel_um", 5.0)) / s)) | 1)
              for s in vox_ds]
    print(f"downsample {DOWNSAMPLE}  voxel_ds {tuple(round(v,3) for v in vox_ds)}"
          f"  pool_kernel {pool_k}  tta {not args.no_tta}", flush=True)

    sigmas = np.geomspace(1.5, 6.0, 7)
    samples = list_samples(ROOT / "data/train")
    if args.limit:
        samples = samples[:args.limit]

    hit_h = {t: 0.0 for t in THR}
    n_h = {t: 0 for t in THR}
    hit_o = {q: 0.0 for q in QS}
    n_o = {q: 0 for q in QS}
    hit_u = {(t, q): 0.0 for t in THR for q in QS}
    n_u = {(t, q): 0 for t in THR for q in QS}
    tot = 0
    ncell = 0.0
    t0 = time.time()

    for i, s in enumerate(samples, 1):
        arr = open_volume(s.zarr_path)
        ids, tzyx, _ = read_gt(s.geff_path)
        est = estimated_n_nodes(s.geff_path)
        q_low, q_high = zarr_quantiles(s.zarr_path)
        ts = np.linspace(0, arr.shape[0] - 2, args.frames).astype(int)
        dz, dy, dx = DOWNSAMPLE
        for t in ts:
            gi = np.flatnonzero(tzyx[:, 0] == t)
            if not len(gi):
                continue
            vol = read_frame(arr, int(t))
            pair_ds = np.stack([vol[::dz, ::dy, ::dx],
                                read_frame(arr, int(t) + 1)[::dz, ::dy, ::dx]])
            gt_um = tzyx[gi, 1:] * SCALE_ARR

            coords, score = host_detect(net, head, pair_ds, pool_k, q_low, q_high,
                                        args.device, tta=not args.no_tta)
            hdet, hmask, htree = {}, {}, {}
            for th in THR:
                p = coords[score > th] * SCALE_ARR
                hdet[th] = p
                htree[th] = cKDTree(p) if len(p) else None
                hmask[th] = match_mask(gt_um, p)
                hit_h[th] += hmask[th].sum()
                n_h[th] += len(p)

            odet, omask = {}, {}
            for q in QS:
                p = detect_frame(vol, sigmas, device=args.device, nms_radius_um=2.0,
                                 response_quantile=q, subvoxel=False).zyx * SCALE_ARR
                odet[q] = p
                omask[q] = match_mask(gt_um, p)
                hit_o[q] += omask[q].sum()
                n_o[q] += len(p)

            for th in THR:
                for q in QS:
                    hit_u[(th, q)] += (hmask[th] | omask[q]).sum()
                    n_u[(th, q)] += merged_count(htree[th], len(hdet[th]), odet[q])

            tot += len(gi)
            ncell += est / arr.shape[0]
        if i % 25 == 0:
            print(f"  {i}/{len(samples)}  {(time.time()-t0)/60:.1f} min", flush=True)

    print()
    print(f"{len(samples)} samples x {args.frames} frames, {tot} labelled GT nodes")
    print()
    print("=== support-pack 400ep, run to its own inference contract ===")
    print(f"{'threshold':>10}{'detections':>12}{'N/N_true':>10}{'recall':>9}")
    for th in THR:
        print(f"{th:>10.2f}{n_h[th]:>12}{n_h[th]/max(ncell,1):>10.3f}"
              f"{hit_h[th]/max(tot,1):>9.4f}")
    print()
    print("=== ours, same harness ===")
    for q in QS:
        print(f"{q:>10.2f}{n_o[q]:>12}{n_o[q]/max(ncell,1):>10.3f}"
              f"{hit_o[q]/max(tot,1):>9.4f}")
    print()
    print("=== fusion: union recall against merged budget ===")
    print(f"{'thr':>7}{'q':>7}{'r_host':>8}{'r_ours':>8}{'lower':>8}"
          f"{'indep':>8}{'UNION':>8}{'budget':>9}")
    for th in THR:
        for q in QS:
            rh, ro = hit_h[th]/max(tot, 1), hit_o[q]/max(tot, 1)
            print(f"{th:>7.2f}{q:>7.2f}{rh:>8.4f}{ro:>8.4f}{max(rh,ro):>8.4f}"
                  f"{1-(1-rh)*(1-ro):>8.4f}{hit_u[(th,q)]/max(tot,1):>8.4f}"
                  f"{n_u[(th,q)]/max(ncell,1):>9.3f}")
    print()
    print("registered: solo >=+0.03 falsified / +0.01..+0.03 price at 0.32 / <=+0.01 closed;")
    print("            fusion <=+0.005 closed / +0.005..+0.02 price / >+0.02 top.")


if __name__ == "__main__":
    main()
