#!/usr/bin/env python
"""D15 - the host detector's node recall on all 199 training samples.

Everything so far about the host's detection front-end comes from a single
published prediction, on the sample where our own configuration over-predicts
more than on 99% of the others. This runs their model on our whole training set
instead, so the comparison stops depending on that one sample.

Three prerequisites already passed, so this is the last gate before any
integration work: the checkpoint carries a `detect_head` (32 -> 1, 1x1x1) as well
as the U-Net and the transformer, the detections are produced by the model rather
than supplied to it (`predict_unet_transformer.py`: local maxima of the logit map
above a sigmoid threshold), and inference costs 0.221 s per frame, or 1.22 h for
19,900 frames against a 12 h budget.

Reading rule, fixed before the numbers, against our own weighted node recall of
0.8605 at a matched node budget:

    >= 0.93        detection is where the gap lives; commit to it
    0.88 - 0.92    real but partial; price what it becomes after conversion
    ~ 0.86         the single-sample result was sample-specific; stop and
                   go back to consolidation

Node budget is matched by sweeping the detection threshold rather than fixing it
at the script's default: comparing recall at unequal budgets is what made the
first pass on this question unreadable.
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
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
HOST = ROOT / "work/host/cellmot-baseline-artifacts"
sys.path.insert(0, str(HOST / "repo/src"))
sys.path.insert(0, str(ROOT / "src"))

from tracking_cellmot.models import TemporalUNet3D  # noqa: E402

from biohub.data import (  # noqa: E402
    SCALE_ARR, estimated_n_nodes, list_samples, open_volume, read_frame, read_gt,
)

GATE_UM = 7.0


def load_host(device: str):
    cfg = json.loads((HOST / "weights/unet_transformer/split_0/config.json").read_text())
    sd = torch.load(HOST / "weights/unet_transformer/split_0/edge_predictor_best.pth",
                    map_location="cpu", weights_only=True)
    net = TemporalUNet3D(in_channels=1, out_channels=cfg["unet_out_channels"],
                         layers=cfg["unet_layers"], gradient_checkpointing=False)
    missing, unexpected = net.load_state_dict(
        {k[5:]: v for k, v in sd.items() if k.startswith("unet.")}, strict=False)
    assert not missing and not unexpected, (len(missing), len(unexpected))
    head = torch.nn.Conv3d(cfg["unet_out_channels"], 1, 1)
    head.load_state_dict({k[12:]: v for k, v in sd.items()
                          if k.startswith("detect_head.")})
    return net.to(device).eval(), head.to(device).eval(), cfg


def detect(net, head, vol_pair: np.ndarray, pool_um: float, device: str):
    """Return (coords, scores) for the first frame of the window."""
    x = vol_pair.astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-6)
    t = torch.from_numpy(x)[None, :, None].to(device)
    with torch.no_grad():
        feat = net(t)
        logits = head(feat[:, 0])
        # Local maxima of the logit map, the script's own criterion. Kernel from
        # `pool_kernel_um`, converted per axis by the voxel scale.
        ks = [max(1, int(round(pool_um / s)) | 1) for s in SCALE_ARR]
        pooled = F.max_pool3d(logits, kernel_size=ks, stride=1,
                              padding=[k // 2 for k in ks])
        is_peak = (logits == pooled)
        idx = torch.nonzero(is_peak[0, 0], as_tuple=False)
        score = torch.sigmoid(logits[0, 0][is_peak[0, 0]])
    return idx.float().cpu().numpy(), score.cpu().numpy()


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
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--frames", type=int, default=8,
                    help="frames sampled per volume; recall is a per-node mean "
                         "so a spread of frames estimates it without the full run")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    net, head, cfg = load_host(args.device)
    pool_um = float(cfg.get("pool_kernel_um", 5.0))
    samples = list_samples(ROOT / "data/train")
    if args.limit:
        samples = samples[:args.limit]

    # Sweep the sigmoid threshold so recall can be read at a matched node budget.
    THR = [0.999, 0.9995, 0.9999, 0.99995, 0.99999, 0.999995]
    hit = {t: 0.0 for t in THR}
    tot = 0
    ndet = {t: 0 for t in THR}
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
            pair = np.stack([read_frame(arr, int(t)), read_frame(arr, int(t) + 1)])
            coords, score = detect(net, head, pair, pool_um, args.device)
            gt_um = tzyx[gi, 1:] * SCALE_ARR
            for th in THR:
                keep = coords[score > th]
                h, n = recall_at(gt_um, keep * SCALE_ARR)
                hit[th] += h
                ndet[th] += len(keep)
            tot += len(gi)
            ncell += est / arr.shape[0]
        if i % 25 == 0:
            print(f"  {i}/{len(samples)}  {(time.time()-t0)/60:.1f} min", flush=True)

    print()
    print(f"{len(samples)} samples x {args.frames} frames, {tot} labelled GT nodes")
    print(f"{'threshold':>10}{'detections':>12}{'N/N_true':>10}{'recall':>9}")
    for th in THR:
        print(f"{th:>10.3f}{ndet[th]:>12}{ndet[th]/max(ncell,1):>10.3f}"
              f"{hit[th]/max(tot,1):>9.4f}")
    print()
    print("ours, full weighted, matched budget: node_recall 0.8605 at N/N_true 0.891")
    print("registered: >=0.93 commit  |  0.88-0.92 partial  |  ~0.86 stop")


if __name__ == "__main__":
    main()
