#!/usr/bin/env python
"""D21 - do the two detectors miss the same cells, or different ones?

The matched-budget table is not "mixed": at the widest budget the two are level
(-0.002) and everywhere tighter ours wins by +0.015 to +0.042. But aggregate
recall was never the case for fusion. The case for fusion is **error
complementarity**: two detectors may find different subsets of the ground truth
even when one is better on aggregate.

    lower bound  (theirs is a subset of ours) -> union = max(r_h, r_o)
    independence (misses uncorrelated)        -> union = 1 - (1-r_h)(1-r_o)

That span is wider than everything else left on the board, and it costs one KD
query on outputs we can already produce.

**The comparison must be at equal total budget.** A union spends two detectors
worth of node budget, and our own curve buys recall with budget on its own:
0.8893 at N/N_true 0.972, 0.9180 at 1.889. So the number that decides is

    R_union(at combined budget B)  -  R_ours_alone(at that same B)

not R_union against ours at half of B. Registered before running:

    <= +0.005      fusion is closed; loosening our own quantile is cheaper
    +0.005..+0.02  real, but price it through the recall->score conversion first
    >  +0.02       complementarity is large; fusion is the top item

Union detections are also deduplicated at 3 um before the budget is read: two
detectors firing on one nucleus are one node in any real fusion, not two.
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


def load_host(device: str):
    cfg = json.loads((HOST / "weights/unet_transformer/split_0/config.json").read_text())
    sd = torch.load(HOST / "weights/unet_transformer/split_0/edge_predictor_best.pth",
                    map_location="cpu", weights_only=True)
    net = TemporalUNet3D(in_channels=1, out_channels=cfg["unet_out_channels"],
                         layers=cfg["unet_layers"], gradient_checkpointing=False)
    net.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("unet.")},
                        strict=False)
    head = torch.nn.Conv3d(cfg["unet_out_channels"], 1, 1)
    head.load_state_dict({k[12:]: v for k, v in sd.items()
                          if k.startswith("detect_head.")})
    return net.to(device).eval(), head.to(device).eval(), cfg


def host_detect(net, head, vol_pair: np.ndarray, pool_um: float, device: str):
    x = vol_pair.astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-6)
    t = torch.from_numpy(x)[None, :, None].to(device)
    with torch.no_grad():
        logits = head(net(t)[:, 0])
        ks = [max(1, int(round(pool_um / s)) | 1) for s in SCALE_ARR]
        pooled = F.max_pool3d(logits, kernel_size=ks, stride=1,
                              padding=[k // 2 for k in ks])
        is_peak = (logits == pooled)[0, 0]
        idx = torch.nonzero(is_peak, as_tuple=False)
        score = torch.sigmoid(logits[0, 0][is_peak])
    return idx.float().cpu().numpy(), score.cpu().numpy()


def match_mask(gt_um: np.ndarray, det_um: np.ndarray) -> np.ndarray:
    """Which GT nodes get a distinct detection inside the 7 um gate."""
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


def dedup(pts_um: np.ndarray, radius: float = MERGE_UM) -> np.ndarray:
    """Greedy spatial merge, so a nucleus both detectors found counts once."""
    if len(pts_um) < 2:
        return pts_um
    tree = cKDTree(pts_um)
    keep = np.ones(len(pts_um), bool)
    for i in range(len(pts_um)):
        if not keep[i]:
            continue
        for j in tree.query_ball_point(pts_um[i], radius):
            if j > i:
                keep[j] = False
    return pts_um[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    HOST_THR = [0.999, 0.9995]                       # -> N/N_true 1.188, 1.065
    QS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    PAIRS = [(0.9995, 0.75), (0.999, 0.70)]          # matched-budget fusions

    net, head, cfg = load_host(args.device)
    pool_um = float(cfg.get("pool_kernel_um", 5.0))
    sigmas = np.geomspace(1.5, 6.0, 7)
    samples = list_samples(ROOT / "data/train")
    if args.limit:
        samples = samples[:args.limit]

    hit_h = {t: 0.0 for t in HOST_THR}
    n_h = {t: 0 for t in HOST_THR}
    hit_o = {q: 0.0 for q in QS}
    n_o = {q: 0 for q in QS}
    hit_or = {p: 0.0 for p in PAIRS}   # matched by either, per-detector matchings
    hit_un = {p: 0.0 for p in PAIRS}   # one matching over the merged detection set
    hit_bo = {p: 0.0 for p in PAIRS}   # matched by both
    n_un = {p: 0 for p in PAIRS}       # merged node count = the fusion budget
    tot = 0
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
            vol = read_frame(arr, int(t))
            pair = np.stack([vol, read_frame(arr, int(t) + 1)])
            gt_um = tzyx[gi, 1:] * SCALE_ARR

            coords, score = host_detect(net, head, pair, pool_um, args.device)
            hdet, hmask = {}, {}
            for th in HOST_THR:
                p = coords[score > th] * SCALE_ARR
                hdet[th] = p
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

            for pr in PAIRS:
                th, q = pr
                hit_or[pr] += (hmask[th] | omask[q]).sum()
                hit_bo[pr] += (hmask[th] & omask[q]).sum()
                merged = dedup(np.vstack([hdet[th], odet[q]]))
                n_un[pr] += len(merged)
                hit_un[pr] += match_mask(gt_um, merged).sum()

            tot += len(gi)
            ncell += est / arr.shape[0]
        if i % 25 == 0:
            print(f"  {i}/{len(samples)}  {(time.time()-t0)/60:.1f} min", flush=True)

    print()
    print(f"{len(samples)} samples x {args.frames} frames, {tot} labelled GT nodes")
    print()
    print("               source  N/N_true   recall")
    for th in HOST_THR:
        print(f"  host thr {th:<11.5f}{n_h[th]/max(ncell,1):>8.3f}{hit_h[th]/tot:>9.4f}")
    for q in QS:
        print(f"  ours q   {q:<11.2f}{n_o[q]/max(ncell,1):>8.3f}{hit_o[q]/tot:>9.4f}")
    print()
    for pr in PAIRS:
        th, q = pr
        rh, ro = hit_h[th] / tot, hit_o[q] / tot
        print(f"=== fusion: host@{th} + ours@q{q} ===")
        print(f"  recall host / ours           : {rh:.4f} / {ro:.4f}")
        print(f"  lower bound  (subset)        : {max(rh, ro):.4f}")
        print(f"  independence bound           : {1-(1-rh)*(1-ro):.4f}")
        print(f"  MEASURED union (either)      : {hit_or[pr]/tot:.4f}")
        print(f"  MEASURED union (one matching): {hit_un[pr]/tot:.4f}")
        print(f"  found by both                : {hit_bo[pr]/tot:.4f}")
        print(f"  fusion budget after 3um merge: {n_un[pr]/max(ncell,1):.3f}"
              f"   (raw sum {(n_h[th]+n_o[q])/max(ncell,1):.3f})")
        print()
    print("compare each MEASURED union against OUR OWN recall at that same budget,")
    print("read off the `ours q` rows above. registered: <=+0.005 closed,")
    print("+0.005..+0.02 price it, >+0.02 top of the board.")


if __name__ == "__main__":
    main()
