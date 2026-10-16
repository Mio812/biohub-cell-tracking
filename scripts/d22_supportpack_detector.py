#!/usr/bin/env python
"""D22 - the checkpoint the 0.941 cluster actually runs, and whether fusion buys anything.

D15 measured "the host detector" and concluded it is not better than ours at a
matched budget. That measurement used the checkpoint shipped in the **host
baseline artifacts**. The public support pack (14,866 downloads, the asset the
0.941 notebooks attach) ships a file with the same name, the same architecture
and the same config -- and different weights:

    host baseline   8,357,783 bytes   sha256 347915de...
    support pack    8,363,159 bytes   sha256 12f6881e...
    0 of 136 tensors bit-identical; num_batches_tracked differs by 1.757e6
    manifest artifact_name: biohub-tracking-support-pack-400ep-snapshot-v1

So the archived conclusion was measured on an under-trained checkpoint. This
re-runs it on the one people actually use, through the identical harness as D15
and D16 so the three curves are directly comparable.

Registered before running, against our own raw curve
(N/N_true 0.972 -> 0.8893, 1.210 -> 0.9094, 1.889 -> 0.9180):

    >= +0.03 at matched budget   the archived conclusion is falsified; the
                                 detection front end is where the gap lives
    +0.01 .. +0.03               real but partial; price the recall->score
                                 conversion, historically well under 1:1
    <= +0.01                     the conclusion survives; front end stays closed

Second question, same pass: **error complementarity**. Aggregate recall was never
the case for fusion -- two detectors can find different subsets even when one is
better on aggregate. Bounds:

    lower (one is a subset of the other) = max(r_h, r_o)
    independence (misses uncorrelated)   = 1 - (1-r_h)(1-r_o)

The union recall reported here is the OR of the two per-detector matchings, which
is a lower bound on what a single matching over the merged detection set achieves
(the symmetric difference of two matchings decomposes into paths and even cycles,
so some matching covers every GT either one covered).

**The union must be judged at equal total budget.** A union spends two detectors
worth of nodes, and our own curve buys recall with budget on its own. So the
number that decides is

    R_union(at merged budget B) - R_ours_alone(at that same B)

Merged budget is counted after a 3 um dedup: one nucleus both detectors found is
one node in any real fusion, not two. Registered:

    <= +0.005      fusion closed; loosening our own quantile is cheaper
    +0.005..+0.02  real, but price the conversion first
    >  +0.02       complementarity is large; fusion is the top item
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


def merged_count(tree_h: cKDTree | None, n_h: int, o_um: np.ndarray,
                 radius: float = MERGE_UM) -> int:
    """Nodes surviving a 3 um merge -- the fusion's real budget.

    Each detector's own output is already NMS'd, so the only duplicates are
    across the two sets: a node of ours within `radius` of a host node is the
    same nucleus and counts once. One vectorised nearest-neighbour query per
    pair, rather than a greedy sweep over every point.
    """
    if tree_h is None or not len(o_um):
        return n_h + len(o_um)
    d, _ = tree_h.query(o_um, k=1)
    return n_h + int((d > radius).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # The 400ep model may calibrate differently, so sweep wide and read matched
    # budgets off the result rather than assuming D15's thresholds transfer.
    THR = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
    QS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    net, head, cfg = load_host(PACK / "edge_predictor_best.pth",
                               PACK / "config.json", args.device)
    pool_um = float(cfg.get("pool_kernel_um", 5.0))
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
    both = {(t, q): 0.0 for t in THR for q in QS}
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
                    both[(th, q)] += (hmask[th] & omask[q]).sum()
                    n_u[(th, q)] += merged_count(htree[th], len(hdet[th]),
                                                 odet[q])

            tot += len(gi)
            ncell += est / arr.shape[0]
        if i % 25 == 0:
            print(f"  {i}/{len(samples)}  {(time.time()-t0)/60:.1f} min", flush=True)

    print()
    print(f"{len(samples)} samples x {args.frames} frames, {tot} labelled GT nodes")
    print()
    print("=== support-pack 400ep checkpoint, D15's harness ===")
    print(f"{'threshold':>12}{'detections':>12}{'N/N_true':>10}{'recall':>9}")
    for th in THR:
        print(f"{th:>12.5f}{n_h[th]:>12}{n_h[th]/max(ncell,1):>10.3f}"
              f"{hit_h[th]/max(tot,1):>9.4f}")
    print()
    print("=== ours, same harness ===")
    print(f"{'quantile':>12}{'detections':>12}{'N/N_true':>10}{'recall':>9}")
    for q in QS:
        print(f"{q:>12.2f}{n_o[q]:>12}{n_o[q]/max(ncell,1):>10.3f}"
              f"{hit_o[q]/max(tot,1):>9.4f}")
    print()
    print("=== host baseline checkpoint (D15, for reference) ===")
    for b, r in ((1.188, 0.9095), (1.065, 0.8819), (0.823, 0.8155), (0.737, 0.7901)):
        print(f"{'':>24}{b:>10.3f}{r:>9.4f}")
    print()
    print("=== fusion grid: union recall against merged budget ===")
    print(f"{'host thr':>10}{'ours q':>8}{'r_host':>8}{'r_ours':>8}"
          f"{'lower':>8}{'indep':>8}{'UNION':>8}{'both':>8}{'budget':>9}")
    for th in THR:
        for q in QS:
            rh, ro = hit_h[th]/max(tot, 1), hit_o[q]/max(tot, 1)
            print(f"{th:>10.5f}{q:>8.2f}{rh:>8.4f}{ro:>8.4f}{max(rh,ro):>8.4f}"
                  f"{1-(1-rh)*(1-ro):>8.4f}{hit_u[(th,q)]/max(tot,1):>8.4f}"
                  f"{both[(th,q)]/max(tot,1):>8.4f}{n_u[(th,q)]/max(ncell,1):>9.3f}")
    print()
    print("read UNION against the `ours` row at the same budget column.")
    print("registered: solo >=+0.03 falsified / +0.01..+0.03 price / <=+0.01 closed;")
    print("            fusion <=+0.005 closed / +0.005..+0.02 price / >+0.02 top.")


if __name__ == "__main__":
    main()
