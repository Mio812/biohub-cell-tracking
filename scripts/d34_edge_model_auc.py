#!/usr/bin/env python
"""D34 - does the checkpoint's edge model still discriminate on OUR nodes?

The file is called `edge_predictor_best.pth` and we have only ever used its
`detect_head`. Its transformer -- 60 tensors in the same checkpoint -- predicts
P(edge) between detections in consecutive frames, and it is the input to both
the ILP and the motion relink in every 0.94x public notebook. Our linker ranks
the same candidates by distance alone.

Before any GPU run, the cheap screen: over candidate pairs *inside our own link
gate* (the decision the linker actually makes), how well does the learned
probability separate true GT edges from false candidates, against our distance
cost on the same pairs?

It also measures a coupling that has to be measured rather than assumed: the
transformer was trained on the host detector's nodes, and we would feed it DoG
nodes -- worse localisation, different spacing statistics. Running it on both
node sets says how much discriminative power survives the input shift.

**Registered before running, asymmetrically -- this instrument is one-sided.**
The transformer was trained on these 199 samples (fold 0, the same two
embryos), exactly as its detect_head was, so a positive local result carries
the same invalidity that made v15's +0.0995 evaporate:

    AUC <= our distance cost   DEAD, and free to close: it does not win even on
                               data it was fitted to, so it will not on unseen
                               embryos
    AUC clearly above          a SCREEN PASS ONLY. Zero information about
                               transfer. It buys the right to spend one paired
                               submission, nothing more.

Registering the asymmetry is the point: otherwise a local +0.03 here repeats
the +0.0995 that did not transfer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
HOST = ROOT / "work/host/cellmot-baseline-artifacts"
sys.path.insert(0, str(HOST / "repo/src"))
sys.path.insert(0, str(ROOT / "src"))

from tracking_cellmot.models import SimpleNodeTransformer, TemporalUNet3D  # noqa: E402

from biohub.data import SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.detect import detect_frame  # noqa: E402
from biohub.hostdet import zarr_quantiles  # noqa: E402

PACK = ROOT / "work/pub/supportpack"
DOWNSAMPLE = (1, 4, 4)
POS_EMBED_DIM = 8
GATE_UM = 7.0
LINK_RATIO, LINK_LO, LINK_HI = 0.70, 4.0, 14.0


class EdgeModel(nn.Module):
    """UNet + detect head + node transformer, as the checkpoint stores them."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        c = int(cfg["unet_out_channels"])
        self.unet = TemporalUNet3D(in_channels=1, out_channels=c,
                                   layers=tuple(cfg["unet_layers"]),
                                   gradient_checkpointing=False)
        self.detect_head = nn.Conv3d(c, 1, kernel_size=1)
        self.transformer = SimpleNodeTransformer(feat_dim=c + 4 * POS_EMBED_DIM,
                                                 hidden_dim=128, n_heads=4,
                                                 n_blocks=4, dropout=0)


def pos_features(coords: np.ndarray, shape) -> np.ndarray:
    """Sinusoidal embedding of (t, z, y, x), their `extract_pos_features`."""
    norms = [coords[:, i] / max(shape[i], 1) for i in range(4)]
    freqs = 2 ** np.arange(POS_EMBED_DIM // 2)
    out = []
    for n in norms:
        a = n[:, None] * freqs * np.pi
        out.append(np.concatenate([np.sin(a), np.cos(a)], axis=1))
    return np.concatenate(out, axis=1).astype(np.float32)


def match_to_gt(gt_um: np.ndarray, det_um: np.ndarray) -> np.ndarray:
    out = np.full(len(gt_um), -1, np.int64)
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
    out[r[k]] = c[k]
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = json.loads((PACK / "config.json").read_text())
    model = EdgeModel(cfg)
    sd = torch.load(PACK / "edge_predictor_best.pth", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (len(missing), len(unexpected))
    model = model.to(args.device).eval()
    dz, dy, dx = DOWNSAMPLE
    ds_arr = np.asarray(DOWNSAMPLE, dtype=np.float32)
    sigmas = np.geomspace(1.5, 6.0, 7)

    stats = {src: {"prob": [], "dist": [], "y": []} for src in ("DoG", "host")}
    samples = list_samples(ROOT / "data/train")[:args.limit]

    for si, s in enumerate(samples, 1):
        arr = open_volume(s.zarr_path)
        ids, tzyx, edges = read_gt(s.geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = {(order[int(a)], order[int(b)]) for a, b in edges}
        ql, qh, _ = zarr_quantiles(s.zarr_path, arr, True)
        cache = ROOT / f"work/hostdet_400ep/{s.name}.npz"
        hz = np.load(cache) if cache.exists() else None
        ts = np.linspace(0, arr.shape[0] - 2, args.frames).astype(int)

        for t in ts:
            gi0 = np.flatnonzero(tzyx[:, 0] == t)
            gi1 = np.flatnonzero(tzyx[:, 0] == t + 1)
            if not len(gi0) or not len(gi1):
                continue
            v0, v1 = read_frame(arr, int(t)), read_frame(arr, int(t) + 1)
            pair = np.stack([v0[::dz, ::dy, ::dx], v1[::dz, ::dy, ::dx]])
            x = torch.from_numpy(pair.astype(np.float32))
            x = ((x - ql) / (qh - ql + 1e-6)).clamp(min=0.0)[None, :, None].to(args.device)
            with torch.no_grad():
                feat = model.unet(x)                      # (1, W, C, *ds spatial)

            node_sets = {"DoG": None, "host": None}
            d0 = detect_frame(v0, sigmas, device=args.device, nms_radius_um=2.0,
                              response_quantile=0.80, subvoxel=False).zyx
            d1 = detect_frame(v1, sigmas, device=args.device, nms_radius_um=2.0,
                              response_quantile=0.80, subvoxel=False).zyx
            node_sets["DoG"] = (d0, d1)
            if hz is not None:
                m0 = (hz["t"] == t) & (hz["score"] > 0.99)
                m1 = (hz["t"] == t + 1) & (hz["score"] > 0.99)
                node_sets["host"] = (hz["zyx"][m0], hz["zyx"][m1])

            for src, ns in node_sets.items():
                if ns is None or not len(ns[0]) or not len(ns[1]):
                    continue
                n0, n1 = np.asarray(ns[0], float), np.asarray(ns[1], float)
                um0, um1 = n0 * SCALE_ARR, n1 * SCALE_ARR
                # our link gate, as the linker derives it
                dd, _ = cKDTree(um0).query(um0, k=min(2, len(um0)))
                sp = float(np.median(dd[:, 1])) if len(um0) > 3 and dd.ndim > 1 else 8.0
                gate = float(np.clip(LINK_RATIO * sp, LINK_LO, LINK_HI))
                pairs = cKDTree(um1).query_ball_point(um0, r=gate)
                idx = [(i, j) for i, js in enumerate(pairs) for j in js]
                if not idx:
                    continue
                ii = np.array([p[0] for p in idx]); jj = np.array([p[1] for p in idx])

                # learned probability for this frame pair
                c0 = torch.from_numpy((n0 / ds_arr).astype(np.float32))[None].to(args.device)
                c1 = torch.from_numpy((n1 / ds_arr).astype(np.float32))[None].to(args.device)
                sh = (2,) + tuple(pair.shape[1:])
                r0 = np.column_stack([np.zeros(len(n0)), n0 / ds_arr]).astype(np.float32)
                r1 = np.column_stack([np.ones(len(n1)), n1 / ds_arr]).astype(np.float32)
                p0 = torch.from_numpy(pos_features(r0, sh))[None].to(args.device)
                p1 = torch.from_numpy(pos_features(r1, sh))[None].to(args.device)
                mk0 = torch.ones(1, len(n0), dtype=torch.bool, device=args.device)
                mk1 = torch.ones(1, len(n1), dtype=torch.bool, device=args.device)
                with torch.no_grad():
                    f0 = index_features(feat[:, 0], c0)
                    f1 = index_features(feat[:, 1], c1)
                    dsa = torch.from_numpy(ds_arr).to(args.device)
                    logits = model.transformer(torch.cat([f0, p0], -1), torch.cat([f1, p1], -1),
                                               c0 * dsa, c1 * dsa, mk0, mk1)
                    prob = torch.sigmoid(logits)[0].cpu().numpy()

                # labels: a candidate is true iff both ends match GT nodes joined by a GT edge
                m0g = match_to_gt(tzyx[gi0, 1:] * SCALE_ARR, um0)
                m1g = match_to_gt(tzyx[gi1, 1:] * SCALE_ARR, um1)
                node2gt0 = {int(v): int(gi0[k]) for k, v in enumerate(m0g) if v >= 0}
                node2gt1 = {int(v): int(gi1[k]) for k, v in enumerate(m1g) if v >= 0}
                # Both endpoints must match an annotated GT node. Otherwise the
                # negative class is dominated by REAL edges between unannotated
                # cells -- annotation covers 0.6% -- and the AUC measures
                # "annotated or not", which is nothing. Same population D17 used.
                y, keep = [], []
                for a, b in zip(ii, jj):
                    ga, gb = node2gt0.get(int(a)), node2gt1.get(int(b))
                    if ga is None or gb is None:
                        y.append(0); keep.append(False); continue
                    y.append(1 if (ga, gb) in ge else 0); keep.append(True)
                y = np.asarray(y); keep = np.asarray(keep)
                if not keep.any():
                    continue
                stats[src]["prob"].append(prob[ii, jj][keep])
                stats[src]["dist"].append(np.linalg.norm(um0[ii] - um1[jj], axis=1)[keep])
                stats[src]["y"].append(y[keep])
        if si % 10 == 0:
            print(f"  {si}/{len(samples)}", flush=True)

    print()
    print(f"{'node source':12s}{'both-matched':>14}{'true':>8}{'AUC learned':>13}{'AUC -distance':>15}")
    for src, d in stats.items():
        if not d["y"]:
            continue
        y = np.concatenate(d["y"]).astype(bool)
        p = np.concatenate(d["prob"]); q = -np.concatenate(d["dist"])
        print(f"{src:12s}{len(y):>12}{int(y.sum()):>8}"
              f"{auc(p[y], p[~y]):>13.3f}{auc(q[y], q[~y]):>15.3f}")
    print()
    print("registered: <= our distance cost -> DEAD, close it; clearly above -> SCREEN PASS ONLY,")
    print("            zero transfer information (the transformer trained on these 199 samples too).")


def index_features(feat_maps: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Their `_index_features`: integer index of the feature map at node voxels."""
    sp = feat_maps.shape[2:]
    z = coords[0, :, 0].long().clamp(0, sp[0] - 1)
    y = coords[0, :, 1].long().clamp(0, sp[1] - 1)
    x = coords[0, :, 2].long().clamp(0, sp[2] - 1)
    return feat_maps[0, :, z, y, x].T[None]


if __name__ == "__main__":
    main()
