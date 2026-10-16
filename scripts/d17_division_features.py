#!/usr/bin/env python
"""D17 - do the host U-Net's 32 features separate real divisions from candidates?

The division module is blocked at the ranking step: 37.7% of ground-truth
divisions are reachable by the generator and lost to it, our geometric cost is
saturated, and our own appearance features are at chance for mitosis (AUC 0.490
for sigma, 0.515 for response). We have three scalars per detection; the shape
change a dividing nucleus goes through is not in them.

This was almost dismissed on a bad argument: the model's `detect_head` is a
(1, 32, 1, 1, 1) convolution -- a *linear probe* on features trained for edge
prediction -- and it is no better than our detector at matched budget. That says
nothing about whether the 32 dimensions carry shape information a non-linear
reader could use. Substituting that inference for a measurement is the error this
project has paid for most often.

Positives are the parent nodes of ground-truth divisions that the generator can
actually reach. Negatives are the parent nodes of fork candidates in the same
frames that are not real divisions -- the exact population the ranker has to
separate them from, not a random sample of the volume.

Reading rule, fixed before the numbers, corrected for multiplicity: with 32
dimensions and ~57 positives, the largest of 32 null AUCs sits near
0.5 + 2.2 * sqrt(0.25/57) = 0.57, so a single dimension has to clear a
substantially higher bar than the 0.490 it is being compared against.

    best single dimension  >= 0.68   worth building
    5-fold CV classifier   >= 0.70   worth building
    otherwise                        the features carry nothing for this, and
                                     every remaining path is closed by
                                     measurement rather than by inference
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
HOST = ROOT / "work/host/cellmot-baseline-artifacts"
sys.path.insert(0, str(HOST / "repo/src"))
sys.path.insert(0, str(ROOT / "src"))

from tracking_cellmot.models import TemporalUNet3D  # noqa: E402

from biohub.data import (  # noqa: E402
    SCALE_ARR, list_samples, open_volume, read_frame, read_gt,
)
from biohub.graph import TrackGraph  # noqa: E402

GATE_UM = 7.0
PAR_UM, SIS_UM = 12.0, 16.0


PACK = ROOT / "work/pub/supportpack"
DOWNSAMPLE = (1, 4, 4)


def zarr_quantiles(zarr_path):
    import zarr
    q = dict(zarr.open(str(zarr_path), mode="r").attrs)["image_statistics"]["quantiles"]
    return float(q["0.001"]), float(q["0.999"])


def load_unet(device: str):
    # The support pack's 400ep checkpoint -- the one the 0.941 cluster runs --
    # not the host baseline this script originally loaded.
    cfg = json.loads((PACK / "config.json").read_text())
    sd = torch.load(PACK / "edge_predictor_best.pth", map_location="cpu", weights_only=True)
    net = TemporalUNet3D(in_channels=1, out_channels=cfg["unet_out_channels"],
                         layers=cfg["unet_layers"], gradient_checkpointing=False)
    m, u = net.load_state_dict({k[5:]: v for k, v in sd.items()
                                if k.startswith("unet.")}, strict=False)
    assert not m and not u
    return net.to(device).eval(), cfg


def matched(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
    out = np.full(len(gt), -1, np.int64)
    if not len(gt) or not len(det):
        return out
    d = np.linalg.norm(gt[:, None, :] - det[None, :, :], axis=2)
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
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    rk = np.argsort(np.argsort(allv)) + 1.0
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v15_t099")
    ap.add_argument("--neg-per-frame", type=int, default=24)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    net, cfg = load_unet(args.device)
    W = int(cfg.get("window_size", 2))
    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    rng = np.random.default_rng(0)
    P: list[np.ndarray] = []
    N: list[np.ndarray] = []
    t0 = time.time()
    frames_done = 0

    for gp in sorted(args.graphs.glob("*.npz")):
        name = gp.stem
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_edges == 0:
            continue
        ids, tzyx, edges = read_gt(S[name].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                      np.int64).reshape(-1, 2)
        if not len(ge):
            continue
        src, cnt = np.unique(ge[:, 0], return_counts=True)
        divs = [int(x) for x in src[cnt >= 2]]
        if not divs:
            continue

        pos_um = g.zyx * SCALE_ARR
        gt_um = tzyx[:, 1:] * SCALE_ARR
        m = np.full(len(tzyx), -1, np.int64)
        for tv in np.unique(g.t):
            idx = np.flatnonzero(g.t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = matched(gt_um[gi], pos_um[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]

        indeg = np.zeros(g.num_nodes, np.int64)
        np.add.at(indeg, g.edges[:, 1], 1)
        ex = {(int(a), int(b)) for a, b in g.edges}

        # Reachable true divisions: parent matched, both daughters matched, a
        # trunk edge to anchor on, the other daughter still a track start.
        want: dict[int, list[int]] = {}
        succ: dict[int, list[int]] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
        for d in divs:
            kids = succ[d][:2]
            if m[d] < 0 or any(m[k] < 0 for k in kids):
                continue
            u = int(m[d])
            w1, w2 = int(m[kids[0]]), int(m[kids[1]])
            anch = [(u, x) in ex for x in (w1, w2)]
            if not any(anch):
                continue
            other = w2 if anch[0] else w1
            if indeg[other] > 0:
                continue
            want.setdefault(int(g.t[u]), []).append(u)
        if not want:
            continue

        arr = open_volume(S[name].zarr_path)
        for tv, parents in want.items():
            if tv + W > arr.shape[0]:
                continue
            dz, dy, dx = DOWNSAMPLE
            x = np.stack([read_frame(arr, tv + k)[::dz, ::dy, ::dx]
                          for k in range(W)]).astype(np.float32)
            q_low, q_high = zarr_quantiles(S[name].zarr_path)
            x = np.clip((x - q_low) / (q_high - q_low + 1e-6), 0.0, None)
            with torch.no_grad():
                feat = net(torch.from_numpy(x)[None, :, None].to(args.device))[0, 0]
            frames_done += 1
            here = np.flatnonzero(g.t == tv)
            # Negatives: fork-candidate parents in this frame that are not real
            # divisions -- the population the ranker actually competes against.
            cand = [int(a) for a, b in g.edges if int(g.t[a]) == tv]
            cand = [c for c in set(cand) if c not in parents]
            if len(cand) > args.neg_per_frame:
                cand = list(rng.choice(cand, args.neg_per_frame, replace=False))

            def grab(node: int) -> np.ndarray:
                z0, y0, x0 = np.rint(g.zyx[node] / np.asarray(DOWNSAMPLE, dtype=float)).astype(int)
                z0 = int(np.clip(z0, 0, feat.shape[1] - 1))
                y0 = int(np.clip(y0, 0, feat.shape[2] - 1))
                x0 = int(np.clip(x0, 0, feat.shape[3] - 1))
                return feat[:, z0, y0, x0].float().cpu().numpy()

            for u in parents:
                P.append(grab(u))
            for c in cand:
                N.append(grab(int(c)))
        del arr

    P = np.asarray(P)
    N = np.asarray(N)
    print(f"{len(P)} reachable division parents, {len(N)} candidate parents, "
          f"{frames_done} frames, {(time.time()-t0)/60:.1f} min")
    if len(P) < 10:
        print("too few positives to read"); return

    aucs = np.array([auc(P[:, d], N[:, d]) for d in range(P.shape[1])])
    two = np.maximum(aucs, 1 - aucs)
    o = np.argsort(-two)
    print()
    print(f"{'dim':>5}{'AUC':>9}{'|two-sided|':>13}")
    for d in o[:8]:
        print(f"{d:>5}{aucs[d]:>9.3f}{two[d]:>13.3f}")
    print()
    print(f"  best single dimension (two-sided): {two[o[0]]:.3f}   bar 0.68")

    # 5-fold CV logistic regression on all 32, standardised. Written out rather
    # than imported: the point is a cross-validated multivariate read, and one
    # more dependency in the offline wheel set is a real cost for a diagnostic.
    X = np.vstack([P, N]).astype(np.float64)
    y = np.r_[np.ones(len(P)), np.zeros(len(N))]
    rs = np.random.default_rng(0)
    idx = rs.permutation(len(y))
    folds = np.array_split(idx, 5)
    scores = []
    for f in range(5):
        te = folds[f]
        tr = np.concatenate([folds[k] for k in range(5) if k != f])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        Xtr = np.c_[Xtr, np.ones(len(Xtr))]
        Xte = np.c_[Xte, np.ones(len(Xte))]
        w = np.zeros(Xtr.shape[1])
        # class-balanced weights: 24 negatives per positive would otherwise
        # let the fit ignore the positives entirely
        cw = np.where(y[tr] == 1, len(tr) / (2 * max(y[tr].sum(), 1)),
                      len(tr) / (2 * max((1 - y[tr]).sum(), 1)))
        for _ in range(600):
            p_ = 1 / (1 + np.exp(-Xtr @ w))
            grad = Xtr.T @ (cw * (p_ - y[tr])) / len(tr) + 0.1 * np.r_[w[:-1], 0]
            w -= 1.0 * grad
        scores.append(auc((Xte @ w)[y[te] == 1], (Xte @ w)[y[te] == 0]))
    scores = np.array(scores)
    print(f"  5-fold CV logistic on all 32:      {scores.mean():.3f} "
          f"(+- {scores.std():.3f})   bar 0.70")
    print()
    print("  our own appearance features, same question: sigma 0.490, response 0.515")


if __name__ == "__main__":
    main()
