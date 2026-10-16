#!/usr/bin/env python
"""D35 - the assignment the linker actually makes, distance against learned probability.

AUC could not answer this. Over all candidates the negative class is dominated
by real edges between unannotated cells (annotation covers 0.6%), so the AUC
measures "is this cell annotated". Restricting negatives to pairs whose *both*
endpoints are annotated leaves 22 negatives against 5,973 positives -- two
annotated cells in consecutive frames inside the link gate are nearly always the
same cell. Neither population is the one the linker decides among.

So skip the proxy. Same Hungarian, same candidates, same gate; the only change
is the weight:

    A   minimise distance          (our linker's rule)
    B   maximise learned P(edge)   (their ILP's and motion relink's input)

and the score is the quantity that lands on `edge_jaccard` directly: of the GT
edges whose *both* endpoints matched a predicted node -- the edges the metric can
actually see and credit -- how many does each assignment reproduce?

Reported separately for DoG nodes and host nodes, because the transformer was
trained on host nodes and feeding it ours is an input-distribution shift; if the
learned weight wins only on host nodes, the route is locked behind a front end
that just measured -0.004 on the public board, which is a different closure from
"it does not help".

Also reported: the **hard subset** -- frame pairs where a source node's second
nearest target is within 1.5x its nearest. Distance is trivially right when the
next candidate is 6 um away; the linker's real losses are the near-ties, and a
gain confined to the easy majority buys nothing on the metric.

Confidence intervals resample **samples**, not edges: the ~6,000 GT-visible
edges sit in a few hundred tracks, and treating them as independent would
tighten the interval by roughly 3x.

Registered before running, and still asymmetric -- the transformer trained on
these 199 samples too:

    B <= A            DEAD. It does not win on data it was fitted to.
    B > A by >= 2%    SCREEN PASS ONLY: zero transfer information, buys the
                      right to spend one pre-registered paired submission.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work/host/cellmot-baseline-artifacts/repo/src"))
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("d34", ROOT / "scripts/d34_edge_model_auc.py")
d34 = importlib.util.module_from_spec(_spec)
sys.modules["d34"] = d34
_spec.loader.exec_module(d34)

from biohub.data import SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.detect import detect_frame  # noqa: E402
from biohub.hostdet import zarr_quantiles  # noqa: E402

import json  # noqa: E402


def assign(cost: np.ndarray, ii: np.ndarray, jj: np.ndarray, w: np.ndarray,
           n0: int, n1: int) -> set[tuple[int, int]]:
    """Hungarian over the gated candidates only, minimising ``w``."""
    if not len(ii):
        return set()
    big = w.max() + 1.0
    m = np.full((n0, n1), big, dtype=float)
    m[ii, jj] = w
    r, c = linear_sum_assignment(m)
    return {(int(a), int(b)) for a, b in zip(r, c) if m[a, b] < big}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=199)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--hard-ratio", type=float, default=1.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = json.loads((d34.PACK / "config.json").read_text())
    model = d34.EdgeModel(cfg)
    sd = torch.load(d34.PACK / "edge_predictor_best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=False)
    model = model.to(args.device).eval()
    dz, dy, dx = d34.DOWNSAMPLE
    ds_arr = np.asarray(d34.DOWNSAMPLE, dtype=np.float32)
    sigmas = np.geomspace(1.5, 6.0, 7)

    # per sample: [visible, correct_dist, correct_prob, visible_hard, hard_dist, hard_prob]
    acc = {src: defaultdict(lambda: np.zeros(6)) for src in ("DoG", "host")}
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
                feat = model.unet(x)

            sets = {"DoG": (detect_frame(v0, sigmas, device=args.device, nms_radius_um=2.0,
                                         response_quantile=0.80, subvoxel=False).zyx,
                            detect_frame(v1, sigmas, device=args.device, nms_radius_um=2.0,
                                         response_quantile=0.80, subvoxel=False).zyx)}
            if hz is not None:
                sets["host"] = (hz["zyx"][(hz["t"] == t) & (hz["score"] > 0.99)],
                                hz["zyx"][(hz["t"] == t + 1) & (hz["score"] > 0.99)])

            for src, (a0, a1) in sets.items():
                n0, n1 = np.asarray(a0, float), np.asarray(a1, float)
                if len(n0) < 2 or len(n1) < 2:
                    continue
                um0, um1 = n0 * SCALE_ARR, n1 * SCALE_ARR
                dd, _ = cKDTree(um0).query(um0, k=2)
                gate = float(np.clip(d34.LINK_RATIO * float(np.median(dd[:, 1])),
                                     d34.LINK_LO, d34.LINK_HI))
                nb = cKDTree(um1).query_ball_point(um0, r=gate)
                idx = [(i, j) for i, js in enumerate(nb) for j in js]
                if not idx:
                    continue
                ii = np.array([p[0] for p in idx]); jj = np.array([p[1] for p in idx])
                dist = np.linalg.norm(um0[ii] - um1[jj], axis=1)

                c0 = torch.from_numpy((n0 / ds_arr).astype(np.float32))[None].to(args.device)
                c1 = torch.from_numpy((n1 / ds_arr).astype(np.float32))[None].to(args.device)
                sh = (2,) + tuple(pair.shape[1:])
                r0 = np.column_stack([np.zeros(len(n0)), n0 / ds_arr]).astype(np.float32)
                r1 = np.column_stack([np.ones(len(n1)), n1 / ds_arr]).astype(np.float32)
                p0 = torch.from_numpy(d34.pos_features(r0, sh))[None].to(args.device)
                p1 = torch.from_numpy(d34.pos_features(r1, sh))[None].to(args.device)
                mk0 = torch.ones(1, len(n0), dtype=torch.bool, device=args.device)
                mk1 = torch.ones(1, len(n1), dtype=torch.bool, device=args.device)
                with torch.no_grad():
                    f0 = d34.index_features(feat[:, 0], c0)
                    f1 = d34.index_features(feat[:, 1], c1)
                    dsa = torch.from_numpy(ds_arr).to(args.device)
                    lg = model.transformer(torch.cat([f0, p0], -1), torch.cat([f1, p1], -1),
                                           c0 * dsa, c1 * dsa, mk0, mk1)
                    prob = torch.sigmoid(lg)[0].cpu().numpy()[ii, jj]

                A = assign(None, ii, jj, dist, len(n0), len(n1))
                B = assign(None, ii, jj, -prob, len(n0), len(n1))

                # GT edges the metric can see: both endpoints matched
                m0 = d34.match_to_gt(tzyx[gi0, 1:] * SCALE_ARR, um0)
                m1 = d34.match_to_gt(tzyx[gi1, 1:] * SCALE_ARR, um1)
                gt2n0 = {int(gi0[k]): int(v) for k, v in enumerate(m0) if v >= 0}
                gt2n1 = {int(gi1[k]): int(v) for k, v in enumerate(m1) if v >= 0}
                visible = [(gt2n0[a], gt2n1[b]) for a, b in ge
                           if a in gt2n0 and b in gt2n1]
                if not visible:
                    continue
                # hard subset: the source node's 2nd nearest target is within
                # hard_ratio of its nearest -- a near-tie the weight must break
                k = min(2, len(um1))
                dn, _ = cKDTree(um1).query(um0, k=k)
                if dn.ndim == 1:
                    dn = dn[:, None]
                hard = (dn[:, -1] < args.hard_ratio * np.maximum(dn[:, 0], 1e-6)) if k > 1 \
                    else np.zeros(len(um0), bool)

                v = np.array([1.0, float(sum(e in A for e in visible)),
                              float(sum(e in B for e in visible)), 0.0, 0.0, 0.0])
                v[0] = len(visible)
                vh = [e for e in visible if hard[e[0]]]
                v[3] = len(vh)
                v[4] = float(sum(e in A for e in vh))
                v[5] = float(sum(e in B for e in vh))
                acc[src][s.name] += v
        if si % 25 == 0:
            print(f"  {si}/{len(samples)}", flush=True)

    rng = np.random.default_rng(0)
    print()
    for src, per in acc.items():
        if not per:
            continue
        names = sorted(per)
        M = np.array([per[n] for n in names])
        tot = M.sum(axis=0)
        d_all = (tot[2] - tot[1]) / max(tot[0], 1)
        d_hard = (tot[5] - tot[4]) / max(tot[3], 1)
        # paired bootstrap over SAMPLES
        boot = []
        for _ in range(4000):
            k = rng.integers(0, len(M), len(M))
            T = M[k].sum(axis=0)
            boot.append((T[2] - T[1]) / max(T[0], 1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"=== {src} nodes ===  {len(names)} samples")
        print(f"  GT-visible edges          {int(tot[0]):>7}")
        print(f"  reproduced, distance      {int(tot[1]):>7}   {tot[1]/max(tot[0],1):.4f}")
        print(f"  reproduced, learned P     {int(tot[2]):>7}   {tot[2]/max(tot[0],1):.4f}")
        print(f"  delta (learned - distance)          {d_all:+.4f}   95% CI "
              f"[{lo:+.4f}, {hi:+.4f}]  (sample-level bootstrap)")
        print(f"  hard subset (near-ties)   {int(tot[3]):>7}  distance {tot[4]/max(tot[3],1):.4f}"
              f"   learned {tot[5]/max(tot[3],1):.4f}   delta {d_hard:+.4f}")
        print()
    print("registered: B <= A -> DEAD; B > A by >= 2% -> screen pass only, one paired submission.")


if __name__ == "__main__":
    main()
