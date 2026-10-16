#!/usr/bin/env python
"""D69: run HOCT general_v0 (royerlab) over the stack's FINAL nodes of the 87 GT films, exactly the
way sjlee101's lf-hoctveto cell does it on Kaggle (3-um spheres painted per node, raw frames as
images, max_delta_t 1, tiled (5,32,128,128)), and cache HOCT's proposed edges per film as index pairs
into the film_graph node order. Policies over these pairs are scored separately (d70)."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import open_volume, read_frame  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402

SCALE_ZYX = (1.625, 0.40625, 0.40625)
RADIUS_UM = 3.0
TILE, OVERLAP = (5, 32, 128, 128), (1, 8, 16, 16)
MAX_DELTA_T = 1


def rasterize_spheres(det: np.ndarray, shape: tuple) -> np.ndarray:
    """One 3-um anisotropic sphere per node; labels 1..K per frame; overlaps go to the nearest centre."""
    T, Z, Y, X = shape
    labels = np.zeros(shape, dtype=np.int16)
    sz, sy, sx = SCALE_ZYX
    rz, ry, rx = (int(math.ceil(RADIUS_UM / s)) for s in SCALE_ZYX)
    r2 = RADIUS_UM ** 2
    t_all = det[:, 0].astype(int)
    for t in range(T):
        rows = det[t_all == t]
        if len(rows) > 32000:
            raise RuntimeError(f"frame {t}: {len(rows)} nodes exceed the int16 label range")
        best = np.full((Z, Y, X), np.inf, dtype=np.float32)
        lab = labels[t]
        for k, (_, cz, cy, cx) in enumerate(rows, start=1):
            z0, z1 = max(0, int(math.floor(cz)) - rz), min(Z, int(math.ceil(cz)) + rz + 1)
            y0, y1 = max(0, int(math.floor(cy)) - ry), min(Y, int(math.ceil(cy)) + ry + 1)
            x0, x1 = max(0, int(math.floor(cx)) - rx), min(X, int(math.ceil(cx)) + rx + 1)
            if z0 >= z1 or y0 >= y1 or x0 >= x1:
                continue
            zz = (np.arange(z0, z1) - cz) * sz
            yy = (np.arange(y0, y1) - cy) * sy
            xx = (np.arange(x0, x1) - cx) * sx
            d2 = (zz[:, None, None] ** 2 + yy[None, :, None] ** 2 + xx[None, None, :] ** 2).astype(np.float32)
            sub_best = best[z0:z1, y0:y1, x0:x1]
            hit = (d2 <= r2) & (d2 < sub_best)
            sub_best[hit] = d2[hit]
            lab[z0:z1, y0:y1, x0:x1][hit] = k
    return labels


def snap_to_nodes(t: np.ndarray, zyx: np.ndarray, det: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree
    scale = np.asarray(SCALE_ZYX)
    idx_out = np.full(len(t), -1, dtype=int)
    for tt in np.unique(t):
        sel = np.where(t == tt)[0]
        det_sel = np.where(det[:, 0].astype(int) == int(tt))[0]
        if len(det_sel) == 0:
            raise RuntimeError(f"HOCT node at frame {tt} but no pipeline node there")
        _, k = cKDTree(det[det_sel, 1:] * scale).query(zyx[sel] * scale, k=1)
        idx_out[sel] = det_sel[k]
    if len(np.unique(idx_out)) != len(idx_out):
        raise RuntimeError("HOCT nodes do not map one-to-one onto pipeline nodes")
    return idx_out


def predict_pairs(model, labels, images, det, n_chunks: int):
    """HOCT over the whole movie or n_chunks overlapping time chunks; returns (pairs as index pairs
    into det, number of HOCT nodes)."""
    import torch
    from hoct import predict
    from tracksdata.functional import TilingScheme
    T = labels.shape[0]
    starts = [round(i * T / n_chunks) for i in range(n_chunks)] + [T]
    pairs: set = set(); n_nodes = 0
    for i in range(n_chunks):
        s, e_own = starts[i], starts[i + 1]
        e_frames = min(T, e_own + 1)
        sub = np.where((det[:, 0] >= s) & (det[:, 0] < e_frames))[0]
        det_sub = det[sub].copy(); det_sub[:, 0] -= s
        with torch.inference_mode():
            sol = predict(model, labels=labels[s:e_frames], images=None if images is None else images[s:e_frames],
                          scale=(1.0, *SCALE_ZYX), max_delta_t=MAX_DELTA_T,
                          tiling_scheme=TilingScheme(tile_shape=TILE, overlap_shape=OVERLAP))
        nodes = sol.node_attrs(attr_keys=["node_id", "t", "z", "y", "x"])
        edges = sol.edge_attrs(attr_keys=[])
        t_loc = nodes["t"].to_numpy().astype(int)
        zyx = np.stack([nodes[c].to_numpy() for c in ("z", "y", "x")], 1).astype(float)
        snap = snap_to_nodes(t_loc, zyx, det_sub)
        h2i = {int(n): int(sub[k]) for n, k in zip(nodes["node_id"].to_list(), snap)}
        src_t = {int(n): int(tt) + s for n, tt in zip(nodes["node_id"].to_list(), t_loc)}
        n_nodes += sum(1 for n in nodes["node_id"].to_list() if s <= src_t[int(n)] < e_own)
        for a, b in zip(edges["source_id"].to_list(), edges["target_id"].to_list()):
            if s <= src_t[int(a)] < e_own:
                pairs.add((h2i[int(a)], h2i[int(b)]))
        del sol
        torch.cuda.empty_cache()
    return pairs, n_nodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--weights", default=str(ROOT / "work/hoct/model/general_v0.pt"))
    ap.add_argument("--out", default=str(ROOT / "work/hoct_pairs"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sub = pd.read_csv(args.submission)
    stems = sorted(sub.dataset.astype(str).unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    if args.limit: stems = stems[:args.limit]
    from hoct import load_model
    import torch
    model = load_model(args.weights, device="cuda")
    print(f"hoct general_v0 loaded ({sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params); {len(stems)} films", flush=True)
    for i, ds in enumerate(stems):
        f = out / f"{ds}.npz"
        if f.exists():
            print(f"[{i+1}/{len(stems)}] {ds}: cached", flush=True); continue
        t0 = time.time()
        tzyx, e = film_graph(sub, ds)
        arr = open_volume(ROOT / f"data/train/{ds}.zarr")
        T = int(arr.shape[0])
        volume = np.stack([read_frame(arr, t) for t in range(T)], axis=0)
        labels = rasterize_spheres(tzyx, volume.shape)
        t1 = time.time()
        pairs = None; err = ""; n_h = 0
        for n_chunks in (1, 2, 4):
            try:
                pairs, n_h = predict_pairs(model, labels, None if args.no_images else volume, tzyx, n_chunks)
                break
            except RuntimeError as exc:
                err = str(exc)[:200]; print(f"   {ds}: HOCT with {n_chunks} chunk(s) failed: {err}; retrying", flush=True)
                torch.cuda.empty_cache()
        if pairs is None:
            print(f"[{i+1}/{len(stems)}] {ds}: FAILED ({err})", flush=True); continue
        P = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
        stack = {(int(s), int(d)) for s, d in e}
        agree = sum(1 for p in pairs if p in stack)
        np.savez_compressed(f, pairs=P, n_nodes=len(tzyx), n_hoct_nodes=n_h, n_chunks=n_chunks,
                            secs_paint=t1 - t0, secs_hoct=time.time() - t1)
        print(f"[{i+1}/{len(stems)}] {ds}: {len(tzyx)} nodes ({n_h} seen by HOCT), stack {len(e)} edges, HOCT {len(P)} edges, "
              f"agree {agree} ({agree/max(len(e),1):.1%} of stack, {agree/max(len(P),1):.1%} of HOCT); "
              f"paint {t1-t0:.0f}s, hoct {time.time()-t1:.0f}s, chunks {n_chunks}", flush=True)


if __name__ == "__main__":
    main()
