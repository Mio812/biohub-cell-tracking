#!/usr/bin/env python
"""D71: HOCT without the two slow parts -- skimage regionprops (31 s / 45k nodes) and the SCIP ILP
(~70 s) -- so that a veto could fit inside the 12-hour hidden run.

Two graph builders, same model, no ILP; both write per-film candidate tables with HOCT's parental
similarity p(a -> b | b) for every candidate edge (a at t, b at t+1) and the orphan probability per
node, mapped to the film_graph node order:
  rp    hoct.features.create_graph on the painted spheres (regionprops)   -- the reference
  fast  the same node features computed by bincount over the painted label volume
        (centroid, equivalent_diameter_area, intensity min/max/mean/std of the per-frame
        normalised image, inertia tensor from central moments, border_dist) -- no regionprops
Compare: max |sim_rp - sim_fast| over shared candidates; timings per stage."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import open_volume, read_frame  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
from d69_hoct_run import SCALE_ZYX, TILE, OVERLAP, rasterize_spheres, snap_to_nodes  # noqa: E402

DIST_THR, N_NEIGH, DELTA_T = 300.0, 5, 1


def normalize_image(image, uq=0.999):
    image = np.asarray(image, dtype=np.float32)
    lo = image.min(); hi = np.quantile(image, uq)
    return (image - lo) / (hi - lo + 1e-7)


def frame_features(lab: np.ndarray, img: np.ndarray, K: int):
    """Per label 1..K of one (Z, Y, X) frame: centroid, area, intensity stats, central second moments."""
    flat = lab.ravel().astype(np.int64)
    sel = flat > 0
    ids = flat[sel]; vals = img.ravel()[sel].astype(np.float64)
    Z, Y, X = lab.shape
    idx = np.nonzero(sel)[0]
    zz = (idx // (Y * X)).astype(np.float64); yy = ((idx // X) % Y).astype(np.float64); xx = (idx % X).astype(np.float64)
    cnt = np.bincount(ids, minlength=K + 1)[1:].astype(np.float64)
    def bc(w): return np.bincount(ids, weights=w, minlength=K + 1)[1:]
    cz, cy, cx = bc(zz) / cnt, bc(yy) / cnt, bc(xx) / cnt
    s1 = bc(vals); s2 = bc(vals * vals)
    mean = s1 / cnt; var = np.maximum(s2 / cnt - mean * mean, 0.0)
    imin = np.full(K + 1, np.inf); imax = np.full(K + 1, -np.inf)
    np.minimum.at(imin, ids, vals); np.maximum.at(imax, ids, vals)
    # central second moments of the mask (unweighted, voxel units)
    dz, dy, dx = zz - cz[ids - 1], yy - cy[ids - 1], xx - cx[ids - 1]
    mu = {k: bc(v) for k, v in (("zz", dz * dz), ("yy", dy * dy), ("xx", dx * dx), ("zy", dz * dy), ("zx", dz * dx), ("yx", dy * dx))}
    it = np.zeros((K, 3, 3))
    it[:, 0, 0] = (mu["yy"] + mu["xx"]) / cnt; it[:, 1, 1] = (mu["zz"] + mu["xx"]) / cnt; it[:, 2, 2] = (mu["zz"] + mu["yy"]) / cnt
    it[:, 0, 1] = it[:, 1, 0] = -mu["zy"] / cnt; it[:, 0, 2] = it[:, 2, 0] = -mu["zx"] / cnt; it[:, 1, 2] = it[:, 2, 1] = -mu["yx"] / cnt
    return dict(z=cz, y=cy, x=cx, area=cnt, mean=mean, std=np.sqrt(var), imin=imin[1:], imax=imax[1:], inertia=it)


def graph_fast(det, labels, volume):
    import tracksdata as td
    from hoct.features.features import add_border_dist, add_delta_t
    g = td.graph.InMemoryGraph()
    for k in ("z", "y", "x", "equivalent_diameter_area", "intensity_min", "intensity_max", "intensity_mean", "intensity_std"):
        g.add_node_attr_key(k, pl.Float64, 0.0)
    g.add_node_attr_key("inertia_tensor", pl.Array(pl.Float64, (3, 3)), np.zeros((3, 3)))
    T = labels.shape[0]; t_all = det[:, 0].astype(int)
    order = []   # det index per graph node, in insertion order
    for t in range(T):
        rows = np.where(t_all == t)[0]
        K = len(rows)
        if K == 0: continue
        f = frame_features(labels[t], normalize_image(volume[t]), K)
        present = f["area"] > 0
        nodes = []
        for k in np.where(present)[0]:
            nodes.append({"t": t, "z": float(f["z"][k]), "y": float(f["y"][k]), "x": float(f["x"][k]),
                          "equivalent_diameter_area": float((6.0 * f["area"][k] / math.pi) ** (1.0 / 3.0)),
                          "intensity_min": float(f["imin"][k]), "intensity_max": float(f["imax"][k]),
                          "intensity_mean": float(f["mean"][k]), "intensity_std": float(f["std"][k]),
                          "inertia_tensor": f["inertia"][k]})
            order.append(int(rows[k]))
        g.bulk_add_nodes(nodes)
    with td.options.Options(n_workers=1):
        td.edges.DistanceEdges(distance_threshold=DIST_THR, n_neighbors=N_NEIGH, delta_t=DELTA_T, neighbors_per_frame=True).add_edges(g)
        add_delta_t(g)
        add_border_dist(g, labels.shape, was_2d=False)
    g.metadata.update(distance_threshold=DIST_THR, n_neighbors=N_NEIGH, delta_t=DELTA_T, scale=(1.0, *SCALE_ZYX), was_2d=False)
    return g, np.array(order)


def graph_rp(det, labels, volume):
    from hoct.features import create_graph
    g = create_graph(labels=labels, images=volume, gt_graph=None, distance_threshold=DIST_THR, n_neighbors=N_NEIGH, delta_t=DELTA_T, scale=(1.0, *SCALE_ZYX))
    na = g.node_attrs(attr_keys=["node_id", "t", "z", "y", "x"])
    t_loc = na["t"].to_numpy().astype(int); zyx = np.stack([na[c].to_numpy() for c in ("z", "y", "x")], 1).astype(float)
    snap = snap_to_nodes(t_loc, zyx, det)
    order = np.full(int(na["node_id"].max()) + 1, -1); order[na["node_id"].to_numpy()] = snap
    return g, order


def infer(model, g, order):
    import hoct.inference._predict as P
    from hoct._api import _create_dataset
    from tracksdata.functional import TilingScheme
    import torch
    ds = _create_dataset(g, TilingScheme(tile_shape=TILE, overlap_shape=OVERLAP))
    orig = P.solve_tracking; P.solve_tracking = lambda graph, config, return_solution=True: None
    try:
        with torch.inference_mode():
            P.model_predict(model, ds, return_solution=False)
    finally:
        P.solve_tracking = orig
    ea = g.edge_attrs(attr_keys=["similarity"])
    na = g.node_attrs(attr_keys=["node_id", "orphan_prob"])
    a = order[ea["source_id"].to_numpy()]; b = order[ea["target_id"].to_numpy()]
    sim = ea["similarity"].to_numpy().astype(np.float32)
    nid = order[na["node_id"].to_numpy()]; oph = na["orphan_prob"].to_numpy().astype(np.float32)
    return a, b, sim, nid, oph


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--weights", default=str(ROOT / "work/hoct/model/general_v0.pt"))
    ap.add_argument("--out", default=str(ROOT / "work/hoct_sim"))
    ap.add_argument("--path", default="fast", choices=["fast", "rp", "both"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sub = pd.read_csv(args.submission)
    stems = sorted(sub.dataset.astype(str).unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    if args.limit: stems = stems[:args.limit]
    from hoct import load_model
    model = load_model(args.weights, device="cuda")
    paths = ["fast", "rp"] if args.path == "both" else [args.path]
    for i, ds in enumerate(stems):
        tzyx, e = film_graph(sub, ds)
        t0 = time.time()
        arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T = int(arr.shape[0])
        volume = np.stack([read_frame(arr, t) for t in range(T)], axis=0)
        labels = rasterize_spheres(tzyx, volume.shape)
        t_paint = time.time() - t0
        res = {}
        for p in paths:
            f = out / f"{ds}.{p}.npz"
            if f.exists() and args.path != "both":
                print(f"[{i+1}/{len(stems)}] {ds}: {p} cached", flush=True); continue
            t1 = time.time()
            g, order = graph_fast(tzyx, labels, volume) if p == "fast" else graph_rp(tzyx, labels, volume)
            t_graph = time.time() - t1; t2 = time.time()
            a, b, sim, nid, oph = infer(model, g, order)
            t_inf = time.time() - t2
            np.savez_compressed(f, a=a, b=b, sim=sim, nid=nid, oph=oph, n_nodes=len(tzyx), secs_paint=t_paint, secs_graph=t_graph, secs_infer=t_inf)
            res[p] = (a, b, sim)
            print(f"[{i+1}/{len(stems)}] {ds}: {p}: {len(tzyx)} nodes, {len(a)} candidates; paint {t_paint:.0f}s graph {t_graph:.0f}s infer {t_inf:.0f}s", flush=True)
        if len(res) == 2:
            d = {}
            for p, (a, b, sim) in res.items(): d[p] = {(int(x), int(y)): float(s) for x, y, s in zip(a, b, sim)}
            shared = set(d["fast"]) & set(d["rp"])
            diff = np.array([d["fast"][k] - d["rp"][k] for k in shared])
            print(f"   fast vs rp: candidates {len(d['fast'])} / {len(d['rp'])}, shared {len(shared)}; |dsim| max {np.abs(diff).max():.4f} mean {np.abs(diff).mean():.5f}; "
                  f"frac > 0.05: {(np.abs(diff) > 0.05).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
