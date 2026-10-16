#!/usr/bin/env python
"""D79 part 1: crops for a parent-centric mitosis detector on the stack's final nodes.

For every film of the anatomy output: match the stack's nodes to GT (official 7-um matching);
a matched node whose GT node has two children is a dividing PARENT (label 1) at that frame; a matched
node whose GT node has one child is a continuing cell (label 0) -- these are the cells whose false
forks the metric charges. Unmatched nodes are sampled at 3% as extra negatives (label 0, weight 0.5)
and are the population the detector must run on at test time. Also every node's stack out-degree.

Crop: raw int16 voxels at frames t-1, t, t+1 (edge frames replicated) around the node:
z +-4 (9 slices, 14.6 um), y/x +-14 (29 px, 11.8 um) -> (3, 9, 29, 29). Stored as a memmap with a
row table (film, node index, t, label, weight, outdeg) and the film's 0.001/0.999 quantiles.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, open_volume, read_frame  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

import os as _os
RZ, RXY, DT = int(_os.environ.get('D79_RZ', 4)), int(_os.environ.get('D79_RXY', 14)), int(_os.environ.get('D79_DT', 1))
SHAPE = (2 * DT + 1, 2 * RZ + 1, 2 * RXY + 1, 2 * RXY + 1)


def film_rows(args):
    sub_path, ds, neg_frac, seed = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); n = len(tzyx)
    outdeg = np.bincount(e[:, 0], minlength=n)
    pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
    ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    gsucc = defaultdict(int)
    for r in gt_g.edge_attrs().iter_rows(named=True): gsucc[int(r["source_id"])] += 1
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = p2g.get(i)
        if g is not None:
            k = gsucc.get(g, 0)
            if k >= 2: rows.append((i, 1, 1.0))
            elif k == 1: rows.append((i, 0, 1.0))
        elif rng.random() < neg_frac:
            rows.append((i, 0, 0.5))
    idx = np.array([r[0] for r in rows], dtype=np.int64)
    meta = zarr_meta(ds)
    return ds, tzyx[idx], idx, np.array([r[1] for r in rows], np.int8), np.array([r[2] for r in rows], np.float32), outdeg[idx], meta


def zarr_meta(ds):
    import zarr
    a = dict(zarr.open_group(str(ROOT / f"data/train/{ds}.zarr"), mode="r").attrs)
    q = a.get("image_statistics", {}).get("quantiles", {})
    return float(q.get("0.001", 0.0)), float(q.get("0.999", 1.0))


def crop_film(ds, tzyx_sel, out, offset):
    arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T, Z, Y, X = arr.shape
    vol = np.stack([read_frame(arr, t) for t in range(T)], axis=0)
    for k, (t, z, y, x) in enumerate(tzyx_sel):
        t, z, y, x = int(t), int(round(z)), int(round(y)), int(round(x))
        for j, dt in enumerate(range(-DT, DT + 1)):
            tt = min(max(t + dt, 0), T - 1)
            z0, z1 = z - RZ, z + RZ + 1; y0, y1 = y - RXY, y + RXY + 1; x0, x1 = x - RXY, x + RXY + 1
            sub = vol[tt, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
            pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
            if any(p != (0, 0) for p in pad): sub = np.pad(sub, pad, mode="edge")
            out[offset + k, j] = sub
    del vol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--out", default=str(ROOT / "work/d79"))
    ap.add_argument("--neg-frac", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stems = sorted(pd.read_csv(args.submission, usecols=["dataset"]).dataset.unique())
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    with Pool(args.workers) as pool:
        parts = pool.map(film_rows, [(args.submission, ds, args.neg_frac, i) for i, ds in enumerate(stems)])
    total = sum(len(p[2]) for p in parts)
    print(f"{len(parts)} films, {total:,} crops: positives {sum(int((p[3] == 1).sum()) for p in parts)}, annotated negatives {sum(int(((p[3] == 0) & (p[4] == 1.0)).sum()) for p in parts)}, sampled unmatched {sum(int((p[4] == 0.5).sum()) for p in parts)}", flush=True)
    mm = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.int16, shape=(total, *SHAPE))
    table = []; off = 0
    for ds, tz, idx, lab, w, od, (q_lo, q_hi) in parts:
        crop_film(ds, tz, mm, off)
        for k in range(len(idx)):
            table.append((ds, int(idx[k]), int(tz[k, 0]), float(tz[k, 1]), float(tz[k, 2]), float(tz[k, 3]), int(lab[k]), float(w[k]), int(od[k]), q_lo, q_hi, off + k))
        off += len(idx); print(f"  {ds}: {len(idx)} crops (pos {int((lab == 1).sum())})", flush=True)
    mm.flush()
    pd.DataFrame(table, columns=["dataset", "node", "t", "z", "y", "x", "label", "weight", "outdeg", "q_lo", "q_hi", "row"]).to_parquet(out / "rows.parquet", index=False)
    print("done ->", out)


if __name__ == "__main__":
    main()
