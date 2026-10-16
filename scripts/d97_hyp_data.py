#!/usr/bin/env python
"""D97 part 1: crops for a HYPOTHESIS-centric division detector.

A hypothesis is (p at t, c = p's linked child at t+1, d2 = a candidate second daughter at t+1), exactly the
object the M policy decides on. Candidates are built with the shipped gate: p has one child, d2 is an orphan
within R of p with sister distance |d2 - c| in [S_MIN, S_MAX].

Label: 1 when p is an annotated dividing parent AND {c, d2} match its two GT daughters (the hypothesis is the
true division); 0 when p is an annotated continuing cell (the false forks the metric charges); -1 (weight 0.5,
loss-carrying but down-weighted) when p is unmatched.

Crop: raw int16 at frames t and t+1 around each of the three nodes, z +- RZ, y/x +- RXY -> (6, 2RZ+1, 2RXY+1,
2RXY+1) with channel order [p@t, p@t+1, c@t, c@t+1, d2@t, d2@t+1]. Scalars saved alongside: sister distance,
|d2 - p|, |c - p|, the parent's own step, local spacing.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, open_volume, read_frame  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

RZ, RXY = int(os.environ.get("D97_RZ", 4)), int(os.environ.get("D97_RXY", 20))
R_UM, S_MIN, S_MAX = 12.0, 4.0, 16.0
NEG_FRAC = float(os.environ.get("D97_NEG_FRAC", 0.05))
SHAPE = (6, 2 * RZ + 1, 2 * RXY + 1, 2 * RXY + 1)


def film_rows(args):
    sub_path, ds, seed = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    outdeg = np.bincount(e[:, 0], minlength=n)
    pred = {int(d): int(s) for s, d in e}
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {t: (np.array(v), cKDTree(pos[np.array(v)])) for t, v in by_t.items() if len(v)}

    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    gt_g = gt_to_tracksdata(geff)
    gsucc = defaultdict(list)
    for r in gt_g.edge_attrs().iter_rows(named=True): gsucc[int(r["source_id"])].append(int(r["target_id"]))

    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        if outdeg[p] != 1: continue
        c = succ[p][0]; t = int(t_all[p])
        ids, tree = trees.get(t + 1, (np.array([]), None))
        if tree is None: continue
        for j in tree.query_ball_point(pos[p], R_UM):
            d2 = int(ids[j])
            if d2 == c or d2 in pred: continue          # orphan only, as the shipped policy requires
            sis = float(np.linalg.norm(pos[d2] - pos[c]))
            if not (S_MIN <= sis <= S_MAX): continue
            g = p2g.get(p)
            if g is not None:
                kids = gsucc.get(g, [])
                if len(kids) >= 2:
                    want = {g2p.get(k) for k in kids}
                    label, weight = (1, 1.0) if {c, d2} <= want else (0, 1.0)
                elif len(kids) == 1:
                    label, weight = 0, 1.0
                else:
                    continue                             # GT track ends: not evidence either way
            else:
                if rng.random() >= NEG_FRAC: continue
                label, weight = 0, 0.5
            rows.append((ds, p, c, d2, t, label, weight, sis,
                         float(np.linalg.norm(pos[d2] - pos[p])), float(np.linalg.norm(pos[c] - pos[p])),
                         float(np.linalg.norm(pos[p] - pos[pred[p]])) if p in pred else 0.0))
    meta = zarr_meta(ds)
    return ds, tzyx, rows, meta


def zarr_meta(ds):
    import zarr
    a = dict(zarr.open_group(str(ROOT / f"data/train/{ds}.zarr"), mode="r").attrs)
    q = a.get("image_statistics", {}).get("quantiles", {})
    return float(q.get("0.001", 0.0)), float(q.get("0.999", 1.0))


def crop_film(ds, tzyx, rows, out, offset):
    arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T, Z, Y, X = arr.shape
    vol = np.stack([read_frame(arr, t) for t in range(T)], axis=0)

    def grab(t, z, y, x):
        z0, z1 = z - RZ, z + RZ + 1; y0, y1 = y - RXY, y + RXY + 1; x0, x1 = x - RXY, x + RXY + 1
        sub = vol[t, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
        pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
        return np.pad(sub, pad, mode="edge") if any(q != (0, 0) for q in pad) else sub

    for k, r in enumerate(rows):
        p, c, d2, t = r[1], r[2], r[3], r[4]
        t1 = min(t + 1, T - 1)
        for ch, node in enumerate((p, c, d2)):
            z, y, x = (int(round(v)) for v in tzyx[node, 1:])
            out[offset + k, 2 * ch] = grab(t, z, y, x)
            out[offset + k, 2 * ch + 1] = grab(t1, z, y, x)
    del vol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/c_local/submission_EJ87.csv"))
    ap.add_argument("--out", default=str(ROOT / "work/d97"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stems = sorted(pd.read_csv(args.submission, usecols=["dataset"]).dataset.unique())
    with Pool(args.workers) as pool:
        parts = pool.map(film_rows, [(args.submission, ds, i) for i, ds in enumerate(stems)])
    total = sum(len(p[2]) for p in parts)
    labs = np.array([r[5] for p in parts for r in p[2]]); ws = np.array([r[6] for p in parts for r in p[2]])
    print(f"{len(parts)} films, {total:,} hypotheses: TRUE {int((labs == 1).sum())}, "
          f"false at annotated parents {int(((labs == 0) & (ws == 1.0)).sum()):,}, sampled unmatched {int((ws == 0.5).sum()):,}", flush=True)
    mm = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.int16, shape=(total, *SHAPE))
    table = []; off = 0
    for ds, tzyx, rows, (q_lo, q_hi) in parts:
        crop_film(ds, tzyx, rows, mm, off)
        for k, r in enumerate(rows):
            table.append((*r, q_lo, q_hi, off + k))
        off += len(rows); print(f"  {ds}: {len(rows)} hypotheses", flush=True)
    mm.flush()
    cols = ["dataset", "p", "c", "d2", "t", "label", "weight", "sister", "dist_d2", "dist_c", "parent_step", "q_lo", "q_hi", "row"]
    pd.DataFrame(table, columns=cols).to_parquet(out / "rows.parquet", index=False)
    print("done ->", out)


if __name__ == "__main__":
    main()
