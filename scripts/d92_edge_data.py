#!/usr/bin/env python
"""D92 part 1: crop pairs for a learned veto on the stack's false edges.

Candidates (test-time computable, no GT): every edge of the final graph whose consensus-motion residual
is >= D92_RESID um (default 2.0). On the 87 GT films that is 10.6 % of the labelled edges and holds
34.8 % of the false ones at a 15.7 % false share.

Crop per edge: raw int16 voxels at the SOURCE position (frames t, t+1) and at the TARGET position
(frames t, t+1), z +-4 (9 slices), y/x +-20 (41 px) -> (4, 9, 41, 41). The model therefore sees what is
at each end of the link before and after the step. Scalars saved alongside: step, residual, relative
residual, assignment margins, local density, degrees, frame.

Labels (only for edges the scorer charges; free edges are kept with label -1 and excluded from the loss):
  1 = the scorer's TP (both endpoints matched, GT-connected), 0 = charged but false.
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
from biohub.data import SCALE, SCALE_ARR, open_volume, read_frame, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

RZ, RXY = int(os.environ.get("D92_RZ", 4)), int(os.environ.get("D92_RXY", 20))
RESID = float(os.environ.get("D92_RESID", 2.0))
K = 12
SHAPE = (4, 2 * RZ + 1, 2 * RXY + 1, 2 * RXY + 1)


def edge_features(tzyx, e):
    """Per-edge geometric features, all computable without ground truth."""
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {t: (np.array(v), cKDTree(pos[np.array(v)])) for t, v in by_t.items() if len(v)}
    edges_by_t = defaultdict(list)
    for s, d in e: edges_by_t[int(t_all[s])].append((int(s), int(d)))
    out = {}
    for t, lst in edges_by_t.items():
        src = np.array([s for s, _ in lst]); dst = np.array([d for _, d in lst])
        disp = pos[dst] - pos[src]; step = np.linalg.norm(disp, axis=1)
        stree = cKDTree(pos[src]); kk = min(K + 1, len(src))
        _, nb = stree.query(pos[src], k=kk); nb = np.atleast_2d(nb)
        cons = np.median(disp[nb], axis=1)
        resid = np.linalg.norm(disp - cons, axis=1)
        local_mag = np.median(np.linalg.norm(disp[nb], axis=2), axis=1)
        ids_t, tree_t = trees[t]; idsB, treeB = trees.get(t + 1, (np.array([]), None))
        for k in range(len(src)):
            s, d = int(src[k]), int(dst[k])
            if treeB is not None and len(idsB) > 1:
                dd, jj = treeB.query(pos[s], k=min(3, len(idsB)))
                alt = [float(x) for x, j in zip(np.atleast_1d(dd), np.atleast_1d(jj)) if int(idsB[j]) != d]
                margin_s = step[k] - (alt[0] if alt else 99.0)
            else:
                margin_s = 99.0
            dd2, jj2 = tree_t.query(pos[d], k=min(3, len(ids_t)))
            alt2 = [float(x) for x, j in zip(np.atleast_1d(dd2), np.atleast_1d(jj2)) if int(ids_t[j]) != s]
            margin_d = step[k] - (alt2[0] if alt2 else 99.0)
            dd3, _ = tree_t.query(pos[s], k=min(2, len(ids_t)))
            out[(s, d)] = (float(step[k]), float(resid[k]), float(resid[k] / max(local_mag[k], 0.5)),
                           float(margin_s), float(margin_d), float(np.atleast_1d(dd3)[-1]), float(local_mag[k]))
    return out


def film_rows(args):
    sub_path, ds = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    gt_out = {a for a, _ in gE}; gt_in = {b for _, b in gE}
    feats = edge_features(tzyx, e)
    bad = bad_transitions(ds)
    t_all = tzyx[:, 0].astype(int)
    n = len(tzyx); outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
    rows = []
    for s, d in e:
        s, d = int(s), int(d)
        f = feats.get((s, d))
        if f is None or f[1] < RESID: continue
        gs, gd = p2g.get(s), p2g.get(d)
        ov = gs is not None and gs in gt_out; iv = gd is not None and gd in gt_in
        if gs is not None and gd is not None and (gs, gd) in gE: label = 1
        elif ov or iv: label = 0
        else: label = -1
        rows.append((ds, s, d, int(t_all[s]), label, int(t_all[s]) in bad, int(outdeg[s]), int(indeg[d]), *f))
    q = zarr_meta(ds)
    return ds, tzyx, rows, q


def zarr_meta(ds):
    import zarr
    a = dict(zarr.open_group(str(ROOT / f"data/train/{ds}.zarr"), mode="r").attrs)
    qq = a.get("image_statistics", {}).get("quantiles", {})
    return float(qq.get("0.001", 0.0)), float(qq.get("0.999", 1.0))


def crop_film(ds, tzyx, rows, out, offset):
    arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T, Z, Y, X = arr.shape
    vol = np.stack([read_frame(arr, t) for t in range(T)], axis=0)

    def grab(t, z, y, x):
        z0, z1 = z - RZ, z + RZ + 1; y0, y1 = y - RXY, y + RXY + 1; x0, x1 = x - RXY, x + RXY + 1
        sub = vol[t, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
        pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
        return np.pad(sub, pad, mode="edge") if any(p != (0, 0) for p in pad) else sub

    for k, r in enumerate(rows):
        s, d, t = r[1], r[2], r[3]
        zs, ys, xs = (int(round(v)) for v in tzyx[s, 1:])
        zd, yd, xd = (int(round(v)) for v in tzyx[d, 1:])
        t1 = min(t + 1, T - 1)
        out[offset + k, 0] = grab(t, zs, ys, xs)
        out[offset + k, 1] = grab(t1, zs, ys, xs)
        out[offset + k, 2] = grab(t, zd, yd, xd)
        out[offset + k, 3] = grab(t1, zd, yd, xd)
    del vol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/c_local/submission_EJ87.csv"))
    ap.add_argument("--out", default=str(ROOT / "work/d92"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stems = sorted(pd.read_csv(args.submission, usecols=["dataset"]).dataset.unique())
    with Pool(args.workers) as pool:
        parts = pool.map(film_rows, [(args.submission, ds) for ds in stems])
    total = sum(len(p[2]) for p in parts)
    labs = np.array([r[4] for p in parts for r in p[2]])
    print(f"{len(parts)} films, {total:,} candidate edges (resid >= {RESID} um): TP {int((labs == 1).sum()):,}, "
          f"FALSE {int((labs == 0).sum()):,}, free {int((labs == -1).sum()):,}", flush=True)
    mm = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.int16, shape=(total, *SHAPE))
    table = []; off = 0
    for ds, tzyx, rows, (q_lo, q_hi) in parts:
        crop_film(ds, tzyx, rows, mm, off)
        for k, r in enumerate(rows):
            table.append((*r, q_lo, q_hi, off + k))
        off += len(rows); print(f"  {ds}: {len(rows)} edges", flush=True)
    mm.flush()
    cols = ["dataset", "src", "dst", "t", "label", "bad", "outdeg_s", "indeg_d",
            "step", "resid", "resid_rel", "margin_s", "margin_d", "dens", "local_mag", "q_lo", "q_hi", "row"]
    pd.DataFrame(table, columns=cols).to_parquet(out / "rows.parquet", index=False)
    print("done ->", out)


if __name__ == "__main__":
    main()
