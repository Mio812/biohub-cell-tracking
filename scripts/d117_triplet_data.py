#!/usr/bin/env python
"""D117 part 1: triplet crops for a "which node is s's continuation?" comparison model.

D116: the fixable mislinks attach s to another real cell's track while the true target (a free node, usually
the only one within 8 um) sits a jump away; telling them apart is an appearance COMPARISON. Training triplets
come from the bed's GT: for every GT edge ga -> gb whose endpoints are matched to predicted nodes s, dt at an
artefact-free transition, the distractor dx is the nearest OTHER predicted node at t+1 within 8 um of s.
The true target and the distractor are put in slots A/B in random order; label = 1 when A is the true one.

Evaluation set: D116's candidates (stack edge s -> d, free node d2 within 8 um), with A = d, B = d2 and
label = 1 when d is the GT target (keep), 0 when d2 is (retarget), -1 when neither (unlabelled).

Crop per row: frames t and t+1 at s, A and B, z +-4, y/x +-20 -> (6, 9, 41, 41), plus the scalars
dist(s, A), dist(s, B). Rows keep the dataset so training can be out-of-fold by film.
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

RZ, RXY = 4, 20
SHAPE = (6, 2 * RZ + 1, 2 * RXY + 1, 2 * RXY + 1)
GATE = 8.0
TRAIN_PER_FILM = int(os.environ.get("D117_TRAIN_PER_FILM", 300))


def film_rows(args):
    ds, seed = args
    rng = np.random.default_rng(seed)
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    bad = bad_transitions(ds); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    n = len(tzyx)
    pred = {int(d): int(s) for s, d in e}
    outdeg = np.bincount(e[:, 0], minlength=n)
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {t: (np.array(v), cKDTree(pos[np.array(v)])) for t, v in by_t.items() if len(v)}
    rows = []
    # training triplets from GT edges
    gt_pairs = []
    for ga, gb in gE:
        s, dt = g2p.get(ga), g2p.get(gb)
        if s is None or dt is None: continue
        t = int(t_all[s])
        if t in bad or int(t_all[dt]) != t + 1: continue
        ids_, tree = trees.get(t + 1, (None, None))
        if tree is None: continue
        near = [int(ids_[j]) for j in tree.query_ball_point(pos[s], GATE) if int(ids_[j]) != dt]
        if not near: continue
        dx = min(near, key=lambda i: float(np.linalg.norm(pos[i] - pos[s])))
        gt_pairs.append((s, dt, dx))
    if len(gt_pairs) > TRAIN_PER_FILM:
        gt_pairs = [gt_pairs[i] for i in rng.choice(len(gt_pairs), TRAIN_PER_FILM, replace=False)]
    for s, dt, dx in gt_pairs:
        if rng.random() < 0.5: a, b, lab = dt, dx, 1
        else: a, b, lab = dx, dt, 0
        rows.append(("train", ds, s, a, b, int(t_all[s]), lab))
    # evaluation candidates (D116): stack edge s -> d with the nearest free node d2 within 8 um
    ftrees = {}
    for s, d in e:
        s, d = int(s), int(d); t = int(t_all[s])
        if t in bad or outdeg[s] != 1: continue
        if t + 1 not in ftrees:
            fr = np.array([i for i in by_t.get(t + 1, []) if i not in pred])
            ftrees[t + 1] = (fr, cKDTree(pos[fr]) if len(fr) else None)
        fr, tree = ftrees[t + 1]
        if tree is None: continue
        dd, jj = tree.query(pos[s], k=1)
        if dd > GATE: continue
        d2 = int(fr[jj])
        gs, gd, g2 = p2g.get(s), p2g.get(d), p2g.get(d2)
        if gs is not None and gd is not None and (gs, gd) in gE: lab = 1
        elif gs is not None and g2 is not None and (gs, g2) in gE: lab = 0
        else: lab = -1
        rows.append(("eval", ds, s, d, d2, t, lab))
    import zarr
    a = dict(zarr.open_group(str(ROOT / f"data/train/{ds}.zarr"), mode="r").attrs)
    q = a.get("image_statistics", {}).get("quantiles", {})
    return ds, tzyx, rows, (float(q.get("0.001", 0.0)), float(q.get("0.999", 1.0)))


def crop_film(ds, tzyx, rows, out, offset):
    arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T, Z, Y, X = arr.shape
    vol = np.stack([read_frame(arr, t) for t in range(T)], axis=0)
    pos = tzyx[:, 1:] * SCALE_ARR

    def grab(t, node):
        z, y, x = (int(round(v)) for v in tzyx[node, 1:])
        z0, z1 = z - RZ, z + RZ + 1; y0, y1 = y - RXY, y + RXY + 1; x0, x1 = x - RXY, x + RXY + 1
        s = vol[t, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
        pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
        return np.pad(s, pad, mode="edge") if any(p != (0, 0) for p in pad) else s

    dists = []
    for k, (_, _, s, a, b, t, _) in enumerate(rows):
        t1 = min(t + 1, T - 1)
        for ch, node in enumerate((s, a, b)):
            out[offset + k, 2 * ch] = grab(t, node)
            out[offset + k, 2 * ch + 1] = grab(t1, node)
        dists.append((float(np.linalg.norm(pos[a] - pos[s])), float(np.linalg.norm(pos[b] - pos[s]))))
    del vol
    return dists


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "work/d117"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(args.workers) as pool:
        parts = pool.map(film_rows, [(ds, i) for i, ds in enumerate(films)])
    total = sum(len(p[2]) for p in parts)
    allr = [r for p in parts for r in p[2]]
    ntr = sum(1 for r in allr if r[0] == "train"); nev = total - ntr
    print(f"{len(parts)} films, {total:,} rows: train triplets {ntr:,}; eval candidates {nev:,} "
          f"(keep {sum(1 for r in allr if r[0] == 'eval' and r[6] == 1)}, retarget {sum(1 for r in allr if r[0] == 'eval' and r[6] == 0)}, "
          f"unlabelled {sum(1 for r in allr if r[0] == 'eval' and r[6] == -1):,})", flush=True)
    mm = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.int16, shape=(total, *SHAPE))
    table = []; off = 0
    for ds, tzyx, rows, (q_lo, q_hi) in parts:
        dists = crop_film(ds, tzyx, rows, mm, off)
        for k, r in enumerate(rows):
            table.append((*r, dists[k][0], dists[k][1], q_lo, q_hi, off + k))
        off += len(rows); print(f"  {ds}: {len(rows)} rows", flush=True)
    mm.flush()
    pd.DataFrame(table, columns=["split", "dataset", "s", "a", "b", "t", "label", "dist_a", "dist_b", "q_lo", "q_hi", "row"]).to_parquet(out / "rows.parquet", index=False)
    print("done ->", out)


if __name__ == "__main__":
    main()
