#!/usr/bin/env python
"""D38 - are the cells we miss a *kind* of cell, and if so which kind?

The redirection this prices: of the 19,635 GT edges with at least one endpoint
unmatched, 12,598 -- **64.2%** -- have *both* endpoints unmatched. If misses
were independent per node at rate q ~ 0.12, that share would be q/(2-q) ~ 6%.
Ten times over. We are not missing cells in some frames; we are missing some
cells in every frame, and every temporal repair (gap closing, gap-2, short-track
rescue, multi-frame fusion) is structurally unable to touch those, because there
is nothing at t-1 or t+1 to interpolate from.

Two measurements, in order:

1. **Track-level match rate.** For every GT lineage segment, the fraction of its
   nodes that matched a predicted node. The cell-level hypothesis predicts a
   bimodal distribution -- tracks near 0 and tracks near 1 -- against a
   binomial-shaped unimodal one if misses were per-frame accidents.

2. **A within-frame paired profile.** For GT nodes in the same frame, matched
   against never-matched, on physical covariates a detector parameter can
   actually act on: local GT crowding, intensity at the node, z position,
   distance to the volume boundary, and the nearest predicted node.

   Pairing *inside the frame* is what makes this different from the three
   hypotheses that died in the earlier round (4-D scale space, local contrast,
   adaptive NMS): those were read off density-saturated statistics pooled over
   frames. Here the comparison group shares the frame, so frame-level density
   and brightness drift cancel.

Nothing here uses a trained model. The DoG has no training set, so these 199
samples are honest out-of-sample data for it -- unlike every measurement made
of the host checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402

GATE_UM = 7.0


def match(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v6")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    track_rate: list[tuple[int, float]] = []
    rows: list[tuple] = []          # (matched, crowd, inten_q, z_norm, edge_um, nearest_pred)

    graphs = sorted(args.graphs.glob("*.npz"))
    if args.limit:
        graphs = graphs[:args.limit]

    for n, gp in enumerate(graphs, 1):
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_nodes == 0:
            continue
        ids, tzyx, edges = read_gt(S[gp.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = [(order[int(a)], order[int(b)]) for a, b in edges]

        pos = g.zyx * SCALE_ARR
        gt_um = tzyx[:, 1:] * SCALE_ARR
        m = np.full(len(tzyx), -1, np.int64)
        for tv in np.unique(g.t):
            idx = np.flatnonzero(g.t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = match(gt_um[gi], pos[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]

        # 1. track-level match rate over GT lineage segments
        parent = np.arange(len(tzyx))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in ge:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        comp: dict[int, list[int]] = {}
        for k in range(len(tzyx)):
            comp.setdefault(find(k), []).append(k)
        for members in comp.values():
            if len(members) >= 3:
                track_rate.append((len(members),
                                   float(np.mean([m[k] >= 0 for k in members]))))

        # 2. within-frame paired profile on a spread of frames
        arr = open_volume(S[gp.stem].zarr_path)
        shape_um = np.asarray(arr.shape[1:], dtype=float) * SCALE_ARR
        ts = np.unique(np.linspace(0, arr.shape[0] - 1, args.frames).astype(int))
        for tv in ts:
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) < 4:
                continue
            vol = read_frame(arr, int(tv))
            flat = vol[::2, ::4, ::4].ravel()
            lo, hi = np.percentile(flat, [50, 99.5])
            P = gt_um[gi]
            crowd = cKDTree(P).query(P, k=2)[0][:, 1] if len(P) > 1 else np.full(len(P), np.nan)
            idx = np.flatnonzero(g.t == tv)
            npred = (cKDTree(pos[idx]).query(P, k=1)[0] if len(idx)
                     else np.full(len(P), np.nan))
            vox = np.rint(tzyx[gi, 1:]).astype(int)
            vox = np.clip(vox, 0, np.asarray(vol.shape) - 1)
            inten = vol[vox[:, 0], vox[:, 1], vox[:, 2]].astype(float)
            iq = (inten - lo) / max(hi - lo, 1e-6)
            zn = tzyx[gi, 1] / max(arr.shape[1] - 1, 1)
            edge_um = np.min(np.minimum(P, shape_um - P), axis=1)
            for k, gk in enumerate(gi):
                rows.append((int(m[gk] >= 0), crowd[k], iq[k], zn[k], edge_um[k], npred[k]))
        if n % 25 == 0:
            print(f"  {n}/{len(graphs)}", flush=True)

    tr = np.array([r for _, r in track_rate])
    print()
    print(f"1. track-level match rate over {len(tr)} GT lineage segments (>=3 nodes)")
    hist, _ = np.histogram(tr, bins=[0, .001, .2, .4, .6, .8, .999, 1.001])
    labels = ["exactly 0", "0-20%", "20-40%", "40-60%", "60-80%", "80-<100%", "exactly 100%"]
    for lab, h in zip(labels, hist):
        print(f"   {lab:>12}  {h:>6}  {h/max(len(tr),1):>7.1%}")
    print(f"   mean {tr.mean():.3f}   a binomial at that mean would put "
          f"{'~0' if tr.mean() > .5 else ''} mass at the extremes")

    A = np.array(rows, dtype=float)
    print()
    print(f"2. within-frame profile, {len(A)} GT nodes "
          f"({int(A[:,0].sum())} matched / {int((1-A[:,0]).sum())} missed)")
    names = ["nearest GT neighbour (um)", "intensity quantile", "z (normalised)",
             "distance to volume edge (um)", "nearest predicted node (um)"]
    print(f"   {'covariate':30s}{'matched':>10}{'missed':>10}{'delta':>10}")
    for j, nm in enumerate(names, start=1):
        a = A[A[:, 0] == 1, j]; b = A[A[:, 0] == 0, j]
        a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
        if not len(a) or not len(b):
            continue
        print(f"   {nm:30s}{np.median(a):>10.2f}{np.median(b):>10.2f}"
              f"{np.median(b)-np.median(a):>+10.2f}")


if __name__ == "__main__":
    main()
