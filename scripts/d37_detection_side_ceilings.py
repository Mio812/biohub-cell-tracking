#!/usr/bin/env python
"""D37 - pricing the public stack's mechanisms against OUR residual, not theirs.

D36: of our 23,387 missing GT edges, 84.0% are detection loss (12,598 with
neither endpoint matched, 7,037 with one) and 16.0% is everything about
assignment. So a mechanism is worth ranking by which bucket it drains, and
three of theirs drain the big one without any external model. Their ceilings,
measured here rather than assumed:

    gap-1   a GT node missed for exactly one frame with both flanking GT
            neighbours matched -- `close_single_frame_gaps`, already built here
    gap-2   the same for a two-frame absence -- their `recover_strict_gap2`,
            which we do not have and never priced
    near    a GT node with no match at all, whose nearest predicted node sits
            just outside the 7 um gate. These are localisation misses, not
            detection misses, and are what a trajectory smoother
            (`linefit_smooth_output_graph`) or sub-voxel centring converts

Each is reported as the GT edges it would return if every insertion landed
perfectly, which is the same ceiling convention D19 used: an upper bound with
no false positives counted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, list_samples, read_gt  # noqa: E402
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
    ap.add_argument("--near-max", type=float, default=12.0)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    G = 0
    gap1 = gap1_edges = 0
    gap2 = gap2_edges = 0
    near = 0
    near_edges = 0
    near_d: list[float] = []
    unmatched = 0

    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_nodes == 0:
            continue
        ids, tzyx, edges = read_gt(S[gp.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = [(order[int(a)], order[int(b)]) for a, b in edges]
        if not ge:
            continue
        succ: dict[int, list[int]] = {}
        prev: dict[int, int] = {}
        for a, b in ge:
            succ.setdefault(a, []).append(b)
            prev[b] = a
        G += sum(1 for a, b in ge if int(tzyx[b, 0]) == int(tzyx[a, 0]) + 1)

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

        by_t = {int(tv): np.flatnonzero(g.t == tv) for tv in np.unique(g.t)}
        deg = {k: len(v) for k, v in succ.items()}

        for k in range(len(tzyx)):
            if m[k] >= 0:
                continue
            unmatched += 1
            tv = int(tzyx[k, 0])
            # localisation near-miss: a predicted node just outside the gate
            idx = by_t.get(tv)
            if idx is not None and len(idx):
                d = float(np.min(np.linalg.norm(pos[idx] - gt_um[k], axis=1)))
                if GATE_UM < d <= args.near_max:
                    near += 1
                    near_d.append(d)
                    # edges this node would return: its in-edge and out-edges
                    # whose other end is matched
                    p = prev.get(k)
                    e = 0
                    if p is not None and m[p] >= 0:
                        e += 1
                    for c in succ.get(k, []):
                        if m[c] >= 0:
                            e += 1
                    near_edges += e

            # gap-1: single-frame absence, both flanking GT neighbours matched
            p = prev.get(k)
            cs = succ.get(k, [])
            if p is not None and m[p] >= 0 and len(cs) == 1 and m[cs[0]] >= 0 \
                    and deg.get(p, 0) == 1:
                gap1 += 1
                gap1_edges += 2
                continue
            # gap-2: k and its single child both unmatched, flanked by matched
            if p is not None and m[p] >= 0 and len(cs) == 1 and m[cs[0]] < 0:
                c1 = cs[0]
                cs2 = succ.get(c1, [])
                if len(cs2) == 1 and m[cs2[0]] >= 0:
                    gap2 += 1
                    gap2_edges += 3

    print(f"{G} GT edges with dt = 1;  {unmatched} unmatched GT nodes")
    print()
    print(f"{'mechanism':34s}{'nodes':>8}{'GT edges back':>15}{'ceiling on edgeJ':>19}")
    for name, n, e in (("gap-1 (built, pinned off)", gap1, gap1_edges),
                       ("gap-2 (theirs, not built)", gap2, gap2_edges),
                       ("localisation near-miss", near, near_edges)):
        print(f"  {name:32s}{n:>8}{e:>15}{e / max(G, 1):>18.3%}")
    if near_d:
        q = np.percentile(near_d, [25, 50, 75])
        print(f"\n  near-miss distance to the nearest predicted node: "
              f"p25 {q[0]:.1f}  median {q[1]:.1f}  p75 {q[2]:.1f} um  (gate 7.0)")
    print()
    print("ceilings assume every insertion lands and none is spurious -- an upper bound.")


if __name__ == "__main__":
    main()
