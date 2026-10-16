#!/usr/bin/env python
"""D19 - what a gap-closing step could recover, measured before building one.

The public cluster at 0.941 runs the host model plus a stack we do not have:
a second detection network, bidirectional link fusion, short-track rescue,
ensembling -- and **gap closing** (`GAP_CLOSE_MAX_GAP=2`, `GAP2_RECOVERY`).

Gap closing is the one that attacks our largest measured bucket without touching
the detector. Detection failures dominate our losses (428 against 156 linking
failures in the densest quartile), and a cell missed in a single frame costs
three things at once: the node, the edge into it, and the edge out of it. If the
same cell was detected at t-1 and t+1, a node interpolated at t returns all three.

The metric drops any edge with `dt != 1`, so bridging t-1 to t+1 directly is
worthless -- the node has to be inserted. That is exactly the shape of
`GAP2_RECOVERY`, and it is why this was worth checking rather than assuming.

Counted here, on our own shipped graphs: GT edges we currently miss where the
missing endpoint is a one-frame hole, both of its GT neighbours are matched to
predicted nodes, and those two predicted nodes are close enough that an
interpolated point would sit within the metric's 7 um gate of the true position.

This is a ceiling: it assumes every insertion is placed well enough to match, and
counts no false positives. `edge_jaccard` gains at most `recovered / (tp+fp+fn)`.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v6")
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    gt_edges = 0
    have = 0
    hole1 = 0            # GT nodes we missed whose GT neighbours we did match
    hole1_close = 0      # ... and where the interpolated point lands within gate
    edges_back = 0       # GT edges those insertions would return
    nodes_back = 0

    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_edges == 0:
            continue
        ids, tzyx, edges = read_gt(S[gp.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                      np.int64).reshape(-1, 2)
        if not len(ge):
            continue
        gt_edges += len(ge)

        pos = g.zyx * SCALE_ARR
        gt_um = tzyx[:, 1:] * SCALE_ARR
        m = np.full(len(tzyx), -1, np.int64)
        for tv in np.unique(g.t):
            idx = np.flatnonzero(g.t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = matched(gt_um[gi], pos[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]

        pred_e = {(int(a), int(b)) for a, b in g.edges}
        for a, b in ge:
            if m[a] >= 0 and m[b] >= 0 and (int(m[a]), int(m[b])) in pred_e:
                have += 1

        succ: dict[int, list[int]] = {}
        prev: dict[int, int] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
            prev[int(b)] = int(a)

        for k in range(len(tzyx)):
            if m[k] >= 0:
                continue                        # not a hole
            p = prev.get(k)
            s_ = (succ.get(k, [None]) or [None])[0]
            if p is None or s_ is None:
                continue
            if m[p] < 0 or m[s_] < 0:
                continue                        # neighbours missing too
            hole1 += 1
            mid = 0.5 * (pos[int(m[p])] + pos[int(m[s_])])
            if float(np.linalg.norm(mid - gt_um[k])) <= GATE_UM:
                hole1_close += 1
                nodes_back += 1
                # the two GT edges this hole destroyed
                edges_back += 2

    print(f"{gt_edges} GT edges, {have} currently reproduced "
          f"({have/max(gt_edges,1):.1%})")
    print()
    print(f"  one-frame holes with both GT neighbours matched : {hole1}")
    print(f"  ... where the midpoint lands inside the 7 um gate: {hole1_close}"
          f"  ({hole1_close/max(hole1,1):.0%})")
    print()
    print(f"  nodes an ideal gap-close would insert : {nodes_back}")
    print(f"  GT edges it would return              : {edges_back}"
          f"  = {edges_back/max(gt_edges,1):.2%} of all GT edges")
    print()
    print("  ceiling on edge_jaccard, every insertion perfect and free of")
    print(f"  false positives: about +{edges_back/max(gt_edges,1):.3f}")


if __name__ == "__main__":
    main()
