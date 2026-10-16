#!/usr/bin/env python
"""D20 - does the gap-closing implementation fill the holes the ceiling counted?

D19 measured the opportunity: 1,349 single-frame holes where a labelled cell was
missed and both of its ground-truth neighbours were matched, 1,188 of them with a
midpoint inside the 7 um gate. That is the ceiling, and it is counted **only over
labelled cells** -- 0.6% of the population.

The implementation cannot see labels. It joins a track end to a track start two
frames apart, so its opportunity set is every detection, and it will insert far
more than 1,188 nodes. That is correct behaviour, not over-firing: the extra
insertions sit on real but unlabelled cells, invisible to the metric except
through the node count.

So the total is the wrong denominator. The number that decides whether the
mechanism works is **coverage**: of the 1,188 holes the ceiling was computed
from, how many does the implementation actually fill, and how close does it put
them? Anything far below 1.0 means the gain will come in under the registered
+0.008 for an implementation reason rather than a mechanism one -- and reading it
as a verdict on gap closing would be the mistake.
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
from biohub.postprocess import close_one_frame_gaps  # noqa: E402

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
    ap.add_argument("--ratio", type=float, default=0.90)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    holes = 0
    filled = 0
    inserted_total = 0
    nodes_before = 0

    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_edges == 0:
            continue
        nodes_before += g.num_nodes
        ids, tzyx, edges = read_gt(S[gp.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                      np.int64).reshape(-1, 2)
        if not len(ge):
            continue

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

        succ: dict[int, list[int]] = {}
        prev: dict[int, int] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
            prev[int(b)] = int(a)

        # the ceiling's own hole set, recomputed identically to D19
        hole_pos: list[np.ndarray] = []
        for k in range(len(tzyx)):
            if m[k] >= 0:
                continue
            p = prev.get(k)
            s_ = (succ.get(k, [None]) or [None])[0]
            if p is None or s_ is None or m[p] < 0 or m[s_] < 0:
                continue
            mid = 0.5 * (pos[int(m[p])] + pos[int(m[s_])])
            if float(np.linalg.norm(mid - gt_um[k])) <= GATE_UM:
                hole_pos.append(gt_um[k])
        holes += len(hole_pos)

        g2, n = close_one_frame_gaps(g, spacing_ratio=args.ratio)
        inserted_total += n
        if not hole_pos or n == 0:
            continue
        new_um = g2.zyx[g.num_nodes:] * SCALE_ARR
        H = np.asarray(hole_pos)
        d = np.linalg.norm(H[:, None, :] - new_um[None, :, :], axis=2)
        filled += int((d.min(axis=1) <= GATE_UM).sum())

    print(f"holes the ceiling was computed from : {holes}")
    print(f"of those, an insertion lands in gate : {filled}"
          f"   coverage {filled/max(holes,1):.2f}")
    print()
    print(f"total insertions                     : {inserted_total}")
    print(f"nodes before                         : {nodes_before}")
    print(f"node count grows by                  : {inserted_total/max(nodes_before,1):.2%}")
    print()
    print("coverage near 1.0 -> the mechanism gets its chance; read the score.")
    print("coverage far below -> the implementation is the limit, not gap closing.")


if __name__ == "__main__":
    main()
