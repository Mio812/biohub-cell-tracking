#!/usr/bin/env python
"""D18 - how many divisions the metric's frame of slack could actually recover.

The generator requires the exact nodes: the divider matched, and both daughters
matched. The metric does not -- its parent side accepts `{divider, grandparent}`
and each daughter side accepts `{child, *successors(child)}`. That difference was
measured at ~18% of all divisions (detection costs our generator 25.8% while
`D_ceiling`, which uses the slack, loses only 7.9%), and it was called "pure index
arithmetic" and scheduled, twice, without anyone checking that the frame
arithmetic closes.

It may not. A fork placed at the grandparent sits at t-1, its direct children at
t, its grandchildren at t+1; the GT daughters are at t+1, so the *grandchildren*
are what must land on them. That requires both branches of the fork to survive a
frame and arrive in the right lineages -- and when the divider was never detected
there may be nothing at t for them to pass through.

So this counts, rather than assumes. For every division our generator currently
loses to detection, it asks which of the structures the metric would credit are
actually present in our predicted graph:

    A  divider missing, grandparent matched, and the grandparent has two
       distinct forward branches reaching both daughter lineages at t+1
    B  one daughter missing, its grandchild matched and reachable
    C  neither: the nodes the slack would need are not there either

`A + B` is the ceiling on what a relaxed anchor could return, before any question
of ranking. `C` is what stays lost whatever we build.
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
    lost_detect = 0
    rec_grandparent = 0
    rec_grandchild = 0
    unreachable = 0
    total = 0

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
        succ: dict[int, list[int]] = {}
        pred: dict[int, int] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
            pred[int(b)] = int(a)
        src, cnt = np.unique(ge[:, 0], return_counts=True)
        divs = [int(x) for x in src[cnt >= 2]]
        if not divs:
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

        # forward adjacency of the predicted graph
        fwd: dict[int, list[int]] = {}
        for a, b in g.edges:
            fwd.setdefault(int(a), []).append(int(b))

        for d in divs:
            total += 1
            kids = succ[d][:2]
            if len(kids) < 2:
                continue
            par_ok = m[d] >= 0
            kid_ok = [m[k] >= 0 for k in kids]
            if par_ok and all(kid_ok):
                continue                       # not a detection loss
            lost_detect += 1

            if not par_ok:
                # A: is the grandparent matched, and does it have two distinct
                # forward branches whose *grandchildren* can reach the daughters?
                gpar = pred.get(d)
                if gpar is None or m[gpar] < 0:
                    unreachable += 1
                    continue
                u = int(m[gpar])
                reach: set[int] = set()
                for c1 in fwd.get(u, []):
                    reach.add(c1)
                    for c2 in fwd.get(int(c1), []):
                        reach.add(int(c2))
                hits = sum(1 for k in kids if m[k] >= 0 and int(m[k]) in reach)
                if hits >= 2:
                    rec_grandparent += 1
                else:
                    unreachable += 1
                continue

            # B: parent is there but a daughter is not -- is its grandchild?
            ok = True
            for k, good in zip(kids, kid_ok):
                if good:
                    continue
                gc = (succ.get(int(k), [None]) or [None])[0]
                if gc is None or m[gc] < 0:
                    ok = False
            if ok:
                rec_grandchild += 1
            else:
                unreachable += 1

    print(f"{total} GT divisions")
    print(f"  lost to detection by the exact-node rule : {lost_detect}"
          f"  ({lost_detect/max(total,1):.1%})")
    print()
    print(f"  A  recoverable via the grandparent anchor : {rec_grandparent}")
    print(f"  B  recoverable via a grandchild           : {rec_grandchild}")
    print(f"  C  the slack's nodes are missing too      : {unreachable}")
    print()
    ceil = rec_grandparent + rec_grandchild
    print(f"  ceiling on a relaxed anchor: +{ceil} reachable divisions "
          f"({ceil/max(total,1):.1%} of all)")
    print(f"  our generator reaches 57 today; this would make it {57+ceil}")
    print(f"  at today's capture rate of 33%, tp 19 -> {19 + round(0.33*ceil)}")


if __name__ == "__main__":
    main()
