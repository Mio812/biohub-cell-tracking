#!/usr/bin/env python
"""D27 - the 21 divisions still lost to detection under the host front end: why?

D18 on the v15 graphs: 21 of 151 divisions (13.9%) have a parent or daughter with
no matched node, against ~4 expected from the 0.992 population recall. The
mechanism offered -- a dumbbell parent, two newborn daughters inside the 5 um
pool kernel, one peak serving both -- is a hypothesis with a cheap falsifier.
For each unmatched role node, in this order:

    filtered   a peak at >= 0.99 exists within the gate in the raw cache but
               not in the graph: detected, then removed downstream (span filter
               or frame cap) -- not a detection cause at all
    merged     the nearest >= 0.99 peak within `merge_um` is the one matched to
               a *sibling role* of the same division: one peak for two cells
    weak       a peak exists within the gate at sigmoid >= 0.5 but < 0.99: the
               model saw it and the threshold cut it
    none       nothing within the gate even at 0.5: the logit is flat there

Registered readings:

    mostly merged   the pool kernel is too coarse at division geometry ->
                    local re-detection with a smaller kernel near candidate
                    forks only, nothing global moves
    mostly none     the model is blind there; the kernel is not the cause and
                    this path closes
    mostly weak     a threshold problem local to divisions
    mostly filtered a downstream problem, and the cheapest of the four

Magnitude if all 21 came back: tp 20 -> ~41, divJ 0.067 -> ~0.137, about +0.007
on the score before any cap re-sweep. It runs before that re-sweep because a
recovered bucket changes the reachable set the sweep would tune against.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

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
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v15_t099")
    ap.add_argument("--cache", type=Path, default=ROOT / "work/hostdet_400ep",
                    help="raw host detections at thr 0.5 with scores")
    ap.add_argument("--graph-thr", type=float, default=0.99)
    ap.add_argument("--merge-um", type=float, default=10.0)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    causes: Counter = Counter()
    per_role: Counter = Counter()
    lost_divs = 0
    total = 0
    detail: list[str] = []

    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_edges == 0:
            continue
        ids, tzyx, edges = read_gt(S[gp.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges], np.int64).reshape(-1, 2)
        if not len(ge):
            continue
        succ: dict[int, list[int]] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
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

        cz = np.load(args.cache / f"{gp.stem}.npz")
        c_t, c_um, c_s = cz["t"], cz["zyx"] * SCALE_ARR, cz["score"]

        for d in divs:
            total += 1
            kids = succ[d][:2]
            if len(kids) < 2:
                continue
            roles = [("parent", d), ("daughter", kids[0]), ("daughter", kids[1])]
            if all(m[n] >= 0 for _, n in roles):
                continue
            lost_divs += 1
            for role, n in roles:
                if m[n] >= 0:
                    continue
                t = int(tzyx[n, 0])
                p = gt_um[n]
                # raw cache at this frame
                sel = c_t == t
                cu, cs = c_um[sel], c_s[sel]
                dist = np.linalg.norm(cu - p, axis=1) if len(cu) else np.zeros(0)
                near_hi = dist[(dist <= GATE_UM) & (cs >= args.graph_thr)]
                near_lo = dist[(dist <= GATE_UM) & (cs >= 0.5)]
                # graph nodes at this frame, and which sibling role they serve
                gi_frame = np.flatnonzero(g.t == t)
                sib_nodes = {int(m[k]) for r2, k in roles if k != n and m[k] >= 0
                             and int(tzyx[k, 0]) == t}
                cause = None
                if len(near_hi):
                    # a strong peak exists in the raw cache within the gate; is
                    # it in the graph at all?
                    gd = np.linalg.norm(pos[gi_frame] - p, axis=1) if len(gi_frame) else np.zeros(0)
                    close_graph = gi_frame[gd <= args.merge_um] if len(gi_frame) else np.zeros(0, int)
                    if not len(close_graph):
                        cause = "filtered"
                    elif any(int(x) in sib_nodes for x in close_graph):
                        cause = "merged"
                    else:
                        cause = "taken"      # a strong node is there but the 1-to-1 match gave it elsewhere
                elif len(near_lo):
                    cause = "weak"
                else:
                    cause = "none"
                causes[cause] += 1
                per_role[(role, cause)] += 1
                detail.append(f"{gp.stem} t={t} {role:8s} {cause:8s} "
                              f"near>=0.99:{len(near_hi)} near>=0.5:{len(near_lo)}")

    print(f"{total} GT divisions; {lost_divs} lost to detection under the exact-node rule")
    print(f"unmatched role nodes: {sum(causes.values())}")
    print()
    for c in ("filtered", "merged", "taken", "weak", "none"):
        print(f"  {c:9s} {causes[c]:3d}   parent {per_role[('parent', c)]:2d}  daughter {per_role[('daughter', c)]:2d}")
    print()
    print("  filtered = detected at >=0.99, removed downstream (span filter / frame cap)")
    print("  merged   = the strong node nearby is the one matched to a sibling role")
    print("  taken    = a strong node is nearby but the assignment gave it to another cell")
    print("  weak     = a peak exists at 0.5 <= score < 0.99 only")
    print("  none     = no peak within 7 um even at 0.5")
    print()
    for line in detail:
        print("   ", line)


if __name__ == "__main__":
    main()
