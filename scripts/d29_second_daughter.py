#!/usr/bin/env python
"""D29 - why the fork generator reaches 23 divisions when detection permits 146.

On the v15 graphs every role of a detectable division is matched, yet the
shipped module emits 20 true forks and the orphan-pool generator tops out at 23
even at cap 10. D6 cannot say why. For each division whose three roles are all
matched, this reads the graph the fork module actually sees and classifies the
*second* daughter -- the one the parent's 1-to-1 link did not take:

    tp              the fork to her already exists
    orphan/outranked  she is an orphan inside both gates; a candidate existed
                      and the cap or the ranking dropped her
    orphan/slot-taken the parent already carries a fork to someone else
                      (one fork per parent), so she could not be added
    orphan/outside    orphan, but outside the parent or sister gate
    stolen/swappable  linked from another node C, and C has an orphan
                      alternative inside its link gate -- a fork-aware swap
                      (C -> C', parent -> her) would free her
    stolen/no-alt     linked from another node C with no orphan alternative
    parent-mislinked  the parent's own link goes to neither daughter

Registered readings, before the numbers:

    stolen/swappable is the largest bucket and >= 30   -> build the swap pool
    orphan/outranked is the largest                     -> the ranker, not the pool;
                                                           cap/lambda re-enters
    parent-mislinked is the largest                     -> the linker at division
                                                           geometry (motion/gate)
    orphan/slot-taken large                             -> the ranker's false forks
                                                           block true ones: precision

Sizes: every division counted here is one the detector already permits, so the
sum of the non-tp buckets is the whole reachable gap (146 - 23 on D6's count).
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
PARENT_GATE = 12.0
SISTER_GATE = 16.0
LINK_RATIO = 0.70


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
    ap.add_argument("--no-sister-gate", action="store_true",
                    help="the shipping module has use_sister=False, so 'in the gates' "
                         "means the parent gate only")
    args = ap.parse_args()
    sister_gate = float("inf") if args.no_sister_gate else SISTER_GATE

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    buckets: Counter = Counter()
    total = detectable = 0
    stolen_dist: list[float] = []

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
        divs = [(int(p), kids[:2]) for p, kids in succ.items() if len(kids) >= 2]
        if not divs:
            continue

        pos = g.zyx * SCALE_ARR
        t = g.t
        gt_um = tzyx[:, 1:] * SCALE_ARR
        m = np.full(len(tzyx), -1, np.int64)
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = matched(gt_um[gi], pos[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]

        out_edges: dict[int, list[int]] = {}
        in_from: dict[int, int] = {}
        for a, b in g.edges:
            out_edges.setdefault(int(a), []).append(int(b))
            in_from[int(b)] = int(a)
        indeg = np.zeros(g.num_nodes, np.int64)
        np.add.at(indeg, g.edges[:, 1], 1)

        # per-frame link gate as the linker derives it, and per-frame trees
        gate_at: dict[int, float] = {}
        tree_at: dict[int, tuple[cKDTree, np.ndarray]] = {}
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            if len(idx) > 3:
                dd, _ = cKDTree(pos[idx]).query(pos[idx], k=2)
                gate_at[int(tv)] = float(np.clip(LINK_RATIO * np.median(dd[:, 1]), 4.0, 14.0))
            else:
                gate_at[int(tv)] = 8.0
            tree_at[int(tv)] = (cKDTree(pos[idx]), idx)

        for p, kids in divs:
            total += 1
            if m[p] < 0 or any(m[k] < 0 for k in kids):
                continue
            detectable += 1
            P = int(m[p]); D = [int(m[k]) for k in kids]
            linked = [d for d in D if d in out_edges.get(P, [])]
            if not linked:
                buckets["parent-mislinked"] += 1
                continue
            if len(linked) == 2:
                buckets["tp"] += 1
                continue
            dl = linked[0]
            d2 = D[0] if D[1] == dl else D[1]
            if indeg[d2] == 0:
                du = float(np.linalg.norm(pos[d2] - pos[P]))
                dv = float(np.linalg.norm(pos[d2] - pos[dl]))
                if du > PARENT_GATE or dv > sister_gate:
                    buckets["orphan/outside"] += 1
                elif len(out_edges.get(P, [])) >= 2:
                    buckets["orphan/slot-taken"] += 1
                else:
                    buckets["orphan/outranked"] += 1
                continue
            C = in_from[d2]
            if C == P:
                buckets["tp"] += 1        # both linked from P (should have been caught above)
                continue
            # does C have an orphan alternative inside its link gate at frame t(d2)?
            tv = int(t[d2])
            tree, idx = tree_at[tv]
            near = tree.query_ball_point(pos[C], gate_at[int(t[C])])
            alt = [int(idx[j]) for j in near if int(idx[j]) != d2 and indeg[int(idx[j])] == 0]
            stolen_dist.append(float(np.linalg.norm(pos[d2] - pos[C])))
            buckets["stolen/swappable" if alt else "stolen/no-alt"] += 1

    print(f"{total} GT divisions; {detectable} with all three roles matched on these graphs")
    print()
    order_ = ["tp", "stolen/swappable", "stolen/no-alt", "orphan/outranked",
              "orphan/slot-taken", "orphan/outside", "parent-mislinked"]
    for k in order_:
        print(f"  {k:20s} {buckets[k]:4d}   {buckets[k]/max(detectable,1):6.1%}")
    gap = detectable - buckets["tp"]
    print(f"\n  reachable gap (detectable - tp): {gap}")
    if stolen_dist:
        print(f"  stolen daughters: distance to the thief median {np.median(stolen_dist):.1f} um")
    print()
    print("registered: stolen/swappable largest & >=30 -> swap pool; orphan/outranked largest -> ranker;")
    print("            parent-mislinked largest -> linker at division geometry; slot-taken large -> precision")


if __name__ == "__main__":
    main()
