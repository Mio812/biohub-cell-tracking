#!/usr/bin/env python
"""D30 - who steals the second daughter?

D29: 48 of 130 detectable divisions have their second daughter linked from a
node C at t-1 that is not the matched parent, and C has no orphan alternative.
The thief sits a median 3.0 um from the daughter. The hypothesis this tests is
that C is a *second coarse peak on the dividing parent itself* -- an anaphase
nucleus longer than the 5 um pool kernel, resolved as two nodes that each take
one daughter -- rather than a neighbouring cell.

For each stolen case: distance C to the matched parent P; whether C is matched
to any GT node at all (a duplicate of the parent is matched to nothing);
whether C has its own predecessor at t-2 (a duplicate appears from nowhere; a
real cell has a track behind it).

Registered: >= 30 of 48 with C unmatched and within 5 um of P -> build the t-1
merge-and-fork. Fewer -> heterogeneous; the ranker is the lever.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, list_samples, read_gt  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402

GATE_UM = 7.0
DUP_UM = 5.0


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
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    kinds: Counter = Counter()
    d_cp: list[float] = []
    rows: list[str] = []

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
        node_matched = np.zeros(g.num_nodes, bool)
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = matched(gt_um[gi], pos[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]
                node_matched[idx[mm[ok]]] = True

        out_edges: dict[int, list[int]] = {}
        in_from: dict[int, int] = {}
        for a, b in g.edges:
            out_edges.setdefault(int(a), []).append(int(b))
            in_from[int(b)] = int(a)

        for p, kids in divs:
            if m[p] < 0 or any(m[k] < 0 for k in kids):
                continue
            P = int(m[p]); D = [int(m[k]) for k in kids]
            linked = [d for d in D if d in out_edges.get(P, [])]
            if len(linked) != 1:
                continue
            d2 = D[0] if D[1] == linked[0] else D[1]
            if d2 not in in_from or in_from[d2] == P:
                continue
            C = in_from[d2]
            dist_cp = float(np.linalg.norm(pos[C] - pos[P]))
            d_cp.append(dist_cp)
            has_pred = C in in_from
            is_dup = (not node_matched[C]) and dist_cp <= DUP_UM
            kind = ("parent-duplicate" if is_dup else
                    "unmatched, farther" if not node_matched[C] else
                    "a real neighbour")
            kinds[kind] += 1
            rows.append(f"{gp.stem} t={int(t[P])}  |C-P| {dist_cp:5.1f} um  C matched:{node_matched[C]!s:5}"
                        f"  C has predecessor:{has_pred!s:5}  -> {kind}")

    print(f"{len(d_cp)} stolen cases")
    for k in ("parent-duplicate", "unmatched, farther", "a real neighbour"):
        print(f"  {k:20s} {kinds[k]:3d}")
    if d_cp:
        a = np.asarray(d_cp)
        print(f"  |C - P|: median {np.median(a):.1f} um, p25 {np.percentile(a,25):.1f}, p75 {np.percentile(a,75):.1f}, max {a.max():.1f}")
    print()
    print("registered: >= 30 parent-duplicate -> build the t-1 merge-and-fork; fewer -> the ranker is the lever")
    print()
    for r in rows:
        print("   ", r)


if __name__ == "__main__":
    main()
