#!/usr/bin/env python
"""D36 - where the 21,725 missing GT edges actually are.

The ledger is on disk, not inferred: G = 128,883 GT edges; v13 (DoG shipping)
has tp 107,158 / fp 7,947 / fn 21,725, J = 0.7831. FP barely moves between
configurations (7,758 / 7,947 / 7,720 across v6 / v13 / v15), so the residual is
the 21,725, and the question is what kind of thing each missing edge is.

Buckets, exact, over every GT edge with dt = 1 (the metric drops the rest):

    detect-both     neither endpoint matched a predicted node
    detect-one      exactly one endpoint matched
    gate            both matched, but the target lies outside the link gate the
                    linker derives for that frame -- a gate problem
    missing         both matched, inside the gate, and the source ended up
                    linked to NOTHING -- an edge we declined to make
    wrong           both matched, inside the gate, and the source was linked to
                    a DIFFERENT target -- an edge we made incorrectly

The last two are the split that chooses the mechanism family, because the
metric prices them differently: repairing a `wrong` edge moves tp up and fp
down with the prediction count fixed, while adding a `missing` edge moves tp up
and the count up. `fp = 7,947` in total is a hard ceiling on how many of the
21,725 can possibly be `wrong`.

Also split by near-tie, on the same definition D35 used: a source whose second
nearest target is within 1.5x its nearest. That subset carried the whole of the
learned edge model's advantage, and it is where a better cost can act at all.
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
LINK_RATIO, LINK_LO, LINK_HI = 0.70, 4.0, 14.0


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
    ap.add_argument("--hard-ratio", type=float, default=1.5)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    b: Counter = Counter()
    bh: Counter = Counter()          # the near-tie subset
    gap_dist: list[float] = []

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

        pos = g.zyx * SCALE_ARR
        t = g.t
        gt_um = tzyx[:, 1:] * SCALE_ARR
        m = np.full(len(tzyx), -1, np.int64)
        by_t: dict[int, np.ndarray] = {}
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            by_t[int(tv)] = idx
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = match(gt_um[gi], pos[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]

        out_edges: dict[int, list[int]] = {}
        for a, bb in g.edges:
            out_edges.setdefault(int(a), []).append(int(bb))
        pred = {(int(a), int(bb)) for a, bb in g.edges}

        gate_at: dict[int, float] = {}
        tie_at: dict[int, np.ndarray] = {}
        for tv, idx in by_t.items():
            nxt = by_t.get(tv + 1)
            if len(idx) > 3:
                dd, _ = cKDTree(pos[idx]).query(pos[idx], k=2)
                gate_at[tv] = float(np.clip(LINK_RATIO * float(np.median(dd[:, 1])),
                                            LINK_LO, LINK_HI))
            else:
                gate_at[tv] = 8.0
            if nxt is not None and len(nxt) > 1:
                dn, _ = cKDTree(pos[nxt]).query(pos[idx], k=2)
                tie_at[tv] = dn[:, 1] < args.hard_ratio * np.maximum(dn[:, 0], 1e-6)

        for ga, gb in ge:
            if int(tzyx[gb, 0]) != int(tzyx[ga, 0]) + 1:
                continue                      # the metric drops dt != 1
            ma, mb = int(m[ga]), int(m[gb])
            tv = int(tzyx[ga, 0])
            tie = None
            if ma >= 0 and tv in tie_at:
                loc = np.flatnonzero(by_t[tv] == ma)
                tie = bool(tie_at[tv][loc[0]]) if len(loc) else False

            def rec(k: str) -> None:
                b[k] += 1
                if tie:
                    bh[k] += 1

            if ma < 0 and mb < 0:
                rec("detect-both"); continue
            if ma < 0 or mb < 0:
                rec("detect-one"); continue
            if (ma, mb) in pred:
                rec("tp"); continue
            d = float(np.linalg.norm(pos[ma] - pos[mb]))
            if d > gate_at.get(tv, 8.0):
                rec("gate"); gap_dist.append(d); continue
            rec("wrong" if out_edges.get(ma) else "missing")

    tot = sum(b.values())
    resid = tot - b["tp"]
    print(f"{tot} GT edges with dt = 1;  tp {b['tp']}  residual {resid}")
    print()
    print(f"{'bucket':14s}{'edges':>9}{'of residual':>13}{'near-tie':>11}")
    for k in ("detect-both", "detect-one", "gate", "missing", "wrong"):
        print(f"  {k:12s}{b[k]:>9}{b[k]/max(resid,1):>12.1%}{bh[k]:>11}")
    print()
    det = b["detect-both"] + b["detect-one"]
    asg = b["gate"] + b["missing"] + b["wrong"]
    print(f"  detection  {det:>7}  ({det/max(resid,1):.1%} of residual)")
    print(f"  assignment {asg:>7}  ({asg/max(resid,1):.1%})   of which "
          f"{b['missing']} missing / {b['wrong']} wrong / {b['gate']} out of gate")
    if gap_dist:
        q = np.percentile(gap_dist, [50, 90])
        print(f"  out-of-gate GT displacement: median {q[0]:.1f} um, p90 {q[1]:.1f}")
    print()
    print("missing -> mechanisms that MAKE edges (gap closing, fusion, wider gate, less filtering)")
    print("wrong   -> mechanisms that RE-JUDGE ties (cost, ILP structure); capped by total fp")


if __name__ == "__main__":
    main()
