#!/usr/bin/env python
"""D39 - gap-k in count mode: price the node penalty before any scoring run.

The ceiling is counted only over labelled tracks -- the part the scorer can see
-- while every inserted node lands in ``N_pred`` and is charged on *all* tracks.
That asymmetry is the whole risk of gap-k, and it needs no scoring run to read:

    1  inserted nodes, per L and total
    2  N/N_true after insertion, against 0.948 today
    3  the fraction of tail nodes that match a GT node

The third decides whether a false join costs anything on the edge term. The
interpolated node of a false join is essentially never matched, so the edge
``A -> M1`` is only *visible* to the metric when ``A`` itself is matched; if
that fraction is small, the whole cost of over-joining collapses onto the
node-count scalar and this count run is the complete risk assessment.

Also reported: candidates per tail at each L. The gate grows as dt^0.85 and
passes the inter-cell spacing near L=2, but the candidate pool is *track ends*,
not nodes, and ends are far rarer -- so whether the pool actually becomes
ambiguous is a measurement, not an inference from the gate width.

The node-count term is worth reading exactly: adjJ = J * (1 - 0.1 * ratio) with
ratio = (N_pred - N_true)/N_true. At 0.948 we collect a +0.0052 factor -- v13's
`adj_edge_jaccard` 0.7854 sits above its `edge_jaccard` 0.7831 for that reason
-- and gap-k spends it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, estimated_n_nodes, list_samples, read_gt  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402
from biohub.postprocess import close_one_frame_gaps  # noqa: E402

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
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 3, 4])
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    graphs, ntrue = {}, 0.0
    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        graphs[gp.stem] = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        ntrue += estimated_n_nodes(S[gp.stem].geff_path)
    base_nodes = sum(g.num_nodes for g in graphs.values())
    print(f"{len(graphs)} graphs   base nodes {base_nodes}   N_true {ntrue:.0f}   "
          f"N/N_true {base_nodes/ntrue:.4f}")

    # 3. how often is a tail node matched to a GT node?
    tail_tot = tail_hit = 0
    for name, g in graphs.items():
        if g.num_edges == 0:
            continue
        outdeg = np.zeros(g.num_nodes, np.int64)
        np.add.at(outdeg, g.edges[:, 0], 1)
        tails = np.flatnonzero(outdeg == 0)
        if not len(tails):
            continue
        ids, tzyx, _ = read_gt(S[name].geff_path)
        pos = g.zyx * SCALE_ARR
        gt_um = tzyx[:, 1:] * SCALE_ARR
        matched = np.zeros(g.num_nodes, bool)
        for tv in np.unique(g.t):
            idx = np.flatnonzero(g.t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = match(gt_um[gi], pos[idx])
                matched[idx[mm[mm >= 0]]] = True
        tail_tot += len(tails)
        tail_hit += int(matched[tails].sum())
    print(f"tail nodes matched to a GT node: {tail_hit}/{tail_tot} = "
          f"{tail_hit/max(tail_tot,1):.2%}"
          f"   -> a false join is visible to the edge term that often")
    print()

    print(f"{'max_gap':>8}{'inserted':>10}{'N/N_true':>10}{'node factor':>13}"
          f"{'   per-L: gate um / candidates / joins / nodes'}")
    for mg in args.gaps:
        st: dict = {}
        ins = 0
        for g in graphs.values():
            _, n = close_one_frame_gaps(g, max_gap=mg, stats=st)
            ins += n
        ratio = (base_nodes + ins) / ntrue
        factor = 1.0 - 0.1 * (ratio - 1.0)
        detail = "  ".join(f"L{L}: {st[L]['gate_um']:.1f}/{st[L]['candidates']}/"
                           f"{st[L]['joins']}/{st[L]['nodes']}" for L in sorted(st))
        print(f"{mg:>8}{ins:>10}{ratio:>10.4f}{factor:>13.4f}   {detail}")
    print()
    print("node factor is the multiplier on J; today it is 1.0052 (a bonus we are collecting).")


if __name__ == "__main__":
    main()
