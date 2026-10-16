#!/usr/bin/env python
"""D40 - the three numbers that decide whether gap-k's ceiling is real.

D39 established that the candidate pool never becomes ambiguous (1.11 to 1.68
candidates per join at L = 1..4). That is not the same as being right: a low
candidate count means the gate is not discriminating, so the failure mode is no
longer "pick the wrong one of several" but **"join two genuinely different
tracks, with no second candidate to expose it"**. That is countable on the
annotated subset.

    1  cross-track join rate -- of the joins whose tail AND head both match a GT
       node, the share where those two GT nodes belong to different GT lineage
       segments. The feasibility table (88% at L=1 down to 74% at L=4) measures
       how well a *true* gap is repaired; it says nothing about how often a
       *false* gap is manufactured. This is the missing half.

    2  the node-count ratio the way the metric charges it -- per sample, and
       aggregated as the size-weighted mean plus the count of samples pushed
       past 1.0, not the median. At gap-4 the median lands near 1.002, which is
       exactly where the under-detection bonus flips to a penalty and where the
       estimate is most sensitive; samples already above 1.0 are pushed deeper.

    3  the fork-module interaction -- gap closing consumes track heads, and
       heads with `indeg == 0` are precisely the second-daughter pool
       `add_division_forks` draws from. Inserted nodes cannot replace them
       (they have indeg 1). A fixed per-sample fork budget mining a shrinking
       pool must reach further down the candidate list. Measured at gap-1 as
       divJ -0.0041 (fork fp 76 -> 87); this counts the pool depletion directly
       so the effect can be scaled rather than guessed.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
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
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 4])
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    data = {}
    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        ids, tzyx, edges = read_gt(S[gp.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = [(order[int(a)], order[int(b)]) for a, b in edges]
        # GT lineage segment id per GT node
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
        seg = np.array([find(k) for k in range(len(tzyx))])
        # node -> GT node
        pos = g.zyx * SCALE_ARR
        gt_um = tzyx[:, 1:] * SCALE_ARR
        n2g = np.full(g.num_nodes, -1, np.int64)
        for tv in np.unique(g.t):
            idx = np.flatnonzero(g.t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = match(gt_um[gi], pos[idx])
                ok = mm >= 0
                n2g[idx[mm[ok]]] = gi[ok]
        data[gp.stem] = (g, n2g, seg, estimated_n_nodes(S[gp.stem].geff_path))

    print(f"{len(data)} samples\n")
    for mg in args.gaps:
        per_L = defaultdict(lambda: [0, 0, 0])     # L -> [both matched, same seg, cross]
        ratios, weights, n_over = [], [], 0
        heads_before = heads_after = 0
        for name, (g, n2g, seg, ntrue) in data.items():
            st: dict = {}
            g2, ins = close_one_frame_gaps(g, max_gap=mg, stats=st)
            if ntrue == ntrue and ntrue > 0:
                r = g2.num_nodes / ntrue
                ratios.append(r)
                weights.append(g.num_nodes)
                n_over += int(r > 1.0)
            # fork pool: heads with indeg 0, before and after
            for gg, acc in ((g, "b"), (g2, "a")):
                indeg = np.zeros(gg.num_nodes, np.int64)
                if gg.num_edges:
                    np.add.at(indeg, gg.edges[:, 1], 1)
                n = int((indeg == 0).sum())
                if acc == "b":
                    heads_before += n
                else:
                    heads_after += n
            for L, st_L in st.items():
                for a, h in st_L.get("pairs", ()):
                    ga, gh = int(n2g[a]), int(n2g[h])
                    if ga < 0 or gh < 0:
                        continue
                    per_L[L][0] += 1
                    if seg[ga] == seg[gh]:
                        per_L[L][1] += 1
                    else:
                        per_L[L][2] += 1
        w = np.asarray(weights, float)
        r = np.asarray(ratios, float)
        print(f"=== max_gap {mg} ===")
        print(f"  node ratio: size-weighted mean {np.average(r, weights=w):.4f}   "
              f"plain mean {r.mean():.4f}   median {np.median(r):.4f}   "
              f"samples over 1.0: {n_over}/{len(r)}")
        print(f"  fork pool (indeg 0 heads): {heads_before} -> {heads_after}   "
              f"{(heads_after-heads_before)/max(heads_before,1):+.1%}")
        print(f"  {'L':>3}{'joins w/ both ends matched':>28}{'same GT track':>16}"
              f"{'CROSS-TRACK':>14}{'cross rate':>12}")
        tb = ts = tc = 0
        for L in sorted(per_L):
            b, sm, c = per_L[L]
            tb += b; ts += sm; tc += c
            print(f"  {L:>3}{b:>28}{sm:>16}{c:>14}{c/max(b,1):>11.1%}")
        print(f"  {'all':>3}{tb:>28}{ts:>16}{tc:>14}{tc/max(tb,1):>11.1%}")
        print()
    print("cross-track joins fabricate a false gap; the feasibility table only measured")
    print("how well a TRUE gap is repaired, so this is the other half of the ceiling.")


if __name__ == "__main__":
    main()
