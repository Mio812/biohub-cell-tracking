#!/usr/bin/env python
"""D32 - the shipped fork module at caps below 10, read from the saved v15 graphs.

D6's incremental rows say the cap must not go up (+98 fp for +3 tp). They do
not say what a lower cap does, and on this front end fp doubled against the
DoG (148 vs 76) with tp flat, so `divJ = tp / (151 + fp)` says the lowest cap
that keeps tp dominates. Measured, not assumed:

The shipped module ranks candidates by a cost that is symmetric in a parent's
two children (symmetry of parent distances, the parent-distance prior, and the
sister-separation rate), then keeps the best `cap` per sample, one per parent.
So the forks in a saved cap-10 graph can be re-scored with the same cost,
re-ranked, and cut to any smaller cap -- exactly what the module would have
emitted at that cap -- and scored with the real scorer.

The one approximation is on the edge term: a cut fork must drop one of the
parent's two child edges, and which child was the linker's and which the fork's
is not recorded. The nearer child is kept (the linker's assignment minimises
distance). This can only bias `adj_edge_jaccard` by a handful of edges per
sample and leaves `division_jaccard` exact, which is the column that decides.

Registered: divJ at the best cap below 10 exceeds divJ at 10 by >= 0.01 (about
+0.001 on the score) -> the second submission carries the lower cap after its
own paired run; otherwise 10 stays.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402
from biohub.postprocess import (  # noqa: E402
    DIV_DSDT_FILL, DIV_DSDT_FLOOR, DIV_DSDT_SCALE, DIV_DSDT_WEIGHT, DIV_PARENT_UM,
)
from biohub.score import score_run  # noqa: E402


def fork_cost(pos, nxt, u: int, v: int, w: int) -> float:
    """The shipped module's candidate cost, `use_sister=False`; symmetric in (v, w)."""
    d1 = float(np.linalg.norm(pos[w] - pos[u]))
    dpv = float(np.linalg.norm(pos[v] - pos[u]))
    d2 = float(np.linalg.norm(pos[v] - pos[w]))
    cost = (abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
            + abs(0.5 * (d1 + dpv) - DIV_PARENT_UM) / DIV_PARENT_UM)
    nv, nw = nxt.get(v), nxt.get(w)
    ds = (float(np.linalg.norm(pos[nv] - pos[nw])) - d2
          if nv is not None and nw is not None else DIV_DSDT_FILL)
    cost -= DIV_DSDT_WEIGHT * max(ds, DIV_DSDT_FLOOR) / DIV_DSDT_SCALE
    return cost


def cut_to_cap(g: TrackGraph, cap: int) -> tuple[TrackGraph, int]:
    if g.num_edges == 0:
        return g, 0
    edges = g.edges
    pos = g.zyx * SCALE_ARR
    kids: dict[int, list[int]] = {}
    for a, b in edges:
        kids.setdefault(int(a), []).append(int(b))
    # successor map for the dsdt term: a node's single continuing link. For a
    # forked child the graph gives one successor at most, as in the module.
    nxt = {int(a): int(b) for a, b in edges if len(kids.get(int(a), [])) == 1}
    forks = [(u, c[0], c[1]) for u, c in kids.items() if len(c) == 2]
    if not forks:
        return g, 0
    ranked = sorted(forks, key=lambda f: fork_cost(pos, nxt, *f))
    drop_edges: set[tuple[int, int]] = set()
    for u, a, b in ranked[cap:]:
        # keep the nearer child (the linker's choice, by construction of the
        # assignment); drop the other edge
        da = float(np.linalg.norm(pos[a] - pos[u]))
        db = float(np.linalg.norm(pos[b] - pos[u]))
        drop_edges.add((u, b) if da <= db else (u, a))
    if not drop_edges:
        return g, len(forks)
    keep = np.array([(int(a), int(b)) not in drop_edges for a, b in edges])
    return TrackGraph(g.tzyx, edges[keep], resp=g.resp), min(cap, len(forks))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v15_t099")
    ap.add_argument("--caps", type=int, nargs="+", default=[1, 2, 3, 5, 10])
    args = ap.parse_args()

    graphs: dict[str, TrackGraph] = {}
    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        graphs[gp.stem] = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))

    print(f"{len(graphs)} graphs from {args.graphs}")
    print(f"{'cap':>4} {'forks':>6} {'div_tp':>7} {'div_fp':>7} {'div_fn':>7} {'divJ':>7} "
          f"{'adjJ~':>7} {'score~':>7}   {'d score vs cap 10':>18}")
    rows = {}
    for cap in args.caps:
        cut = {}
        nforks = 0
        for name, g in graphs.items():
            gc, n = cut_to_cap(g, cap)
            cut[name] = gc
            nforks += n
        s, _ = score_run(cut, ROOT / "data/train")
        rows[cap] = s
        print(f"{cap:>4} {nforks:>6} {s['division_tp']:>7} {s['division_fp']:>7} {s['division_fn']:>7} "
              f"{s['division_jaccard']:>7.4f} {s['adj_edge_jaccard']:>7.4f} {s['score']:>7.4f}", flush=True)
    base = rows.get(10) or rows[max(rows)]
    print()
    for cap, s in rows.items():
        print(f"  cap {cap:>2}: divJ {s['division_jaccard']:.4f} ({s['division_jaccard'] - base['division_jaccard']:+.4f} vs 10)"
              f"   score {s['score']:.4f} ({s['score'] - base['score']:+.4f})")
    print()
    print("registered: best cap < 10 beats cap 10 by >= 0.01 divJ (~+0.001 score) -> lower cap for the second submission; else 10 stays")


if __name__ == "__main__":
    main()
