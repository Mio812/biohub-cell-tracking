#!/usr/bin/env python
"""D33 - does the public 0.95 notebook's CSV augmentation actually move the score?

`anvithpothula/biohub-0-95` post-processes its submission: it appends one "hub"
node at t = -1000, (z,y,x) = (-10000,-10000,-10000), links the hub to the root
of every connected component (up to 1400), and then hangs a chain of 5 synthetic
divisions off it at t = -999, -997, ... Those coordinates are outside the volume
and the times are negative, so nothing about it is a tracking claim; it is a
statement about the metric.

Two mechanisms are plausible and they are separable, so both are measured:

    hub only    joins every fragment into one weakly-connected component
    forks only  5 out-degree-2 nodes that touch no annotated GT node

Scored with our own copy of the official metric on graphs already on disk. This
does not decide whether to use it -- it decides whether the public leaderboard's
top is measuring tracking.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.graph import TrackGraph  # noqa: E402
from biohub.score import score_run  # noqa: E402

MAX_COMPONENTS = 1400
FORKS = 5
FAR = -10000.0


def augment(g: TrackGraph, hub: bool, forks: int) -> TrackGraph:
    """The notebook's augmentation, rebuilt on a TrackGraph."""
    tzyx = list(g.tzyx.tolist())
    edges = list(g.edges.tolist())
    n = len(tzyx)

    if hub:
        indeg = np.zeros(g.num_nodes, dtype=np.int64)
        if g.num_edges:
            np.add.at(indeg, g.edges[:, 1], 1)
        # component roots, largest components first, as the notebook does
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        if g.num_edges:
            adj = coo_matrix((np.ones(g.num_edges), (g.edges[:, 0], g.edges[:, 1])),
                             shape=(g.num_nodes, g.num_nodes))
            _, lab = connected_components(adj, directed=True, connection="weak")
        else:
            lab = np.arange(g.num_nodes)
        sizes = np.bincount(lab)
        roots = [i for i in np.flatnonzero(indeg == 0)]
        roots.sort(key=lambda i: -sizes[lab[i]])
        roots = roots[:MAX_COMPONENTS]
        hub_id = n
        tzyx.append([-1000.0, FAR, FAR, FAR])
        n += 1
        for r in roots:
            edges.append([hub_id, int(r)])
        prev = hub_id
    else:
        prev = None

    for k in range(forks):
        d, c, cont = n, n + 1, n + 2
        n += 3
        t = -999.0 + 2 * k
        tzyx += [[t, FAR, FAR, FAR], [t + 1, FAR, FAR, FAR], [t + 1, FAR - 1, FAR, FAR]]
        if prev is not None:
            edges.append([prev, d])
        edges += [[d, c], [d, cont]]
        prev = cont

    return TrackGraph(np.asarray(tzyx, dtype=float), np.asarray(edges, dtype=np.int64))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v15_t099")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    base: dict[str, TrackGraph] = {}
    for gp in sorted(args.graphs.glob("*.npz")):
        z = np.load(gp)
        base[gp.stem] = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if args.limit and len(base) >= args.limit:
            break
    print(f"{len(base)} graphs from {args.graphs}")

    arms = {
        "baseline":       dict(hub=False, forks=0),
        "forks only (5)": dict(hub=False, forks=FORKS),
        "hub only":       dict(hub=True, forks=0),
        "hub + 5 forks":  dict(hub=True, forks=FORKS),
    }
    ref = None
    for name, kw in arms.items():
        preds = {k: (v if not (kw["hub"] or kw["forks"]) else augment(v, **kw))
                 for k, v in base.items()}
        s, _ = score_run(preds, ROOT / "data/train")
        if ref is None:
            ref = s
        print(f"  {name:16s} score {s['score']:.4f} ({s['score']-ref['score']:+.4f})   "
              f"adjJ {s['adj_edge_jaccard']:.4f}   divJ {s['division_jaccard']:.4f}   "
              f"div tp/fp/fn {s['division_tp']}/{s['division_fp']}/{s['division_fn']}", flush=True)
    print()
    print("a non-zero delta means the public leaderboard's top is not measuring tracking.")


if __name__ == "__main__":
    main()
