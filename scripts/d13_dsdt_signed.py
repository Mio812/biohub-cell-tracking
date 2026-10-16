#!/usr/bin/env python
"""D13 - the sister-separation rate as a ranking term, signed, with a pure endpoint.

D12 ran it one-sided: `clip(ds, 0, 6)`, which collapses every non-separating
candidate onto the same value and throws away the sign. Sisters *converging* is
evidence against a division, not neutral, and 45% of candidates sit below zero,
so that clip discards signal on nearly half the pool.

Two changes here:

* signed and clipped only from below, so convergence is penalised rather than
  ignored while the separating tail -- where selection happens -- stays ordered;
* missing values (10.68% of candidates, where either branch has no successor)
  filled at the defined distribution's 25th percentile, -0.38. Missingness is not
  neutral: the length of `w`'s track after `t` has AUC 0.608 for a real division
  (8.74 frames against 7.34), so a branch that ends is weakly evidence against.
  Filling below the median encodes that; filling at zero or at the worst value
  would encode either nothing or track length.

`lambda = inf` ranks on the separation rate alone. It belongs in the sweep
because the single feature (AUC 0.866) already beats the whole cost function it
would be mixed into (0.794) -- a mixture is not automatically better than a
replacement, and nothing measured so far says which.

Registered before running: divJ 0.035 -> 0.07-0.10, score +0.005 to +0.012.
The estimate comes from tail capture, not AUC: cap 10 selects the top 0.2-2% of
each sample's candidate pool, where the normal approximation puts capture at ~19%
for the shipped cost (d' 1.16) against ~31% for this feature (d' 1.56). Below
+0.005 means the extreme tail behaves worse than that approximation; above
+0.015 means it behaves better.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from biohub.data import SCALE_ARR, list_samples  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402
from biohub.score import score_run  # noqa: E402
from d6_division_ceiling import gt_divisions, load_graph  # noqa: E402

P_UM, S_UM, PAR = 12.0, 16.0, 5.75
DS_FILL = -0.383     # 25th percentile of the defined distribution
# No upper clip. 6.0 sat *inside* the discriminative region -- the candidate pool's
# p90 is 2.22 and real divisions average +3.076 -- so it would tie every candidate
# above it. At lambda=inf, where this feature alone orders the pool, ties among
# the top ~1% would decide selection by list order, i.e. at random, and cap 10
# selects exactly there. The lower clip is safe: it compresses an end that never
# competes for selection.
DS_LO, DS_HI = -2.0, 30.0


def forks(g: TrackGraph, cap, lam: float):
    """Add up to `cap` forks, one per parent. `lam = inf` ranks on ds alone."""
    if g.num_edges == 0:
        return g, 0
    t, pos = g.t, g.zyx * SCALE_ARR
    indeg = np.zeros(g.num_nodes, np.int64)
    np.add.at(indeg, g.edges[:, 1], 1)
    pool = {int(tv): np.flatnonzero((t == tv) & (indeg == 0))
            for tv in np.unique(t)}
    ex = {(int(a), int(b)) for a, b in g.edges}
    nxt = {int(a): int(b) for a, b in g.edges}

    cand: list[tuple[float, int, int]] = []
    for u, v in g.edges:
        c = pool.get(int(t[v]))
        if c is None or not len(c):
            continue
        du = np.linalg.norm(pos[c] - pos[u], axis=1)
        dv = np.linalg.norm(pos[c] - pos[v], axis=1)
        dpv = float(np.linalg.norm(pos[v] - pos[u]))
        sel = (du <= P_UM) & (dv <= S_UM) & (du > 0)
        nv = nxt.get(int(v))
        for w, d1, d2 in zip(c[sel], du[sel], dv[sel]):
            w = int(w)
            if w == int(v) or (int(u), w) in ex:
                continue
            nw = nxt.get(w)
            ds = (float(np.linalg.norm(pos[nv] - pos[nw])) - float(d2)
                  if nv is not None and nw is not None else DS_FILL)
            ds = float(np.clip(ds, DS_LO, DS_HI))
            if np.isinf(lam):
                cost = -ds
            else:
                sym = abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
                cost = sym + abs(0.5 * (d1 + dpv) - PAR) / PAR
                # Normalise by a fixed scale, not by the clip range: the upper
                # clip is now effectively absent, so dividing by it would make
                # lambda mean something different from run to run. 4.0 um/frame
                # sits just above the real-division mean of 3.08, so lambda is
                # "how many cost units a typical real separation is worth".
                cost -= lam * ds / 4.0
            cand.append((cost, int(u), w))

    if not cand:
        return g, 0
    cand.sort()
    if isinstance(cap, float):
        # A fraction of this sample's own candidate pool rather than a fixed
        # count. The pool's median size differs 7x between our two embryos
        # (4775 against 673), so a fixed count selects the top 0.21% in one and
        # the top 1.49% in the other -- embryo-dependent by construction, before
        # any question of whether the ranking itself transfers.
        cap = max(1, int(round(cap * len(cand))))
    used: set[int] = set()
    keep: list[tuple[int, int]] = []
    for _, u, w in cand:
        if u in used:
            continue
        used.add(u)
        keep.append((u, w))
        if len(keep) >= cap:
            break
    if not keep:
        return g, 0
    return TrackGraph(g.tzyx, np.vstack([g.edges, np.asarray(keep, np.int64)])), len(keep)


def strip_forks(g: TrackGraph) -> TrackGraph:
    """Remove the shipped forks so every variant starts from the same graph."""
    od = np.bincount(g.edges[:, 0], minlength=g.num_nodes)
    drop = np.zeros(len(g.edges), bool)
    for a in np.flatnonzero(od >= 2):
        same = np.flatnonzero(g.edges[:, 0] == a)
        drop[same[1:]] = True
    return TrackGraph(g.tzyx, g.edges[~drop])


def main() -> None:
    base = {p.stem: strip_forks(load_graph(p))
            for p in sorted((ROOT / "work/graphs_v6").glob("*.npz"))}
    n_gt = sum(len(gt_divisions(s.geff_path)[1])
               for s in list_samples(ROOT / "data/train") if s.name in base)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s0, _ = score_run(base, ROOT / "data/train")
    print(f"{len(base)} samples, {n_gt} GT divisions")
    print(f"no forks   adjJ {s0['adj_edge_jaccard']:.4f}  score {s0['score']:.4f}\n")
    print(f"{'variant':<24}{'tp':>5}{'fp':>7}{'divJ':>8}{'edgeJ':>8}"
          f"{'adjJ':>8}{'score':>8}{'vs base':>10}")
    variants = [("count 10", 10), ("count 20", 20),
                ("pct 0.25%", 0.0025), ("pct 0.5%", 0.005),
                ("pct 1.0%", 0.010), ("pct 2.0%", 0.020)]
    for label, cap in variants:
        out = {}
        for k, g in base.items():
            out[k] = forks(g, cap, 1.0)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s1, _ = score_run(out, ROOT / "data/train")
        tag = f"{label} (lam 1.0)"
        print(f"{tag:<24}{s1['division_tp']:>5}{s1['division_fp']:>7}"
              f"{s1['division_jaccard']:>8.4f}{s1['edge_jaccard']:>8.4f}"
              f"{s1['adj_edge_jaccard']:>8.4f}{s1['score']:>8.4f}"
              f"{s1['score'] - s0['score']:>+10.4f}", flush=True)


if __name__ == "__main__":
    main()
