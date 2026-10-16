#!/usr/bin/env python
"""D6 - the division ceiling, and *why* it is where it is, before writing a module.

Reading rules, fixed before the numbers exist:

    D_ceiling  of the 151 GT divisions, how many have a predicted node within
               7 um of (divider OR grandparent) and of each daughter lineage's
               (child OR grandchild). Detection only, no topology, no edges
               added. It is a nearest-neighbour query rather than a global
               assignment because `evaluate_divisions` matches against each
               division's own 5-7 node subgraph, where nothing competes for the
               nearby predicted node -- see `detection_ceiling`.
    R          div_tp / 151 after adding candidate forks, scored by the official
               `evaluate_divisions`.

    R ~= D_ceiling   -> the generator is fine; spend on the classifier.
    R << D_ceiling   -> the generator is the bottleneck; fix it before the classifier.
    D_ceiling low    -> detection is the bound; re-price the whole module.

A single R cannot separate "generator too narrow" from "the three nodes were
never detected", and those have opposite fixes, so both are measured in one pass.

Generator variants (the graphs are already on disk, so each is just one scoring
run). The likely failure is requiring the second daughter to be a track start:
its detection may have been taken by some other node at t, leaving in-degree > 0,
and the generator would then never see it. The metric caps out-degree, never
in-degree, so V2 is legal.

    V1  w has in-degree 0, gates 12/16 um
    V2  w is any node at t+1, gates 12/16 um
    V3  V2 with gates widened to 16/20 um

V2 - V1 is exactly how much the in-degree-0 condition costs.

Why not hand-count C and R: the official criteria carry +/-1 frame of slack on
both sides (parent side matches `{fork} u predecessors(fork)` against GT
`{divider, grandparent}`; each daughter branch matches `{child} u
successors(child)` against that lineage's `{child, grandchild}`).
Re-implementing that would understate R -- in the direction that wrongly kills
the module. And `dividing_nodes()` is the entry point, so a graph with no
out-degree-2 node scores 0/0/151 however good the linking is.

**The edgeJ column in a ceiling run is not usable as a cost estimate.**
`_evaluate_matched_graph` caps out-degree at 2, keeping the two lowest EDGE_IDs,
so when every candidate is added only the first survives into the edge term while
`evaluate_divisions` considers them all. The edge-side cost only becomes
meaningful once a real module emits one or two forks per sample.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, list_samples, read_gt  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402
from biohub.score import score_run  # noqa: E402

GATE_UM = 7.0


def load_graph(path: Path) -> TrackGraph:
    z = np.load(path)
    return TrackGraph(z["tzyx"].astype(np.float64), z["edges"].astype(np.int64))


def gt_divisions(geff: Path):
    """Return per-division (divider, grandparent, [(child, grandchild), ...])."""
    ids, tzyx, edges = read_gt(geff)
    order = {int(i): k for k, i in enumerate(ids)}
    e = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                 dtype=np.int64).reshape(-1, 2)
    out = []
    if not len(e):
        return tzyx, out
    src, cnt = np.unique(e[:, 0], return_counts=True)
    succ: dict[int, list[int]] = {}
    pred: dict[int, int] = {}
    for a, b in e:
        succ.setdefault(int(a), []).append(int(b))
        pred[int(b)] = int(a)
    for d in src[cnt >= 2]:
        d = int(d)
        kids = succ.get(d, [])[:2]
        lineages = [(k, (succ.get(k, [None]) or [None])[0]) for k in kids]
        out.append((d, pred.get(d), lineages))
    return tzyx, out


def detection_ceiling(graphs: dict[str, TrackGraph]) -> dict:
    """Divisions whose three roles each have a predicted node within 7 um.

    A nearest-neighbour query, not a global assignment, because that is what the
    metric does here: `division_metrics.py:139` matches the predicted graph
    against each division's own 5-7 node subgraph (`pred_copy.match(gt_div,...)`),
    not against the full GT graph. Inside that subgraph there is essentially no
    competition for a predicted node, so scoring the ceiling with full-graph
    matching would understate it -- a nearby predicted node could be taken by
    some other GT node that is not even in the reference set, making R > D_ceiling
    an expected outcome rather than a bug. `graph.match()` is per-frame either way
    (`_ctc_metrics.py` groups by T), so per-frame KD queries are exact.

    Also counts boundary divisions: the +/-1 frame slack needs a real
    predecessor/successor, so a division at t=0 has no grandparent and one at
    t=99 has no grandchild. That shortfall is structural, not poor detection.
    """
    ok = tot = no_gp = no_gc = both_edges = 0
    for s in list_samples(ROOT / "data/train"):
        g = graphs.get(s.name)
        if g is None:
            continue
        tzyx, divs = gt_divisions(s.geff_path)
        if not divs:
            continue
        trees: dict[int, cKDTree] = {}
        for tv in np.unique(g.t):
            idx = np.flatnonzero(g.t == tv)
            if len(idx):
                trees[int(tv)] = cKDTree(g.zyx[idx] * SCALE_ARR)

        def near(node, _tz=tzyx, _tr=trees) -> bool:
            if node is None:
                return False
            tree = _tr.get(int(_tz[node, 0]))
            if tree is None:
                return False
            d, _ = tree.query(_tz[node, 1:] * SCALE_ARR, k=1)
            return bool(d <= GATE_UM)

        for divider, grandparent, lineages in divs:
            tot += 1
            if grandparent is None:
                no_gp += 1
            missing_gc = sum(1 for _, gc in lineages if gc is None)
            if missing_gc:
                no_gc += 1
            if grandparent is None and missing_gc:
                both_edges += 1
            parent_ok = near(divider) or near(grandparent)
            kids_ok = sum(bool(near(c) or near(gc)) for c, gc in lineages)
            if parent_ok and kids_ok >= 2:
                ok += 1
    return {"ok": ok, "tot": tot, "no_grandparent": no_gp,
            "no_grandchild": no_gc, "both": both_edges}


def add_forks(g: TrackGraph, parent_um: float, sister_um: float,
              require_orphan: bool, per_parent: int = 1,
              per_sample: int | None = None) -> tuple[TrackGraph, int]:
    """Add u->w forks, ranked by how much each looks like a real division.

    Adding *every* candidate does not measure a ceiling. `evaluate_divisions`
    validates structure -- two distinct daughter branches, a sole parent
    relationship, directed local topology -- and that validation degrades as a
    fork's out-degree grows, so div_tp went 20 -> 8 -> 2 as candidates went
    1.1M -> 11M -> 28M. A probe that is non-monotone in candidates is not
    measuring an upper bound; it is measuring the degradation.

    So emit what a real module would: at most `per_parent` forks per node and
    `per_sample` overall, ranked by the geometric signature we measured in GT --
    parent-daughter 5.75 um median (p90 9.07), sister 10.57 um (p90 14.36) --
    with a symmetry term, since a real division leaves its two daughters at
    comparable distances while a spurious pairing does not.
    """
    if g.num_edges == 0:
        return g, 0
    t, pos = g.t, g.zyx * SCALE_ARR
    indeg = np.zeros(g.num_nodes, dtype=np.int64)
    np.add.at(indeg, g.edges[:, 1], 1)

    pool: dict[int, np.ndarray] = {}
    for tv in np.unique(t):
        sel = (t == tv) if not require_orphan else ((t == tv) & (indeg == 0))
        pool[int(tv)] = np.flatnonzero(sel)

    existing = {(int(a_), int(b_)) for a_, b_ in g.edges}
    cand: list[tuple[float, int, int]] = []
    for u, v in g.edges:
        c = pool.get(int(t[v]))
        if c is None or not len(c):
            continue
        du = np.linalg.norm(pos[c] - pos[u], axis=1)
        dv = np.linalg.norm(pos[c] - pos[v], axis=1)
        dpv = float(np.linalg.norm(pos[v] - pos[u]))
        ok = (du <= parent_um) & (dv <= sister_um) & (du > 0)
        for w, d1 in zip(c[ok], du[ok]):
            w = int(w)
            if w == int(v) or (int(u), w) in existing:
                continue
            # Symmetry plus closeness to the measured medians. Lower is better.
            sym = abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
            cost = sym + abs(0.5 * (d1 + dpv) - 5.75) / 5.75
            cand.append((cost, int(u), w))

    if not cand:
        return g, 0
    cand.sort()
    used: dict[int, int] = {}
    keep = []
    for cost, u, w in cand:
        if used.get(u, 0) >= per_parent:
            continue
        used[u] = used.get(u, 0) + 1
        keep.append((u, w))
        if per_sample is not None and len(keep) >= per_sample:
            break
    e = np.vstack([g.edges, np.asarray(keep, dtype=np.int64)])
    return TrackGraph(g.tzyx, e), len(keep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v2")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    files = sorted(args.graphs.glob("*.npz"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no graphs under {args.graphs} -- run run_track.py "
                         f"with --save-graphs first")
    base = {f.stem: load_graph(f) for f in files}

    n_gt = sum(len(gt_divisions(s.geff_path)[1])
               for s in list_samples(ROOT / "data/train") if s.name in base)
    print(f"{len(files)} samples   GT divisions {n_gt}")

    dcd = detection_ceiling(base)
    dc, dc_tot = dcd["ok"], dcd["tot"]
    print("")
    print("D_ceiling: a predicted node within 7um of each of the three roles,")
    print("           nearest-neighbour against the subgraph reference set that")
    print("           evaluate_divisions actually uses.")
    print(f"  {dc}/{dc_tot} = {dc/max(dc_tot,1):.3f}   <- what detection alone permits")
    print("  boundary divisions (slack unavailable; structural, not detection):")
    print(f"    no grandparent (t=0):            {dcd['no_grandparent']}")
    print(f"    a lineage without a grandchild:  {dcd['no_grandchild']}")
    print(f"    both:                            {dcd['both']}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s0, r0 = score_run(base, ROOT / "data/train")
    tp0 = sum(r["division_tp"] for r in r0)
    fn0 = sum(r["division_fn"] for r in r0)
    print(f"\nbaseline: div tp/fn {tp0}/{fn0}   adjJ {s0['adj_edge_jaccard']:.4f}"
          f"   edgeJ {s0['edge_jaccard']:.4f}")

    variants = [
        ("V1 orphan  cap1", 12.0, 16.0, True, 1),
        ("V1 orphan  cap3", 12.0, 16.0, True, 3),
        ("V1 orphan cap10", 12.0, 16.0, True, 10),
        ("V2 any     cap3", 12.0, 16.0, False, 3),
    ]
    print(f"\n{'variant':<18}{'forks':>8}{'/sample':>9}{'div_tp':>8}{'div_fp':>8}"
          f"{'R':>7}{'R/Dceil':>9}{'real%':>8}{'edgeJ*':>9}")
    prev_tp = None
    for name, pu, su, orphan, cap in variants:
        forked, added = {}, 0
        for k, g in base.items():
            gf, n = add_forks(g, pu, su, orphan, per_parent=1, per_sample=cap)
            forked[k] = gf
            added += n
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s1, r1 = score_run(forked, ROOT / "data/train")
        tp = sum(r["division_tp"] for r in r1)
        fp = sum(r["division_fp"] for r in r1)
        R = tp / max(n_gt, 1)
        print(f"{name:<18}{added:>8}{added/len(files):>9.1f}{tp:>8}{fp:>8}"
              f"{R:>7.3f}{R/max(dc/max(dc_tot,1),1e-9):>9.3f}"
              f"{tp/max(added,1):>8.2%}{s1['edge_jaccard']:>9.4f}")
        prev_tp = tp

    print("\n* edgeJ in a ceiling run is NOT a cost estimate: the metric caps "
          "out-degree at 2\n  (lowest EDGE_IDs kept) while evaluate_divisions "
          "does not, so only the first fork\n  per parent reaches the edge term. "
          "Cost is only measurable once a module emits 1-2.")
    base_adj = s0["adj_edge_jaccard"]
    print(f"\npricing at adjJ {base_adj:.4f}, divJ = r*p/(p + r*(1-p)) over "
          f"{n_gt} GT divisions:")
    print(f"{'recall':>8}{'prec 0.3':>11}{'prec 0.5':>11}{'prec 0.8':>11}")
    for r in (0.2, 0.3, 0.5, dc / max(dc_tot, 1)):
        cells = []
        for p in (0.3, 0.5, 0.8):
            dj = r * p / (p + r * (1 - p))
            cells.append(f"{base_adj + 0.1*dj:.4f}({0.1*dj/base_adj:+.1%})")
        print(f"{r:>8.2f}" + "".join(f"{c:>11}" for c in cells))


if __name__ == "__main__":
    main()
