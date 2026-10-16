#!/usr/bin/env python
"""D6c - how deep the division module should go, and where it must stop.

D6 stopped at 10 forks/sample. That was not the optimum, it was the end of the
list: the marginal ratio there was 5 true per 42 false = 0.119, against a current
divJ of 0.033, and the stopping rule is exactly

    keep adding while   d(tp)/d(fp) > J        [J = tp/(151+fp)]

which follows from J = tp/(tp+fp+fn) with tp+fn fixed at the 151 GT divisions.
So the sweep was stopped roughly 3.6x above its own break-even.

Two things make the module far cheaper than a division classifier normally is,
both read off `division_metrics.py` rather than assumed:

* every false-positive rule -- `evaluable_forks`, `cross_component_forks`,
  `considered` -- requires the fork to touch a node that matched an *annotated*
  GT node, and annotation covers ~0.6% of cells. 1990 forks produced 62 FP.
* the edge term gates its FP the same way (`pred_valid = out_valid | in_valid`),
  so the same forks are nearly invisible there too: edgeJ moved -0.0001.

That does not make forks free -- `considered` collects every fork landing inside
a real division's own window, which is precisely where we are aiming -- but it
does mean the visible precision, not the true precision, is what prices them.
True precision at cap10 was 0.35%; visible precision was 10%.

Second variable: `graphs_v2` predates `min_track_span`, so its orphan pool still
contains one-frame detections that the shipping config removes. A real daughter
persists; a noise blip does not. Testing it as a hard filter first because a
filter is falsifiable in one number, where a ranking-feature weight is not.

Reading rule, fixed before the numbers:

    net = adjJ + 0.1 * divJ, against the no-fork baseline. The cap to ship is the
    largest one whose marginal d(tp)/d(fp) still exceeds the J at that point.
    If net peaks and turns over before the marginal rule fires, the edge-side
    cost is real and the rule is the wrong stopping condition -- report that,
    do not paper over it.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from biohub.graph import TrackGraph  # noqa: E402
from biohub.postprocess import component_spans, track_components  # noqa: E402
from biohub.score import score_run  # noqa: E402
from biohub.data import SCALE_ARR, list_samples  # noqa: E402
from d6_division_ceiling import gt_divisions, load_graph  # noqa: E402


def ranked_candidates(g: TrackGraph, parent_um: float, sister_um: float,
                      min_span: int, use_sister: bool = False) -> list[tuple[int, int]]:
    """Full greedy fork list, best first, at most one per parent.

    Computed once; a cap of N is then the first N entries, because the greedy
    selection is nested in N. `min_span` requires the second daughter to belong
    to a track that persists, which is the label-free half of "is this a cell".
    """
    if g.num_edges == 0:
        return []
    t, pos = g.t, g.zyx * SCALE_ARR
    indeg = np.zeros(g.num_nodes, dtype=np.int64)
    np.add.at(indeg, g.edges[:, 1], 1)

    ok_span = np.ones(g.num_nodes, dtype=bool)
    if min_span > 1:
        # component_spans already returns one span per node.
        ok_span = component_spans(g, track_components(g)) >= min_span

    pool = {int(tv): np.flatnonzero((t == tv) & (indeg == 0) & ok_span)
            for tv in np.unique(t)}
    existing = {(int(a), int(b)) for a, b in g.edges}

    cand: list[tuple[float, int, int]] = []
    for u, v in g.edges:
        c = pool.get(int(t[v]))
        if c is None or not len(c):
            continue
        du = np.linalg.norm(pos[c] - pos[u], axis=1)
        dv = np.linalg.norm(pos[c] - pos[v], axis=1)
        dpv = float(np.linalg.norm(pos[v] - pos[u]))
        sel = (du <= parent_um) & (dv <= sister_um) & (du > 0)
        for w, d1, d2 in zip(c[sel], du[sel], dv[sel]):
            w = int(w)
            if w == int(v) or (int(u), w) in existing:
                continue
            sym = abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
            cost = sym + abs(0.5 * (d1 + dpv) - 5.75) / 5.75
            if use_sister:
                # Sister separation is the best-measured of the three GT
                # distances (median 10.57 um, p90 14.36 over all 151 divisions)
                # and was being spent as a 16 um gate only. A gate says "not
                # impossible"; the ranking needs "how typical", and this is the
                # one leg a spurious pairing has no reason to get right.
                cost += abs(d2 - 10.57) / 10.57
            cand.append((cost, int(u), w))

    cand.sort()
    used: set[int] = set()
    keep: list[tuple[int, int]] = []
    for _, u, w in cand:
        if u in used:
            continue
        used.add(u)
        keep.append((u, w))
    return keep


def with_forks(g: TrackGraph, keep: list[tuple[int, int]], cap: int) -> TrackGraph:
    take = keep[:cap]
    if not take:
        return g
    return TrackGraph(g.tzyx, np.vstack([g.edges, np.asarray(take, dtype=np.int64)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v2")
    ap.add_argument("--parent-um", type=float, default=12.0)
    ap.add_argument("--sister-um", type=float, default=16.0)
    ap.add_argument("--caps", type=int, nargs="+", default=[30, 100, 300, 1000])
    ap.add_argument("--min-spans", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--sister", type=int, nargs="+", default=[0],
                    help="0/1 flags: add the sister-separation term to the cost.")
    args = ap.parse_args()

    files = sorted(args.graphs.glob("*.npz"))
    base = {f.stem: load_graph(f) for f in files}
    n_gt = sum(len(gt_divisions(s.geff_path)[1])
               for s in list_samples(ROOT / "data/train") if s.name in base)
    print(f"{len(files)} samples   GT divisions {n_gt}", flush=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s0, _ = score_run(base, ROOT / "data/train")
    adj0, edge0 = s0["adj_edge_jaccard"], s0["edge_jaccard"]
    print(f"baseline  adjJ {adj0:.4f}  edgeJ {edge0:.4f}  divJ 0  "
          f"net {adj0:.4f}\n", flush=True)

    print(f"{'sp':>3}{'sis':>3}{'cap':>6}{'forks':>8}{'tp':>5}{'fp':>7}{'divJ':>8}"
          f"{'edgeJ':>8}{'adjJ':>8}{'net':>8}{'d net':>9}"
          f"{'dtp/dfp':>9}{'vs J':>7}", flush=True)

    for ms in args.min_spans:
      for us in args.sister:
        keeps = {k: ranked_candidates(g, args.parent_um, args.sister_um, ms, bool(us))
                 for k, g in base.items()}
        avail = sum(len(v) for v in keeps.values())
        print(f"  min_span={ms} sister={us}: {avail} candidates available "
              f"({avail/len(files):.0f}/sample)", flush=True)
        prev = None
        for cap in args.caps:
            forked = {k: with_forks(g, keeps[k], cap) for k, g in base.items()}
            added = sum(min(len(keeps[k]), cap) for k in base)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s1, r1 = score_run(forked, ROOT / "data/train")
            tp = sum(r["division_tp"] for r in r1)
            fp = sum(r["division_fp"] for r in r1)
            dj = tp / max(tp + fp + (n_gt - tp), 1)
            net = s1["adj_edge_jaccard"] + 0.1 * dj
            mark = ""
            if prev is not None:
                dtp, dfp = tp - prev[0], fp - prev[1]
                ratio = dtp / dfp if dfp else float("inf")
                mark = f"{ratio:>9.3f}{'KEEP' if ratio > dj else 'STOP':>7}"
            print(f"{ms:>3}{us:>3}{cap:>6}{added:>8}{tp:>5}{fp:>7}{dj:>8.4f}"
                  f"{s1['edge_jaccard']:>8.4f}{s1['adj_edge_jaccard']:>8.4f}"
                  f"{net:>8.4f}{net - adj0:>+9.4f}{mark}", flush=True)
            prev = (tp, fp)
        print(flush=True)


if __name__ == "__main__":
    main()
