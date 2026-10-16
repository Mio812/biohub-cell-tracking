#!/usr/bin/env python
"""D5 - two readings that decide what the next round works on.

1. **P(both endpoints matched).** `fn` is an aggregate of two different failures:
   an endpoint that was never detected, and a pair that *was* matched but linked
   to the wrong partner. Only the second has linking headroom. For every GT edge
   we ask whether both of its endpoints were matched by the real matcher; that
   fraction times the GT edge count is the true positive count a perfect linker
   would reach, and the gap to the actual tp is the linking headroom.

   `recall^2` cannot answer this: node detectability is temporally correlated, so
   it is a lower bound (measured edgeJ/recall^2 exceeds 1.0 at q=0.90).

2. **The division term.** score = adjJ + 0.1 * divJ, and no table so far has
   carried a real divJ: the six videos D3 happened to draw contain no GT
   divisions at all, so the scorer dropped the term and printed NaN. Here we
   deliberately draw samples that *have* divisions, so the number means something.

Matching replicates `tracksdata/metrics/_ctc_metrics.py::_match_single_frame`:
weights 1/(1+d) inside the 7 um gate, -1 padding, `linear_sum_assignment`
maximising, padded pairs stripped.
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

from biohub.data import SCALE_ARR, list_samples, read_gt  # noqa: E402
from biohub.pipeline import TrackConfig, track_sample  # noqa: E402
from biohub.score import score_run, summarise  # noqa: E402

GATE_UM = 7.0
PAD = -1.0


def matched_gt_mask(gt_um: np.ndarray, det_um: np.ndarray) -> np.ndarray:
    m = np.zeros(len(gt_um), dtype=bool)
    if len(gt_um) == 0 or len(det_um) == 0:
        return m
    d = np.linalg.norm(gt_um[:, None, :] - det_um[None, :, :], axis=2)
    inside = d <= GATE_UM
    if not inside.any():
        return m
    w = np.full(d.shape, PAD, dtype=np.float64)
    w[inside] = 1.0 / (1.0 + d[inside])
    r, c = linear_sum_assignment(w, maximize=True)
    keep = w[r, c] > PAD
    m[r[keep]] = True
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-embryo", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    # Deliberately draw samples that contain divisions, so divJ is measurable.
    rng = np.random.default_rng(args.seed)
    by: dict[str, list] = defaultdict(list)
    for s in list_samples(ROOT / "data/train"):
        ids, tzyx, edges = read_gt(s.geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        e = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                     dtype=np.int64).reshape(-1, 2)
        if len(e):
            _, cnt = np.unique(e[:, 0], return_counts=True)
            if int((cnt >= 2).sum()) > 0:
                by[s.embryo].append(s)
    pick = [by[e][i] for e in sorted(by)
            for i in rng.choice(len(by[e]), args.per_embryo, replace=False)]
    print(f"{len(pick)} samples, all containing GT divisions:")
    for s in pick:
        print(f"   {s.name}")

    cfg = TrackConfig()
    print(f"\nshipping config: peak_mode={cfg.peak_mode} q={cfg.response_quantile} "
          f"nms={cfg.nms_radius_um}um link={cfg.max_link_dist_um}um", flush=True)

    preds = {}
    both_ok = tot_edges = 0
    for s in pick:
        g = track_sample(s.zarr_path, cfg)
        preds[s.name] = g
        ids, tzyx, edges = read_gt(s.geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                      dtype=np.int64).reshape(-1, 2)

        matched = np.zeros(len(ids), dtype=bool)
        for t in np.unique(tzyx[:, 0]):
            gi = np.flatnonzero(tzyx[:, 0] == t)
            di = np.flatnonzero(g.t == t)
            matched[gi] = matched_gt_mask(tzyx[gi, 1:] * SCALE_ARR,
                                          g.zyx[di] * SCALE_ARR)
        both = matched[ge[:, 0]] & matched[ge[:, 1]]
        both_ok += int(both.sum())
        tot_edges += len(ge)
        print(f"  {s.name:<22} nodes={g.num_nodes:>6} GTedges={len(ge):>5} "
              f"both-matched={both.mean():.4f}", flush=True)

    summary, rows = score_run(preds, ROOT / "data/train")
    tp = sum(r["edge_tp"] for r in rows)
    fp = sum(r["edge_fp"] for r in rows)
    fn = sum(r["edge_fn"] for r in rows)
    p_both = both_ok / tot_edges

    print("\n=== READING 1: where is the headroom ===")
    print(f"  GT edges                       {tot_edges}")
    print(f"  P(both endpoints matched)      {p_both:.4f}")
    print(f"  node_recall                    {summary['node_recall']:.4f}"
          f"   (recall^2 = {summary['node_recall']**2:.4f}, a lower bound)")
    print(f"  actual edge tp                 {tp}")
    tp_max = p_both * tot_edges
    print(f"  tp a perfect linker would get  {tp_max:.0f}")
    print(f"  LINKING headroom               {tp_max - tp:.0f} edges "
          f"({(tp_max - tp)/max(tp,1):+.1%} on tp)")
    print(f"  DETECTION headroom             {tot_edges - tp_max:.0f} edges "
          f"(GT edges with an unmatched endpoint)")
    if tp_max > tp:
        ej_perfect = tp_max / (tot_edges + (tp + fp) - tp_max) if tp_max else 0.0
        print(f"  edgeJ now {summary['edge_jaccard']:.4f} -> "
              f"{ej_perfect:.4f} if linking were perfect at this detection level")
    share = (tp_max - tp) / max(fn, 1)
    print(f"  share of fn that is a LINKING failure: {share:.1%}"
          f"  (the rest is undetected endpoints)")

    print("\n=== READING 2: the division term ===")
    dtp = sum(r["division_tp"] for r in rows)
    dfp = sum(r["division_fp"] for r in rows)
    dfn = sum(r["division_fn"] for r in rows)
    dj = summary["division_jaccard"]
    print(f"  division tp/fp/fn              {dtp}/{dfp}/{dfn}")
    print(f"  division_jaccard               {dj}")
    print(f"  predicted divisions in graphs  "
          f"{sum(g.num_divisions() for g in preds.values())}")
    print(f"  adj_edge_jaccard               {summary['adj_edge_jaccard']:.4f}")
    print(f"  score                          {summary['score']:.4f}")
    base = summary["adj_edge_jaccard"]
    for cand in (0.3, 0.5):
        print(f"    if divJ reached {cand}: score {base + 0.1*cand:.4f} "
              f"({0.1*cand/base:+.1%})")

    by_emb: dict[str, list] = defaultdict(list)
    for r in rows:
        by_emb[r["dataset"].split("_")[0]].append(r)
    print("\n  per embryo:", {e: round(summarise(v)["score"], 4)
                              for e, v in by_emb.items()})


if __name__ == "__main__":
    main()
