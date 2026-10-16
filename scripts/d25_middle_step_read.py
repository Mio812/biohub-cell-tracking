#!/usr/bin/env python
"""D25 - read the middle step against its registered rule, not against the score alone.

Takes two `run_track.py` records (baseline, candidate) and prints, in this order:

1. the registered-rule row the paired score delta falls in
2. the decomposition the rule says not to summarise away: edge_jaccard, the
   node-count ratio, adj_edge_jaccard, division_jaccard with tp/fp/fn
3. the credibility check that runs whichever way the result came out: the
   per-sample node ratio of the candidate against the harness budget it was
   supposed to reproduce (D23: 0.958 at thr 0.99, 1.187 at thr 0.50). If the
   downstream's counts disagree with the harness's, the frame cap is firing on
   the new detector's distribution and the run is not the unchanged downstream
   it claims to be
4. the travel test: does edgeJ move, and on how many samples
5. the per-embryo split

`compare.py` supplies the paired bootstrap CI and the density quartiles; this
does not repeat them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RULE = [(0.02, "the front end pays with nothing re-swept; the surviving three "
               "constants are an optimisation and the detector swap is the main line"),
        (0.0, "it pays, but the downstream leaves most of +0.10 recall on the table; "
              "re-sweeping link gate / min_span / division cap-lambda is the prerequisite"),
        (-9.0, "the recall does not convert through our downstream as-is; decompose "
               "before deciding -- most likely the node term or fp")]


def load(p: Path):
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = {r["dataset"]: r for r in d["rows"]}
    return d, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--harness-budget", type=float, default=None,
                    help="N/N_true the detection harness measured at this threshold")
    args = ap.parse_args()

    A, ra = load(args.baseline)
    B, rb = load(args.candidate)
    names = sorted(set(ra) & set(rb))
    sa, sb = A["summary"], B["summary"]
    d_score = sb["score"] - sa["score"]

    print(f"{A['tag']}  ->  {B['tag']}   ({len(names)} paired samples)")
    prov = B.get("provenance", {}).get("detections_source", {})
    if prov:
        print(f"candidate detections: {prov.get('dir')}  thr {prov.get('det_threshold')}"
              f"  weights {str(prov.get('provenance', {}).get('weights_sha256', '?'))[:16]}")
    print()
    print("1. registered rule")
    row = next(txt for lo, txt in RULE if d_score >= lo)
    print(f"   paired score delta {d_score:+.4f}  ->  {row}")
    print()
    print("2. decomposition (pooled)")
    for k in ("edge_jaccard", "adj_edge_jaccard", "node_recall", "division_jaccard",
              "division_tp", "division_fp", "division_fn", "score"):
        va, vb = sa.get(k), sb.get(k)
        if isinstance(va, float):
            print(f"   {k:18s} {va:8.4f} -> {vb:8.4f}   {vb - va:+.4f}")
        else:
            print(f"   {k:18s} {va:8} -> {vb:8}")
    # rows store the EXCESS ratio (N_pred - N_true) / N_true, centred at 0;
    # the harness reports N_pred / N_true. Convert once, here.
    nra = 1.0 + np.array([ra[n]["total_node_ratio"] for n in names])
    nrb = 1.0 + np.array([rb[n]["total_node_ratio"] for n in names])
    print(f"   {'N/N_true (mean)':18s} {nra.mean():8.3f} -> {nrb.mean():8.3f}")
    print(f"   {'N/N_true (median)':18s} {np.median(nra):8.3f} -> {np.median(nrb):8.3f}")
    print()
    print("3. credibility check: candidate per-sample node ratio vs the harness budget")
    q = np.percentile(nrb, [5, 25, 50, 75, 95])
    print(f"   p5 {q[0]:.3f}  p25 {q[1]:.3f}  median {q[2]:.3f}  p75 {q[3]:.3f}  p95 {q[4]:.3f}"
          f"   max {nrb.max():.3f}")
    if args.harness_budget is not None:
        off = abs(np.median(nrb) - args.harness_budget)
        print(f"   harness said {args.harness_budget:.3f}; downstream median is {np.median(nrb):.3f}"
              f"  ({off:+.3f})  ->  "
              + ("consistent: the frame cap is not reshaping their distribution"
                 if off < 0.08 else
                 "DISAGREES: something downstream is firing on their distribution; "
                 "this is not the unchanged downstream"))
    print()
    print("4. travel test")
    ea = np.array([ra[n]["edge_jaccard"] for n in names])
    eb = np.array([rb[n]["edge_jaccard"] for n in names])
    de = eb - ea
    print(f"   edgeJ moves on {int((de > 0).sum())}/{len(names)} samples "
          f"(down on {int((de < 0).sum())}); mean {de.mean():+.4f}, median {np.median(de):+.4f}")
    if de.sum() > 0.05:
        print(f"   share of the pooled edgeJ gain carried by the top 10 samples: "
              f"{np.sort(de)[-10:].sum() / de.sum():.0%}")
    else:
        print("   top-10 share: n/a (no pooled edgeJ gain to apportion)")
    print()
    print("5. per-embryo score")
    for e in sorted(A["per_embryo"]):
        print(f"   {e}  {A['per_embryo'][e]:.4f} -> {B['per_embryo'][e]:.4f}"
              f"   {B['per_embryo'][e] - A['per_embryo'][e]:+.4f}")


if __name__ == "__main__":
    main()
