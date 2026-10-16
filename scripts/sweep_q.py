#!/usr/bin/env python
"""D3 - sweep the detection operating point against the *real* metric.

No recall^2 proxy anywhere: earlier reasoning used it to derive a "0.75 ceiling",
which is not admissible because it ignores linking accuracy. Every row here comes
from running the full pipeline and scoring it with the exact competition metric.

The decision column is `edge_jaccard`. With alpha = 0.1 the node-count penalty
moves the optimum by ~2%, so `adj_edge_jaccard` is nearly co-optimal and is shown
only for reference. The embryo split is printed because the test set is
embryo-disjoint and a pooled number hides the generalisation question.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import estimated_n_nodes, list_samples  # noqa: E402
from biohub.pipeline import TrackConfig, track_sample  # noqa: E402
from biohub.score import score_run, summarise  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-embryo", type=int, default=3)
    ap.add_argument("--quantiles", type=str, default="0.70,0.80,0.90")
    ap.add_argument("--peak-modes", type=str, default="projection")
    ap.add_argument("--threshold-basis", type=str, default="peaks")
    ap.add_argument("--include", type=str, default="",
                    help="comma-separated sample names to force into the set")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "work/preds/sweep_q.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    by: dict[str, list] = defaultdict(list)
    for s in list_samples(ROOT / "data/train"):
        by[s.embryo].append(s)
    pick = [
        by[e][i] for e in sorted(by)
        for i in rng.choice(len(by[e]), args.per_embryo, replace=False)
    ]
    if args.include:
        names = {s.name: s for e in by for s in by[e]}
        have = {s.name for s in pick}
        for nm in args.include.split(","):
            if nm in names and nm not in have:
                pick.append(names[nm])
    print(f"{len(pick)} samples: " + ", ".join(s.name for s in pick), flush=True)

    combos = [
        (mode, float(q))
        for mode in args.peak_modes.split(",")
        for q in args.quantiles.split(",")
    ]

    results = []
    for mode, q in combos:
        cfg = TrackConfig()
        cfg.response_quantile = q
        cfg.peak_mode = mode
        cfg.threshold_basis = args.threshold_basis

        preds, t0 = {}, time.time()
        for s in pick:
            preds[s.name] = track_sample(s.zarr_path, cfg)
        dt = time.time() - t0

        summary, rows = score_run(preds, ROOT / "data/train")
        by_emb: dict[str, list] = defaultdict(list)
        for r in rows:
            by_emb[r["dataset"].split("_")[0]].append(r)
        emb = {e: summarise(rs)["score"] for e, rs in by_emb.items()}
        spread = max(emb.values()) - min(emb.values()) if len(emb) > 1 else float("nan")
        ratio = float(np.mean([
            preds[s.name].num_nodes / estimated_n_nodes(s.geff_path) for s in pick
        ]))

        rec = {
            "mode": mode, "q": q,
            "n_pred_over_n_true": ratio,
            "node_recall": summary["node_recall"],
            "edge_tp": int(sum(r["edge_tp"] for r in rows)),
            "edge_fp": int(sum(r["edge_fp"] for r in rows)),
            "edge_fn": int(sum(r["edge_fn"] for r in rows)),
            "edge_jaccard": summary["edge_jaccard"],
            "adj_edge_jaccard": summary["adj_edge_jaccard"],
            "division_jaccard": summary["division_jaccard"],
            "score": summary["score"],
            "per_embryo": emb, "embryo_spread": spread,
            "sec_per_sample": dt / len(pick),
        }
        results.append(rec)
        print(f"{mode:<11} q={q:<5} edgeJ={rec['edge_jaccard']:.4f} "
              f"adjJ={rec['adj_edge_jaccard']:.4f} recall={rec['node_recall']:.4f} "
              f"N/Nt={ratio:.2f} spread={spread:.4f} "
              f"{rec['sec_per_sample']:.0f}s/sample", flush=True)

    hdr = (f"{'mode':<12}{'q':>5}{'N/Nt':>7}{'recall':>8}{'tp':>7}{'fp':>7}{'fn':>7}"
           f"{'edgeJ':>8}{'adjJ':>8}{'divJ':>7}{'score':>8}"
           f"{'44b6':>8}{'6bba':>8}{'spr':>7}")
    print("")
    print(hdr)
    for e in results:
        pe = e["per_embryo"]
        dj = e["division_jaccard"]
        dj = 0.0 if dj != dj else dj
        print(f"{e['mode']:<12}{e['q']:>5}{e['n_pred_over_n_true']:>7.2f}"
              f"{e['node_recall']:>8.4f}{e['edge_tp']:>7d}{e['edge_fp']:>7d}"
              f"{e['edge_fn']:>7d}{e['edge_jaccard']:>8.4f}"
              f"{e['adj_edge_jaccard']:>8.4f}{dj:>7.3f}{e['score']:>8.4f}"
              f"{pe.get('44b6', float('nan')):>8.4f}"
              f"{pe.get('6bba', float('nan')):>8.4f}{e['embryo_spread']:>7.3f}")

    best = max(results, key=lambda r: r["edge_jaccard"])
    print("")
    print(f"best by edge_jaccard: {best['mode']} q={best['q']} "
          f"({best['edge_jaccard']:.4f})")
    print("Ship on the embryo split, not the pooled number: the test set is "
          "embryo-disjoint, so prefer a setting whose two embryos agree.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
