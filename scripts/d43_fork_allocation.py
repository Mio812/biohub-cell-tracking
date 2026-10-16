#!/usr/bin/env python
"""D43 - is the fork budget's *allocation* wrong, now that gap-1 ships?

The budget is a fixed 10 second-daughter edges per sample while the pools those
10 are drawn from differ several-fold, and gap closing consumes track heads --
exactly the fork module's pool -- so shipping gap-1 cut it further. That is a
flagged exposure in the audit, not a settled constant.

`division_jaccard` is **micro-averaged**: the official `summarise` sums tp/fp/fn
across all samples and takes one Jaccard. So the metric has no per-sample
structure at all, and an equal-count-per-sample budget is not something the
metric asks for -- it is an arbitrary allocation. The optimum under
`J = tp / (n_gt + fp)` is a single global quality cut; a pool-proportional
budget is the cheap approximation of one.

But a proportional budget already lost once (+0.002 against +0.0087 for the
fixed count), and there is an obvious reason it would: pool size may be large
because a sample is *fragmented*, not because it has more divisions. Moving
budget toward big pools then moves it toward false positives.

So the question that decides whether a scoring run is worth 33 GPU minutes is
free arithmetic on graphs already on disk plus the scored rows:

    does pool size predict true divisions, or does it predict fragmentation?

Everything here is read from the shipping run's own saved graphs, so it is a
statement about the configuration that would actually change.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    d = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v24_dog_gap")
    ap.add_argument("--record", type=Path, default=ROOT / "work/preds/v24_dog_gap.json")
    ap.add_argument("--budget", type=int, default=10)
    args = ap.parse_args()

    rows = {r["dataset"]: r for r in json.load(open(args.record))["rows"]}

    rec = []
    for f in sorted(args.graphs.glob("*.npz")):
        name = f.stem
        r = rows.get(name)
        if r is None:
            continue
        d = np.load(f)
        n = len(d["tzyx"])
        e = d["edges"]
        indeg = np.bincount(e[:, 1], minlength=n)
        outdeg = np.bincount(e[:, 0], minlength=n)
        # at most one fork per parent, and the linker is a bipartite assignment,
        # so every out-degree-2 node is exactly one fork the module added
        n_fork = int((outdeg == 2).sum())
        # a fork target had in-degree 0 when the module ran; add them back to
        # recover the pool the module actually chose from
        pool = int((indeg == 0).sum()) + n_fork
        n_true = (r["num_pred_nodes"] / r["total_node_ratio"]
                  if r["total_node_ratio"] else float("nan"))
        rec.append(dict(
            name=name, pool=pool, n_fork=n_fork, nodes=n, edges=len(e),
            n_true=n_true,
            tp=r["division_tp"], fp=r["division_fp"],
            gt_div=r["division_tp"] + r["division_fn"],
            frag=pool / max(n, 1),
        ))

    P = np.array([x["pool"] for x in rec], dtype=float)
    F = np.array([x["n_fork"] for x in rec], dtype=float)
    TP = np.array([x["tp"] for x in rec], dtype=float)
    FP = np.array([x["fp"] for x in rec], dtype=float)
    GT = np.array([x["gt_div"] for x in rec], dtype=float)
    NT = np.array([x["n_true"] for x in rec], dtype=float)
    FR = np.array([x["frag"] for x in rec], dtype=float)

    print(f"{len(rec)} samples from {args.graphs.name}\n")
    print(f"fork pool          median {np.median(P):8.0f}   "
          f"p10 {np.percentile(P,10):.0f}  p90 {np.percentile(P,90):.0f}  "
          f"ratio p90/p10 {np.percentile(P,90)/max(np.percentile(P,10),1):.1f}x")
    print(f"forks placed       median {np.median(F):8.0f}   "
          f"budget-limited (=={args.budget}) on {int((F>=args.budget).sum())}/{len(rec)}"
          f"   placed 0 on {int((F==0).sum())}")
    print(f"budget share 10/pool  median {np.median(args.budget/np.maximum(P,1)):.4f}   "
          f"p10 {np.percentile(args.budget/np.maximum(P,1),10):.4f}  "
          f"p90 {np.percentile(args.budget/np.maximum(P,1),90):.4f}")
    print(f"\ntotals: forks {int(F.sum())}   div tp {int(TP.sum())}   "
          f"fp {int(FP.sum())}   GT divisions {int(GT.sum())}")

    print("\n--- what does pool size predict? (Spearman over samples) ---")
    print(f"  pool  vs GT divisions      {spearman(P, GT):+.3f}   <- the case FOR proportional")
    print(f"  pool  vs true cell count   {spearman(P, NT):+.3f}")
    print(f"  pool  vs fragmentation     {spearman(P, FR):+.3f}   <- the case AGAINST")
    print(f"  true cells vs GT divisions {spearman(NT, GT):+.3f}   (the honest size proxy)")
    print(f"  pool  vs fork tp           {spearman(P, TP):+.3f}")
    print(f"  pool  vs fork fp           {spearman(P, FP):+.3f}")

    ok = (TP + FP) > 0
    prec = TP[ok] / (TP[ok] + FP[ok])
    print(f"\n--- fork precision against pool, on the {int(ok.sum())} samples that placed any ---")
    print(f"  pool vs fork precision     {spearman(P[ok], prec):+.3f}")
    q = np.quantile(P[ok], [0, .25, .5, .75, 1.0])
    print(f"  {'pool quartile':>16}{'n':>5}{'forks':>8}{'tp':>6}{'fp':>7}{'precision':>11}")
    for i in range(4):
        m = (P[ok] >= q[i]) & (P[ok] <= q[i + 1] if i == 3 else P[ok] < q[i + 1])
        if not m.any():
            continue
        t, f_ = TP[ok][m].sum(), FP[ok][m].sum()
        print(f"  {q[i]:7.0f}-{q[i+1]:<8.0f}{int(m.sum()):>5}"
              f"{int(F[ok][m].sum()):>8}{int(t):>6}{int(f_):>7}"
              f"{t/max(t+f_,1):>11.3f}")

    # the reallocation at CONSTANT total, so it adds no new absolute constant:
    # alpha is fixed by the budget already shipped and the pools observed
    alpha = F.sum() / P.sum()
    prop = np.clip(np.round(alpha * P), 0, None)
    print(f"\n--- constant-total reallocation, alpha = {alpha:.5f} = {int(F.sum())} / {int(P.sum())} ---")
    print(f"  proportional budget       median {np.median(prop):.0f}  "
          f"p10 {np.percentile(prop,10):.0f}  p90 {np.percentile(prop,90):.0f}")
    moved = np.abs(prop - F).sum() / 2
    print(f"  forks moved between samples: {moved:.0f} of {int(F.sum())} "
          f"({moved/max(F.sum(),1):.1%})")
    print(f"  samples that would get 0:    {int((prop==0).sum())}")

    print("\nREGISTERED before the numbers: a scoring run is worth 33 GPU minutes only if")
    print("pool predicts GT divisions at least as well as it predicts fragmentation, AND")
    print("fork precision does not fall with pool. If precision falls with pool, proportional")
    print("allocation moves budget toward false positives and the fixed count is right --")
    print("which would also explain the +0.002 vs +0.0087 the percentile form scored before.")


if __name__ == "__main__":
    main()
