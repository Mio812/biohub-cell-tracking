#!/usr/bin/env python
"""D8 - residual measured only on links that reproduce a GT edge.

The residual percentiles we have are measured on the linker's *own* output, so
they are inflated by its own wrong links -- and the wrong-link rate is what
varies with density (2.9% at Q1, 17.4% at Q4, a 6x change). At Q4 the entire top
decile of residuals sits inside the wrong-link population, so `res_p90` and
`res_p99` there describe mistakes, not motion.

That contamination is enough to explain the whole tail trend (p90 2.67 -> 4.25,
p99 5.68 -> 7.41) without any real widening, and it makes two conclusions unsafe:

* "the Q4 gate at 6.03 um already cuts the tail of true edges at p99 7.41" --
  more likely it cuts the tail of wrong links, which is what it is for;
* any monitor or gate formula built on `res_p99`, since a wider gate makes more
  wrong links, which fattens the tail, which widens the gate again -- and
  widening costs 0.194 at Q4. The feedback runs the wrong way exactly where the
  score is worst.

So: restrict to links whose two endpoints match the two endpoints of a real GT
edge. That is the uncontaminated motion-model noise, and it is the only thing
that can adjudicate whether the gate is cutting signal or noise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import (  # noqa: E402
    SCALE_ARR, estimated_n_nodes, list_samples, read_gt,
)
from biohub.graph import TrackGraph  # noqa: E402

GATE_UM = 7.0
PAD = -1.0
FOV = 64 * 1.625 * 256 * 0.40625 * 256 * 0.40625


def spacing_of(cells_per_frame: float) -> float:
    lam = max(cells_per_frame, 1e-9) / FOV
    return float((3 * np.log(2) / (4 * np.pi * lam)) ** (1 / 3))


def matched_gt(gt_um: np.ndarray, det_um: np.ndarray) -> np.ndarray:
    """Index of the predicted node each GT node matches, -1 where unmatched."""
    out = np.full(len(gt_um), -1, dtype=np.int64)
    if not len(gt_um) or not len(det_um):
        return out
    d = np.linalg.norm(gt_um[:, None, :] - det_um[None, :, :], axis=2)
    inside = d <= GATE_UM
    if not inside.any():
        return out
    w = np.full(d.shape, PAD)
    w[inside] = 1.0 / (1.0 + d[inside])
    r, c = linear_sum_assignment(w, maximize=True)
    keep = w[r, c] > PAD
    out[r[keep]] = c[keep]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v2")
    ap.add_argument("--per-quartile", type=int, default=8)
    ap.add_argument("--consensus-k", type=int, default=12)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    files = sorted(p.stem for p in args.graphs.glob("*.npz"))
    est = np.array([estimated_n_nodes(S[n].geff_path) for n in files])
    grp = np.digitize(est, np.quantile(est, [.25, .5, .75]))
    rng = np.random.default_rng(5)
    store: dict[int, tuple] = {}
    # Edge Jaccard per quartile at the current best gate (ratio 0.70 run).
    edge_j = {0: 0.887, 1: 0.775, 2: 0.756, 3: 0.668}
    # Overall link precision per quartile, 1 - fp/(tp+fp), measured in D7.
    precision = {0: 0.971, 1: 0.935, 2: 0.893, 3: 0.826}

    print("Residual on GT-verified links only (uncontaminated motion noise),")
    print("against the same residual on all links (what we measured before).")
    print()
    print(f"{'Q':<4}{'spacing':>9}{'n_gt':>7}{'GT p50':>8}{'GT p90':>8}{'GT p99':>8}"
          f"{'all p90':>9}{'all p99':>9}{'gate':>7}{'gate/GTp99':>12}")

    for q in range(4):
        pool = [n for n, g in zip(files, grp) if g == q]
        pick = [pool[i] for i in rng.choice(len(pool),
                min(args.per_quartile, len(pool)), replace=False)]
        gt_res, all_res, cells = [], [], []
        for name in pick:
            z = np.load(args.graphs / f"{name}.npz")
            g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
            ids, tzyx, edges = read_gt(S[name].geff_path)
            order = {int(i): k for k, i in enumerate(ids)}
            ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                          dtype=np.int64).reshape(-1, 2)
            if not len(ge):
                continue
            cells.append(estimated_n_nodes(S[name].geff_path) / 100.0)
            pos = g.zyx * SCALE_ARR
            gt_um = tzyx[:, 1:] * SCALE_ARR
            by_t = {int(t): np.flatnonzero(g.t == t) for t in np.unique(g.t)}

            match = np.full(len(tzyx), -1, dtype=np.int64)
            for t, idx in by_t.items():
                gi = np.flatnonzero(tzyx[:, 0] == t)
                if len(gi) and len(idx):
                    m = matched_gt(gt_um[gi], pos[idx])
                    ok = m >= 0
                    match[gi[ok]] = idx[m[ok]]

            gt_pairs = {(int(match[a]), int(match[b])) for a, b in ge
                        if match[a] >= 0 and match[b] >= 0}

            stored = {}
            for u, v in g.edges:
                stored.setdefault(int(g.t[u]), []).append((int(u), int(v)))
            for t, pairs in stored.items():
                ai, bi = by_t.get(t), by_t.get(t + 1)
                if ai is None or bi is None or len(pairs) < args.consensus_k:
                    continue
                la = {int(n): k for k, n in enumerate(ai)}
                lb = {int(n): k for k, n in enumerate(bi)}
                m = np.array([[la[u], lb[v]] for u, v in pairs
                              if u in la and v in lb], dtype=np.int64)
                if len(m) < args.consensus_k:
                    continue
                a_um, b_um = pos[ai], pos[bi]
                src = a_um[m[:, 0]]
                disp = b_um[m[:, 1]] - src
                _, nb = cKDTree(src).query(a_um, k=min(args.consensus_k, len(src)))
                pred = a_um + disp[np.atleast_2d(nb)].mean(axis=1)
                for (u, v), (ia, ib) in zip(pairs, m):
                    r = float(np.linalg.norm(pred[ia] - b_um[ib]))
                    all_res.append(r)
                    if (u, v) in gt_pairs:
                        gt_res.append(r)

        gr, ar = np.asarray(gt_res), np.asarray(all_res)
        sp = spacing_of(float(np.median(cells))) if cells else float("nan")
        store[q] = (gr, ar, sp, edge_j[q])
        gate = 0.87 * sp
        p99 = np.percentile(gr, 99) if len(gr) else float("nan")
        print(f"Q{q+1:<3}{sp:>9.2f}{len(gr):>7}"
              f"{np.percentile(gr,50):>8.2f}{np.percentile(gr,90):>8.2f}{p99:>8.2f}"
              f"{np.percentile(ar,90):>9.2f}{np.percentile(ar,99):>9.2f}"
              f"{gate:>7.2f}{gate/max(p99,1e-9):>12.2f}", flush=True)

    print()
    print("d* read from the metric, not scanned. A candidate link is worth making")
    print("only when P(correct) > J/(1+J): a wrong link costs two denominator units")
    print("(an FP plus the FN it displaces) while no link costs one. P(correct|d) is")
    print("the GT-verified residual density over the all-link residual density, both")
    print("of which are already collected above.")
    print()
    print(f"{'Q':<4}{'J':>7}{'thresh':>8}{'d*':>7}{'spacing':>9}{'d*/spacing':>12}")
    ratios = []
    for q in range(4):
        gr, ar, sp, J = store[q]
        if not len(gr) or not len(ar):
            continue
        hi = max(float(np.percentile(ar, 99.5)), 1e-6)
        bins = np.linspace(0, hi, 40)
        hg, _ = np.histogram(gr, bins=bins)
        ha, _ = np.histogram(ar, bins=bins)
        # hg/ha is NOT P(correct | d): the GT-verified set only covers links that
        # reproduce a *labelled* edge, and labels cover ~0.6% of cells, so the raw
        # ratio sits near 0.006 everywhere and crosses any sensible threshold in
        # the first bin. It has the right shape and the wrong scale.
        #
        # Fix the scale with a quantity we have measured: the overall precision of
        # this quartile, 1 - fp/(tp+fp). Normalise the curve so its all-link
        # weighted mean equals that. This assumes labelling is independent of the
        # residual given correctness, which is the same assumption already made
        # everywhere else that treats the labelled subset as representative.
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.where(ha > 0, hg / np.maximum(ha, 1), np.nan)
        w = ha.astype(float)
        m = np.isfinite(raw) & (w > 0)
        mean_raw = float((raw[m] * w[m]).sum() / max(w[m].sum(), 1e-9))
        pc = raw * (precision[q] / max(mean_raw, 1e-12))
        thr = J / (1.0 + J)
        centres = 0.5 * (bins[1:] + bins[:-1])
        dstar = float("nan")
        for c, v in zip(centres, pc):
            if v == v and v < thr:
                dstar = float(c)
                break
        ratios.append(dstar / sp if dstar == dstar else float("nan"))
        print(f"Q{q+1:<3}{J:>7.3f}{thr:>8.3f}{dstar:>7.2f}{sp:>9.2f}"
              f"{dstar / sp if dstar == dstar else float('nan'):>12.3f}")
    r = np.asarray([x for x in ratios if x == x])
    if len(r) > 1:
        print()
        print(f"d*/spacing spread: {r.min():.3f} to {r.max():.3f}")
        print("Close together -> one ratio is the right form, and this is its value.")
        print("Far apart      -> the ratio itself should track density, not be fixed.")

    print()
    print("gate/GTp99 >= 1 at Q4 -> the gate clears real motion and is cutting wrong")
    print("links, so the earlier alarm was self-inflicted. < 1 -> it really is")
    print("clipping true edges, and the trade against competitors is deliberate.")


if __name__ == "__main__":
    main()
