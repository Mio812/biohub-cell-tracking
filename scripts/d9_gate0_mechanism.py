#!/usr/bin/env python
"""D9 - does a wider pass-0 gate actually improve the motion estimate?

The gate split rests on one causal claim: pass 0 and the final pass want opposite
radii, so sharing one starves the consensus displacement, which widens residuals,
which makes the tight gate cut more true edges. That is a mechanism, and it is
cheap to test directly -- far cheaper than the 2 h full run that would price it.

Two reads, both fixed before the numbers:

    match rate   fraction of frame-t nodes that pass 0 pairs at all. If it is
                 already high at the shipping gate, there is nothing to starve
                 and the mechanism is dead regardless of anything downstream.
    consensus    |a + consensus - b| on GT-verified pairs only, i.e. d8's
    error        uncontaminated motion-model noise, as a function of gate0. This
                 is the quantity the split claims to improve.

    error falls materially with gate0  -> the split has headroom; run it full.
    error flat                         -> the split cannot help; drop it and stop
                                          treating 0.70 as provisional.

Deliberately one-sided in the hypothesis's favour: the real pass 0 starts from
motion-advected positions, and reproducing that needs the images. Starting from
raw positions makes pass 0 harder, so any benefit from widening shows up here at
least as large as it would in the real pipeline. A null result therefore
generalises; a positive one still needs the full run to price.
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
sys.path.insert(0, str(ROOT / "scripts"))

from biohub.data import SCALE_ARR, estimated_n_nodes, list_samples, read_gt  # noqa: E402
from biohub.link import _assign, _candidates  # noqa: E402
from d6_division_ceiling import load_graph  # noqa: E402

GATE_UM = 7.0
PAD = -1.0
NAN = float("nan")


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


def gt_pairs_for_frame(ge, match, la, lb):
    """GT edges whose two endpoints both matched a detection in this frame pair."""
    out = []
    for x, y in ge:
        mx, my = int(match[x]), int(match[y])
        if mx >= 0 and my >= 0 and mx in la and my in lb:
            out.append((la[mx], lb[my]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v2")
    ap.add_argument("--per-quartile", type=int, default=4)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--consensus-k", type=int, default=12)
    ap.add_argument("--ratios", type=float, nargs="+",
                    default=[0.70, 1.0, 1.5, 2.0, 3.0])
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    files = sorted(p.stem for p in args.graphs.glob("*.npz"))
    est = np.array([estimated_n_nodes(S[n].geff_path) for n in files])
    grp = np.digitize(est, np.quantile(est, [.25, .5, .75]))
    rng = np.random.default_rng(11)

    print("pass-0 gate as a multiple of median NN spacing. The shipping gate is")
    print("0.70 and today it serves both passes.")
    print()
    print(f"{'Q':<4}{'spacing':>9}{'frame pairs':>13}"
          + "".join(f"{'x' + format(r, 'g'):>10}" for r in args.ratios))

    err_rows: dict[float, list] = {r: [] for r in args.ratios}
    match_rows: dict[float, list] = {r: [] for r in args.ratios}

    for q in range(4):
        pool = [n for n, g in zip(files, grp) if g == q]
        pick = [pool[i] for i in rng.choice(
            len(pool), min(args.per_quartile, len(pool)), replace=False)]
        sp_all: list[float] = []
        n_pairs = 0
        mrate: dict[float, list] = {r: [] for r in args.ratios}

        for name in pick:
            g = load_graph(args.graphs / f"{name}.npz")
            pos = g.zyx * SCALE_ARR
            ids, tzyx, edges = read_gt(S[name].geff_path)
            order = {int(i): k for k, i in enumerate(ids)}
            ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                          dtype=np.int64).reshape(-1, 2)
            if not len(ge):
                continue
            gt_um = tzyx[:, 1:] * SCALE_ARR
            by_t = {int(t): np.flatnonzero(g.t == t) for t in np.unique(g.t)}

            match = np.full(len(tzyx), -1, dtype=np.int64)
            for t, idx in by_t.items():
                gi = np.flatnonzero(tzyx[:, 0] == t)
                if len(gi) and len(idx):
                    m = matched_gt(gt_um[gi], pos[idx])
                    ok = m >= 0
                    match[gi[ok]] = idx[m[ok]]

            ts = sorted(by_t)[:-1]
            step = max(1, len(ts) // args.frames)
            for t in ts[::step]:
                ai, bi = by_t.get(t), by_t.get(t + 1)
                if ai is None or bi is None or len(ai) < 20 or len(bi) < 20:
                    continue
                a_um, b_um = pos[ai], pos[bi]
                la = {int(n): k for k, n in enumerate(ai)}
                lb = {int(n): k for k, n in enumerate(bi)}
                truth = gt_pairs_for_frame(ge, match, la, lb)
                if len(truth) < 5:
                    continue
                d0, _ = cKDTree(a_um).query(a_um, k=2)
                sp = float(np.median(d0[:, 1]))
                sp_all.append(sp)
                n_pairs += 1

                for r in args.ratios:
                    pairs, dist = _candidates(a_um, b_um, r * sp)
                    m = _assign(dist, pairs, len(a_um), len(b_um), None)
                    rate = len(m) / max(len(a_um), 1)
                    mrate[r].append(rate)
                    if len(m) < args.consensus_k:
                        continue
                    src = a_um[m[:, 0]]
                    disp = b_um[m[:, 1]] - src
                    _, nb = cKDTree(src).query(
                        a_um, k=min(args.consensus_k, len(src)))
                    pred = a_um + disp[np.atleast_2d(nb)].mean(axis=1)
                    for ia, ib in truth:
                        err_rows[r].append(
                            float(np.linalg.norm(pred[ia] - b_um[ib])))
                    match_rows[r].append(rate)

        sp_med = float(np.median(sp_all)) if sp_all else NAN
        cells = "".join(
            f"{(np.mean(mrate[r]) if mrate[r] else NAN):>10.1%}"
            for r in args.ratios)
        print(f"Q{q + 1:<3}{sp_med:>9.2f}{n_pairs:>13}{cells}", flush=True)

    print()
    print(f"{'gate0':>8}{'match rate':>12}{'n err':>9}{'err p50':>10}"
          f"{'err p75':>10}{'err p90':>10}{'vs x0.70':>10}")
    base = None
    for r in args.ratios:
        e = np.asarray(err_rows[r])
        if not len(e):
            continue
        p50 = float(np.percentile(e, 50))
        if base is None:
            base = p50
        print(f"{r:>8.2f}{np.mean(match_rows[r]):>12.1%}{len(e):>9}"
              f"{p50:>10.3f}{np.percentile(e, 75):>10.3f}"
              f"{np.percentile(e, 90):>10.3f}{p50 / base - 1:>+10.1%}")

    print()
    print("A material fall in err p50 as gate0 widens is the split's mechanism.")
    print("Flat -> pass 0 was never starved, the coupling account is wrong, and")
    print("0.70 stops being provisional.")


if __name__ == "__main__":
    main()
