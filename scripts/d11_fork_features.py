#!/usr/bin/env python
"""D11 - which feature, if any, separates a real division from a fork candidate?

Direction 1 is "rank the candidates better". Before writing a ranker, measure
whether the signal it would need exists. The candidate set is fixed by the
generator, so every reachable true division is in it and so are ~2000 false ones
per sample; the only question is whether any feature orders them.

Two findings constrain what to test:

* **Persistence is already spent.** `min_track_span=3` runs *before* the fork
  step, so every `w` in the orphan pool is already on a track of >= 3 frames.
  The one non-geometric signal this project has proven (span filtering) has no
  discriminative power left at this point in the pipeline. Measured here anyway,
  because "it should be exhausted" is a prediction, not a result.
* **Sister separation is already known not to help** as a static distance
  (net +0.0034 with it against +0.0035 without). Its time derivative is a
  different quantity: after a division the two daughters separate, then travel
  with the tissue, so `d(sister)/dt` should be characteristically positive for a
  real pair and unsigned for a spurious one.

Reading rule, fixed before the numbers: AUC is over reachable true divisions
against all other candidates in the same samples.

    every feature AUC < 0.60   -> the candidate set carries no orderable signal,
                                  direction 1 is capped near where it already is,
                                  and the `g` bucket is not a ranking problem
    some feature AUC > 0.70    -> worth building; that feature is the ranker
    the current cost AUC       -> the bar to beat; anything below it is noise
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE_ARR, list_samples, read_gt  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402

PAR_UM, SIS_UM = 12.0, 16.0
GT_PAR, GT_SIS = 5.75, 10.57


def matched(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
    out = np.full(len(gt), -1, np.int64)
    if not len(gt) or not len(det):
        return out
    d = np.linalg.norm(gt[:, None, :] - det[None, :, :], axis=2)
    ins = d <= 7.0
    if not ins.any():
        return out
    w = np.full(d.shape, -1.0)
    w[ins] = 1.0 / (1.0 + d[ins])
    r, c = linear_sum_assignment(w, maximize=True)
    k = w[r, c] > -1.0
    out[r[k]] = c[k]
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank-based AUC; NaNs dropped. 0.5 is chance, <0.5 means inverted."""
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    rk = np.argsort(np.argsort(allv)) + 1.0
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v6")
    ap.add_argument("--max-neg-per-sample", type=int, default=400)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    names = ["cost (shipped)", "d parent->w", "d parent->v", "d sister",
             "symmetry", "parent track len before t", "w track len after t",
             "d(sister)/dt", "parent out-degree > 1"]
    P: list[list[float]] = [[] for _ in names]
    N: list[list[float]] = [[] for _ in names]
    n_true = n_cand = 0
    par_term_true = par_term_false = 0

    for p in sorted(args.graphs.glob("*.npz")):
        z = np.load(p)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_edges == 0:
            continue
        ids, tzyx, edges = read_gt(S[p.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges],
                      np.int64).reshape(-1, 2)
        if not len(ge):
            continue
        succ: dict[int, list[int]] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
        src, cnt = np.unique(ge[:, 0], return_counts=True)
        divs = set(int(x) for x in src[cnt >= 2])

        pos = g.zyx * SCALE_ARR
        t = g.t
        gt = tzyx[:, 1:] * SCALE_ARR
        m = np.full(len(tzyx), -1, np.int64)
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = matched(gt[gi], pos[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]

        indeg = np.zeros(g.num_nodes, np.int64)
        np.add.at(indeg, g.edges[:, 1], 1)
        outdeg = np.zeros(g.num_nodes, np.int64)
        np.add.at(outdeg, g.edges[:, 0], 1)
        nxt = {int(a): int(b) for a, b in g.edges}
        prv = {int(b): int(a) for a, b in g.edges}
        ex = {(int(a), int(b)) for a, b in g.edges}

        # (u, w) pairs that reproduce a real division, from the matching.
        truth = set()
        for d in divs:
            kids = succ[d][:2]
            if m[d] < 0 or any(m[k] < 0 for k in kids):
                continue
            u = int(m[d])
            w1, w2 = int(m[kids[0]]), int(m[kids[1]])
            for a, b in ((w1, w2), (w2, w1)):
                if (u, a) in ex:
                    truth.add((u, b))

        def back(node: int, cap: int = 12) -> int:
            k = 0
            while node in prv and k < cap:
                node = prv[node]; k += 1
            return k

        def fwd(node: int, cap: int = 12) -> int:
            k = 0
            while node in nxt and k < cap:
                node = nxt[node]; k += 1
            return k

        pool = {int(tv): np.flatnonzero((t == tv) & (indeg == 0))
                for tv in np.unique(t)}
        rng = np.random.default_rng(len(p.stem))
        rows: list[tuple] = []
        for u, v in g.edges:
            c = pool.get(int(t[v]))
            if c is None or not len(c):
                continue
            du = np.linalg.norm(pos[c] - pos[u], axis=1)
            dv = np.linalg.norm(pos[c] - pos[v], axis=1)
            dpv = float(np.linalg.norm(pos[v] - pos[u]))
            sel = (du <= PAR_UM) & (dv <= SIS_UM) & (du > 0)
            for w, d1, d2 in zip(c[sel], du[sel], dv[sel]):
                w = int(w)
                if w == int(v) or (int(u), w) in ex:
                    continue
                sym = abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
                cost = sym + abs(0.5 * (d1 + dpv) - GT_PAR) / GT_PAR
                # sister separation one frame on, where both branches continue
                nv, nw = nxt.get(int(v)), nxt.get(w)
                dsdt = (float(np.linalg.norm(pos[nv] - pos[nw])) - d2
                        if nv is not None and nw is not None else float("nan"))
                rows.append((int(u), w, cost, d1, dpv, d2, sym,
                             back(int(u)), fwd(w), dsdt,
                             float(outdeg[int(u)] > 1)))
        if not rows:
            continue
        lab = np.array([(r[0], r[1]) in truth for r in rows])
        n_true += int(lab.sum()); n_cand += len(rows)
        keep = np.flatnonzero(~lab)
        if len(keep) > args.max_neg_per_sample:
            keep = rng.choice(keep, args.max_neg_per_sample, replace=False)
        for i in np.flatnonzero(lab):
            for j in range(len(names)):
                P[j].append(rows[i][2 + j])
            par_term_true += int(rows[i][7] > 0 and nxt.get(rows[i][0]) is not None)
        for i in keep:
            for j in range(len(names)):
                N[j].append(rows[i][2 + j])
            par_term_false += int(rows[i][7] > 0 and nxt.get(rows[i][0]) is not None)

    print(f"reachable true divisions in the candidate set: {n_true}")
    print(f"total fork candidates generated:               {n_cand}")
    print(f"negatives sampled for the comparison:          {len(N[0])}")
    print()
    print(f"{'feature':<30}{'AUC':>8}{'true mean':>12}{'false mean':>12}")
    for j, nm in enumerate(names):
        pv, nv = np.asarray(P[j], float), np.asarray(N[j], float)
        a = auc(pv, nv)
        # the shipped cost is minimised, so invert it to read as a score
        shown = 1 - a if j == 0 else a
        print(f"{nm:<30}{shown:>8.3f}{np.nanmean(pv):>12.3f}{np.nanmean(nv):>12.3f}")
    print()
    print("the shipped cost is shown inverted (it is minimised, not maximised),")
    print("so every row reads the same way: 0.5 is chance, higher is better.")


if __name__ == "__main__":
    main()
