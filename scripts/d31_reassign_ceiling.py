#!/usr/bin/env python
"""D31 - can a fork-module reassignment recover stolen daughters without V2's false forks?

D29/D30: 48 of 130 detectable divisions lose their second daughter to a real
neighbour C whose 1-to-1 link C -> D2 (about 3 um) beats the parent's P -> D2.
A reassignment -- break C -> D2, fork P -> D2 -- would return the division and
correct an fp/fn pair in the edge term. D6's V2 pool admitted every linked node
as a candidate and produced 669 false forks at cap 3 for no gain, so the
question is whether a discriminator separates the stolen daughters from
ordinary linked neighbours.

Candidates: every edge (u -> v) in the graph, every node w at t(v) that is
linked from some C != u and lies inside the parent gate of u and the sister
gate of v. Features per candidate (all geometric, no labels):

    sym       |d(u,w) - d(u,v)| / mean            the module's symmetry term
    contest   d(C,w) / d(u,w)                    how much closer the thief is
    excess    d(u,w) + d(u,v) - d(v,w)            triangle slack: daughters of one
                                                 parent sit on either side of it
    born      d(C,w) - median displacement of C's track   did w appear where C was

True cases: the stolen second daughters of D29 (u = matched parent, w = matched
daughter). Everything else is a false candidate. What is reported, and the
rule registered before running:

    tail capture at cap 10 per sample on the best single feature: of the 48
    true cases, how many rank in their sample's top 10, and how many false
    candidates come with them.

    >= 25 true in the top 10 with false <= 300 across the set  -> build V3
    true < 12 at any cap                                        -> closed
    between                                                     -> price it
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

GATE_UM = 7.0
PARENT_GATE = 12.0
SISTER_GATE = 16.0


def matched(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
    out = np.full(len(gt), -1, np.int64)
    if not len(gt) or not len(det):
        return out
    d = np.linalg.norm(gt[:, None, :] - det[None, :, :], axis=2)
    ins = d <= GATE_UM
    if not ins.any():
        return out
    w = np.full(d.shape, -1.0)
    w[ins] = 1.0 / (1.0 + d[ins])
    r, c = linear_sum_assignment(w, maximize=True)
    k = w[r, c] > -1.0
    out[r[k]] = c[k]
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1.0
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v15_t099")
    ap.add_argument("--cap", type=int, default=10)
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    feats: dict[str, list[float]] = {k: [] for k in ("sym", "contest", "excess", "born")}
    labels: list[int] = []
    sample_of: list[int] = []
    n_true_total = 0

    for si, gp in enumerate(sorted(args.graphs.glob("*.npz"))):
        z = np.load(gp)
        g = TrackGraph(z["tzyx"].astype(float), z["edges"].astype(np.int64))
        if g.num_edges == 0:
            continue
        ids, tzyx, edges = read_gt(S[gp.stem].geff_path)
        order = {int(i): k for k, i in enumerate(ids)}
        ge = np.array([[order[int(a)], order[int(b)]] for a, b in edges], np.int64).reshape(-1, 2)
        succ: dict[int, list[int]] = {}
        for a, b in ge:
            succ.setdefault(int(a), []).append(int(b))
        divs = [(int(p), kids[:2]) for p, kids in succ.items() if len(kids) >= 2]

        pos = g.zyx * SCALE_ARR
        t = g.t
        gt_um = tzyx[:, 1:] * SCALE_ARR
        m = np.full(len(tzyx), -1, np.int64)
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = matched(gt_um[gi], pos[idx])
                ok = mm >= 0
                m[gi[ok]] = idx[mm[ok]]

        out_edges: dict[int, list[int]] = {}
        in_from: dict[int, int] = {}
        for a, b in g.edges:
            out_edges.setdefault(int(a), []).append(int(b))
            in_from[int(b)] = int(a)

        # per-track median displacement, for the "born where C was" feature
        disp: dict[int, float] = {}
        for a, b in g.edges:
            disp[int(a)] = float(np.linalg.norm(pos[b] - pos[a]))
        med_disp = float(np.median(list(disp.values()))) if disp else 3.0

        true_pairs: set[tuple[int, int]] = set()
        for p, kids in divs:
            if m[p] < 0 or any(m[k] < 0 for k in kids):
                continue
            P = int(m[p]); D = [int(m[k]) for k in kids]
            linked = [d for d in D if d in out_edges.get(P, [])]
            if len(linked) != 1:
                continue
            d2 = D[0] if D[1] == linked[0] else D[1]
            if d2 in in_from and in_from[d2] != P:
                true_pairs.add((P, d2))
        n_true_total += len(true_pairs)

        by_t: dict[int, np.ndarray] = {int(tv): np.flatnonzero(t == tv) for tv in np.unique(t)}
        for u, v in g.edges:
            u, v = int(u), int(v)
            cand = by_t.get(int(t[v]))
            if cand is None:
                continue
            duw = np.linalg.norm(pos[cand] - pos[u], axis=1)
            dvw = np.linalg.norm(pos[cand] - pos[v], axis=1)
            duv = float(np.linalg.norm(pos[v] - pos[u]))
            sel = (duw <= PARENT_GATE) & (dvw <= SISTER_GATE) & (duw > 0)
            for w, d1, d2_ in zip(cand[sel], duw[sel], dvw[sel]):
                w = int(w)
                if w == v or w not in in_from or in_from[w] == u:
                    continue          # orphans belong to the existing pool; only stolen nodes here
                C = in_from[w]
                dcw = float(np.linalg.norm(pos[w] - pos[C]))
                feats["sym"].append(abs(d1 - duv) / max(0.5 * (d1 + duv), 1e-6))
                feats["contest"].append(dcw / max(d1, 1e-6))
                feats["excess"].append(d1 + duv - float(d2_))
                feats["born"].append(dcw - med_disp)
                labels.append(int((u, w) in true_pairs))
                sample_of.append(si)

    y = np.asarray(labels, bool)
    sid = np.asarray(sample_of)
    print(f"{len(y)} stolen-node candidates across the set; {int(y.sum())} are true second daughters "
          f"(D29 counted {n_true_total} stolen)")
    print()
    print("feature      AUC (lower value = more division-like)   tail capture at cap"
          f" {args.cap}/sample: true / false")
    for k, v in feats.items():
        a = np.asarray(v, float)
        # lower is better for sym, contest, born(abs); for excess higher slack is more suspicious -> use -excess
        score = -a if k == "excess" else (np.abs(a) if k == "born" else a)
        A = 1.0 - auc(score[y], score[~y])       # AUC of the true class ranking LOWER
        tp = fp = 0
        for s_ in np.unique(sid):
            idx = np.flatnonzero(sid == s_)
            top = idx[np.argsort(score[idx])[: args.cap]]
            tp += int(y[top].sum()); fp += int((~y[top]).sum())
        print(f"  {k:10s} {A:6.3f}                                   {tp:3d} / {fp}")
    print()
    print("registered: >= 25 true in the top 10 with false <= 300 -> build V3;  true < 12 at any cap -> closed;  between -> price")


if __name__ == "__main__":
    main()
