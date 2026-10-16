#!/usr/bin/env python
"""D46 - price a safe-division veto on OUR pipeline before building it.

The shared public stack measured its whole division channel at 0.020 on the real
leaderboard (on vs off, byte-identical otherwise). That is their candidate
generator and their veto. On ours, the arithmetic of a veto that only deletes
false forks is bounded and small:

    divJ = tp / (n_gt + fp) = 20 / (151 + 87) = 0.0840
    every fp gone, no tp lost:  20 / 151 = 0.1325  ->  score +0.0048

A veto is worth more than that only if the slots it frees are refilled by true
divisions that exist in the candidate list and were outranked -- D29's
"orphan/outranked" bucket, which on the shipping graphs is **51 of 119
detectable** (v24). So the value hangs on two numbers this script measures on
the cached graphs, CPU, minutes:

  1. where those 51 rank inside their own sample's candidate list -- a true
     daughter at rank 12 is recovered by freeing two slots; at rank 200 no veto
     short of perfect reaches her;
  2. whether the one geometric test that is NOT already in the ranking cost --
     mutual nearest neighbour between parent and second daughter -- separates
     those 51 from the forks the module actually placed. Symmetry and
     separation rate (dsdt) are already terms of the cost; a hard gate on a
     quantity already ranked has been measured here once (`use_sister`) and was
     "no better at any budget".

From (1) and (2): expected true forks recovered minus true forks lost, at the
shipping cap, turned into a divJ and a score delta. Registered before running:
**build the veto only if the expected net gain is >= +0.005 score**; below that
it is inside what the bench resolves and not worth the constants it adds.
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

from biohub.data import SCALE_ARR, list_samples, read_gt  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402
from biohub.postprocess import (DIV_DSDT_FILL, DIV_DSDT_FLOOR, DIV_DSDT_SCALE,  # noqa: E402
                                DIV_DSDT_WEIGHT, DIV_PARENT_UM)

GATE_UM = 7.0
PARENT_GATE = 12.0
CAP = 10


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
    ok = w[r, c] > -1.0
    out[r[ok]] = c[ok]
    return out


def fork_cost(pos, nxt, u, v, w) -> float:
    """The shipping module's candidate cost, verbatim (use_sister=False)."""
    d1 = float(np.linalg.norm(pos[w] - pos[u]))
    dpv = float(np.linalg.norm(pos[v] - pos[u]))
    d2 = float(np.linalg.norm(pos[w] - pos[v]))
    cost = (abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
            + abs(0.5 * (d1 + dpv) - DIV_PARENT_UM) / DIV_PARENT_UM)
    nv, nw = nxt.get(int(v)), nxt.get(int(w))
    ds = (float(np.linalg.norm(pos[nv] - pos[nw])) - d2
          if nv is not None and nw is not None else DIV_DSDT_FILL)
    cost -= DIV_DSDT_WEIGHT * max(ds, DIV_DSDT_FLOOR) / DIV_DSDT_SCALE
    return cost


def mutual_nn(pos, t, tree_at, u, w) -> tuple[bool, int, int]:
    """Is the parent the nearest frame-t node to the daughter, and the daughter
    among the parent's two nearest frame-(t+1) nodes?  Returns (pass, rank of
    parent among frame-t nodes seen from w, rank of w among frame-t+1 seen from u)."""
    tr_t, idx_t = tree_at[int(t[u])]
    tr_n, idx_n = tree_at[int(t[w])]
    k1 = min(3, len(idx_t))
    _, j = tr_t.query(pos[w], k=k1)
    j = np.atleast_1d(j)
    r_parent = int(np.flatnonzero(idx_t[j] == u)[0]) if (idx_t[j] == u).any() else 99
    k2 = min(3, len(idx_n))
    _, j2 = tr_n.query(pos[u], k=k2)
    j2 = np.atleast_1d(j2)
    r_daughter = int(np.flatnonzero(idx_n[j2] == w)[0]) if (idx_n[j2] == w).any() else 99
    return (r_parent == 0 and r_daughter <= 1), r_parent, r_daughter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v24_dog_gap")
    args = ap.parse_args()

    S = {s.name: s for s in list_samples(ROOT / "data/train")}
    b_rank, b_mnn, b_ranks_pd = [], [], []
    kept_mnn, kept_true_mnn = [], []
    n_kept = n_kept_true = 0
    n_gt = 0

    for gp in sorted(args.graphs.glob("*.npz")):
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
        n_gt += len(divs)

        pos = g.zyx * SCALE_ARR
        t = g.t
        out_edges: dict[int, list[int]] = {}
        for a, b in g.edges:
            out_edges.setdefault(int(a), []).append(int(b))
        indeg = np.zeros(g.num_nodes, np.int64)
        np.add.at(indeg, g.edges[:, 1], 1)
        outdeg = np.zeros(g.num_nodes, np.int64)
        np.add.at(outdeg, g.edges[:, 0], 1)
        nxt = {int(a): int(b) for a, b in g.edges}     # last edge wins; forks are rare
        tree_at = {}
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            tree_at[int(tv)] = (cKDTree(pos[idx]), idx)

        # --- every candidate the module would rank today, at out-degree-1 parents
        cands = []       # (cost, u, w)
        for u, vs in out_edges.items():
            if len(vs) != 1:
                continue
            v = vs[0]
            tv = int(t[v])
            if tv not in tree_at:
                continue
            tree, idx = tree_at[tv]
            near = tree.query_ball_point(pos[u], PARENT_GATE)
            for j in near:
                w = int(idx[j])
                if w == v or indeg[w] != 0:
                    continue
                cands.append((fork_cost(pos, nxt, u, v, w), u, w))
        costs_sorted = np.sort(np.array([c[0] for c in cands])) if cands else np.zeros(0)

        # --- the forks the module placed (out-degree-2 parents): mutual-NN pass rate
        gt_m = np.full(len(tzyx), -1, np.int64)
        gt_um = tzyx[:, 1:] * SCALE_ARR
        for tv in np.unique(t):
            idx = np.flatnonzero(t == tv)
            gi = np.flatnonzero(tzyx[:, 0] == tv)
            if len(gi) and len(idx):
                mm = matched(gt_um[gi], pos[idx])
                ok = mm >= 0
                gt_m[gi[ok]] = idx[mm[ok]]
        true_pairs = set()
        for p, kids in divs:
            if gt_m[p] >= 0 and all(gt_m[k] >= 0 for k in kids):
                for k in kids:
                    true_pairs.add((int(gt_m[p]), int(gt_m[k])))
        # A fork parent carries two out-edges and the saved graph does not say
        # which is the linker's and which the module added, so the veto is
        # scored PER PARENT: it fires if either edge fails, which is the most a
        # fork-only veto could remove (an upper bound on freed slots).
        for u, vs in out_edges.items():
            if len(vs) == 2:
                oks = [mutual_nn(pos, t, tree_at, u, w)[0] for w in vs]
                n_kept += 1
                kept_mnn.append(all(oks))
                if all((u, w) in true_pairs for w in vs):
                    n_kept_true += 1
                    kept_true_mnn.append(all(oks))

        # --- the B bucket: orphan, in gate, parent has one edge -> rank + tests
        for p, kids in divs:
            if gt_m[p] < 0 or any(gt_m[k] < 0 for k in kids):
                continue
            P = int(gt_m[p]); D = [int(gt_m[k]) for k in kids]
            linked = [d for d in D if d in out_edges.get(P, [])]
            if len(linked) != 1 or outdeg[P] != 1:
                continue
            d2 = D[0] if D[1] == linked[0] else D[1]
            if indeg[d2] != 0:
                continue
            if float(np.linalg.norm(pos[d2] - pos[P])) > PARENT_GATE:
                continue
            c = fork_cost(pos, nxt, P, linked[0], d2)
            # rank among all candidates in this sample, with the CAP kept forks on top
            rank = CAP + 1 + int(np.searchsorted(costs_sorted, c))
            ok, rp, rd = mutual_nn(pos, t, tree_at, P, d2)
            b_rank.append(rank); b_mnn.append(ok); b_ranks_pd.append((rp, rd))

    b_rank = np.array(b_rank); b_mnn = np.array(b_mnn)
    kept_mnn = np.array(kept_mnn); kept_true_mnn = np.array(kept_true_mnn)
    print(f"{n_gt} GT divisions; B bucket (orphan, in gate, outranked): {len(b_rank)}")
    print(f"fork parents: {n_kept}  of which true divisions (both daughters GT-matched): {n_kept_true}")
    print()
    print("--- 1. where the B bucket ranks in its own sample's candidate list ---")
    for k in (11, 15, 20, 30, 50, 100):
        print(f"  rank <= {k:3d}: {int((b_rank <= k).sum()):3d} of {len(b_rank)}")
    print(f"  median rank {np.median(b_rank):.0f}   p25 {np.percentile(b_rank,25):.0f}   p75 {np.percentile(b_rank,75):.0f}")
    print()
    print("--- 2. mutual nearest neighbour (parent <-> second daughter), the one new test ---")
    print(f"  passes on B-bucket true daughters : {b_mnn.mean():.1%}  ({int(b_mnn.sum())}/{len(b_mnn)})")
    print(f"  passes on placed forks (both edges; ~all false): {kept_mnn.mean():.1%}  ({int(kept_mnn.sum())}/{len(kept_mnn)})")
    if len(kept_true_mnn):
        print(f"  passes on placed forks that are TRUE: {kept_true_mnn.mean():.1%}  ({int(kept_true_mnn.sum())}/{len(kept_true_mnn)})")
    rp = np.array([r for r, _ in b_ranks_pd]); rd = np.array([r for _, r in b_ranks_pd])
    print(f"  B bucket: parent is the daughter's nearest frame-t node in {np.mean(rp==0):.0%}; "
          f"daughter within parent's 2 nearest in {np.mean(rd<=1):.0%}")
    print()
    print("--- 3. what a mutual-NN veto would do at the shipping cap ---")
    freed = (1 - kept_mnn.mean()) * CAP            # slots per sample the veto frees
    reach = CAP + freed
    rec = int(((b_rank <= reach) & b_mnn).sum())   # B-trues that pass AND now fit
    lost = int((~kept_true_mnn).sum()) if len(kept_true_mnn) else 0
    tp0, fp0 = 20, 87                              # the scorer's counts on v24
    # freed slots refilled by the next-ranked candidates, which are ~as false as the
    # ones removed: assume counted fp scales with placed forks, so fp is unchanged
    tp1 = tp0 + rec - lost
    j0, j1 = tp0 / (151 + fp0), tp1 / (151 + fp0)
    print(f"  veto removes {1-kept_mnn.mean():.0%} of placed forks -> ~{freed:.1f} slots/sample freed, reach rank {reach:.0f}")
    print(f"  B-bucket true daughters recovered (pass test AND rank <= {reach:.0f}): {rec}")
    print(f"  true forks lost (placed, true, fail the test):                    {lost}")
    print(f"  divJ {j0:.4f} -> {j1:.4f}   score {0.1*(j1-j0):+.4f}   (fp held at {fp0})")
    print(f"  ceiling if every B daughter were recovered and no fp remained: divJ {(tp0+len(b_rank))/151:.3f}, "
          f"score {0.1*((tp0+len(b_rank))/151 - j0):+.4f}")
    print()
    print("REGISTERED: build the veto only if the expected net gain is >= +0.005.")


if __name__ == "__main__":
    main()
