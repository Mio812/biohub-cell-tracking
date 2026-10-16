"""Frame-to-frame association.

Association runs in physical (micrometre) space so the 4:1 z anisotropy never
leaks into a distance. Two unsupervised priors do the work:

1. **Tissue motion** seeds the first pass: candidates are advected by the
   phase-correlation displacement field (:mod:`biohub.motion`).
2. **Neighbourhood consistency** decides the result. Neighbouring cells in a
   tissue move together, so after the first assignment each point is re-predicted
   by the mean displacement of its ``consensus_k`` nearest *matched* neighbours,
   and the assignment is re-solved against that.

Note what this means for the final answer: the consensus displacement is itself
a full displacement (``b - a`` over matched pairs), not a residual, so the last
pass predicts from ``a + consensus`` and the phase-correlation field does **not**
enter it. Motion estimation therefore influences the output only through which
pairs the first pass matched, and so through the consensus estimate. Whether that
indirect path is worth a 3-D FFT phase correlation per frame pair is an open
question -- GT displacement is 1.72 um median against an 8 um gate, so the first
pass would match most pairs with no advection at all. Measure before assuming.

Both priors are computed on the video being processed, so they transfer to
unseen embryos without retuning.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from .data import SCALE_ARR

_BIG = 1e6


def _assign(cost: np.ndarray, pairs: np.ndarray, n_a: int, n_b: int,
            null_cost: float | None = None) -> np.ndarray:
    """Solve a gated assignment given candidate ``pairs`` and their costs.

    Returns an ``(K, 2)`` array of accepted ``(i, j)`` index pairs.

    ``null_cost`` is the price of leaving a node unlinked. With ``None`` the
    solver is cardinality-first: every pair inside the gate gets linked, however
    bad its cost, because any real cost beats the ``_BIG`` filler. That is
    misaligned with the metric, where a *wrong* link costs two denominator units
    (an FP plus the FN it displaces) while no link costs one. So a link is only
    worth making when its probability of being right exceeds ``J/(1+J)`` -- about
    0.43 at our J ~ 0.76. A finite ``null_cost`` gives the solver that option.
    """
    if pairs.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int64)

    if null_cost is not None:
        keep = cost <= null_cost
        pairs, cost = pairs[keep], cost[keep]
        if pairs.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.int64)

    # Dense is faster below a few thousand nodes; sparse keeps memory sane above.
    if n_a * n_b <= 4_000_000:
        dense = np.full((n_a, n_b), _BIG, dtype=np.float64)
        dense[pairs[:, 0], pairs[:, 1]] = cost
        ri, ci = linear_sum_assignment(dense)
        ok = dense[ri, ci] < _BIG / 2
        return np.stack([ri[ok], ci[ok]], axis=1)

    # Shift costs positive; the sparse solver treats missing entries as absent.
    w = cost - cost.min() + 1e-6
    mat = csr_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(n_a, n_b))
    keep_r = np.unique(pairs[:, 0])
    keep_c = np.unique(pairs[:, 1])
    sub = mat[keep_r][:, keep_c]
    try:
        ri, ci = min_weight_full_bipartite_matching(sub)
    except ValueError:
        # No perfect matching on the subgraph — fall back to greedy by cost.
        order = np.argsort(cost)
        used_a, used_b, out = set(), set(), []
        for k in order:
            i, j = int(pairs[k, 0]), int(pairs[k, 1])
            if i not in used_a and j not in used_b:
                used_a.add(i); used_b.add(j); out.append((i, j))
        return np.asarray(out, dtype=np.int64).reshape(-1, 2)
    return np.stack([keep_r[ri], keep_c[ci]], axis=1)


def _candidates(a_um: np.ndarray, b_um: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Gate candidate pairs by a physical radius; return (pairs, distances)."""
    if len(a_um) == 0 or len(b_um) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0)
    tree = cKDTree(b_um)
    nbrs = tree.query_ball_point(a_um, r=radius)
    pairs = [(i, j) for i, js in enumerate(nbrs) for j in js]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0)
    pairs = np.asarray(pairs, dtype=np.int64)
    d = np.linalg.norm(a_um[pairs[:, 0]] - b_um[pairs[:, 1]], axis=1)
    return pairs, d


def link_frames(
    zyx_a: np.ndarray,
    zyx_b: np.ndarray,
    predicted_a: np.ndarray | None = None,
    max_dist_um: float = 6.0,
    consensus_k: int = 12,
    consensus_passes: int = 1,
    null_cost_um: float | None = None,
    residual_out: list | None = None,
    gate_pass0_um: float | None = None,
) -> np.ndarray:
    """Match detections in frame ``a`` to frame ``b``.

    Parameters
    ----------
    zyx_a, zyx_b
        Detection coordinates in voxels.
    predicted_a
        Where ``zyx_a`` is expected to land in frame ``b`` (voxels), e.g. after
        advection by a :class:`~biohub.motion.MotionField`. Defaults to
        ``zyx_a`` (pure nearest-neighbour).
    max_dist_um
        Gating radius in micrometres.
    consensus_k
        Neighbours used to estimate each point's consensus displacement. Note
        this is a fixed *count*, so the physical smoothing radius tracks density:
        at 58 cells/frame 12 neighbours span ~38 um, at 534 they span ~18 um --
        a 2.1x change, the same factor as the density slope in the score. It is
        the only hyper-parameter whose physical scale moves with density on its
        own, so it is a live candidate for that slope. Worth sweeping, or
        replacing with a fixed physical radius.
    consensus_passes
        Number of neighbourhood-consistency refinement passes (0 disables).
    residual_out
        If given, the matched residual distances are appended to it. Used to
        report the kinematics of an unseen embryo at inference time; see the
        note in the body.
    null_cost_um
        Cost of leaving a node unlinked, in micrometres of residual. ``None``
        keeps the cardinality-first behaviour (link everything inside the gate).
        Setting it below ``max_dist_um`` lets the solver decline a bad link --
        see :func:`_assign` for why the metric rewards that.

    Returns
    -------
    (K, 2) int64
        Accepted ``(index_in_a, index_in_b)`` pairs.
    """
    a = np.asarray(zyx_a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(zyx_b, dtype=np.float64).reshape(-1, 3)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((0, 2), dtype=np.int64)

    pred = a if predicted_a is None else np.asarray(predicted_a, dtype=np.float64).reshape(-1, 3)
    a_um, b_um, pred_um = a * SCALE_ARR, b * SCALE_ARR, pred * SCALE_ARR

    # Two gates, because the two passes want opposite things. Pass 0 exists only
    # to estimate motion, and it wants MANY pairs -- individual mistakes wash out
    # in the mean over `consensus_k` neighbours. The final pass makes the actual
    # linking decisions and wants FEW competitors. Running both at one radius
    # couples them: tightening it to cut competitors also starves the motion
    # estimate, which widens the residuals, which makes the tight gate cut more
    # true edges. A scan over a single shared gate therefore searches a curve it
    # is itself depressing.
    gate0 = max_dist_um if gate_pass0_um is None else gate_pass0_um
    pairs, dist = _candidates(pred_um, b_um, gate0)
    matches = _assign(dist, pairs, len(a), len(b), None)
    # Whatever prediction produced the matches we return. The consensus loop can
    # break before running (too few matches to estimate one, which happens on
    # sparse frames), so the probe below must not assume it did.
    pred_final = pred_um

    for _ in range(consensus_passes):
        if matches.shape[0] < consensus_k:
            break
        # Consensus displacement: average the displacement of nearby *matched*
        # points, so each cell is predicted by how its neighbourhood moved.
        src = a_um[matches[:, 0]]
        disp = b_um[matches[:, 1]] - src
        tree = cKDTree(src)
        k = min(consensus_k, len(src))
        _, idx = tree.query(a_um, k=k)
        idx = np.atleast_2d(idx)
        consensus = disp[idx].mean(axis=1)
        # `null_cost` belongs to the decision pass only: declining links during
        # motion estimation would remove exactly the pairs the estimate needs.

        pred_final = a_um + consensus
        pairs, dist = _candidates(pred_final, b_um, max_dist_um)
        matches = _assign(dist, pairs, len(a), len(b), null_cost_um)

    if residual_out is not None and matches.shape[0]:
        # Kinematics probe, not a fix. The gate is set from GT displacement
        # measured on two embryos, and a spacing-adaptive gate does not track
        # motion: spacing and speed are uncorrelated, so an embryo imaged at a
        # different interval or stage would need a wider gate while ours stays
        # put. Recording the matched residual makes that observable at inference
        # time instead of unknowable -- the same move as reading density out of
        # runtime.
        res = np.linalg.norm(
            pred_final[matches[:, 0]] - b_um[matches[:, 1]], axis=1)
        residual_out.append(res)

    return matches
