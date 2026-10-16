"""Graph post-processing.

The linker doubles as a detection filter. A real nucleus persists across frames
and moves smoothly, so it ends up on a long track; a noise peak does not link to
anything and stays a singleton. Detecting at a deliberately loose threshold and
then keeping only well-supported tracks trades a cheap over-detection pass for
precision, using no labels and no train-embryo parameters.

Everything here is measured against the exact metric before it ships; see
docs/NOTES.md for the decision rule.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scipy.spatial import cKDTree

from .data import SCALE_ARR
from .graph import TrackGraph


def track_components(graph: TrackGraph) -> np.ndarray:
    """Label each node with its weakly-connected component id."""
    n = graph.num_nodes
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if graph.num_edges == 0:
        return np.arange(n, dtype=np.int64)
    e = graph.edges
    adj = coo_matrix(
        (np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)
    )
    _, labels = connected_components(adj, directed=True, connection="weak")
    return labels.astype(np.int64)


def component_spans(graph: TrackGraph, labels: np.ndarray) -> np.ndarray:
    """Temporal span (in frames) of each node's component."""
    if graph.num_nodes == 0:
        return np.zeros(0)
    t = graph.t
    k = int(labels.max()) + 1
    tmin = np.full(k, np.inf)
    tmax = np.full(k, -np.inf)
    np.minimum.at(tmin, labels, t)
    np.maximum.at(tmax, labels, t)
    return (tmax - tmin + 1.0)[labels]


def filter_short_tracks(graph: TrackGraph, min_span: int = 3) -> TrackGraph:
    """Drop nodes whose track spans fewer than ``min_span`` frames.

    Singletons — detections that linked to nothing — always go when
    ``min_span > 1``, which is where most of the noise lives.
    """
    if graph.num_nodes == 0 or min_span <= 1:
        return graph
    labels = track_components(graph)
    keep = component_spans(graph, labels) >= min_span
    return graph.subset_nodes(keep)


# Displacement scales as dt^0.85, fitted on 122,933 GT track steps out to dt = 9
# (median 0.834, p90 0.867, p99 0.723, R^2 0.999) -- near-ballistic, decisively
# not diffusive. A gap of L missing frames has anchors L+1 frames apart, so its
# gate is ((L+1)/2)^0.85 times the one-frame gate. Fitted, never swept.
GAP_SCALE_EXPONENT = 0.85


def close_one_frame_gaps(graph: TrackGraph, spacing_ratio: float = 0.90,
                         bounds_um: tuple[float, float] = (4.0, 24.0),
                         min_span: int = 2, max_gap: int = 1,
                         stats: dict | None = None) -> tuple[TrackGraph, int]:
    """Insert a node where a track skips exactly one frame, and relink through it.

    A cell missed in a single frame costs three things at once: the node, the edge
    into it, and the edge out of it. The metric discards any edge with ``dt != 1``,
    so bridging ``t-1`` to ``t+1`` directly is worth nothing -- the node has to be
    put back, and two ``dt = 1`` edges then carry it.

    Measured ceiling on the training set: 1,349 single-frame holes have both
    ground-truth neighbours matched to predicted nodes, and in 88% of them the
    midpoint of those two predictions falls inside the metric's 7 um gate of the
    true position. Recovering all of them would return 2,376 ground-truth edges,
    1.84% of the total, so **+0.018 edge Jaccard is the ceiling** -- assuming every
    insertion lands well and none is spurious, neither of which will hold.

    A detection-recall repair placed after linking. It reads the linked graph and
    not the response map, so nothing calibrated on detection statistics -- the
    adaptive quantile, the node-count guard, the spacing-relative gate -- is
    disturbed by it.

    Candidates are the end of one track and the start of another ``L + 1`` frames
    apart and inside the gate for that ``L``: the signature of a cell detected,
    lost for ``L`` frames, and detected again. Each end may be used once, so a
    single hole cannot fan out. ``min_span`` requires both fragments to persist,
    since joining two pieces of noise only makes a longer piece of noise.

    ``max_gap`` is how many consecutive missing frames to bridge. Detection loss
    is strongly bursty: 4,010 runs of consecutive unmatched GT nodes over the
    training set, mean length 3.98, with only 1% of GT tracks missed outright.
    The one-frame form therefore reached 40% of the runs and 2,226 of the 6,562
    GT edges that linear interpolation can return. Feasibility falls slowly with
    L -- every interpolated point inside the metric 7 um gate 88% of the time at
    L=1, 83% at 2, 80% at 3, 74% at 4 -- while the gate grows as dt^0.85 and
    passes the inter-cell spacing at about L=2, past which the candidate pool
    stops being unambiguous. Gaps are filled shortest-first, so a long bridge can
    never take an end a short one wanted.

    ``stats`` collects per-L counts for the count-mode run that prices the
    node-count penalty before any scoring run.
    """
    if graph.num_nodes == 0 or graph.num_edges == 0:
        return graph, 0
    t = graph.t
    pos = graph.zyx * SCALE_ARR
    indeg = np.zeros(graph.num_nodes, dtype=np.int64)
    outdeg = np.zeros(graph.num_nodes, dtype=np.int64)
    np.add.at(indeg, graph.edges[:, 1], 1)
    np.add.at(outdeg, graph.edges[:, 0], 1)

    # Relative, not absolute. A fixed 8 um was the swept optimum, but an absolute
    # micrometre constant is the one form this project has measured as failing to
    # transfer: the density threshold disagreed across embryos and 59% of its
    # apparent gain was fitting optimism. Expressed against the sample's own
    # nearest-neighbour spacing it becomes the same shape as the link gate, the
    # only constant that survived the cross-embryo audit. A cell reappearing two
    # frames later has moved about two frames' worth, so the scale is naturally
    # a little wider than the one-frame link gate's 0.70.
    # Within a frame, not across the whole graph: a nearest neighbour taken over
    # every node at once is the same cell one frame later, about 1.7 um away, and
    # using that gave gates of 0.4-1.7 um where the real spacing is 7-15. Measured
    # per frame and pooled, matching how the link gate derives its own scale.
    sps: list[float] = []
    for tv in np.unique(t):
        pf = pos[t == tv]
        if len(pf) > 1:
            dd, _ = cKDTree(pf).query(pf, k=2)
            sps.append(float(np.median(dd[:, 1])))
    spacing = float(np.median(sps)) if sps else 8.0
    max_um = float(np.clip(spacing_ratio * spacing, *bounds_um))

    span = component_spans(graph, track_components(graph))
    tails = np.flatnonzero((outdeg == 0) & (span >= min_span))
    heads = np.flatnonzero((indeg == 0) & (span >= min_span))
    if not len(tails) or not len(heads):
        return graph, 0

    by_head: dict[int, list[int]] = {}
    for h in heads:
        by_head.setdefault(int(t[h]), []).append(int(h))

    used: set[int] = set()
    new_pos: list[list[float]] = []
    new_edges: list[tuple[int, int]] = []
    new_resp: list[float] = []
    nid = graph.num_nodes

    for L in range(1, max(1, int(max_gap)) + 1):
        gate_L = max_um * ((L + 1) / 2.0) ** GAP_SCALE_EXPONENT
        cand: list[tuple[float, int, int]] = []
        n_cand = 0
        for a in tails:
            if int(a) in used:
                continue
            hs = [int(h) for h in by_head.get(int(t[a]) + L + 1, ()) if int(h) not in used]
            if not hs:
                continue
            d = np.linalg.norm(pos[hs] - pos[int(a)], axis=1)
            inside = d <= gate_L
            n_cand += int(inside.sum())
            for h, dist in zip(np.asarray(hs)[inside], d[inside]):
                cand.append((float(dist), int(a), int(h)))
        cand.sort()
        n_join = 0
        joined: list[tuple[int, int]] = []
        for _, a, h in cand:
            if a in used or h in used:
                continue
            used.add(a)
            used.add(h)
            joined.append((int(a), int(h)))
            base = nid
            for k in range(L):
                f = (k + 1) / (L + 1)
                q = (1.0 - f) * graph.zyx[a] + f * graph.zyx[h]
                new_pos.append([float(t[a] + 1 + k), *q.tolist()])
                if graph.resp is not None:
                    # Inherit the weaker endpoint, so the cross-sample guard
                    # sheds these first if it ever has to drop nodes.
                    new_resp.append(float(min(graph.resp[a], graph.resp[h])))
            new_edges.append((int(a), base))
            for k in range(L - 1):
                new_edges.append((base + k, base + k + 1))
            new_edges.append((base + L - 1, int(h)))
            nid += L
            n_join += 1
        if stats is not None:
            st = stats.setdefault(L, {"gate_um": 0.0, "candidates": 0, "joins": 0,
                                      "nodes": 0, "pairs": []})
            st["gate_um"] = gate_L
            st["candidates"] += n_cand
            st["joins"] += n_join
            st["nodes"] += n_join * L
            st["pairs"].extend(joined)
    if not new_edges:
        return graph, 0

    tzyx = np.vstack([graph.tzyx, np.asarray(new_pos, dtype=float)])
    edges = np.vstack([graph.edges, np.asarray(new_edges, dtype=np.int64)])
    resp = graph.resp
    if resp is not None:
        resp = np.concatenate([resp, np.asarray(new_resp, dtype=float)])
    return TrackGraph(tzyx, edges, resp=resp), len(new_pos)


def cap_out_degree(graph: TrackGraph, max_out: int = 2) -> TrackGraph:
    """Keep at most ``max_out`` outgoing edges per node.

    The official metric drops extras itself (a dividing cell has at most two
    children), so doing it here only keeps our own node/edge counts honest.
    """
    if graph.num_edges == 0:
        return graph
    order = np.lexsort((graph.edges[:, 1], graph.edges[:, 0]))
    e = graph.edges[order]
    src = e[:, 0]
    first = np.r_[True, src[1:] != src[:-1]]
    rank = np.arange(len(src)) - np.maximum.accumulate(np.where(first, np.arange(len(src)), 0))
    return TrackGraph(graph.tzyx, e[rank < max_out])


def drop_non_consecutive_edges(graph: TrackGraph) -> TrackGraph:
    """Remove edges that do not advance exactly one frame.

    Measured fact: 100% of ground-truth edges span dt = 1, and the scorer
    discards anything else before counting. Such edges are dead weight in the
    submission, so we never emit them.
    """
    if graph.num_edges == 0:
        return graph
    t = graph.t
    dt = t[graph.edges[:, 1]] - t[graph.edges[:, 0]]
    return TrackGraph(graph.tzyx, graph.edges[dt == 1])


def cross_sample_guard(graphs: dict[str, TrackGraph], k: float = 5.0
                       ) -> tuple[dict[str, TrackGraph], list[str]]:
    """Clamp samples whose node count is anomalous *relative to their peers*.

    `frame_cap_k` guards frame-level collapse: it caps each frame at a multiple
    of that sample's own median frame count. It cannot guard sample-level
    collapse, because if every frame of a sample over-detects together the median
    rises with them and the cap never fires -- measured at a loose threshold,
    per-sample ratios reached 37.6x with the frame cap active.

    That gap is a live private-leaderboard exposure. The six blow-ups in training
    were frame-level; an unseen embryo whose imaging differs systematically could
    collapse at the sample level instead, and `max(0, J * (1 - 0.1 * ratio))`
    reaches zero at a ratio of 10.

    The reference here is the **test set's own median node count**, not a
    calibrated constant and not the sample itself. So a uniformly denser or
    sparser test set moves the reference with it and nothing fires; only a sample
    that is anomalous among its peers is clamped, which is exactly the shape of
    the training failures. It cannot catch a test set that collapses uniformly,
    but no guard can, and that is far rarer than one bad volume.

    Requires ``TrackGraph.resp`` so nodes can be dropped lowest-confidence first.
    """
    if not graphs:
        return graphs, []
    counts = np.array([g.num_nodes for g in graphs.values()], dtype=float)
    ref = float(np.median(counts))
    if ref <= 0:
        # More than half the graphs are empty, so the reference this guard needs
        # -- "what a normal peer looks like" -- does not exist. Acting anyway
        # sets the limit to zero and clamps every real sample to nothing, which
        # turns a partial result into a blank submission. That is reachable: the
        # deadline path emits empty graphs for whatever it could not process, so
        # a timeout at 55 of 199 leaves a median of zero and this guard would
        # then delete the 55 that did finish.
        return dict(graphs), []
    limit = int(np.ceil(k * ref))
    out, clamped = {}, []
    for name, g in graphs.items():
        if g.num_nodes <= limit or g.resp is None:
            out[name] = g
            continue
        keep = np.argsort(-g.resp)[:limit]
        out[name] = g.subset_nodes(np.sort(keep))
        clamped.append(f"{name}: {g.num_nodes} -> {limit} "
                       f"({g.num_nodes / max(ref, 1):.1f}x the test-set median)")
    return out, clamped


# GT geometry of real divisions, measured over all 151 divisions in the training
# set: parent-to-daughter 5.75 um median (p90 9.07), sister-to-sister 10.57 um
# (p90 14.36). The gates are set past p90 on purpose -- a candidate the generator
# never emits cannot be recovered later, and the ranking, not the gate, is what
# controls precision here.
DIV_PARENT_UM = 5.75
DIV_SISTER_UM = 10.57
# Sisters separate after a real division and drift together otherwise: measured
# +3.08 um/frame against +0.55 for a spurious pairing, AUC 0.866 -- the strongest
# single feature available here, above the whole geometric cost it joins (0.794).
# The *static* sister distance is at chance (0.486), so this is the derivative
# carrying signal the quantity does not.
DIV_DSDT_WEIGHT = 1.0        # cost units per 4 um/frame of separation
DIV_DSDT_SCALE = 4.0         # just above the real-division mean of 3.08
DIV_DSDT_FILL = -0.383       # 25th percentile of the defined distribution
DIV_DSDT_FLOOR = -2.0        # clipped below only; the separating tail decides
# Fine-peak sidecar: a fine maximum closer than this to a coarse node is the
# same cell. Expressed as a ratio of the detector contract's own suppression
# scale (`pool_kernel_um`, 5.0 in the support pack's config.json): 0.6 x 5.0 =
# 3.0 um, the radius the harness merged detections at. Anchored on the model's
# contract rather than on our two embryos, so the cross-embryo audit does not
# apply to it -- the same family as the link gate's ratio to spacing, with the
# contract as the reference frame instead of the sample. The sisters it exists
# to separate sit at 4.7-10.1 um, 1.7 um above it.
DIV_FINE_EXCL_RATIO = 0.6
DIV_FINE_EXCL_UM = DIV_FINE_EXCL_RATIO * 5.0     # fallback when no contract is at hand


def add_division_forks(graph: TrackGraph, per_sample: int,
                       parent_gate_um: float = 12.0,
                       sister_gate_um: float = 16.0,
                       # False: measured no better at any budget (net
                       # +0.0034/+0.0034/+0.0029 with it against
                       # +0.0035/+0.0034/+0.0031 without) and it is one more
                       # constant fitted to two embryos. The default matched the
                       # config, so the shipped path was right, but a function
                       # default contradicting the measured operating point is
                       # how the stale-argparse bug happened here before.
                       use_sister: bool = False,
                       dsdt_weight: float = DIV_DSDT_WEIGHT,
                       fine_peaks: dict | None = None,
                       fine_excl_um: float = DIV_FINE_EXCL_UM) -> tuple[TrackGraph, int]:
    """Add up to ``per_sample`` second-daughter edges, best candidates first.

    The linker is a bipartite assignment, so out-degree is structurally capped at
    one and no division can ever be emitted: ``division_jaccard`` is exactly 0
    and the metric's whole 0.1 term is unreachable. This adds the second daughter
    edge back for the candidates that most resemble a real division.

    ``per_sample`` is a hard cap because the term does not reward volume. With
    ``tp + fn`` fixed at the number of GT divisions, ``J = tp / (n_gt + fp)``, so
    a candidate is worth adding only while its marginal ``d(tp)/d(fp)`` exceeds
    the current ``J``. Measured on the training set that ratio falls from 0.119
    to 0.031 between 10 and 30 forks per sample and crosses ``J`` there; at 100
    the net contribution is already negative and at 1000 it costs -0.02.

    At most one fork per parent: the metric's own validation weakens as a fork's
    out-degree grows, so extra forks on one parent destroy the evidence for the
    fork that was right.
    """
    if graph.num_edges == 0 or per_sample <= 0:
        return graph, 0
    t, pos = graph.t, graph.zyx * SCALE_ARR
    indeg = np.zeros(graph.num_nodes, dtype=np.int64)
    np.add.at(indeg, graph.edges[:, 1], 1)
    pool = {int(tv): np.flatnonzero((t == tv) & (indeg == 0))
            for tv in np.unique(t)}
    existing = {(int(a), int(b)) for a, b in graph.edges}
    nxt = {int(a): int(b) for a, b in graph.edges}

    # The fine-peak sidecar. Two newborn daughters closer than the detector's
    # pool kernel come out as one peak (12 of 151 divisions on the training
    # set); the detector's in-plane maxima hold both. A fine peak becomes a
    # *virtual* second-daughter candidate when it is not within `fine_excl_um`
    # of any coarse node at its frame -- so near-duplicates of real cells are
    # excluded -- and it then competes under the same gates, the same cost and
    # the same per-sample cap as every other candidate. Nothing else admits it.
    # Virtual ids are offset past the graph's nodes and materialised only if
    # kept.
    virt_pos: list[np.ndarray] = []
    virt_t: list[int] = []
    virt_resp: list[float] = []
    vpool: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if fine_peaks:
        for tv, (fz, fs) in fine_peaks.items():
            fz = np.asarray(fz, dtype=float).reshape(-1, 3)
            if not len(fz):
                continue
            fum = fz * SCALE_ARR
            here = np.flatnonzero(t == int(tv))
            if len(here):
                d, _ = cKDTree(pos[here]).query(fum, k=1)
                ok = d > fine_excl_um
                fz, fum, fs = fz[ok], fum[ok], np.asarray(fs, dtype=float)[ok]
            if not len(fz):
                continue
            base = graph.num_nodes + len(virt_pos)
            ids = np.arange(base, base + len(fz))
            for k in range(len(fz)):
                virt_pos.append(fz[k])
                virt_t.append(int(tv))
                virt_resp.append(float(fs[k]))
            vpool[int(tv)] = (ids, fum)
    n_real = graph.num_nodes
    virt_um = (np.asarray(virt_pos, dtype=float) * SCALE_ARR
               if virt_pos else np.zeros((0, 3)))

    def _pos(i: int) -> np.ndarray:
        return pos[i] if i < n_real else virt_um[i - n_real]

    cand: list[tuple[float, int, int]] = []
    for u, v in graph.edges:
        c = pool.get(int(t[v]))
        c_um = pos[c] if c is not None and len(c) else np.zeros((0, 3))
        if int(t[v]) in vpool:
            vids, vum = vpool[int(t[v])]
            c = np.concatenate([np.asarray(c, dtype=np.int64) if c is not None else np.zeros(0, np.int64), vids])
            c_um = np.vstack([c_um, vum])
        if c is None or not len(c):
            continue
        du = np.linalg.norm(c_um - pos[u], axis=1)
        dv = np.linalg.norm(c_um - pos[v], axis=1)
        dpv = float(np.linalg.norm(pos[v] - pos[u]))
        sel = (du <= parent_gate_um) & (dv <= sister_gate_um) & (du > 0)
        for w, d1, d2 in zip(c[sel], du[sel], dv[sel]):
            w = int(w)
            if w == int(v) or (int(u), w) in existing:
                continue
            # A real division leaves its daughters at comparable distances from
            # the parent; a spurious pairing has no reason to be symmetric.
            cost = (abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
                    + abs(0.5 * (d1 + dpv) - DIV_PARENT_UM) / DIV_PARENT_UM)
            if use_sister:
                cost += abs(d2 - DIV_SISTER_UM) / DIV_SISTER_UM
            if dsdt_weight:
                # Where either branch ends there is no rate to measure. Filling
                # at the 25th percentile rather than at zero or at the worst
                # value: a branch that ends is weakly evidence against (the
                # length of w's track after t has AUC 0.608), so the fill should
                # sit below the median but not be an exclusion. 7.0% of true
                # divisions land here against 10.7% of all candidates.
                nv, nw = nxt.get(int(v)), nxt.get(w)
                ds = (float(np.linalg.norm(pos[nv] - pos[nw])) - float(d2)
                      if nv is not None and nw is not None else DIV_DSDT_FILL)
                cost -= dsdt_weight * max(ds, DIV_DSDT_FLOOR) / DIV_DSDT_SCALE
            cand.append((cost, int(u), w))

    if not cand:
        return graph, 0
    cand.sort()
    used: set[int] = set()
    keep: list[tuple[int, int]] = []
    for _, u, w in cand:
        if u in used:
            continue
        used.add(u)
        keep.append((u, w))
        if len(keep) >= per_sample:
            break
    if not keep:
        return graph, 0
    # Materialise the virtual daughters that were kept, renumbering them to
    # follow the real nodes contiguously.
    tzyx = graph.tzyx
    resp = graph.resp
    kept_virt = sorted({w for _, w in keep if w >= n_real})
    if kept_virt:
        remap = {w: n_real + k for k, w in enumerate(kept_virt)}
        keep = [(u, remap.get(w, w)) for u, w in keep]
        add = np.array([[float(virt_t[w - n_real]), *virt_pos[w - n_real]] for w in kept_virt],
                       dtype=float)
        tzyx = np.vstack([tzyx, add])
        if resp is not None:
            resp = np.concatenate([resp, np.asarray([virt_resp[w - n_real] for w in kept_virt])])
    edges = np.vstack([graph.edges, np.asarray(keep, dtype=np.int64)])
    return TrackGraph(tzyx, edges, resp=resp), len(keep)
