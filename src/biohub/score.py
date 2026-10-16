"""Exact local scoring against the official (patched) competition metric.

We keep our own graph representation everywhere and convert to ``tracksdata``
only here, so that what we optimise locally is bit-for-bit the metric Kaggle
runs. Nothing else in :mod:`biohub` depends on the official package.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import tracksdata as td
from tracking_cellmot.metrics import evaluate as _evaluate
from tracking_cellmot.metrics import node_recall as _node_recall
from tracking_cellmot.metrics import per_sample_metrics, summarise

from .data import SCALE, estimated_n_nodes, read_gt
from .graph import TrackGraph


def to_tracksdata(tzyx: np.ndarray, edges: np.ndarray) -> td.graph.InMemoryGraph:
    """Build a ``tracksdata`` graph from node coords and index-pair edges."""
    graph = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        graph.add_node_attr_key(key, pl.Float64, -999999.0)

    tzyx = np.asarray(tzyx, dtype=np.float64).reshape(-1, 4)
    assigned = graph.bulk_add_nodes(
        [
            {"t": int(t), "z": float(z), "y": float(y), "x": float(x)}
            for t, z, y, x in tzyx
        ]
    )
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if edges.size:
        idx = np.asarray(assigned, dtype=np.int64)
        graph.bulk_add_edges(
            [
                {"source_id": int(idx[s]), "target_id": int(idx[d])}
                for s, d in edges
            ]
        )
    return graph


def gt_to_tracksdata(geff_path: Path | str) -> td.graph.InMemoryGraph:
    """Load a ground-truth ``.geff`` into our graph, then into ``tracksdata``."""
    ids, tzyx, edges = read_gt(geff_path)
    order = {int(i): k for k, i in enumerate(ids)}
    idx_edges = np.array(
        [[order[int(s)], order[int(d)]] for s, d in edges], dtype=np.int64
    ).reshape(-1, 2)
    return to_tracksdata(tzyx, idx_edges)


def score_sample(
    pred: TrackGraph,
    geff_path: Path | str,
    max_distance: float = 7.0,
) -> dict:
    """Score one predicted graph against one ground-truth ``.geff``.

    Returns the official per-sample metric row, ready for :func:`summarise`.
    """
    pred_g = to_tracksdata(pred.tzyx, pred.edges)
    gt_g = gt_to_tracksdata(geff_path)
    er = _evaluate(pred_g, gt_g, scale=SCALE, max_distance=max_distance)
    recall = (
        _node_recall(pred_g, gt_g)
        if pred_g.num_edges() > 0 and pred_g.num_nodes() > 0
        else 0.0
    )
    row = per_sample_metrics(er, estimated_n_nodes(geff_path), recall)
    return row


def score_run(
    preds: dict[str, TrackGraph],
    gt_dir: Path | str,
    max_distance: float = 7.0,
) -> tuple[dict, list[dict]]:
    """Score many samples; return ``(summary, per_sample_rows)``.

    ``summary["score"]`` is the competition score:
    ``adj_edge_jaccard + 0.1 * division_jaccard``.
    """
    gt_dir = Path(gt_dir)
    rows: list[dict] = []
    for name in sorted(preds):
        geff = gt_dir / f"{name}.geff"
        if not geff.exists():
            continue
        row = score_sample(preds[name], geff, max_distance=max_distance)
        row["dataset"] = name
        rows.append(row)
    return summarise(rows), rows
