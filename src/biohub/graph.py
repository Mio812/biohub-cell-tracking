"""Our own lightweight tracking-graph representation and submission I/O.

The competition's graph is small enough to keep as plain arrays; we only
convert to ``tracksdata`` at scoring time (see :mod:`biohub.score`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUBMISSION_COLUMNS = (
    "id", "dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id",
)


@dataclass
class TrackGraph:
    """Detections plus temporal links for one sample.

    Attributes
    ----------
    tzyx : (N, 4) float64
        Node coordinates in *voxels*, columns ``(t, z, y, x)``.
    edges : (M, 2) int64
        Links as index pairs into ``tzyx`` (``source``, ``target``), always
        pointing forward in time. A division is a source appearing twice.
    """

    tzyx: np.ndarray
    edges: np.ndarray
    # Per-node detector response, kept so a node set can be re-truncated after
    # the fact -- the cross-sample guard needs to rank nodes by confidence long
    # after detection has run. Optional so existing callers are unaffected.
    resp: np.ndarray | None = None
    # Matched link residual, filled by the pipeline. Kinematics monitor for an
    # unseen embryo: on training these sit in a narrow band (p50 1.15-1.34 um)
    # that does not vary with density, so a private sample reporting 3 um means
    # the motion differs from anything the gate was set on. Medians only -- the
    # upper tail is contaminated by the linker's own wrong links.
    residual_p50: float = float("nan")
    residual_p75: float = float("nan")

    def __post_init__(self) -> None:
        self.tzyx = np.asarray(self.tzyx, dtype=np.float64).reshape(-1, 4)
        self.edges = np.asarray(self.edges, dtype=np.int64).reshape(-1, 2)
        if self.resp is not None:
            self.resp = np.asarray(self.resp, dtype=np.float64).reshape(-1)

    @property
    def num_nodes(self) -> int:
        return int(self.tzyx.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def t(self) -> np.ndarray:
        return self.tzyx[:, 0]

    @property
    def zyx(self) -> np.ndarray:
        return self.tzyx[:, 1:]

    def num_divisions(self) -> int:
        """Count source nodes with two or more outgoing edges."""
        if self.num_edges == 0:
            return 0
        _, counts = np.unique(self.edges[:, 0], return_counts=True)
        return int((counts >= 2).sum())

    def subset_nodes(self, keep: np.ndarray) -> TrackGraph:
        """Drop nodes not in ``keep`` (bool or index array) and their edges."""
        keep = np.asarray(keep)
        if keep.dtype != bool:
            mask = np.zeros(self.num_nodes, dtype=bool)
            mask[keep] = True
            keep = mask
        remap = np.full(self.num_nodes, -1, dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()))
        e = self.edges
        if e.size:
            alive = (remap[e[:, 0]] >= 0) & (remap[e[:, 1]] >= 0)
            e = remap[e[alive]]
        return TrackGraph(self.tzyx[keep], e,
                          None if self.resp is None else self.resp[keep])


EMPTY_ROW = "%d,%s,node,0,0,0,0,0,-1,-1\n"


def write_submission(graphs: dict[str, TrackGraph], csv_path: Path | str) -> Path:
    """Write ``{dataset: TrackGraph}`` as a competition submission CSV.

    ``node_id`` is scoped per dataset (the official reader groups by dataset
    before remapping ids), so we use each graph's own node index.
    Coordinates are rounded to integer voxels, as the format requires.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    row_id = 0
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(SUBMISSION_COLUMNS) + "\n")
        for name in sorted(graphs):
            g = graphs[name]
            if g.num_nodes == 0:
                # "Every dataset in the test set must appear in the submission."
                # An empty graph writes no rows at all, so the dataset vanishes
                # and the file is liable to be rejected outright -- turning a
                # partial result into none, which is exactly what the empty graph
                # was there to avoid. One placeholder node keeps the dataset
                # present. It carries no edges, so it cannot create a false
                # positive, and one node against tens of thousands is nothing to
                # the node-count penalty. Reached whenever a sample raises, or
                # when the deadline stops the loop with samples left.
                fh.write(EMPTY_ROW % (row_id, name))
                row_id += 1
                continue
            coords = np.rint(g.tzyx).astype(np.int64)
            for node_id, (t, z, y, x) in enumerate(coords):
                fh.write(f"{row_id},{name},node,{node_id},{t},{z},{y},{x},-1,-1\n")
                row_id += 1
            for src, dst in g.edges:
                fh.write(f"{row_id},{name},edge,-1,-1,-1,-1,-1,{src},{dst}\n")
                row_id += 1
    return csv_path
