"""Dataset access for the Biohub cell-tracking competition.

Thin, dependency-light readers over the competition's Zarr v3 volumes and
``.geff`` ground-truth graphs. Images are read lazily per timepoint: each
volume is ~100 chunks of one timepoint each, so whole-video loads are
avoided unless explicitly requested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

# Physical voxel size in micrometres, (z, y, x). Fixed by the competition.
SCALE: tuple[float, float, float] = (1.625, 0.40625, 0.40625)
SCALE_ARR = np.asarray(SCALE, dtype=np.float64)


@dataclass(frozen=True)
class Sample:
    """One ``{embryo_id}_{fov}`` sample: a zarr volume and optional GT graph."""

    name: str
    zarr_path: Path
    geff_path: Path | None

    @property
    def embryo(self) -> str:
        return self.name.split("_")[0]

    @property
    def has_gt(self) -> bool:
        return self.geff_path is not None and self.geff_path.exists()


def list_samples(root: Path | str) -> list[Sample]:
    """List samples under a competition split directory (``train`` or ``test``)."""
    root = Path(root)
    out: list[Sample] = []
    for zp in sorted(root.glob("*.zarr")):
        gp = zp.with_suffix(".geff")
        out.append(Sample(zp.stem, zp, gp if gp.exists() else None))
    return out


def open_volume(zarr_path: Path | str) -> zarr.Array:
    """Open the ``(T, Z, Y, X)`` image array without reading voxels.

    Every constant in micrometres here assumes ``SCALE``. The zarr declares its
    own scale in ``multiscales``; a mismatch would silently mis-size every gate
    and kernel, so it is checked and shouted about, never corrected in place.
    """
    grp = zarr.open_group(str(zarr_path), mode="r")
    try:
        declared = grp.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
        if len(declared) == 4 and not np.allclose(declared[1:], SCALE, rtol=1e-3):
            print(f"  !! {Path(zarr_path).name}: zarr declares voxel scale {declared[1:]} "
                  f"but the pipeline assumes {SCALE}; every um constant is mis-sized", flush=True)
    except Exception:
        pass
    return grp["0"]


def read_frame(arr: zarr.Array, t: int) -> np.ndarray:
    """Read a single timepoint as a ``(Z, Y, X)`` array."""
    return np.asarray(arr[t])


# q0.9 thresholds separating the training set's own est_total quartiles.
# Calibrated on all 199 training samples: 64.3% land in their exact quartile and
# 98.5% within one, which is loose per sample and ample for a distribution --
# the aggregate shape is what we need, not the individual label.
DENSITY_Q_EDGES: tuple[float, float, float] = (318.1, 665.2, 1284.5)


def image_density_proxy(zarr_path: Path | str) -> float:
    """The volume's 0.9 intensity quantile, a GT-free stand-in for density.

    ``est_total`` lives in the ``.geff``, so it does not exist on the test set,
    and the density axis is the largest known source of score variation
    (Q1 ~0.89 vs Q4 ~0.67) as well as of local-to-leaderboard drift. This
    quantile ships in the zarr's own attributes, correlates with ``est_total`` at
    Spearman 0.856 over the training set, and therefore lets an inference run
    report which part of that axis it was actually given.

    Returns NaN when the attribute is absent: this is a diagnostic, and nothing
    downstream may depend on it.
    """
    try:
        attrs = json.loads(
            (Path(zarr_path) / "zarr.json").read_text(encoding="utf-8")
        ).get("attributes", {})
        return float(attrs["image_statistics"]["quantiles"]["0.9"])
    except Exception:
        return float("nan")


def density_quartile(q90: float) -> int:
    """Training-set quartile implied by ``q90``; 0 when unknown."""
    if not np.isfinite(q90):
        return 0
    return int(np.digitize(q90, DENSITY_Q_EDGES)) + 1


def estimated_n_nodes(geff_path: Path | str) -> float:
    """Read ``estimated_number_of_nodes`` from a ``.geff``.

    This is the ``n_total`` the scorer compares the predicted node count
    against, so it drives the node-count penalty. Returns NaN when absent.
    """
    meta = Path(geff_path) / "zarr.json"
    if not meta.exists():
        return float("nan")
    with meta.open(encoding="utf-8") as fh:
        doc = json.load(fh)
    for holder in (doc.get("attributes", {}), doc):
        geff = holder.get("geff", holder)
        for key in ("estimated_number_of_nodes",):
            if key in geff:
                return float(geff[key])
            extra = geff.get("extra") or {}
            if key in extra:
                return float(extra[key])
    return float("nan")


def read_gt(geff_path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a ground-truth graph directly from its zarr arrays.

    Returns
    -------
    ids : (N,) int64
        Node ids as stored in the geff.
    tzyx : (N, 4) float64
        Node coordinates in voxels, columns ``(t, z, y, x)``.
    edges : (M, 2) int64
        Edges as ``(source_id, target_id)`` pairs of *node ids*.
    """
    g = zarr.open_group(str(geff_path), mode="r")
    ids = np.asarray(g["nodes/ids"][:]).astype(np.int64)
    cols = [np.asarray(g[f"nodes/props/{k}/values"][:]) for k in ("t", "z", "y", "x")]
    tzyx = np.stack(cols, axis=1).astype(np.float64)
    edges = np.asarray(g["edges/ids"][:]).astype(np.int64).reshape(-1, 2)
    return ids, tzyx, edges


def to_um(zyx: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` voxel coordinates to micrometres."""
    return np.asarray(zyx, dtype=np.float64) * SCALE_ARR
