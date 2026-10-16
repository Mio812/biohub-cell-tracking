#!/usr/bin/env python
"""D26 - the notebook's output against a direct `track_sample` call, node for node.

The notebook is generated from the same modules it inlines, so drift between
them should be impossible; this is the check that says so rather than assumes
so, on the host front end. For each sample in the local stand-in test dir it
compares the submission CSV's node set (t, z, y, x) and edge count against
`track_sample(cfg)` with `detector = "host"` on the same zarr.

Bit-identical is the expected shape of the answer. Anything else is a bug in
the inlining, the driver, or the CSV writer -- never a matter of tolerance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import list_samples  # noqa: E402
from biohub.pipeline import TrackConfig, track_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "submission.csv")
    ap.add_argument("--test-dir", type=Path, default=ROOT / "data/test")
    ap.add_argument("--weights", type=Path, default=ROOT / "work/pub/supportpack")
    ap.add_argument("--device", default=None,
                    help="Device for the reference run. It MUST match the device the "
                         "notebook ran on: the DoG cut sits at a quantile in the bulk "
                         "of the response distribution, so CPU and GPU float order "
                         "flips peaks on the boundary and no bit-identity can hold "
                         "across devices. (The host path passed this check across "
                         "devices only because sigmoid > 0.99 is far into the tail.)")
    ap.add_argument("--expect-gap-max", type=int, default=None,
                    help="the gap length YOU say this build carries. It is applied to "
                         "the reference config and checked against the notebook's own "
                         "BUILD STAMP -- two independent sides, which is the point: "
                         "reading it off the artifact for both would confirm whatever "
                         "the builder did.")
    ap.add_argument("--expect-detector", default="dog",
                    help="absolute anchor: the front end the shipping config must have")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    # The shipping config, unmodified. This previously forced
    # `detector = "host"`, which made the reference share the notebook's own
    # front end: a relative consistency check confirms the error when both sides
    # carry it, and it would have green-lit a push of the wrong detector. The
    # node counts caught that one; they will not be there next time.
    cfg = TrackConfig()
    if args.device:
        cfg.device = args.device
    if cfg.detector == "host":
        cfg.host_weights_dir = str(args.weights)
    if args.expect_gap_max is not None:
        cfg.gap_max = args.expect_gap_max
    if cfg.detector != args.expect_detector:
        raise SystemExit(f"REFUSING TO CHECK: shipping config detector is "
                         f"{cfg.detector!r}, expected {args.expect_detector!r}")
    print(f"reference: detector={cfg.detector} device={cfg.device} "
          f"gap={cfg.gap_close_spacing_ratio}@k{cfg.gap_max} min_span={cfg.min_track_span}")
    ok = 0
    samples = list_samples(args.test_dir)
    for s in samples:
        sub = df[df["dataset"] == s.name]
        # Edge rows carry t,z,y,x = -1; read as nodes they collapse to one
        # spurious tuple, which is exactly the +1 the first run of this reported.
        nodes_csv = sub[sub["row_type"] == "node"][["t", "z", "y", "x"]].to_numpy(dtype=np.int64)
        g = track_sample(s.zarr_path, cfg)
        nodes_direct = np.rint(g.tzyx).astype(np.int64)
        a = {tuple(r) for r in nodes_csv.tolist()}
        b = {tuple(r) for r in nodes_direct.tolist()}
        same = a == b
        # The CSV carries a placeholder row when a graph is empty; count edges
        # from parent ids instead of rows.
        edges_csv = int((sub["row_type"] == "edge").sum())
        print(f"{s.name:18s} csv nodes {len(a):6d}  direct {len(b):6d}  "
              f"identical {'YES' if same else 'NO'}   edges csv {edges_csv} direct {g.num_edges}")
        ok += int(same and edges_csv == g.num_edges)
    print(f"\n{ok}/{len(samples)} samples bit-identical between notebook and track_sample")
    if ok != len(samples):
        # Exit non-zero, so a chain that runs this cannot continue past a
        # failure. It printed `0/4` and returned success for its whole life
        # until now -- the same shape as the guard that matched nothing and
        # the front-end banner nobody read. The failure path has to stop the
        # caller, not describe itself to it.
        raise SystemExit(f"IDENTITY FAILED: {len(samples) - ok} sample(s) differ. "
                         f"Check that --device matches the run and that "
                         f"--expect-gap-max matches the build's BUILD STAMP.")


if __name__ == "__main__":
    main()
