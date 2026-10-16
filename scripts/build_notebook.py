#!/usr/bin/env python
"""Assemble the Kaggle inference notebook from the real source modules.

The notebook is generated, never hand-maintained: a hand-copied duplicate of the
operating point already caused one silent regression (stale argparse defaults
overriding TrackConfig). Everything the notebook runs is the same code we score
locally, so the two cannot drift.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "biohub"

# Inference path only. `score.py` is deliberately excluded: it is the only module
# that imports tracksdata/polars, and it plays no part in producing a submission.
MODULES = ["data.py", "graph.py", "postprocess.py", "detect.py", "hostdet.py",
           "motion.py", "link.py", "pipeline.py"]


def strip_module(text: str) -> str:
    out = []
    for line in text.splitlines():
        if re.match(r"^from \.\w+ import|^from \. import|^from __future__ import", line):
            continue
        out.append(line)
    return "\n".join(out).strip()


def build_code() -> str:
    parts = [
        "from __future__ import annotations",
        "import json, re, sys, time, os",
        "from dataclasses import dataclass, field",
        "from pathlib import Path",
    ]
    for m in MODULES:
        body = strip_module((SRC / m).read_text(encoding="utf-8"))
        parts.append(f"# {'=' * 68}\n# {m}\n# {'=' * 68}\n{body}")
    return "\n\n\n".join(parts)


INSTALL = """
# Offline dependency install, exactly as the competition's own baseline notebook
# does it: the runtime ships no zarr/numcodecs and code competitions run without
# internet, so the wheels live in an attached dataset and pip uses --no-index.
import subprocess, sys, glob, os

# By content, not by name: the directory that holds a zarr wheel is the wheels
# dataset, wherever Kaggle decides to mount it. Name-and-layout matching already
# broke once here -- a kernel created today mounts datasets under
# /kaggle/input/datasets/... while older kernels get /kaggle/input/<slug>.
OURS = "biohub-selfdev-wheels"
CANDS = (["/kaggle/input/" + OURS]                                   # legacy flat
         + sorted(glob.glob("/kaggle/input/**/" + OURS, recursive=True)))  # nested
FALLBACK = ([os.path.dirname(w) for w in
             glob.glob("/kaggle/input/**/zarr-*.whl", recursive=True)]
            + glob.glob("/kaggle/input/**/*wheel*", recursive=True))
WHEELS = next((p for p in CANDS if os.path.isdir(p)), None)
if WHEELS is None:
    # Only after ours is genuinely absent, and loudly: the support pack ships a
    # wheels directory too, so a bare content match silently pinned somebody
    # else's environment (zarr 3.2.1 against our 3.3.0) on a run that succeeded.
    WHEELS = next((p for p in FALLBACK if os.path.isdir(p)), None)
    if WHEELS is not None:
        print(f"WARNING: {OURS} not found; falling back to {WHEELS} -- this is NOT "
              f"the pinned environment the notebook was verified against", flush=True)
if WHEELS is None:
    # Say what IS mounted, not only what is missing. "not attached" and "attached
    # under a name the glob misses" produce the same message otherwise, and a
    # failure that cannot distinguish its own causes costs a whole run to
    # diagnose.
    root = "/kaggle/input"
    seen = sorted(os.listdir(root)) if os.path.isdir(root) else "<no /kaggle/input>"
    raise SystemExit(f"wheels dataset not attached; add yuyizhu/biohub-selfdev-wheels. "
                     f"mounted under {root}: {seen}")
print("wheels:", WHEELS, sorted(os.listdir(WHEELS))[:12])

subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index",
     "--find-links", WHEELS, "zarr>=3.0.10"],
    check=True,
)
import zarr, numcodecs, numpy
print("zarr", zarr.__version__, "| numcodecs", numcodecs.__version__, "| numpy", numpy.__version__)
"""

DRIVER = '''
# ======================================================================
# Kaggle inference driver
# ======================================================================
import numpy as np, torch, time, glob

# The hidden test set is swapped in at rerun and is ~the size of the training
# set (199 volumes) against a hard 12 h limit, i.e. ~217 s/volume. We measure as
# we go and degrade rather than time out: a slower-but-complete submission beats
# a perfect one that never finishes.
TIME_BUDGET_S = float(os.environ.get("BIOHUB_TIME_BUDGET_S", 11.0 * 3600))
START = time.time()

# Verified by a diagnostic kernel, and matches the host's own baseline notebook.
CANDIDATES = [
    Path("/kaggle/input/competitions/biohub-cell-tracking-during-development/test"),
    Path("/kaggle/input/biohub-cell-tracking-during-development/test"),
    Path("data/test"),
]
# and by content, for the same reason the wheels lookup now is: any directory
# named `test` that holds .zarr volumes is the test directory.
CANDIDATES += [Path(d) for d in sorted(glob.glob("/kaggle/input/**/test", recursive=True))
               if glob.glob(os.path.join(d, "*.zarr"))]
TEST_DIR = next((p for p in CANDIDATES if p.exists()), None)
if TEST_DIR is None:
    for root in Path("/kaggle/input").glob("*"):
        cand = root / "test"
        if cand.exists():
            TEST_DIR = cand
            break
if TEST_DIR is None:
    raise SystemExit("could not locate the test directory")

OUT = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() \
      else Path("submission.csv")

samples = list_samples(TEST_DIR)
print(f"test dir: {TEST_DIR}  samples: {len(samples)}", flush=True)
if not samples:
    raise SystemExit(f"no .zarr samples under {TEST_DIR}")


def pick_device() -> str:
    """Return a device that actually works, not one that merely reports available.

    Kaggle can allocate a Tesla P100 (sm_60) while its PyTorch build only ships
    sm_70+. There `torch.cuda.is_available()` is True but every kernel launch
    fails, so probe with a real op instead of trusting the flag.
    """
    if not torch.cuda.is_available():
        print("cuda: not available -> cpu", flush=True)
        return "cpu"
    try:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        probe = torch.zeros(8, 8, device="cuda")
        probe = (probe + 1).sum().item()
        assert probe == 64
        print(f"cuda: OK  {name}  sm_{cap[0]}{cap[1]}", flush=True)
        return "cuda"
    except Exception as exc:
        print(f"cuda: PRESENT BUT UNUSABLE ({exc!r}) -> falling back to cpu", flush=True)
        return "cpu"


DEVICE = pick_device()

cfg = TrackConfig()
cfg.device = DEVICE

# --- build stamp ------------------------------------------------------------
# Written by build_notebook.py, not read from the environment: Kaggle sets no
# variables, so a run-time override cannot reach a scoring run and anything
# meant to differ between the two builds has to be baked in here.
#
# The line is printed so the *push guard* can read the configuration back out of
# the built artifact and compare it against what the operator says they are
# pushing. Those two sides have independent sources -- the file, and the human's
# stated intent -- which is the whole point: a check whose two sides are stamped
# by the same builder confirms nothing.
cfg.gap_max = __GAP_MAX__
BUILD_VARIANT = "__VARIANT__"
print(f"BUILD STAMP: variant={BUILD_VARIANT} detector={cfg.detector} "
      f"gap_max={cfg.gap_max} gap_ratio={cfg.gap_close_spacing_ratio} "
      f"min_span={cfg.min_track_span} out_span={cfg.output_min_track_span}",
      flush=True)

# The public detection front end (see hostdet.py). The support pack is attached
# as a dataset; its weights directory is located by layout rather than by a
# hard-coded slug so a re-upload under another name still resolves.
PACK_CANDS = ([Path("/kaggle/input/biohub-tracking-support-pack-50ep-v1")]
              + [Path(p) for p in glob.glob("/kaggle/input/*support*pack*")]
              + [Path(p) for p in glob.glob("/kaggle/input/**/*support*pack*",
                                            recursive=True)]
              + [Path(p).parent for p in
                 glob.glob("/kaggle/input/**/edge_predictor_best.pth", recursive=True)]
              + [Path("work/pub/supportpack")])
HOST_DIR = None
for root in PACK_CANDS:
    for cand in (root / "weights/unet_transformer/split_0", root):
        if (cand / "edge_predictor_best.pth").exists() and (cand / "config.json").exists():
            HOST_DIR = cand
            break
    if HOST_DIR is not None:
        break
if HOST_DIR is None and os.environ.get("BIOHUB_DETECTOR", "dog") == "host":
    raise SystemExit("support pack not attached; add pilkwang/biohub-tracking-support-pack-50ep-v1")
# The DoG front end is the shipping one. The public board settled this: the host
# checkpoint scored 0.872 against our own 0.876, so its local +0.0995 was
# in-sample (those 199 samples are its training embryos, and our DoG has no
# training set). Selecting it needs an explicit opt-in, never a default.
if os.environ.get("BIOHUB_DETECTOR", "dog") == "host":
    cfg.detector = "host"
    cfg.host_weights_dir = str(HOST_DIR)
    print(f"host front end (opt-in): {HOST_DIR}  thr={cfg.host_threshold}  "
          f"tta={cfg.host_tta}  attrs={cfg.host_quantiles_from_attrs}", flush=True)
else:
    print(f"detector: {cfg.detector}  q={cfg.response_quantile}"
          f"/{cfg.response_quantile_dense}  gap={cfg.gap_close_spacing_ratio}"
          f"@k{cfg.gap_max}  min_span={cfg.min_track_span}", flush=True)
# An assertion, not a print. Every earlier drift here was visible in a log line
# that was read past: a stale notebook shipped because a failed build did not
# block the push, a chain guard that silently matched nothing, and this front
# end, announced on every single build. The check has to stop the run.
_EXPECT = os.environ.get("BIOHUB_EXPECT_DETECTOR", "dog")
if cfg.detector != _EXPECT:
    raise SystemExit(
        f"REFUSING TO RUN: detector is {cfg.detector!r} but BIOHUB_EXPECT_DETECTOR "
        f"is {_EXPECT!r}. The shipping front end is the DoG detector; the host "
        f"checkpoint scored 0.872 against it on the public board. Set "
        f"BIOHUB_EXPECT_DETECTOR=host to run it deliberately."
    )
print(f"operating point: basis={cfg.threshold_basis} q={cfg.response_quantile} "
      f"nms={cfg.nms_radius_um}um link={cfg.max_link_dist_um}um "
      f"cap_k={cfg.frame_cap_k} subvoxel={cfg.subvoxel} "
      f"null_cost={cfg.null_cost_um} min_span={cfg.min_track_span} "
      f"motion={cfg.use_motion}", flush=True)

graphs, degraded, errors, deadline_hit = {}, False, 0, False
# Zero until the first sample has been timed, so the deadline check below cannot
# fire before there is a real per-sample estimate to compare against.
per_sample = 0.0
density: list[float] = []
for i, s in enumerate(samples, 1):
    remaining = TIME_BUDGET_S - (time.time() - START)
    left = len(samples) - i + 1
    if not degraded and i > 1 and remaining / max(left, 1) < per_sample * 1.15:
        # Motion estimation is the expensive stage; dropping it keeps every
        # remaining sample scored instead of losing the tail to a timeout.
        cfg.use_motion = False
        degraded = True
        print(f"!! time budget tight ({remaining/60:.0f} min for {left} samples) "
              f"-> disabling motion estimation", flush=True)
    # Hard deadline. The submission is written once, after this loop, so a run
    # that is killed at the wall clock produces no file at all and scores zero --
    # even having tracked 150 of 199 samples. Stopping early and emitting empty
    # graphs for the remainder keeps whatever was finished. This is not a
    # degradation choice, it is the difference between a partial score and none:
    # the CPU fallback runs at 779 s/sample, 43 h against a 12 h limit, and the
    # degradation ladder above tops out at 1.48x, so on any non-T4 allocation
    # this branch is the one that executes.
    if remaining <= per_sample * 1.10:
        print(f"!! deadline: {remaining/60:.0f} min left, {left} samples "
              f"unprocessed -> emitting empty graphs and writing what we have",
              flush=True)
        deadline_hit = True
        for rest in samples[i - 1:]:
            graphs.setdefault(rest.name, TrackGraph(np.zeros((0, 4)), np.zeros((0, 2))))
        break
    t0 = time.time()
    try:
        g = track_sample(s.zarr_path, cfg)
    except Exception as exc:
        # Emit an empty graph so a single bad volume cannot drop a dataset from
        # the submission -- but never let tolerance swallow the signal: a run
        # that is failing broadly must fail loudly rather than ship zeros.
        errors += 1
        print(f"  ERROR on {s.name}: {exc!r} -> empty graph "
              f"({errors}/{i} failed so far)", flush=True)
        if errors >= 3 and errors == i:
            raise RuntimeError(
                f"every one of the first {i} samples failed -- aborting instead of "
                f"writing an empty submission. Last error: {exc!r}"
            ) from exc
        if i >= 10 and errors > 0.25 * i:
            raise RuntimeError(
                f"{errors}/{i} samples failed (>25%) -- aborting rather than "
                f"shipping a mostly-empty submission. Last error: {exc!r}"
            ) from exc
        g = TrackGraph(np.zeros((0, 4)), np.zeros((0, 2)))
    dt = time.time() - t0
    per_sample = dt if i == 1 else 0.7 * per_sample + 0.3 * dt
    graphs[s.name] = g
    q90 = image_density_proxy(s.zarr_path)
    density.append(q90)
    if i <= 5 or i % 20 == 0 or i == len(samples):
        # Node count and link residual are the two things about the hidden set we
        # can observe at all. The residual is a kinematics probe: the link gate is
        # set from displacement measured on two training embryos, and a
        # spacing-adaptive gate does not track speed, so an embryo imaged at a
        # different interval would show here before it showed in the score.
        # q90/Q are diagnostics only, and nothing reads them back. The density
        # axis moves the score far more than anything we tune (Q1 ~0.89 vs Q4
        # ~0.67), it is the most likely cause of local-to-leaderboard drift, and
        # `est_total` cannot be computed here because it lives in the GT. This
        # is the one chance to observe which part of that axis the hidden set
        # occupies, and the run log is visible after scoring.
        print(f"[{i}/{len(samples)}] {s.name} nodes={g.num_nodes} edges={g.num_edges} "
              f"q90={q90:.0f} Q{density_quartile(q90)} "
              f"res_p50={getattr(g, 'residual_p50', float('nan')):.2f}um "
              f"res_p75={getattr(g, 'residual_p75', float('nan')):.2f}um "
              f"{dt:.1f}s  elapsed={(time.time()-START)/60:.1f}min", flush=True)

# The hidden set's own density profile, on the ruler calibrated against the
# training quartiles. This decides which local statistic should have been
# ranking candidates: a Q1-heavy hidden set means the pooled mean was the right
# target and the Q4 floor was over-insured; a Q4-heavy one means the reverse.
if density:
    d = [x for x in density if x == x]
    if d:
        hist = [sum(1 for x in d if density_quartile(x) == q) for q in (1, 2, 3, 4)]
        d_sorted = sorted(d)
        print("")
        print(f"hidden-set density: n={len(d)}  q90 median={d_sorted[len(d)//2]:.0f}"
              f"  min={d_sorted[0]:.0f}  max={d_sorted[-1]:.0f}", flush=True)
        print(f"  implied quartiles Q1/Q2/Q3/Q4 = {hist}"
              f"   (training set is 50/50/50/49)", flush=True)
        print("")

# Sample-level guard, applied once every sample is tracked because its reference
# is the test set's own median -- not a calibrated constant, so a uniformly
# denser or sparser hidden set moves the reference with it and nothing fires.
if graphs and not deadline_hit:
    # Skipped after a deadline, not merely guarded against a zero median. The
    # guard looks for a sample that is anomalous among its peers, and after a
    # timeout the peers are "the ones that ran first" rather than a
    # representative sample -- there is no reference to compare against, so it
    # can only do harm.
    # 8.0, not 5.0: under the host detector node counts track true cell counts
    # and the densest training sample sits at 4.64x the set median (p99 3.73x),
    # leaving 8% headroom on a rail that would truncate a legitimate sample; the
    # blow-ups this guard exists for sat at 16.9x and 37.6x and stay caught.
    # Bit-identical on the training set: 0 clamps at either value.
    # The other arm first: a sample whose sigmoid is shifted admits far fewer
    # nodes than its peers at the fixed threshold and would score zero; it is
    # re-tracked from the floor subset kept in memory (no re-inference), within
    # the remaining budget. Zero-calibration: the reference is the set's median.
    graphs, retracked = underdetection_pass(
        graphs, {s.name: s.zarr_path for s in samples}, cfg,
        time_left=lambda: TIME_BUDGET_S - (time.time() - START), per_sample=per_sample)
    # "0 flagged" would imply the guard ran and found nothing. On the DoG path it
    # cannot run at all -- it needs the host extractor's floor subset -- and a log
    # line that reads like a passing check when the check is inapplicable is the
    # same failure that nearly shipped the wrong front end today.
    print(f"under-detection guard: {len(retracked)} sample(s) flagged"
          if cfg.detector == "host" else
          "under-detection guard: not applicable (DoG front end has no floor subset)",
          flush=True)
    for line in retracked:
        print("   ", line, flush=True)
    graphs, clamped = cross_sample_guard(graphs, 8.0)
    print(f"cross-sample guard: {len(clamped)} sample(s) clamped", flush=True)
    for line in clamped:
        print("   ", line, flush=True)

tot = sum(g.num_nodes for g in graphs.values())
if tot == 0:
    raise RuntimeError("submission would contain zero nodes -- refusing to write it")
write_submission(graphs, OUT)
print("")
print(f"wrote {OUT}: {len(graphs)} datasets, {tot} nodes, "
      f"{sum(g.num_edges for g in graphs.values())} edges")
print(f"total runtime {(time.time()-START)/60:.1f} min")
'''


# The two builds this project ships. `gap_max` is the only field that differs,
# and it differs on a measured axis rather than a swept one: gap-4 scores lower
# where the board is (-0.0027) and higher on every harder regime we can find
# (Q4 +0.0064, the harder embryo +0.0100 with a CI excluding zero), so it earns
# the second slot precisely by being worse on the public split.
VARIANTS = {
    "main":  {"gap_max": 1, "kernel_id": "yuyizhu/biohub-selfdev-inference",
              "stem": "biohub-selfdev-inference", "stage": "work/submit"},
    "hedge": {"gap_max": 4, "kernel_id": "yuyizhu/biohub-selfdev-hedge",
              "stem": "biohub-selfdev-hedge", "stage": "work/submit_hedge"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="main")
    args = ap.parse_args()
    v = VARIANTS[args.variant]

    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": INSTALL.strip().splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": (build_code() + "\n").splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": (DRIVER.strip()
                                       .replace("__GAP_MAX__", str(v["gap_max"]))
                                       .replace("__VARIANT__", args.variant)
                                       ).splitlines(keepends=True)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    out = ROOT / "work" / "kernel" / f"{v['stem']}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Jupyter compiles each cell independently, so check them the same way --
    # concatenating would wrongly reject a `from __future__` at a cell's top.
    cells = ["".join(c["source"]) for c in nb["cells"]]
    for i, c in enumerate(cells):
        compile(c, f"<cell {i}>", "exec")     # fail loudly here, not on Kaggle
    # The local-run script skips the Kaggle-only offline install cell.
    src = (chr(10) * 2).join(cells[1:])
    if "__GAP_MAX__" in src or "__VARIANT__" in src:
        raise SystemExit("build stamp not substituted -- refusing to write")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (out.parent / f"_nb_as_script_{args.variant}.py").write_text(src, encoding="utf-8")
    if args.variant == "main":     # the name the verification chain already uses
        (out.parent / "_nb_as_script.py").write_text(src, encoding="utf-8")
    print(f"wrote {out}  ({len(src.splitlines())} lines, compiles OK)")
    print(f"variant {args.variant}: gap_max={v['gap_max']}  kernel={v['kernel_id']}  "
          f"stage={v['stage']}")


if __name__ == "__main__":
    main()
