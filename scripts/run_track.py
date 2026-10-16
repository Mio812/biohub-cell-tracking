#!/usr/bin/env python
"""Run the self-developed tracker over a split and score it exactly.

Reports the official score, plus a per-embryo breakdown. With only two training
embryos, the per-embryo split *is* our leave-one-embryo-out estimate, and it is
the number we make decisions on — not the pooled score (see docs/NOTES.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import list_samples  # noqa: E402
from biohub.graph import write_submission  # noqa: E402
from biohub.pipeline import TrackConfig, track_sample  # noqa: E402
from biohub.postprocess import cross_sample_guard  # noqa: E402
from biohub.score import score_run  # noqa: E402


def provenance(cfg, tag: str, detections_dir: Path | None = None,
               cross_sample_k: float | None = None,
               det_threshold: float | None = None) -> dict:
    """What this measurement was computed on.

    Three archived numbers were found attached to the wrong object in one
    session -- a detector conclusion measured on a checkpoint nobody runs, a
    post-processing gain priced on a three-version-stale graph cache, and the
    same gain priced in the opposite module order from the one the code calls.
    None was a modelling error; each was a correct number whose object had moved.

    The drift audit asks what is claimed to be running and is not. This asks the
    complement: what was this number computed on, and is that still the thing?
    Hash the code, name the config, record the stage order -- the three lines
    that would have caught all three instances, at nearly zero cost.
    """
    src = ROOT / "src/biohub"
    code = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16]
            for f in sorted(src.glob("*.py"))}
    order = ["detect", "link", "filter_short_tracks"]
    if getattr(cfg, "gap_close_spacing_ratio", None):
        order.append("close_one_frame_gaps")
    if cfg.division_forks_per_sample:
        order.append("add_division_forks")
    out = {"tag": tag,
           "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "code_sha256": code,
           "postprocess_order": order,
           # CLI-only, so it never reached the record: v13's setting is unknown.
           "cross_sample_k": cross_sample_k,
           "division_fine_peaks": bool(getattr(cfg, "division_fine_peaks", False))}
    if detections_dir is not None:
        pv = detections_dir / "PROVENANCE.json"
        out["detections_source"] = {
            "dir": str(detections_dir),
            "provenance": json.loads(pv.read_text(encoding="utf-8")) if pv.exists() else "UNSTAMPED",
        }
        out["postprocess_order"] = ["external_detections"] + order[1:]
        out["detections_source"]["det_threshold"] = det_threshold
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/train")
    ap.add_argument("--out", type=Path, default=ROOT / "work/preds")
    ap.add_argument("--csv", type=Path, default=None, help="Also write a submission CSV.")
    ap.add_argument("--save-graphs", type=Path, default=None,
                    help="Persist the predicted graphs (npz per sample). Needed by "
                         "any downstream analysis of graph structure -- the metric "
                         "rows alone cannot reconstruct them.")
    ap.add_argument("--limit", type=int, default=None, help="Only the first N samples.")
    ap.add_argument("--frames", type=int, default=None, help="Only the first N timepoints.")
    ap.add_argument("--no-score", action="store_true")
    # Operating point. Defaults are deliberately None: TrackConfig is the single
    # source of truth, and a stale duplicate here once silently overrode the
    # measured operating point. Only explicitly-passed flags override it.
    ap.add_argument("--sigma-lo", type=float, default=None)
    ap.add_argument("--sigma-hi", type=float, default=None)
    ap.add_argument("--sigma-n", type=int, default=None)
    ap.add_argument("--nms-radius-um", type=float, default=None)
    ap.add_argument("--response-quantile", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-link-dist-um", type=float, default=None)
    ap.add_argument("--consensus-k", type=int, default=None)
    ap.add_argument("--consensus-passes", type=int, default=None)
    ap.add_argument("--no-motion", action="store_true")
    # Tier 0 levers, one at a time. Their target is the Q4 floor, not the pooled
    # mean: at Q4 a wrong link corrected is tp+1/fp-1/fn-1, so recovering half of
    # the 156 cost+assignment failures moves edgeJ 0.628 -> 0.677 (+7.9%) there
    # while moving pooled only ~+1.2%. Judging them on pooled would reject all
    # three, the same shape of error as judging v2 without pairing.
    ap.add_argument("--subvoxel", action="store_true")
    ap.add_argument("--null-cost-um", type=float, default=None)
    ap.add_argument("--min-track-span", type=int, default=None)
    ap.add_argument("--link-gate-ratio", type=float, default=None,
                    help="Link gate as a multiple of the frame's own median "
                         "detection spacing. 0.87 sits near the optimum at both "
                         "density extremes; a constant gate cannot.")
    ap.add_argument("--guard-ratio", type=float, default=None,
                    help="Node-count ratio above which loosening is reverted.")
    ap.add_argument("--dense-quantile", type=float, default=None,
                    help="Detection quantile for dense samples ('none' disables).")
    ap.add_argument("--no-dense-quantile", action="store_true",
                    help="Use one detection quantile everywhere.")
    ap.add_argument("--division-forks", type=int, default=None,
                    help="Second-daughter edges per sample (0 disables).")
    ap.add_argument("--gate-pass0-ratio", type=float, default=None,
                    help="Separate, wider gate for the motion-estimation pass.")
    ap.add_argument("--cross-sample-k", type=float, default=None,
                    help="Clamp samples above k x the SET median node count. "
                         "Guards sample-level collapse, which frame_cap_k cannot: "
                         "if every frame over-detects together the per-sample "
                         "median rises with them and the frame cap never fires.")
    ap.add_argument("--only-embryo", default=None,
                    help="restrict to samples of one embryo prefix, e.g. 6bba (the one "
                         "DeepCenter never saw)")
    ap.add_argument("--deepcenter-weights", type=Path,
                    default=ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt")
    ap.add_argument("--detector", default=None,
                    choices=["dog", "host", "host_budget", "deepcenter", "dog_dcbudget"],
                    help="override cfg.detector; host_budget takes host positions at DoG's "
                         "per-frame count (cache via --detections-dir, or live)")
    ap.add_argument("--detections-dir", type=Path, default=None,
                    help="Swap the detection stage for cached per-frame nodes "
                         "({name}.npz with t, zyx, score). Everything downstream "
                         "runs exactly as shipped -- the instrument for 'does a "
                         "better front end pay without re-sweeping anything'.")
    ap.add_argument("--det-threshold", type=float, default=None,
                    help="With --detections-dir: keep cached nodes with score > this. "
                         "The cache is written at their default 0.5; 0.99 lands at "
                         "N/N_true 0.958 with recall flat (-0.0005) and saves 2.3% on "
                         "the node term -- strictly dominant, and a threshold on OUR "
                         "downstream is our scope, not a copied knob.")
    ap.add_argument("--frame-cap-k", type=str, default=None,
                    help="Per-frame cap as a multiple of the sample's median count; "
                         "'none' disables. Anchored on DoG statistics: with an "
                         "external detector it is a mechanism that should not exist, "
                         "so disable it when measuring the swapped front end.")
    ap.add_argument("--gap-max", type=int, default=None,
                    help="Consecutive missing frames gap closing bridges (default 1).")
    ap.add_argument("--output-min-span", type=int, default=None,
                    help="Second span filter applied AFTER gap closing (their "
                         "OUTPUT_MIN_TRACK_LEN position).")
    ap.add_argument("--fine-peaks", action="store_true",
                    help="Fork-module sidecar: fine peaks from the cache/detector "
                         "as virtual second-daughter candidates.")
    ap.add_argument("--gap-close-ratio", type=float, default=None,
                    help="Gap-closing gate as a multiple of per-frame spacing; "
                         "0 disables. Pin to 0 to pair against a pre-gap-closing run.")
    ap.add_argument("--tag", type=str, default="run")
    args = ap.parse_args()

    cfg = TrackConfig()
    if None not in (args.sigma_lo, args.sigma_hi, args.sigma_n):
        cfg.sigmas_um = np.geomspace(args.sigma_lo, args.sigma_hi, args.sigma_n)
    for flag, attr in (
        ("nms_radius_um", "nms_radius_um"),
        ("response_quantile", "response_quantile"),
        ("top_k", "top_k"),
        ("max_link_dist_um", "max_link_dist_um"),
        ("consensus_k", "consensus_k"),
        ("consensus_passes", "consensus_passes"),
    ):
        v = getattr(args, flag)
        if v is not None:
            setattr(cfg, attr, v)
    if args.no_motion:
        cfg.use_motion = False
    if args.subvoxel:
        cfg.subvoxel = True
    if args.null_cost_um is not None:
        cfg.null_cost_um = args.null_cost_um
    if args.gap_close_ratio is not None:
        cfg.gap_close_spacing_ratio = args.gap_close_ratio
    if args.fine_peaks:
        cfg.division_fine_peaks = True
    if args.output_min_span is not None:
        cfg.output_min_track_span = args.output_min_span
    if args.gap_max is not None:
        cfg.gap_max = args.gap_max
    if args.detector is not None:
        cfg.detector = args.detector
    if cfg.detector in ("deepcenter", "dog_dcbudget"):
        cfg.deepcenter_weights = str(args.deepcenter_weights)
    if args.frame_cap_k is not None:
        cfg.frame_cap_k = None if args.frame_cap_k.lower() == "none" else float(args.frame_cap_k)
    if args.min_track_span is not None:
        cfg.min_track_span = args.min_track_span
    if args.link_gate_ratio is not None:
        cfg.link_gate_spacing_ratio = args.link_gate_ratio
    if args.gate_pass0_ratio is not None:
        cfg.link_gate_pass0_ratio = args.gate_pass0_ratio
    if args.division_forks is not None:
        cfg.division_forks_per_sample = args.division_forks
    if args.guard_ratio is not None:
        cfg.density_q_max_ratio = args.guard_ratio
    if args.dense_quantile is not None:
        cfg.response_quantile_dense = args.dense_quantile
    if args.no_dense_quantile:
        cfg.response_quantile_dense = None
    print(f"operating point: q={cfg.response_quantile} nms={cfg.nms_radius_um}um "
          f"link={cfg.max_link_dist_um}um motion={cfg.use_motion} "
          f"cap_k={cfg.frame_cap_k} subvoxel={cfg.subvoxel} "
          f"null_cost={cfg.null_cost_um} min_span={cfg.min_track_span} "
          f"sigmas={cfg.sigmas_um[0]:.2f}..{cfg.sigmas_um[-1]:.2f}um")

    samples = list_samples(args.data_dir)
    if args.only_embryo:
        samples = [s for s in samples if s.name.startswith(args.only_embryo)]
    if args.limit:
        samples = samples[: args.limit]
    if not samples:
        raise SystemExit(f"no samples under {args.data_dir}")

    frames = range(args.frames) if args.frames else None
    preds, timings = {}, []
    for i, s in enumerate(samples, 1):
        t0 = time.time()
        dets = None
        if args.detections_dir is not None:
            z = np.load(args.detections_dir / f"{s.name}.npz")
            dets = {}
            keep = np.ones(len(z["t"]), bool)
            if args.det_threshold is not None:
                keep = z["score"] > args.det_threshold
            for t in np.unique(z["t"]):
                m = (z["t"] == t) & keep
                dets[int(t)] = (z["zyx"][m].astype(np.float64), z["score"][m].astype(np.float64))
            if "ft" in z and cfg.division_fine_peaks:
                fkeep = np.ones(len(z["ft"]), bool)
                if args.det_threshold is not None:
                    fkeep = z["fscore"] > args.det_threshold
                fine = {}
                for t in np.unique(z["ft"]):
                    m = (z["ft"] == t) & fkeep
                    fine[int(t)] = (z["fzyx"][m].astype(np.float64), z["fscore"][m].astype(np.float64))
                pv = args.detections_dir / "PROVENANCE.json"
                pk = None
                if pv.exists():
                    pk = json.loads(pv.read_text(encoding="utf-8")).get("contract", {}).get("pool_kernel_um")
                dets = (dets, fine, pk)
        g = track_sample(s.zarr_path, cfg, frames=frames, detections=dets)
        dt = time.time() - t0
        timings.append(dt)
        preds[s.name] = g
        print(f"[{i}/{len(samples)}] {s.name:<34} nodes={g.num_nodes:>6} "
              f"edges={g.num_edges:>6} div={g.num_divisions():>4}  {dt:.1f}s", flush=True)

    if args.save_graphs:
        args.save_graphs.mkdir(parents=True, exist_ok=True)
        for name, g in preds.items():
            np.savez_compressed(args.save_graphs / f"{name}.npz",
                                tzyx=g.tzyx.astype(np.float32),
                                edges=g.edges.astype(np.int32))
        (args.save_graphs / "PROVENANCE.json").write_text(
            json.dumps(provenance(cfg, args.tag, args.detections_dir, args.cross_sample_k, args.det_threshold)
                       | {"config": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                     for k, v in cfg.__dict__.items()}},
                       indent=1, default=str), encoding="utf-8")
        print(f"saved {len(preds)} graphs -> {args.save_graphs} (+PROVENANCE.json)")

    if args.cross_sample_k:
        preds, clamped = cross_sample_guard(preds, args.cross_sample_k)
        print(f"cross-sample guard at {args.cross_sample_k}x the set median: "
              f"{len(clamped)} sample(s) clamped")
        for line in clamped:
            print(f"    {line}")

    if args.csv:
        write_submission(preds, args.csv)
        print(f"wrote {args.csv}")

    if args.no_score:
        return

    summary, rows = score_run(preds, args.data_dir)
    by_embryo: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_embryo[r["dataset"].split("_")[0]].append(r)

    print("\n=== per-sample ===")
    print(f"{'sample':<34} {'edgeJ':>7} {'adjJ':>7} {'ratio':>7} {'recall':>7} {'divJ_tp/fp/fn':>16}")
    for r in rows:
        print(f"{r['dataset']:<34} {r['edge_jaccard']:>7.4f} {r['adj_edge_jaccard']:>7.4f} "
              f"{r['total_node_ratio']:>7.3f} {r['node_recall']:>7.4f} "
              f"{r['division_tp']:>5}/{r['division_fp']}/{r['division_fn']}")

    from biohub.score import summarise  # noqa: E402
    print("\n=== per-embryo (our LOEO proxy) ===")
    for emb in sorted(by_embryo):
        s = summarise(by_embryo[emb])
        print(f"  embryo {emb}: score={s['score']:.4f}  adjJ={s['adj_edge_jaccard']:.4f}  "
              f"edgeJ={s['edge_jaccard']:.4f}  recall={s['node_recall']:.4f}  n={s['n']}")

    print(f"\n=== OVERALL ===\n  score            {summary['score']:.4f}")
    print(f"  adj_edge_jaccard {summary['adj_edge_jaccard']:.4f}")
    print(f"  edge_jaccard     {summary['edge_jaccard']:.4f}")
    print(f"  division_jaccard {summary['division_jaccard']}")
    print(f"  node_recall      {summary['node_recall']:.4f}")
    print(f"  mean time/sample {np.mean(timings):.1f}s")

    args.out.mkdir(parents=True, exist_ok=True)
    rec = {"tag": args.tag, "provenance": provenance(cfg, args.tag, args.detections_dir, args.cross_sample_k, args.det_threshold), "config": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                       for k, v in cfg.__dict__.items()},
           "summary": {k: (None if isinstance(v, float) and v != v else v)
                       for k, v in summary.items()},
           "per_embryo": {e: summarise(rs)["score"] for e, rs in by_embryo.items()},
           "rows": rows}
    p = args.out / f"{args.tag}.json"
    p.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(f"  saved -> {p}")


if __name__ == "__main__":
    main()
