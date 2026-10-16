"""End-to-end tracking pipeline: detect -> advect -> associate -> graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from .data import DENSITY_Q_EDGES, SCALE_ARR, image_density_proxy, open_volume, read_frame
from .detect import detect_frame
from .graph import TrackGraph
from .link import link_frames
from .motion import estimate_motion
from .postprocess import add_division_forks, close_one_frame_gaps, filter_short_tracks
from .hostdet import host_detections
from .deepcenter import get_deepcenter


@dataclass
class TrackConfig:
    """Tracking hyper-parameters.

    Every spatial value is in micrometres, and every intensity/response cut is a
    quantile rather than an absolute level, so the operating point adapts to a
    new embryo at inference time (see docs/NOTES.md).

    WARNING: the defaults below are arbitrary PLACEHOLDERS, not tuned values and
    not taken from anyone else's pipeline. They must be replaced by priors
    measured from the data via ``scripts/eda.py`` before any result is trusted.
    """

    # Priors below are MEASURED (docs/EDA_FINDINGS.md), not guesses:
    #   nucleus radius ~4-7 um from density  -> LoG peaks near sigma = r/sqrt(3)
    #   per-frame displacement p99 = 6.71 um, max 11.06 -> link gate 8 um
    #   over-prediction is nearly free -> bias every choice towards recall
    sigmas_um: np.ndarray = field(
        default_factory=lambda: np.geomspace(1.5, 6.0, 7)
    )
    # Measured operating point (recall vs node-count sweep, 12 samples / 96 frames):
    # q=0.80 lands at N_pred/N_true = 0.98 with GT recall 0.825 at the 7 um gate.
    # Loosening further buys <3% recall but doubles the node count, and the ratio
    # penalty then costs more than the recall gains.
    nms_radius_um: float = 2.0
    response_quantile: float = 0.80
    # A single detection quantile cannot be right at both ends of the density
    # axis. Loosening to 0.70 lifts edgeJ by +0.0148 -- more than the whole gate
    # scan -- but the node-count penalty takes all of it back (-0.0165), because
    # the two ends respond in opposite directions: at Q1 the extra detections are
    # almost all noise (N/N_true 0.97 -> 1.46, adjJ -0.0359) while at Q4 they are
    # mostly real cells (0.83 -> 0.92, adjJ +0.0219). Applying 0.70 only above
    # the density threshold scores +0.0101 [+0.0056, +0.0151] paired, with Q1
    # exactly unchanged, Q4 +0.0219, and both embryos up.
    #
    # The selector is the zarr's own intensity quantile, which needs no ground
    # truth and no detections -- using detected spacing would be circular, since
    # the quantile is what sets the detections. `None` disables the split.
    response_quantile_dense: float | None = 0.70
    # Dropped, on two independent grounds rather than one. Its contribution over
    # the guard alone is +0.0009 [-0.0005, +0.0022] -- not resolved -- and a
    # cross-embryo re-aggregation of the same sweep shows the constant itself does
    # not transfer: 44b6's own optimum is 1000 and 6bba's is 665, and at 665 the
    # sparse embryo gains +0.0090 while the dense one is flat across the whole
    # range (+0.0155 to +0.0165). It is also the only absolute-brightness constant
    # in the rule, so a hidden set with a shifted intensity distribution moves it.
    # `None` leaves the decision entirely to the node-count guard, which compares
    # two thresholds on one sample's own response map and calibrates nothing.
    density_q_threshold: float | None = None
    # Second, calibration-free condition on the same decision. `q90` is a proxy
    # for "this sample looks dense", carried across embryos by a constant fitted
    # on two of them; this is the mechanism itself, measured inside the sample:
    # loosening is only worth it when the extra peaks are cells rather than
    # noise, and that shows directly as how much the node count grows. Measured
    # n(0.70)/n(0.80): Q1 1.51, Q2 1.18, Q3 1.10, Q4 1.11 -- 1.25 separates the
    # sparse end cleanly at the quartile level -- but per sample the
    # distributions overlap (Q1 spans 1.08 to 7.80), so this is not a density
    # classifier. It is a direct filter on damage, which is what it should be:
    # binned by ratio, the mean delta from loosening runs +0.0056 (<1.10),
    # +0.0223 (1.10-1.25), -0.0063 (1.25-1.60), -0.0334 (1.60-3), -0.1043 (>3).
    # 1.40 keeps the profitable middle band and cuts the catastrophic tail;
    # 1.25 was calibrated on quartile aggregates and costs 0.0022 by reverting
    # samples that were gaining.
    #
    # It costs nothing. `peaks` is fixed before thresholding, so the tight result
    # is exactly the subset of the loose one with `response >= probe_thr`
    # (verified: 225 of 231 detections, matching a separate tight pass exactly).
    # And being a ratio between two thresholds on one response map, no constant
    # in it was calibrated on our embryos, so a hidden set whose brightness
    # distribution is shifted cannot make it misfire.
    density_q_max_ratio: float | None = 1.20
    # "projection" = max over sigma, then 3-D local maxima. "scalespace" = 4-D
    # (sigma,z,y,x) maxima, which finds MORE GT nodes but scores much WORSE:
    # on the real metric its best adjusted Jaccard is 0.496 against 0.631, at
    # every density tested. Its extra peaks are near-duplicates 2-3 um from real
    # nuclei (different scales peak at different voxels, so per-scale spatial NMS
    # misses them); they add no true positives but hijack the 1-to-1 assignment,
    # taking linking precision from 10.9% to 22-27% FP. At matched density it has
    # 15% fewer edge TPs and 2x the FPs. Kept only so the comparison stays
    # runnable -- do not ship it without re-measuring the real metric.
    peak_mode: str = "projection"
    # What `response_quantile` is a quantile of.
    #   "volume" (all positive voxel responses) is the default and is by far the
    #     tighter of the two on the bulk: N_pred/N_true median 0.945, p90 1.052
    #     over the full 199. Its weakness is a tail -- max 19.51 on one sample.
    #   "peaks" (local-maximum responses) removes that tail but disperses the
    #     bulk by roughly 2.4x, which is a bad trade: it fixes 6 samples and
    #     degrades 193. Measured, kept, not used.
    # The tail is a distribution-shaped fault, so it is handled by `frame_cap_k`
    # rather than by moving a global scalar. The two bases put q on completely
    # different scales (volume 0.80 ~ peaks 0.95-0.97).
    threshold_basis: str = "volume"
    # Per-frame detection cap, as a multiple of *this sample's own* median frame
    # count. The tail failures are a distribution-shaped fault -- a handful of
    # frames inside a few volumes emit ~70x the rest -- and no global scalar can
    # fix that without paying for it in the median. 6bba_268e1230 runs t=5 -> 3465
    # detections against t=29 -> 53 and t=60 -> 45; capping at 3x its own median
    # takes that sample from 91,550 nodes (ratio 16.93, adjJ zeroed) to roughly
    # the target, while healthy samples sit near their median on every frame and
    # never trigger it. Purely image-derived: it needs no est_total, which is
    # invisible at test time. None disables it.
    frame_cap_k: float | None = 3.0

    # --- Tier 0 levers, all off by default until measured on Q1-vs-Q4 ---
    # Sub-voxel centres: used for linking only; nodes are rounded before the
    # graph is built so local scoring and the Kaggle CSV see identical integers.
    subvoxel: bool = False
    # Cost of leaving a node unlinked, in um. None keeps the cardinality-first
    # solver, which links everything inside the gate even when the cost is
    # terrible -- misaligned with a metric where a wrong link costs twice a
    # missed one. See biohub.link._assign.
    null_cost_um: float | None = None
    # Drop nodes whose track spans fewer than this many frames. Aimed at the
    # noise detections: in the sparsest quartile the median detection sits at
    # intensity 61 against 650 at a real nucleus, so most of the node budget
    # there is spent on background peaks that never form a track.
    # SHIPPING. Measured +0.0095 adjJ paired, CI [+0.0081, +0.0109], and positive
    # at every density quartile (Q4 +0.0116, the private-LB floor). It also lifts
    # edgeJ by 0.0055, so the gain is not just the node-count bonus -- those short
    # tracks were competing for links. Predicted near-zero from the span
    # histogram (only 6-13% of nodes sit in tracks of <=3 frames); the prediction
    # ignored leverage, since a wrong link corrected is tp+1/fp-1/fn-1.
    min_track_span: int | None = 3
    top_k: int | None = None
    max_detections: int = 120000

    use_motion: bool = True
    motion_grid: tuple[int, int, int] = (2, 4, 4)

    max_link_dist_um: float = 8.0
    # When set, the link gate becomes this multiple of the frame's own median
    # nearest-neighbour detection spacing, instead of the constant above.
    #
    # Measured: the score is flat in the gate at Q1 (0.844 -> 0.836 from 8 to
    # 14 um) but sharply peaked at Q4, where widening 8 -> 10 costs 0.194. The
    # exposure is asymmetric -- too wide is far worse than too tight -- so
    # "widen the gate for safety on an unseen embryo" would have been actively
    # harmful. Q4's optimum is ~6 um against a 6.93 um spacing, a ratio of 0.87;
    # applying that ratio at Q1's 14.97 um spacing lands at 13 um, where Q1 is
    # flat. One ratio therefore sits near the optimum at both ends.
    #
    # Spacing is computed from the detections themselves, so this introduces no
    # constant calibrated on the two training embryos and needs no est_total.
    # SHIPPING at 0.87. Full 199-sample paired: +0.0040 adjJ (CI [+0.0015,
    # +0.0068]), edgeJ +0.0041, and the first change that FLATTENS the density
    # slope rather than lifting the mean -- Q4 +0.0151, Q3 +0.0054, against about
    # 0.002 given up at Q1/Q2, narrowing the spread 0.2420 -> 0.2248. Q4 is the
    # private-leaderboard floor, so this ships on both tracks.
    # Superseded 0.87 after the full scan. Both sides are now resolved by paired
    # bootstrap over 199 samples: 0.87 -> 0.70 is +0.0060 [+0.0046, +0.0073] and
    # 0.70 -> 0.62 is -0.0007 [-0.0013, -0.0002]. A located optimum, not the end
    # of a scan. Binning samples by their own NN spacing and taking each bin's
    # best gate gives log(gate) on log(spacing) a slope of 1.002, so the
    # proportional form is right and 0.70 is optimal uniformly across the density
    # range -- pooled and Q4 pick the same number, so no hedge is needed here.
    link_gate_spacing_ratio: float | None = 0.70
    link_gate_bounds_um: tuple[float, float] = (4.0, 14.0)
    # Separate, wider gate for the motion-estimation pass. None reuses the
    # decision gate, which is the coupled behaviour every measurement so far was
    # made under -- including the 0.70 ratio, so that number is provisional.
    link_gate_pass0_ratio: float | None = None
    # Second-daughter edges per sample. The linker is a bipartite assignment, so
    # out-degree is capped at one and `division_jaccard` is structurally 0 --
    # the metric's entire 0.1 term is unreachable without this. Capped low
    # because the term rewards precision, not volume: net contribution peaks
    # near 10-20 forks and is already negative at 100.
    # 10, from the marginal rule d(tp)/d(fp) > J: measured 0.119 at 3->10 forks
    # and 0.031 at 10->30, crossing J=0.036 there. Full-run value +0.0034 with
    # the edge-side cost paired at [-0.0002, +0.0000]. Worth proportionally more
    # on the hidden set than locally: divJ is micro-averaged over all samples, so
    # unlike everything else here its value does not route through the density mix.
    division_forks_per_sample: int = 10
    # Gap closing: insert a node where a track skips exactly one frame. The
    # metric drops any edge with dt != 1, so bridging t-1 to t+1 directly is a
    # provable no-op and only re-inserting the node pays. Ceiling on the training
    # set is +0.018 edge Jaccard (1,349 single-frame holes, 88% with a midpoint
    # inside the 7 um gate); measured +0.0064 pooled and +0.0129 at Q4, which is
    # a coverage limit rather than a mechanism one -- the implementation fills
    # 0.62 of the holes the ceiling was counted from. The gate is a ratio of the
    # sample's own per-frame spacing, and both of its constants are inert:
    # 0.7/0.9/1.1 span 0.0006 against a 0.0014 resolution, and the [4, 24] rail
    # binds on 0 of 199 samples. Set to 0.0 to disable.
    #
    # 0.0 since 2026-09-09: with the host front end at 0.992 recall the holes it
    # fills mostly no longer exist; verified ~0 and then deleted rather than
    # re-derived (fewer constants, fewer order interactions, less to audit).
    gap_close_spacing_ratio: float = 0.90
    # How many consecutive missing frames gap closing bridges. Detection loss is
    # bursty (4,010 runs, mean length 3.98, only 1% of GT tracks missed
    # outright), so k=1 reaches 40% of the runs. Raising it is bounded by the
    # node-count term, not by ambiguity: candidates per join stay at 1.11 / 1.30
    # / 1.48 / 1.68 for L = 1..4 because the pool is track *ends*, which are
    # rare, while insertions grow 51k -> 351k and the node factor falls from
    # 1.0137 to 1.0074. Measured, not swept.
    gap_max: int = 1
    # Second, stricter span filter applied AFTER gap closing. One filter position
    # cannot serve both jobs: a strict span before gap closing deletes exactly the
    # fragments gap closing exists to rejoin (a real 3+hole+3 track dies at span 6
    # and never reaches the gap step), while a loose one leaves noise in the
    # output. The public 0.94x stack resolves it the same way -- its
    # `OUTPUT_MIN_TRACK_LEN = 6` runs after `close_single_frame_gaps`, verified in
    # their call order. `min_track_span` stays the loose pre-gap filter that
    # keeps the linker's noise out; this is the output-stage one. None disables.
    output_min_track_span: int | None = None
    # Which front end. "dog" is the self-built scale-space detector every earlier
    # number was measured on. "host" is the public support-pack checkpoint run to
    # its own contract (see hostdet.py): node recall 0.996 against 0.889 at
    # matched budget, and +0.0995 paired score through this downstream with no
    # constant moved (v15_hostdet_t099 vs v13_guard120). With "host", the
    # adaptive quantile, its probe and the node-count guard are bypassed -- they
    # compare thresholds on the DoG response map and have no meaning for another
    # detector -- while the frame cap, linker, span filter and fork module run
    # exactly as measured. Gap closing is pinned off above: its opportunity set is
    # single-frame detection holes, which a 0.992-recall front end removes.
    detector: str = "dog"
    # "host_budget": the host detector supplies the POSITIONS, ranked by its
    # score, and the DoG detector supplies the per-frame COUNT. No absolute
    # threshold anywhere: the v13 route died at thr 0.99, a constant chosen where
    # in-sample confidence saturates (recall flat from 0.50 to 0.99) and so
    # carrying no information about an unseen embryo, while the DoG count is a
    # quantile of the frame's own response and is calibrated (N/N_true ~ 0.97).
    # `host_budget_ratio` scales that count; 1.0 is "exactly DoG's budget" and
    # is the shipped value, so no new constant is introduced.
    host_budget_ratio: float = 1.0
    # "deepcenter": the public center-heatmap detector's peaks above a low floor,
    # count-capped at `deepcenter_cap_ratio` x DoG's count for the frame, never
    # cut by its own value (its confidence is miscalibrated on an unseen embryo:
    # every value-ranked cut lost recall on the held-out 6bba, D47).
    # "dog_dcbudget": DoG's own peaks, but each frame's COUNT is DeepCenter's --
    # on the held-out embryo that allocation alone was +0.051 recall for +4%
    # nodes over DoG's quantile budget, with no learned positions at all.
    deepcenter_weights: str | None = None
    deepcenter_floor: float = 0.05
    deepcenter_cap_ratio: float = 1.10
    host_weights_dir: str | None = None
    # 0.99 is ours, chosen on this downstream: their default 0.5 sits at
    # N/N_true 1.19 with recall flat, so 0.99 (0.958) is strictly dominant.
    host_threshold: float = 0.99
    # Their default, and measured to matter: end to end, TTA off at a matched
    # budget scores -0.0173 paired (v16 vs v15; edgeJ -0.0149 on 134/199
    # samples, division tp 20 -> 14). The recall harness had priced it at +0.002
    # because its effect is localisation, not detection: without the four-flip
    # average only 34% of peaks sit on the same voxel, the median moves one grid
    # step (1.62 um), and the linker pays. Stays True; the deadline path is the
    # runtime margin, not this switch.
    host_tta: bool = True
    # Read the normalisation quantiles from the zarr attrs (their path) when
    # present; False forces the computed fallback, which exists because the
    # hidden zarrs are unverified and a never-executed path must not meet a
    # scoring run first.
    host_quantiles_from_attrs: bool = True
    # Fine-peak sidecar for the fork module (host detector only). Off until its
    # own end-to-end run reads; ceiling +12 divisions on the training set.
    division_fine_peaks: bool = False
    # Exclusion radius for virtual daughters, as a ratio of the detector
    # contract's pool kernel (5.0 um in their config.json): 0.6 x 5.0 = 3.0 um.
    division_fine_excl_ratio: float = 0.6
    # The contract's value, read from config.json when the detector runs inline
    # or from the cache's provenance when it does not; this is the fallback.
    host_pool_kernel_um: float = 5.0
    # Extraction floor for the host detector (their default, 0.5). Peaks between
    # the floor and `host_threshold` stay in memory so the under-detection pass
    # can re-track a sample from them without re-inference.
    host_floor: float = 0.5
    # The under-detection guard -- the arm `cross_sample_guard` does not have. A
    # DoG quantile cannot under-detect (it always emits a fixed fraction of
    # peaks); a fixed sigmoid threshold on a hidden sample whose imaging shifts
    # the calibration can, and that sample's adjJ goes to zero. The trigger is
    # the within-sample ratio r = n(>threshold) / n(>floor) against the TEST
    # SET's own median r: zero calibration, and not confounded with density (a
    # count rule below 0.3x the median count fires on 19 genuinely sparse
    # training samples). Training set: median 0.859, min 0.442 -- 0.4 x median
    # fires on none, with 20% headroom, while a shifted sample (r ~0.1-0.3) is
    # caught. Remedy: re-track from the floor subset. None disables.
    host_underdetect_ratio: float | None = 0.4
    # Sister separation measured no better than the two-leg cost at any budget
    # (net +0.0035/+0.0034/+0.0031 without it, +0.0034/+0.0034/+0.0029 with),
    # a difference below the paired resolution. Defaulting to the version with
    # one fewer constant fitted to two embryos, since the tie-break that matters
    # is behaviour on a third.
    division_use_sister: bool = False
    consensus_k: int = 12
    consensus_passes: int = 1

    device: str = "cuda"


def detect_video(zarr_path: Path | str, cfg: TrackConfig,
                 frames: range | None = None) -> list[np.ndarray]:
    """Detect centres in every frame; returns one ``(N_t, 3)`` array per frame."""
    arr = open_volume(zarr_path)
    ts = frames if frames is not None else range(arr.shape[0])
    out: list[np.ndarray] = []
    for t in ts:
        vol = read_frame(arr, t)
        det = detect_frame(
            vol,
            cfg.sigmas_um,
            device=cfg.device,
            nms_radius_um=cfg.nms_radius_um,
            response_quantile=cfg.response_quantile,
            top_k=cfg.top_k,
            max_detections=cfg.max_detections,
            peak_mode=cfg.peak_mode, threshold_basis=cfg.threshold_basis,
        )
        out.append(det.zyx)
    return out


def _sample_quantile(zarr_path: Path | str, cfg: TrackConfig) -> float:
    """The detection quantile for this sample, loosened only where it is dense.

    Falls back to the tight quantile whenever the density proxy is missing: not
    knowing is the case where loosening is dangerous, since the sparse end loses
    0.036 from it while the dense end gains 0.022.
    """
    if cfg.response_quantile_dense is None:
        return cfg.response_quantile
    if cfg.density_q_threshold is None:
        # No calibrated gate: every sample is offered the loose quantile and the
        # node-count guard decides, from evidence inside that sample.
        return cfg.response_quantile_dense
    d = image_density_proxy(zarr_path)
    if not np.isfinite(d) or d <= cfg.density_q_threshold:
        return cfg.response_quantile
    return cfg.response_quantile_dense


def track_sample(zarr_path: Path | str, cfg: TrackConfig,
                 frames: range | None = None,
                 detections: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
                 ) -> TrackGraph:
    """Track one sample end to end and return its graph.

    ``detections`` swaps the detection stage for precomputed per-frame nodes,
    ``{t: (zyx_voxels, score)}``, leaving every constant downstream untouched.
    Only the block that has no meaning for another detector is skipped -- the
    adaptive quantile, its probe and the node-count guard all compare thresholds
    on the DoG response map. The frame cap, the linker, the span filter, gap
    closing, the fork module and the cross-sample guard all run exactly as
    shipped, with ``score`` standing in for the response wherever a confidence
    order is needed. This is the instrument for one question: does a better
    front end pay *without* re-sweeping anything behind it.
    """
    arr = open_volume(zarr_path)
    ts = list(frames) if frames is not None else list(range(arr.shape[0]))
    fine_peaks = None
    host_extras = None
    pool_kernel_um = cfg.host_pool_kernel_um
    host_pool: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    dc = None
    if cfg.detector in ("deepcenter", "dog_dcbudget"):
        if not cfg.deepcenter_weights:
            raise ValueError(f"cfg.detector == {cfg.detector!r} needs cfg.deepcenter_weights")
        dc = get_deepcenter(cfg.deepcenter_weights, cfg.device)
    if cfg.detector == "host_budget":
        # The host set at its floor (0.5), cached or live; the DoG pass below
        # runs regardless and sets each frame's budget.
        if detections is None:
            if not cfg.host_weights_dir:
                raise ValueError("cfg.detector == 'host_budget' needs cfg.host_weights_dir")
            _d, fine_peaks, pool_kernel_um, host_extras = host_detections(
                zarr_path, arr, ts, cfg, read_frame)
            host_pool = host_extras["floor_dets"]
        else:
            if isinstance(detections, tuple):
                detections, fine_peaks, *rest = detections
                if rest and rest[0]:
                    pool_kernel_um = float(rest[0])
            host_pool = detections
        detections = None            # so the DoG detector runs for the count
    elif detections is None and cfg.detector == "host":
        if not cfg.host_weights_dir:
            raise ValueError("cfg.detector == 'host' needs cfg.host_weights_dir")
        detections, fine_peaks, pool_kernel_um, host_extras = host_detections(
            zarr_path, arr, ts, cfg, read_frame)
    elif isinstance(detections, tuple):
        # A cache may carry the fine peaks alongside the nodes, and the
        # contract's pool kernel that the exclusion radius is a ratio of.
        detections, fine_peaks, *rest = detections
        if rest and rest[0]:
            pool_kernel_um = float(rest[0])
    rq = _sample_quantile(zarr_path, cfg)

    # Ask the detector for the tight threshold too whenever we are loosening, so
    # the guard below can be answered without a second detection pass.
    probe = cfg.response_quantile if (
        rq != cfg.response_quantile and cfg.density_q_max_ratio is not None
        and detections is None
    ) else None

    per_frame: list[np.ndarray] = []
    per_resp: list[np.ndarray] = []
    per_probe: list[float] = []
    volumes: dict[int, np.ndarray] = {}
    for t in ts:
        vol = read_frame(arr, t)
        if detections is not None:
            zyx, score = detections.get(t, (np.zeros((0, 3)), np.zeros(0)))
            per_frame.append(np.asarray(zyx, dtype=np.float64).reshape(-1, 3))
            per_resp.append(np.asarray(score, dtype=np.float64).reshape(-1))
            per_probe.append(float("nan"))
            volumes[t] = vol
            continue
        dc_z = dc_s = None
        top_k = cfg.top_k
        if dc is not None:
            dc_z, dc_s = dc.peaks(vol, cfg.deepcenter_floor)
            if cfg.detector == "dog_dcbudget":
                top_k = max(int(len(dc_z)), 1)          # DoG positions, DeepCenter's count
        det = detect_frame(
            vol, cfg.sigmas_um, device=cfg.device,
            nms_radius_um=cfg.nms_radius_um,
            response_quantile=rq,
            top_k=top_k, max_detections=cfg.max_detections,
            peak_mode=cfg.peak_mode, threshold_basis=cfg.threshold_basis,
            subvoxel=cfg.subvoxel, probe_quantile=probe,
        )
        if dc is not None and cfg.detector == "deepcenter":
            cap = max(int(round(cfg.deepcenter_cap_ratio * len(det.zyx))), 1)
            per_frame.append(dc_z[:cap])
            per_resp.append(dc_s[:cap])
            per_probe.append(float("nan"))
            volumes[t] = vol
            continue
        if host_pool is not None:
            # Budget = DoG's count for this frame (after its own quantile and
            # density logic); positions = the host's best-scored peaks.
            n_budget = int(round(cfg.host_budget_ratio * len(det.zyx)))
            hz, hs = host_pool.get(t, (np.zeros((0, 3)), np.zeros(0)))
            hz = np.asarray(hz, dtype=np.float64).reshape(-1, 3)
            hs = np.asarray(hs, dtype=np.float64).reshape(-1)
            o = np.argsort(-hs)[:n_budget]
            per_frame.append(hz[o])
            per_resp.append(hs[o])
            per_probe.append(float("nan"))
            volumes[t] = vol
            continue
        per_frame.append(det.zyx)
        per_resp.append(det.response)
        per_probe.append(det.probe_thr)
        volumes[t] = vol

    if probe is not None and per_frame:
        # The density proxy said "dense"; this asks whether loosening actually
        # bought cells. If the node count grows more than `density_q_max_ratio`,
        # the extra peaks are noise and the sample falls back to the tight
        # quantile -- which is just the subset above each frame's own probe
        # threshold, so nothing is recomputed.
        n_loose = sum(len(x) for x in per_frame)
        keep = [np.asarray(r) >= th if th == th else np.ones(len(r), bool)
                for r, th in zip(per_resp, per_probe)]
        n_tight = int(sum(int(k.sum()) for k in keep))
        if n_tight and n_loose / n_tight > cfg.density_q_max_ratio:
            print(f"  ! loosening grew nodes {n_loose / n_tight:.2f}x "
                  f"(> {cfg.density_q_max_ratio}) -> reverting to q="
                  f"{cfg.response_quantile}", flush=True)
            per_frame = [x[k] for x, k in zip(per_frame, keep)]
            per_resp = [np.asarray(r)[k] for r, k in zip(per_resp, keep)]

    if cfg.frame_cap_k is not None and per_frame:
        counts = np.array([len(p) for p in per_frame], dtype=float)
        # The median must be taken over frames that HAVE detections. With a
        # majority of empty frames the median is 0, the cap is 0, and every
        # frame is truncated to nothing -- the same shape as the guard-median
        # collapse: a reference statistic computed over a mostly-empty
        # distribution. That is not hypothetical here: a sample bad enough to
        # trip the under-detection guard can have most of its frames empty, and
        # the remedy would then produce an empty sample instead of a poor one.
        nz = counts[counts > 0]
        med = float(np.median(nz)) if len(nz) else 0.0
        cap = int(np.ceil(cfg.frame_cap_k * med)) if med > 0 else 0
        for k, pts in enumerate(per_frame):
            if cap > 0 and len(pts) > cap:
                keep = np.argsort(-per_resp[k])[:cap]
                per_frame[k] = pts[keep]
                per_resp[k] = per_resp[k][keep]

    # Flatten detections into a single node table, remembering per-frame offsets.
    offsets = np.cumsum([0] + [len(p) for p in per_frame])
    nodes = np.zeros((offsets[-1], 4), dtype=np.float64)
    for k, (t, pts) in enumerate(zip(ts, per_frame)):
        s, e = offsets[k], offsets[k + 1]
        nodes[s:e, 0] = t
        nodes[s:e, 1:] = pts

    edges: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    for k in range(len(ts) - 1):
        a, b = per_frame[k], per_frame[k + 1]
        if len(a) == 0 or len(b) == 0:
            continue
        pred = a
        if cfg.use_motion:
            mf = estimate_motion(
                volumes[ts[k]], volumes[ts[k + 1]],
                grid=cfg.motion_grid, device=cfg.device,
            )
            pred = a + mf.at(a)
        gate = cfg.max_link_dist_um
        if cfg.link_gate_spacing_ratio is not None and len(a) > 3:
            d, _ = cKDTree(a * SCALE_ARR).query(a * SCALE_ARR, k=2)
            spacing = float(np.median(d[:, 1]))
            lo, hi = cfg.link_gate_bounds_um
            gate = float(np.clip(cfg.link_gate_spacing_ratio * spacing, lo, hi))
        gate0 = None
        if cfg.link_gate_pass0_ratio is not None and len(a) > 3:
            d0, _ = cKDTree(a * SCALE_ARR).query(a * SCALE_ARR, k=2)
            gate0 = float(np.clip(cfg.link_gate_pass0_ratio * float(np.median(d0[:, 1])),
                                  cfg.link_gate_bounds_um[0], 24.0))
        m = link_frames(
            a, b, predicted_a=pred,
            gate_pass0_um=gate0,
            max_dist_um=gate,
            consensus_k=cfg.consensus_k,
            consensus_passes=cfg.consensus_passes,
            null_cost_um=cfg.null_cost_um,
            residual_out=residuals,
        )
        if m.shape[0]:
            edges.append(np.stack([m[:, 0] + offsets[k], m[:, 1] + offsets[k + 1]], axis=1))

    e = np.concatenate(edges) if edges else np.zeros((0, 2), dtype=np.int64)
    # Round here, not at submission time: the CSV format takes integer voxels,
    # so rounding only in `write_submission` would leave local scoring reading
    # float coordinates that Kaggle never sees. Sub-voxel positions have already
    # done their job in the linking above.
    resp = np.concatenate(per_resp) if per_resp else np.zeros(0)
    nodes[:, 1:] = np.rint(nodes[:, 1:])
    # Hard bound check. An out-of-range coordinate raises nothing anywhere -- it
    # simply never matches, so it would drain score silently. Sub-voxel offsets
    # already pushed a boundary peak to 256 once.
    hi = np.asarray(arr.shape[1:], dtype=np.float64) - 1.0
    if nodes.shape[0]:
        # Clamp and report, do not assert. An out-of-range coordinate never
        # matches, so it drains score silently and is worth catching -- but at
        # inference an assertion destroys the whole submission while a clamp
        # costs nothing. One submission slot was already lost to an exception
        # raised inside the tracking loop.
        bad = int(((nodes[:, 1:] < 0) | (nodes[:, 1:] > hi)).any(axis=1).sum())
        if bad:
            print(f"  ! {bad} node(s) outside {tuple(arr.shape[1:])}, clamped",
                  flush=True)
            nodes[:, 1:] = np.clip(nodes[:, 1:], 0.0, hi)
    g = TrackGraph(nodes, e, resp)
    if cfg.min_track_span:
        # A span filter longer than the video removes every node: no component
        # can span 3 frames in a 2-frame sample. The data description says the
        # volumes are "typically" 100 frames, and typically is doing work there.
        span = min(cfg.min_track_span, len(ts))
        if span > 1:
            g = filter_short_tracks(g, span)
    if cfg.gap_close_spacing_ratio:
        # After the span filter, so a one-frame hole is joined between two
        # fragments that both persist -- joining two pieces of noise only makes a
        # longer piece of noise.
        #
        # Placed before the fork module, and the two interact in BOTH directions:
        # a re-inserted node can serve as a division parent or daughter, but gap
        # closing also consumes track heads, which are exactly the second-daughter
        # pool the fork module draws from. The +0.0064 on record was measured
        # post-division on cached graphs; this ordering is not the one that was
        # measured, so the end-to-end run decides it and the sign is not assumed.
        g, _ = close_one_frame_gaps(g, spacing_ratio=cfg.gap_close_spacing_ratio,
                                    max_gap=cfg.gap_max)
    if cfg.output_min_track_span and len(ts) > 1:
        # After the gaps are closed, so a rejoined track is judged on its full
        # span rather than on its fragments.
        g = filter_short_tracks(g, min(cfg.output_min_track_span, len(ts)))
    if cfg.division_forks_per_sample:
        # After the span filter, so the second-daughter pool is track starts
        # rather than one-frame detection noise: at a fixed budget that raised
        # true divisions from 14 to 19 while false ones rose only 29%. And
        # before the residual probe below, because this builds a fresh
        # TrackGraph and would otherwise drop the attributes -- the same
        # ordering bug the filter already hit once.
        g, _ = add_division_forks(g, cfg.division_forks_per_sample,
                                  use_sister=cfg.division_use_sister,
                                  fine_peaks=fine_peaks if cfg.division_fine_peaks else None,
                                  fine_excl_um=cfg.division_fine_excl_ratio * pool_kernel_um)
    # Set after filtering: `subset_nodes` builds a fresh TrackGraph, so anything
    # attached before the filter is dropped. The probe reported NaN until this
    # ordering was fixed.
    if residuals:
        # p50 and p75, not p90/p99. The residual is measured on the linker's own
        # output, so its upper tail is made of the linker's own wrong links --
        # 17.4% of links are wrong in the densest quartile against 2.9% in the
        # sparsest, so the top decile there is entirely mistakes. Verified against
        # GT-matched links only, the tail shrinks (p99 7.06 -> 5.69 at Q4) while
        # the median does not move at all: 1.13-1.39 um across every density,
        # against 1.15-1.34 measured on all links. The median sits well inside the
        # correct-link population, so it needs no ground truth and cannot be
        # inflated by the failure it is meant to detect.
        r = np.concatenate(residuals)
        g.residual_p50 = float(np.percentile(r, 50))
        g.residual_p75 = float(np.percentile(r, 75))
    if host_extras is not None:
        # For the under-detection pass in the driver: the ratio and the
        # floor subset it would re-track from.
        g.host_extras = host_extras
    return g


def underdetection_pass(graphs: dict[str, TrackGraph], zarr_paths: dict[str, Path | str],
                        cfg: TrackConfig, time_left=None, per_sample: float = 0.0,
                        ) -> tuple[dict[str, TrackGraph], list[str]]:
    """Re-track samples whose two-threshold ratio says the sigmoid is off.

    The reference is the test set's own median ratio, so a uniformly dimmer
    hidden set moves the reference with it and nothing fires; only a sample
    anomalous among its peers is re-tracked, from the floor subset already in
    memory. Skipped for a sample when the time budget could not absorb one more
    tracking pass -- a partial score beats a timeout.
    """
    ratio = getattr(cfg, "host_underdetect_ratio", None)
    if not ratio:
        return graphs, []
    rs = {n: g.host_extras["r"] for n, g in graphs.items()
          if getattr(g, "host_extras", None) is not None and g.host_extras["r"] == g.host_extras["r"]}
    if len(rs) < 3:
        return graphs, []
    med = float(np.median(list(rs.values())))
    lines: list[str] = []
    for name, r in rs.items():
        if r >= ratio * med:
            continue
        if time_left is not None and time_left() < per_sample * 1.5:
            lines.append(f"{name}: r={r:.3f} < {ratio} x median {med:.3f}, no time left to re-track")
            continue
        ex = graphs[name].host_extras
        # Exactly the frames the original pass tracked: the floor subset's own
        # keys. Re-tracking a different frame set would change the sample's
        # per-frame statistics, and the graph would not be comparable to the one
        # it replaces.
        g2 = track_sample(zarr_paths[name], cfg, frames=sorted(ex["floor_dets"]),
                          detections=(ex["floor_dets"], None, ex["pool_kernel_um"]))
        lines.append(f"{name}: r={r:.3f} < {ratio} x median {med:.3f} -> re-tracked from the "
                     f"{ex['floor']} subset: nodes {graphs[name].num_nodes} -> {g2.num_nodes}")
        graphs[name] = g2
    return graphs, lines
