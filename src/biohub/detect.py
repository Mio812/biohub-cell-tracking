"""Scale-space nucleus detection on anisotropic 3D volumes (GPU).

Design notes
------------
* Voxels are strongly anisotropic (z = 1.625, y = x = 0.40625 um; a 4:1 ratio),
  so every spatial parameter is specified in **micrometres** and converted to
  per-axis voxel sigmas. We never resample to isotropic — that would cost a
  4x memory blow-up and an interpolation pass for no gain.
* Blob response is a Difference-of-Gaussians stack over a geometric sigma
  series. With constant ratio ``k``, ``DoG(s, k*s) ~ (k-1) * s^2 * lap(G)``, so
  responses are directly comparable across scales without extra normalisation.
* Thresholds are **self-normalising**: they are quantiles of the response
  distribution of the volume being processed, never absolute constants. A
  private-test embryo with different brightness or density therefore lands on a
  comparable operating point without retuning. See docs/NOTES.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .data import SCALE


def _gaussian_kernel1d(sigma: float, truncate: float, device, dtype) -> torch.Tensor:
    radius = max(1, int(truncate * sigma + 0.5))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur_axis(vol: torch.Tensor, kernel: torch.Tensor, axis: int) -> torch.Tensor:
    """Convolve a ``(1, 1, Z, Y, X)`` volume with a 1-D kernel along one axis."""
    n = kernel.numel()
    pad = [0, 0, 0, 0, 0, 0]
    # F.pad order for 5-D input is (x0, x1, y0, y1, z0, z1).
    pad[(2 - axis) * 2] = n // 2
    pad[(2 - axis) * 2 + 1] = n // 2
    shape = [1, 1, 1, 1, 1]
    shape[2 + axis] = n
    return F.conv3d(F.pad(vol, pad, mode="replicate"), kernel.view(shape))


def gaussian_blur(vol: torch.Tensor, sigma_um: float, truncate: float = 3.0) -> torch.Tensor:
    """Separable Gaussian blur with a physically isotropic ``sigma_um``."""
    out = vol
    for axis, scale in enumerate(SCALE):
        sigma_vox = sigma_um / scale
        if sigma_vox < 0.05:  # sub-voxel along this axis: skip
            continue
        k = _gaussian_kernel1d(sigma_vox, truncate, vol.device, vol.dtype)
        out = _blur_axis(out, k, axis)
    return out


def dog_stack(vol: torch.Tensor, sigmas_um: np.ndarray) -> torch.Tensor:
    """Difference-of-Gaussians responses for a geometric sigma series.

    Returns a ``(S, Z, Y, X)`` tensor with ``S = len(sigmas_um) - 1``; entry
    ``i`` is ``G(sigma_i) - G(sigma_{i+1})``, positive on bright blobs.
    """
    blurs = [gaussian_blur(vol, float(s)) for s in sigmas_um]
    return torch.cat([blurs[i] - blurs[i + 1] for i in range(len(blurs) - 1)], dim=1)[0]


def _local_max_mask(resp: torch.Tensor, radius_um: float) -> torch.Tensor:
    """Boolean mask of strict local maxima within a physical radius."""
    ks = [max(1, int(round(radius_um / s))) * 2 + 1 for s in SCALE]
    pooled = F.max_pool3d(
        resp[None, None], kernel_size=ks, stride=1, padding=[k // 2 for k in ks]
    )[0, 0]
    return resp >= pooled


def _scale_space_peaks(stack: torch.Tensor, radius_um: float) -> torch.Tensor:
    """Per-voxel best response among 4-D ``(sigma, z, y, x)`` local maxima.

    Classic LoG blob detection takes maxima in the full scale space. Collapsing
    over sigma first (``stack.max(dim=0)``) and then finding 3-D maxima is not
    the same operation: the projection turns a family of narrow per-scale peaks
    into a broad, flat ridge on which no strict local maximum survives.

    This does find more ground-truth nuclei: at GT nodes the projected detector
    misses, a 3-D projected peak exists only 21.9% of the time (against a 73.0%
    random-location baseline) while a 4-D peak exists 58.3% of the time, and node
    recall rises from 0.817 to 0.906.

    **It nevertheless scores much worse and is not the default.** On the real
    metric its best adjusted Jaccard is 0.496 against the projected detector's
    0.631, and it loses at every density tested. At matched node count it has 15%
    fewer edge true positives and twice the false positives; linking precision
    degrades from 10.9% to 22-27% FP. The extra peaks are near-duplicates 2-3 um
    from real nuclei -- different scales peak at different voxels, so per-scale
    spatial NMS does not remove them -- and they add no true positives while
    hijacking the 1-to-1 frame-to-frame assignment.

    The lesson is in the gap: node recall is not the objective. Extra detections
    that raise recall can still lower the edge term, and the cost shows up in
    linking, not in the node-count penalty. Anything touching detection density
    must be judged on the real metric, never on recall.

    Returns ``-inf`` where no scale-space peak exists, so the caller can keep
    using a single response-threshold path. No overlap pruning is applied; note
    that skimage's ``blob_log`` rule would drop small-sigma blobs and keep the
    large one, which is backwards for separating nuclei.
    """
    ks = [max(1, int(round(radius_um / s))) * 2 + 1 for s in SCALE]
    spatial = F.max_pool3d(
        stack[:, None], kernel_size=ks, stride=1, padding=[k // 2 for k in ks]
    )[:, 0]
    n_s, n_z, n_y, n_x = stack.shape
    across = F.max_pool1d(
        stack.permute(1, 2, 3, 0).reshape(-1, 1, n_s),
        kernel_size=3, stride=1, padding=1,
    ).reshape(n_z, n_y, n_x, n_s).permute(3, 0, 1, 2)
    is_peak = (stack >= spatial) & (stack >= across) & (stack > 0)
    return torch.where(is_peak, stack, torch.full_like(stack, float("-inf")))


def _quantile_large(values: torch.Tensor, q: float) -> torch.Tensor:
    """``torch.quantile`` with a subsample fallback above its element limit."""
    n = values.numel()
    if n == 0:
        return torch.zeros((), device=values.device, dtype=values.dtype)
    limit = 16_000_000
    if n > limit:
        step = n // limit + 1
        values = values[::step]
    return torch.quantile(values, q)


def _box_quantile_low(vol: torch.Tensor, window_um: float, q: float = 0.2) -> torch.Tensor:
    """Local low quantile, approximated by a strided min-pool then a box mean.

    A robust local background: unlike a local mean or variance it is not pulled
    up by the nuclei sitting inside the window, which is what made the local
    z-score suppress the densest samples hardest.
    """
    ks = [max(1, int(round(window_um / s))) for s in SCALE]
    ks = [k + 1 if k % 2 == 0 else k for k in ks]
    pooled = -F.max_pool3d(-vol[None, None], kernel_size=ks, stride=1,
                           padding=[k // 2 for k in ks])[0, 0]
    return _box_mean(pooled, window_um * 0.5)


def _box_mean(vol: torch.Tensor, window_um: float) -> torch.Tensor:
    """Separable box mean over a physically isotropic window."""
    out = vol[None, None]
    for axis, scale in enumerate(SCALE):
        n = max(1, int(round(window_um / scale)))
        if n % 2 == 0:
            n += 1
        if n <= 1:
            continue
        k = torch.ones(n, device=vol.device, dtype=vol.dtype) / n
        out = _blur_axis(out, k, axis)
    return out[0, 0]


def _parabolic_offsets(resp: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Sub-voxel peak offsets in [-0.5, 0.5] from a 1-D parabola per axis."""
    out = torch.zeros(idx.shape, device=resp.device, dtype=torch.float64)
    shape = resp.shape
    centre = resp[idx[:, 0], idx[:, 1], idx[:, 2]].to(torch.float64)
    for ax in range(3):
        lo = idx.clone(); hi = idx.clone()
        lo[:, ax] = torch.clamp(lo[:, ax] - 1, min=0)
        hi[:, ax] = torch.clamp(hi[:, ax] + 1, max=shape[ax] - 1)
        a = resp[lo[:, 0], lo[:, 1], lo[:, 2]].to(torch.float64)
        b = resp[hi[:, 0], hi[:, 1], hi[:, 2]].to(torch.float64)
        denom = a - 2.0 * centre + b
        d = torch.where(denom.abs() > 1e-12, 0.5 * (a - b) / denom,
                        torch.zeros_like(denom))
        out[:, ax] = torch.clamp(d, -0.5, 0.5)
    return out


@dataclass
class Detections:
    """Detected centres for one frame."""

    zyx: np.ndarray        # (N, 3) float, voxel coordinates
    response: np.ndarray   # (N,) float, peak DoG response
    sigma_um: np.ndarray   # (N,) float, scale of the peak
    # Threshold a second, tighter quantile *would* have used on this same frame.
    # `peaks` is fixed before any threshold is applied, so a tighter quantile can
    # only ever yield a subset of these detections -- `response >= probe_thr`
    # reproduces it exactly, with no second detection pass. NaN when unrequested.
    probe_thr: float = float("nan")


def detect_frame(
    volume: np.ndarray,
    sigmas_um: np.ndarray,
    device: str = "cuda",
    nms_radius_um: float = 3.0,
    response_quantile: float | None = 0.99,
    top_k: int | None = None,
    max_detections: int = 40000,
    peak_mode: str = "projection",
    threshold_basis: str = "volume",
    subvoxel: bool = True,
    response_z: float = 5.0,
    local_window_um: float = 25.0,
    tissue_k: float = 1.0,
    score_mode: str = "response",
    probe_quantile: float | None = None,
    contrast_floor: float = 0.05,
) -> Detections:
    """Detect bright blob centres in one ``(Z, Y, X)`` frame.

    Parameters
    ----------
    volume
        Raw frame; converted to float and robustly rescaled internally.
    sigmas_um
        Geometric series of physical scales, e.g. ``np.geomspace(1.5, 5, 6)``.
    response_quantile
        Self-normalising cut: peaks must exceed this quantile of the *positive
        response distribution of this volume*. Never an absolute constant, so a
        brighter or denser private-test embryo lands on a comparable operating
        point. Ignored when ``top_k`` is given.
    top_k
        Alternative operating point: keep the ``top_k`` strongest peaks. Use
        with an image-derived cell-count estimate to calibrate against the
        metric's node-count penalty.
    threshold_basis
        What ``response_quantile`` is a quantile *of*. ``"peaks"`` uses the
        local-maximum responses, so the cut keeps a fixed fraction of peaks.
        ``"volume"`` uses every positive voxel response, which is what the
        original pipeline did and which fails on a few volumes -- see the note in
        the thresholding code. The two bases put ``response_quantile`` on
        completely different scales; a q tuned for one is meaningless for the
        other.
    max_detections
        Hard cap, applied by response after thresholding.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    vol = torch.as_tensor(np.asarray(volume), device=dev, dtype=torch.float32)

    # Robust per-frame intensity normalisation (self-normalising, see module docstring).
    lo, hi = torch.quantile(vol.flatten().float(), torch.tensor([0.01, 0.999], device=dev))
    vol = (vol - lo) / torch.clamp(hi - lo, min=1e-6)
    raw = vol
    vol = vol[None, None]

    stack = dog_stack(vol, np.asarray(sigmas_um, dtype=np.float64))
    # `score_mode` chooses what peaks are RANKED by, which is the only thing that
    # changes their composition. A threshold basis cannot: it acts on a fixed
    # ranking, so any basis that yields the same count yields the same points --
    # measured, `tissue` and `volume` give identical recall at matched density.
    # What the sparsest samples need is a different score, not a different cut:
    # there the median detection sits at intensity 61 against 650 at a real
    # nucleus, so raw DoG response is ranking background peaks alongside cells.
    # The threshold is always a quantile of the *projected* positive response, so
    # a given `response_quantile` means the same operating point in either mode.
    projected = stack.max(dim=0).values
    if peak_mode == "scalespace":
        peak_resp = _scale_space_peaks(stack, nms_radius_um)
        best, best_scale = peak_resp.max(dim=0)
        peaks = torch.isfinite(best)
    elif peak_mode == "projection":
        best, best_scale = stack.max(dim=0)
        peaks = _local_max_mask(best, nms_radius_um) & (best > 0)
    else:
        raise ValueError(f"unknown peak_mode: {peak_mode!r}")
    probe_thr = float("nan")
    if not bool(peaks.any()):
        return Detections(np.zeros((0, 3)), np.zeros(0), np.zeros(0), probe_thr)

    # Peak *positions* always come from the DoG local maxima, and sub-voxel
    # refinement always runs on the DoG response -- only the SCORE that ranks and
    # thresholds them changes. Keeping the two separate matters: an earlier
    # version masked the score map to peaks before refining, and the parabolic fit
    # then read -inf neighbours and returned NaN coordinates.
    dog = best
    if score_mode == "contrast":
        # Rank by local contrast of the raw signal instead of DoG amplitude.
        # Background is a large-window LOW quantile, which the nuclei inside the
        # window cannot drag upwards -- a local mean or variance can be, which is
        # why the local-z attempt suppressed the densest quartile hardest.
        bg = _box_quantile_low(raw, local_window_um)
        score = (raw - bg) / torch.clamp(bg.abs() + contrast_floor, min=1e-6)
    elif score_mode == "response":
        score = best
    else:
        raise ValueError(f"unknown score_mode: {score_mode!r}")
    best = score
    projected = score

    if top_k is None:
        if threshold_basis == "peaks":
            # Quantile over the *local-maximum* responses. Measured cause of the
            # tail failures: the positive-voxel distribution is unstable frame to
            # frame, while the peak distribution is not. On 6bba_268e1230 the
            # volume-basis threshold sat at the 98.5th percentile of peaks at
            # t=29 (53 detections) but at the 17.8th at t=5 (3465 detections) --
            # a 65x swing with near-identical peak counts and peak responses.
            # Quantiling the peaks themselves keeps that fraction fixed by
            # construction.
            thr = _quantile_large(best[peaks].float(), response_quantile)
        elif threshold_basis == "volume":
            pos = projected[projected > 0].float()
            thr = _quantile_large(pos, response_quantile)
            if probe_quantile is not None:
                probe_thr = float(_quantile_large(pos, probe_quantile))
        elif threshold_basis == "tissue":
            # Quantile restricted to the tissue, not the whole volume. The
            # diagnosis is that the operating point moves with *how much of the
            # field of view holds tissue*: the sparsest samples are mostly empty,
            # so a whole-volume quantile is dominated by background and lets noise
            # peaks through (median detection intensity 61 against 650 at a real
            # nucleus), while the densest are full, so the same quantile sits high
            # (detections brighter than the GT nuclei, 2258 vs 1977). Conditioning
            # on tissue removes that dependence directly. Tissue is taken as the
            # voxels whose locally-averaged intensity clears the volume's own
            # background level by a few robust deviations -- no absolute constant.
            sm = _box_mean(raw, local_window_um)
            lo_q, hi_q = torch.quantile(
                sm.flatten().float(), torch.tensor([0.5, 0.84], device=dev))
            mask = sm > lo_q + tissue_k * torch.clamp(hi_q - lo_q, min=1e-6)
            sel = projected[mask & (projected > 0)].float()
            if sel.numel() < 64:
                sel = projected[projected > 0].float()
            thr = _quantile_large(sel, response_quantile)
        elif threshold_basis == "local_z":
            # Local z-score of the response. Both other bases are quantiles over a
            # distribution whose *composition* changes with how much of the field
            # of view holds tissue, and that has now been traced to three separate
            # symptoms: in the sparsest quartile the median detection sits at
            # intensity 61 against 650 at a real nucleus (over half the node
            # budget spent on background peaks), in the densest the detections are
            # brighter than the GT nuclei (2258 vs 1977), and six volumes blow up
            # to as much as 19.5x the target node count. A z-score against the
            # *local* response scale has no such dependence: an empty region has a
            # small local scale but also no signal, so nothing clears a fixed z.
            local_mean = _box_mean(projected, local_window_um)
            local_var = _box_mean(projected * projected, local_window_um) - local_mean ** 2
            local_sd = torch.sqrt(torch.clamp(local_var, min=1e-12))
            zmap = (best - local_mean) / local_sd
            peaks = peaks & (zmap >= response_z)
            thr = None
        else:
            raise ValueError(f"unknown threshold_basis: {threshold_basis!r}")
        if thr is not None:
            peaks = peaks & (best >= thr)
        if not bool(peaks.any()):
            return Detections(np.zeros((0, 3)), np.zeros(0), np.zeros(0), probe_thr)

    idx = torch.nonzero(peaks, as_tuple=False)
    resp = best[peaks]
    scal = best_scale[peaks]

    if subvoxel and idx.shape[0]:
        # Refine on the DoG response, which is smooth and has its maximum at the
        # peak by construction; the contrast score need not.
        # Parabolic vertex on the response along each axis. This removes a
        # quantisation artefact, not an estimation limit: half a voxel in z is
        # 0.812 um, which is 47% of the median frame-to-frame displacement
        # (1.72 um) and 12% of the discrimination distance in the densest
        # samples (7.04 um spacing). It adds no detections, so it costs nothing
        # in the node-count penalty and adds no linking competitors -- the one
        # property that is scarce where density is highest.
        off = _parabolic_offsets(dog, idx)
    else:
        off = None

    cap = min(max_detections, top_k) if top_k is not None else max_detections
    if idx.shape[0] > cap:
        top = torch.topk(resp, cap).indices
        idx, resp, scal = idx[top], resp[top], scal[top]

    sig = np.asarray(sigmas_um, dtype=np.float64)
    coords = idx.to(torch.float64)
    if off is not None:
        # Clip: a peak on the last voxel of an axis can be pushed past the array
        # bound by the parabolic offset, which would leave an out-of-range
        # coordinate in the submission.
        coords = coords + off
        bound = torch.tensor([s - 1 for s in dog.shape],
                             device=coords.device, dtype=coords.dtype)
        coords = torch.clamp(torch.minimum(coords, bound), min=0.0)
    return Detections(
        coords.detach().cpu().numpy().astype(np.float64),
        resp.detach().cpu().numpy().astype(np.float64),
        sig[scal.detach().cpu().numpy()],
        probe_thr,
    )
