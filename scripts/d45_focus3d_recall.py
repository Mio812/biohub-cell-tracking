#!/usr/bin/env python
"""D45 - FOCUS-3D as a detection front end, on the matched-budget instrument.

Every learned detector priced here so far was trained on the two embryos we
hold, so its local number was in-sample and the route died on the public board
(+0.0995 local, 0.872 public). FOCUS-3D (yu-lab-vt, BSD-3, bioRxiv
2026.08.25.746907) is a *general* 3D nucleus segmenter that never saw these
embryos, which makes this the first learned detector for which the local 199
samples are an honest out-of-sample instrument.

Same harness as D23/D41/D42: a handful of frames per sample, 1-to-1 matching to
the annotated GT nodes inside 7 um, node budget matched to the shipping DoG
arm. Two extra readings this time, because they decide the build rather than
the mechanism:

  * seconds per frame  -- the direct route needs ~2 s/frame on a T4 to fit
                          12 h; anything slower can only ship distilled
  * count ratio        -- FOCUS instances per DoG detection: a segmenter has
                          no threshold, so its raw count is what the budget
                          would have to cut

Registered before the numbers, the D23 bar: **matched-budget recall must beat
DoG's by >= 0.03** for the distillation build to start. `cell_radius` is a
constant we measure ourselves (the model expects ~15 px; ours are ~6-10 px),
so it is swept, not copied.

The checkpoint is gated on Hugging Face and has to be downloaded by a person:
https://huggingface.co/Qinghua-thu/FOCUS-3D/blob/main/model_final_nuclei.pth
(4.47 GB) -> work/focus3d/model_final_nuclei.pth
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "work/focus3d/repo/src"))

from biohub.data import SCALE, SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.detect import _local_max_mask, dog_stack  # noqa: E402

GATE_UM = 7.0
Z_RATIO = SCALE[0] / SCALE[1]          # 1.625 / 0.40625 = 4.0
CONFIG = ROOT / "work/focus3d/repo/src/focus3d/segmentation/FOCUS3D/configs/3d_test.yaml"


def recall_at(gt_um: np.ndarray, det_um: np.ndarray) -> tuple[float, int]:
    if not len(gt_um) or not len(det_um):
        return 0.0, len(gt_um)
    d = np.linalg.norm(gt_um[:, None, :] - det_um[None, :, :], axis=2)
    ins = d <= GATE_UM
    if not ins.any():
        return 0.0, len(gt_um)
    w = np.full(d.shape, -1.0)
    w[ins] = 1.0 / (1.0 + d[ins])
    r, c = linear_sum_assignment(w, maximize=True)
    return float((w[r, c] > -1.0).sum()), len(gt_um)


def matched_mask(gt_um: np.ndarray, det_um: np.ndarray) -> np.ndarray:
    """Which GT nodes get a 1-to-1 match inside the gate (same assignment as recall_at)."""
    out = np.zeros(len(gt_um), dtype=bool)
    if not len(gt_um) or not len(det_um):
        return out
    d = np.linalg.norm(gt_um[:, None, :] - det_um[None, :, :], axis=2)
    ins = d <= GATE_UM
    if not ins.any():
        return out
    w = np.full(d.shape, -1.0)
    w[ins] = 1.0 / (1.0 + d[ins])
    r, c = linear_sum_assignment(w, maximize=True)
    out[r[w[r, c] > -1.0]] = True
    return out


def dog_arm(v: torch.Tensor, sigmas: np.ndarray, q: float = 0.80):
    """The shipping detector on one normalised frame: peaks above the q-quantile
    of the positive DoG response, exactly as D42 built it."""
    v5 = v[None, None]
    dog = dog_stack(v5, np.asarray(sigmas, dtype=np.float64)).max(dim=0).values
    pos = dog[dog > 0]
    thr = torch.quantile(pos.float(), q) if len(pos) else torch.tensor(0.0)
    m = _local_max_mask(dog, 2.0) & (dog > 0)
    idx = torch.nonzero(m, as_tuple=False)
    val = dog[m]
    if not len(val):
        return np.zeros((0, 3)), 0
    n_budget = max(int((val >= thr).sum().item()), 1)
    o = torch.argsort(val, descending=True)
    return idx[o].float().cpu().numpy() * SCALE_ARR, n_budget   # ALL peaks, best first


class Focus3D:
    """FOCUS-3D's pure-PyTorch inference path with the 4.5 GB model built once.

    `infer_volume` rebuilds the model on every call; memoising `build_predictor`
    on the module turns that into one load per process.
    """

    def __init__(self, weights: Path, device: str):
        from focus3d.segmentation.FOCUS3D import inference_win as iw
        self.iw = iw
        self.weights = str(weights)
        self.device = device
        self._model = None
        real_build = iw.build_predictor

        def cached_build(cfg):
            if self._model is None:
                t0 = time.time()
                self._model = real_build(cfg)
                print(f"  FOCUS-3D model built once in {time.time() - t0:.0f}s", flush=True)
            return self._model
        iw.build_predictor = cached_build

    def instances(self, frame: np.ndarray, cell_radius: float, tmp: Path,
                  score_thresh: float = 0.5, stride=None, batch: int = 12,
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Return (centroids_zyx_voxels, confidence) for one (Z, Y, X) frame."""
        p = tmp / "frame.tif"
        tifffile.imwrite(p, frame.astype(np.uint16, copy=False))
        res = self.iw.infer_volume(
            image_path=p, config_file=CONFIG, weights_path=self.weights,
            device=self.device, output_dir=tmp, z_ratio=Z_RATIO,
            cell_radius=float(cell_radius), background_threshold=None,
            batch_size=batch, data_loader_num_workers=0, save_intermediate=False,
            score_thresh=score_thresh, use_amp=True, amp_dtype="float16",
            restore_resampled_mask=True, stride=stride,
        )
        inst = np.asarray(res["instance_map"])
        conf = np.asarray(res["confidence_map"], dtype=np.float32)
        labels = np.unique(inst)
        labels = labels[labels > 0]
        if not len(labels):
            z = np.zeros(0)
            return np.zeros((0, 3)), z, z, z
        com = ndi.center_of_mass(np.ones_like(inst, dtype=np.uint8), inst, labels)
        cmax = ndi.maximum(conf, inst, labels)
        vol = ndi.sum_labels(np.ones_like(inst, dtype=np.int64), inst, labels)
        inten = ndi.mean(frame.astype(np.float32), inst, labels)
        return (np.asarray(com, dtype=float), np.asarray(cmax, dtype=float),
                np.asarray(vol, dtype=float), np.asarray(inten, dtype=float))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "work/focus3d/model_final_nuclei.pth")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--cell-radius", type=float, nargs="+", default=[6.0, 8.0, 10.0],
                    help="nucleus radius in XY pixels; the model expects ~15 after resampling")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stride", type=int, nargs=3, default=None,
                    help="window stride (z y x); default is the model's overlapping "
                         "[24,64,64]; [32,96,96] is non-overlapping, ~4x fewer windows")
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()

    if not args.weights.exists():
        raise SystemExit(
            f"REFUSING TO RUN: no checkpoint at {args.weights}\n"
            f"It is gated on Hugging Face and must be downloaded by a person:\n"
            f"  https://huggingface.co/Qinghua-thu/FOCUS-3D  (accept, then "
            f"download model_final_nuclei.pth, 4.47 GB)")
    if not CONFIG.exists():
        raise SystemExit(f"config missing: {CONFIG} -- clone the repo into work/focus3d/repo")

    sigmas = np.geomspace(1.5, 6.0, 7)
    # Where DoG fails is where a second detector can be worth anything, and the
    # densest-annotated samples turned out to be the ones DoG already gets at
    # recall 1.0 (the smoke test). So stratify by the shipping run's own
    # per-sample node recall: the lowest-recall half of the budget goes to the
    # samples DoG does worst on, the other half is spread evenly over the rest,
    # all subject to enough GT on the sampled frames to read anything.
    import json
    rec = {r["dataset"]: r["node_recall"]
           for r in json.load(open(ROOT / "work/preds/v24_dog_gap.json"))["rows"]}
    allsamples = list_samples(ROOT / "data/train")
    ts_pick = np.linspace(0, 99, args.frames).astype(int)
    cand = []
    for s in allsamples:
        _, tz, _ = read_gt(s.geff_path)
        per = np.bincount(tz[:, 0].astype(int), minlength=100)
        n_on = int(per[ts_pick].sum())
        if n_on >= 20 and s.name in rec:
            cand.append((rec[s.name], n_on, s))
    cand.sort(key=lambda c: c[0])
    lo = cand[: args.limit // 2]
    rest = cand[args.limit // 2:]
    step = max(len(rest) // max(args.limit - len(lo), 1), 1)
    samples = [c[2] for c in lo] + [c[2] for c in rest[::step][: args.limit - len(lo)]]
    print(f"{len(samples)} samples stratified by v24 node recall "
          f"(lowest {len(lo)}: {lo[0][0]:.3f}..{lo[-1][0]:.3f}; rest spread to {cand[-1][0]:.3f}); "
          f"{len(cand)} candidates had >= 20 GT on the sampled frames", flush=True)
    f3d = Focus3D(args.weights, args.device)
    radii = list(args.cell_radius)

    ARMS = ["DoG @N", "DoG @1.05N", "DoG @N_F3D",
            "F3D all", "F3D conf @N", "F3D volume @N", "F3D inten @N",
            "supp vol @1.05N", "supp inten @1.05N",
            # NULL CONTROLS. The 0.896-vs-0.833 comparison is two arms at
            # different densities, and recall at high density is a density
            # statistic: a uniform null puts a chance match inside a 7 um ball
            # at ~0.36 for DoG's 346 points per frame and ~0.42 for FOCUS's 421
            # -- six points from density alone, the size of the observed gap.
            # So: FOCUS instances subsampled AT RANDOM to DoG-exhaustive's
            # count. Holds near 0.89 -> the shape prior sees cells DoG has no
            # maximum for. Falls to 0.83 -> it was density.
            "F3D RANDOM @N_DoGall", "F3D RANDOM @N"]
    hit = {a: 0.0 for a in ARMS}
    kept = {a: 0 for a in ARMS}
    tot = 0
    secs = {r: [] for r in radii}
    from scipy.spatial import cKDTree
    FAR_UM = 6.0    # a FOCUS centroid counts as "new" only this far from every DoG peak
    rng = np.random.default_rng(0)
    # For GT nodes FOCUS matches and exhaustive DoG does not: how far is the
    # nearest DoG peak of any rank? Inside ~4 um means a DoG peak WAS there and
    # the 1-to-1 matching spent it elsewhere; beyond 7 um means no DoG peak at
    # all -- the only case that is "a cell the DoG surface cannot see".
    new_cell_dist = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for si, s in enumerate(samples, 1):
            arr = open_volume(s.zarr_path)
            ids, tzyx, _ = read_gt(s.geff_path)
            ts = np.linspace(0, arr.shape[0] - 1, args.frames).astype(int)
            for t in ts:
                gi = np.flatnonzero(tzyx[:, 0] == t)
                if len(gi) < 3:
                    continue
                gt_um = tzyx[gi, 1:] * SCALE_ARR
                raw = read_frame(arr, int(t))
                v = torch.as_tensor(raw, device=args.device, dtype=torch.float32)
                lo, hi = torch.quantile(v.flatten(), torch.tensor([0.01, 0.999], device=args.device))
                v = (v - lo) / torch.clamp(hi - lo, min=1e-6)
                p_all, n_budget = dog_arm(v, sigmas)        # every DoG peak, best first
                p_dog = p_all[:n_budget]
                h, n = recall_at(gt_um, p_dog)
                hit["DoG @N"] += h; kept["DoG @N"] += len(p_dog); tot += n
                n105 = int(round(1.05 * n_budget))
                h, _ = recall_at(gt_um, p_all[:n105])
                hit["DoG @1.05N"] += h; kept["DoG @1.05N"] += min(n105, len(p_all))

                for r in radii:
                    t0 = time.time()
                    cz, cs, cv, ci = f3d.instances(raw, r, tmp, stride=args.stride, batch=args.batch)
                    secs[r].append(time.time() - t0)
                    c_um = cz * SCALE_ARR
                    # DoG given FOCUS's count: is the extra recall beyond DoG's reach at any budget?
                    h, _ = recall_at(gt_um, p_all[:len(c_um)])
                    hit["DoG @N_F3D"] += h; kept["DoG @N_F3D"] += min(len(c_um), len(p_all))
                    h, _ = recall_at(gt_um, c_um)
                    hit["F3D all"] += h; kept["F3D all"] += len(c_um)
                    # null controls: random subsets of FOCUS instances at the two counts
                    if len(c_um):
                        for name, k in (("F3D RANDOM @N_DoGall", min(len(p_all), len(c_um))),
                                        ("F3D RANDOM @N", min(n_budget, len(c_um)))):
                            hs = []
                            for _ in range(3):
                                sel = rng.choice(len(c_um), size=k, replace=False)
                                hs.append(recall_at(gt_um, c_um[sel])[0])
                            hit[name] += float(np.mean(hs)); kept[name] += k
                        # which GT nodes does FOCUS get that exhaustive DoG cannot?
                        mf = matched_mask(gt_um, c_um)
                        md = matched_mask(gt_um, p_all)
                        only_f = np.flatnonzero(mf & ~md)
                        if len(only_f):
                            dd, _ = cKDTree(p_all).query(gt_um[only_f], k=1)
                            new_cell_dist.extend(dd.tolist())
                    for name, key in (("F3D conf @N", cs), ("F3D volume @N", cv), ("F3D inten @N", ci)):
                        o = np.argsort(-key)[:n_budget]
                        h, _ = recall_at(gt_um, c_um[o])
                        hit[name] += h; kept[name] += len(o)
                    # the supplement: DoG's own top-N, then FOCUS centroids far from
                    # every DoG peak fill the budget up to 1.05 N
                    if len(c_um):
                        d, _ = cKDTree(p_dog).query(c_um, k=1)
                        far = np.flatnonzero(d > FAR_UM)
                        room = max(n105 - n_budget, 0)
                        for name, key in (("supp vol @1.05N", cv), ("supp inten @1.05N", ci)):
                            add = far[np.argsort(-key[far])][:room]
                            u = np.vstack([p_dog, c_um[add]])
                            h, _ = recall_at(gt_um, u)
                            hit[name] += h; kept[name] += len(u)
            print(f"  {si}/{len(samples)}  {s.name}  "
                  + "  ".join(f"r{r:g} {np.mean(secs[r]):.1f}s/frame" for r in radii if secs[r]),
                  flush=True)

    print(f"\n{tot} labelled GT nodes over {len(samples)} samples x {args.frames} frames, "
          f"budget matched to the DoG arm (q=0.80)")
    print(f"{'arm':20s}{'kept':>9}{'per DoG':>9}{'recall':>9}{'vs DoG':>9}")
    base = hit["DoG @N"] / max(tot, 1)
    for a in ARMS:
        rc = hit[a] / max(tot, 1)
        ratio = kept[a] / max(kept["DoG @N"], 1)
        print(f"{a:20s}{kept[a]:>9}{ratio:>9.2f}{rc:>9.4f}{rc - base:>+9.4f}")
    print()
    if new_cell_dist:
        a = np.asarray(new_cell_dist)
        print(f"GT nodes matched by FOCUS-all but NOT by exhaustive DoG: {len(a)}  "
              f"-> distance to the nearest DoG peak of any rank: median {np.median(a):.2f} um, "
              f"p25 {np.percentile(a,25):.2f}, p75 {np.percentile(a,75):.2f}; "
              f"beyond 7 um (no DoG peak at all): {(a > 7).mean():.0%}")
    print()
    for r in radii:
        if secs[r]:
            print(f"cell_radius {r:g}: {np.mean(secs[r]):.2f} s/frame on {args.device}"
                  f"  -> 19,900 hidden frames = {np.mean(secs[r]) * 19900 / 3600:.1f} h here")
    print("\nREGISTERED: distillation build starts only if the best matched-budget arm beats DoG by >= 0.03.")
    print("Direct submission needs <= ~2 s/frame on a T4 (a T4 is ~3-4x slower than this GPU).")


if __name__ == "__main__":
    main()
