#!/usr/bin/env python
"""D47 - a learned detector's cross-embryo transfer, measured locally for the first time.

Every learned detector priced here was trained on both embryos we hold, so no
local number could speak to transfer, and the host route died on a single public
read. DeepCenter's `split_manifest.json` says it was trained on the **71 samples
of 44b6 only** and validated on the **128 of 6bba** (`val_fraction 0.1` over two
embryos holds one out). Its output on 6bba is therefore genuinely cross-embryo
out-of-sample -- the instrument this project lacked.

Same harness as D23/D45: recall against annotated GT inside 7 um, 1-to-1, at a
node budget matched to the shipping DoG arm, on the recall-stratified samples
(the ones DoG does worst on, mostly 6bba) plus a 44b6 in-sample set for the
contrast. Model code, pooling and normalisation are lifted verbatim from the
public stack's notebook, so the detector runs exactly as it runs there.

Two readings, registered before the numbers:

  * 6bba (out of sample) matched-budget recall vs 44b6 (in sample): the size of
    the transfer loss for a detector of this family. Small -> "miscalibration"
    is the live diagnosis for the host route; large -> "fitting".
  * DeepCenter vs DoG at matched budget on the 6bba samples: is a learned
    detector that never saw the embryo still ahead of DoG on it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import SCALE, SCALE_ARR, list_samples, open_volume, read_frame, read_gt  # noqa: E402
from biohub.detect import _local_max_mask, dog_stack  # noqa: E402

GATE_UM = 7.0
NB = ROOT / "work/submit_fusion/biohub-fusion-base.ipynb"
CKPT_DIR = ROOT / "work/pub/deepcenter/weights/full_frame_center"


def recall_at(gt_um, det_um):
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


def lift_deepcenter_code() -> dict:
    """Exec the public notebook's DeepCenter classes/helpers verbatim into a namespace."""
    import re
    nb = json.load(open(NB, encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    ns: dict = {"np": np, "torch": torch, "os": __import__("os"), "Path": Path}
    for name in ("_dc_pool_frame_xy", "_dc_normalize_dynamic_range"):
        i = src.find(f"def {name}")
        j = src.find("\ndef ", i + 5)
        exec(src[i:j], ns)
    # the model classes live inside `if torch is not None:` -- take that block
    i = src.find("class _DCConvBlock3d")
    j = src.find("\nelse:", i)          # the `if torch is not None:` block ends here
    block = src[i:j]
    # dedent one level (they sit under the `if`)
    lines = [l[4:] if l.startswith("    ") else l for l in block.splitlines()]
    exec("\n".join(lines), ns)
    return ns


def dog_arm(v, sigmas, q=0.80):
    dog = dog_stack(v[None, None], np.asarray(sigmas, dtype=np.float64)).max(dim=0).values
    pos = dog[dog > 0]
    thr = torch.quantile(pos.float(), q) if len(pos) else torch.tensor(0.0)
    m = _local_max_mask(dog, 2.0) & (dog > 0)
    idx = torch.nonzero(m, as_tuple=False)
    val = dog[m]
    if not len(val):
        return np.zeros((0, 3)), 0
    n = max(int((val >= thr).sum().item()), 1)
    o = torch.argsort(val, descending=True)          # ALL peaks, best first
    return idx[o].float().cpu().numpy() * SCALE_ARR, n


def dc_peaks(heat: np.ndarray, pool: int, min_val: float = 0.05):
    """Local maxima of the pooled heatmap, mapped back to full-res voxels; value as score."""
    h = torch.as_tensor(heat)[None, None]
    mx = torch.nn.functional.max_pool3d(h, kernel_size=3, stride=1, padding=1)[0, 0]
    m = (torch.as_tensor(heat) == mx) & (torch.as_tensor(heat) > min_val)
    idx = torch.nonzero(m, as_tuple=False).numpy().astype(float)
    val = heat[m.numpy()]
    idx[:, 1] = idx[:, 1] * pool + pool / 2 - 0.5
    idx[:, 2] = idx[:, 2] * pool + pool / 2 - 0.5
    return idx, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--ckpt-path", type=Path, default=None, help="explicit checkpoint file (overrides --ckpt)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ns = lift_deepcenter_code()
    ck = torch.load(args.ckpt_path or (CKPT_DIR / args.ckpt), map_location=args.device, weights_only=False)
    cfg = SimpleNamespace(**ck.get("config", {}))
    model = ns["_DCDeepCenterUNet3D"](base_channels=int(getattr(cfg, "base_channels", 24)))
    model.load_state_dict(ck["model_state"]); model.to(args.device).eval()
    pool = int(getattr(cfg, "pool_factor", 4))
    split = json.load(open(CKPT_DIR / "split_manifest.json"))
    train_set = set(split["train"]); val_set = set(split["val"])
    print(f"DeepCenter {args.ckpt}: epoch {ck.get('epoch')}  trained on {len(train_set)} samples "
          f"({sorted({s.split('_')[0] for s in train_set})}), held out {len(val_set)} "
          f"({sorted({s.split('_')[0] for s in val_set})})")

    # samples: the recall-stratified set (D45's) from 6bba = OUT of sample, plus
    # the same construction restricted to 44b6 = IN sample
    rec = {r["dataset"]: r["node_recall"]
           for r in json.load(open(ROOT / "work/preds/v24_dog_gap.json"))["rows"]}
    ts_pick = np.linspace(0, 99, args.frames).astype(int)
    groups = {"6bba (held out)": [], "44b6 (trained on)": []}
    for s in list_samples(ROOT / "data/train"):
        _, tz, _ = read_gt(s.geff_path)
        per = np.bincount(tz[:, 0].astype(int), minlength=100)
        n_on = int(per[ts_pick].sum())
        if n_on < 20 or s.name not in rec:
            continue
        key = "6bba (held out)" if s.name in val_set else "44b6 (trained on)"
        groups[key].append((rec[s.name], s))
    for k in groups:
        c = sorted(groups[k], key=lambda x: x[0])
        lo = c[: args.limit // 2]; rest = c[args.limit // 2:]
        step = max(len(rest) // max(args.limit - len(lo), 1), 1)
        groups[k] = [x[1] for x in lo] + [x[1] for x in rest[::step][: args.limit - len(lo)]]
        print(f"  {k}: {len(groups[k])} samples")

    sigmas = np.geomspace(1.5, 6.0, 7)
    for gname, samples in groups.items():
        hit = {"DoG @N": 0.0, "DC @N": 0.0, "DC all>0.05": 0.0, "DoG @N_DC": 0.0,
               "DC cap 1.10N": 0.0, "DoG @1.10N": 0.0,
               "DoG @min(N,N_DC)": 0.0, "DC @min(N,N_DC)": 0.0}
        kept = {k: 0 for k in hit}
        tot = 0
        t0 = time.time()
        for s in samples:
            arr = open_volume(s.zarr_path)
            _, tzyx, _ = read_gt(s.geff_path)
            for t in np.linspace(0, arr.shape[0] - 1, args.frames).astype(int):
                gi = np.flatnonzero(tzyx[:, 0] == t)
                if len(gi) < 3:
                    continue
                gt_um = tzyx[gi, 1:] * SCALE_ARR
                raw = read_frame(arr, int(t))
                v = torch.as_tensor(raw, device=args.device, dtype=torch.float32)
                lo, hi = torch.quantile(v.flatten(), torch.tensor([0.01, 0.999], device=args.device))
                v = (v - lo) / torch.clamp(hi - lo, min=1e-6)
                p_all, n = dog_arm(v, sigmas)
                h, g = recall_at(gt_um, p_all[:n]); hit["DoG @N"] += h; kept["DoG @N"] += n; tot += g
                # DeepCenter exactly as the public stack runs it
                pooled = ns["_dc_pool_frame_xy"](raw, pool)
                img = ns["_dc_normalize_dynamic_range"](pooled, cfg)
                with torch.no_grad():
                    logit = model(torch.from_numpy(img[None, None]).to(args.device))
                    heat = torch.sigmoid(logit)[0, 0].cpu().numpy()
                idx, val = dc_peaks(heat, pool)
                um = idx * SCALE_ARR
                o = np.argsort(-val)
                h, _ = recall_at(gt_um, um[o[:n]]); hit["DC @N"] += h; kept["DC @N"] += min(n, len(o))
                h, _ = recall_at(gt_um, um); hit["DC all>0.05"] += h; kept["DC all>0.05"] += len(um)
                # DoG at DC's per-frame count (DoG has every peak now), and both
                # at a 1.10 N cap -- the budget a shipped form would have to obey
                k_dc = len(o)
                h, _ = recall_at(gt_um, p_all[:k_dc]); hit["DoG @N_DC"] += h; kept["DoG @N_DC"] += min(k_dc, len(p_all))
                cap = int(round(1.10 * n))
                h, _ = recall_at(gt_um, um[o[:cap]]); hit["DC cap 1.10N"] += h; kept["DC cap 1.10N"] += min(cap, len(o))
                h, _ = recall_at(gt_um, p_all[:cap]); hit["DoG @1.10N"] += h; kept["DoG @1.10N"] += min(cap, len(p_all))
                # the strict count match: the same k for both on every frame
                k = min(n, len(o))
                h, _ = recall_at(gt_um, p_all[:k]); hit["DoG @min(N,N_DC)"] += h; kept["DoG @min(N,N_DC)"] += k
                h, _ = recall_at(gt_um, um[o[:k]]); hit["DC @min(N,N_DC)"] += h; kept["DC @min(N,N_DC)"] += k
        print(f"\n=== {gname}: {tot} GT nodes, {len(samples)} samples x {args.frames} frames "
              f"({time.time()-t0:.0f}s) ===")
        base = hit["DoG @N"] / max(tot, 1)
        print(f"{'arm':14s}{'kept':>9}{'per DoG':>9}{'recall':>9}{'vs DoG':>9}")
        for a in hit:
            r = hit[a] / max(tot, 1)
            print(f"{a:14s}{kept[a]:>9}{kept[a]/max(kept['DoG @N'],1):>9.2f}{r:>9.4f}{r-base:>+9.4f}")
    print("\nREGISTERED: the 6bba-vs-44b6 gap at matched budget is the transfer loss of a learned")
    print("detector of this family; 'DC @N' on 6bba vs 'DoG @N' says whether it still beats DoG unseen.")


if __name__ == "__main__":
    main()
