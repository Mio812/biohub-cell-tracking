#!/usr/bin/env python
"""D57: frozen frames and time gaps. For every transition of the 87 films: is frame t+1 a
byte-copy of frame t (frozen)? mean |diff| between the frames (a time-gap signal)? median
annotated GT step at that transition? Do jumps follow frozen frames?"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from biohub.data import open_volume, read_frame, read_gt, SCALE_ARR
sub = pd.read_csv(ROOT / "work/anatomy_out/submission.csv")
rows = []
for ds in sorted(sub.dataset.unique()):
    vol = open_volume(ROOT / f"data/train/{ds}.zarr"); T = vol.shape[0]
    ids, g, edges = read_gt(ROOT / f"data/train/{ds}.geff"); order = {int(i): k for k, i in enumerate(ids)}
    per_t = {}
    for s, d in edges:
        a, b = order[int(s)], order[int(d)]; per_t.setdefault(int(g[a, 0]), []).append(np.linalg.norm((g[b, 1:] - g[a, 1:]) * SCALE_ARR))
    prev = read_frame(vol, 0).astype(np.float32)
    for t in range(T - 1):
        cur = read_frame(vol, t + 1).astype(np.float32)
        diff = float(np.abs(cur - prev).mean())
        rows.append(dict(dataset=ds, t=t, frozen=bool(diff == 0.0), diff=diff, n_gt=len(per_t.get(t, [])), gt_step=(float(np.median(per_t[t])) if t in per_t else np.nan)))
        prev = cur
df = pd.DataFrame(rows); df.to_csv(ROOT / "work/d57_frozen_gap.csv", index=False)
# normalise the diff per film (relative to the film's median diff)
df["rel_diff"] = df["diff"] / df.groupby("dataset")["diff"].transform("median")
fro = df[df.frozen]; print(f"transitions {len(df)}; frozen {len(fro)} in {fro.dataset.nunique()} films")
# what follows a frozen transition?
nxt = df.merge(fro[["dataset", "t"]].assign(t=lambda x: x.t + 1), on=["dataset", "t"])
print(f"transition right AFTER a frozen one: n={len(nxt)}, median rel_diff {nxt.rel_diff.median():.2f}, GT step median {nxt.gt_step.median():.2f} um, frac with GT step > 5: {(nxt.gt_step > 5).mean():.2f}")
jump = df[df.gt_step > 5]
print(f"jump transitions (GT median step > 5 um): {len(jump)}; preceded by a frozen transition: {int(jump.merge(fro[['dataset','t']].assign(t=lambda x: x.t + 1), on=['dataset','t']).shape[0])}; their rel_diff median {jump.rel_diff.median():.2f} vs all {df.rel_diff.median():.2f}")
print("rel_diff quantiles at jump transitions: p10 %.2f p50 %.2f p90 %.2f | non-jump (n_gt>=5): p50 %.2f p90 %.2f p99 %.2f" % (
    jump.rel_diff.quantile(.1), jump.rel_diff.median(), jump.rel_diff.quantile(.9), df[(df.gt_step <= 5) & (df.n_gt >= 5)].rel_diff.median(), df[(df.gt_step <= 5) & (df.n_gt >= 5)].rel_diff.quantile(.9), df[(df.gt_step <= 5) & (df.n_gt >= 5)].rel_diff.quantile(.99)))
big = df[df.gt_step > 8]
print(f"big jumps (> 8 um): {len(big)}; rel_diff p50 {big.rel_diff.median():.2f}; preceded by frozen: {int(big.merge(fro[['dataset','t']].assign(t=lambda x: x.t + 1), on=['dataset','t']).shape[0])}")
