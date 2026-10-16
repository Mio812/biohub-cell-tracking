#!/usr/bin/env python
"""D68: per-node appearance features for the 87-film stack graphs (peak, mean, contrast,
compactness in a +-2 z / +-6 xy window, frame-normalised; DeepCenter public-model score),
merged into the D66 pair table as a/b features and their differences."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import open_volume, read_frame
from d49_division_recovery import Veto, film_graph
from d53_division_features import window_feats
sub = pd.read_csv(ROOT / "work/anatomy_out/submission.csv")
veto = Veto(str(ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt"), ROOT / "data/train")
rows = []
for k, ds in enumerate(sorted(sub.dataset.unique())):
    tzyx, e = film_graph(sub, ds); vol = open_volume(ROOT / f"data/train/{ds}.zarr")
    t_all = tzyx[:, 0].astype(int)
    for t in np.unique(t_all):
        f = read_frame(vol, int(t)); norm = float(np.percentile(f, 99.5)) + 1e-6
        idx = np.where(t_all == t)[0]
        for i in idx:
            w = window_feats(f, tzyx[i, 1:], norm)
            rows.append((ds, int(i), w["peak"], w["mean"], w["contrast"], w["compact"], veto.score(ds, int(t), tzyx[i, 1:])))
    veto._heat.clear(); veto._vol.pop(ds, None)
    print(f"[{k+1}/87] {ds}: {len(idx)} nodes/frame-ish, total rows {len(rows):,}", flush=True)
nf = pd.DataFrame(rows, columns=["dataset", "node", "peak", "mean", "contrast", "compact", "dc"])
nf.to_parquet(ROOT / "work/d68_node_feats.parquet", index=False)
pairs = pd.read_parquet(ROOT / "work/d66_pairs.parquet")
a = nf.rename(columns={"node": "a", "peak": "peak_a", "mean": "mean_a", "contrast": "contrast_a", "compact": "compact_a", "dc": "dc_a"})
b = nf.rename(columns={"node": "b", "peak": "peak_b", "mean": "mean_b", "contrast": "contrast_b", "compact": "compact_b", "dc": "dc_b"})
pairs = pairs.merge(a, on=["dataset", "a"], how="left").merge(b, on=["dataset", "b"], how="left")
pairs["peak_diff"] = (pairs.peak_a - pairs.peak_b).abs(); pairs["compact_diff"] = (pairs.compact_a - pairs.compact_b).abs(); pairs["dc_min"] = np.minimum(pairs.dc_a, pairs.dc_b)
pairs.to_parquet(ROOT / "work/d66_pairs_app.parquet", index=False)
print("pairs with appearance:", len(pairs), "->", ROOT / "work/d66_pairs_app.parquet")
