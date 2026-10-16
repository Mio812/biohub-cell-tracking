#!/usr/bin/env python
"""D52: the count term. (1) Oracle bound: on films where the stack over-counts
(N_pred > N_est), remove the shortest tracks until N_pred <= N_est (or drop
tracks of length <= L) and score with the official metric. (2) Estimator:
DeepCenter (public weights) peak count on 3 frames x T versus N_est."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import estimated_n_nodes, open_volume, read_frame
from biohub.deepcenter import get_deepcenter
from d49_division_recovery import film_graph, score
from tracking_cellmot.metrics import summarise

sub = pd.read_csv(ROOT / "work/anatomy_out/submission.csv")
gt = ROOT / "data/train"
dc = get_deepcenter(str(ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt"), "cuda")

def tracks(tzyx, e):
    n = len(tzyx); nxt = -np.ones(n, int); prv = -np.ones(n, int)
    outdeg = np.bincount(e[:, 0], minlength=n)
    for s, d in e:
        if outdeg[s] == 1: nxt[s] = d
        prv[d] = s
    # track = maximal chain through single-child links; forks start new tracks
    seen = np.zeros(n, bool); out = []
    for i in range(n):
        if seen[i] or (prv[i] >= 0 and outdeg[prv[i]] == 1): continue
        cur = i; tr = []
        while cur >= 0 and not seen[cur]:
            seen[cur] = True; tr.append(cur); cur = nxt[cur]
        out.append(tr)
    return out

rows = []
for ds in sorted(sub.dataset.unique()):
    geff = gt / f"{ds}.geff"; nest = estimated_n_nodes(geff)
    tzyx, e = film_graph(sub, ds); n = len(tzyx)
    base = score(tzyx, e, geff)
    trs = tracks(tzyx, e); lens = np.array([len(t) for t in trs])
    rec = dict(dataset=ds, n_pred=n, n_est=nest, ratio=(n - nest) / nest, base_adj=base["adj_edge_jaccard"], base_J=base["edge_jaccard"],
               n_tracks=len(trs), frac_nodes_in_tracks_le3=float(lens[lens <= 3].sum() / n))
    # oracle: drop shortest tracks first until n <= nest (only if over-counting)
    if n > nest:
        order = np.argsort(lens)
        drop = set(); k = n
        for ti in order:
            if k <= nest: break
            drop.update(trs[ti]); k -= lens[ti]
        keep = np.array([i not in drop for i in range(n)])
        idx = -np.ones(n, int); idx[keep] = np.arange(keep.sum())
        e2 = np.array([[idx[s], idx[d]] for s, d in e if keep[s] and keep[d]], dtype=np.int64).reshape(-1, 2)
        capped = score(tzyx[keep], e2, geff)
        rec.update(cap_adj=capped["adj_edge_jaccard"], cap_J=capped["edge_jaccard"], dropped=int((~keep).sum()), longest_dropped=int(lens[order][: (np.cumsum(lens[order]) >= n - nest).argmax() + 1].max()))
    # DeepCenter count estimate on 3 frames
    vol = open_volume(gt / f"{ds}.zarr"); T = vol.shape[0]
    cnt = {}
    for floor in (0.1, 0.2, 0.3):
        c = 0
        for t in sorted({0, T // 2, T - 1}):
            pk, _ = dc.peaks(read_frame(vol, t), floor); c += len(pk)
        cnt[floor] = c * T / 3
    rec.update(dc_est_01=cnt[0.1], dc_est_02=cnt[0.2], dc_est_03=cnt[0.3])
    rows.append(rec)
df = pd.DataFrame(rows); df.to_csv(ROOT / "work/d52_count_cap.csv", index=False)
over = df[df.ratio > 0]
print(f"films {len(df)}, over-counting {len(over)}; oracle cap on them: adjJ {over.base_adj.mean():.4f} -> {over.cap_adj.mean():.4f} (J {over.base_J.mean():.4f} -> {over.cap_J.mean():.4f}); "
      f"mean over all films {((df.cap_adj.fillna(df.base_adj)).mean() - df.base_adj.mean()):+.4f}")
for fl, col in ((0.1, "dc_est_01"), (0.2, "dc_est_02"), (0.3, "dc_est_03")):
    err = (df[col] - df.n_est) / df.n_est
    print(f"DeepCenter count floor {fl}: (est-N_est)/N_est median {err.median():+.3f}, p10 {err.quantile(.1):+.3f}, p90 {err.quantile(.9):+.3f}, |err|<0.10 in {(err.abs() < 0.10).mean():.0%} of films")
    for emb in ("44b6", "6bba"):
        x = err[df.dataset.str.startswith(emb)]; print(f"     {emb}: median {x.median():+.3f}  p10 {x.quantile(.1):+.3f}  p90 {x.quantile(.9):+.3f}")
print(over.sort_values("ratio", ascending=False)[["dataset", "n_pred", "n_est", "ratio", "base_adj", "cap_adj", "dropped", "longest_dropped", "dc_est_02"]].round(3).head(10).to_string())
