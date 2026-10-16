#!/usr/bin/env python
"""D75: does our DoG detector see the cells the stack misses? For each film: missed GT nodes (no
matched stack node within 7 um), our DoG peaks on those frames at a permissive operating point;
recall of the misses within 3 um, and the size of the false pool (DoG peaks > 5 um from any stack
node and > 3 um from any GT node) per frame, at several response cut-offs."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, open_volume, read_frame
from biohub.detect import detect_frame
from biohub.pipeline import TrackConfig
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs

sub_path = str(ROOT / "work/anatomy_out/submission.csv"); sub = pd.read_csv(sub_path)
stems = sorted(sub.dataset.unique())
lim = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if lim: stems = stems[::max(1, len(stems) // lim)][:lim]
cfg = TrackConfig()
print("DoG cfg: sigmas", np.round(cfg.sigmas_um, 2), "nms", cfg.nms_radius_um, "quantile", cfg.response_quantile, "basis", cfg.threshold_basis, "peak_mode", cfg.peak_mode, flush=True)
tot = defaultdict(float); n_miss = 0; hits = defaultdict(int); pool = defaultdict(int); n_frames = 0; miss_resp = []; stack_resp = []
for i, ds in enumerate(stems):
    tzyx, e = film_graph(sub, ds)
    pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
    ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0)); matched = set(ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list())
    gn = gt_g.node_attrs(attr_keys=["node_id", "t", "z", "y", "x"])
    gt = np.stack([gn[c].to_numpy() for c in ("t", "z", "y", "x")], 1).astype(float); gid = gn["node_id"].to_numpy()
    miss = gt[~np.isin(gid, list(matched))]
    arr = open_volume(ROOT / f"data/train/{ds}.zarr")
    t_all = tzyx[:, 0].astype(int)
    for t in sorted(set(miss[:, 0].astype(int))):
        vol = read_frame(arr, t)
        det = detect_frame(vol, cfg.sigmas_um, device="cuda", nms_radius_um=cfg.nms_radius_um, response_quantile=0.95, max_detections=60000,
                           peak_mode=cfg.peak_mode, threshold_basis=cfg.threshold_basis)
        pz = det.zyx * SCALE_ARR; resp = det.response
        m = miss[miss[:, 0] == t][:, 1:] * SCALE_ARR
        s = tzyx[t_all == t][:, 1:] * SCALE_ARR
        g_t = gt[gt[:, 0] == t][:, 1:] * SCALE_ARR
        if len(pz) == 0: n_miss += len(m); n_frames += 1; continue
        tree = cKDTree(pz)
        d, j = tree.query(m, k=1)
        # response rank threshold: keep peaks with response >= the q-quantile of the frame's peak responses
        for q in (0.0, 0.5, 0.8, 0.9):
            thr = np.quantile(resp, q) if q > 0 else -np.inf
            ok = (d <= 3.0) & (resp[j] >= thr); hits[q] += int(ok.sum())
            keep = resp >= thr
            ds_, _ = cKDTree(s).query(pz[keep], k=1) if len(s) else (np.full(keep.sum(), 99.0), None)
            dg, _ = cKDTree(g_t).query(pz[keep], k=1) if len(g_t) else (np.full(keep.sum(), 99.0), None)
            pool[q] += int(((ds_ > 5.0) & (dg > 3.0)).sum())
        n_miss += len(m); n_frames += 1
        miss_resp += list(resp[j[d <= 3.0]])
        if len(s):
            d2, j2 = tree.query(s, k=1); stack_resp += list(resp[j2[d2 <= 3.0]])
    print(f"[{i+1}/{len(stems)}] {ds}: misses {len(miss)}; cumulative recall@3um: " + " ".join(f"q{q}:{hits[q]/max(n_miss,1):.2f}" for q in hits) + f"; false pool/frame " + " ".join(f"q{q}:{pool[q]/max(n_frames,1):.0f}" for q in pool), flush=True)
print(f"\nmissed GT nodes {n_miss}; DoG recall within 3 um: " + " ".join(f"q{q} {hits[q]/max(n_miss,1):.3f}" for q in hits))
print("false pool per frame (DoG peaks > 5 um from any stack node and > 3 um from any GT node): " + " ".join(f"q{q} {pool[q]/max(n_frames,1):.1f}" for q in pool))
mr, sr = np.array(miss_resp), np.array(stack_resp)
print(f"DoG response at recovered misses: median {np.median(mr):.3f} p25 {np.percentile(mr,25):.3f}; at stack nodes: median {np.median(sr):.3f} p10 {np.percentile(sr,10):.3f}")
