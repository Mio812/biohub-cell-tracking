#!/usr/bin/env python
"""D53 part 1: build the labelled candidate table for a second-daughter classifier.

For every film of the anatomy output: candidates = (single-child parent p at t
with linked child c at t+1 within 10 um, node d at t+1, d != c, |p-d| <= 12 um,
|c-d| <= 16 um). d is an ORPHAN (no predecessor) or OWNED by q != p.

Label from the official matching (7 um, anisotropic):
  1  p matched to a GT dividing node g and d matched to a child of g
  0  p matched to an annotated GT node that continues (out-degree 1) -- adding a
     fork there is a false positive by the metric's own rule; or d matched to a
     GT node whose GT parent is matched to a predicted node other than p
 -1  unknown (unannotated) -- excluded from training, included at application

Features: geometry, track context, appearance windows (+-2 z, +-6 y/x voxels,
frame-normalised) at d, c, p (t+1, t+1, t) and at p's position one frame
earlier, sister-similarity ratios, DeepCenter (public weights) scores.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, open_volume, read_frame  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import Veto, film_graph  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

WZ, WY, WX = 2, 6, 6     # window half-sizes in voxels: +-3.25 um z, +-2.4 um y/x


def window_feats(frame: np.ndarray, zyx: np.ndarray, norm: float) -> dict:
    z, y, x = [int(round(v)) for v in zyx]
    Z, Y, X = frame.shape
    z0, z1 = max(0, z - WZ), min(Z, z + WZ + 1)
    y0, y1 = max(0, y - WY), min(Y, y + WY + 1)
    x0, x1 = max(0, x - WX), min(X, x + WX + 1)
    w = frame[z0:z1, y0:y1, x0:x1].astype(np.float32) / norm
    if w.size == 0:
        return dict(peak=np.nan, mean=np.nan, contrast=np.nan, compact=np.nan, core=np.nan)
    peak = float(w.max()); mean = float(w.mean())
    # core (inner 1/2 radius) vs ring
    cz0, cz1 = max(0, z - 1), min(Z, z + 2); cy0, cy1 = max(0, y - 3), min(Y, y + 4); cx0, cx1 = max(0, x - 3), min(X, x + 4)
    core = float(frame[cz0:cz1, cy0:cy1, cx0:cx1].astype(np.float32).mean() / norm)
    ring = (w.sum() - frame[cz0:cz1, cy0:cy1, cx0:cx1].astype(np.float32).sum() / norm) / max(w.size - (cz1 - cz0) * (cy1 - cy0) * (cx1 - cx0), 1)
    contrast = core - float(ring)
    # compactness: intensity-weighted second moment (um^2) around the window centre, lower = tighter
    wpos = np.moveaxis(np.indices(w.shape), 0, -1).reshape(-1, 3).astype(np.float32)
    wpos[:, 0] = (wpos[:, 0] + z0 - z) * SCALE[0]; wpos[:, 1] = (wpos[:, 1] + y0 - y) * SCALE[1]; wpos[:, 2] = (wpos[:, 2] + x0 - x) * SCALE[2]
    wt = np.clip(w.reshape(-1) - np.percentile(w, 30), 0, None) + 1e-6
    compact = float((wt * (wpos ** 2).sum(1)).sum() / wt.sum())
    return dict(peak=peak, mean=mean, contrast=contrast, compact=compact, core=core)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--gt-dir", default=str(ROOT / "data/train"))
    ap.add_argument("--out", default=str(ROOT / "work/d53_candidates.csv"))
    ap.add_argument("--parent-max", type=float, default=12.0)
    ap.add_argument("--sister-max", type=float, default=16.0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--orphan-only", action="store_true", help="candidates d with no predecessor only (the ORPHAN bucket)")
    args = ap.parse_args()
    sub = pd.read_csv(args.submission)
    gt_dir = Path(args.gt_dir)
    stems = sorted(sub.dataset.astype(str).unique())
    if args.only:
        stems = [s for s in stems if s in set(args.only.split(","))]
    veto = Veto(str(ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt"), gt_dir)
    rows = []
    for fi, ds in enumerate(stems):
        geff = gt_dir / f"{ds}.geff"
        tzyx, e = film_graph(sub, ds); n = len(tzyx)
        pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(geff)
        matched = _match_full(pred_g, gt_g, SCALE, 7.0)
        ma = _matched_node_attrs(matched)
        p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
        g2p = defaultdict(list)
        for pp, gg in p2g.items(): g2p[gg].append(pp)
        gt_out = {g: gt_g.successors(g) for g in gt_g.node_ids()}
        gt_in = {g: gt_g.predecessors(g) for g in gt_g.node_ids()}
        outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
        succ = defaultdict(list); pred = {}
        for s, d in e:
            succ[int(s)].append(int(d)); pred[int(d)] = int(s)
        t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
        by_t = defaultdict(list)
        for i, t in enumerate(t_all): by_t[int(t)].append(i)
        # track age (frames since start) and forward length
        age = np.zeros(n, int); fwd = np.zeros(n, int)
        for t in sorted(by_t):
            for i in by_t[t]:
                age[i] = age[pred[i]] + 1 if i in pred else 0
        for t in sorted(by_t, reverse=True):
            for i in by_t[t]:
                fwd[i] = (max(fwd[s] for s in succ[i]) + 1) if succ[i] else 0
        vol = open_volume(gt_dir / f"{ds}.zarr"); T = vol.shape[0]
        fcache: dict[int, np.ndarray] = {}; ncache: dict[int, float] = {}
        def frame(t):
            if t not in fcache:
                if len(fcache) > 6: fcache.pop(min(fcache))
                f = read_frame(vol, t); fcache[t] = f; ncache[t] = float(np.percentile(f, 99.5)) + 1e-6
            return fcache[t], ncache[t]
        n_cand = 0
        for t in sorted(by_t):
            nxt = by_t.get(t + 1, [])
            if not nxt: continue
            tree = cKDTree(pos[nxt])
            parents = [i for i in by_t[t] if outdeg[i] == 1 and t_all[succ[i][0]] == t + 1 and np.linalg.norm(pos[i] - pos[succ[i][0]]) <= 10.0]
            if not parents: continue
            for i in parents:
                c = succ[i][0]
                for k in tree.query_ball_point(pos[i], args.parent_max):
                    d = nxt[k]
                    if d == c: continue
                    sister = float(np.linalg.norm(pos[c] - pos[d]))
                    if sister > args.sister_max: continue
                    q = pred.get(d)
                    if q == i: continue
                    if args.orphan_only and q is not None: continue
                    # label
                    g = p2g.get(i); gd = p2g.get(d)
                    if g is not None and len(gt_out[g]) >= 2 and gd is not None and gd in gt_out[g]:
                        label = 1
                    elif g is not None and len(gt_out[g]) == 1:
                        label = 0
                    elif gd is not None and gt_in[gd] and any(pp != i for pp in g2p.get(gt_in[gd][0], [])):
                        label = 0
                    else:
                        label = -1
                    fp, np_ = frame(t); fd, nd = frame(t + 1)
                    wd = window_feats(fd, tzyx[d, 1:], nd); wc = window_feats(fd, tzyx[c, 1:], nd); wp = window_feats(fp, tzyx[i, 1:], np_)
                    if t - 1 >= 0:
                        fpp, npp = frame(t - 1); wpp = window_feats(fpp, tzyx[i, 1:], npp)
                    else:
                        wpp = dict(peak=np.nan, mean=np.nan, contrast=np.nan, compact=np.nan, core=np.nan)
                    sd_, sc_ = succ.get(d, []), succ.get(c, [])
                    gdiv = (float(np.linalg.norm(pos[sd_[0]] - pos[sc_[0]])) - sister) if len(sd_) == 1 and len(sc_) == 1 else np.nan
                    rec = dict(dataset=ds, embryo=ds.split("_")[0], t=t, p=i, c=c, d=d, q=(-1 if q is None else q), label=label,
                               parent_dist=float(np.linalg.norm(pos[i] - pos[d])), child_dist=float(np.linalg.norm(pos[i] - pos[c])), sister=sister,
                               grand_div=gdiv, d_orphan=int(q is None), q_step=(np.nan if q is None else float(np.linalg.norm(pos[q] - pos[d]))),
                               q_age=(np.nan if q is None else int(age[q])), q_to_p=(np.nan if q is None else float(np.linalg.norm(pos[q] - pos[i]))),
                               p_age=int(age[i]), d_fwd=int(fwd[d]), c_fwd=int(fwd[c]), n_cands_p=0,
                               veto_d=veto.score(ds, t + 1, tzyx[d, 1:]), veto_c=veto.score(ds, t + 1, tzyx[c, 1:]), veto_p=veto.score(ds, t, tzyx[i, 1:]))
                    for k_, v_ in wd.items(): rec[f"d_{k_}"] = v_
                    for k_, v_ in wc.items(): rec[f"c_{k_}"] = v_
                    for k_, v_ in wp.items(): rec[f"p_{k_}"] = v_
                    for k_, v_ in wpp.items(): rec[f"pp_{k_}"] = v_
                    rec["sis_peak_ratio"] = wd["peak"] / max(wc["peak"], 1e-6); rec["sis_compact_ratio"] = wd["compact"] / max(wc["compact"], 1e-6)
                    rec["p_bright_change"] = wp["peak"] - wpp["peak"] if wpp["peak"] == wpp["peak"] else np.nan
                    rows.append(rec); n_cand += 1
        veto._heat.clear(); veto._vol.pop(ds, None)
        lab = pd.Series([r["label"] for r in rows if r["dataset"] == ds]).value_counts().to_dict()
        print(f"[{fi+1}/{len(stems)}] {ds}: {n_cand} candidates, labels {lab}", flush=True)
    df = pd.DataFrame(rows)
    # candidates per parent (competition)
    df["n_cands_p"] = df.groupby(["dataset", "p"]).d.transform("count")
    df.to_csv(args.out, index=False)
    print("total", len(df), "labels", df.label.value_counts().to_dict(), "->", args.out)


if __name__ == "__main__":
    main()
