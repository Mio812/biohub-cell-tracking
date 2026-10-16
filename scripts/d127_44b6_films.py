#!/usr/bin/env python
"""D127: why do three artefact-free 44b6 films carry the whole K953 deficit? Edge-by-edge, K953 stack vs v6.

For each film: the GT edges each graph finds (TP sets) and the charged false edges (FP sets, as pred-endpoint GT ids).
A GT edge lost by K953 (found by v6) is classified by what K953 has there:
  unmatched_src / unmatched_dst : the GT node has no K953 node matched to it (detection or coordinates)
  mislinked                     : both GT nodes are matched in K953 but K953 links them differently
Extra K953 FPs are classified as swap (both ends matched to GT nodes, wrong pair) vs half (one end unmatched), and binned
by frame to see whether they cluster (a frame-level failure) or spread.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d126_k953_teardown import graphs_for  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

FILMS = sys.argv[1:] or ["44b6_d5e7d891", "44b6_9be80b04", "44b6_e28840c6"]


def labels(tzyx, e, geff):
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    gt_out = {a for a, _ in gE}; gt_in = {b for _, b in gE}
    tps, fps = set(), []
    for s, d in e:
        gs, gd = p2g.get(int(s)), p2g.get(int(d))
        if not ((gs is not None and gs in gt_out) or (gd is not None and gd in gt_in)): continue
        if gs is not None and gd is not None and (gs, gd) in gE: tps.add((gs, gd))
        else: fps.append((gs, gd, int(tzyx[int(s), 0]), "swap" if (gs is not None and gd is not None) else "half"))
    return gE, tps, fps, set(p2g.values()), gtzyx


def main() -> None:
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet"); sc = pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet")
    for ds in FILMS:
        cm = dict(zip(cand[cand.dataset == ds].node.astype(int), cand[cand.dataset == ds].score_ens.astype(float)))
        fm = dict(zip(fs[fs.dataset == ds].node.astype(int), fs[fs.dataset == ds].p.astype(float)))
        sm = dict(zip(sc[sc.dataset == ds].node.astype(int), sc[sc.dataset == ds].p.astype(float)))
        gr = graphs_for(ds, cm, {**cm, **fm}, sm); geff = ROOT / f"data/train/{ds}.geff"
        out = {k: labels(*gr[k], geff) for k in ("v6", "k953stack", "old", "k953")}
        gE = out["v6"][0]; gt_t = out["v6"][4][:, 0].astype(int)
        print(f"\n== {ds}: {len(gE)} GT edges over frames {gt_t.min()}-{gt_t.max()}, {len(out['v6'][4])} GT nodes")
        for k in ("old", "k953", "v6", "k953stack"):
            _, tps, fps, matched, _ = out[k]
            print(f"   {k:10s} TP {len(tps):5d}  FP {len(fps):4d} (swap {sum(f[3] == 'swap' for f in fps):3d}, half {sum(f[3] == 'half' for f in fps):3d})  "
                  f"GT nodes matched {len(matched)}")
        _, tp6, fp6, m6, _ = out["v6"]; _, tpk, fpk, mk, _ = out["k953stack"]
        lost = tp6 - tpk; gained = tpk - tp6
        cls = Counter("unmatched_src" if a not in mk else ("unmatched_dst" if b not in mk else "mislinked") for a, b in lost)
        print(f"   GT edges found by v6 but not K953: {len(lost)} {dict(cls)} | found by K953 but not v6: {len(gained)}")
        fr_k = Counter(f[2] for f in fpk); fr_6 = Counter(f[2] for f in fp6)
        extra = {t: fr_k[t] - fr_6.get(t, 0) for t in fr_k if fr_k[t] - fr_6.get(t, 0) > 0}
        top = sorted(extra.items(), key=lambda x: -x[1])[:8]
        print(f"   frames with extra K953 FPs (t: +n): {top}  | spread over {len(extra)} frames")
        lost_t = Counter(int(gt_t[a]) for a, b in lost)
        print(f"   frames of the lost GT edges (t: n): {sorted(lost_t.items(), key=lambda x: -x[1])[:8]}")
        unm = [g for g in m6 if g not in mk]
        if unm:
            print(f"   GT nodes matched in v6 but NOT in K953: {len(unm)}; their frames: {sorted(Counter(int(gt_t[g]) for g in unm).items(), key=lambda x: -x[1])[:8]}")


if __name__ == "__main__":
    main()
