#!/usr/bin/env python
"""D137: census of the dl9 ticket's missed divisions on the new base (87 division films), for a mechanism never tried:
a SYNTHETIC second daughter where the second daughter was never detected.

For every GT division (divider with 2 GT children) not recovered by the dl9 stack (J2 -> M 0.70 -> veto 0.4, OOF scores):
  parent_unmatched      : the GT divider has no matched pred node
  both_daughters_there  : both GT children matched to pred nodes (the fork was not made: detector score / ownership)
  one_daughter_missing  : exactly one GT child has no matched pred node (-> synthetic-daughter territory)
  both_missing          : neither child matched
For one_daughter_missing: the pred parent's single child c; the mirror position 2*p - c (and p + (p - c) scaled) against the
missing GT daughter: within 7 um? And the parent's out-of-fold M score when it exists (it only exists for scored candidates).
Also the displacement |c - p| for dividing vs non-dividing annotated parents, to see whether a cheap pre-filter exists.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

J87 = ROOT / "work/k953_noE/submission_J87.csv"


def one(args):
    ds, sc = args
    tz, e = film_graph(pd.read_csv(J87), ds)
    e, _, _ = add_forks(tz, e, sc, 0.70, "orphan"); e, _ = veto(tz, e, sc, 0.4, 0.5, "short")
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tz, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    ids, g, gedges = read_gt(geff); go = {int(i): k for k, i in enumerate(ids)}
    gk = defaultdict(list)
    for s, d in gedges: gk[go[int(s)]].append(go[int(d)])
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    pos = tz[:, 1:] * SCALE_ARR; gpos = g[:, 1:] * SCALE_ARR
    rows = []; disp = []
    for gp, kids in gk.items():
        pp = g2p.get(gp)
        if len(kids) == 1 and pp is not None and len(succ.get(pp, [])) == 1:       # annotated non-dividing continuation
            disp.append(("nondiv", float(np.linalg.norm(pos[succ[pp][0]] - pos[pp]))))
        if len(kids) != 2: continue
        k_p = [g2p.get(k) for k in kids]
        forked = pp is not None and len(succ.get(pp, [])) >= 2
        if pp is not None and len(succ.get(pp, [])) == 1: disp.append(("div", float(np.linalg.norm(pos[succ[pp][0]] - pos[pp]))))
        if pp is None: cls = "parent_unmatched"
        elif all(x is not None for x in k_p): cls = "both_daughters_there"
        elif any(x is not None for x in k_p): cls = "one_daughter_missing"
        else: cls = "both_missing"
        mirror_hit = np.nan; mirror_d = np.nan
        if cls == "one_daughter_missing" and len(succ.get(pp, [])) == 1:
            c = succ[pp][0]; miss = kids[0] if k_p[0] is None else kids[1]
            q = pos[pp] + (pos[pp] - pos[c])                       # the other pole, mirrored through the parent
            mirror_d = float(np.linalg.norm(q - gpos[miss])); mirror_hit = mirror_d <= 7.0
        rows.append(dict(dataset=ds, cls=cls, forked=forked, parent_score=sc.get(pp) if pp is not None else np.nan,
                         n_pred_kids=len(succ.get(pp, [])) if pp is not None else -1, mirror_d=mirror_d, mirror_hit=mirror_hit))
    return rows, disp


def main() -> None:
    s = pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet")
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in s.groupby("dataset")}
    films = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p: res = p.map(one, [(d, smap.get(d, {})) for d in films])
    df = pd.DataFrame([r for rr, _ in res for r in rr]); dp = pd.DataFrame([x for _, dd in res for x in dd], columns=["kind", "disp"])
    df.to_csv(ROOT / "work/d137_div_census.csv", index=False)
    print(f"GT divisions: {len(df)}; recovered (a pred fork at the matched parent): {int(df.forked.sum())}")
    fn = df[~df.forked]
    print("missed, by class:", fn.cls.value_counts().to_dict())
    om = fn[fn.cls == "one_daughter_missing"]
    print(f"one daughter missing: {len(om)}; pred parent has exactly one child: {int((om.n_pred_kids == 1).sum())}; "
          f"mirror position within 7 um of the missing GT daughter: {int(om.mirror_hit.fillna(False).sum())} (median distance {om.mirror_d.median():.1f} um)")
    print(f"   parent scored by M: {int(om.parent_score.notna().sum())}; of those >= 0.5: {int((om.parent_score >= 0.5).sum())}, >= 0.7: {int((om.parent_score >= 0.7).sum())}")
    bt = fn[fn.cls == "both_daughters_there"]
    print(f"both daughters matched but no fork: {len(bt)}; parent scored: {int(bt.parent_score.notna().sum())}, >= 0.7: {int((bt.parent_score >= 0.7).sum())}")
    for k in ("div", "nondiv"):
        v = dp[dp.kind == k].disp
        print(f"single-child displacement |c - p|, {k:6s}: n {len(v):6,}  median {v.median():.2f} um  p90 {v.quantile(0.9):.2f}  share > 3 um {float((v > 3).mean()):.1%}")


if __name__ == "__main__":
    main()
