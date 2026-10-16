#!/usr/bin/env python
"""D82: where are the divisions still missed after E+ -> J2 -> M(0.85) -> veto? Per GT division not scored as TP,
the local predicted topology (official matching, 7 um): parent matched? daughters matched at t+1? their predecessor
(orphan / parent / other q: a duplicate of the parent, a real other cell, unmatched)? if a daughter is unmatched at
t+1, is its GT successor matched at t+2 and is that node an orphan (a fork one frame LATE at the first daughter is
accepted by the scorer: candidate forks = matched parent-side nodes AND their successors, with grandchild evidence)?
Plus the parent's out-of-fold detector score. Writes work/d82_census.csv."""
from __future__ import annotations
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR
from biohub.score import gt_to_tracksdata, to_tracksdata
from biohub.data import read_gt
from d49_division_recovery import film_graph
from d79_mitosis_apply import add_forks
from d80_fork_veto import veto
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs, score_divisions


def one(args):
    sub_path, ds, scores, theta = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); geff = ROOT / f"data/train/{ds}.geff"
    e_m, _, _ = add_forks(tzyx, e, scores, theta, "orphan"); e2, _ = veto(tzyx, e_m, scores, 0.1, 0.5, "short")
    n = len(tzyx); pos = tzyx[:, 1:] * SCALE_ARR
    pred = {}; succ = defaultdict(list)
    for s, d in e2: pred[int(d)] = int(s); succ[int(s)].append(int(d))
    outdeg = np.bincount(e2[:, 0], minlength=n)

    def age(i):
        L = 0
        while i in pred and L < 500: i = pred[i]; L += 1
        return L

    pred_g = to_tracksdata(tzyx, e2); gt_g = gt_to_tracksdata(geff)
    gids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(gids)}
    gt_t = gtzyx[:, 0].astype(int)
    gsucc = defaultdict(list); gpred = {}
    for s, d in gedges: gsucc[gorder[int(s)]].append(gorder[int(d)]); gpred[gorder[int(d)]] = gorder[int(s)]
    ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    ds_ = score_divisions(pred_g, gt_g, SCALE, 7.0)
    rows = []
    for g, kids in gsucc.items():
        if len(kids) < 2: continue
        tp = int(ds_.scores.get(g, 0))
        p = g2p.get(g); gp = g2p.get(gpred.get(g, -1))
        r = dict(dataset=ds, gt=g, t=int(gt_t[g]), tp=tp, parent=p is not None, grandparent=gp is not None,
                 score=float(scores.get(p, np.nan)) if p is not None else np.nan,
                 p_outdeg=int(outdeg[p]) if p is not None else -1)
        for k, c in enumerate(kids[:2]):
            d = g2p.get(c); r[f"d{k}"] = d is not None
            if d is not None:
                q = pred.get(d); r[f"d{k}_pred"] = "orphan" if q is None else ("parent" if q == p else "other")
                if q is not None and q != p:
                    r[f"d{k}_q_dist_p"] = float(np.linalg.norm(pos[q] - pos[p])) if p is not None else np.nan
                    r[f"d{k}_q_outdeg"] = int(outdeg[q]); r[f"d{k}_q_age"] = age(q); r[f"d{k}_q_matched"] = q in p2g
                    r[f"d{k}_q_gt_same_tree"] = (q in p2g) and (gpred.get(p2g[q], -1) == gpred.get(g, -2) or p2g[q] == g)
                r[f"d{k}_dist_p"] = float(np.linalg.norm(pos[d] - pos[p])) if p is not None else np.nan
            else:
                gc = gsucc.get(c, [])
                gcp = g2p.get(gc[0]) if gc else None
                r[f"d{k}_gc"] = gcp is not None
                if gcp is not None:
                    q = pred.get(gcp)
                    r[f"d{k}_gc_pred"] = "orphan" if q is None else ("parent" if (q == p or p2g.get(q) == g) else "other")
                    r[f"d{k}_gc_dist_p"] = float(np.linalg.norm(pos[gcp] - pos[p])) if p is not None else np.nan
        if r["d0"] and r["d1"]:
            r["sister"] = float(np.linalg.norm(pos[g2p[kids[0]]] - pos[g2p[kids[1]]]))
        rows.append(r)
    return rows


def main():
    rows = pd.read_parquet(ROOT / "work/d79/rows_scored.parquet"); rows = rows[rows.score_ens.notna()]
    jobs = [(str(ROOT / "work/c_local/submission_EJ87.csv"), ds, dict(zip(g.node.astype(int), g.score_ens.astype(float))), 0.85) for ds, g in rows.groupby("dataset")]
    with Pool(8) as pool: res = pool.map(one, jobs)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(ROOT / "work/d82_census.csv", index=False)
    print(f"GT divisions on the 87 films: {len(df)}; TP {int(df.tp.sum())}; FN {int((df.tp == 0).sum())}")
    fn = df[df.tp == 0]
    print(f"FN with parent matched: {int(fn.parent.sum())} (grandparent matched but parent not: {int((~fn.parent & fn.grandparent).sum())}; neither: {int((~fn.parent & ~fn.grandparent).sum())})")
    pm = fn[fn.parent]
    print(f"  parent detector score: >= 0.85: {int((pm.score >= 0.85).sum())}, 0.5-0.85: {int(((pm.score >= 0.5) & (pm.score < 0.85)).sum())}, < 0.5: {int((pm.score < 0.5).sum())}, unscored: {int(pm.score.isna().sum())}")
    both = pm[pm.d0 & pm.d1]; one_ = pm[pm.d0 ^ pm.d1]; none = pm[~pm.d0 & ~pm.d1]
    print(f"  daughters matched at t+1: both {len(both)}, one {len(one_)}, none {len(none)}")
    if len(both):
        both = both.assign(cat=both.apply(lambda r: "+".join(sorted([str(r.d0_pred), str(r.d1_pred)])), axis=1))
        for c, g in both.groupby("cat"):
            print(f"    both matched, predecessors {c:16s}: {len(g):3d}  score>=0.85: {int((g.score >= 0.85).sum())}  0.5-0.85: {int(((g.score >= 0.5) & (g.score < 0.85)).sum())}  sister 4-16um: {int(((g.sister >= 4) & (g.sister <= 16)).sum())}")
        for k in (0, 1):
            o = both[both[f"d{k}_pred"] == "other"]
            if len(o):
                print(f"    d{k} owned by other q: n={len(o)}  q within 3um of parent: {int((o[f'd{k}_q_dist_p'] <= 3).sum())}, 3-6um: {int(((o[f'd{k}_q_dist_p'] > 3) & (o[f'd{k}_q_dist_p'] <= 6)).sum())}, >6um: {int((o[f'd{k}_q_dist_p'] > 6).sum())}; q matched to GT: {int(o[f'd{k}_q_matched'].fillna(False).astype(bool).sum())} (same tree {int(o[f'd{k}_q_gt_same_tree'].fillna(False).astype(bool).sum())}); q outdeg>=2: {int((o[f'd{k}_q_outdeg'] >= 2).sum())}; q age<=2: {int((o[f'd{k}_q_age'] <= 2).sum())}")
    if len(one_):
        gc = []
        for _, r in one_.iterrows():
            k = 1 if r.d0 else 0
            gc.append((bool(r.get(f"d{k}_gc", False)), r.get(f"d{k}_gc_pred", None), r.score, r.get(f"d{k}_gc_dist_p", np.nan), r.get(f"d{1-k}_pred", None)))
        gc = pd.DataFrame(gc, columns=["gc", "gc_pred", "score", "gc_dist", "d_other_pred"])
        print(f"    one daughter matched: its predecessor: {one_.apply(lambda r: r.d0_pred if r.d0 else r.d1_pred, axis=1).value_counts().to_dict()}")
        print(f"    the unmatched daughter's GT successor matched at t+2: {int(gc.gc.sum())} of {len(gc)}; of those, predecessor: {gc[gc.gc].gc_pred.value_counts().to_dict()}; parent score>=0.85 among orphan-gc: {int(((gc.gc_pred == 'orphan') & (gc.score >= 0.85)).sum())}, 0.5-0.85: {int(((gc.gc_pred == 'orphan') & (gc.score >= 0.5) & (gc.score < 0.85)).sum())}; gc dist to parent median {gc[gc.gc].gc_dist.median():.1f} um, max {gc[gc.gc].gc_dist.max():.1f}")
    d0gc = int(none["d0_gc"].fillna(False).astype(bool).sum()) if "d0_gc" in none else 0
    d1gc = int(none["d1_gc"].fillna(False).astype(bool).sum()) if "d1_gc" in none else 0
    print(f"  no daughter matched: {len(none)}; grandchildren matched: d0 {d0gc}, d1 {d1gc}")
    print(f"  parent matched with a predicted fork already (outdeg>=2) but FN: {int((pm.p_outdeg >= 2).sum())}")


if __name__ == "__main__":
    main()
