#!/usr/bin/env python
"""D91: is there room to RELINK the stack's false edges?

D90 (exact scorer rule: pred_valid = out_valid(source) OR in_valid(target)) decomposed the 3,150 false
edges of the bed: 1,548 'src' (the source is an annotated cell whose GT track continues), 1,577 'dst'
(the target is an annotated cell with a GT predecessor), 25 'both'. In 83 % of them the correct partner
is matched by some predicted node. Converting one FP into a TP is worth (1 + J)/D = +2.8e-5 -- more than
twice a removal -- so 600 conversions would be +0.017.

This script asks whether the correct partner is actually AVAILABLE: for every false 'src' edge s -> d
whose GT successor g' is matched by predicted node p', it records whether p' already has a predecessor,
how far p' is from s, what the stack chose instead, and whether the stack's own choice d is an unmatched
(likely spurious) detection. Same for 'dst' edges from the other side. No mechanism is proposed until
these counts say one could exist.
"""
from __future__ import annotations
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, read_gt
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
from d73_node_rescue import bad_transitions
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs


def one(ds):
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    gsucc = defaultdict(list); gpred = {}
    for a, b in gE: gsucc[a].append(b); gpred[b] = a
    gt_out = {a for a, _ in gE}; gt_in = {b for _, b in gE}
    bad = bad_transitions(ds)
    t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    n = len(tzyx)
    outdeg = np.bincount(e[:, 0], minlength=n); indeg = np.bincount(e[:, 1], minlength=n)
    rows = []
    for s, d in e:
        s, d = int(s), int(d)
        gs, gd = p2g.get(s), p2g.get(d)
        ov = gs is not None and gs in gt_out
        iv = gd is not None and gd in gt_in
        if not (ov or iv): continue
        if gs is not None and gd is not None and (gs, gd) in gE: continue      # TP
        r = dict(ds=ds, t=int(t_all[s]), bad=int(t_all[s]) in bad,
                 kind="both" if (ov and iv) else ("src" if ov else "dst"),
                 step=float(np.linalg.norm(pos[d] - pos[s])), d_matched=gd is not None,
                 outdeg_s=int(outdeg[s]), indeg_d=int(indeg[d]))
        if ov:
            gt_targets = [g2p[x] for x in gsucc.get(gs, []) if x in g2p]
            r["right_target_exists"] = len(gt_targets) > 0
            if gt_targets:
                p_ = min(gt_targets, key=lambda x: float(np.linalg.norm(pos[x] - pos[s])))
                r["rt_indeg"] = int(indeg[p_]); r["rt_dist"] = float(np.linalg.norm(pos[p_] - pos[s]))
                r["rt_same_frame"] = int(t_all[p_]) == int(t_all[s]) + 1
                r["rt_closer_than_chosen"] = r["rt_dist"] < r["step"]
                r["rt_parent_is_tp"] = False
                if indeg[p_] == 1:
                    q = [int(a) for a, b in e if int(b) == p_]
                    if q:
                        gq = p2g.get(q[0])
                        r["rt_parent_is_tp"] = gq is not None and (gq, p2g[p_]) in gE
        if iv:
            gq = gpred.get(gd)
            r["right_source_exists"] = gq in g2p if gq is not None else False
            if r["right_source_exists"]:
                q_ = g2p[gq]
                r["rs_outdeg"] = int(outdeg[q_]); r["rs_dist"] = float(np.linalg.norm(pos[q_] - pos[d]))
                r["rs_same_frame"] = int(t_all[q_]) == int(t_all[d]) - 1
        rows.append(r)
    return rows


def main():
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, films)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_parquet(ROOT / "work/d91_fp_edges.parquet", index=False)
    print(f"false edges {len(df):,} (src {int((df.kind=='src').sum()):,}, dst {int((df.kind=='dst').sum()):,}, both {int((df.kind=='both').sum())})")
    src = df[df.kind.isin(["src", "both"])]
    ok = src[src.right_target_exists.fillna(False)]
    print(f"\nSRC side ({len(src):,}): the GT successor is matched by a predicted node in {len(ok):,} ({len(ok)/max(len(src),1):.0%})")
    print(f"  of those: that node already has a predecessor {int((ok.rt_indeg>0).sum()):,} ({(ok.rt_indeg>0).mean():.0%})"
          f"; is an ORPHAN (free to take) {int((ok.rt_indeg==0).sum()):,} ({(ok.rt_indeg==0).mean():.0%})")
    free = ok[ok.rt_indeg == 0]
    if len(free):
        print(f"  free targets: same frame {free.rt_same_frame.mean():.0%}; closer to s than the stack's choice {free.rt_closer_than_chosen.mean():.0%};"
              f" distance median {free.rt_dist.median():.2f} um (stack's chosen step median {free.step.median():.2f}); at artefact transitions {free.bad.mean():.0%}")
        near = free[(free.rt_dist <= 7.0) & (free.rt_same_frame == True)]
        print(f"  free AND within 7 um AND at t+1: {len(near):,}  -> if every one were relinked: ΔJ = {len(near) * (1 + 0.9074) / 69216:+.4f} (upper bound, needs a rule that finds them blind)")
    taken = ok[ok.rt_indeg > 0]
    if len(taken):
        print(f"  taken targets: the current parent of that node is itself a TP edge in {taken.rt_parent_is_tp.mean():.0%} of cases"
              f" (so taking it would trade one TP for another)")
    dst = df[df.kind.isin(["dst", "both"])]
    ok2 = dst[dst.right_source_exists.fillna(False)]
    print(f"\nDST side ({len(dst):,}): the GT predecessor is matched in {len(ok2):,} ({len(ok2)/max(len(dst),1):.0%});"
          f" that node already has {int((ok2.rs_outdeg>0).sum()):,} outgoing edges ({(ok2.rs_outdeg>0).mean():.0%} busy, {(ok2.rs_outdeg==0).mean():.0%} free)")
    print(f"\nstack's chosen target unmatched (a detection GT does not have): {df.d_matched.eq(False).mean():.0%}")


if __name__ == "__main__":
    main()
