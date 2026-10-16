#!/usr/bin/env python
"""D48: where the stack loses its divisions -- anatomy of every GT division.

Input: a submission.csv produced by the public stack on TRAINING films (the
`anatomy-ns` kernel runs the exact production path on the 87 films that carry
a GT division) and the local GT. For each GT division (parent p at t with
daughters c1, c2 at t+1) the script matches predicted nodes to GT nodes with
the official matcher (7 um, anisotropic scale) and records what the stack
drew around it, then buckets the miss:

  RECOVERED     the official division metric pairs a predicted fork to it
  NO_PARENT     p (and its predecessor) unmatched by any predicted node
  NO_DAUGHTER   a daughter lineage (child or grandchild) unmatched
  ORPHAN        all matched, no fork: the second daughter is a track start
  STOLEN        all matched, no fork: the second daughter has another parent
  WRONG_FORK    a fork exists at the parent but its branches miss a daughter
  OTHER         matched and forked but the metric did not pair it

For ORPHAN and STOLEN it also replays the stack's own safe-division gates on
the predicted geometry (existing-child <= 10, parent <= 9, sister <= 14,
mutual NN, divergence >= 2.25 um at t+2, symmetry tau 0.6) so the gate that
would have rejected the true pair is named; the DeepCenter veto is not
replayed here. Every number is on the training films, in-sample for the
stack's models: the buckets are structural, the absolute recall is not the
hidden set's.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from biohub.data import SCALE, SCALE_ARR, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402

import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs, score_divisions  # noqa: E402
from tracking_cellmot.metrics import evaluate as _evaluate  # noqa: E402
from tracking_cellmot.metrics import per_sample_metrics, summarise  # noqa: E402

from biohub.data import estimated_n_nodes  # noqa: E402

# the stack's safe-division gates (nosweep values)
G_EXISTING_CHILD_MAX = 10.0
G_PARENT_MAX = 9.0
G_SISTER_MAX = 14.0
G_DIVERGE_UM = 2.25
G_SYM_TAU = 0.6


def um(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=float) * SCALE_ARR


def dist(a, b) -> float:
    return float(np.linalg.norm(um(a) - um(b)))


def load_pred(sub: pd.DataFrame, ds: str):
    g = sub[sub.dataset == ds]
    nodes = g[g.row_type == "node"]
    edges = g[g.row_type == "edge"]
    nid = nodes.node_id.astype(int).to_numpy()
    tzyx = nodes[["t", "z", "y", "x"]].to_numpy(float)
    order = {int(i): k for k, i in enumerate(nid)}
    e = np.array([[order[int(s)], order[int(d)]] for s, d in zip(edges.source_id, edges.target_id)
                  if int(s) in order and int(d) in order], dtype=np.int64).reshape(-1, 2)
    return tzyx, e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--gt-dir", default=str(ROOT / "data/train"))
    ap.add_argument("--out", default=str(ROOT / "work/d48_division_anatomy.csv"))
    ap.add_argument("--only", default=None, help="comma-separated stems")
    args = ap.parse_args()

    sub = pd.read_csv(args.submission)
    stems = sorted(sub.dataset.astype(str).unique())
    if args.only:
        stems = [s for s in stems if s in set(args.only.split(","))]
    gt_dir = Path(args.gt_dir)

    rows_div: list[dict] = []
    rows_film: list[dict] = []
    for ds in stems:
        geff = gt_dir / f"{ds}.geff"
        if not geff.exists():
            print(f"{ds}: no GT, skipped"); continue
        tzyx, e = load_pred(sub, ds)
        pred_g = to_tracksdata(tzyx, e)
        gt_g = gt_to_tracksdata(geff)

        # official per-film score (the same call our scorer makes)
        er = _evaluate(pred_g, gt_g, scale=SCALE, max_distance=7.0)
        row = per_sample_metrics(er, estimated_n_nodes(geff), 0.0)
        row["dataset"] = ds
        rows_film.append(row)

        # official division pairing, to label RECOVERED exactly as the metric does
        ds_scores = score_divisions(pred_g, gt_g, scale=SCALE, max_distance=7.0)

        # full matching pred -> gt (one call), plus lookups
        matched = _match_full(pred_g, gt_g, SCALE, 7.0)
        ma = _matched_node_attrs(matched)
        pred_to_gt = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
        gt_to_pred: dict[int, list[int]] = defaultdict(list)
        for p, g in pred_to_gt.items():
            gt_to_pred[g].append(p)
        pn = pred_g.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, "t", "z", "y", "x"])
        ppos = {int(r[0]): (int(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in pn.iter_rows()}
        gn = gt_g.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, "t", "z", "y", "x"])
        gpos = {int(r[0]): (int(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in gn.iter_rows()}

        def zyx(pos):
            return np.array(pos[1:])

        for div in gt_g.dividing_nodes():
            kids = gt_g.successors(div)
            if len(kids) < 2:
                continue
            c1, c2 = kids[0], kids[1]
            t = gpos[div][0]
            gt_step = [dist(zyx(gpos[div]), zyx(gpos[k])) for k in (c1, c2)]
            gt_sister = dist(zyx(gpos[c1]), zyx(gpos[c2]))
            recovered = bool(ds_scores.scores.get(div, 0))

            P = gt_to_pred.get(div, [])
            Pp = [p for g in gt_g.predecessors(div) for p in gt_to_pred.get(g, [])]
            D = []
            for k in (c1, c2):
                lineage = [k, *gt_g.successors(k)]
                D.append([p for g in lineage for p in gt_to_pred.get(g, [])])
            rec = dict(dataset=ds, gt_div=div, t=t, gt_step1=round(gt_step[0], 2), gt_step2=round(gt_step[1], 2),
                       gt_sister=round(gt_sister, 2), recovered=int(recovered),
                       parent_matched=int(bool(P)), grandparent_matched=int(bool(Pp)),
                       d1_matched=int(bool(D[0])), d2_matched=int(bool(D[1])))
            bucket = None
            if recovered:
                bucket = "RECOVERED"
            elif not P and not Pp:
                bucket = "NO_PARENT"
            elif not D[0] or not D[1]:
                bucket = "NO_DAUGHTER"
            else:
                # the predicted parent: prefer the node matched to the divider itself
                pid = P[0] if P else Pp[0]
                succ = pred_g.successors(pid)
                rec["pred_outdeg"] = len(succ)
                # which predicted daughters (matched to the direct GT children) exist
                dd = [gt_to_pred.get(c1, []), gt_to_pred.get(c2, [])]
                linked = [any(s in dset for s in succ) for dset in dd]
                rec["linked_d1"], rec["linked_d2"] = int(linked[0]), int(linked[1])
                if len(succ) >= 2:
                    bucket = "WRONG_FORK" if not all(linked) else "OTHER"
                else:
                    # the daughter the parent does NOT link to (direct child match only)
                    miss = [i for i in (0, 1) if not linked[i] and dd[i]]
                    if not miss:
                        bucket = "OTHER"      # linked through grandchildren only, or both linked?!
                    else:
                        i = miss[0]
                        q = dd[i][0]
                        preds_of_q = pred_g.predecessors(q)
                        if not preds_of_q:
                            bucket = "ORPHAN"
                        else:
                            bucket = "STOLEN"
                            thief = preds_of_q[0]
                            rec["thief_gt"] = pred_to_gt.get(thief, -1)
                            rec["thief_dist"] = round(dist(zyx(ppos[thief]), zyx(ppos[q])), 2)
                            rec["thief_outdeg"] = len(pred_g.successors(thief))
                            # an early split: the thief is itself a track start next to the parent
                            rec["thief_is_start"] = int(not pred_g.predecessors(thief))
                            _a = 0; _cur = thief
                            while pred_g.predecessors(_cur) and _a < 100:
                                _cur = pred_g.predecessors(_cur)[0]; _a += 1
                            rec["thief_age"] = _a
                            rec["thief_start_to_parent_track"] = round(dist(zyx(ppos[_cur]), zyx(ppos[pid])), 2)
                            rec["thief_to_parent"] = round(dist(zyx(ppos[thief]), zyx(ppos[pid])), 2)
                            gp = Pp[0] if Pp else None
                            rec["grandparent_outdeg"] = len(pred_g.successors(gp)) if gp is not None else -1
                        # replay the safe-div gates on the predicted geometry
                        ex = [s for s in succ]
                        if len(ex) == 1 and dd[1 - i]:
                            exid = ex[0]
                            child_dist = dist(zyx(ppos[pid]), zyx(ppos[exid]))
                            parent_dist = dist(zyx(ppos[pid]), zyx(ppos[q]))
                            sister = dist(zyx(ppos[exid]), zyx(ppos[q]))
                            rec.update(pred_child_dist=round(child_dist, 2), pred_parent_dist=round(parent_dist, 2),
                                       pred_sister=round(sister, 2))
                            gates = []
                            if child_dist > G_EXISTING_CHILD_MAX: gates.append("existing_child")
                            if parent_dist > G_PARENT_MAX: gates.append("parent_max")
                            if sister > G_SISTER_MAX: gates.append("sister_max")
                            # mutual NN: is q the nearest orphan (no predecessor) to the existing child at t+1?
                            t1 = ppos[q][0]
                            orphans = [n for n, pos in ppos.items() if pos[0] == t1 and not pred_g.predecessors(n)]
                            if orphans:
                                dO = [dist(zyx(ppos[exid]), zyx(ppos[n])) for n in orphans]
                                nn = orphans[int(np.argmin(dO))]
                                rec["nn_orphan_is_q"] = int(nn == q)
                                if bucket == "ORPHAN" and nn != q: gates.append("mutual_nn")
                            # divergence at t+2
                            s1 = pred_g.successors(exid); s2 = pred_g.successors(q)
                            if len(s1) == 1 and len(s2) == 1:
                                gd = dist(zyx(ppos[s1[0]]), zyx(ppos[s2[0]]))
                                rec["pred_grandchild_dist"] = round(gd, 2)
                                if gd - sister < G_DIVERGE_UM: gates.append("divergence")
                            else:
                                gates.append("divergence_nosucc")
                            denom = max((child_dist + parent_dist) / 2, 1e-6)
                            if abs(child_dist - parent_dist) / denom > G_SYM_TAU: gates.append("symmetry")
                            rec["gates_failed"] = "|".join(gates) if gates else "none"
            rec["bucket"] = bucket
            rows_div.append(rec)

    out = Path(args.out)
    pd.DataFrame(rows_div).to_csv(out, index=False)
    summ = summarise(rows_film)
    print(f"films {len(rows_film)}  official: score={summ.get('score', float('nan')):.4f} "
          f"adjJ={summ.get('adj_edge_jaccard', float('nan')):.4f} divJ={summ.get('division_jaccard', float('nan')):.4f}")
    tp = sum(r.get("division_tp", 0) for r in rows_film); fp = sum(r.get("division_fp", 0) for r in rows_film); fn = sum(r.get("division_fn", 0) for r in rows_film)
    print(f"division TP {tp} FP {fp} FN {fn}  (recall {tp/max(tp+fn,1):.2f}, precision {tp/max(tp+fp,1):.2f})")
    df = pd.DataFrame(rows_div)
    print("buckets:", dict(Counter(df.bucket)))
    for emb in sorted(set(s.split("_")[0] for s in stems)):
        d = df[df.dataset.str.startswith(emb)]
        print(f"  {emb}: {dict(Counter(d.bucket))}")
    if "gates_failed" in df:
        print("gates failed (ORPHAN):", dict(Counter(df[df.bucket == "ORPHAN"].gates_failed.fillna("?"))))
        print("gates failed (STOLEN):", dict(Counter(df[df.bucket == "STOLEN"].gates_failed.fillna("?"))))
    pd.DataFrame(rows_film).to_csv(out.with_name(out.stem + "_films.csv"), index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
