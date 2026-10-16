#!/usr/bin/env python
"""D113: what shape are the stack's mislinks? (decides whether a local re-assignment can fix them)

D91: for 83 % of source-side false edges the correct target exists in the graph, but it is usually claimed,
and the claiming edge is itself false 95 % of the time - the errors are permutations. D110 showed there is no
free orphan to absorb them. A local re-assignment does not need an orphan if the permutation CLOSES locally:

  2-cycle (swap): s -> d and s' -> d' are both false, and the truth is s -> d', s' -> d.
  longer chain  : s -> d false, truth s -> d', d' claimed by s', truth of s' is d'' ... (does not close in 2)

A 2x2 re-solve fixes a 2-cycle exactly (two FP become two TP, two FN become two TP). This counts, on the bed's
E+ -> J2 graph and split by artefact load, how many false edges sit in 2-cycles, in 3-cycles, or in open chains,
and prices the 2-cycle pool as an oracle.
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
from d73_node_rescue import bad_transitions  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402


def one(ds):
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tzyx, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    ids, gtzyx, gedges = read_gt(geff); gorder = {int(i): k for k, i in enumerate(ids)}
    gE = {(gorder[int(s)], gorder[int(d)]) for s, d in gedges}
    gsucc = defaultdict(list)
    for a, b in gE: gsucc[a].append(b)
    gt_out = {a for a, _ in gE}; gt_in = {b for _, b in gE}
    bad = bad_transitions(ds); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    succ = defaultdict(list); pred = {}
    for s, d in e: succ[int(s)].append(int(d)); pred[int(d)] = int(s)

    def truth_target(s):
        g = p2g.get(s)
        if g is None: return None
        for gb in gsucc.get(g, []):
            if gb in g2p: return g2p[gb]
        return None

    rows = []
    for s, d in e:
        s, d = int(s), int(d)
        gs, gd = p2g.get(s), p2g.get(d)
        valid = (gs is not None and gs in gt_out) or (gd is not None and gd in gt_in)
        if not valid: continue
        if gs is not None and gd is not None and (gs, gd) in gE: continue          # TP
        dt = truth_target(s)
        kind = "no_truth"
        if dt is not None and dt != d:
            s2 = pred.get(dt)
            if s2 is None: kind = "truth_free"
            elif s2 == s: kind = "fork_other"
            else:
                d2t = truth_target(s2)
                if d2t == d: kind = "2cycle"
                else:
                    s3 = pred.get(d2t) if d2t is not None else None
                    kind = "3cycle" if (s3 is not None and truth_target(s3) == d) else "open_chain"
        rows.append(dict(dataset=ds, t=int(t_all[s]), bad=int(t_all[s]) in bad, kind=kind,
                         dist_truth=float(np.linalg.norm(pos[dt] - pos[s])) if dt is not None else np.nan))
    return rows


def main() -> None:
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, films)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_parquet(ROOT / "work/d113_cycles.parquet", index=False)
    D = 62805 + 3150 + 3261
    fix2 = (1 + 0.9074) / D                    # one FP -> TP (and its FN closed) is worth (1 + J) / D
    print(f"false edges on the bed: {len(df):,}")
    for nm, s in (("all", df), ("artefact-free", df[~df.bad]), ("artefact", df[df.bad])):
        vc = s.kind.value_counts()
        print(f"\n  {nm} ({len(s):,}): " + ", ".join(f"{k} {v}" for k, v in vc.items()))
        n2 = int(vc.get("2cycle", 0))
        print(f"    2-cycle false edges: {n2} -> oracle if every one were swapped back: {n2 * fix2:+.4f}"
              f"   (3-cycles {int(vc.get('3cycle', 0))}, open chains {int(vc.get('open_chain', 0))})")


if __name__ == "__main__":
    main()
