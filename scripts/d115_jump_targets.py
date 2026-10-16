#!/usr/bin/env python
"""D115: how hard is it to find the true target of a "truth_free" false edge?

D113: 320 false edges (210 artefact-free) have their correct target present and unclaimed; fixing one is an
FP -> TP conversion (~2.8e-5). D114: retargeting to the free node nearest the consensus-predicted position
barely works (6 of 285 hits) because the true target is a JUMP (median 6.7 um from the source, the stack's
wrong choice 1.9 um). Before building a pairwise appearance model, measure the choice it would face: for each
such edge, how many FREE candidate nodes lie within the true target's distance of the source, and what rank
the true target has by distance. If it is usually the only free node in range, geometry alone suffices; if it
sits among many, only appearance can pick it.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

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
    pred = {int(d): int(s) for s, d in e}
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    rows = []
    for s, d in e:
        s, d = int(s), int(d)
        gs, gd = p2g.get(s), p2g.get(d)
        valid = (gs is not None and gs in gt_out) or (gd is not None and gd in gt_in)
        if not valid or (gs is not None and gd is not None and (gs, gd) in gE): continue
        if gs is None: continue
        tt = [g2p[gb] for gb in gsucc.get(gs, []) if gb in g2p]
        if not tt: continue
        dt = tt[0]
        if dt == d or dt in pred: continue                          # only the "truth_free" class
        t = int(t_all[s])
        free = [i for i in by_t.get(t + 1, []) if i not in pred]
        dist_true = float(np.linalg.norm(pos[dt] - pos[s]))
        dists = np.array([np.linalg.norm(pos[i] - pos[s]) for i in free])
        rank = int((dists < dist_true - 1e-9).sum()) + 1
        n_in = int((dists <= dist_true + 1e-9).sum())
        n8 = int((dists <= 8.0).sum())
        rows.append(dict(dataset=ds, bad=t in bad, dist_true=dist_true, dist_chosen=float(np.linalg.norm(pos[d] - pos[s])),
                         rank_true=rank, free_within_true=n_in, free_within_8=n8))
    return rows


def main() -> None:
    films = sorted(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv", usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = pool.map(one, films)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_parquet(ROOT / "work/d115_jump_targets.parquet", index=False)
    for nm, s in (("artefact-free", df[~df.bad]), ("all", df)):
        print(f"\n{nm}: {len(s)} false edges whose true target is present and free")
        print(f"  distance source -> true target: median {s.dist_true.median():.2f} um (p25 {s.dist_true.quantile(.25):.2f}, p75 {s.dist_true.quantile(.75):.2f});"
              f" source -> the stack's choice: median {s.dist_chosen.median():.2f} um")
        print(f"  true target is the NEAREST free node to the source: {int((s.rank_true == 1).sum())} ({(s.rank_true == 1).mean():.0%});"
              f" rank <= 2: {(s.rank_true <= 2).mean():.0%}; rank <= 3: {(s.rank_true <= 3).mean():.0%}")
        print(f"  free nodes within 8 um of the source: median {s.free_within_8.median():.0f}; exactly one: {(s.free_within_8 == 1).mean():.0%}")
        near = s[(s.rank_true == 1) & (s.dist_true <= 8)]
        print(f"  geometry-only reachable (true target = nearest free node, within 8 um): {len(near)} -> oracle {len(near) * 2.76e-5:+.4f}")


if __name__ == "__main__":
    main()
