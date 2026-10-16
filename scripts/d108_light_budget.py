#!/usr/bin/env python
"""D108: the error budget on the regime the hidden set is actually in.

D107 showed the bed's artefact-light films (< 5 % frozen/jump frames, 29 of 87) score 0.9577 on average -
almost exactly the hidden public read (0.959) - while the artefact-heavy ones sit near 0.89. Every earlier
budget was computed on the whole bed, i.e. dominated by films unlike the target. This recomputes it on the
light films with the shipped v6 graph (E+ -> J2 -> M theta 0.70 -> deployed veto 0.4) and prices each
term's headroom: what would each kind of perfect repair be worth on THIS regime.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def one(args):
    ds, cand, full = args
    sub = pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"); tzyx, e = film_graph(sub, ds)
    e_m, _, _ = add_forks(tzyx, e, cand, 0.70, "orphan")
    e_v, _ = veto(tzyx, e_m, full, 0.4, 0.5, "short")
    r = score(tzyx, e_v, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds
    return r


def main() -> None:
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"]
    films = sorted(split.index)
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    with Pool(8) as pool:
        rows = pool.map(one, [(ds, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}) for ds in films])
    df = pd.DataFrame(rows).set_index("dataset"); df["bad"] = split
    for nm, sel in (("artefact-light (hidden-like)", df[df.bad < 0.05]), ("whole bed", df)):
        rs = sel.reset_index().to_dict("records"); s = summarise(rs)
        tp, fp, fn = int(sel.edge_tp.sum()), int(sel.edge_fp.sum()), int(sel.edge_fn.sum())
        dtp, dfp, dfn = s["division_tp"], s["division_fp"], s["division_fn"]
        J = tp / (tp + fp + fn); mult = s["adj_edge_jaccard"] / max(s["edge_jaccard"], 1e-9)
        print(f"\n== {nm}: {len(sel)} films")
        print(f"  score {s['score']:.4f} = adjJ {s['adj_edge_jaccard']:.4f} + 0.1 x divJ {s['division_jaccard']:.4f}")
        print(f"  edges TP {tp:,} / FP {fp:,} / FN {fn:,}  (FP {fp / (tp + fp):.2%} of predicted, FN {fn / (tp + fn):.2%} of GT);"
              f" node-count multiplier {mult:.4f}")
        print(f"  divisions TP {dtp} / FP {dfp} / FN {dfn}")
        D = tp + fp + fn
        print("  headroom (perfect repair of one kind, everything else fixed):")
        print(f"    all edge FP removed       : {(tp / (tp + fn) - J) * mult:+.4f}")
        print(f"    all edge FN recovered     : {((tp + fn) / (tp + fn + fp) - J) * mult:+.4f}")
        print(f"    all division FP removed   : {0.1 * (dtp / (dtp + dfn) - s['division_jaccard']):+.4f}")
        print(f"    all division FN recovered : {0.1 * ((dtp + dfn) / (dtp + dfn + dfp) - s['division_jaccard']):+.4f}")
        print(f"    one edge FP removed       : {tp / (D * (D - 1)) * mult:+.2e};  one division TP added: "
              f"{0.1 * ((dtp + 1) / (dtp + 1 + dfp + dfn - 1) - s['division_jaccard']):+.2e}")


if __name__ == "__main__":
    main()
