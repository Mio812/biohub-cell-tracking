#!/usr/bin/env python
"""D76: what the block's 12 public-tuned constants are worth away from the public videos.

score(anatomy-ns) - score(anatomy-detune-ns) on the 87 GT films (official metric, per embryo,
per artefact load), with the per-film spread -> standard error on 58 / 141 videos and the
probability that the sign flips. The public reads gave the constants +0.002 on the 58 public
videos (nosweep 0.946 vs detune-ns 0.944)."""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def one(args):
    sub_path, ds = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds)
    r = score(tzyx, e, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds; r["n_nodes"] = len(tzyx); r["n_edges"] = len(e)
    r["score"] = summarise([r])["score"]; return r


def main() -> None:
    tuned = pd.read_csv(ROOT / "work/d70_hoct_policies.csv"); tuned = tuned[tuned.policy == "base"].set_index("dataset")
    det_path = ROOT / "work/anatomy_detune_out/submission.csv"
    stems = sorted(pd.read_csv(det_path, usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool:
        rows = pool.map(one, [(str(det_path), ds) for ds in stems])
    det = pd.DataFrame(rows).set_index("dataset"); det.to_csv(ROOT / "work/d76_detune_films.csv")
    common = [d for d in stems if d in tuned.index]
    T, D = tuned.loc[common], det.loc[common]
    print(f"{len(common)} films; tuned nodes {int(T.num_pred_nodes.sum()):,} vs de-tuned {int(D.num_pred_nodes.sum()):,}")
    bad = {ds: len(bad_transitions(ds)) for ds in common}
    for name, sel in (("all", common), ("44b6", [d for d in common if d.startswith("44b6")]), ("6bba", [d for d in common if d.startswith("6bba")]),
                      ("artefact-light (< 5 bad transitions)", [d for d in common if bad[d] < 5]), ("artefact-heavy (>= 5)", [d for d in common if bad[d] >= 5])):
        if not sel: continue
        st, sd = summarise(T.loc[sel].to_dict("records")), summarise(D.loc[sel].to_dict("records"))
        per = (T.loc[sel].score - D.loc[sel].score).to_numpy(); s = per.std(ddof=1) if len(per) > 1 else float("nan")
        print(f"{name:38s} n={len(sel):2d}  tuned {st['score']:.5f}  de-tuned {sd['score']:.5f}  knobs = {st['score']-sd['score']:+.5f} "
              f"(adjJ {st['adj_edge_jaccard']-sd['adj_edge_jaccard']:+.5f}, divJ {st['division_jaccard']-sd['division_jaccard']:+.4f}); "
              f"per-film mean {per.mean():+.5f} sd {s:.4f}; films +/-: {int((per > 0).sum())}/{int((per < 0).sum())}")
    per = (T.score - D.score).to_numpy(); s = per.std(ddof=1)
    for n in (58, 141):
        print(f"  a +0.002 public difference of this kind on {n} videos: SE {s/np.sqrt(n):.5f}, P(private sign flips | true = +0.002) = {norm.cdf(-0.002/(s/np.sqrt(n))):.3f}")


if __name__ == "__main__":
    main()
