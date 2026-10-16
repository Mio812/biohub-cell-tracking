#!/usr/bin/env python
"""D135: where do the dl9 ticket's errors sit, over all 199 GT films? (diagnostic only)

For the dl9 stack graph (base -> J2 -> M 0.70 -> veto 0.4) on the 87 division films (OOF scores) and the 112 no-division
films (deployed all-data scores): every GT edge is TP or FN, every charged predicted edge is TP or FP. Aggregated by
  - transition index t (first / last transitions of a film vs the middle)
  - distance of the edge's source to the nearest volume face (um): cells entering / leaving the field of view
  - per film: the worst films and what their errors look like
Rates are per GT edge (FN rate) and per charged predicted edge (FP rate).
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
from biohub.data import SCALE, SCALE_ARR, open_volume, read_gt  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
import tracksdata as td  # noqa: E402
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs  # noqa: E402

J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"


def one(args):
    ds, path, sc = args
    tz, e = film_graph(pd.read_csv(path), ds)
    e, _, _ = add_forks(tz, e, sc, 0.70, "orphan"); e, _ = veto(tz, e, sc, 0.4, 0.5, "short")
    geff = ROOT / f"data/train/{ds}.geff"
    ma = _matched_node_attrs(_match_full(to_tracksdata(tz, e), gt_to_tracksdata(geff), SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {g: p for p, g in p2g.items()}
    ids, g, gedges = read_gt(geff); go = {int(i): k for k, i in enumerate(ids)}
    gE = {(go[int(s)], go[int(d)]) for s, d in gedges}; gout = {a for a, _ in gE}; gin = {b for _, b in gE}
    shape = open_volume(ROOT / f"data/train/{ds}.zarr").shape; T = shape[0]; lim = np.array(shape[1:]) * SCALE_ARR
    gpos = g[:, 1:] * SCALE_ARR; pos = tz[:, 1:] * SCALE_ARR
    border = lambda p: float(min(p.min(), (lim - p).min()))
    pe = {(int(s), int(d)) for s, d in e}
    rows = []
    for a, b in gE:                                    # every GT edge: found or missed
        pa, pb = g2p.get(a), g2p.get(b)
        tp = pa is not None and pb is not None and (pa, pb) in pe
        why = "TP" if tp else ("unmatched" if (pa is None or pb is None) else "unlinked")
        rows.append(("gt", ds, int(g[a, 0]), T, border(gpos[a]), why))
    for s, d in pe:                                    # every charged predicted edge that is not TP
        gs, gd = p2g.get(s), p2g.get(d)
        if not ((gs is not None and gs in gout) or (gd is not None and gd in gin)): continue
        if gs is not None and gd is not None and (gs, gd) in gE: continue
        rows.append(("fp", ds, int(tz[s, 0]), T, border(pos[s]), "FP"))
    return rows


def main() -> None:
    s = pd.concat([pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet"), pd.read_parquet(ROOT / "work/k953_nd112/mscores_J_alldata.parquet")])
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in s.groupby("dataset")}
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p:
        res = p.map(one, [(d, J87, smap.get(d, {})) for d in f87] + [(d, J112, smap.get(d, {})) for d in f112])
    df = pd.DataFrame([r for rr in res for r in rr], columns=["kind", "dataset", "t", "T", "border_um", "cls"])
    df.to_parquet(ROOT / "work/d135_errors.parquet", index=False)
    gt = df[df.kind == "gt"]; fp = df[df.kind == "fp"]
    n_tp = int((gt.cls == "TP").sum()); print(f"199 films: GT edges {len(gt):,} (TP {n_tp:,}, FN unmatched {int((gt.cls == 'unmatched').sum()):,}, FN unlinked {int((gt.cls == 'unlinked').sum()):,}); charged FP {len(fp):,}")

    def table(key, bins, labels, name):
        gb = pd.cut(gt[key], bins=bins, labels=labels, right=False); fb = pd.cut(fp[key], bins=bins, labels=labels, right=False)
        print(f"\n  by {name}:")
        for lab in labels:
            G = gt[gb == lab]; F = fp[fb == lab]; tp = int((G.cls == "TP").sum())
            if not len(G): continue
            print(f"    {str(lab):>10s}: GT {len(G):6,}  FN rate {1 - tp / len(G):6.2%} (unmatched {int((G.cls == 'unmatched').sum()):4d}, unlinked {int((G.cls == 'unlinked').sum()):4d})  "
                  f"FP per TP {len(F) / max(tp, 1):6.2%}")
    gt = gt.assign(rel=gt.t - gt["T"]); fp = fp.assign(rel=fp.t - fp["T"])
    table("t", [0, 1, 2, 5, 90, 95, 97, 98, 200], ["t=0", "t=1", "t=2-4", "t=5-89", "t=90-94", "t=95-96", "t=97", "t=98"], "transition index (t -> t+1)")
    table("border_um", [0, 5, 10, 20, 40, 1e9], ["<5um", "5-10", "10-20", "20-40", ">40"], "distance of the source cell to the nearest volume face")
    per = []
    for ds, G in gt.groupby("dataset"):
        tp = int((G.cls == "TP").sum()); nf = int((fp.dataset == ds).sum())
        per.append((ds, len(G), tp, len(G) - tp, nf, tp / (len(G) + nf)))
    per = pd.DataFrame(per, columns=["dataset", "gt", "tp", "fn", "fp", "J"]).sort_values("J")
    print("\n  worst 12 films by edge J (GT edges >= 100):")
    print(per[per.gt >= 100].head(12).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
