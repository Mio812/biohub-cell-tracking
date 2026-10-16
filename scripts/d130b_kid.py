#!/usr/bin/env python
"""D130b: θ_kid ∈ {0.5, 0.7, off} at the D130-selected (θ, θ_v), pooled over the 199 films. Usage: d130b_kid.py THETA THETA_V"""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402
J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"
TH, TV = float(sys.argv[1]), float(sys.argv[2]); KIDS = {"0.5": 0.5, "0.7": 0.7, "off": None}

def one(a):
    ds, path, sc = a; tz, e = film_graph(pd.read_csv(path), ds); gt = ROOT / f"data/train/{ds}.geff"
    e1, _, _ = add_forks(tz, e, sc, TH, "orphan"); out = {}
    for k, kid in KIDS.items():
        e2, _ = veto(tz, e1, sc, TV, kid, "short"); r = score(tz, e2, gt); r["dataset"] = ds; out[k] = r
    return ds, out

if __name__ == "__main__":
    s = pd.concat([pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet"), pd.read_parquet(ROOT / "work/k953_nd112/mscores_J_alldata.parquet")])
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in s.groupby("dataset")}
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    with Pool(8) as p: res = dict(p.map(one, [(d, J87, smap.get(d, {})) for d in f87] + [(d, J112, smap.get(d, {})) for d in f112]))
    films = f87 + f112; grp = {"all199": films, "44b6": [f for f in films if f.startswith("44b6")], "6bba": [f for f in films if f.startswith("6bba")]}
    ref = {g: summarise([res[f]["0.5"] for f in sel])["score"] for g, sel in grp.items()}; tp_ref = summarise([res[f]["0.5"] for f in f87])["division_tp"]
    for k in KIDS:
        a = {g: summarise([res[f][k] for f in sel])["score"] - ref[g] for g, sel in grp.items()}; d87 = summarise([res[f][k] for f in f87]); d112 = summarise([res[f][k] for f in f112])
        ok = k != "0.5" and a["all199"] >= 0.0010 and a["44b6"] >= 0 and a["6bba"] >= 0 and d87["division_tp"] >= tp_ref - 1
        print(f"θ_kid {k:3s}: all199 {a['all199']:+.5f} 44b6 {a['44b6']:+.5f} 6bba {a['6bba']:+.5f} | div TP87 {d87['division_tp']} FP87 {d87['division_fp']} FP112 {d112['division_fp']} {'PASS' if ok else ''}")
