#!/usr/bin/env python
"""D134: E's marginal on the 199 films at a given setting. Usage: d134_e_199.py THETA THETA_V KID(0.5|0.7|off)
No-E : 87 films work/k953_noE/submission_J87.csv (OOF scores) + 112 films work/k953_nd112/submission_J112.csv (all-data scores)
E    : 87 films work/k953_local/submission_EJ87.csv (OOF, mscores_EJ) + 112 films work/k953_nd112_E/submission_EJ112.csv (all-data)
"""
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
from d130_full199 import score_all_data  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402
TH, TV = float(sys.argv[1]), float(sys.argv[2]); KID = None if sys.argv[3] == "off" else float(sys.argv[3])
G = {"noE": (ROOT / "work/k953_noE/submission_J87.csv", ROOT / "work/k953_nd112/submission_J112.csv"),
     "E": (ROOT / "work/k953_local/submission_EJ87.csv", ROOT / "work/k953_nd112_E/submission_EJ112.csv")}

def one(a):
    ds, path, sc = a; tz, e = film_graph(pd.read_csv(path), ds)
    e1, _, _ = add_forks(tz, e, sc, TH, "orphan"); e2, _ = veto(tz, e1, sc, TV, KID, "short")
    r = score(tz, e2, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds; return r

if __name__ == "__main__":
    cache = ROOT / "work/k953_nd112_E/mscores_EJ_alldata.parquet"
    if not cache.exists(): score_all_data(G["E"][1]).to_parquet(cache, index=False)
    sc = {"noE": pd.concat([pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet"), pd.read_parquet(ROOT / "work/k953_nd112/mscores_J_alldata.parquet")]),
          "E": pd.concat([pd.read_parquet(ROOT / "work/k953_local/mscores_EJ.parquet"), pd.read_parquet(cache)])}
    res = {}
    for k, (p87, p112) in G.items():
        smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in sc[k].groupby("dataset")}
        f87 = sorted(pd.read_csv(p87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(p112, usecols=["dataset"]).dataset.unique())
        with Pool(8) as p: res[k] = {r["dataset"]: r for r in p.map(one, [(d, p87, smap.get(d, {})) for d in f87] + [(d, p112, smap.get(d, {})) for d in f112])}
    films = sorted(res["noE"]); grp = {"all199": films, "44b6": [f for f in films if f.startswith("44b6")], "6bba": [f for f in films if f.startswith("6bba")]}
    d = {g: summarise([res["E"][f] for f in sel])["score"] - summarise([res["noE"][f] for f in sel])["score"] for g, sel in grp.items()}
    ok = d["44b6"] >= 0 and d["6bba"] >= 0 and d["all199"] >= 0.0003
    print(f"E marginal at θ {TH} / θ_v {TV} / kid {sys.argv[3]}: all199 {d['all199']:+.5f} | 44b6 {d['44b6']:+.5f} | 6bba {d['6bba']:+.5f} -> {'RE-ADMIT E' if ok else 'E stays out'}")
