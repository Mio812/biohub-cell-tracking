#!/usr/bin/env python
"""D84: the registered v4 comparison. For each out-of-fold score set (narrow 29x29, wide 41x41, their mean) and each
theta in the grid, M (orphan policy) + the D80 veto (0.1 / 0.5, short branch) on the E+ -> J2 graphs of the 87 GT films,
official metric per embryo. Rule (FINAL_CHECKLIST, registered 02:05 UTC 09-22): the wide field ships only if at one theta
M + veto >= +0.0127 total AND 44b6 >= +0.0050 AND 6bba >= +0.0131."""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score
import d79_mitosis_apply as _ap
from d79_mitosis_apply import add_forks
from d80_fork_veto import veto
from tracking_cellmot.metrics import summarise

import os as _os
THETAS = tuple(float(x) for x in _os.environ.get("D84_THETAS", "0.7,0.75,0.8,0.85,0.9").split(","))
THETA_V = float(_os.environ.get("D84_THETA_V", 0.1))
R_UM = float(_os.environ.get("D84_R", 12.0))
S_MIN = float(_os.environ.get("D84_SMIN", 4.0))
S_MAX = float(_os.environ.get("D84_SMAX", 16.0))


def one(args):
    sub_path, ds, scores = args
    _ap.R_UM, _ap.S_MIN, _ap.S_MAX = R_UM, S_MIN, S_MAX
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; out["base"] = r
    for th in THETAS:
        e_m, added, _ = add_forks(tzyx, e, scores, th, "orphan")
        r = score(tzyx, e_m, gt); r["dataset"] = ds; out[f"M@{th}"] = r
        e_v, removed = veto(tzyx, e_m, scores, THETA_V, 0.5, "short")
        r = score(tzyx, e_v, gt); r["dataset"] = ds; out[f"MV@{th}"] = r
    return ds, out


def main():
    import os
    names = os.environ.get("D84_SETS", "narrow,wide,mean").split(",")
    allsets = {"narrow": ROOT / "work/d79/rows_scored.parquet", "wide": ROOT / "work/d79w/rows_scored.parquet", "mean": ROOT / "work/d79nw/rows_scored.parquet", "wide5": ROOT / "work/d79w5/rows_scored.parquet", "widez": ROOT / "work/d79wz/rows_scored.parquet"}
    sets = {k: allsets[k] for k in names}
    for name, path in sets.items():
        if not path.exists(): print(f"{name}: missing {path}"); continue
        rows = pd.read_parquet(path); rows = rows[rows.score_ens.notna()]
        jobs = [(str(ROOT / "work/c_local/submission_EJ87.csv"), ds, dict(zip(g.node.astype(int), g.score_ens.astype(float)))) for ds, g in rows.groupby("dataset")]
        with Pool(8) as pool: res = dict(pool.map(one, jobs))
        films = sorted(res)
        print(f"\n== {name}: {len(films)} films")
        for th in THETAS:
            line = f"  theta {th:4.2f}"
            for key in (f"M@{th}", f"MV@{th}"):
                parts = []
                for emb in ("all", "44b6", "6bba"):
                    sel = [d for d in films if emb == "all" or d.startswith(emb)]
                    b = summarise([res[d]["base"] for d in sel]); s = summarise([res[d][key] for d in sel])
                    parts.append(f"{s['score'] - b['score']:+.4f}")
                ball = summarise([res[d]["base"] for d in films]); sall = summarise([res[d][key] for d in films])
                line += f" | {key.split('@')[0]:2s} all {parts[0]} 44b6 {parts[1]} 6bba {parts[2]} (div TP {sall['division_tp'] - ball['division_tp']:+d} FP {sall['division_fp'] - ball['division_fp']:+d})"
            print(line)


if __name__ == "__main__":
    main()
