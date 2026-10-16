#!/usr/bin/env python
"""D124: M add threshold x veto threshold on the NEW base (K953 J2 graph), out-of-fold widez scores; count-level bar."""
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

J87 = ROOT / "work/k953_noE/submission_J87.csv"
THETAS = (0.60, 0.65, 0.70, 0.75, 0.80)
THETA_V = (0.3, 0.4, 0.5, 0.6)


def one(args):
    ds, sc = args
    tzyx, e = film_graph(pd.read_csv(J87), ds); gt = ROOT / f"data/train/{ds}.geff"; out = {}
    for th in THETAS:
        e_m, _, _ = add_forks(tzyx, e, sc, th, "orphan")
        for tv in THETA_V:
            e_v, _ = veto(tzyx, e_m, sc, tv, 0.5, "short")
            r = score(tzyx, e_v, gt); r["dataset"] = ds; out[(th, tv)] = r
    return ds, out


def main() -> None:
    sc = pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet")
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in sc.groupby("dataset")}
    films = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique())
    with Pool(8) as pool: res = dict(pool.map(one, [(ds, smap.get(ds, {})) for ds in films]))
    emb = {e: [f for f in films if f.startswith(e)] for e in ("44b6", "6bba")}
    ref = (0.70, 0.4); R = {k: summarise([res[f][k] for f in films]) for k in res[films[0]]}
    E = {e: {k: summarise([res[f][k] for f in sel]) for k in R} for e, sel in emb.items()}
    rows = []
    for k, s in R.items():
        dtp = s["division_tp"] - R[ref]["division_tp"]; dfp = s["division_fp"] - R[ref]["division_fp"]
        val = dtp * 0.0004 - dfp * 0.0002
        tp_ok = all(E[e][k]["division_tp"] >= E[e][ref]["division_tp"] for e in emb)
        ok = val >= 0.002 and tp_ok and s["score"] >= R[ref]["score"]
        rows.append((k, s["score"] - R[ref]["score"], s["division_tp"], s["division_fp"], s["division_fn"], val,
                     E["44b6"][k]["division_tp"], E["6bba"][k]["division_tp"], ok))
    df = pd.DataFrame(rows, columns=["theta/theta_v", "bed_total_vs_ref", "div_tp", "div_fp", "div_fn", "count_value", "tp_44b6", "tp_6bba", "PASS"])
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.5f}"))
    print(f"\nreference (0.70, 0.4): bed {R[ref]['score']:.5f}, div {R[ref]['division_tp']}/{R[ref]['division_fp']}/{R[ref]['division_fn']}")
    print("REGISTERED BAR:", "PASS: " + ", ".join(str(r[0]) for r in rows if r[-1]) if any(r[-1] for r in rows) else "FAIL -- thresholds stay 0.70 / 0.4")
    df.to_csv(ROOT / "work/d124_thresholds.csv", index=False)


if __name__ == "__main__":
    main()
