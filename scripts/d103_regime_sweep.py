#!/usr/bin/env python
"""D103: choose M's theta and the veto's theta_v on the regime the hidden set is actually in.

The bed is ~13 % artefact frames and 36 of its 87 films are artefact-heavy; the hidden set is under 2 %.
Every aggregate reading we have taken — including theta 0.70 and theta_v 0.4 — is therefore dominated by
films unlike the target. This sweep re-runs the choice with the DEPLOYED veto (D100's full score map:
every fork parent scored out-of-fold, not just the annotated ones) and reports all / artefact-light /
mid / heavy, per embryo on the light subset.

Registered bar (FINAL_CHECKLIST, before the numbers): ship only if a setting beats (0.70, 0.4) by
>= +0.002 on the artefact-light subset AND is not worse by more than 0.001 on the full bed AND is not
below it on either embryo's artefact-light films.
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

THETAS = (0.60, 0.65, 0.70, 0.75)
THETA_V = (0.1, 0.2, 0.3, 0.4, 0.5)


def one(args):
    ds, sub_path, cand, full = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; out["base"] = r
    for th in THETAS:
        e_m, _, _ = add_forks(tzyx, e, cand, th, "orphan")
        for tv in THETA_V:
            e_v, _ = veto(tzyx, e_m, full, tv, 0.5, "short")
            r = score(tzyx, e_v, gt); r["dataset"] = ds; out[f"{th}/{tv}"] = r
    return ds, out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); args = ap.parse_args()
    sub_path = str(ROOT / "work/c_local/submission_EJ87.csv")
    films = sorted(pd.read_csv(sub_path, usecols=["dataset"]).dataset.unique())
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    jobs = [(ds, sub_path, cmap.get(ds, {}), {**cmap.get(ds, {}), **fmap.get(ds, {})}) for ds in films]
    with Pool(args.workers) as pool: res = dict(pool.map(one, jobs))

    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"].to_dict()
    light = [f for f in films if split[f] < 0.05]
    mid = [f for f in films if 0.05 <= split[f] < 0.15]
    heavy = [f for f in films if split[f] >= 0.15]
    groups = [("all", films), ("light", light), ("mid", mid), ("heavy", heavy),
              ("light44b6", [f for f in light if f.startswith("44b6")]), ("light6bba", [f for f in light if f.startswith("6bba")])]
    base = {n: summarise([res[d]["base"] for d in sel]) for n, sel in groups}
    print(f"films: all {len(films)}, light {len(light)}, mid {len(mid)}, heavy {len(heavy)} "
          f"(light 44b6 {len(groups[4][1])}, light 6bba {len(groups[5][1])})")
    rows = []
    for th in THETAS:
        for tv in THETA_V:
            k = f"{th}/{tv}"
            d = {n: summarise([res[f][k] for f in sel])["score"] - base[n]["score"] for n, sel in groups if sel}
            d["setting"] = k; rows.append(d)
            print(f"  θ {th:4.2f} θ_v {tv:3.1f} | all {d['all']:+.5f} | light {d['light']:+.5f} | mid {d['mid']:+.5f} | heavy {d['heavy']:+.5f}"
                  f" | light 44b6 {d.get('light44b6', float('nan')):+.5f} 6bba {d.get('light6bba', float('nan')):+.5f}")
    df = pd.DataFrame(rows).set_index("setting"); df.to_csv(ROOT / "work/d103_regime.csv")
    cur = df.loc["0.7/0.4"]
    best = df.light.idxmax()
    b = df.loc[best]
    print(f"\ncurrent (0.70/0.4): light {cur.light:+.5f}, all {cur.all:+.5f}")
    print(f"best on light      : {best}  light {b.light:+.5f} ({b.light - cur.light:+.5f} vs current), all {b['all']:+.5f} ({b['all'] - cur['all']:+.5f})"
          f", light 44b6 {b.get('light44b6', float('nan')):+.5f} (cur {cur.get('light44b6', float('nan')):+.5f})"
          f", light 6bba {b.get('light6bba', float('nan')):+.5f} (cur {cur.get('light6bba', float('nan')):+.5f})")
    ok = ((b.light - cur.light) >= 0.002 and (b["all"] - cur["all"]) >= -0.001
          and b.get("light44b6", -9) >= cur.get("light44b6", 9) and b.get("light6bba", -9) >= cur.get("light6bba", 9))
    print(f"registered bar (light >= +0.002, all >= -0.001, neither light embryo below): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
