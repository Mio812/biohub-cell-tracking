#!/usr/bin/env python
"""D130: the dl9 stack on ALL 199 GT training films -- the 87 division films (D121, out-of-fold M scores) plus the 112
no-division films (anatomy of the dl9 base, J2 run locally, M scored with the DEPLOYED all-data ensemble, which never
trained on them). Then the registered θ × θ_v sweep scored pooled over all 199 films.

Rule (docs/FINAL_CHECKLIST.md, D130, registered before any number): a setting replaces (0.70, 0.4) only if the 199-film
score is >= +0.0015 above it AND neither embryo's 199-film score is lower AND division TP on the 87 films falls by <= 1.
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
from d118_k953_bed import crops_for, nodes_to_score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

J87 = ROOT / "work/k953_noE/submission_J87.csv"; J112 = ROOT / "work/k953_nd112/submission_J112.csv"
THETAS = (0.70, 0.75, 0.80, 0.85, 0.90)
THETA_V = (0.4, 0.5, 0.6, 0.7)


def score_all_data(path):
    import torch
    from d79_mitosis_train import MitosisNet
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms = []
    for s in range(3):
        m = MitosisNet(in_ch=3).to(dev); m.load_state_dict(torch.load(ROOT / f"work/mitosis_v3wz/mitosis_all_s{s}.pt", map_location=dev)); m.eval(); ms.append(m)
    sub = pd.read_csv(path); rows = []
    for n_done, ds in enumerate(sorted(sub.dataset.unique()), 1):
        tzyx, e = film_graph(sub, ds); nodes = nodes_to_score(tzyx, e)
        if not nodes: continue
        x = crops_for(ds, tzyx, nodes); acc = np.zeros(len(x))
        with torch.no_grad():
            for m in ms:
                acc += np.concatenate([torch.sigmoid(m(torch.from_numpy(x[i:i + 256]).to(dev))).cpu().numpy() for i in range(0, len(x), 256)])
        rows += [(ds, int(i), float(p)) for i, p in zip(nodes, acc / len(ms))]
        if n_done % 20 == 0: print(f"    scored {n_done} films", flush=True)
    return pd.DataFrame(rows, columns=["dataset", "node", "p"])


def one(args):
    ds, path, sc = args
    tz, e = film_graph(pd.read_csv(path), ds); gt = ROOT / f"data/train/{ds}.geff"; out = {}
    r = score(tz, e, gt); r["dataset"] = ds; out["J_only"] = r
    for th in THETAS:
        e_m, _, _ = add_forks(tz, e, sc, th, "orphan")
        for tv in THETA_V:
            if tv > th: continue
            e_v, _ = veto(tz, e_m, sc, tv, 0.5, "short"); r = score(tz, e_v, gt); r["dataset"] = ds; out[(th, tv)] = r
    return ds, out


def main() -> None:
    cache = ROOT / "work/k953_nd112/mscores_J_alldata.parquet"
    if cache.exists(): s112 = pd.read_parquet(cache)
    else:
        print("  scoring M/veto nodes on the 112 no-division films with the deployed all-data ensemble ...", flush=True)
        s112 = score_all_data(J112); s112.to_parquet(cache, index=False)
    s87 = pd.read_parquet(ROOT / "work/k953_noE/mscores_J.parquet")
    smap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in pd.concat([s87, s112]).groupby("dataset")}
    f87 = sorted(pd.read_csv(J87, usecols=["dataset"]).dataset.unique()); f112 = sorted(pd.read_csv(J112, usecols=["dataset"]).dataset.unique())
    assert not set(f87) & set(f112) and len(f87) == 87 and len(f112) == 112, (len(f87), len(f112))
    jobs = [(ds, J87, smap.get(ds, {})) for ds in f87] + [(ds, J112, smap.get(ds, {})) for ds in f112]
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    films = f87 + f112
    pd.DataFrame([{"setting": str(k), **v} for d in films for k, v in res[d].items()]).to_csv(ROOT / "work/d130_full199.csv", index=False)
    grp = {"all199": films, "44b6": [f for f in films if f.startswith("44b6")], "6bba": [f for f in films if f.startswith("6bba")]}
    agg = lambda k, sel: summarise([res[f][k] for f in sel])
    ref = (0.70, 0.4)
    R = {g: agg(ref, sel) for g, sel in grp.items()}; nd = agg(ref, f112); jo = agg("J_only", f112)
    print(f"\nno-division films (112): division FP with J only (the base's own forks) {jo['division_fp']}; after M 0.70 + veto 0.4: {nd['division_fp']}")
    print(f"reference (0.70, 0.4): all199 {R['all199']['score']:.5f} | 44b6 {R['44b6']['score']:.5f} | 6bba {R['6bba']['score']:.5f} | "
          f"div 199: {R['all199']['division_tp']}/{R['all199']['division_fp']}/{R['all199']['division_fn']}")
    print("\n  θ     θ_v   all199      44b6       6bba     | div TP87 | div FP87 FP112 | PASS")
    best = None
    for k in [k for k in res[films[0]] if k != "J_only"]:
        a = {g: agg(k, sel) for g, sel in grp.items()}; d87 = agg(k, f87); d112 = agg(k, f112)
        dd = {g: a[g]["score"] - R[g]["score"] for g in grp}
        ok = dd["all199"] >= 0.0015 and dd["44b6"] >= 0 and dd["6bba"] >= 0 and d87["division_tp"] >= agg(ref, f87)["division_tp"] - 1
        print(f"  {k[0]:.2f}  {k[1]:.1f}  {dd['all199']:+.5f}  {dd['44b6']:+.5f}  {dd['6bba']:+.5f} |   {d87['division_tp']:3d}    |  {d87['division_fp']:3d}    {d112['division_fp']:3d}   | {'PASS' if ok else ''}")
        if ok and (best is None or dd["all199"] > best[1]): best = (k, dd["all199"])
    print("\nREGISTERED D130 RULE: " + (f"PASS -> best {best[0]} (+{best[1]:.5f} on 199 films)" if best else "FAIL -> thresholds stay 0.70 / 0.4"))


if __name__ == "__main__":
    main()
