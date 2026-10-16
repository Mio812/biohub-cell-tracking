#!/usr/bin/env python
"""D100: measure the fork veto the way it is DEPLOYED, not the way the bed could see it.

`d80_fork_veto.veto` skips a fork whose parent has no score. On the bed only annotated nodes (plus a 3 %
sample of unmatched ones) carry an out-of-fold score, so every sweep so far (D80, D88, D93) under-applied
the veto: forks at unmatched parents were left alone. The shipped cell scores EVERY fork parent and its
children. That gap is exactly where the one cost channel the bed cannot see lives — a fork at an unmatched
parent can still be a division TP when the parent's predecessor matches the GT divider, so vetoing it can
cost a division, while it can never cost an edge TP.

This script closes the gap: it extracts crops for every fork parent and every fork child in the 87 bed
films, scores them with the widez out-of-fold ensembles (the fold that held that film out), and re-runs
M + veto at several theta_v with the full score map. The result is the honest bed value of v5 (theta_v 0.1)
against v6 (theta_v 0.4).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import open_volume, read_frame  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from d73_node_rescue import bad_transitions  # noqa: E402
from d79_mitosis_apply import add_forks  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

RZ, RXY = 6, 20                      # the widez field that v5/v6 ship (13 z-slices, config.json crop [3,13,41,41])
SHAPE = (3, 2 * RZ + 1, 2 * RXY + 1, 2 * RXY + 1)
M_THETA = 0.70


def fork_nodes(ds, sub_path):
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds)
    n = len(tzyx); outdeg = np.bincount(e[:, 0], minlength=n)
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    parents = [int(p) for p in np.flatnonzero(outdeg >= 2)]
    kids = sorted({k for p in parents for k in succ[p]})
    return tzyx, e, sorted(set(parents) | set(kids))


def extract(args):
    ds, sub_path = args
    tzyx, e, nodes = fork_nodes(ds, sub_path)
    import zarr
    a = dict(zarr.open_group(str(ROOT / f"data/train/{ds}.zarr"), mode="r").attrs)
    q = a.get("image_statistics", {}).get("quantiles", {})
    q_lo, q_hi = float(q.get("0.001", 0.0)), float(q.get("0.999", 1.0))
    arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T, Z, Y, X = arr.shape
    vol = np.stack([read_frame(arr, t) for t in range(T)], axis=0)
    out = np.empty((len(nodes), *SHAPE), dtype=np.int16)
    for k, i in enumerate(nodes):
        t = int(tzyx[i, 0]); z, y, x = (int(round(v)) for v in tzyx[i, 1:])
        for j, dt in enumerate((-1, 0, 1)):
            tt = min(max(t + dt, 0), T - 1)
            z0, z1 = z - RZ, z + RZ + 1; y0, y1 = y - RXY, y + RXY + 1; x0, x1 = x - RXY, x + RXY + 1
            s = vol[tt, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
            pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
            out[k, j] = np.pad(s, pad, mode="edge") if any(p != (0, 0) for p in pad) else s
    del vol
    return ds, np.array(nodes, dtype=np.int64), out, (q_lo, q_hi)


def models_for(ds, device):
    import torch
    from d79_mitosis_train import MitosisNet
    d = ROOT / "work/d79wz"
    if ds.startswith("44b6"):
        paths = [d / f"ens/x6bba_s{s}.pt" for s in range(3)]
    else:
        fold = next(k for k in range(5) if ds in (ROOT / f"work/d79/mitosis_fold{k}.films").read_text().split(","))
        paths = [d / f"ens/fold{fold}_s{s}.pt" for s in range(3)]
    ms = []
    for p in paths:
        m = MitosisNet(in_ch=3).to(device); m.load_state_dict(torch.load(p, map_location=device)); m.eval(); ms.append(m)
    return ms


def apply_one(args):
    ds, sub_path, full_scores, cand_scores, thetas_v = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
    bad = bad_transitions(ds); t_all = tzyx[:, 0].astype(int)
    out = {}
    r = score(tzyx, e, gt); r["dataset"] = ds; r["vetoed"] = 0; out["base"] = r
    e_m, _, _ = add_forks(tzyx, e, cand_scores, M_THETA, "orphan")
    r = score(tzyx, e_m, gt); r["dataset"] = ds; r["vetoed"] = 0; out["M"] = r
    for tv in thetas_v:
        for tag, sc in (("bed", cand_scores), ("full", full_scores), ("full_af", {k: v for k, v in full_scores.items() if int(t_all[k]) not in bad})):
            e_v, removed = veto(tzyx, e_m, sc, tv, 0.5, "short")
            r = score(tzyx, e_v, gt); r["dataset"] = ds; r["vetoed"] = removed; out[f"{tag}@{tv}"] = r
    return ds, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/c_local/submission_EJ87.csv"))
    ap.add_argument("--thetas-v", default="0.1,0.2,0.3,0.4")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    films = sorted(pd.read_csv(args.submission, usecols=["dataset"]).dataset.unique())
    thetas_v = [float(x) for x in args.thetas_v.split(",")]

    cache = ROOT / "work/d100_fork_scores.parquet"
    if cache.exists():
        fs = pd.read_parquet(cache)
    else:
        rows = []
        with Pool(args.workers) as pool:
            for ds, nodes, crops, (q_lo, q_hi) in pool.imap_unordered(extract, [(f, args.submission) for f in films]):
                ms = models_for(ds, device)
                x = np.clip((crops.astype(np.float32) - q_lo) / (q_hi - q_lo + 1e-6), 0.0, 3.0)
                acc = np.zeros(len(x), dtype=np.float64)
                with torch.no_grad():
                    for m in ms:
                        preds = []
                        for i in range(0, len(x), 256):
                            preds.append(torch.sigmoid(m(torch.from_numpy(x[i:i + 256]).to(device))).cpu().numpy())
                        acc += np.concatenate(preds)
                for nid, p in zip(nodes, acc / len(ms)): rows.append((ds, int(nid), float(p)))
                print(f"  {ds}: {len(nodes)} fork nodes scored", flush=True)
        fs = pd.DataFrame(rows, columns=["dataset", "node", "p"]); fs.to_parquet(cache, index=False)
    print(f"fork nodes scored out-of-fold: {len(fs):,} over {fs.dataset.nunique()} films", flush=True)

    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    jobs = [(ds, args.submission, {**cmap.get(ds, {}), **fmap.get(ds, {})}, cmap.get(ds, {}), thetas_v) for ds in films]
    with Pool(8) as pool: res = dict(pool.map(apply_one, jobs))
    base = {e: summarise([res[d]["base"] for d in films if e == "all" or d.startswith(e)]) for e in ("all", "44b6", "6bba")}
    keys = ["M"] + [f"{tag}@{tv}" for tv in thetas_v for tag in ("bed", "full", "full_af")]
    print(f"\n{len(films)} films, base {base['all']['score']:.5f}")
    for k in keys:
        line = f"  {k:12s}"
        for e in ("all", "44b6", "6bba"):
            sel = [d for d in films if e == "all" or d.startswith(e)]
            s = summarise([res[d][k] for d in sel]); line += f" {e} {s['score'] - base[e]['score']:+.5f}"
        s = summarise([res[d][k] for d in films]); v = sum(res[d][k]["vetoed"] for d in films)
        line += (f" | vetoed {v:5d}  div TP {s['division_tp'] - base['all']['division_tp']:+d} "
                 f"FP {s['division_fp'] - base['all']['division_fp']:+d}")
        print(line)
    pd.DataFrame([{"policy": k, **res[d][k]} for d in films for k in ["base"] + keys]).to_csv(ROOT / "work/d100_apply.csv", index=False)


if __name__ == "__main__":
    main()
