#!/usr/bin/env python
"""D118: the K953 rebase measured on the 87 GT films, against v6, under the rule registered before the numbers.

Inputs (produced by work/run_k953_bed.sh):
  work/k953_local/submission_base87.csv   the 0.953 base run on the 87 films (anatomy-k953)
  work/k953_local/submission_E87.csv      + our E+ cell (run locally)
  work/k953_local/submission_EJ87.csv     + E+ + J2
The new base changes the node set (re-admission, gap filling, refined coordinates), so the mitosis detector's
scores are recomputed here: every M candidate (single-child node with an orphan at t+1 inside the gate) and every
fork parent and fork child is cropped (3 x 13 x 41 x 41, the widez field) and scored by the widez OUT-OF-FOLD
ensemble for that film's fold (44b6: the 3 models trained on 6bba; 6bba: the fold that held the film out).

Reported against v6 on the same films (old base -> E+ -> J2 -> M 0.70 -> deployed veto 0.4), per embryo and per
artefact regime, for every combination of our layers on the new base.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR, open_volume, read_frame  # noqa: E402
from d49_division_recovery import film_graph, score  # noqa: E402
from d79_mitosis_apply import add_forks, R_UM, S_MIN, S_MAX  # noqa: E402
from d80_fork_veto import veto  # noqa: E402
from d100_full_veto import models_for, RZ, RXY, SHAPE  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

K = ROOT / "work/k953_local"
GRAPHS = {"base": K / "submission_base87.csv", "E": K / "submission_E87.csv", "EJ": K / "submission_EJ87.csv"}


def nodes_to_score(tzyx, e):
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    outdeg = np.bincount(e[:, 0], minlength=n); pred = {int(d): int(s) for s, d in e}
    succ = defaultdict(list)
    for s, d in e: succ[int(s)].append(int(d))
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {t: (np.array(v), cKDTree(pos[np.array(v)])) for t, v in by_t.items() if len(v)}
    want = set()
    for p in range(n):
        if outdeg[p] == 1:
            c = succ[p][0]; ids, tree = trees.get(int(t_all[p]) + 1, (None, None))
            if tree is None: continue
            for j in tree.query_ball_point(pos[p], R_UM):
                d2 = int(ids[j])
                if d2 != c and d2 not in pred and S_MIN <= np.linalg.norm(pos[d2] - pos[c]) <= S_MAX:
                    want.add(p); break
        elif outdeg[p] >= 2:
            want.add(p); want.update(succ[p])
    return sorted(want)


def crops_for(ds, tzyx, nodes):
    import zarr
    a = dict(zarr.open_group(str(ROOT / f"data/train/{ds}.zarr"), mode="r").attrs)
    q = a.get("image_statistics", {}).get("quantiles", {})
    q_lo, q_hi = float(q.get("0.001", 0.0)), float(q.get("0.999", 1.0))
    arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T, Z, Y, X = arr.shape
    vol = np.stack([read_frame(arr, t) for t in range(T)], axis=0)
    out = np.empty((len(nodes), *SHAPE), dtype=np.float32)
    for k, i in enumerate(nodes):
        t = int(tzyx[i, 0]); z, y, x = (int(round(v)) for v in tzyx[i, 1:])
        for j, dt in enumerate((-1, 0, 1)):
            tt = min(max(t + dt, 0), T - 1)
            z0, z1 = z - RZ, z + RZ + 1; y0, y1 = y - RXY, y + RXY + 1; x0, x1 = x - RXY, x + RXY + 1
            s = vol[tt, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
            pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
            out[k, j] = np.pad(s, pad, mode="edge") if any(p != (0, 0) for p in pad) else s
    del vol
    return np.clip((out - q_lo) / (q_hi - q_lo + 1e-6), 0.0, 3.0)


def score_graph(path):
    """Out-of-fold widez scores for every node M or the veto would look at, for one graph file."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub = pd.read_csv(path); films = sorted(sub.dataset.unique()); rows = []
    for n_done, ds in enumerate(films, 1):
        tzyx, e = film_graph(sub, ds); nodes = nodes_to_score(tzyx, e)
        if not nodes: continue
        x = crops_for(ds, tzyx, nodes); ms = models_for(ds, dev); acc = np.zeros(len(x))
        with torch.no_grad():
            for m in ms:
                acc += np.concatenate([torch.sigmoid(m(torch.from_numpy(x[i:i + 256]).to(dev))).cpu().numpy() for i in range(0, len(x), 256)])
        rows += [(ds, int(i), float(p)) for i, p in zip(nodes, acc / len(ms))]
        if n_done % 20 == 0: print(f"    scored {n_done}/{len(films)} films of {path.name}", flush=True)
    return pd.DataFrame(rows, columns=["dataset", "node", "p"])


def one(args):
    ds, variants = args
    out = {}
    for name, (path, sc) in variants.items():
        sub = pd.read_csv(path); tzyx, e = film_graph(sub, ds); gt = ROOT / f"data/train/{ds}.geff"
        if sc is not None:
            e, _, _ = add_forks(tzyx, e, sc, 0.70, "orphan")
            e, _ = veto(tzyx, e, sc, 0.4, 0.5, "short")
        r = score(tzyx, e, gt); r["dataset"] = ds; out[name] = r
    return ds, out


def main() -> None:
    for k, p in GRAPHS.items():
        assert p.exists(), f"missing {p}"
    scores = {}
    for k in ("base", "E", "EJ"):
        cache = K / f"mscores_{k}.parquet"
        if cache.exists(): scores[k] = pd.read_parquet(cache)
        else:
            print(f"  scoring M/veto nodes on the {k} graph ...", flush=True)
            scores[k] = score_graph(GRAPHS[k]); scores[k].to_parquet(cache, index=False)
    films = sorted(pd.read_csv(GRAPHS["base"], usecols=["dataset"]).dataset.unique())
    smap = {k: {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in v.groupby("dataset")} for k, v in scores.items()}
    jobs = []
    for ds in films:
        variants = {
            "k953": (GRAPHS["base"], None), "k953+E": (GRAPHS["E"], None), "k953+E+J": (GRAPHS["EJ"], None),
            "k953+M": (GRAPHS["base"], smap["base"].get(ds, {})), "k953+E+M": (GRAPHS["E"], smap["E"].get(ds, {})),
            "k953+E+J+M": (GRAPHS["EJ"], smap["EJ"].get(ds, {})),
        }
        jobs.append((ds, variants))
    with Pool(8) as pool: res = dict(pool.map(one, jobs))
    # v6 on the same films (old base -> E+ -> J2 -> M -> deployed veto), from D103's per-film machinery
    from d103_regime_sweep import one as v6_one  # noqa: E402
    cand = pd.read_parquet(ROOT / "work/d79wz/rows_scored.parquet"); cand = cand[cand.score_ens.notna()]
    cmap = {ds: dict(zip(g.node.astype(int), g.score_ens.astype(float))) for ds, g in cand.groupby("dataset")}
    fs = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    fmap = {ds: dict(zip(g.node.astype(int), g.p.astype(float))) for ds, g in fs.groupby("dataset")}
    v6 = {}
    for ds in films:
        tzyx, e = film_graph(pd.read_csv(ROOT / "work/c_local/submission_EJ87.csv"), ds)
        e_m, _, _ = add_forks(tzyx, e, cmap.get(ds, {}), 0.70, "orphan")
        e_v, _ = veto(tzyx, e_m, {**cmap.get(ds, {}), **fmap.get(ds, {})}, 0.4, 0.5, "short")
        r = score(tzyx, e_v, ROOT / f"data/train/{ds}.geff"); r["dataset"] = ds; v6[ds] = r
    split = pd.read_csv(ROOT / "work/d102_j2_split.csv", index_col=0)["bad_frac"].to_dict()
    groups = [("all", films), ("44b6", [f for f in films if f.startswith("44b6")]), ("6bba", [f for f in films if f.startswith("6bba")]),
              ("light", [f for f in films if split.get(f, 1) < 0.05])]
    ref = {g: summarise([v6[f] for f in sel])["score"] for g, sel in groups}
    print(f"\nv6 on these {len(films)} films: " + "  ".join(f"{g} {ref[g]:.5f}" for g, _ in groups))
    for name in ("k953", "k953+E", "k953+E+J", "k953+M", "k953+E+M", "k953+E+J+M"):
        line = f"  {name:12s}"
        for g, sel in groups:
            s = summarise([res[f][name] for f in sel]); line += f" | {g} {s['score']:.5f} ({s['score'] - ref[g]:+.5f})"
        s = summarise([res[f][name] for f in films])
        line += f" | div {s['division_tp']}/{s['division_fp']}/{s['division_fn']}"
        print(line)
    pd.DataFrame([{"variant": k, **res[d][k]} for d in films for k in res[d]]).to_csv(ROOT / "work/d118_k953.csv", index=False)


if __name__ == "__main__":
    main()
