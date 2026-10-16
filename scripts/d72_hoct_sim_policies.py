#!/usr/bin/env python
"""D72: veto rules from HOCT's raw parental similarities (d71 fast path, no ILP), scored with the
official metric on the 87 GT films, against the ILP veto (d69 pairs, mode 1) as reference.

All rules touch only single-child sources (mode-1 semantics; forks untouched) and run after E+:
  T(tau)     remove the stack's edge (a, b) if sim(a -> b | b) < tau  (not a candidate -> 0)
  A(tau)     remove if sim(a, b) < tau AND another parent a' has sim(a', b) > sim(a, b)
  R(tau)     T(tau), then re-attach: a removed source a takes its best outgoing candidate b' with
             sim(a, b') >= tau if b' has no stack predecessor and is unclaimed
  ilp        the d69 ILP veto (veto1) -- reference
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from d70_hoct_policies import _arr, eplus, veto  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def rule(n, e, sim: dict, best_in: dict, out_cands: dict, kind: str, tau: float):
    S = {(int(a), int(b)) for a, b in e}
    outdeg = np.bincount(e[:, 0], minlength=n) if len(e) else np.zeros(n, int)
    pred = {b: a for a, b in S}
    keep = set(); removed_src = []
    for a, b in S:
        if outdeg[a] >= 2: keep.add((a, b)); continue
        s = sim.get((a, b), 0.0)
        if kind == "T" or kind == "R":
            drop = s < tau
        else:  # A
            drop = s < tau and best_in.get(b, (0.0, -1))[0] > s and best_in.get(b, (0.0, -1))[1] != a
        if drop: removed_src.append(a)
        else: keep.add((a, b))
    if kind == "R":
        claimed = set(pred) | {b for _, b in keep}
        for a in removed_src:
            for s, b2 in sorted(out_cands.get(a, []), reverse=True):
                if s < tau: break
                if b2 not in claimed: keep.add((a, b2)); claimed.add(b2); break
    return _arr(keep)


POLICIES = ["base", "E+", "E+clean", "C0.3+E+clean"]  # C = T restricted to artefact-free transitions (no jump > 4 um, not frozen)


def run_film(args):
    sub_path, ds, sim_dir, pairs_dir = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); n = len(tzyx)
    z = np.load(Path(sim_dir) / f"{ds}.fast.npz")
    sim = {(int(a), int(b)): float(s) for a, b, s in zip(z["a"], z["b"], z["sim"])}
    best_in = {}; out_cands = defaultdict(list)
    for (a, b), s in sim.items():
        if s > best_in.get(b, (-1.0, -1))[0]: best_in[b] = (s, a)
        out_cands[a].append((s, b))
    H = {(int(a), int(b)) for a, b in np.load(Path(pairs_dir) / f"{ds}.npz")["pairs"]}
    gt = ROOT / f"data/train/{ds}.geff"
    ep = eplus(tzyx, e)
    graphs = {"base": e, "E+": ep}
    # artefact transitions of this film: global jump > 4 um (cached image shifts) or frozen (d57)
    bad_t = set()
    shp = ROOT / f"work/shifts/{ds}.npz"
    if shp.exists():
        v = np.load(shp)["v"]; bad_t |= {int(t) for t in np.where(np.linalg.norm(v, axis=1) > 4.0)[0]}
    fz = pd.read_csv(ROOT / "work/d57_frozen_gap.csv"); fz = fz[(fz.dataset == ds) & fz.frozen]
    bad_t |= set(fz.t.astype(int))
    t_all = tzyx[:, 0].astype(int)
    # E+ restricted to artefact-free transitions: stack edges at bad transitions are kept, additions there dropped
    S0 = {(int(a), int(b)) for a, b in e}; S1 = {(int(a), int(b)) for a, b in ep}
    epc = {ab for ab in S1 if not (ab not in S0 and t_all[ab[0]] in bad_t)} | {ab for ab in S0 if t_all[ab[0]] in bad_t}
    graphs["E+clean"] = _arr(epc); ep = graphs["E+clean"]
    for k in POLICIES[3:]:
        kind, tau = k[0], float(k[1:].split("+")[0]); k_is_clean = True
        if kind == "C":
            sim_c = {ab: (1.0 if t_all[ab[0]] in bad_t else s) for ab, s in sim.items()}
            # edges at artefact transitions that are not candidates at all must also be kept
            S_ep = {(int(a), int(b)) for a, b in ep}
            for ab in S_ep:
                if t_all[ab[0]] in bad_t: sim_c[ab] = 1.0
            graphs[k] = rule(n, ep, sim_c, best_in, out_cands, "T", tau)
        else:
            graphs[k] = rule(n, ep, sim, best_in, out_cands, kind, tau)
    rows = {}
    for k, g in graphs.items():
        r = score(tzyx, g, gt); r["dataset"] = ds; r["n_edges"] = len(g); r["score"] = summarise([r])["score"]; rows[k] = r
    return ds, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--sim", default=str(ROOT / "work/hoct_sim"))
    ap.add_argument("--pairs", default=str(ROOT / "work/hoct_pairs"))
    ap.add_argument("--out", default=str(ROOT / "work/d72_hoct_sim_policies.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    stems = sorted(p.name[:-9] for p in Path(args.sim).glob("*.fast.npz"))
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    print(f"{len(stems)} films with HOCT similarities", flush=True)
    with Pool(args.workers) as pool:
        results = []
        for i, (ds, rows) in enumerate(pool.imap_unordered(run_film, [(args.submission, ds, args.sim, args.pairs) for ds in stems])):
            results.append((ds, rows)); b = rows["base"]["score"]
            print(f"[{i+1}/{len(stems)}] {ds}: base {b:.4f} " + " ".join(f"{k} {rows[k]['score']-b:+.4f}" for k in POLICIES if k != "base"), flush=True)
    flat = [{"policy": k, **r} for ds, rows in results for k, r in rows.items()]
    df = pd.DataFrame(flat); df.to_csv(args.out, index=False)
    print("\n== summary (official summarise per embryo; delta vs E+) ==")
    for emb in ("all", "44b6", "6bba"):
        sel = df if emb == "all" else df[df.dataset.str.startswith(emb)]
        rb = sel[sel.policy == "E+"].to_dict("records"); base = summarise(rb)
        base["edge_tp"] = sum(r["edge_tp"] for r in rb); base["edge_fp"] = sum(r["edge_fp"] for r in rb)
        b0 = summarise(sel[sel.policy == "base"].to_dict("records"))
        print(f"\n{emb}: {sel.dataset.nunique()} films, base {b0['score']:.5f}, E+ {base['score']:.5f} ({base['score']-b0['score']:+.5f})")
        for k in POLICIES[2:]:
            rk = sel[sel.policy == k].to_dict("records"); s = summarise(rk)
            s["edge_tp"] = sum(r["edge_tp"] for r in rk); s["edge_fp"] = sum(r["edge_fp"] for r in rk)
            per = sel[sel.policy == k].set_index("dataset").score - sel[sel.policy == "E+"].set_index("dataset").score
            ne = sel[sel.policy == k].n_edges.sum() - sel[sel.policy == "E+"].n_edges.sum()
            print(f"  {k:9s} {s['score']-base['score']:+.5f}  edge TP {s['edge_tp']-base['edge_tp']:+d} FP {s['edge_fp']-base['edge_fp']:+d}  edges {ne:+d}  "
                  f"films +/-: {int((per > 0).sum())}/{int((per < 0).sum())} worst {per.min():+.4f}")


if __name__ == "__main__":
    main()
