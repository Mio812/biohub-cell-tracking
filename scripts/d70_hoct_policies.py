#!/usr/bin/env python
"""D70: score pre-declared policies that combine HOCT's proposed edges (d69 cache) with the stack's
final graph on the 87 GT films, official metric, per embryo.

Policies (S = stack edges, H = HOCT edges, same node set; forks = sources with two children):
  veto1     keep e in S iff e in H or src is a fork in S            (sjlee101 mode 1)
  veto2     keep e in S iff e in H                                    (sjlee101 mode 2, "div")
  hoct      H alone (HOCT as the linker on the stack's nodes)
  union     S plus every H edge whose target has no S predecessor and whose source keeps out-degree <= 2
  replace   single-child sources whose S edge is not in H: move to H's target if that node is free
            (no S predecessor); sources without an S edge take H's edge if the target is free
  forks     add H's second daughter to single-child S sources where H has a fork containing the S child
            and the other daughter is free
  veto1+E+  E+ (our positions-only consensus, shipped) first, then veto1 -- HOCT's marginal over E+
  E+        reference: what ships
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
from d65_e_variants import apply_E, e_replace, our_links  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402


def _sets(n, e):
    S = {(int(a), int(b)) for a, b in e}
    outdeg = np.bincount(e[:, 0], minlength=n) if len(e) else np.zeros(n, int)
    pred = {b: a for a, b in S}
    return S, outdeg, pred


def _arr(edges):
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)


def veto(n, e, H, mode):
    S, outdeg, _ = _sets(n, e)
    return _arr({(a, b) for a, b in S if (a, b) in H or (mode == 1 and outdeg[a] >= 2)})


def union(n, e, H):
    S, outdeg, pred = _sets(n, e)
    out = set(S); od = outdeg.copy(); claimed = set(pred)
    for a, b in sorted(H - S):
        if b in claimed or od[a] >= 2: continue
        out.add((a, b)); od[a] += 1; claimed.add(b)
    return _arr(out)


def replace(n, e, H):
    S, outdeg, pred = _sets(n, e)
    h_by_src = defaultdict(list)
    for a, b in H: h_by_src[a].append(b)
    out = set(S); claimed = set(pred); succ = defaultdict(set)
    for a, b in S: succ[a].add(b)
    for a in sorted(set(h_by_src)):
        if outdeg[a] >= 2: continue
        cs = succ[a]
        c = next(iter(cs)) if cs else None
        if c is not None and (a, c) in H: continue
        cand = [b for b in h_by_src[a] if b not in claimed]
        if not cand: continue
        b = cand[0]
        if c is not None: out.discard((a, c)); claimed.discard(c)
        out.add((a, b)); claimed.add(b)
    return _arr(out)


def forks(n, e, H):
    S, outdeg, pred = _sets(n, e)
    h_by_src = defaultdict(set)
    for a, b in H: h_by_src[a].add(b)
    out = set(S); claimed = set(pred); succ = defaultdict(set)
    for a, b in S: succ[a].add(b)
    for a, hb in h_by_src.items():
        if len(hb) < 2 or outdeg[a] != 1: continue
        c = next(iter(succ[a]))
        if c not in hb: continue
        others = [b for b in hb if b != c and b not in claimed]
        if not others: continue
        out.add((a, others[0])); claimed.add(others[0])
    return _arr(out)


def eplus(tzyx, e):
    ours, _ = our_links(tzyx)
    e1 = apply_E(tzyx, e, ours, "E0")
    e2, _ = e_replace(tzyx, e, e1, ours)
    return _arr({(int(a), int(b)) for a, b in e2})


POLICIES = ["base", "E+", "veto1", "veto2", "hoct", "union", "replace", "forks", "veto1+E+", "veto2+E+", "forks+E+", "replace+E+"]


def run_film(args):
    sub_path, ds, pairs_dir = args
    sub = pd.read_csv(sub_path); tzyx, e = film_graph(sub, ds); n = len(tzyx)
    z = np.load(Path(pairs_dir) / f"{ds}.npz"); H = {(int(a), int(b)) for a, b in z["pairs"]}
    gt = ROOT / f"data/train/{ds}.geff"
    ep = eplus(tzyx, e)
    graphs = {"base": e, "E+": ep, "veto1": veto(n, e, H, 1), "veto2": veto(n, e, H, 2), "hoct": _arr(H),
              "union": union(n, e, H), "replace": replace(n, e, H), "forks": forks(n, e, H),
              "veto1+E+": veto(n, ep, H, 1), "veto2+E+": veto(n, ep, H, 2), "forks+E+": forks(n, ep, H), "replace+E+": replace(n, ep, H)}
    rows = {}
    for k, g in graphs.items():
        r = score(tzyx, g, gt); r["dataset"] = ds; r["n_edges"] = len(g); r["score"] = summarise([r])["score"]; rows[k] = r
    return ds, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--pairs", default=str(ROOT / "work/hoct_pairs"))
    ap.add_argument("--out", default=str(ROOT / "work/d70_hoct_policies.csv"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    stems = sorted(p.stem for p in Path(args.pairs).glob("*.npz"))
    if args.only: stems = [s for s in stems if s in set(args.only.split(","))]
    print(f"{len(stems)} films with HOCT pairs", flush=True)
    with Pool(args.workers) as pool:
        results = []
        for i, (ds, rows) in enumerate(pool.imap_unordered(run_film, [(args.submission, ds, args.pairs) for ds in stems])):
            results.append((ds, rows))
            b = rows["base"]["score"]
            print(f"[{i+1}/{len(stems)}] {ds}: base {b:.4f} " + " ".join(f"{k} {rows[k]['score']-b:+.4f}" for k in POLICIES if k != "base"), flush=True)
    flat = []
    for ds, rows in results:
        for k, r in rows.items():
            flat.append({"policy": k, **r})
    df = pd.DataFrame(flat); df.to_csv(args.out, index=False)
    print("\n== summary (official summarise per embryo; delta vs base) ==")
    for emb in ("all", "44b6", "6bba"):
        sel = df if emb == "all" else df[df.dataset.str.startswith(emb)]
        base = summarise(sel[sel.policy == "base"].to_dict("records"))
        print(f"\n{emb}: {sel.dataset.nunique()} films, base score {base['score']:.5f} (adjJ {base['adj_edge_jaccard']:.5f}, divJ {base['division_jaccard']:.4f}, "
              f"div TP/FP/FN {base['division_tp']}/{base['division_fp']}/{base['division_fn']})")
        for k in POLICIES:
            if k == "base": continue
            rk = sel[sel.policy == k].to_dict("records"); rb = sel[sel.policy == "base"].to_dict("records")
            s = summarise(rk); s["edge_tp"] = sum(r["edge_tp"] for r in rk); s["edge_fp"] = sum(r["edge_fp"] for r in rk)
            base["edge_tp"] = sum(r["edge_tp"] for r in rb); base["edge_fp"] = sum(r["edge_fp"] for r in rb)
            per = sel[sel.policy == k].set_index("dataset").score - sel[sel.policy == "base"].set_index("dataset").score
            print(f"  {k:11s} {s['score']-base['score']:+.5f}  adjJ {s['adj_edge_jaccard']-base['adj_edge_jaccard']:+.5f} divJ {s['division_jaccard']-base['division_jaccard']:+.4f}  "
                  f"edge TP {s['edge_tp']-base['edge_tp']:+d} FP {s['edge_fp']-base['edge_fp']:+d}  div TP {s['division_tp']-base['division_tp']:+d} FP {s['division_fp']-base['division_fp']:+d}  "
                  f"films +/-: {int((per > 0).sum())}/{int((per < 0).sum())} worst {per.min():+.4f}")


if __name__ == "__main__":
    main()
