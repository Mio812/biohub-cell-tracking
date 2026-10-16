#!/usr/bin/env python
"""V1 vs V2 at the effective operating point, which is the only place it matters.

V2 -- letting the second daughter be any node at t+1 rather than only a track
start -- was measured once before, inside the "add every candidate" probe that
was itself invalid: div_tp fell 20 -> 8 -> 2 as candidates grew, so that probe
measured the metric's structural validation degrading, not a ceiling. At one fork
per parent and ten per sample, where the module actually runs, it has never been
tested.

The decomposition says 47 of 151 GT divisions (31%) are lost precisely because
the second daughter already carries an incoming link. The metric caps out-degree
and never in-degree, so recovering them is legal; the question is only whether
the ranking can find them once the candidate pool grows about tenfold.
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR, list_samples  # noqa: E402
from biohub.graph import TrackGraph  # noqa: E402
from biohub.score import score_run  # noqa: E402
from d6_division_ceiling import gt_divisions, load_graph  # noqa: E402

P_UM, S_UM, PAR, SIS = 12.0, 16.0, 5.75, 10.57


def forks(g, cap, require_orphan, lam=0.0):
    if g.num_edges == 0:
        return g, 0
    t, pos = g.t, g.zyx * SCALE_ARR
    indeg = np.zeros(g.num_nodes, np.int64); np.add.at(indeg, g.edges[:, 1], 1)
    pool = {int(tv): np.flatnonzero((t == tv) & ((indeg == 0) if require_orphan
                                                 else np.ones(g.num_nodes, bool)))
            for tv in np.unique(t)}
    ex = {(int(a), int(b)) for a, b in g.edges}
    nxt = {int(a): int(b) for a, b in g.edges}
    cand = []
    for u, v in g.edges:
        c = pool.get(int(t[v]))
        if c is None or not len(c):
            continue
        du = np.linalg.norm(pos[c] - pos[u], axis=1)
        dv = np.linalg.norm(pos[c] - pos[v], axis=1)
        dpv = float(np.linalg.norm(pos[v] - pos[u]))
        sel = (du <= P_UM) & (dv <= S_UM) & (du > 0)
        for w, d1 in zip(c[sel], du[sel]):
            w = int(w)
            if w == int(v) or (int(u), w) in ex:
                continue
            sym = abs(d1 - dpv) / max(0.5 * (d1 + dpv), 1e-6)
            cost = sym + abs(0.5 * (d1 + dpv) - PAR) / PAR
            if lam:
                # Sisters separate after a real division (3.08 um/frame against
                # 0.55 for a spurious pair, AUC 0.866 -- the strongest single
                # feature measured, above the whole cost above it at 0.794).
                # Candidates where either branch ends get 0, not the worst
                # score: a track ending says nothing about a division, and
                # penalising it would encode track length, not separation.
                nv, nw = nxt.get(int(v)), nxt.get(w)
                ds = (float(np.linalg.norm(pos[nv] - pos[nw]))
                      - float(dv[c == w][0])) if (nv is not None and nw is not None) else 0.0
                cost -= lam * float(np.clip(ds, 0.0, 6.0)) / 6.0
            cand.append((cost, int(u), w))
    if not cand:
        return g, 0
    cand.sort(); used, keep = set(), []
    for _, u, w in cand:
        if u in used:
            continue
        used.add(u); keep.append((u, w))
        if len(keep) >= cap:
            break
    if not keep:
        return g, 0
    return TrackGraph(g.tzyx, np.vstack([g.edges, np.asarray(keep, np.int64)])), len(keep)


def main():
    gdir = ROOT / "work/graphs_v6"
    base = {p.stem: load_graph(p) for p in sorted(gdir.glob("*.npz"))}
    # graphs_v6 already carries the shipped 10 forks; strip them so V1/V2 start
    # from the same fork-free graph rather than stacking on top of the old rule.
    stripped = {}
    for k, g in base.items():
        od = np.bincount(g.edges[:, 0], minlength=g.num_nodes)
        drop = np.zeros(len(g.edges), bool)
        for i, (a, _) in enumerate(g.edges):
            if od[a] >= 2 and not drop[i]:
                same = np.flatnonzero(g.edges[:, 0] == a)
                drop[same[1:]] = True
        stripped[k] = TrackGraph(g.tzyx, g.edges[~drop])
    n_gt = sum(len(gt_divisions(s.geff_path)[1])
               for s in list_samples(ROOT / "data/train") if s.name in stripped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s0, _ = score_run(stripped, ROOT / "data/train")
    print(f"{len(stripped)} samples, {n_gt} GT divisions")
    print(f"no forks   adjJ {s0['adj_edge_jaccard']:.4f}  edgeJ {s0['edge_jaccard']:.4f}"
          f"  score {s0['score']:.4f}\n")
    print(f"{'variant':<22}{'forks':>7}{'tp':>5}{'fp':>7}{'divJ':>8}"
          f"{'edgeJ':>8}{'adjJ':>8}{'score':>8}{'vs base':>10}")
    variants = [("lambda 0.0 (shipped)", 10, 0.0)] + [
        (f"lambda {L:.1f}", 10, L) for L in (0.5, 1.0, 2.0, 4.0)]
    for name, cap, lam in variants:
        out, added = {}, 0
        for k, g in stripped.items():
            gg, n = forks(g, cap, True, lam); out[k] = gg; added += n
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s1, _ = score_run(out, ROOT / "data/train")
        print(f"{name:<22}{added:>7}{s1['division_tp']:>5}{s1['division_fp']:>7}"
              f"{s1['division_jaccard']:>8.4f}{s1['edge_jaccard']:>8.4f}"
              f"{s1['adj_edge_jaccard']:>8.4f}{s1['score']:>8.4f}"
              f"{s1['score'] - s0['score']:>+10.4f}", flush=True)


if __name__ == "__main__":
    main()
