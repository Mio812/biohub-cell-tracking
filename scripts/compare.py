#!/usr/bin/env python
"""Compare two full runs with a PAIRED bootstrap over samples.

Every number in this project was a point estimate until now, so nobody knew the
resolution of the test bench. An unpaired bootstrap of the 199-sample LOEO run
gives adjJ = 0.7477, 95% CI [0.715, 0.780], sd 0.016 -- i.e. differences below
about 0.033 are indistinguishable from sampling noise. Most of the remaining
roadmap (tail guard +0.010, divJ=0.2 +0.020) sits under that floor.

But configurations are compared on the *same* 199 samples, so the between-sample
variance cancels. Resampling sample indices *jointly* and taking the difference
inside each draw is the right statistic, and it is typically several times
tighter. That is what this does, at zero extra compute: `run_track.py` already
writes per-sample rows.

Acceptance criteria this supports, beyond the mean:
* **tail** -- how many samples sit above a node-ratio threshold, and the minimum
  per-sample adjusted Jaccard. A guard against per-sample blow-ups is a claim
  about the distribution's tail; testing it on the mean cannot detect it.
* **division counts** -- raw tp/fp/fn integers over the ~151 GT divisions, which
  are far more stable to read than the weight-averaged divJ.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.data import estimated_n_nodes, list_samples  # noqa: E402
from biohub.score import summarise  # noqa: E402


def load(path: Path) -> dict[str, dict]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = doc["rows"] if isinstance(doc, dict) else doc
    return {r["dataset"]: r for r in rows}


def stat(rows: list[dict], key: str) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = summarise(rows)
    v = s.get(key, float("nan"))
    return 0.0 if isinstance(v, float) and v != v else float(v)


def bootstrap(a: list[dict], b: list[dict] | None, key: str,
              n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    m = len(a)
    draws_a, draws_b = [], []
    for _ in range(n):
        idx = rng.integers(0, m, size=m)          # same indices for both: paired
        draws_a.append(stat([a[i] for i in idx], key))
        if b is not None:
            draws_b.append(stat([b[i] for i in idx], key))
    da = np.asarray(draws_a)
    out = {"point_a": stat(a, key), "lo_a": np.percentile(da, 2.5),
           "hi_a": np.percentile(da, 97.5), "sd_a": da.std()}
    if b is not None:
        db = np.asarray(draws_b)
        d = da - db
        out |= {"point_b": stat(b, key), "lo_b": np.percentile(db, 2.5),
                "hi_b": np.percentile(db, 97.5), "sd_b": db.std(),
                "diff": stat(a, key) - stat(b, key),
                "d_lo": np.percentile(d, 2.5), "d_hi": np.percentile(d, 97.5),
                "d_sd": d.std(), "p_gt0": float((d > 0).mean())}
    return out


def tail_report(name: str, rows: list[dict]) -> None:
    ratio = np.array([r["total_node_ratio"] for r in rows], dtype=float)
    adj = np.array([r["adj_edge_jaccard"] for r in rows], dtype=float)
    print(f"  {name:<14} ratio>0.5: {int((ratio > 0.5).sum()):3d}   "
          f"ratio>1.5: {int((ratio > 1.5).sum()):3d}   "
          f"max ratio {ratio.max():7.2f}   min adjJ {np.nanmin(adj):.4f}   "
          f"adjJ<0.3: {int((adj < 0.3).sum()):3d}")


def div_report(name: str, rows: list[dict]) -> None:
    tp = sum(r["division_tp"] for r in rows)
    fp = sum(r["division_fp"] for r in rows)
    fn = sum(r["division_fn"] for r in rows)
    dj = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    print(f"  {name:<14} division tp/fp/fn = {tp}/{fp}/{fn}   divJ {dj:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path, nargs="?")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    A = load(args.run_a)
    B = load(args.run_b) if args.run_b else None
    names = sorted(A) if B is None else sorted(set(A) & set(B))
    if B is not None and (len(names) != len(A) or len(names) != len(B)):
        print(f"! comparing on the {len(names)} samples present in both "
              f"({len(A)} vs {len(B)})")
    a = [A[n] for n in names]
    b = [B[n] for n in names] if B else None
    print(f"{len(names)} samples, {args.n} bootstrap draws (paired)"
          if b else f"{len(names)} samples, {args.n} bootstrap draws")

    for key in ("adj_edge_jaccard", "edge_jaccard", "score", "node_recall"):
        r = bootstrap(a, b, key, args.n, args.seed)
        if b is None:
            print(f"\n{key}")
            print(f"  {r['point_a']:.4f}   95% CI [{r['lo_a']:.4f}, {r['hi_a']:.4f}]"
                  f"   sd {r['sd_a']:.4f}")
            print(f"  -> unpaired resolution ~{1.96*r['sd_a']:.4f}")
        else:
            sig = "SIGNIFICANT" if (r["d_lo"] > 0 or r["d_hi"] < 0) else "not distinguishable"
            print(f"\n{key}")
            print(f"  A {r['point_a']:.4f}   B {r['point_b']:.4f}   "
                  f"diff {r['diff']:+.4f}")
            print(f"  paired 95% CI on the difference "
                  f"[{r['d_lo']:+.4f}, {r['d_hi']:+.4f}]  sd {r['d_sd']:.4f}"
                  f"  P(A>B) {r['p_gt0']:.3f}   -> {sig}")
            print(f"  paired resolution ~{1.96*r['d_sd']:.4f} "
                  f"(unpaired would be ~{1.96*r['sd_a']:.4f}, "
                  f"{r['sd_a']/max(r['d_sd'],1e-9):.1f}x wider)")

    # Per-embryo, with the same paired machinery.
    ea: dict[str, list] = defaultdict(list)
    for n in names:
        ea[n.split("_")[0]].append(n)
    print("\nper embryo (adj_edge_jaccard)")
    for e in sorted(ea):
        sub = ea[e]
        ra = bootstrap([A[n] for n in sub], [B[n] for n in sub] if B else None,
                       "adj_edge_jaccard", args.n, args.seed)
        if B is None:
            print(f"  {e}: {ra['point_a']:.4f}  CI [{ra['lo_a']:.4f}, {ra['hi_a']:.4f}]"
                  f"  n={len(sub)}")
        else:
            print(f"  {e}: A {ra['point_a']:.4f}  B {ra['point_b']:.4f}  "
                  f"diff {ra['diff']:+.4f}  CI [{ra['d_lo']:+.4f}, {ra['d_hi']:+.4f}]"
                  f"  n={len(sub)}")

    # Density quartiles. The slope is the main private-LB exposure, so shipping
    # keeps two tracks: A ranks on the pooled score, B on the FLOOR (Q4).
    #
    # Not on the spread. The frame cap lifted Q1 0.8516 -> 0.8780 while leaving
    # Q4 at 0.6325, which widened the spread 0.2192 -> 0.2455 without adding any
    # downside: raising a ceiling cannot increase risk. Spread would have
    # rejected a change that is strictly better on both tracks. The floor is what
    # a denser-than-expected private set actually costs us.
    #
    # The final rank takes the best private score among the selected submissions,
    # so a robust second pick costs nothing.
    S = {x.name: x for x in list_samples(ROOT / "data/train")}
    ok = [n for n in names if n in S]
    if ok:
        est = np.array([estimated_n_nodes(S[n].geff_path) for n in ok])
        grp = np.digitize(est, np.quantile(est, [.25, .5, .75]))
        print("")
        print("density quartiles (Track A ranks on pooled, Track B on the Q4 FLOOR)")
        print(f"  {'':<6}{'Q1':>9}{'Q2':>9}{'Q3':>9}{'Q4':>9}{'spread':>9}")
        for tag, src in ((("A", A), ("B", B)) if B else (("", A),)):
            vals = []
            for q in range(4):
                sub = [src[n] for n, g in zip(ok, grp) if g == q]
                vals.append(stat(sub, "adj_edge_jaccard") if sub else float("nan"))
            print(f"  {tag:<6}" + "".join(f"{v:>9.4f}" for v in vals)
                  + f"{max(vals) - min(vals):>9.4f}")

    # Will the gain travel? Measured the hard way: the frame cap was worth
    # +0.0109 locally and exactly 0.000 on the public leaderboard, because its
    # entire gain came from six pathological samples and the hidden set has
    # none. The tell was visible beforehand -- edgeJ did not move (0.7574 ->
    # 0.7574), so the gain was purely the node-count penalty lifting on a few
    # samples. A broad gain moves edgeJ and is spread across samples.
    if B:
        da = np.array([stat([A[n]], "adj_edge_jaccard") for n in names])
        db = np.array([stat([B[n]], "adj_edge_jaccard") for n in names])
        d = np.nan_to_num(da - db)
        order = np.argsort(-np.abs(d))
        tot = np.abs(d).sum()
        c = np.cumsum(np.abs(d)[order]) / max(tot, 1e-12)
        n80 = int(np.searchsorted(c, 0.8) + 1)
        moved = int((np.abs(d) > 1e-6).sum())
        print("")
        print("will the gain travel?")
        print(f"  samples whose score moved at all : {moved}/{len(names)}")
        print(f"  samples carrying 80% of the gain : {n80}"
              f"  ({100*n80/max(len(names),1):.0f}% of the set)")
        ej = bootstrap(a, b, "edge_jaccard", 200, args.seed)
        print(f"  edge_jaccard moved by           : {ej['diff']:+.4f}"
              f"   <- zero here means the gain is penalty-only and will not travel")

    print("\ntail (a guard against blow-ups is a claim about this, not the mean)")
    tail_report("A", a)
    if b:
        tail_report("B", b)
    print("\ndivisions (raw counts are steadier than the weighted divJ)")
    div_report("A", a)
    if b:
        div_report("B", b)


if __name__ == "__main__":
    main()
