#!/usr/bin/env python
"""D44 - the one ordering cell in the post-processing chain nobody has read.

The chain is `filter_short_tracks(min_span) -> close_one_frame_gaps -> forks`.
`output_min_track_span` is a second filter placed *after* gap closing, and it is
not the same knob as raising `min_span`:

  min_span = 6           a track broken into 3 + 3 by a one-frame hole is
                         deleted before gap closing ever sees it, so the hole
                         can never be repaired
  output span = 6        the same track passes span-3 twice, is rejoined into
                         one 7-frame track, and survives -- while a genuinely
                         short piece of noise, which gap closing could not
                         attach to anything, is dropped

v25 tested neither: it raised `min_span` to 6 *and* turned gap closing off, so
its -0.0122 confounds the two changes. The post-gap filter has never been run.

The lever it acts on is the node-count term. adjJ = J * (1 - 0.1*(N_pred -
N_true)/N_true), and gap-1 pushed the median ratio just over 1.0, so nodes that
buy no edges now cost. A post-gap span filter removes exactly those: components
that stayed short *after* being given the chance to rejoin.

**This is a screen, not a ship decision.** It re-filters graphs that already have
their fork edges, while the real pipeline filters before the fork module, so at
most 10 components per sample are treated differently. Registered before the
numbers: a real end-to-end run is worth its 33 GPU minutes only at **>= +0.0015**
here, the same resolution-matched gate the gap-2 chain used. Below that, closed.

Span 0 is the **null control**: no filter at all must reproduce the recorded run
to the fourth decimal. If it does not, this harness is the finding and no arm
below it means anything.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from biohub.graph import TrackGraph  # noqa: E402
from biohub.postprocess import filter_short_tracks  # noqa: E402
from biohub.score import score_sample, summarise  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=ROOT / "work/graphs_v24_dog_gap")
    ap.add_argument("--gt", type=Path, default=ROOT / "data/train")
    ap.add_argument("--record", type=Path, default=ROOT / "work/preds/v24_dog_gap.json")
    ap.add_argument("--spans", type=int, nargs="+", default=[0, 4, 5, 6, 8])
    ap.add_argument("--out", type=Path, default=ROOT / "work/preds")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    doc = json.load(open(args.record))
    ref = doc["summary"]
    ref_rows = {r["dataset"]: r for r in doc["rows"]}
    files = sorted(args.graphs.glob("*.npz"))[: args.limit]

    results = {}
    for span in args.spans:
        rows = []
        for i, f in enumerate(files, 1):
            geff = args.gt / f"{f.stem}.geff"
            if not geff.exists():
                continue
            d = np.load(f)
            g = TrackGraph(d["tzyx"].astype(np.float64),
                           d["edges"].astype(np.int64))
            if span > 1:
                g = filter_short_tracks(g, span)
            if g.num_nodes == 0:
                continue
            r = score_sample(g, geff)
            r["dataset"] = f.stem
            rows.append(r)
            if i % 50 == 0:
                print(f"  span {span}: {i}/{len(files)}", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = summarise(rows)
        results[span] = (s, rows)
        tag = "v24_rescore" if span == 0 else f"v24_outspan{span}"
        (args.out / f"{tag}.json").write_text(
            json.dumps({"summary": s, "rows": rows,
                        "config": {"screen": "d44", "output_min_track_span": span}},
                       indent=1), encoding="utf-8")
        print(f"span {span:>2}: score {s['score']:.4f}  adjJ {s['adj_edge_jaccard']:.4f}  "
              f"edgeJ {s['edge_jaccard']:.4f}  divJ {s['division_jaccard']:.4f}  "
              f"nodes {sum(r['num_pred_nodes'] for r in rows):,}", flush=True)

    print()
    s0 = results[args.spans[0]][0]
    if args.spans[0] == 0:
        # Per SAMPLE, not per summary: a subset's summary cannot be compared to
        # a 199-sample one, and a row-for-row match is the stronger statement
        # anyway -- it says this harness reproduces the recorded run exactly,
        # not merely on average.
        bad = []
        for r in results[0][1]:
            q = ref_rows.get(r["dataset"])
            if q is None:
                continue
            for k in ("edge_tp", "edge_fp", "edge_fn", "division_tp",
                      "division_fp", "num_pred_nodes"):
                if int(r[k]) != int(q[k]):
                    bad.append((r["dataset"], k, int(q[k]), int(r[k])))
        n_cmp = sum(1 for r in results[0][1] if r["dataset"] in ref_rows)
        print(f"NULL CONTROL: {n_cmp} samples re-scored from saved graphs with no "
              f"filter, against the recorded run")
        if bad:
            print(f"  FAIL on {len(bad)} counts -- the harness is the finding, "
                  f"no arm below it means anything")
            for b in bad[:8]:
                print(f"    {b[0]}  {b[1]}: recorded {b[2]} -> rescored {b[3]}")
            raise SystemExit(2)
        print(f"  PASS: every edge/division/node count identical")
        if n_cmp == len(ref_rows):
            print(f"  and the summary agrees: {s0['score']:.6f} against "
                  f"{ref['score']:.6f}")

    base = s0["score"]
    print(f"\n{'span':>6}{'score':>10}{'vs base':>10}   gate +0.0015")
    for span in args.spans:
        s = results[span][0]
        d = s["score"] - base
        mark = "" if span == args.spans[0] else ("  RUN IT" if d >= 0.0015 else "  no")
        print(f"{span:>6}{s['score']:>10.4f}{d:>+10.4f}{mark}")


if __name__ == "__main__":
    main()
