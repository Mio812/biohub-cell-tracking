#!/usr/bin/env python
"""D50: what the stack's false forks look like next to its true ones.

On the 87-film anatomy output the stack's forks score 23 TP / 50 FP on
annotated parents (precision 0.32). Every fork it emits comes from the same
safe-division rule, so if the false ones differ from the true ones in
predicted geometry (or in the DeepCenter score at the two daughters), a
post-layer can drop them; each dropped FP is worth as much as a recovered TP.
Labels come from the official metric's own fork sets (score_divisions ->
tp_forks / fp_forks); forks on unannotated parents are 'invisible'.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR  # noqa: E402
from biohub.score import gt_to_tracksdata, to_tracksdata  # noqa: E402
from d49_division_recovery import Veto, film_graph  # noqa: E402
from tracking_cellmot.division_metrics import score_divisions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--gt-dir", default=str(ROOT / "data/train"))
    ap.add_argument("--weights", default=str(ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt"))
    ap.add_argument("--out", default=str(ROOT / "work/d50_forks.csv"))
    args = ap.parse_args()
    sub = pd.read_csv(args.submission)
    gt_dir = Path(args.gt_dir)
    veto = Veto(args.weights, gt_dir) if torch.cuda.is_available() else None
    rows = []
    for ds in sorted(sub.dataset.astype(str).unique()):
        geff = gt_dir / f"{ds}.geff"
        if not geff.exists():
            continue
        tzyx, e = film_graph(sub, ds)
        pred_g = to_tracksdata(tzyx, e)
        ds_scores = score_divisions(pred_g, gt_to_tracksdata(geff), scale=SCALE, max_distance=7.0)
        # tracksdata node ids are 0..n-1 in insertion order (bulk_add_nodes) -- verify once
        ids = pred_g.node_ids()
        assert list(ids) == list(range(len(tzyx))), "node id order assumption broken"
        n = len(tzyx)
        succ = defaultdict(list); pred = defaultdict(list)
        for s, d in e:
            succ[int(s)].append(int(d)); pred[int(d)].append(int(s))
        pos = tzyx[:, 1:] * SCALE_ARR
        t_all = tzyx[:, 0].astype(int)
        for f in range(n):
            if len(succ[f]) < 2:
                continue
            a, b = succ[f][0], succ[f][1]
            da, db = float(np.linalg.norm(pos[f] - pos[a])), float(np.linalg.norm(pos[f] - pos[b]))
            near, far = (a, b) if da <= db else (b, a)
            dn, df = min(da, db), max(da, db)
            sis = float(np.linalg.norm(pos[a] - pos[b]))
            sa, sb = succ[near], succ[far]
            gd = float(np.linalg.norm(pos[sa[0]] - pos[sb[0]])) if len(sa) == 1 and len(sb) == 1 else np.nan
            gp = pred[f][0] if pred[f] else None
            gp_step = float(np.linalg.norm(pos[f] - pos[gp])) if gp is not None else np.nan
            # track age of the fork node (frames since its track start) and of the far daughter's own track (length ahead)
            age = 0; cur = f
            while pred[cur]:
                cur = pred[cur][0]; age += 1
                if age > 50: break
            ahead_far = 0; cur = far
            while len(succ[cur]) == 1:
                cur = succ[cur][0]; ahead_far += 1
                if ahead_far > 50: break
            ahead_near = 0; cur = near
            while len(succ[cur]) == 1:
                cur = succ[cur][0]; ahead_near += 1
                if ahead_near > 50: break
            label = "TP" if f in ds_scores.tp_forks else ("FP" if f in ds_scores.fp_forks else "invisible")
            v_far = veto.score(ds, t_all[far], tzyx[far, 1:]) if veto is not None else np.nan
            v_near = veto.score(ds, t_all[near], tzyx[near, 1:]) if veto is not None else np.nan
            v_par = veto.score(ds, t_all[f], tzyx[f, 1:]) if veto is not None else np.nan
            rows.append(dict(dataset=ds, fork=f, t=int(t_all[f]), label=label, near=round(dn, 2), far=round(df, 2),
                             sister=round(sis, 2), grand_div=round(gd - sis, 2) if gd == gd else np.nan,
                             gp_step=round(gp_step, 2) if gp_step == gp_step else np.nan, age=age,
                             ahead_near=ahead_near, ahead_far=ahead_far,
                             veto_far=round(v_far, 3), veto_near=round(v_near, 3), veto_parent=round(v_par, 3)))
        if veto is not None:
            veto._heat.clear(); veto._vol.pop(ds, None)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.label.value_counts().to_dict())
    for lab in ("TP", "FP", "invisible"):
        d = df[df.label == lab]
        if len(d):
            print(f"--- {lab} (n={len(d)}) ---")
            print(d[["near", "far", "sister", "grand_div", "gp_step", "age", "ahead_near", "ahead_far", "veto_far", "veto_near", "veto_parent"]].describe().loc[["mean", "25%", "50%", "75%"]].round(2).to_string())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
