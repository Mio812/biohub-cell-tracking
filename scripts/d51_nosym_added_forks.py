#!/usr/bin/env python
"""D51: label every fork that `nosym` adds (TP / FP / invisible by the official
metric) and look at their features -- is there a sub-gate that keeps the true
ones and drops the false ones?"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import Veto, film_graph
from tracking_cellmot.division_metrics import score_divisions

sub = pd.read_csv(ROOT / "work/anatomy_out/submission.csv")
added = pd.read_csv(ROOT / "work/d49_division_recovery_added.csv")
added = added[added.gate == "nosym"]
veto = Veto(str(ROOT / "work/pub/deepcenter/weights/full_frame_center/best.pt"), ROOT / "data/train")
rows = []
for ds, g in added.groupby("dataset"):
    tzyx, e = film_graph(sub, ds)
    new = g[["src", "dst"]].to_numpy(np.int64)
    e2 = np.vstack([e, new])
    sc = score_divisions(to_tracksdata(tzyx, e2), gt_to_tracksdata(ROOT / f"data/train/{ds}.geff"), scale=SCALE, max_distance=7.0)
    pos = tzyx[:, 1:] * SCALE_ARR; t_all = tzyx[:, 0].astype(int)
    succ = {}
    for s, d in e2: succ.setdefault(int(s), []).append(int(d))
    for _, r in g.iterrows():
        f, j = int(r.src), int(r.dst)
        lab = "TP" if f in sc.tp_forks else ("FP" if f in sc.fp_forks else "invisible")
        c = [k for k in succ[f] if k != j][0]
        sj, sc_ = succ.get(j, []), succ.get(c, [])
        gd = float(np.linalg.norm(pos[sj[0]] - pos[sc_[0]])) - float(np.linalg.norm(pos[j] - pos[c])) if len(sj) == 1 and len(sc_) == 1 else np.nan
        rows.append(dict(dataset=ds, t=int(r.t), label=lab, child_dist=r.child_dist, parent_dist=r.parent_dist, sister=r.sister,
                         grand_div=round(gd, 2) if gd == gd else np.nan,
                         veto_orphan=veto.score(ds, t_all[j], tzyx[j, 1:]), veto_child=veto.score(ds, t_all[c], tzyx[c, 1:]),
                         veto_parent=veto.score(ds, t_all[f], tzyx[f, 1:]),
                         n_frame_added=int((g.t == r.t).sum())))
    veto._heat.clear(); veto._vol.pop(ds, None)
df = pd.DataFrame(rows); df.to_csv(ROOT / "work/d51_nosym_forks.csv", index=False)
print(df.label.value_counts().to_dict())
cols = ["child_dist", "parent_dist", "sister", "grand_div", "veto_orphan", "veto_child", "veto_parent", "n_frame_added"]
for lab in ("TP", "FP", "invisible"):
    d = df[df.label == lab]
    print(f"--- {lab} n={len(d)} ---"); print(d[cols].describe().loc[["mean", "min", "25%", "50%", "75%", "max"]].round(2).to_string())
