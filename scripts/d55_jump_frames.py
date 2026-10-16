#!/usr/bin/env python
"""D55: are the stack's WRONG links concentrated on frame transitions where the whole
volume jumps (hengck23: frozen frames and sudden global shifts)? For every GT edge
whose predicted parent links elsewhere, record (film, t, true displacement vector);
cluster by (film, t); compare with the frame's global shift (phase correlation of
the two volumes, XY-pooled) and with the median GT step of ALL annotated edges at
that transition."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE, SCALE_ARR, open_volume, read_frame
from biohub.score import gt_to_tracksdata, to_tracksdata
from d49_division_recovery import film_graph
import tracksdata as td
from tracking_cellmot.division_metrics import _match_full, _matched_node_attrs

def global_shift(vol, t):
    """XY shift (um) between frames t and t+1 by phase correlation of max-projections; frozen flag."""
    a = read_frame(vol, t).astype(np.float32); b = read_frame(vol, t + 1).astype(np.float32)
    frozen = bool(np.array_equal(a, b))
    pa, pb = a.max(0), b.max(0)
    pa -= pa.mean(); pb -= pb.mean()
    F = np.fft.fft2(pa) * np.conj(np.fft.fft2(pb)); F /= (np.abs(F) + 1e-6)
    r = np.fft.ifft2(F).real
    iy, ix = np.unravel_index(np.argmax(r), r.shape)
    dy = iy if iy <= r.shape[0] // 2 else iy - r.shape[0]; dx = ix if ix <= r.shape[1] // 2 else ix - r.shape[1]
    # z shift from YZ projections
    qa, qb = a.max(2), b.max(2); qa -= qa.mean(); qb -= qb.mean()
    G = np.fft.fft2(qa) * np.conj(np.fft.fft2(qb)); G /= (np.abs(G) + 1e-6); rz = np.fft.ifft2(G).real
    iz, _ = np.unravel_index(np.argmax(rz), rz.shape); dz = iz if iz <= rz.shape[0] // 2 else iz - rz.shape[0]
    return frozen, float(np.hypot(dy * SCALE[1], dx * SCALE[2])), float(dz * SCALE[0])

sub = pd.read_csv(ROOT / "work/anatomy_out/submission.csv")
rows = []; trans = []
for ds in sorted(sub.dataset.unique()):
    tzyx, e = film_graph(sub, ds); n = len(tzyx)
    pred_g = to_tracksdata(tzyx, e); gt_g = gt_to_tracksdata(ROOT / f"data/train/{ds}.geff")
    ma = _matched_node_attrs(_match_full(pred_g, gt_g, SCALE, 7.0))
    p2g = dict(zip(ma[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(), ma[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID].to_list()))
    g2p = {}
    for pp, gg in p2g.items(): g2p.setdefault(gg, pp)
    succ = defaultdict(list)
    for s_, d_ in e: succ[int(s_)].append(int(d_))
    gpos = {int(r[0]): (int(r[1]), np.array(r[2:5], float) * SCALE_ARR) for r in gt_g.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, "t", "z", "y", "x"]).iter_rows()}
    per_t = defaultdict(list)     # all GT steps at each transition
    wrong_t = defaultdict(list)
    for row in gt_g.edge_attrs().iter_rows(named=True):
        a, b = int(row["source_id"]), int(row["target_id"])
        t = gpos[a][0]; disp = gpos[b][1] - gpos[a][1]
        per_t[t].append(disp)
        A, B = g2p.get(a), g2p.get(b)
        if A is None or B is None or B in succ[A]: continue
        if succ[A]:
            wrong_t[t].append(disp)
    vol = open_volume(ROOT / f"data/train/{ds}.zarr")
    for t, disps in per_t.items():
        d = np.array(disps); med = np.median(np.linalg.norm(d, axis=1))
        w = np.array(wrong_t.get(t, []))
        if len(w) or med > 5.0:
            frozen, sxy, sz = global_shift(vol, t)
            trans.append(dict(dataset=ds, t=t, n_gt=len(d), gt_step_median=med, n_wrong=len(w),
                              wrong_step_median=(np.median(np.linalg.norm(w, axis=1)) if len(w) else np.nan),
                              wrong_vec_agreement=(float(np.linalg.norm(w.mean(0)) / max(np.linalg.norm(w, axis=1).mean(), 1e-6)) if len(w) > 1 else np.nan),
                              frozen=frozen, shift_xy=sxy, shift_z=sz))
tr = pd.DataFrame(trans); tr.to_csv(ROOT / "work/d55_transitions.csv", index=False)
print("transitions with a wrong link or a large median GT step:", len(tr))
w = tr[tr.n_wrong > 0]
print("wrong links total", int(w.n_wrong.sum()), "over", len(w), "transitions;  transitions with >=5 wrong:", int((w.n_wrong >= 5).sum()), "holding", int(w[w.n_wrong >= 5].n_wrong.sum()), "wrong links")
print("of transitions with >=5 wrong: median GT step of ALL annotated edges there: %.2f um; vector agreement of the wrong ones: %.2f; frozen: %d; global |shift_xy| median %.2f um" % (
    w[w.n_wrong >= 5].gt_step_median.median(), w[w.n_wrong >= 5].wrong_vec_agreement.median(), int(w[w.n_wrong >= 5].frozen.sum()), w[w.n_wrong >= 5].shift_xy.median()))
big = tr[tr.gt_step_median > 5.0]
print("transitions where the MEDIAN annotated step > 5 um (a global jump):", len(big), "in", big.dataset.nunique(), "films; wrong links there:", int(big.n_wrong.sum()), "; global shift_xy median %.2f, frozen %d" % (big.shift_xy.median(), int(big.frozen.sum())))
print(big.sort_values("n_wrong", ascending=False).head(15).round(2).to_string())
print("\nfrozen transitions:", int(tr.frozen.sum()))
