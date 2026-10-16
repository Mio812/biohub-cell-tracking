#!/usr/bin/env python
"""Build E: edge consensus -- our linker as a second opinion on the stack's edges.

The one externally validated out-of-sample gain on this lineage that never showed
on the public split: an edge-consensus veto (sjlee101, HOCT over the stack's
final nodes, +0.0040 [+0.0006, +0.0058] on a 20-video holdout, 0.000 public).
HOCT costs 15 h; our linker costs seconds. It runs on POSITIONS ONLY -- the
consensus-motion pass needs no images -- so this cell reads no frames at all.

For every video: take the stack's final nodes per frame, link consecutive frames
with our shipping linker (spacing-ratio gate, consensus k = 12, no phase
correlation), and keep the stack's edge only if we would have drawn it too.
Division edges (a source with two children) are never vetoed: the stack's
division channel is worth 0.020 on the board and the metric's division term is
what a second daughter edge feeds.

Registered before the read: expected public ≈ base (their holdout said the
gain is out-of-sample); ship it only if public ≥ base − 0.001 AND the local
removal rate on the stubs is a light veto (≤ 5% of edges), since a heavy veto
would have shown on the board.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import build_code  # noqa: E402
from fusion_guard import guard_cell  # noqa: E402

E_CELL = r'''
# =====================================================================
# E: edge consensus -- our linker's opinion on the stack's edges (appended)
# =====================================================================
import os as _e_os, time as _e_time
from pathlib import Path as _e_Path
import numpy as _e_np
import pandas as _e_pd

_E_T0 = _e_time.time()
_E_NS = {}
exec(_E_OUR_CODE, _E_NS)
_e_cfg = _E_NS["TrackConfig"]()
_e_link = _E_NS["link_frames"]; _e_cKDTree = _E_NS["cKDTree"]; _e_SCALE_ARR = _E_NS["SCALE_ARR"]
print(f"E consensus: our linker gate ratio={_e_cfg.link_gate_spacing_ratio} bounds={_e_cfg.link_gate_bounds_um} "
      f"consensus_k={_e_cfg.consensus_k} passes={_e_cfg.consensus_passes}", flush=True)

_E_SUB = _e_Path("/kaggle/working/submission.csv") if _e_Path("/kaggle/working").exists() else _e_Path("submission.csv")
_e_df = _e_pd.read_csv(_E_SUB)
_e_df.to_csv(_E_SUB.with_name("submission_before_E.csv"), index=False)

_e_keep_rows = []
_e_stats = []
for _e_ds, _e_g in _e_df.groupby("dataset", sort=False):
    _e_nodes = _e_g[_e_g.row_type == "node"]
    _e_edges = _e_g[_e_g.row_type == "edge"]
    _e_keep_rows.append(_e_nodes)
    if len(_e_edges) == 0:
        continue
    _e_pos = _e_nodes.set_index("node_id")[["t", "z", "y", "x"]]
    _e_by_t = {int(t): grp for t, grp in _e_pos.groupby("t")}
    _e_ours = set()
    for _e_t in sorted(_e_by_t):
        if _e_t + 1 not in _e_by_t:
            continue
        _e_A = _e_by_t[_e_t]; _e_B = _e_by_t[_e_t + 1]
        _e_a = _e_A[["z", "y", "x"]].to_numpy(float); _e_b = _e_B[["z", "y", "x"]].to_numpy(float)
        if len(_e_a) == 0 or len(_e_b) == 0:
            continue
        _e_gate = _e_cfg.max_link_dist_um
        if _e_cfg.link_gate_spacing_ratio is not None and len(_e_a) > 3:
            _e_d, _ = _e_cKDTree(_e_a * _e_SCALE_ARR).query(_e_a * _e_SCALE_ARR, k=2)
            _e_lo, _e_hi = _e_cfg.link_gate_bounds_um
            _e_gate = float(_e_np.clip(_e_cfg.link_gate_spacing_ratio * float(_e_np.median(_e_d[:, 1])), _e_lo, _e_hi))
        _e_m = _e_link(_e_a, _e_b, predicted_a=None, max_dist_um=_e_gate,
                       consensus_k=_e_cfg.consensus_k, consensus_passes=_e_cfg.consensus_passes,
                       null_cost_um=_e_cfg.null_cost_um)
        _e_ida = _e_A.index.to_numpy(); _e_idb = _e_B.index.to_numpy()
        for _e_i, _e_j in _e_m:
            _e_ours.add((int(_e_ida[_e_i]), int(_e_idb[_e_j])))
    _e_src = _e_edges.source_id.to_numpy(); _e_dst = _e_edges.target_id.to_numpy()
    _e_outdeg = _e_pd.Series(_e_src).value_counts()
    _e_is_div = _e_pd.Series(_e_src).map(_e_outdeg).to_numpy() >= 2
    _e_agree = _e_np.array([(int(s), int(d)) in _e_ours for s, d in zip(_e_src, _e_dst)])
    _e_keep = _e_agree | _e_is_div
    _e_keep_rows.append(_e_edges[_e_keep])
    # E+ (D65): where a stack edge was removed and its source is left without a successor, attach
    # our linker's own target if that node is an orphan of the stack's graph (no predecessor) and
    # still unclaimed -- 87 GT films: edge TP +16 / FP +6 over E alone, 14 films better, 6 worse by one edge.
    _e_indeg = set(int(d) for d in _e_dst)
    _e_kept_src = set(int(s) for s in _e_src[_e_keep]); _e_kept_dst = set(int(d) for d in _e_dst[_e_keep])
    _e_ours_by_src = {}
    for _e_s, _e_d in _e_ours: _e_ours_by_src.setdefault(_e_s, []).append(_e_d)
    _e_add = []
    for _e_s, _e_d in zip(_e_src[~_e_keep], _e_dst[~_e_keep]):
        _e_s = int(_e_s)
        if _e_s in _e_kept_src: continue
        for _e_b in _e_ours_by_src.get(_e_s, []):
            if _e_b not in _e_indeg and _e_b not in _e_kept_dst:
                _e_add.append((_e_s, _e_b)); _e_kept_src.add(_e_s); _e_kept_dst.add(_e_b); break
    if _e_add:
        _e_keep_rows.append(_e_pd.DataFrame({"dataset": _e_ds, "row_type": "edge", "node_id": -1, "t": -1, "z": -1, "y": -1, "x": -1,
                                             "source_id": [a for a, b in _e_add], "target_id": [b for a, b in _e_add]}))
    _e_stats.append((_e_ds, len(_e_edges), int((~_e_keep).sum()), int(_e_is_div.sum()), len(_e_ours), len(_e_add)))

_e_out = _e_pd.concat(_e_keep_rows, ignore_index=True)
_e_out = _e_out.drop(columns=["id"], errors="ignore")
_e_out.insert(0, "id", _e_np.arange(len(_e_out)))
_e_out.to_csv(_E_SUB, index=False)
_e_tot = sum(s[1] for s in _e_stats); _e_rm = sum(s[2] for s in _e_stats); _e_ad = sum(s[5] for s in _e_stats)
print(f"E consensus: {len(_e_stats)} videos, {_e_tot:,} edges, removed {_e_rm:,} ({_e_rm/max(_e_tot,1):.1%}), re-attached {_e_ad:,} (E+), "
      f"{_e_time.time()-_E_T0:.0f}s", flush=True)
for _e_ds, _e_n, _e_r, _e_dv, _e_o, _e_a in _e_stats[:8]:
    print(f"  {_e_ds}: edges {_e_n} removed {_e_r} ({_e_r/max(_e_n,1):.1%}) re-attached {_e_a} divisions kept {_e_dv} ours {_e_o}", flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="nosweep")
    args = ap.parse_args()
    src_dir = ROOT / ("work/submit_fusion" if args.base == "base" else f"work/submit_fusion_{args.base}")
    src_nb = src_dir / f"biohub-fusion-{args.base}.ipynb"
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    cell_src = "_E_OUR_CODE = " + repr(build_code()) + "\n" + guard_cell(E_CELL, "E")
    compile(cell_src, "<E cell>", "exec")
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                        "outputs": [], "source": cell_src.splitlines(keepends=True)})
    name = f"e-{args.base}"
    out_dir = ROOT / f"work/submit_fusion_{name}"; out_dir.mkdir(exist_ok=True)
    out_nb = out_dir / f"biohub-fusion-{name}.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{name}"; meta["title"] = f"Biohub fusion {name}"; meta["code_file"] = out_nb.name
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "_e_cell_local.py").write_text(cell_src, encoding="utf-8")
    print(f"built {out_nb.relative_to(ROOT)} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
