#!/usr/bin/env python
"""Build C: a fusion variant plus our per-sample selector as its final cell.

The public stack is 380 identical forks; the private split re-orders them by
noise. The one structural difference available is a second net under the
learned detector: read the stack's own output through our monitors, and for a
sample where that detector has plainly failed, replace its rows with our DoG
pipeline's. The selector fires only on gross failure, so on a normal hidden set
it fires ~never and C scores exactly what its base scores; it pays only in the
case the base cannot see.

Constraints, all measured:
  * the base's hidden rerun is ~9 h of the 12 h limit, so the appended cell has
    a hard budget of ~1 h: DoG detection on every 10th frame for the count
    (~0.2 s/frame on a T4 -> ~7 min for 199 videos) plus our full pipeline only
    on flagged samples (~61 s each);
  * our code is exec'd in its own namespace, never into their globals.

Selector. Default mode 'catastrophe' (2026-09-15): flag only < 3 edges or < 50% of
frames carrying a node. The 'full' mode below fired on 6 of 87 GT training films
and our replacement scored lower on every one, so it is kept for the record only.

Full-mode selector (superseded):
  r = their nodes / (our DoG count on sampled frames x 10)
      flag if r < 0.40 or r > 1.60      (in-sample band on the four stubs: 0.71-0.99)
  flag if the sample has < 3 edges, or fewer than 50% of frames carry any node
  flag if >= 5 consecutive frames hold < 20% of the sample's median nodes/frame

    python scripts/build_fusion_c.py --base stack3      # appends C to that variant
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import build_code  # noqa: E402  -- the same inliner our notebook uses
from fusion_guard import guard_cell  # noqa: E402

C_CELL = r'''
# =====================================================================
# C: our per-sample selector under the learned detector (appended cell)
# =====================================================================
import os as _c_os, sys as _c_sys, time as _c_time, json as _c_json, glob as _c_glob
from pathlib import Path as _c_Path
import numpy as _c_np
import pandas as _c_pd

_C_T0 = _c_time.time()
_C_BUDGET_S = float(_c_os.environ.get("BIOHUB_C_BUDGET_S", 3600))
_C_R_LO, _C_R_HI = 0.40, 1.60
# "catastrophe": fire only on an empty or crashed output (< 3 edges, < 50% of frames with a node).
# The count-ratio and collapse flags fired on 6 of 87 GT training films and our replacement
# scored lower on every one (D48 run, 2026-09-15), so they are off in this mode.
_C_MODE = "__C_MODE__"
# On Kaggle a frame read from the mounted zarr costs ~3 s (122 s for four stubs at
# ten frames each), so the DoG-count scan samples THREE frames per video and the
# CSV-only signals run first over every video, unconditionally.
_C_N_FRAMES = 3

# our pipeline, exec'd into its own namespace so nothing collides with the stack's globals
_C_NS = {}
exec(_C_OUR_CODE, _C_NS)
_c_cfg = _C_NS["TrackConfig"]()
_c_cfg.device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
print(f"C selector: our detector={_c_cfg.detector} gap={_c_cfg.gap_close_spacing_ratio}@k{_c_cfg.gap_max} "
      f"min_span={_c_cfg.min_track_span}  device={_c_cfg.device}", flush=True)

_c_cands = [_c_Path("/kaggle/input/competitions/biohub-cell-tracking-during-development/test"),
            _c_Path("/kaggle/input/biohub-cell-tracking-during-development/test"),
            _c_Path("data/test")]
# the recursive glob walks every chunk directory of every mounted video (~2 min on the
# visible run, ~4 min on the hidden rerun); it is the fallback only, never the first choice
if not any(p.exists() for p in _c_cands):
    _c_cands += [_c_Path(d) for d in sorted(_c_glob.glob("/kaggle/input/**/test", recursive=True))
                 if _c_glob.glob(_c_os.path.join(d, "*.zarr"))]
_C_TEST = next((p for p in _c_cands if p.exists()), None)
_C_SUB = _c_Path("/kaggle/working/submission.csv") if _c_Path("/kaggle/working").exists() else _c_Path("submission.csv")
if _C_TEST is None or not _C_SUB.exists():
    raise SystemExit(f"C: test dir {_C_TEST} / submission {_C_SUB} missing")

_c_df = _c_pd.read_csv(_C_SUB)
_c_df.to_csv(_C_SUB.with_name("submission_before_C.csv"), index=False)
_c_samples = {s.name: s for s in _C_NS["list_samples"](_C_TEST)}
_c_flag, _c_report = [], []
# ---- pass 1: CSV-only signals, every video, no image reads -------------------
_c_csv_why = {}
for _c_ds, _c_g in _c_df.groupby("dataset"):
    _c_nodes = _c_g[_c_g.row_type == "node"]; _c_edges = _c_g[_c_g.row_type == "edge"]
    _c_s = _c_samples.get(_c_ds)
    if _c_s is None:
        continue
    # T from the array's own zarr.json -- one small file. zarr.open_group on the
    # Kaggle mount cost ~45 s per video cold (a directory listing over the chunk
    # tree), which made pass 1 179 s for four stubs; this is milliseconds.
    try:
        _c_T = int(_c_json.load(open(_c_Path(_c_s.zarr_path) / "0" / "zarr.json"))["shape"][0])
    except Exception:
        try:
            import zarr as _c_zarr
            _c_T = int(_c_zarr.open_group(str(_c_s.zarr_path), mode="r")["0"].shape[0])
        except Exception:
            _c_T = int(_c_nodes.t.max()) + 1 if len(_c_nodes) else 0     # last resort: the stack's own frame range
    _c_per_t = _c_nodes.groupby("t").size().reindex(range(_c_T), fill_value=0).to_numpy()
    _c_med = float(_c_np.median(_c_per_t[_c_per_t > 0])) if (_c_per_t > 0).any() else 0.0
    _c_low = _c_per_t < 0.2 * _c_med
    _c_run = 0; _c_maxrun = 0
    for _c_v in _c_low:
        _c_run = _c_run + 1 if _c_v else 0
        _c_maxrun = max(_c_maxrun, _c_run)
    _c_why = []
    if len(_c_edges) < 3: _c_why.append(f"{len(_c_edges)} edges")
    if float((_c_per_t > 0).mean()) < 0.5: _c_why.append(f"{float((_c_per_t > 0).mean()):.0%} of frames have nodes")
    if _C_MODE != "catastrophe" and _c_maxrun >= 5: _c_why.append(f"{_c_maxrun}-frame collapse")
    _c_csv_why[_c_ds] = (_c_why, _c_maxrun, len(_c_nodes), _c_T)
print(f"C pass 1 (csv-only): {len(_c_csv_why)} videos, {sum(1 for w in _c_csv_why.values() if w[0])} flagged, "
      f"{_c_time.time()-_C_T0:.0f}s", flush=True)
# ---- pass 2: DoG count on a few frames, budget-capped ------------------------
for _c_ds, (_c_why0, _c_maxrun, _c_n_nodes, _c_T) in _c_csv_why.items():
    _c_why = list(_c_why0)
    _c_r = float("nan")
    if _C_MODE != "catastrophe" and _c_time.time() - _C_T0 < _C_BUDGET_S * 0.6:
        _c_s = _c_samples[_c_ds]
        import zarr as _c_zarr
        _c_arr = _c_zarr.open_array(str(_c_Path(_c_s.zarr_path) / "0"), mode="r")   # no group listing
        _c_ts = sorted({0, _c_T // 2, _c_T - 1})[: _C_N_FRAMES]
        _c_n_dog = 0
        for _c_t in _c_ts:
            _c_vol = _C_NS["read_frame"](_c_arr, _c_t)
            _c_det = _C_NS["detect_frame"](_c_vol, _c_cfg.sigmas_um, device=_c_cfg.device,
                                           nms_radius_um=_c_cfg.nms_radius_um,
                                           response_quantile=_c_cfg.response_quantile,
                                           top_k=_c_cfg.top_k, max_detections=_c_cfg.max_detections,
                                           peak_mode=_c_cfg.peak_mode, threshold_basis=_c_cfg.threshold_basis,
                                           subvoxel=_c_cfg.subvoxel)
            _c_n_dog += len(_c_det.zyx)
        _c_n_dog_est = _c_n_dog * (_c_T / max(len(_c_ts), 1))
        _c_r = _c_n_nodes / max(_c_n_dog_est, 1.0)
        if _c_r < _C_R_LO or _c_r > _C_R_HI: _c_why.append(f"count ratio {_c_r:.2f}")
    _c_report.append((_c_ds, _c_n_nodes, int(_c_n_dog_est) if _c_r == _c_r else -1, _c_r, _c_maxrun, _c_why))
    if _c_why:
        _c_flag.append(_c_ds)

_c_scanned = sum(1 for x in _c_report if x[3] == x[3])
print(f"C monitor: {len(_c_report)} videos, DoG-count scan on {_c_scanned}, {_c_time.time()-_C_T0:.0f}s; flagged {len(_c_flag)}", flush=True)
for _c_ds, _c_n, _c_nd, _c_r, _c_mr, _c_why in _c_report:
    if _c_why or len(_c_report) <= 8:
        _c_rs = f"{_c_r:.2f}" if _c_r == _c_r else "n/a"
        print(f"  {_c_ds}: theirs {_c_n} ours~{_c_nd} r={_c_rs} collapse={_c_mr}  {'FLAG: ' + '; '.join(_c_why) if _c_why else 'ok'}", flush=True)

_c_replaced = 0
for _c_ds in _c_flag:
    if _c_time.time() - _C_T0 > _C_BUDGET_S:
        print("C: budget exhausted; remaining flagged samples keep the base rows", flush=True); break
    _c_t1 = _c_time.time()
    try:
        _c_gph = _C_NS["track_sample"](_c_samples[_c_ds].zarr_path, _c_cfg)
    except Exception as _c_e:
        print(f"  {_c_ds}: our pipeline failed ({type(_c_e).__name__}); base rows kept", flush=True); continue
    if _c_gph.num_edges == 0:
        print(f"  {_c_ds}: our pipeline produced no edges; base rows kept", flush=True); continue
    _c_df = _c_df[_c_df.dataset != _c_ds]
    _c_nid = _c_np.arange(1, _c_gph.num_nodes + 1)
    _c_nrows = _c_pd.DataFrame({"dataset": _c_ds, "row_type": "node", "node_id": _c_nid,
                                "t": _c_gph.tzyx[:, 0].astype(int), "z": _c_np.rint(_c_gph.tzyx[:, 1]).astype(int),
                                "y": _c_np.rint(_c_gph.tzyx[:, 2]).astype(int), "x": _c_np.rint(_c_gph.tzyx[:, 3]).astype(int),
                                "source_id": -1, "target_id": -1})
    _c_erows = _c_pd.DataFrame({"dataset": _c_ds, "row_type": "edge", "node_id": -1, "t": -1, "z": -1, "y": -1, "x": -1,
                                "source_id": _c_gph.edges[:, 0] + 1, "target_id": _c_gph.edges[:, 1] + 1})
    _c_df = _c_pd.concat([_c_df, _c_nrows, _c_erows], ignore_index=True)
    _c_replaced += 1
    print(f"  {_c_ds}: replaced with ours ({_c_gph.num_nodes} nodes, {_c_gph.num_edges} edges, {_c_time.time()-_c_t1:.0f}s)", flush=True)

_c_df = _c_df.drop(columns=["id"], errors="ignore")
_c_df.insert(0, "id", _c_np.arange(len(_c_df)))
_c_df.to_csv(_C_SUB, index=False)
print(f"C: wrote {_C_SUB} -- {_c_replaced} sample(s) replaced, {len(_c_df):,} rows, {_c_time.time()-_C_T0:.0f}s total", flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base", help="fusion variant stem: base, stack3, ...")
    ap.add_argument("--mode", default="catastrophe", choices=["catastrophe", "full"],
                    help="catastrophe (default): flag only < 3 edges or < 50%% of frames with nodes; "
                         "full: also the count-ratio and collapse flags (false alarms on 6/87 GT films)")
    args = ap.parse_args()
    if args.base == "base":
        src_nb = ROOT / "work/submit_fusion/biohub-fusion-base.ipynb"
        src_meta = ROOT / "work/submit_fusion/kernel-metadata.json"
    else:
        src_nb = ROOT / f"work/submit_fusion_{args.base}/biohub-fusion-{args.base}.ipynb"
        src_meta = ROOT / f"work/submit_fusion_{args.base}/kernel-metadata.json"
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    our_code = build_code()
    cell_src = "_C_OUR_CODE = " + repr(our_code) + "\n" + guard_cell(C_CELL.replace("__C_MODE__", args.mode), "C")
    compile(cell_src, "<C cell>", "exec")
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                        "outputs": [], "source": cell_src.splitlines(keepends=True)})
    name = f"c-{args.base}"
    out_dir = ROOT / f"work/submit_fusion_{name}"
    out_dir.mkdir(exist_ok=True)
    out_nb = out_dir / f"biohub-fusion-{name}.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads(src_meta.read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{name}"
    meta["title"] = f"Biohub fusion {name}"
    meta["code_file"] = out_nb.name
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    # a local script of just the C cell, for running against a saved submission.csv
    (out_dir / "_c_cell_local.py").write_text(cell_src, encoding="utf-8")
    print(f"built {out_nb.relative_to(ROOT)}: {len(nb['cells'])} cells (base {args.base} + C, mode={args.mode}); "
          f"our inlined code {len(our_code.splitlines())} lines; local cell script alongside")


if __name__ == "__main__":
    main()
