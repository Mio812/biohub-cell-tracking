#!/usr/bin/env python
"""Build J: jump-aware relink -- image-measured global shifts, compensated relink where
the stack was fooled (D55-D59). Appended after E (E vetoes with a positions-only
linker that cannot see a 12-um global jump, so it must not run after J).

    python scripts/build_fusion_j.py --base e-nosweep      -> work/submit_fusion_j-e-nosweep

The cell is self-contained (numpy, scipy, torch, blosc2 -- all in the kernel) and
guarded by fusion_guard: any failure restores submission_before_J.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fusion_guard import guard_cell  # noqa: E402

J_CELL = r'''
# =====================================================================
# J: jump-aware relink -- image-measured global shifts (appended cell; J2 = D62 v5)
# =====================================================================
import os as _j_os, json as _j_json, time as _j_time, glob as _j_glob
from collections import defaultdict as _j_dd
from pathlib import Path as _j_Path
import numpy as _j_np
import pandas as _j_pd
from scipy.ndimage import gaussian_filter as _j_gauss
from scipy.spatial import cKDTree as _j_KD

_J_T0 = _j_time.time()
_J_BUDGET_S = float(_j_os.environ.get("BIOHUB_J_BUDGET_S", 5400))      # 90 min for 199 videos, then skip
_J_SCALE = _j_np.array([1.625, 0.40625, 0.40625])
_J_MIN_SHIFT, _J_GATE, _J_MAX_AGREE = 4.0, 3.5, 0.5                     # fixed before the read (D59)
_J_GATE2, _J_RATIO = 5.0, 2.0                                          # J2 (D62 v5): second pass gate, ambiguity ratio
_J_POOL, _J_MAX_Z, _J_MAX_XY_UM = 4, 8, 24.0

try:
    import torch as _j_torch
    _J_DEV = "cuda" if _j_torch.cuda.is_available() else "cpu"
except Exception:
    _j_torch = None; _J_DEV = "cpu"
print(f"J relink (J2): min_shift={_J_MIN_SHIFT} gate={_J_GATE}/{_J_GATE2} max_agree={_J_MAX_AGREE} ratio={_J_RATIO} fft={'torch:' + _J_DEV if _j_torch else 'numpy'} budget={_J_BUDGET_S:.0f}s", flush=True)

_j_cands = [_j_Path("/kaggle/input/competitions/biohub-cell-tracking-during-development/test"),
            _j_Path("/kaggle/input/biohub-cell-tracking-during-development/test"), _j_Path("data/test")]
if not any(p.exists() for p in _j_cands):
    _j_cands += [_j_Path(d) for d in sorted(_j_glob.glob("/kaggle/input/**/test", recursive=True)) if _j_glob.glob(_j_os.path.join(d, "*.zarr"))]
_J_TEST = next((p for p in _j_cands if p.exists()), None)
_J_SUB = _j_Path("/kaggle/working/submission.csv") if _j_Path("/kaggle/working").exists() else _j_Path("submission.csv")
if _J_TEST is None or not _J_SUB.exists():
    raise SystemExit(f"J: test dir {_J_TEST} / submission {_J_SUB} missing")

_j_df = _j_pd.read_csv(_J_SUB)
_j_df.to_csv(_J_SUB.with_name("submission_before_J.csv"), index=False)


_j_arr_cache = {}
def _j_read_frame(zarr_path, t, meta):
    """The stack's own way first (raw chunk file, no group listing); on ANY failure -- a
    different chunk grid, codec or zarr version on the hidden set -- fall back to zarr itself."""
    try:
        import blosc2 as _j_blosc2
        shape = tuple(int(v) for v in meta["shape"]); dtype = _j_np.dtype(meta["data_type"])
        raw = (zarr_path / "0" / "c" / str(t) / "0" / "0" / "0").read_bytes()
        arr = _j_np.frombuffer(_j_blosc2.decompress(raw), dtype=dtype)
        if arr.size == int(_j_np.prod(shape[1:])):
            return arr.reshape(shape[1:])
    except Exception:
        pass
    import zarr as _j_zarr
    if str(zarr_path) not in _j_arr_cache:
        _j_arr_cache.clear()
        try:
            _j_arr_cache[str(zarr_path)] = _j_zarr.open_array(str(zarr_path / "0"), mode="r")
        except Exception:
            _j_arr_cache[str(zarr_path)] = _j_zarr.open_group(str(zarr_path), mode="r")["0"]
    return _j_np.asarray(_j_arr_cache[str(zarr_path)][t])


def _j_video_meta(zarr_path):
    """shape/dtype from zarr.json (v3) or, failing that, from zarr itself (any version)."""
    try:
        m = _j_json.loads((zarr_path / "0" / "zarr.json").read_text())
        return {"shape": [int(v) for v in m["shape"]], "data_type": m["data_type"]}
    except Exception:
        import zarr as _j_zarr
        try:
            a = _j_zarr.open_array(str(zarr_path / "0"), mode="r")
        except Exception:
            a = _j_zarr.open_group(str(zarr_path), mode="r")["0"]
        return {"shape": [int(v) for v in a.shape], "data_type": str(a.dtype)}


def _j_prep(v):
    Z, Y, X = v.shape; f = _J_POOL
    p = v[:, :Y // f * f, :X // f * f].astype(_j_np.float32).reshape(Z, Y // f, f, X // f, f).mean(axis=(2, 4))
    p -= p.mean(); p /= (p.std() + 1e-6)
    return p - _j_gauss(p, (2, 4, 4))


def _j_shift(pa, pb):
    """v (um) with a cell at p in frame a sitting at p + v in frame b; and the peak/zero ratio."""
    if _j_torch is not None:
        A = _j_torch.from_numpy(pa).to(_J_DEV); B = _j_torch.from_numpy(pb).to(_J_DEV)
        r = _j_torch.fft.ifftn(_j_torch.fft.fftn(B) * _j_torch.conj(_j_torch.fft.fftn(A))).real
        r = _j_torch.fft.fftshift(r).cpu().numpy()
    else:
        r = _j_np.fft.fftshift(_j_np.fft.ifftn(_j_np.fft.fftn(pb) * _j_np.conj(_j_np.fft.fftn(pa))).real)
    c = _j_np.array(r.shape) // 2
    mxy = int(round(_J_MAX_XY_UM / (_J_POOL * _J_SCALE[1])))
    win = r[c[0] - _J_MAX_Z:c[0] + _J_MAX_Z + 1, c[1] - mxy:c[1] + mxy + 1, c[2] - mxy:c[2] + mxy + 1]
    iz, iy, ix = _j_np.unravel_index(int(_j_np.argmax(win)), win.shape)
    v = _j_np.array([iz - _J_MAX_Z, (iy - mxy) * _J_POOL, (ix - mxy) * _J_POOL], float) * _J_SCALE
    zero = float(r[c[0], c[1], c[2]])
    return v, (float(win.max()) / zero if zero > 0 else float("inf"))


_j_out_rows, _j_stats = [], []
_j_n_videos = _j_df.dataset.nunique(); _j_done = 0; _j_skipped = 0
for _j_ds, _j_g in _j_df.groupby("dataset", sort=False):
    _j_nodes = _j_g[_j_g.row_type == "node"]; _j_edges = _j_g[_j_g.row_type == "edge"]
    _j_out_rows.append(_j_nodes)
    if len(_j_edges) == 0 or len(_j_nodes) < 10:
        _j_out_rows.append(_j_edges); continue
    if _j_time.time() - _J_T0 > _J_BUDGET_S:
        _j_out_rows.append(_j_edges); _j_skipped += 1; continue
    _j_zp = _j_Path(_J_TEST) / f"{_j_ds}.zarr"
    try:
        _j_meta = _j_video_meta(_j_zp)
        _j_T = int(_j_meta["shape"][0])
    except Exception as _j_e:
        print(f"  J {_j_ds}: cannot read video metadata ({type(_j_e).__name__}: {_j_e}); untouched", flush=True); _j_out_rows.append(_j_edges); continue
    # graph
    _j_nid = _j_nodes.node_id.astype(int).to_numpy(); _j_order = {int(i): k for k, i in enumerate(_j_nid)}
    _j_t = _j_nodes.t.astype(int).to_numpy(); _j_pos = _j_nodes[["z", "y", "x"]].to_numpy(float) * _J_SCALE
    _j_E = [(_j_order[int(s)], _j_order[int(d)]) for s, d in zip(_j_edges.source_id, _j_edges.target_id) if int(s) in _j_order and int(d) in _j_order]
    _j_eset = set(_j_E); _j_out = _j_dd(set); _j_in = {}
    for s, d in _j_eset: _j_out[s].add(d); _j_in[d] = s
    _j_by_t = _j_dd(list)
    for i, tt in enumerate(_j_t): _j_by_t[int(tt)].append(i)
    def _j_mutual(pa, pb, v, gate, ex_a=None, ex_b=None):
        ta = _j_KD(pa + v); tb = _j_KD(pb)
        dab, jab = tb.query(pa + v, k=2); dba, iba = ta.query(pb)
        out = []
        for ia in range(len(pa)):
            if ex_a is not None and ia in ex_a: continue
            jb = int(jab[ia, 0])
            if ex_b is not None and jb in ex_b: continue
            if dab[ia, 0] <= gate and iba[jb] == ia:
                out.append((ia, jb, float(dab[ia, 0]), float(dab[ia, 1] / max(dab[ia, 0], 1e-6))))
        return out
    def _j_replace(a, m):
        if m in _j_out[a] or len(_j_out[a]) >= 2: return 0
        for d_ in list(_j_out[a]): _j_eset.discard((a, d_)); _j_in.pop(d_, None)
        _j_out[a] = set()
        if m in _j_in:
            s0 = _j_in[m]; _j_eset.discard((s0, m)); _j_out[s0].discard(m)
        _j_eset.add((a, m)); _j_out[a].add(m); _j_in[m] = a; return 1
    # shifts over the video, then relink where the stack was fooled
    _j_n_applied = 0; _j_changed = 0; _j_n_jump = 0
    try:
        _j_prev = _j_prep(_j_read_frame(_j_zp, 0, _j_meta))
    except Exception as _j_e:
        print(f"  J {_j_ds}: cannot read frame 0 ({type(_j_e).__name__}: {_j_e}); untouched", flush=True); _j_out_rows.append(_j_edges); continue
    for _j_tt in range(_j_T - 1):
        try:
            _j_cur = _j_prep(_j_read_frame(_j_zp, _j_tt + 1, _j_meta))
        except Exception as _j_e:
            print(f"  J {_j_ds}: frame {_j_tt + 1} unreadable ({type(_j_e).__name__}); rest of video untouched", flush=True); break
        _j_v, _j_ratio = _j_shift(_j_prev, _j_cur); _j_prev = _j_cur
        if float(_j_np.linalg.norm(_j_v)) < _J_MIN_SHIFT: continue
        _j_n_jump += 1
        _j_A = _j_np.array(_j_by_t.get(_j_tt, [])); _j_B = _j_np.array(_j_by_t.get(_j_tt + 1, []))
        if len(_j_A) < 5 or len(_j_B) < 5: continue
        _j_pa, _j_pb = _j_pos[_j_A], _j_pos[_j_B]
        _j_M = _j_mutual(_j_pa, _j_pb, _j_v, _J_GATE)
        if len(_j_M) >= 5:                                   # re-estimate the shift from the matched pairs
            _j_v = _j_v + _j_np.median([_j_pb[jb] - _j_pa[ia] - _j_v for ia, jb, _, _ in _j_M], axis=0)
            _j_M = _j_mutual(_j_pa, _j_pb, _j_v, _J_GATE)
        if len(_j_M) < 5: continue
        _j_ea = {ia for ia, *_ in _j_M}; _j_eb = {jb for _, jb, *_ in _j_M}
        _j_M = _j_M + _j_mutual(_j_pa, _j_pb, _j_v, _J_GATE2, _j_ea, _j_eb)      # second pass, wider gate
        _j_agree = float(_j_np.mean([int(_j_B[jb]) in _j_out[int(_j_A[ia])] for ia, jb, *_ in _j_M]))
        if _j_agree <= _J_MAX_AGREE:                          # the stack was fooled: relink every match
            _j_n_applied += 1
            for ia, jb, *_ in _j_M: _j_changed += _j_replace(int(_j_A[ia]), int(_j_B[jb]))
        else:                                                 # collective flow the stack tracked: fix only inconsistent, unambiguous links
            _j_c = 0
            for ia, jb, dd, ratio in _j_M:
                a, m = int(_j_A[ia]), int(_j_B[jb])
                if m in _j_out[a] or ratio < _J_RATIO: continue
                _j_tgt = next(iter(_j_out[a])) if _j_out[a] else None
                if _j_tgt is not None and _j_np.linalg.norm(_j_pos[_j_tgt] - (_j_pa[ia] + _j_v)) <= _J_GATE: continue
                _j_c += _j_replace(a, m)
            _j_changed += _j_c; _j_n_applied += int(_j_c > 0)
    _j_erows = _j_pd.DataFrame({"dataset": _j_ds, "row_type": "edge", "node_id": -1, "t": -1, "z": -1, "y": -1, "x": -1,
                                "source_id": [int(_j_nid[s]) for s, d in sorted(_j_eset)], "target_id": [int(_j_nid[d]) for s, d in sorted(_j_eset)]})
    _j_out_rows.append(_j_erows); _j_done += 1
    _j_stats.append((_j_ds, _j_T, _j_n_jump, _j_n_applied, _j_changed))
    if _j_done <= 8 or _j_changed:
        print(f"  J {_j_ds}: {_j_T} frames, {_j_n_jump} jump transitions, {_j_n_applied} relinked, {_j_changed} edges changed ({_j_time.time()-_J_T0:.0f}s)", flush=True)

_j_res = _j_pd.concat(_j_out_rows, ignore_index=True)
_j_res = _j_res.drop(columns=["id"], errors="ignore"); _j_res.insert(0, "id", _j_np.arange(len(_j_res)))
_j_res.to_csv(_J_SUB, index=False)
print(f"J relink: {_j_done} videos processed, {_j_skipped} skipped on budget, {sum(s[3] for s in _j_stats)} transitions relinked, "
      f"{sum(s[4] for s in _j_stats):,} edges changed, {_j_time.time()-_J_T0:.0f}s", flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="e-nosweep")
    args = ap.parse_args()
    src_dir = ROOT / ("work/submit_fusion" if args.base == "base" else f"work/submit_fusion_{args.base}")
    src_nb = src_dir / f"biohub-fusion-{args.base}.ipynb"
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    cell_src = guard_cell(J_CELL, "J")
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_src.splitlines(keepends=True)})
    name = f"j-{args.base}"
    out_dir = ROOT / f"work/submit_fusion_{name}"; out_dir.mkdir(exist_ok=True)
    out_nb = out_dir / f"biohub-fusion-{name}.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{name}"; meta["title"] = f"Biohub fusion {name}"; meta["code_file"] = out_nb.name
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "_j_cell_local.py").write_text(cell_src, encoding="utf-8")
    print(f"built {out_nb.relative_to(ROOT)} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
