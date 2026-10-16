#!/usr/bin/env python
"""Build H: HOCT similarity veto, fast path (D69-D72) -- appended after E+, before J2.

    python scripts/build_fusion_h.py --base e-base      -> work/submit_fusion_h-e-base

HOCT general_v0 (royerlab) is run over the stack's final nodes the way sjlee101's veto does
(3-um spheres, raw frames as intensity, max_delta_t 1, tiles (5,32,128,128)) but WITHOUT
skimage regionprops and WITHOUT the SCIP ILP: node features come from bincount over the painted
volume (identical candidate sets, |dsim| < 0.012 on the bed) and the veto reads the model's
parental similarity p(a -> b | b) directly. A single-child edge of the stack is dropped when
sim < 0.3. On the 87 GT films: +0.0013 over E+ (44b6 +0.0006, 6bba +0.0014; TP -20 / FP -123;
0.2% of edges), monotone in tau up to 0.3; nine tenths of it sits at jump/frozen transitions.
Kaggle datasets needed: sjlee101/biohub-hoct-020-wheels, musculer/biohub-hoct-general-v0-official.
Deadline-guarded (PID-1 age, as sjlee101): videos after the deadline pass through untouched.
Guarded by fusion_guard: any failure restores submission_before_H.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fusion_guard import guard_cell  # noqa: E402

H_CELL = r'''
# =====================================================================
# H: HOCT similarity veto -- fast path, no ILP (appended cell; D69-D72, tau 0.3)
# =====================================================================
import os as _h_os, sys as _h_sys, json as _h_json, time as _h_time, glob as _h_glob, math as _h_math, subprocess as _h_sp, importlib as _h_il
from pathlib import Path as _h_Path
import numpy as _h_np
import pandas as _h_pd

_H_T0 = _h_time.time()
_H_TAU = float(_h_os.environ.get("BIOHUB_H_TAU", 0.3))
_H_DEADLINE_H = float(_h_os.environ.get("BIOHUB_H_DEADLINE_H", 10.25))   # notebook hours after which videos pass through
_H_FALLBACK_BUDGET_S = float(_h_os.environ.get("BIOHUB_H_BUDGET_S", 4500))  # when /proc is unreadable: 75 min for the cell
_H_SCALE = (1.625, 0.40625, 0.40625); _H_RADIUS = 3.0
_H_TILE, _H_OVERLAP = (5, 32, 128, 128), (1, 8, 16, 16)
_H_DIST, _H_NN, _H_DT = 300.0, 5, 1


def _h_proc_age(pid):
    try:
        st = open(f"/proc/{pid}/stat").read(); ticks = int(st[st.rindex(")") + 2:].split()[19])
        up = float(open("/proc/uptime").read().split()[0]); return up - ticks / _h_os.sysconf("SC_CLK_TCK")
    except Exception:
        return None


def _h_elapsed():
    a = _h_proc_age("self")
    if a is not None:
        b = _h_proc_age(1)
        return b if (b is not None and a <= b <= a + 3600.0) else a
    return None


def _h_over_deadline():
    e = _h_elapsed()
    if e is None: return _h_time.time() - _H_T0 > _H_FALLBACK_BUDGET_S
    return e > _H_DEADLINE_H * 3600.0


def _h_find(pattern):
    hits = sorted(set(sum((_h_glob.glob(f"/kaggle/input/{d}{pattern}") for d in ("", "*/", "*/*/", "*/*/*/")), [])))
    return hits[0] if hits else None


try:
    import hoct as _h_hoct
except Exception:
    _h_wheel = _h_find("hoct-0.2.0-py3-none-any.whl")
    if _h_wheel is None: raise SystemExit("H: hoct wheel not found; untouched")
    _h_sp.run([_h_sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", "--find-links", _h_os.path.dirname(_h_wheel),
               "hoct==0.2.0", "spatial-graph==0.1.1", "pooch==1.9.0"], check=True)
    _h_il.invalidate_caches(); import hoct as _h_hoct
import torch as _h_torch, polars as _h_pl, tracksdata as _h_td
from hoct import load_model as _h_load_model
from hoct.features.features import add_border_dist as _h_add_border, add_delta_t as _h_add_dt
from hoct._api import _create_dataset as _h_make_ds
import hoct.inference._predict as _h_P
from tracksdata.functional import TilingScheme as _h_Tiling
from scipy.spatial import cKDTree as _h_KD

_h_weights = _h_os.environ.get("BIOHUB_HOCT_WEIGHTS") or _h_find("general_v0.pt")
if not _h_weights or not _h_os.path.exists(_h_weights): raise SystemExit("H: general_v0.pt not found; untouched")
_H_DEV = "cuda" if _h_torch.cuda.is_available() else "cpu"
_h_model = _h_load_model(_h_weights, device=_H_DEV)
print(f"H veto: hoct {_h_hoct.__version__} general_v0 on {_H_DEV}, tau={_H_TAU}, deadline {_H_DEADLINE_H} h (elapsed now {(_h_elapsed() or -1)/3600:.2f} h)", flush=True)

_h_cands = [_h_Path("/kaggle/input/competitions/biohub-cell-tracking-during-development/test"),
            _h_Path("/kaggle/input/biohub-cell-tracking-during-development/test"), _h_Path("data/test")]
if not any(p.exists() for p in _h_cands):
    _h_cands += [_h_Path(d) for d in sorted(_h_glob.glob("/kaggle/input/**/test", recursive=True)) if _h_glob.glob(_h_os.path.join(d, "*.zarr"))]
_H_TEST = next((p for p in _h_cands if p.exists()), None)
_H_SUB = _h_Path("/kaggle/working/submission.csv") if _h_Path("/kaggle/working").exists() else _h_Path("submission.csv")
if _H_TEST is None or not _H_SUB.exists(): raise SystemExit(f"H: test dir {_H_TEST} / submission {_H_SUB} missing")
_h_df = _h_pd.read_csv(_H_SUB); _h_df.to_csv(_H_SUB.with_name("submission_before_H.csv"), index=False)

_h_arr_cache = {}
def _h_read_frame(zp, t, meta):
    try:
        import blosc2 as _h_blosc2
        shape = tuple(int(v) for v in meta["shape"]); dtype = _h_np.dtype(meta["data_type"])
        raw = (zp / "0" / "c" / str(t) / "0" / "0" / "0").read_bytes()
        arr = _h_np.frombuffer(_h_blosc2.decompress(raw), dtype=dtype)
        if arr.size == int(_h_np.prod(shape[1:])): return arr.reshape(shape[1:])
    except Exception:
        pass
    import zarr as _h_zarr
    if str(zp) not in _h_arr_cache:
        _h_arr_cache.clear()
        try: _h_arr_cache[str(zp)] = _h_zarr.open_array(str(zp / "0"), mode="r")
        except Exception: _h_arr_cache[str(zp)] = _h_zarr.open_group(str(zp), mode="r")["0"]
    return _h_np.asarray(_h_arr_cache[str(zp)][t])


def _h_video_meta(zp):
    try:
        m = _h_json.loads((zp / "0" / "zarr.json").read_text()); return {"shape": [int(v) for v in m["shape"]], "data_type": m["data_type"]}
    except Exception:
        import zarr as _h_zarr
        try: a = _h_zarr.open_array(str(zp / "0"), mode="r")
        except Exception: a = _h_zarr.open_group(str(zp), mode="r")["0"]
        return {"shape": [int(v) for v in a.shape], "data_type": str(a.dtype)}


def _h_paint(det, shape):
    T, Z, Y, X = shape; lab = _h_np.zeros(shape, dtype=_h_np.int16)
    sz, sy, sx = _H_SCALE; rz, ry, rx = (int(_h_math.ceil(_H_RADIUS / s)) for s in _H_SCALE); r2 = _H_RADIUS ** 2
    t_all = det[:, 0].astype(int)
    for t in range(T):
        rows = det[t_all == t]
        if len(rows) > 32000: raise RuntimeError(f"frame {t}: {len(rows)} nodes exceed int16 labels")
        best = _h_np.full((Z, Y, X), _h_np.inf, dtype=_h_np.float32); L = lab[t]
        for k, (_, cz, cy, cx) in enumerate(rows, start=1):
            z0, z1 = max(0, int(_h_math.floor(cz)) - rz), min(Z, int(_h_math.ceil(cz)) + rz + 1)
            y0, y1 = max(0, int(_h_math.floor(cy)) - ry), min(Y, int(_h_math.ceil(cy)) + ry + 1)
            x0, x1 = max(0, int(_h_math.floor(cx)) - rx), min(X, int(_h_math.ceil(cx)) + rx + 1)
            if z0 >= z1 or y0 >= y1 or x0 >= x1: continue
            zz = (_h_np.arange(z0, z1) - cz) * sz; yy = (_h_np.arange(y0, y1) - cy) * sy; xx = (_h_np.arange(x0, x1) - cx) * sx
            d2 = (zz[:, None, None] ** 2 + yy[None, :, None] ** 2 + xx[None, None, :] ** 2).astype(_h_np.float32)
            sb = best[z0:z1, y0:y1, x0:x1]; hit = (d2 <= r2) & (d2 < sb); sb[hit] = d2[hit]; L[z0:z1, y0:y1, x0:x1][hit] = k
    return lab


def _h_norm(img, uq=0.999):
    img = _h_np.asarray(img, dtype=_h_np.float32); lo = img.min(); hi = _h_np.quantile(img, uq)
    return (img - lo) / (hi - lo + 1e-7)


def _h_frame_feats(lab, img, K):
    flat = lab.ravel().astype(_h_np.int64); sel = flat > 0; ids = flat[sel]; vals = img.ravel()[sel].astype(_h_np.float64)
    Z, Y, X = lab.shape; idx = _h_np.nonzero(sel)[0]
    zz = (idx // (Y * X)).astype(_h_np.float64); yy = ((idx // X) % Y).astype(_h_np.float64); xx = (idx % X).astype(_h_np.float64)
    cnt = _h_np.bincount(ids, minlength=K + 1)[1:].astype(_h_np.float64)
    bc = lambda w: _h_np.bincount(ids, weights=w, minlength=K + 1)[1:]
    ok = cnt > 0; cs = _h_np.where(ok, cnt, 1.0)
    cz, cy, cx = bc(zz) / cs, bc(yy) / cs, bc(xx) / cs
    s1 = bc(vals); s2 = bc(vals * vals); mean = s1 / cs; var = _h_np.maximum(s2 / cs - mean * mean, 0.0)
    imin = _h_np.full(K + 1, _h_np.inf); imax = _h_np.full(K + 1, -_h_np.inf); _h_np.minimum.at(imin, ids, vals); _h_np.maximum.at(imax, ids, vals)
    dz, dy, dx = zz - cz[ids - 1], yy - cy[ids - 1], xx - cx[ids - 1]
    mu = {k: bc(v) for k, v in (("zz", dz * dz), ("yy", dy * dy), ("xx", dx * dx), ("zy", dz * dy), ("zx", dz * dx), ("yx", dy * dx))}
    it = _h_np.zeros((K, 3, 3))
    it[:, 0, 0] = (mu["yy"] + mu["xx"]) / cs; it[:, 1, 1] = (mu["zz"] + mu["xx"]) / cs; it[:, 2, 2] = (mu["zz"] + mu["yy"]) / cs
    it[:, 0, 1] = it[:, 1, 0] = -mu["zy"] / cs; it[:, 0, 2] = it[:, 2, 0] = -mu["zx"] / cs; it[:, 1, 2] = it[:, 2, 1] = -mu["yx"] / cs
    return ok, cz, cy, cx, cnt, mean, _h_np.sqrt(var), imin[1:], imax[1:], it


def _h_similarities(det, ids, volume):
    """{(src_id, dst_id): p(src -> dst | dst)} for HOCT's candidate edges over the stack's nodes."""
    labels = _h_paint(det, volume.shape)
    g = _h_td.graph.InMemoryGraph()
    for k in ("z", "y", "x", "equivalent_diameter_area", "intensity_min", "intensity_max", "intensity_mean", "intensity_std"):
        g.add_node_attr_key(k, _h_pl.Float64, 0.0)
    g.add_node_attr_key("inertia_tensor", _h_pl.Array(_h_pl.Float64, (3, 3)), _h_np.zeros((3, 3)))
    T = labels.shape[0]; t_all = det[:, 0].astype(int); order = []
    for t in range(T):
        rows = _h_np.where(t_all == t)[0]; K = len(rows)
        if K == 0: continue
        ok, cz, cy, cx, cnt, mean, std, imin, imax, it = _h_frame_feats(labels[t], _h_norm(volume[t]), K)
        nodes = []
        for k in _h_np.where(ok)[0]:
            nodes.append({"t": t, "z": float(cz[k]), "y": float(cy[k]), "x": float(cx[k]),
                          "equivalent_diameter_area": float((6.0 * cnt[k] / _h_math.pi) ** (1.0 / 3.0)),
                          "intensity_min": float(imin[k]), "intensity_max": float(imax[k]), "intensity_mean": float(mean[k]), "intensity_std": float(std[k]),
                          "inertia_tensor": it[k]})
            order.append(int(rows[k]))
        g.bulk_add_nodes(nodes)
    del labels
    with _h_td.options.Options(n_workers=1):
        _h_td.edges.DistanceEdges(distance_threshold=_H_DIST, n_neighbors=_H_NN, delta_t=_H_DT, neighbors_per_frame=True).add_edges(g)
        _h_add_dt(g); _h_add_border(g, volume.shape, was_2d=False)
    g.metadata.update(distance_threshold=_H_DIST, n_neighbors=_H_NN, delta_t=_H_DT, scale=(1.0, *_H_SCALE), was_2d=False)
    ds = _h_make_ds(g, _h_Tiling(tile_shape=_H_TILE, overlap_shape=_H_OVERLAP))
    _h_orig = _h_P.solve_tracking; _h_P.solve_tracking = lambda graph, config, return_solution=True: None
    try:
        with _h_torch.inference_mode():
            _h_P.model_predict(_h_model, ds, return_solution=False)
    finally:
        _h_P.solve_tracking = _h_orig
    ea = g.edge_attrs(attr_keys=["similarity"]); order = _h_np.asarray(order)
    a = ids[order[ea["source_id"].to_numpy()]]; b = ids[order[ea["target_id"].to_numpy()]]; s = ea["similarity"].to_numpy().astype(float)
    out = {}
    for x, y, v in zip(a.tolist(), b.tolist(), s.tolist()): out[(int(x), int(y))] = v
    return out


_h_rows, _h_stats = [], []; _h_done = _h_skipped = _h_failed = 0
for _h_ds, _h_g in _h_df.groupby("dataset", sort=False):
    _h_nodes = _h_g[_h_g.row_type == "node"]; _h_edges = _h_g[_h_g.row_type == "edge"]
    _h_rows.append(_h_nodes)
    if len(_h_edges) == 0 or len(_h_nodes) < 10: _h_rows.append(_h_edges); continue
    if _h_over_deadline():
        _h_rows.append(_h_edges); _h_skipped += 1; continue
    _h_t1 = _h_time.time()
    try:
        _h_zp = _H_TEST / f"{_h_ds}.zarr"; _h_meta = _h_video_meta(_h_zp); _h_T = int(_h_meta["shape"][0])
        _h_vol = _h_np.stack([_h_read_frame(_h_zp, t, _h_meta) for t in range(_h_T)], axis=0)
        _h_ids = _h_nodes.node_id.to_numpy().astype(int)
        _h_det = _h_nodes[["t", "z", "y", "x"]].to_numpy(float)
        _h_sim = _h_similarities(_h_det, _h_ids, _h_vol); del _h_vol
        _h_src = _h_edges.source_id.to_numpy().astype(int); _h_dst = _h_edges.target_id.to_numpy().astype(int)
        _h_outdeg = _h_pd.Series(_h_src).value_counts(); _h_single = _h_pd.Series(_h_src).map(_h_outdeg).to_numpy() < 2
        _h_s = _h_np.array([_h_sim.get((int(a), int(b)), 0.0) for a, b in zip(_h_src, _h_dst)])
        _h_keep = (~_h_single) | (_h_s >= _H_TAU)
        _h_rows.append(_h_edges[_h_keep]); _h_done += 1
        _h_stats.append((_h_ds, len(_h_edges), int((~_h_keep).sum()), len(_h_sim)))
        print(f"  H {_h_ds}: {len(_h_nodes)} nodes, {len(_h_edges)} edges, {len(_h_sim)} candidates, removed {int((~_h_keep).sum())} ({_h_time.time()-_h_t1:.0f}s)", flush=True)
        if _H_DEV == "cuda": _h_torch.cuda.empty_cache()
    except Exception as _h_exc:
        _h_rows.append(_h_edges); _h_failed += 1
        print(f"  H {_h_ds}: FAILED ({type(_h_exc).__name__}: {str(_h_exc)[:120]}); edges kept", flush=True)
        if _H_DEV == "cuda": _h_torch.cuda.empty_cache()

_h_out = _h_pd.concat(_h_rows, ignore_index=True).drop(columns=["id"], errors="ignore")
_h_out.insert(0, "id", _h_np.arange(len(_h_out)))
_h_out.to_csv(_H_SUB, index=False)
print(f"H veto: {_h_done} videos vetoed, {_h_skipped} skipped on deadline, {_h_failed} failed (kept), "
      f"{sum(s[1] for s in _h_stats):,} edges seen, removed {sum(s[2] for s in _h_stats):,}, {_h_time.time()-_H_T0:.0f}s", flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="e-base")
    args = ap.parse_args()
    src_dir = ROOT / ("work/submit_fusion" if args.base == "base" else f"work/submit_fusion_{args.base}")
    src_nb = src_dir / f"biohub-fusion-{args.base}.ipynb"
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    cell_src = guard_cell(H_CELL, "H")
    compile(cell_src, "<H cell>", "exec")
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_src.splitlines(keepends=True)})
    name = f"h-{args.base}"
    out_dir = ROOT / f"work/submit_fusion_{name}"; out_dir.mkdir(exist_ok=True)
    out_nb = out_dir / f"biohub-fusion-{name}.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{name}"; meta["title"] = f"Biohub fusion {name}"; meta["code_file"] = out_nb.name
    for d in ("sjlee101/biohub-hoct-020-wheels", "musculer/biohub-hoct-general-v0-official"):
        if d not in meta["dataset_sources"]: meta["dataset_sources"].append(d)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "_h_cell_local.py").write_text(cell_src, encoding="utf-8")
    print(f"built {out_nb.relative_to(ROOT)} ({len(nb['cells'])} cells); datasets {meta['dataset_sources']}")


if __name__ == "__main__":
    main()
