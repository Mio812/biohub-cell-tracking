#!/usr/bin/env python
"""Build M: parent-centric mitosis detector -> second-daughter forks (D79). Appended after J2, before C.

    python scripts/build_fusion_m.py --base j-e-base      -> work/submit_fusion_m-j-e-base

A small 3D CNN (3 frames x 9 z x 29 x 29 voxels around a node -- 41 x 41 for the wide field of D84, dataset v5 --; trained on the 148 annotated dividing
parents of the 87 GT films, cross-embryo AUC 0.85-0.89, precision 0.36-0.50 at recall 0.3 among
annotated cells) scores every single-child node that has an orphan at t+1 within 12 um with a sister
distance of 4-16 um to the linked child; a node scoring >= theta gets its nearest such orphan as a
second daughter. On the 87 GT films after E+ -> J2: theta 0.9 = +0.0061 (44b6 +0.0030, 6bba +0.0067;
div TP +14 / FP +11; artefact-free reading +0.0064); projected +0.004 on the hidden film mix.
Weights dataset: yuyizhu/biohub-mitosis-v1 (mitosis_all_s*.pt, config.json with theta).
Guarded by fusion_guard: any failure restores submission_before_M.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fusion_guard import guard_cell  # noqa: E402

M_CELL = r'''
# =====================================================================
# M: mitosis detector -> second-daughter forks (appended cell; D79)
# =====================================================================
import os as _m_os, json as _m_json, time as _m_time, glob as _m_glob
from collections import defaultdict as _m_dd
from pathlib import Path as _m_Path
import numpy as _m_np
import pandas as _m_pd
import torch as _m_torch, torch.nn as _m_nn
from scipy.spatial import cKDTree as _m_KD

_M_T0 = _m_time.time()
_M_SCALE = _m_np.array([1.625, 0.40625, 0.40625])
_M_R, _M_SMIN, _M_SMAX = 12.0, 4.0, 16.0
_M_RZ, _M_RXY = __RZ__, __RXY__
_M_DEADLINE_H = float(_m_os.environ.get("BIOHUB_M_DEADLINE_H", 11.0))
_M_FALLBACK_BUDGET_S = float(_m_os.environ.get("BIOHUB_M_BUDGET_S", 2400))


def _m_proc_age(pid):
    try:
        st = open(f"/proc/{pid}/stat").read(); ticks = int(st[st.rindex(")") + 2:].split()[19])
        up = float(open("/proc/uptime").read().split()[0]); return up - ticks / _m_os.sysconf("SC_CLK_TCK")
    except Exception:
        return None


def _m_over_deadline():
    a = _m_proc_age("self")
    if a is None: return _m_time.time() - _M_T0 > _M_FALLBACK_BUDGET_S
    b = _m_proc_age(1); e = b if (b is not None and a <= b <= a + 3600.0) else a
    return e > _M_DEADLINE_H * 3600.0


class _MitosisNet(_m_nn.Module):
    def __init__(self, c=24):
        super().__init__()
        def block(i, o, pool):
            return _m_nn.Sequential(_m_nn.Conv3d(i, o, 3, padding=1), _m_nn.BatchNorm3d(o), _m_nn.ReLU(inplace=True),
                                    _m_nn.Conv3d(o, o, 3, padding=1), _m_nn.BatchNorm3d(o), _m_nn.ReLU(inplace=True), _m_nn.MaxPool3d(pool))
        self.net = _m_nn.Sequential(block(3, c, (1, 2, 2)), block(c, 2 * c, (1, 2, 2)), block(2 * c, 4 * c, (3, 2, 2)), block(4 * c, 4 * c, (3, 1, 1)))
        self.head = _m_nn.Sequential(_m_nn.Dropout(0.3), _m_nn.Linear(4 * c, 64), _m_nn.ReLU(inplace=True), _m_nn.Dropout(0.3), _m_nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.net(x).mean(dim=(2, 3, 4)))[:, 0]


def _m_find_dir():
    env = _m_os.environ.get("BIOHUB_M_WEIGHTS_DIR", "").strip()
    if env and _m_os.path.isdir(env): return env
    for pat in ("/kaggle/input/datasets/yuyizhu/biohub-mitosis-v1", "/kaggle/input/biohub-mitosis-v1", "/kaggle/input/*/biohub-mitosis-v1", "/kaggle/input/*/*/biohub-mitosis-v1"):
        hits = sorted(_m_glob.glob(pat))
        if hits: return hits[0]
    return None


_m_dir = _m_find_dir()
if _m_dir is None: raise SystemExit("M: weights dir not found; untouched")
_m_cfg = _m_json.loads(_m_Path(_m_dir, "config.json").read_text())
assert [int(v) for v in _m_cfg["crop"]] == [3, 2 * _M_RZ + 1, 2 * _M_RXY + 1, 2 * _M_RXY + 1], f"M: dataset crop {_m_cfg['crop']} != notebook field {_M_RZ}/{_M_RXY}"
_M_THETA = float(_m_os.environ.get("BIOHUB_M_THETA", __TH__))   # D103: build-time constant, never from the dataset
_M_THETA_V = float(_m_os.environ.get("BIOHUB_M_THETA_V", __TV__))   # D80/D88: the stack's own forks whose parent scores below this lose the shorter-branch daughter (build-time constant, never from the dataset)
_M_THETA_KID = float(_m_os.environ.get("BIOHUB_M_THETA_KID", _m_cfg.get("theta_kid", 0.5)))   # D80: an early fork is kept when a child itself looks like a dividing parent
_M_DEV = "cuda" if _m_torch.cuda.is_available() else "cpu"
_m_models = []
for _m_w in sorted(_m_glob.glob(_m_os.path.join(_m_dir, "mitosis_*.pt"))):
    _m_net = _MitosisNet(); _m_net.load_state_dict(_m_torch.load(_m_w, map_location=_M_DEV)); _m_net.to(_M_DEV).eval(); _m_models.append(_m_net)
if not _m_models: raise SystemExit("M: no weights; untouched")
print(f"M mitosis forks: {len(_m_models)} model(s) from {_m_dir}, theta={_M_THETA}, theta_veto={_M_THETA_V}/kid {_M_THETA_KID}, R={_M_R} sister {_M_SMIN}-{_M_SMAX} um, device {_M_DEV}, deadline {_M_DEADLINE_H} h", flush=True)

_m_cands = [_m_Path("/kaggle/input/competitions/biohub-cell-tracking-during-development/test"),
            _m_Path("/kaggle/input/biohub-cell-tracking-during-development/test"), _m_Path("data/test")]
if not any(p.exists() for p in _m_cands):
    _m_cands += [_m_Path(d) for d in sorted(_m_glob.glob("/kaggle/input/**/test", recursive=True)) if _m_glob.glob(_m_os.path.join(d, "*.zarr"))]
_M_TEST = next((p for p in _m_cands if p.exists()), None)
_M_SUB = _m_Path("/kaggle/working/submission.csv") if _m_Path("/kaggle/working").exists() else _m_Path("submission.csv")
if _M_TEST is None or not _M_SUB.exists(): raise SystemExit(f"M: test dir {_M_TEST} / submission {_M_SUB} missing")
_m_df = _m_pd.read_csv(_M_SUB); _m_df.to_csv(_M_SUB.with_name("submission_before_M.csv"), index=False)

_m_arr_cache = {}
def _m_read_frame(zp, t, meta):
    try:
        import blosc2 as _m_blosc2
        shape = tuple(int(v) for v in meta["shape"]); dtype = _m_np.dtype(meta["data_type"])
        raw = (zp / "0" / "c" / str(t) / "0" / "0" / "0").read_bytes()
        arr = _m_np.frombuffer(_m_blosc2.decompress(raw), dtype=dtype)
        if arr.size == int(_m_np.prod(shape[1:])): return arr.reshape(shape[1:])
    except Exception:
        pass
    import zarr as _m_zarr
    if str(zp) not in _m_arr_cache:
        _m_arr_cache.clear()
        try: _m_arr_cache[str(zp)] = _m_zarr.open_array(str(zp / "0"), mode="r")
        except Exception: _m_arr_cache[str(zp)] = _m_zarr.open_group(str(zp), mode="r")["0"]
    return _m_np.asarray(_m_arr_cache[str(zp)][t])


def _m_video_meta(zp):
    q_lo = q_hi = None
    try:
        a = _m_json.loads((zp / "zarr.json").read_text()).get("attributes", {})
        q = a.get("image_statistics", {}).get("quantiles", {}); q_lo, q_hi = float(q["0.001"]), float(q["0.999"])
    except Exception:
        pass
    try:
        m = _m_json.loads((zp / "0" / "zarr.json").read_text()); return {"shape": [int(v) for v in m["shape"]], "data_type": m["data_type"], "q": (q_lo, q_hi)}
    except Exception:
        import zarr as _m_zarr
        try: a = _m_zarr.open_array(str(zp / "0"), mode="r")
        except Exception: a = _m_zarr.open_group(str(zp), mode="r")["0"]
        return {"shape": [int(v) for v in a.shape], "data_type": str(a.dtype), "q": (q_lo, q_hi)}


def _m_crop(vol, T, Z, Y, X, t, z, y, x):
    out = _m_np.empty((3, 2 * _M_RZ + 1, 2 * _M_RXY + 1, 2 * _M_RXY + 1), dtype=_m_np.float32)
    for j, dt in enumerate((-1, 0, 1)):
        tt = min(max(t + dt, 0), T - 1)
        z0, z1 = z - _M_RZ, z + _M_RZ + 1; y0, y1 = y - _M_RXY, y + _M_RXY + 1; x0, x1 = x - _M_RXY, x + _M_RXY + 1
        sub = vol[tt, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
        pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
        if any(p != (0, 0) for p in pad): sub = _m_np.pad(sub, pad, mode="edge")
        out[j] = sub
    return out


@_m_torch.no_grad()
def _m_score(crops):
    x = _m_torch.from_numpy(crops).to(_M_DEV); acc = None
    for net in _m_models:                      # fp32: a T4 has no bf16, autocast there is emulated and ~10x slower (v1 visible run: 34 s/video)
        p = _m_torch.sigmoid(net(x).float())
        acc = p if acc is None else acc + p
    return (acc / len(_m_models)).cpu().numpy()


_m_rows, _m_stats = [], []; _m_done = _m_skipped = _m_failed = 0
for _m_ds, _m_g in _m_df.groupby("dataset", sort=False):
    _m_nodes = _m_g[_m_g.row_type == "node"]; _m_edges = _m_g[_m_g.row_type == "edge"]
    _m_rows.append(_m_nodes); _m_rows.append(_m_edges)
    if len(_m_edges) == 0 or len(_m_nodes) < 10: continue
    if _m_over_deadline(): _m_skipped += 1; continue
    _m_t1 = _m_time.time()
    try:
        _m_ids = _m_nodes.node_id.to_numpy().astype(int); _m_idx = {int(i): k for k, i in enumerate(_m_ids)}
        _m_tzyx = _m_nodes[["t", "z", "y", "x"]].to_numpy(float); _m_t = _m_tzyx[:, 0].astype(int); _m_pos = _m_tzyx[:, 1:] * _M_SCALE
        _m_src = _m_np.array([_m_idx[int(s)] for s in _m_edges.source_id]); _m_dst = _m_np.array([_m_idx[int(d)] for d in _m_edges.target_id])
        _m_n = len(_m_ids); _m_outdeg = _m_np.bincount(_m_src, minlength=_m_n); _m_indeg = _m_np.bincount(_m_dst, minlength=_m_n)
        _m_child = {}; _m_kids = _m_dd(list)
        for s, d in zip(_m_src, _m_dst):
            if _m_outdeg[s] == 1: _m_child[int(s)] = int(d)
            _m_kids[int(s)].append(int(d))
        _m_forks = [int(p) for p in _m_np.where(_m_outdeg == 2)[0]]        # the stack's own forks (D80 veto candidates)
        _m_by_t = _m_dd(list)
        for i, t in enumerate(_m_t): _m_by_t[int(t)].append(i)
        # candidate parents: single-child nodes with an orphan at t+1 within R and a sister distance in range
        _m_cand = []; _m_cand_d2 = {}
        for t in sorted(_m_by_t):
            nxt = _m_by_t.get(t + 1)
            if not nxt: continue
            orph = [j for j in nxt if _m_indeg[j] == 0]
            if not orph: continue
            tree = _m_KD(_m_pos[orph]); orph = _m_np.array(orph)
            for p in _m_by_t[t]:
                c = _m_child.get(p)
                if c is None: continue
                hits = tree.query_ball_point(_m_pos[p], _M_R)
                opts = []
                for h in hits:
                    d2 = int(orph[h])
                    if d2 == c: continue
                    sis = float(_m_np.linalg.norm(_m_pos[d2] - _m_pos[c]))
                    if _M_SMIN <= sis <= _M_SMAX: opts.append((float(_m_np.linalg.norm(_m_pos[d2] - _m_pos[p])), d2))
                if opts: _m_cand.append(p); _m_cand_d2[p] = sorted(opts)
        if not _m_cand and not _m_forks:
            _m_stats.append((_m_ds, 0, 0, 0, 0)); _m_done += 1; continue
        _m_zp = _M_TEST / f"{_m_ds}.zarr"; _m_meta = _m_video_meta(_m_zp); _m_T, _m_Z, _m_Y, _m_X = [int(v) for v in _m_meta["shape"]]
        _m_vol = _m_np.stack([_m_read_frame(_m_zp, t, _m_meta) for t in range(_m_T)], axis=0)
        q_lo, q_hi = _m_meta["q"]
        if q_lo is None or q_hi is None:
            samp = _m_vol[::max(1, _m_T // 8)].ravel()[::97]; q_lo, q_hi = float(_m_np.quantile(samp, 0.001)), float(_m_np.quantile(samp, 0.999))
        _m_fork_kids = sorted({k for p in _m_forks for k in _m_kids[p]})
        _m_all = _m_cand + _m_forks + _m_fork_kids
        _m_all_scores = _m_np.zeros(len(_m_all), dtype=_m_np.float32)
        for b0 in range(0, len(_m_all), 256):
            batch = _m_all[b0:b0 + 256]
            crops = _m_np.stack([_m_crop(_m_vol, _m_T, _m_Z, _m_Y, _m_X, int(_m_t[p]), int(round(_m_tzyx[p, 1])), int(round(_m_tzyx[p, 2])), int(round(_m_tzyx[p, 3]))) for p in batch])
            crops = _m_np.clip((crops - q_lo) / (q_hi - q_lo + 1e-6), 0.0, 3.0).astype(_m_np.float32)
            _m_all_scores[b0:b0 + len(batch)] = _m_score(crops)
        del _m_vol
        _m_scores = _m_all_scores[:len(_m_cand)]; _m_fork_scores = _m_all_scores[len(_m_cand):len(_m_cand) + len(_m_forks)]
        _m_kid_score = dict(zip(_m_fork_kids, _m_all_scores[len(_m_cand) + len(_m_forks):]))
        # D80 veto: a stack fork whose parent scores below theta_veto loses its farther daughter edge -- unless a child
        # itself looks like a dividing parent (the fork is one frame early; the metric accepts that)
        _m_drop = set()
        for p, sc in zip(_m_forks, _m_fork_scores):
            if sc < _M_THETA_V and max(_m_kid_score.get(k, 0.0) for k in _m_kids[p]) < _M_THETA_KID:
                def _m_fwd(i):          # forward track length through single-child chains: the false daughter is usually the short branch
                    L = 0; cur = i
                    while len(_m_kids.get(cur, ())) == 1 and L < 200: cur = _m_kids[cur][0]; L += 1
                    return L
                far = min(_m_kids[p], key=lambda k: (_m_fwd(k), -float(_m_np.linalg.norm(_m_pos[k] - _m_pos[p]))))
                _m_drop.add((int(_m_ids[p]), int(_m_ids[far])))
        if _m_drop:
            _m_keep_edge = ~_m_np.array([(int(a), int(b)) in _m_drop for a, b in zip(_m_edges.source_id, _m_edges.target_id)])
            _m_rows[-1] = _m_edges[_m_keep_edge]
        order = _m_np.argsort(-_m_scores); used = set(); add = []
        for k in order:
            if _m_scores[k] < _M_THETA: break
            p = _m_cand[k]
            for dist, d2 in _m_cand_d2[p]:
                if d2 not in used: add.append((int(_m_ids[p]), int(_m_ids[d2]))); used.add(d2); break
        if add:
            _m_rows.append(_m_pd.DataFrame({"dataset": _m_ds, "row_type": "edge", "node_id": -1, "t": -1, "z": -1, "y": -1, "x": -1,
                                            "source_id": [a for a, b in add], "target_id": [b for a, b in add]}))
        _m_stats.append((_m_ds, len(_m_cand), int((_m_scores >= _M_THETA).sum()), len(add), len(_m_drop))); _m_done += 1
        print(f"  M {_m_ds}: {len(_m_cand)} candidate parents, {int((_m_scores >= _M_THETA).sum())} above theta, {len(add)} forks added; {len(_m_forks)} stack forks, {len(_m_drop)} vetoed ({_m_time.time()-_m_t1:.0f}s)", flush=True)
        if _M_DEV == "cuda": _m_torch.cuda.empty_cache()
    except Exception as _m_exc:
        _m_failed += 1; print(f"  M {_m_ds}: FAILED ({type(_m_exc).__name__}: {str(_m_exc)[:120]}); untouched", flush=True)

_m_out = _m_pd.concat(_m_rows, ignore_index=True).drop(columns=["id"], errors="ignore")
_m_out.insert(0, "id", _m_np.arange(len(_m_out)))
_m_out.to_csv(_M_SUB, index=False)
print(f"M mitosis forks: {_m_done} videos, {_m_skipped} skipped on deadline, {_m_failed} failed; candidates {sum(s[1] for s in _m_stats):,}, "
      f"above theta {sum(s[2] for s in _m_stats):,}, forks added {sum(s[3] for s in _m_stats):,}, stack forks vetoed {sum(s[4] for s in _m_stats):,}; {_m_time.time()-_M_T0:.0f}s", flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="j-e-base")
    ap.add_argument("--weights-dataset", default="yuyizhu/biohub-mitosis-v1")
    ap.add_argument("--theta", type=float, default=0.70, help="D103 add threshold, baked into the cell (0.70 = v6, 0.65 = v7)")
    ap.add_argument("--theta-v", type=float, default=0.1, help="D88 veto threshold, baked into the cell (0.1 = v3-v5, 0.4 = D88 sweep result)")
    ap.add_argument("--field", default="widez", choices=["narrow", "wide", "widez"], help="narrow = 9x29x29 crops (dataset v<=4), wide = 9x41x41 (dataset v5, D84), widez = 13x41x41 (dataset v6, D87)")
    args = ap.parse_args()
    src_dir = ROOT / ("work/submit_fusion" if args.base == "base" else f"work/submit_fusion_{args.base}")
    src_nb = src_dir / f"biohub-fusion-{args.base}.ipynb"
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    rz, rxy = {"narrow": (4, 14), "wide": (4, 20), "widez": (6, 20)}[args.field]
    cell_src = guard_cell(M_CELL.replace("__RZ__", str(rz)).replace("__RXY__", str(rxy)).replace("__TV__", repr(float(args.theta_v))).replace("__TH__", repr(float(args.theta))), "M")
    compile(cell_src, "<M cell>", "exec")
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_src.splitlines(keepends=True)})
    name = f"m-{args.base}"
    out_dir = ROOT / f"work/submit_fusion_{name}"; out_dir.mkdir(exist_ok=True)
    out_nb = out_dir / f"biohub-fusion-{name}.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{name}"; meta["title"] = f"Biohub fusion {name}"; meta["code_file"] = out_nb.name
    if args.weights_dataset not in meta["dataset_sources"]: meta["dataset_sources"].append(args.weights_dataset)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "_m_cell_local.py").write_text(cell_src, encoding="utf-8")
    print(f"built {out_nb.relative_to(ROOT)} ({len(nb['cells'])} cells); datasets {meta['dataset_sources']}")


if __name__ == "__main__":
    main()
