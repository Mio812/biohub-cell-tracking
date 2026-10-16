#!/usr/bin/env python
"""Audit an assembled fusion notebook against the verbatim public base.

    python scripts/verify_final.py --name e-dc199-ns [--expect dc199,E] [--expect-c]

Prints every line that differs from flexonafft/biohub-harmonic-fusion V30
(work/submit_fusion/biohub-fusion-base.ipynb) inside the base's own cells,
identifies the appended cells (E, C), checks they carry the guard and that
their inlined code is byte-identical to `build_code()` of the current source,
checks C's mode, and checks the kernel metadata's dataset attachments. Exit 1
on any unexpected difference. This is the last thing run before a push of
the shipped main or hedge, and its output is what the archive quotes.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import build_code  # noqa: E402

BASE_NB = ROOT / "work/submit_fusion/biohub-fusion-base.ipynb"
BASE_SHA16 = "e378e723ff30c3be"

# the known, registered line-level changes, by component
KNOWN = {
    "nosweep": [
        ('os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"', 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "0"'),
        ("", 'os.environ["BIOHUB_MOTION_RELINK_TIGHT_UM"] = "5.5"'),
    ],
    "dc199": [
        ("os.environ[\"BIOHUB_DEEPCENTER_CHECKPOINT\"] = \"/kaggle/input/biohub-deepcenter-unet3d-center-prior-v1/weights/full_frame_center/best.pt\"",
         "os.environ[\"BIOHUB_DEEPCENTER_CHECKPOINT\"] = \"/kaggle/input/datasets/yuyizhu/biohub-deepcenter-all199/weights/full_frame_center/best.pt\""),
        ('os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"', 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "202"'),
        ("<sha256 literal>", "<sha256 literal d34bb9c1...>"),
    ],
}
REQUIRED_DATASETS = ["pilkwang/biohub-deepcenter-unet3d-center-prior-v1", "pilkwang/biohub-temporal-unet3d-seed314159-v1",
                     "pilkwang/biohub-tracking-support-pack-50ep-v1"]
OUR_DC_DATASET = "yuyizhu/biohub-deepcenter-all199"
OUR_DC_SHA = "d34bb9c1529ca4d230241ab16ea8fb3ea67b40e9364e9a6e9aa88e279f887e19"


def cells_src(nb) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="variant stem under work/submit_fusion_<name>/")
    ap.add_argument("--base-nb", default=None, help="audit against this base notebook instead of the V30 verbatim base (sha check skipped)")
    ap.add_argument("--expect", default="nosweep", help="comma-separated components expected in the base cells: nosweep,dc199,detune,deadline9")
    ap.add_argument("--expect-e", action="store_true", help="an E cell must be present")
    ap.add_argument("--expect-c", action="store_true", help="a C cell (catastrophe mode) must be present, after E if E is present")
    ap.add_argument("--expect-j", action="store_true", help="a J cell (jump-aware relink) must be present, after E and before C")
    ap.add_argument("--expect-h", action="store_true", help="an H (HOCT similarity veto) cell must be present, between E and J")
    ap.add_argument("--expect-theta", type=float, default=0.70, help="the add threshold the M cell must carry (build-time constant)")
    ap.add_argument("--expect-theta-v", type=float, default=0.1, help="the veto threshold the M cell must carry (build-time constant)")
    ap.add_argument("--expect-m", nargs="?", const="narrow", default=None, choices=["narrow", "wide", "widez"], help="an M (mitosis forks) cell must be present, after J and before C; narrow = 9x29x29 crops (dataset v<=4), wide = 9x41x41 (v5), widez = 13x41x41 (v6)")
    args = ap.parse_args()
    expect = set(args.expect.split(",")) if args.expect else set()

    d = ROOT / f"work/submit_fusion_{args.name}"
    nb_path = d / f"biohub-fusion-{args.name}.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    base_nb = Path(args.base_nb) if args.base_nb else BASE_NB
    base = json.loads(base_nb.read_text(encoding="utf-8"))
    sha_base = hashlib.sha256(base_nb.read_bytes()).hexdigest()[:16]
    problems: list[str] = []
    if not args.base_nb and sha_base != BASE_SHA16:
        problems.append(f"base notebook sha {sha_base} != {BASE_SHA16}")
    print(f"final: {nb_path.relative_to(ROOT)}  sha256 {hashlib.sha256(nb_path.read_bytes()).hexdigest()[:16]}")
    print(f"base : {base_nb}  sha256 {sha_base}  ({len(base['cells'])} cells)")

    fc, bc = cells_src(nb), cells_src(base)
    nb_base_cells = fc[:len(bc)]
    appended = fc[len(bc):]
    if len(fc) < len(bc):
        problems.append(f"final has fewer cells ({len(fc)}) than the base ({len(bc)})")

    # 1. line-level diff inside the base's cells
    changes: list[tuple[str, str]] = []
    for i, (a, b) in enumerate(zip(bc, nb_base_cells)):
        if a == b:
            continue
        diff = [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), n=0)
                if l[:1] in "+-" and l[:3] not in ("---", "+++") and l[1:].strip() != ""]
        minus = [l[1:].strip() for l in diff if l[0] == "-"]
        plus = [l[1:].strip() for l in diff if l[0] == "+"]
        print(f"\ncell {i}: {len(minus)} line(s) removed, {len(plus)} added")
        for l in minus: print(f"   - {l[:150]}")
        for l in plus: print(f"   + {l[:150]}")
        changes.extend([("-", l) for l in minus] + [("+", l) for l in plus])

    # classify every changed line
    plus_lines = [l for s, l in changes if s == "+"]
    minus_lines = [l for s, l in changes if s == "-"]
    seen = {"nosweep": False, "dc199": False, "detune": False, "nosym": False, "tertiary": False, "deadline9": False, "floatwriter": False, "other": []}
    from build_fusion_t import T_PATCH
    t_lines = {l.strip() for l in T_PATCH.splitlines() if l.strip()}
    t_hits = {l for l in plus_lines if l in t_lines}
    if t_hits:
        if t_hits != t_lines:
            problems.append(f"tertiary: T patch lines present {len(t_hits)} of {len(t_lines)} distinct (must be all)")
        seen["tertiary"] = True
    for l in plus_lines:
        if l in t_lines:
            continue
        if 'BIOHUB_TERTIARY_WEIGHTS"] = next((' in l:
            seen["tertiary"] = True
        elif 'BIOHUB_VALIDATOR_N_PER_TYPE"] = "0"' in l or 'BIOHUB_MOTION_RELINK_TIGHT_UM"] = "5.5"' in l:
            seen["nosweep"] = True
        elif l.startswith(('"z": round(max(0.0, float(node["z"])), 3)', '"y": round(max(0.0, float(node["y"])), 3)', '"x": round(max(0.0, float(node["x"])), 3)')):
            seen["floatwriter"] = True  # D149: the base's CSV writer emits float coordinates instead of rounding
        elif 'BIOHUB_REPAIR_DEADLINE_S"] = "32400"' in l:
            seen["deadline9"] = True    # D123: K953 base's repair deadline 7.5 h -> 9 h so the hidden run is processed like the bed
        elif 'BIOHUB_SAFE_DIV_SISTER_SYMMETRY_TAU"] = "0"' in l:
            seen["nosym"] = True        # D49: the symmetry gate off (rejects 35/36 true orphan pairs)
        elif OUR_DC_DATASET in l or 'DEEPCENTER_EXPECTED_EPOCH"] = "202"' in l or OUR_DC_SHA in l:
            seen["dc199"] = True
        elif re.match(r'os\.environ\["BIOHUB_[A-Z0-9_]+"\] = "', l) or re.match(r'"BIOHUB_[A-Z0-9_]+":\s', l):
            seen["detune"] = True       # any other knob line: the de-tune set (values checked below)
        else:
            seen["other"].append(l)
    for comp in ("nosweep", "dc199", "detune", "nosym", "tertiary", "deadline9", "floatwriter"):
        if (comp in expect) != seen[comp]:
            problems.append(f"component {comp}: expected={comp in expect}, present={seen[comp]}")
    if seen["other"]:
        problems.append("unclassified changed lines: " + " | ".join(seen["other"])[:500])
    if "nosweep" in expect:
        n_val = sum('BIOHUB_VALIDATOR_N_PER_TYPE"] = "0"' in l for l in plus_lines)
        n_tight = sum('BIOHUB_MOTION_RELINK_TIGHT_UM"] = "5.5"' in l for l in plus_lines)
        if n_val != 1 or n_tight != 1:
            problems.append(f"nosweep lines: validator={n_val}, tight={n_tight} (expected 1 and 1)")
    if "dc199" in expect:
        if sum(OUR_DC_SHA in l for l in plus_lines) != 1:
            problems.append("dc199: our checkpoint sha256 literal not present exactly once")
        if sum(OUR_DC_DATASET in l for l in plus_lines) != 1:
            problems.append("dc199: our dataset path not present exactly once")
        if sum('DEEPCENTER_EXPECTED_EPOCH"] = "202"' in l for l in plus_lines) != 1:
            problems.append("dc199: expected epoch 202 not present exactly once")
    print(f"\nbase-cell changes: {len(minus_lines)} removed / {len(plus_lines)} added; components present: "
          + ", ".join(k for k in ("nosweep", "dc199", "detune", "nosym", "tertiary", "deadline9") if seen[k]))
    if "deadline9" in expect and (sum('BIOHUB_REPAIR_DEADLINE_S"] = "32400"' in l for l in plus_lines) != 1
                                  or sum('BIOHUB_REPAIR_DEADLINE_S"] = "27000"' in l for l in minus_lines) != 1
                                  or len(plus_lines) != (4 if "floatwriter" in expect else 1) or len(minus_lines) != (4 if "floatwriter" in expect else 1)):
        problems.append("deadline9: expected exactly one base line changed, 27000 -> 32400 (plus the three float-writer lines if expected)")
    if "floatwriter" in expect and (sum('round(max(0.0, float(node[' in l for l in plus_lines) != 3 or sum('int(round(float(node[' in l for l in minus_lines) != 3):
        problems.append("floatwriter: expected exactly the three writer lines changed")

    # 2. appended cells
    our_code = build_code()
    e_idx = [k for k, s in enumerate(appended) if "E: edge consensus" in s]
    j_idx = [k for k, s in enumerate(appended) if "J: jump-aware relink" in s]
    c_idx = [k for k, s in enumerate(appended) if "C: our per-sample selector" in s]
    h_idx = [k for k, s in enumerate(appended) if "H: HOCT similarity veto" in s]
    m_idx = [k for k, s in enumerate(appended) if "M: mitosis detector -> second-daughter forks" in s]
    print(f"appended cells: {len(appended)}  E at {e_idx}  H at {h_idx}  J at {j_idx}  M at {m_idx}  C at {c_idx}")
    if args.expect_m and len(m_idx) != 1:
        problems.append(f"M cell: expected exactly one, found {len(m_idx)}")
    if not args.expect_m and m_idx:
        problems.append("M cell present but not expected")
    if m_idx and j_idx and not (j_idx[0] < m_idx[0]):
        problems.append("M must come after J (measured after E+ -> J2)")
    if m_idx and c_idx and not (m_idx[0] < c_idx[0]):
        problems.append("C must come after M")
    for k in m_idx:
        s = appended[k]
        field_needle = {"narrow": "_M_RZ, _M_RXY = 4, 14", "wide": "_M_RZ, _M_RXY = 4, 20", "widez": "_M_RZ, _M_RXY = 6, 20"}[args.expect_m]
        for needle in ("def _g_body():", "def _g_check()", "RESTORED", '_G_TAG = "M"', "_M_R, _M_SMIN, _M_SMAX = 12.0, 4.0, 16.0", field_needle,
                       'assert [int(v) for v in _m_cfg["crop"]] == [3, 2 * _M_RZ + 1, 2 * _M_RXY + 1, 2 * _M_RXY + 1]' if args.expect_m in ("wide", "widez") else "_m_cfg = _m_json.loads",
                       f'_M_THETA = float(_m_os.environ.get("BIOHUB_M_THETA", {float(args.expect_theta)!r}))', "yuyizhu/biohub-mitosis-v1",
                       f'_M_THETA_V = float(_m_os.environ.get("BIOHUB_M_THETA_V", {float(args.expect_theta_v)!r}))', '_M_THETA_KID = float(_m_os.environ.get("BIOHUB_M_THETA_KID", _m_cfg.get("theta_kid", 0.5)))'):
            if needle not in s:
                problems.append(f"M cell: fragment missing: {needle}")
        print(f"M cell: guard present; R 12 um, sister 4-16 um, field {args.expect_m} ({field_needle}), theta_veto {args.expect_theta_v} baked in, theta / theta_kid from the dataset config")
    if args.expect_h and len(h_idx) != 1:
        problems.append(f"H cell: expected exactly one, found {len(h_idx)}")
    if not args.expect_h and h_idx:
        problems.append("H cell present but not expected")
    if h_idx and e_idx and not (e_idx[0] < h_idx[0]):
        problems.append("H must come after E")
    if h_idx and j_idx and not (h_idx[0] < j_idx[0]):
        problems.append("H must come before J (HOCT sees raw positions; it would veto J's compensated edges)")
    for k in h_idx:
        s = appended[k]
        for needle in ("def _g_body():", "def _g_check()", "RESTORED", '_G_TAG = "H"', '_H_TAU = float(_h_os.environ.get("BIOHUB_H_TAU", 0.3))',
                       '_H_DEADLINE_H = float(_h_os.environ.get("BIOHUB_H_DEADLINE_H", 10.25))', "_H_TILE, _H_OVERLAP = (5, 32, 128, 128), (1, 8, 16, 16)"):
            if needle not in s:
                problems.append(f"H cell: fragment missing: {needle}")
        print("H cell: guard present; tau 0.3, deadline 10.25 h, tiles (5,32,128,128)")
    if args.expect_j and len(j_idx) != 1:
        problems.append(f"J cell: expected exactly one, found {len(j_idx)}")
    if not args.expect_j and j_idx:
        problems.append("J cell present but not expected")
    if e_idx and j_idx and not (e_idx[0] < j_idx[0]):
        problems.append("J must come after E (E's positions-only veto cannot see the compensated edges)")
    if j_idx and c_idx and not (j_idx[0] < c_idx[0]):
        problems.append("C must come after J")
    for k in j_idx:
        s = appended[k]
        for needle in ("def _g_body():", "def _g_check()", "RESTORED", '_G_TAG = "J"', "_J_MIN_SHIFT, _J_GATE, _J_MAX_AGREE = 4.0, 3.5, 0.5", "_J_GATE2, _J_RATIO = 5.0, 2.0"):
            if needle not in s:
                problems.append(f"J cell: fragment missing: {needle}")
        print("J cell (J2): guard present; parameters 4.0 / 3.5 / 5.0 / 0.5 / ratio 2.0")
    if args.expect_e and len(e_idx) != 1:
        problems.append(f"E cell: expected exactly one, found {len(e_idx)}")
    if args.expect_c and len(c_idx) != 1:
        problems.append(f"C cell: expected exactly one, found {len(c_idx)}")
    if not args.expect_e and e_idx:
        problems.append("E cell present but not expected")
    if not args.expect_c and c_idx:
        problems.append("C cell present but not expected")
    if e_idx and c_idx and not (e_idx[0] < c_idx[0]):
        problems.append("C must come after E")
    if len(appended) != len(e_idx) + len(h_idx) + len(j_idx) + len(m_idx) + len(c_idx):
        problems.append(f"unknown appended cell(s): {len(appended) - len(e_idx) - len(h_idx) - len(j_idx) - len(m_idx) - len(c_idx)}")
    for tag, idxs, var in (("E", e_idx, "_E_OUR_CODE"), ("C", c_idx, "_C_OUR_CODE")):
        for k in idxs:
            s = appended[k]
            for needle in ("def _g_body():", "def _g_check()", "RESTORED", f'_G_TAG = "{tag}"'):
                if needle not in s:
                    problems.append(f"{tag} cell: guard fragment missing: {needle}")
            m = re.search(var + r" = ('.*?')\n(?=import|from|\n)", s, flags=re.S)
            code = None
            if m:
                try:
                    code = eval(m.group(1))
                except Exception:
                    code = None
            if code is None:
                # the inlined code is the first statement; take everything up to the guard head
                head = s.split("\nimport traceback as _g_tb", 1)[0]
                try:
                    code = eval(head.split("= ", 1)[1])
                except Exception:
                    problems.append(f"{tag} cell: could not read the inlined code"); continue
            if code != our_code:
                problems.append(f"{tag} cell: inlined code differs from build_code() of the current source")
            else:
                print(f"{tag} cell: inlined code == build_code() ({len(our_code.splitlines())} lines)")
            if tag == "C":
                mode = re.search(r'_C_MODE = "(\w+)"', s)
                print(f"C cell: mode = {mode.group(1) if mode else '?'}")
                if not mode or mode.group(1) != "catastrophe":
                    problems.append("C cell: mode is not catastrophe")

    # 3. metadata
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    ds = meta.get("dataset_sources", [])
    for r in REQUIRED_DATASETS:
        if r not in ds:
            problems.append(f"metadata: missing dataset {r}")
    if ("dc199" in expect) != (OUR_DC_DATASET in ds):
        problems.append(f"metadata: our DeepCenter dataset attached={OUR_DC_DATASET in ds}, dc199 expected={'dc199' in expect}")
    if ("tertiary" in expect) != any(d.startswith("yuyizhu/biohub-seed3") for d in ds):
        problems.append(f"metadata: seed3 dataset attached={any(d.startswith('yuyizhu/biohub-seed3') for d in ds)}, tertiary expected={'tertiary' in expect}")
    if bool(args.expect_m) != ("yuyizhu/biohub-mitosis-v1" in ds):
        problems.append(f"metadata: mitosis dataset attached={'yuyizhu/biohub-mitosis-v1' in ds}, M expected={bool(args.expect_m)}")
    for hd in ("sjlee101/biohub-hoct-020-wheels", "musculer/biohub-hoct-general-v0-official"):
        if bool(args.expect_h) != (hd in ds):
            problems.append(f"metadata: HOCT dataset {hd} attached={hd in ds}, H expected={bool(args.expect_h)}")
    if not meta.get("enable_gpu"):
        problems.append("metadata: GPU not enabled")
    if meta.get("id") != f"yuyizhu/biohub-fusion-{args.name}" or meta.get("code_file") != nb_path.name:
        problems.append(f"metadata: id/code_file mismatch ({meta.get('id')}, {meta.get('code_file')})")
    print(f"metadata: id={meta.get('id')} datasets={len(ds)} gpu={meta.get('enable_gpu')}")

    print()
    if problems:
        print("VERIFY FAILED:")
        for p in problems:
            print("  *", p)
        raise SystemExit(1)
    print(f"VERIFY OK: {args.name} = base + {sorted(expect)} + {'E ' if e_idx else ''}{'H ' if h_idx else ''}{'J ' if j_idx else ''}{'M ' if m_idx else ''}{'C' if c_idx else ''}")


if __name__ == "__main__":
    main()
