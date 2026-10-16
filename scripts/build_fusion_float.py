#!/usr/bin/env python
"""D149: a final whose base CSV writer emits the internal float coordinates instead of rounding to integer voxels.
Three lines in cell 5 of the base: max(0, int(round(float(node[k])))) -> round(max(0.0, float(node[k])), 3). Nothing else changes.
Usage: python scripts/build_fusion_float.py --base c-m-j-k953-dl9  ->  work/submit_fusion_c-m-j-k953-dl9f/"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="c-m-j-k953-dl9"); args = ap.parse_args()
    src = ROOT / f"work/submit_fusion_{args.base}"
    nb = json.loads((src / f"biohub-fusion-{args.base}.ipynb").read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if isinstance(c["source"], str): c["source"] = c["source"].splitlines(keepends=True)
    n = 0
    for c in nb["cells"]:
        for k, l in enumerate(c["source"]):
            for ax in ("z", "y", "x"):
                old = f'"{ax}": max(0, int(round(float(node["{ax}"])))),'
                if old in l:
                    c["source"][k] = l.replace(old, f'"{ax}": round(max(0.0, float(node["{ax}"])), 3),'); n += 1   # 3 decimals: no e-notation, CSV x1.1
    assert n == 3, f"expected the three writer lines, found {n}"
    name = args.base.replace("-dl9", "-dl9f") if "-dl9" in args.base else args.base + "-f"
    out = ROOT / f"work/submit_fusion_{name}"; out.mkdir(exist_ok=True)
    (out / f"biohub-fusion-{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((src / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(id=f"yuyizhu/biohub-fusion-{name}", title=f"Biohub fusion {name}", code_file=f"biohub-fusion-{name}.ipynb")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built work/submit_fusion_{name} (3 writer lines -> float)")


if __name__ == "__main__":
    main()
