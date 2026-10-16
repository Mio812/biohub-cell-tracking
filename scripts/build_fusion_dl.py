#!/usr/bin/env python
"""D123: a K953 final with the base's repair deadline moved 7.5 h -> 9 h (one line in cell 0, nothing else).

Why: the 0.953 base degrades every dataset whose post-processing starts after BIOHUB_REPAIR_DEADLINE_S (motion relink, gap
close, gap-2 recovery, safe divisions and line-fit smoothing all switch off). The bed (anatomy-k953, 87 films, 3.9 h) never
reached it, so every bed number describes FULL processing. Timed on the anatomy log (phase 1 121 s/film on two T4 shards,
post-processing 38.5 s/film) and on the public notebook's own visible log (135 s / 51 s per video), 199 hidden videos
reach 27,000 s after 51-134 of them: 33-74 % of the hidden set would be processed in a mode the bed never measured.
At 32,400 s the expected full-processing end (8.1-9.3 h) fits, the degrade path still protects the 12 h limit, and our
layers (J <= 90 min budget, M 11 h deadline, C <= 1 h) keep their margin. Not tuned on any score.
Usage: python scripts/build_fusion_dl.py --base c-m-j-k953   ->  work/submit_fusion_c-m-j-k953-dl9/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = 'os.environ["BIOHUB_REPAIR_DEADLINE_S"] = "27000"'
NEW = 'os.environ["BIOHUB_REPAIR_DEADLINE_S"] = "32400"'


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="c-m-j-k953"); args = ap.parse_args()
    src_dir = ROOT / f"work/submit_fusion_{args.base}"
    nb = json.loads((src_dir / f"biohub-fusion-{args.base}.ipynb").read_text(encoding="utf-8"))
    for c in nb["cells"]:                      # the pulled base stores some sources as one string; normalise to lines
        if isinstance(c["source"], str): c["source"] = c["source"].splitlines(keepends=True)
    hits = [(i, k) for i, c in enumerate(nb["cells"]) for k, l in enumerate(c["source"]) if OLD in l]
    assert len(hits) == 1 and hits[0][0] == 0, f"expected the deadline line once in cell 0, found {hits}"
    i, k = hits[0]
    nb["cells"][i]["source"][k] = nb["cells"][i]["source"][k].replace(OLD, NEW).replace("# 7.5 h after kernel start", "# D123: 9 h after kernel start")
    name = f"{args.base}-dl9"
    out_dir = ROOT / f"work/submit_fusion_{name}"; out_dir.mkdir(exist_ok=True)
    out_nb = out_dir / f"biohub-fusion-{name}.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{name}"; meta["title"] = f"Biohub fusion {name}"; meta["code_file"] = out_nb.name
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {out_nb.relative_to(ROOT)}: cell 0 line {k}: {nb['cells'][i]['source'][k].strip()}")


if __name__ == "__main__":
    main()
