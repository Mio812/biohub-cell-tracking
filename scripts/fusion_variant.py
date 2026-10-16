#!/usr/bin/env python
"""Make and push a one-change variant of the fusion base notebook.

The public stack is configured by one cell of `os.environ[...] = ...` lines.
A variant here is that cell with a named set of lines replaced and NOTHING
else: the script diffs the produced notebook against the base and refuses to
write if any other line moved. That diff is the assertion -- the same idea as
`push_kernel.py`, adapted to a notebook we did not write.

    python scripts/fusion_variant.py --name diverge40 \
        --set BIOHUB_SAFE_DIV_DIVERGE_UM=4.0 [--push]

Each variant gets its own kernel id (`yuyizhu/biohub-fusion-<name>`), so a
Submit button can never offer the wrong one.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "work/submit_fusion"
BASE_NB = BASE_DIR / "biohub-fusion-base.ipynb"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="variant stem, e.g. diverge40")
    ap.add_argument("--base", default="base", help="start from this variant's notebook (default: the base)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="environment line to replace in the config cell")
    ap.add_argument("--append-env", action="append", default=[], metavar="KEY=VALUE",
                    help="append an os.environ line at the end of the config cell (key must not exist yet)")
    ap.add_argument("--replace-line", action="append", default=[], metavar="OLD=>NEW",
                    help="replace one exact line (whitespace-trimmed match) anywhere in the code cells")
    ap.add_argument("--add-dataset", action="append", default=[],
                    help="extra Kaggle dataset slug to attach (e.g. our retrained DeepCenter)")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.name):
        raise SystemExit("name must be lowercase letters, digits, dashes")

    base_nb = BASE_NB if args.base == "base" else ROOT / f"work/submit_fusion_{args.base}/biohub-fusion-{args.base}.ipynb"
    base_meta = (BASE_DIR if args.base == "base" else base_nb.parent) / "kernel-metadata.json"
    nb = json.loads(base_nb.read_text(encoding="utf-8"))
    # the env assignments are not all in one cell (the secondary-model weights
    # sit in a later one), so search every code cell and require exactly one hit
    changes = []
    for kv in args.set:
        key, val = kv.split("=", 1)
        pat = re.compile(r'^(\s*)os\.environ\["' + re.escape(key) + r'"\]\s*=\s*.*$')
        hits = []
        for ci, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            lines = "".join(cell["source"]).splitlines(keepends=True)
            for li, l in enumerate(lines):
                if pat.match(l.rstrip("\n")):
                    hits.append((ci, li))
        if len(hits) != 1:
            raise SystemExit(f"{key}: expected exactly one assignment across the code cells, found {len(hits)}")
        ci, li = hits[0]
        cell = nb["cells"][ci]
        lines = "".join(cell["source"]).splitlines(keepends=True)
        old = lines[li]
        indent = pat.match(old.rstrip("\n")).group(1)
        lines[li] = f'{indent}os.environ["{key}"] = "{val}"\n'
        cell["source"] = lines
        changes.append((old.rstrip("\n"), lines[li].rstrip("\n")))
        # The notebook carries its own configuration-drift guard (a dict of
        # expected values that raises on mismatch -- the same idea as ours).
        # A knob listed there must be updated in the guard too, or the variant
        # refuses to run, as det096 v1 did. Both lines are then part of the
        # asserted diff.
        gpat = re.compile(r'^(\s*)"' + re.escape(key) + r'":\s*(.*?),\s*$')
        for ci2, cell2 in enumerate(nb["cells"]):
            if cell2["cell_type"] != "code" or "Configuration drift detected" not in "".join(cell2["source"]):
                continue
            glines = "".join(cell2["source"]).splitlines(keepends=True)
            ghits = [gi for gi, gl in enumerate(glines) if gpat.match(gl.rstrip("\n"))]
            if len(ghits) > 1:
                raise SystemExit(f"{key}: appears {len(ghits)} times in the drift guard")
            for gi in ghits:
                gold = glines[gi]
                m = gpat.match(gold.rstrip("\n"))
                was_text = m.group(2).strip().startswith('"')
                newval = f'"{val}"' if was_text else val
                glines[gi] = f'{m.group(1)}"{key}": {newval},\n'
                cell2["source"] = glines
                changes.append((gold.rstrip("\n"), glines[gi].rstrip("\n")))
                print(f"   (drift guard updated for {key})")

    # exact-line replacements, for things that are not env assignments: the
    # notebook's own integrity literals (a checkpoint sha256), or one of two
    # identical env lines picked by its full text. Exactly one hit, or refuse.
    for rl in args.replace_line:
        old_txt, new_txt = rl.split("=>", 1)
        hits = []
        for ci, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            lines = "".join(cell["source"]).splitlines(keepends=True)
            for li, l in enumerate(lines):
                if l.rstrip("\n").strip() == old_txt.strip():
                    hits.append((ci, li))
        if len(hits) != 1:
            raise SystemExit(f"replace-line: expected exactly one line equal to {old_txt.strip()!r}, found {len(hits)}")
        ci, li = hits[0]
        cell = nb["cells"][ci]
        lines = "".join(cell["source"]).splitlines(keepends=True)
        indent = re.match(r"^(\s*)", lines[li]).group(1)
        old = lines[li]
        lines[li] = indent + new_txt.strip() + "\n"
        cell["source"] = lines
        changes.append((old.rstrip("\n"), lines[li].rstrip("\n")))

    for kv in args.append_env:
        key, val = kv.split("=", 1)
        allsrc = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        if re.search(r'^\s*os\.environ\["' + re.escape(key) + r'"\]\s*=', allsrc, re.M):
            raise SystemExit(f"{key}: already assigned; use --set")
        cell0 = nb["cells"][0]
        assert cell0["cell_type"] == "code" and 'os.environ["BIOHUB_' in "".join(cell0["source"])
        lines = "".join(cell0["source"]).splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        newline = f'os.environ["{key}"] = "{val}"\n'
        lines.append(newline)
        cell0["source"] = lines
        changes.append(("", newline.rstrip("\n")))     # pure addition: no '-' side

    out_dir = ROOT / f"work/submit_fusion_{args.name}"
    out_dir.mkdir(exist_ok=True)
    out_nb = out_dir / f"biohub-fusion-{args.name}.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # the assertion: the two notebooks differ by exactly the requested lines
    def src(p):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        return "".join("".join(c["source"]) for c in d["cells"]).splitlines()
    diff = [l for l in difflib.unified_diff(src(base_nb), src(out_nb), n=0)
            if l[:1] in "+-" and l[:3] not in ("---", "+++")
            and l[1:].strip() != ""]      # difflib re-emits an unchanged blank line between adjacent hunks
    expected = {("-" + o) for o, _ in changes if o != ""} | {("+" + n) for _, n in changes}
    if set(diff) != expected:
        out_nb.unlink()
        raise SystemExit(f"REFUSING: diff is not exactly the requested lines:\n" + "\n".join(diff))
    print(f"variant {args.name}: {len(changes)} line(s) changed, nothing else")
    for o, n in changes:
        print(f"   - {o.strip()}\n   + {n.strip()}")

    meta = json.loads(base_meta.read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{args.name}"
    meta["title"] = f"Biohub fusion {args.name}"
    meta["code_file"] = out_nb.name
    for ds in args.add_dataset:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
            print(f"   + dataset {ds}")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"staged {out_dir.relative_to(ROOT)}  kernel {meta['id']}")
    if args.push:
        r = subprocess.run([str(ROOT / ".venv/Scripts/kaggle.exe"), "kernels", "push", "-p", str(out_dir)],
                           capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip())
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
