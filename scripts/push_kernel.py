#!/usr/bin/env python
"""Push a built kernel only after reading its configuration back out of the file.

Every failure this project has had at the push step was a *stale or wrong file
reaching an irreversible action*, and none of them was invisible -- each was
announced in a log line that got read past:

* a notebook built with `cfg.detector = "host"` while the config said `"dog"`,
  caught afterwards by a node count;
* `work/submit/` holding the 09-09 host build while the verified one sat in
  `work/kernel/`, caught by an ad-hoc sha256 a minute before the push;
* a chain guard that matched nothing and reported success.

So this does two things a print cannot. It **reads the built artifact** rather
than the source tree or the config object -- the file that will actually run --
and it compares against **an expectation the operator types on the command
line**. Those two sides have independent origins. A check whose two sides are
stamped by the same builder confirms only that the builder is self-consistent,
which is exactly how the identity check once green-lit the wrong front end.

On any mismatch it exits non-zero *before* the push, so the failure path blocks
the irreversible step instead of narrating it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_notebook import VARIANTS  # noqa: E402  -- one source for the layout


def notebook_source(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "".join("".join(c["source"]) for c in nb["cells"])


def read_back(src: str) -> dict:
    """Everything the guard checks, taken out of the artifact itself."""
    def one(pat: str, cast=str):
        m = re.search(pat, src, re.M)
        return cast(m.group(1)) if m else None
    return {
        "variant": one(r'^BUILD_VARIANT = "([^"]+)"'),
        "gap_max": one(r"^cfg\.gap_max = (\d+)", int),
        "detector": one(r'^\s{4}detector: str = "(\w+)"'),
        "gap_ratio": one(r"^\s{4}gap_close_spacing_ratio: float = ([\d.]+)", float),
        "min_span": one(r"^\s{4}min_track_span: int \| None = (\d+)", int),
        # a `cfg.detector = "host"` that is NOT inside the opt-in branch is the
        # exact shape that shipped once
        "unconditional_host": bool(re.search(r"^cfg\.detector = ", src, re.M)),
        "has_assertion": "REFUSING TO RUN" in src,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--expect-gap-max", type=int, required=True,
                    help="what YOU say you are pushing; compared against the file")
    ap.add_argument("--expect-detector", default="dog")
    ap.add_argument("--expect-gap-ratio", type=float, default=0.90)
    ap.add_argument("--expect-min-span", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-rebuild", action="store_true",
                    help="skip the freshness rebuild (you must have a reason)")
    args = ap.parse_args()

    v = VARIANTS[args.variant]
    build = ROOT / "work/kernel" / f"{v['stem']}.ipynb"
    stage = ROOT / v["stage"]
    staged = stage / f"{v['stem']}.ipynb"
    meta = stage / "kernel-metadata.json"

    fail = []
    if not build.exists():
        fail.append(f"no build at {build} -- run build_notebook.py --variant {args.variant}")
    if not meta.exists():
        fail.append(f"no kernel-metadata.json at {meta}")
    if fail:
        for f in fail:
            print("REFUSING TO PUSH:", f)
        raise SystemExit(2)

    # Freshness. The config check below reads the artifact, which catches a wrong
    # artifact but not a *stale* one -- and v14 turned out to be exactly that:
    # built 22:08, the builder edited afterwards, pushed without a rebuild. The
    # difference was one log string, but nothing in the process would have said so
    # if it had been more. So rebuild from the current source and say whether it
    # moved, before anything irreversible happens.
    if not args.no_rebuild:
        before = hashlib.sha256(build.read_bytes()).hexdigest()
        r = subprocess.run([sys.executable, str(ROOT / "scripts/build_notebook.py"),
                            "--variant", args.variant],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("REFUSING TO PUSH: rebuild failed")
            print(r.stdout.strip() or r.stderr.strip())
            raise SystemExit(4)
        after = hashlib.sha256(build.read_bytes()).hexdigest()
        print(f"rebuild: {'unchanged' if before == after else f'CHANGED {before[:12]} -> {after[:12]} (the artifact was stale)'}")

    got = read_back(notebook_source(build))
    want = {"variant": args.variant, "gap_max": args.expect_gap_max,
            "detector": args.expect_detector, "gap_ratio": args.expect_gap_ratio,
            "min_span": args.expect_min_span}
    print(f"artifact: {build.relative_to(ROOT)}")
    for k, w in want.items():
        g = got.get(k)
        ok = g == w
        print(f"  {k:<10} file {str(g):<8} operator {str(w):<8} {'ok' if ok else 'MISMATCH'}")
        if not ok:
            fail.append(f"{k}: file says {g!r}, you said {w!r}")
    if got["unconditional_host"]:
        fail.append("an unconditional `cfg.detector = ...` override is present")
    if not got["has_assertion"]:
        fail.append("the front-end assertion is missing from the driver")

    m = json.loads(meta.read_text(encoding="utf-8"))
    if m.get("id") != v["kernel_id"]:
        fail.append(f"metadata id {m.get('id')!r} != {v['kernel_id']!r}")
    if m.get("code_file") != build.name:
        fail.append(f"metadata code_file {m.get('code_file')!r} != {build.name!r}")

    if fail:
        print()
        for f in fail:
            print("REFUSING TO PUSH:", f)
        raise SystemExit(3)

    # Stage, and say out loud when the staging copy was stale -- that near-miss
    # is information, not something to repair silently.
    h_build = hashlib.sha256(build.read_bytes()).hexdigest()
    if args.dry_run:
        # A dry run reports; it does not stage. Mutating the push directory on a
        # rehearsal is how a "check" turns into a side effect nobody asked for.
        stale = (staged.exists()
                 and hashlib.sha256(staged.read_bytes()).hexdigest() != h_build)
        print()
        print("dry run -- not staging, not pushing"
              + ("  (staging is currently STALE)" if stale else ""))
        return
    if staged.exists():
        h_old = hashlib.sha256(staged.read_bytes()).hexdigest()
        if h_old != h_build:
            print(f"\nstaging was STALE: {h_old[:16]} -> {h_build[:16]} (overwritten)")
    shutil.copyfile(build, staged)
    assert hashlib.sha256(staged.read_bytes()).hexdigest() == h_build
    print(f"\nstaged {staged.relative_to(ROOT)}  sha256 {h_build[:16]}")

    kaggle = ROOT / ".venv/Scripts/kaggle.exe"
    r = subprocess.run([str(kaggle), "kernels", "push", "-p", str(stage)],
                       capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
