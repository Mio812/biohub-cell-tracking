#!/usr/bin/env python
"""Robustness view of D130 (not part of its rule): the sweep restricted to the 70 artefact-light films of the 199."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external/scorer/src"))
from tracking_cellmot.metrics import summarise  # noqa: E402
df = pd.read_csv(ROOT / "work/d130_full199.csv"); light = set(pd.read_csv(ROOT / "work/d133_badfrac199.csv").query("light").dataset)
rows = {k: g.to_dict("records") for k, g in df.groupby("setting")}
ref = "(0.7, 0.4)"
for sel_name, sel in (("light70", light), ("light44b6", {f for f in light if f.startswith("44b6")})):
    base = summarise([r for r in rows[ref] if r["dataset"] in sel])
    out = sorted(((summarise([r for r in rows[k] if r["dataset"] in sel])["score"] - base["score"], k) for k in rows if k != "J_only"), reverse=True)[:6]
    print(f"{sel_name}: ref {base['score']:.5f}; best settings: " + ", ".join(f"{k} {v:+.5f}" for v, k in out))
