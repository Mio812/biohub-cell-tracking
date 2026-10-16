#!/usr/bin/env python
"""A guard around every cell we append to the public stack.

The stack writes submission.csv and then our cells (E, C) rewrite it. An
uncaught exception in one of our cells aborts the notebook, and an aborted
notebook has no submission at all -- so a wrapper meant to protect the main
could delete it. `guard_cell(body, tag)` turns a cell body into:

    def _g_body():   <body, indented>
    try:  _g_body(); integrity check of submission.csv against the backup
    except BaseException: print the traceback, RESTORE submission_before_<tag>.csv

The integrity check mirrors the stack's own final assertions (columns, ids
contiguous, the same dataset set, edge time consistency, no multi-parent,
out-degree <= 2, every edge endpoint a node of its dataset). If the body
fails before it wrote the backup, submission.csv was never touched. Nothing
here can raise past the cell.
"""

from __future__ import annotations

import textwrap

GUARD_HEAD = r'''
import traceback as _g_tb, shutil as _g_sh, time as _g_time
from pathlib import Path as _g_Path
import numpy as _g_np
import pandas as _g_pd
_G_TAG = "__TAG__"
_G_SUB = _g_Path("/kaggle/working/submission.csv") if _g_Path("/kaggle/working").exists() else _g_Path("submission.csv")
_G_BEFORE = _G_SUB.with_name(f"submission_before_{_G_TAG}.csv")
_G_COLS = ["id", "dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]


def _g_check() -> str:
    """Raise on any contract violation; return a one-line summary otherwise."""
    if not _G_BEFORE.exists():
        raise RuntimeError("no backup written -- the body never reached its first write")
    a = _g_pd.read_csv(_G_SUB)
    b = _g_pd.read_csv(_G_BEFORE, usecols=["dataset", "row_type"])
    if a.columns.tolist() != _G_COLS:
        raise RuntimeError(f"columns {a.columns.tolist()}")
    if not (a["id"].to_numpy() == _g_np.arange(len(a))).all():
        raise RuntimeError("row ids not contiguous")
    if set(a.dataset.astype(str)) != set(b.dataset.astype(str)):
        raise RuntimeError("dataset set changed")
    if not set(a.row_type.unique()) <= {"node", "edge"}:
        raise RuntimeError(f"row types {a.row_type.unique()}")
    n_nodes_b = int((b.row_type == "node").sum())
    for ds, g in a.groupby("dataset", sort=False):
        n = g[g.row_type == "node"]; e = g[g.row_type == "edge"]
        if len(n) == 0:
            raise RuntimeError(f"{ds}: no nodes")
        if not _g_np.isfinite(n[["t", "z", "y", "x"]].to_numpy(float)).all():
            raise RuntimeError(f"{ds}: non-finite node coordinates")
        if n.node_id.duplicated().any():
            raise RuntimeError(f"{ds}: duplicate node ids")
        if len(e):
            t = dict(zip(n.node_id.astype(int), n.t.astype(int)))
            s = e.source_id.astype(int).to_numpy(); d = e.target_id.astype(int).to_numpy()
            if not all(x in t for x in s) or not all(x in t for x in d):
                raise RuntimeError(f"{ds}: edge endpoint is not a node")
            if not all(t[x] + 1 == t[y] for x, y in zip(s, d)):
                raise RuntimeError(f"{ds}: bad edge time")
            if _g_pd.Series(d).duplicated().any():
                raise RuntimeError(f"{ds}: multi-parent")
            if _g_pd.Series(s).value_counts().max() > 2:
                raise RuntimeError(f"{ds}: out-degree > 2")
    return (f"{a.dataset.nunique()} datasets, {int((a.row_type == 'node').sum()):,} nodes "
            f"(before {n_nodes_b:,}), {int((a.row_type == 'edge').sum()):,} edges")


def _g_body():
'''

GUARD_TAIL = r'''

_g_t0 = _g_time.time()
try:
    _g_body()
    print(f"{_G_TAG} guard: ok -- {_g_check()} ({_g_time.time() - _g_t0:.0f}s)", flush=True)
except BaseException as _g_e:          # never let our cell take the stack's output down
    _g_tb.print_exc()
    if _G_BEFORE.exists():
        _g_sh.copyfile(_G_BEFORE, _G_SUB)
        print(f"{_G_TAG} guard: FAILED ({type(_g_e).__name__}: {_g_e}) -- RESTORED {_G_BEFORE.name} to {_G_SUB.name}", flush=True)
    else:
        print(f"{_G_TAG} guard: FAILED ({type(_g_e).__name__}: {_g_e}) before any write -- {_G_SUB.name} untouched", flush=True)
'''


def guard_cell(body: str, tag: str) -> str:
    """Wrap a cell body (top-level code) so that nothing in it can abort the notebook."""
    if not tag.isidentifier():
        raise ValueError(tag)
    src = GUARD_HEAD.replace("__TAG__", tag) + textwrap.indent(body, "    ") + GUARD_TAIL
    compile(src, f"<guarded {tag}>", "exec")
    return src
