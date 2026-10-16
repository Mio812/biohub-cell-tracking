#!/usr/bin/env python
"""Exact replica of the DEPLOYED M cell's graph edit (build_fusion_m.py), for bed measurements.

D146 (2026-09-27): the analysis path used add_forks() then veto() on the post-add graph; the deployed cell decides both on
the INPUT graph -- the veto drops the shorter-branch daughter of the stack's own forks with forward lengths measured on the
input graph, and M adds the nearest input-graph orphan to single-child parents -- and applies both at once. The two paths
agree in score (D131) but differ on 8 edges in 6 of 87 films where M's adds shorten a chain the veto measures. Use this
function when a bed number must reproduce the deployed output edge for edge.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from biohub.data import SCALE_ARR
from d79_mitosis_apply import R_UM, S_MAX, S_MIN


def m_deployed(tzyx, e, scores: dict, theta: float = 0.70, theta_v: float = 0.4, theta_kid: float = 0.5):
    n = len(tzyx); t_all = tzyx[:, 0].astype(int); pos = tzyx[:, 1:] * SCALE_ARR
    kids = defaultdict(list); pred = {}
    for s, d in e: kids[int(s)].append(int(d)); pred[int(d)] = int(s)
    E = {(int(s), int(d)) for s, d in e}
    # veto on the input graph's forks
    def fwd(i):
        L = 0; cur = i
        while len(kids.get(cur, ())) == 1 and L < 200: cur = kids[cur][0]; L += 1
        return L
    drop = set()
    for p, ks in kids.items():
        if len(ks) < 2: continue
        sc = scores.get(p, 0.0)
        if sc < theta_v and max(scores.get(k, 0.0) for k in ks) < theta_kid:
            far = min(ks, key=lambda k: (fwd(k), -float(np.linalg.norm(pos[k] - pos[p]))))
            drop.add((p, far))
    # M adds on the input graph: single-child parents with an orphan at t+1 in the gate, best score first, nearest orphan
    by_t = defaultdict(list)
    for i, t in enumerate(t_all): by_t[int(t)].append(i)
    trees = {}
    cand = []
    for p in range(n):
        if len(kids.get(p, ())) != 1 or p not in scores: continue
        c = kids[p][0]; t = int(t_all[p])
        if t + 1 not in trees:
            ids = np.array(by_t.get(t + 1, [])); trees[t + 1] = (ids, cKDTree(pos[ids]) if len(ids) else None)
        ids, tree = trees[t + 1]
        if tree is None: continue
        opts = []
        for j in tree.query_ball_point(pos[p], R_UM):
            d2 = int(ids[j])
            if d2 == c or d2 in pred: continue
            if S_MIN <= float(np.linalg.norm(pos[d2] - pos[c])) <= S_MAX:
                opts.append((float(np.linalg.norm(pos[d2] - pos[p])), d2))
        if opts: cand.append((scores[p], p, sorted(opts)))
    used = set(); add = set()
    for sc, p, opts in sorted(cand, key=lambda x: -x[0]):
        if sc < theta: break
        for _, d2 in opts:
            if d2 not in used: add.add((p, d2)); used.add(d2); break
    return np.array(sorted((E - drop) | add), dtype=np.int64).reshape(-1, 2), len(add), len(drop)
