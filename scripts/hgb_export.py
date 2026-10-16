#!/usr/bin/env python
"""Export a fitted sklearn HistGradientBoostingClassifier to plain numpy arrays and evaluate it
without sklearn -- so the R cell on Kaggle does not depend on the image's sklearn version."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def export(model) -> dict:
    trees = []
    for preds in model._predictors:
        nodes = preds[0].nodes
        trees.append({k: nodes[k].tolist() for k in ("value", "feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf")})
    base = float(np.ravel(model._baseline_prediction)[0])
    return {"baseline": base, "trees": trees, "n_features": int(model.n_features_in_)}


def predict_raw(exp: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    out = np.full(len(X), exp["baseline"], dtype=np.float64)
    for tr in exp["trees"]:
        value = np.asarray(tr["value"]); fidx = np.asarray(tr["feature_idx"]); thr = np.asarray(tr["num_threshold"], dtype=np.float64)
        mgl = np.asarray(tr["missing_go_to_left"], dtype=bool); left = np.asarray(tr["left"]); right = np.asarray(tr["right"]); leaf = np.asarray(tr["is_leaf"], dtype=bool)
        node = np.zeros(len(X), dtype=np.int64); active = ~leaf[node]
        while active.any():
            idx = np.where(active)[0]; nd = node[idx]
            x = X[idx, fidx[nd]]
            go_left = np.where(np.isnan(x), mgl[nd], x <= thr[nd])
            node[idx] = np.where(go_left, left[nd], right[nd])
            active = ~leaf[node]
        out += value[node]
    return out


def predict_proba1(exp: dict, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-predict_raw(exp, X)))


def save(exp: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(exp), encoding="utf-8")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
