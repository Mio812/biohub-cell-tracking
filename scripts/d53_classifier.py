#!/usr/bin/env python
"""D53 part 2: can appearance + geometry pick the true second daughter among orphans?

1. Per-feature AUC (positives vs confirmed negatives), per embryo.
2. Leave-one-film-out gradient boosting on confirmed labels; pooled AUC and
   precision at several recall levels.
3. Cross-embryo application with the official metric: train on one embryo's
   confirmed labels, pick the threshold on the training embryo at the target
   precision, apply to ALL orphan candidates of the other embryo (unknown
   labels included), add the edges, score every film, and adjust to the
   hidden film mix (FP scaled by 199/87 per embryo, TP unchanged).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from d49_division_recovery import film_graph, score  # noqa: E402
from tracking_cellmot.metrics import summarise  # noqa: E402

FEATS = ["parent_dist", "child_dist", "sister", "grand_div", "p_age", "d_fwd", "c_fwd", "n_cands_p",
         "veto_d", "veto_c", "veto_p",
         "d_peak", "d_mean", "d_contrast", "d_compact", "d_core",
         "c_peak", "c_mean", "c_contrast", "c_compact", "c_core",
         "p_peak", "p_mean", "p_contrast", "p_compact", "p_core",
         "pp_peak", "pp_contrast", "pp_compact",
         "sis_peak_ratio", "sis_compact_ratio", "p_bright_change"]


def model(kind: str):
    if kind == "gbdt":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                              min_samples_leaf=10, class_weight="balanced", random_state=0)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default=str(ROOT / "work/d53_orphans.csv"))
    ap.add_argument("--submission", default=str(ROOT / "work/anatomy_out/submission.csv"))
    ap.add_argument("--kind", default="gbdt", choices=["gbdt", "logit"])
    ap.add_argument("--target-precision", type=float, default=0.5)
    args = ap.parse_args()
    df = pd.read_csv(args.cands)
    lab = df[df.label >= 0].copy()
    print(f"candidates {len(df)} (orphans); confirmed labels: {lab.label.value_counts().to_dict()}; unknown {int((df.label < 0).sum())}")
    for emb in ("44b6", "6bba"):
        x = lab[lab.embryo == emb]; print(f"  {emb}: pos {int((x.label == 1).sum())} neg {int((x.label == 0).sum())}")

    # 1. per-feature AUC on confirmed labels (pooled)
    print("\nper-feature AUC (pooled confirmed labels; >0.5 = higher value means division):")
    aucs = []
    for f in FEATS:
        v = lab[[f, "label"]].dropna()
        if v.label.nunique() < 2: continue
        a = roc_auc_score(v.label, v[f]); aucs.append((f, a))
    for f, a in sorted(aucs, key=lambda t: -abs(t[1] - 0.5))[:14]:
        print(f"   {f:18s} {a:.3f}")

    # 2. leave-one-film-out
    X = lab[FEATS].to_numpy(float); y = lab.label.to_numpy(int); films = lab.dataset.to_numpy()
    oof = np.full(len(lab), np.nan)
    for ds in np.unique(films):
        tr = films != ds; te = ~tr
        if y[tr].sum() == 0: continue
        m = model(args.kind); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    auc = roc_auc_score(y[ok], oof[ok])
    prec, rec, thr = precision_recall_curve(y[ok], oof[ok])
    print(f"\nleave-one-film-out {args.kind}: AUC {auc:.3f} on {int(ok.sum())} labelled candidates ({int(y[ok].sum())} positives)")
    for r in (0.7, 0.5, 0.3, 0.2):
        i = np.where(rec >= r)[0]
        print(f"   recall >= {r:.1f}: best precision {prec[i].max():.2f}" if len(i) else f"   recall >= {r:.1f}: -")

    # 3. cross-embryo application with the official metric
    sub = pd.read_csv(args.submission)
    gt = ROOT / "data/train"
    films_all = sorted(sub.dataset.unique())
    for tr_emb, te_emb in (("6bba", "44b6"), ("44b6", "6bba")):
        trl = lab[lab.embryo == tr_emb]
        if trl.label.sum() < 3:
            print(f"\ntrain {tr_emb} -> test {te_emb}: too few positives ({int(trl.label.sum())}) to train; skipped"); continue
        m = model(args.kind); m.fit(trl[FEATS].to_numpy(float), trl.label.to_numpy(int))
        # threshold on the training embryo's own confirmed labels (in-sample, optimistic by construction)
        ptr = m.predict_proba(trl[FEATS].to_numpy(float))[:, 1]
        pr, rc, th = precision_recall_curve(trl.label, ptr)
        cand = np.where(pr[:-1] >= args.target_precision)[0]
        thr_v = float(th[cand[0]]) if len(cand) else 1.01
        te = df[df.embryo == te_emb].copy()
        te["prob"] = m.predict_proba(te[FEATS].to_numpy(float))[:, 1] if len(te) else []
        sel = te[te.prob >= thr_v]
        # one orphan per parent, best score first; one parent per orphan
        sel = sel.sort_values("prob", ascending=False).drop_duplicates(["dataset", "d"]).drop_duplicates(["dataset", "p"]) if len(sel) else sel
        lab_te = te[te.label >= 0]
        if len(lab_te) and lab_te.label.nunique() > 1:
            auc_te = roc_auc_score(lab_te.label, lab_te.prob)
        else:
            auc_te = float("nan")
        n_sel_lab = sel[sel.label >= 0]
        print(f"\ntrain {tr_emb} -> test {te_emb}: threshold {thr_v:.3f} (train precision >= {args.target_precision}); test AUC {auc_te:.3f}; "
              f"selected {len(sel)} edges, of which labelled TP {int((n_sel_lab.label == 1).sum())} / FP {int((n_sel_lab.label == 0).sum())} / unknown {int((sel.label < 0).sum())}")
        base_rows, new_rows = [], []
        for ds in [f for f in films_all if f.startswith(te_emb)]:
            tzyx, e = film_graph(sub, ds)
            b = score(tzyx, e, gt / f"{ds}.geff"); b["dataset"] = ds; base_rows.append(b)
            add = sel[sel.dataset == ds][["p", "d"]].to_numpy(np.int64) if len(sel) else np.zeros((0, 2), np.int64)
            e2 = np.vstack([e, add]) if len(add) else e
            r = score(tzyx, e2, gt / f"{ds}.geff"); r["dataset"] = ds; new_rows.append(r)
        B, N = summarise(base_rows), summarise(new_rows)
        tp = sum(r["division_tp"] for r in new_rows) - sum(r["division_tp"] for r in base_rows)
        fp = sum(r["division_fp"] for r in new_rows) - sum(r["division_fp"] for r in base_rows)
        print(f"   official on {len(base_rows)} {te_emb} films: score {B['score']:.4f} -> {N['score']:.4f} ({N['score']-B['score']:+.4f}); "
              f"adjJ {N['adj_edge_jaccard']-B['adj_edge_jaccard']:+.4f}; divJ {B['division_jaccard']:.4f} -> {N['division_jaccard']:.4f}; divTP {tp:+d} divFP {fp:+d}")
        # hidden-mix adjustment: this embryo's films in the hidden-like set = all its films (division-bearing or not)
        n_films_emb = {"44b6": 71, "6bba": 128}[te_emb]
        TPb = sum(r["division_tp"] for r in base_rows); FPb = sum(r["division_fp"] for r in base_rows); FNb = sum(r["division_fn"] for r in base_rows)
        scale = n_films_emb / len(base_rows)
        divJ_b = TPb / max(TPb + FPb * scale + FNb, 1); divJ_n = (TPb + tp) / max(TPb + tp + (FPb + fp) * scale + FNb - tp, 1)
        print(f"   hidden-mix adjusted (FP x{scale:.2f}): divJ {divJ_b:.4f} -> {divJ_n:.4f}  => score {0.1*(divJ_n-divJ_b) + (N['adj_edge_jaccard']-B['adj_edge_jaccard']):+.4f}")


if __name__ == "__main__":
    main()
