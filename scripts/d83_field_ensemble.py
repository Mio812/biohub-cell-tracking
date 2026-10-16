#!/usr/bin/env python
"""D83: combine the narrow-field (29 x 29) and wide-field (41 x 41) out-of-fold 3-seed ensembles into one score per
node (mean of the two score_ens columns; rows align by (dataset, node) because both crop sets were drawn from the
same submission with the same sampling seeds). Writes work/d79nw/rows_scored.parquet with score_ens = the mean, so
d79_mitosis_apply.py / d81_veto_bootstrap.py can read it unchanged. Also reports detector metrics per embryo."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from d79_mitosis_train import report


def main():
    a = pd.read_parquet(ROOT / "work/d79/rows_scored.parquet"); b = pd.read_parquet(ROOT / "work/d79w/rows_scored.parquet")
    a = a[["dataset", "node", "t", "z", "y", "x", "label", "weight", "outdeg", "q_lo", "q_hi", "row", "score_ens"]].rename(columns={"score_ens": "score_narrow"})
    m = a.merge(b[["dataset", "node", "score_ens"]].rename(columns={"score_ens": "score_wide"}), on=["dataset", "node"], how="inner")
    print(f"narrow rows {len(a):,}, wide rows {len(b):,}, aligned {len(m):,}; scored in both: {int((m.score_narrow.notna() & m.score_wide.notna()).sum()):,}")
    m = m[m.score_narrow.notna() & m.score_wide.notna()].copy()
    m["score_ens"] = 0.5 * (m.score_narrow + m.score_wide)
    m["score_geo"] = np.sqrt(m.score_narrow * m.score_wide)
    m["score_min"] = np.minimum(m.score_narrow, m.score_wide)
    for emb in ("44b6", "6bba"):
        te = m[m.dataset.str.startswith(emb)]
        for col in ("score_narrow", "score_wide", "score_ens", "score_geo", "score_min"):
            report(f"{emb} {col:12s}", te, te[col].to_numpy())
    out = ROOT / "work/d79nw"; out.mkdir(exist_ok=True)
    m.to_parquet(out / "rows_scored.parquet", index=False)
    print("saved", out / "rows_scored.parquet")


if __name__ == "__main__":
    main()
