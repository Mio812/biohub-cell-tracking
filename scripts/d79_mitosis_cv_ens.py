#!/usr/bin/env python
"""D79 part 6: out-of-fold evaluation of a 3-SEED ENSEMBLE (what is deployed): for each 6bba fold, 3 seeds
trained on the other folds + 44b6; the held-out films scored by the 3-seed mean. For 44b6: 3 seeds trained
on 6bba only. Writes score_ens (out-of-fold everywhere) and saves the 18 models under work/d79/ens/."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from d79_mitosis_train import score_rows, train_model, report

def main():
    import os; d = ROOT / os.environ.get("D79_DIR", "work/d79"); out = d / "ens"; out.mkdir(exist_ok=True)
    mm = np.load(d / "crops.npy", mmap_mode="r"); rows = pd.read_parquet(d / "rows_scored.parquet"); rows["emb"] = rows.dataset.str[:4]
    device = torch.device("cuda"); ens = pd.Series(np.nan, index=rows.index)
    # 44b6: 3 seeds on 6bba
    tr = rows[rows.emb == "6bba"]; te = rows[rows.emb == "44b6"]; acc = np.zeros(len(te))
    for s in range(3):
        m = train_model(mm, tr, 6, device, seed=200 + s); torch.save(m.state_dict(), out / f"x6bba_s{s}.pt"); acc += score_rows(m, mm, te, device)
    ens.loc[te.index] = acc / 3; report("44b6 by 3-seed 6bba ensemble", te, acc / 3)
    for k in range(5):
        films = (d / f"mitosis_fold{k}.films").read_text().split(",")
        te = rows[rows.dataset.isin(films)]; tr = rows[~rows.dataset.isin(films)]; acc = np.zeros(len(te))
        for s in range(3):
            m = train_model(mm, tr, 6, device, seed=300 + 10 * k + s); torch.save(m.state_dict(), out / f"fold{k}_s{s}.pt"); acc += score_rows(m, mm, te, device)
        ens.loc[te.index] = acc / 3; report(f"fold {k+1} by 3-seed ensemble", te, acc / 3)
    rows["score_ens"] = ens; rows.drop(columns=["emb"]).to_parquet(d / "rows_scored.parquet", index=False); print("saved score_ens")

if __name__ == "__main__":
    main()
