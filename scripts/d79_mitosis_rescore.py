#!/usr/bin/env python
"""D79 part 5: re-score the held-out rows with the SAVED fold / cross-embryo models, with and without
inference TTA (8 views: identity, y-flip, x-flip, yx-flip, and the same with z-flip), so that the value
of TTA can be measured out-of-fold with the apply script. Writes score_use_tta / score_use_notta."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from d79_mitosis_train import MitosisNet, Crops

@torch.no_grad()
def score(model, mm, rows, device, tta):
    model.eval(); ds = Crops(mm, rows, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    out = []
    for x, _, _ in dl:
        x = x.to(device); acc = 0.0; n = 0
        views = [x] if not tta else [x, x.flip(3), x.flip(4), x.flip(3).flip(4), x.flip(2), x.flip(2).flip(3), x.flip(2).flip(4), x.flip(2).flip(3).flip(4)]
        for v in views:
            acc = acc + torch.sigmoid(model(v).float()); n += 1
        out.append((acc / n).cpu().numpy())
    return np.concatenate(out)

def main():
    d = ROOT / "work/d79"; mm = np.load(d / "crops.npy", mmap_mode="r"); rows = pd.read_parquet(d / "rows_scored.parquet")
    device = torch.device("cuda")
    for tta in (False, True):
        col = "score_use_tta" if tta else "score_use_notta"; s = pd.Series(np.nan, index=rows.index)
        m = MitosisNet().to(device); m.load_state_dict(torch.load(d / "mitosis_6bba.pt", map_location=device))
        te = rows[rows.dataset.str.startswith("44b6")]; s.loc[te.index] = score(m, mm, te, device, tta)
        for k in range(5):
            films = (d / f"mitosis_fold{k}.films").read_text().split(",")
            m = MitosisNet().to(device); m.load_state_dict(torch.load(d / f"mitosis_fold{k}.pt", map_location=device))
            te = rows[rows.dataset.isin(films)]; s.loc[te.index] = score(m, mm, te, device, tta)
        rows[col] = s; print(col, "scored", int(s.notna().sum()), flush=True)
    rows.to_parquet(d / "rows_scored.parquet", index=False)

if __name__ == "__main__":
    main()
