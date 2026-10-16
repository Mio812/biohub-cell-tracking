#!/usr/bin/env python
"""D133: frozen transitions and coarse image shifts (the same image_shift J uses) for the 112 no-division films, written
where bad_transitions() reads them (work/shifts/<ds>.npz, rows appended to work/d57_frozen_gap.csv after a backup), so every
regime split can cover all 199 films. Usage: d133_artefacts_nd112.py [n_films]"""
import sys, shutil
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import open_volume, read_frame  # noqa: E402
from d59_image_shift_relink import image_shift  # noqa: E402

def one(ds):
    vol = open_volume(ROOT / f"data/train/{ds}.zarr"); T = vol.shape[0]
    V = np.zeros((T - 1, 3)); R = np.zeros(T - 1); rows = []
    prev = read_frame(vol, 0)
    for t in range(T - 1):
        cur = read_frame(vol, t + 1)
        diff = float(np.abs(cur.astype(np.float32) - prev.astype(np.float32)).mean())
        v, ratio = image_shift(prev, cur); V[t] = v; R[t] = ratio
        rows.append(dict(dataset=ds, t=t, frozen=bool(diff == 0.0), diff=diff, n_gt=np.nan, gt_step=np.nan))
        prev = cur
    np.savez(ROOT / f"work/shifts/{ds}.npz", v=V, ratio=R)
    return rows

if __name__ == "__main__":
    d = pd.read_csv(ROOT / "work/d130_gt_census.csv"); films = sorted(d[~d.in_bed].dataset)
    if len(sys.argv) > 1: films = films[: int(sys.argv[1])]
    with Pool(8) as p: rows = [r for rr in p.map(one, films) for r in rr]
    new = pd.DataFrame(rows); fz = ROOT / "work/d57_frozen_gap.csv"
    if len(sys.argv) == 1:
        shutil.copy(fz, ROOT / "work/d57_frozen_gap_87only.csv")
        old = pd.read_csv(fz); old = old[~old.dataset.isin(films)]
        pd.concat([old, new], ignore_index=True).to_csv(fz, index=False)
    bad = {ds: int(((new.dataset == ds) & new.frozen).sum()) for ds in films}
    print(f"{len(films)} films: frozen transitions {int(new.frozen.sum())}; shifts cached")
