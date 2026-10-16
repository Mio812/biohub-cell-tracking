#!/usr/bin/env python
"""D106: does the DEPLOYED ensemble sit at the theta we validated?

theta 0.70 was chosen from the out-of-fold ensembles (each trained without the film it scores). The cell
ships the all-data ensemble (work/mitosis_v3wz/mitosis_all_s*.pt), trained on all 87 films. More training
data makes scores sharper, so the same numeric threshold need not be the same operating point. If the
deployed ensemble flags substantially more candidates at 0.70, deployment effectively runs at a lower
theta than the one that was validated.

The comparison is on the bed's fork nodes (D100's extraction, 4,090 parents and children): the same crops
scored by (a) the out-of-fold ensemble for that film and (b) the deployed all-data ensemble. The deployed
score is in-sample here, so the gap is an UPPER bound on the miscalibration: it mixes "20 % more training
data" with "this model memorised this film". Reported as flag counts at each theta, not as a score.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import open_volume, read_frame  # noqa: E402
from d49_division_recovery import film_graph  # noqa: E402
from d79_mitosis_train import MitosisNet  # noqa: E402
from d100_full_veto import RZ, RXY, SHAPE, fork_nodes  # noqa: E402


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = pd.read_parquet(ROOT / "work/d100_fork_scores.parquet")
    dep = [MitosisNet(in_ch=3).to(device) for _ in range(3)]
    for k, m in enumerate(dep):
        m.load_state_dict(torch.load(ROOT / f"work/mitosis_v3wz/mitosis_all_s{k}.pt", map_location=device)); m.eval()
    sub_path = str(ROOT / "work/c_local/submission_EJ87.csv")
    films = sorted(oof.dataset.unique())
    rows = []
    for n_done, ds in enumerate(films, 1):
        tzyx, e, nodes = fork_nodes(ds, sub_path)
        import zarr
        a = dict(zarr.open_group(str(ROOT / f"data/train/{ds}.zarr"), mode="r").attrs)
        q = a.get("image_statistics", {}).get("quantiles", {})
        q_lo, q_hi = float(q.get("0.001", 0.0)), float(q.get("0.999", 1.0))
        arr = open_volume(ROOT / f"data/train/{ds}.zarr"); T, Z, Y, X = arr.shape
        vol = np.stack([read_frame(arr, t) for t in range(T)], axis=0)
        x = np.empty((len(nodes), *SHAPE), dtype=np.float32)
        for k, i in enumerate(nodes):
            t = int(tzyx[i, 0]); z, y, xx = (int(round(v)) for v in tzyx[i, 1:])
            for j, dt in enumerate((-1, 0, 1)):
                tt = min(max(t + dt, 0), T - 1)
                z0, z1 = z - RZ, z + RZ + 1; y0, y1 = y - RXY, y + RXY + 1; x0, x1 = xx - RXY, xx + RXY + 1
                s = vol[tt, max(z0, 0):min(z1, Z), max(y0, 0):min(y1, Y), max(x0, 0):min(x1, X)]
                pad = ((max(0, -z0), max(0, z1 - Z)), (max(0, -y0), max(0, y1 - Y)), (max(0, -x0), max(0, x1 - X)))
                x[k, j] = np.pad(s, pad, mode="edge") if any(pp != (0, 0) for pp in pad) else s
        del vol
        x = np.clip((x - q_lo) / (q_hi - q_lo + 1e-6), 0.0, 3.0)
        acc = np.zeros(len(x))
        with torch.no_grad():
            for m in dep:
                out = [torch.sigmoid(m(torch.from_numpy(x[i:i + 256]).to(device))).cpu().numpy() for i in range(0, len(x), 256)]
                acc += np.concatenate(out)
        for nid, p in zip(nodes, acc / len(dep)): rows.append((ds, int(nid), float(p)))
        if n_done % 20 == 0: print(f"  {n_done}/{len(films)} films", flush=True)
    dp = pd.DataFrame(rows, columns=["dataset", "node", "p_dep"])
    df = oof.merge(dp, on=["dataset", "node"], how="inner")
    df.to_parquet(ROOT / "work/d106_calibration.parquet", index=False)
    print(f"\n{len(df):,} fork nodes scored by both (out-of-fold vs deployed all-data)")
    print("  theta | flagged out-of-fold | flagged deployed | ratio")
    for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.70, 0.85):
        a = int((df.p >= th).sum()); b = int((df.p_dep >= th).sum())
        print(f"  {th:5.2f} | {a:19,} | {b:16,} | {b / max(a, 1):5.2f}")
    print(f"\n  mean score out-of-fold {df.p.mean():.4f}, deployed {df.p_dep.mean():.4f};"
          f" correlation {df.p.corr(df.p_dep):.3f}")
    for th in (0.4, 0.65, 0.70):
        q = float(np.quantile(df.p_dep, (df.p < th).mean()))
        print(f"  count-matched deployed theta for a validated {th:.2f}: {q:.3f}")


if __name__ == "__main__":
    main()
