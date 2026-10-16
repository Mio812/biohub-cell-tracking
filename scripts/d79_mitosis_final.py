#!/usr/bin/env python
"""D79 part 4: the deployment detector -- 3 seeds trained on ALL 87 films' crops (same recipe as the
cross-validated one), averaged at inference. theta for the ensemble is calibrated by count matching:
on the bed (in-sample for every model alike) the 3-seed mean flags the same number of nodes as a
single seed flags at theta 0.9 (the operating point validated out-of-fold: +0.0061 on the 87 films).
Writes work/mitosis_v1/{mitosis_all_s0..2.pt, config.json, dataset-metadata.json}."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from d79_mitosis_train import MitosisNet, score_rows, train_model  # noqa: E402


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "work/d79"))
    ap.add_argument("--out", default=str(ROOT / "work/mitosis_v1"))
    ap.add_argument("--theta", type=float, default=None, help="fixed theta for the 3-seed mean (else count-matched to a single seed at 0.9)")
    ap.add_argument("--note", default=None, help="validation note written into config.json")
    args = ap.parse_args()
    d = Path(args.data); out = Path(args.out); out.mkdir(exist_ok=True)
    mm = np.load(d / "crops.npy", mmap_mode="r"); rows = pd.read_parquet(d / "rows.parquet")
    device = torch.device("cuda")
    models = []
    for s in range(3):
        print(f"seed {s}: training on all {len(rows):,} crops ({int((rows.label == 1).sum())} positives)", flush=True)
        m = train_model(mm, rows, 6, device, seed=100 + s); models.append(m)
        torch.save(m.state_dict(), out / f"mitosis_all_s{s}.pt")
    single = [score_rows(m, mm, rows, device) for m in models]
    mean = np.mean(single, axis=0)
    target = float(np.mean([(p >= 0.9).sum() for p in single]))
    ths = np.linspace(0.5, 0.99, 99)
    counts = np.array([(mean >= t).sum() for t in ths])
    theta = float(ths[int(np.argmin(np.abs(counts - target)))]) if args.theta is None else args.theta
    print(f"single-seed flagged at 0.9: {[int((p >= 0.9).sum()) for p in single]} (mean {target:.0f}); ensemble flagged at theta {theta:.2f}: {int((mean >= theta).sum())}")
    ann = rows.weight.to_numpy() == 1.0; y = rows.label.to_numpy()
    print(f"in-sample sanity (inflated): ensemble at theta: annotated flagged {int(((mean >= theta) & ann).sum())} of which true parents {int(((mean >= theta) & ann & (y == 1)).sum())} / {int((ann & (y == 1)).sum())}")
    ap_note = args.note if getattr(args, "note", None) else "D79: 5-fold by film in 6bba + 6bba->44b6; theta 0.9 single-model = +0.0061 on 87 GT films after E+->J2"
    (out / "config.json").write_text(json.dumps({"theta": round(theta, 3), "theta_veto": 0.1, "theta_kid": 0.5, "r_um": 12.0, "sister_um": [4.0, 16.0], "crop": [int(v) for v in mm.shape[1:]], "seeds": 3,
                                                 "validation": ap_note}, indent=2))
    (out / "dataset-metadata.json").write_text(json.dumps({"title": "Biohub mitosis detector v1", "id": "yuyizhu/biohub-mitosis-v1", "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
