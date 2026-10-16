#!/usr/bin/env python
"""Cache the image shift (coarse FFT, as in J) for every transition of the 87 films, plus a
refined shift from a local full-resolution NCC search around the coarse peak."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from biohub.data import SCALE_ARR, open_volume, read_frame
from d59_image_shift_relink import image_shift
sub = pd.read_csv(ROOT / "work/anatomy_out/submission.csv")
out = {}
def ncc_at(a, b, dz, dy, dx):
    Z, Y, X = a.shape
    za, zb = max(0, dz), max(0, -dz); ya, yb = max(0, dy), max(0, -dy); xa, xb = max(0, dx), max(0, -dx)
    sa = a[za:Z - zb or Z, ya:Y - yb or Y, xa:X - xb or X]; sb = b[zb:Z - za or Z, yb:Y - ya or Y, xb:X - xa or X]
    sa = sa - sa.mean(); sb = sb - sb.mean()
    return float((sa * sb).sum() / (np.sqrt((sa * sa).sum() * (sb * sb).sum()) + 1e-9))
for ds in sorted(sub.dataset.unique()):
    vol = open_volume(ROOT / f"data/train/{ds}.zarr"); T = vol.shape[0]
    V = np.zeros((T - 1, 3)); VR = np.zeros((T - 1, 3)); R = np.zeros(T - 1)
    prev = read_frame(vol, 0)
    for t in range(T - 1):
        cur = read_frame(vol, t + 1)
        v, ratio = image_shift(prev, cur); V[t] = v; R[t] = ratio
        if np.linalg.norm(v) >= 4.0:
            # refine on 2x-pooled full-res: search +-1 slice, +-3 voxels xy around the coarse peak (b ~ a shifted by +v)
            vv = np.round(v / SCALE_ARR).astype(int)
            a2 = prev[:, ::2, ::2].astype(np.float32); b2 = cur[:, ::2, ::2].astype(np.float32)
            best = (-2, None)
            for dz in (-1, 0, 1):
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        s = (vv[0] + dz, vv[1] // 2 + dy, vv[2] // 2 + dx)
                        c = ncc_at(a2, b2, -s[0], -s[1], -s[2])   # b(x) = a(x - v): shift a by +v to overlay b
                        if c > best[0]: best = (c, s)
            s = best[1]; VR[t] = np.array([s[0], s[1] * 2, s[2] * 2]) * SCALE_ARR
        else:
            VR[t] = v
        prev = cur
    out[ds] = (V, VR, R)
    np.savez(ROOT / f"work/shifts/{ds}.npz", v=V, vr=VR, ratio=R)
    print(f"  {ds}: {int((np.linalg.norm(V, axis=1) >= 4).sum())} transitions with |v| >= 4", flush=True)
print("cached")
