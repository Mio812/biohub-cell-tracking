#!/usr/bin/env python
"""D79 part 2: train and evaluate the parent-centric mitosis detector, cross-embryo.

Input: work/d79/crops.npy (N, 3, 9, 29, 29) int16 + rows.parquet. Normalisation per film with the
zarr 0.001/0.999 quantiles (as the stack does), clamp to [0, 3]. Augmentation: random flips in y/x,
rot90 in y/x, z flip, intensity scale 0.8-1.25, small xy shift (roll +-2). Model: small 3D CNN with
temporal-channel input (3 frames as channels), 4 conv blocks, global pooling, 1 logit.
Loss: weighted BCE (positives upweighted to a 1:20 effective ratio, sampled negatives weight 0.5).
Evaluation on the held-out embryo: AUC on annotated nodes, precision at recall 0.3 / 0.5 among
annotated nodes (what the metric charges), and the score distribution of unmatched nodes.
Directions: train 6bba -> test 44b6, train 44b6 -> test 6bba; plus 5-fold by film inside 6bba.
Per-node scores of every held-out node are saved for the application step (d79_mitosis_apply).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_recall_curve

ROOT = Path(__file__).resolve().parent.parent


class MitosisNet(nn.Module):
    def __init__(self, c=24, in_ch=3):
        super().__init__()
        def block(i, o, pool):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True),
                                 nn.Conv3d(o, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True), nn.MaxPool3d(pool))
        self.net = nn.Sequential(block(in_ch, c, (1, 2, 2)), block(c, 2 * c, (1, 2, 2)), block(2 * c, 4 * c, (3, 2, 2)), block(4 * c, 4 * c, (3, 1, 1)))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * c, 64), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        h = self.net(x)                       # (B, C, 1, 3, 3)
        h = h.mean(dim=(2, 3, 4))
        return self.head(h)[:, 0]


class Crops(torch.utils.data.Dataset):
    def __init__(self, mm, rows: pd.DataFrame, train: bool):
        self.mm = mm; self.rows = rows.reset_index(drop=True); self.train = train
        self.q = self.rows[["q_lo", "q_hi"]].to_numpy(np.float32); self.r = self.rows.row.to_numpy(); self.y = self.rows.label.to_numpy(np.float32); self.w = self.rows.weight.to_numpy(np.float32)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        x = self.mm[self.r[i]].astype(np.float32)
        lo, hi = self.q[i]; x = np.clip((x - lo) / (hi - lo + 1e-6), 0.0, 3.0)
        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.5: x = x[:, :, ::-1, :]
            if rng.random() < 0.5: x = x[:, :, :, ::-1]
            if rng.random() < 0.5: x = x[:, ::-1]
            k = rng.integers(0, 4); x = np.rot90(x, k, axes=(2, 3))
            x = x * rng.uniform(0.8, 1.25)
            dy, dx = rng.integers(-2, 3, size=2); x = np.roll(x, (dy, dx), axis=(2, 3))
            if rng.random() < 0.3:  # drop temporal context sometimes so the frame-t cue must carry
                x = x.copy(); x[0] = x[x.shape[0] // 2]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(self.y[i]), torch.tensor(self.w[i])


def train_model(mm, tr: pd.DataFrame, epochs: int, device, pos_ratio: float = 20.0, seed: int = 0):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = Crops(mm, tr, train=True)
    n_pos = int((tr.label == 1).sum()); n_neg = len(tr) - n_pos
    # oversample positives by a weighted sampler to a 1:pos_ratio mix
    sw = np.where(tr.label.to_numpy() == 1, n_neg / max(n_pos, 1) / pos_ratio, 1.0) * tr.weight.to_numpy()
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), num_samples=min(len(tr), 60000), replacement=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, sampler=sampler, num_workers=0, drop_last=True)
    model = MitosisNet(in_ch=int(mm.shape[1])).to(device); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(dl))
    for ep in range(epochs):
        model.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y, w in dl:
            x, y, w = x.to(device), y.to(device), w.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logit = model(x)
            loss = (F.binary_cross_entropy_with_logits(logit.float(), y, reduction="none") * w).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss); nb += 1
        print(f"    epoch {ep+1}/{epochs}: loss {tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
    return model


@torch.no_grad()
def score_rows(model, mm, rows: pd.DataFrame, device):
    model.eval(); ds = Crops(mm, rows, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    out = []
    for x, _, _ in dl:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(x.to(device)).float()).cpu().numpy())
    return np.concatenate(out)


def report(name, te: pd.DataFrame, p: np.ndarray):
    ann = te.weight.to_numpy() == 1.0
    y = te.label.to_numpy()[ann]; s = p[ann]
    auc = roc_auc_score(y, s) if y.sum() > 0 and y.sum() < len(y) else float("nan")
    prec, rec, thr = precision_recall_curve(y, s)
    def p_at(r):
        ok = rec >= r
        return float(prec[ok].max()) if ok.any() else float("nan")
    un = p[~ann]
    print(f"  {name}: annotated {len(y):,} (pos {int(y.sum())}) AUC {auc:.3f} | precision@recall 0.3 {p_at(0.3):.3f}, 0.5 {p_at(0.5):.3f}, 0.7 {p_at(0.7):.3f} | "
          f"unmatched nodes {len(un):,}: frac > 0.5 {(un > 0.5).mean():.4f}, > 0.9 {(un > 0.9).mean():.4f}", flush=True)
    return auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "work/d79"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--folds6", type=int, default=0, help="also k-fold by film inside 6bba")
    ap.add_argument("--folds-only", action="store_true")
    args = ap.parse_args()
    d = Path(args.data); mm = np.load(d / "crops.npy", mmap_mode="r"); rows = pd.read_parquet(d / "rows.parquet")
    rows["emb"] = rows.dataset.str[:4]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(rows):,} crops; positives {int((rows.label == 1).sum())}; device {device}", flush=True)
    scores = pd.Series(np.nan, index=rows.index)
    for tr_emb, te_emb in ((("6bba", "44b6"), ("44b6", "6bba")) if not args.folds_only else ()):
        tr = rows[rows.emb == tr_emb]; te = rows[rows.emb == te_emb]
        print(f"train {tr_emb} ({int((tr.label == 1).sum())} pos) -> test {te_emb} ({int((te.label == 1).sum())} pos)", flush=True)
        model = train_model(mm, tr, args.epochs, device)
        p = score_rows(model, mm, te, device); report(f"{tr_emb}->{te_emb}", te, p)
        scores.loc[te.index] = p
        torch.save(model.state_dict(), d / f"mitosis_{tr_emb}.pt")
    if args.folds6:
        films = sorted(rows[rows.emb == "6bba"].dataset.unique()); rng = np.random.default_rng(0); rng.shuffle(films)
        folds = np.array_split(films, args.folds6); s6 = pd.Series(np.nan, index=rows.index)
        for k, fold in enumerate(folds):
            te = rows[rows.dataset.isin(fold)]; tr = rows[~rows.dataset.isin(fold)]   # both embryos minus the fold
            print(f"6bba fold {k+1}/{args.folds6}: {len(fold)} films held out ({int((te.label == 1).sum())} pos)", flush=True)
            model = train_model(mm, tr, args.epochs, device, seed=k); p = score_rows(model, mm, te, device); report(f"fold {k+1}", te, p); s6.loc[te.index] = p
            torch.save(model.state_dict(), d / f"mitosis_fold{k}.pt"); (d / f"mitosis_fold{k}.films").write_text(",".join(fold))
        te6 = rows[rows.emb == "6bba"]; report("6bba all folds (44b6 included in training)", te6, s6.loc[te6.index].to_numpy())
        rows["score_cv"] = s6
    if not args.folds_only: rows["score_xemb"] = scores
    else:
        old = pd.read_parquet(d / "rows_scored.parquet")
        for c in ("score_xemb", "score_use"):
            if c in old.columns: rows[c] = old[c].to_numpy()
    rows.to_parquet(d / "rows_scored.parquet", index=False)
    print("saved", d / "rows_scored.parquet")


if __name__ == "__main__":
    main()
