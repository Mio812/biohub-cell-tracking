#!/usr/bin/env python
"""D117 part 2: train the continuation-comparison model out-of-fold and price the retarget it implies.

Model: 3D CNN over (6, 9, 41, 41) - frames t, t+1 at s, at candidate A and at candidate B - fused with
dist(s, A), dist(s, B); one logit = P(A is s's continuation). Trained ONLY on the GT triplets ("train" rows),
out-of-fold by film exactly as D79 (5 folds in 6bba with 44b6 in training; 3 seeds on 6bba for 44b6).
Augmentation applies one rigid transform (flip / rot90) to all six crops alike, so geometry stays consistent.

Then each "eval" row (A = the stack's current target d, B = the nearest free node d2) is scored out-of-fold.
A retarget s -> d2 is made when P(A) < tau. Priced per the metric: a fix (row label 0) converts FP -> TP,
~+2.76e-5; a break (row label 1) turns a TP into FP + FN, ~-2.9e-5; unlabelled moves are neutral for edges.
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent


class CompNet(nn.Module):
    def __init__(self, c=24):
        super().__init__()

        def block(i, o, pool):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True),
                                 nn.Conv3d(o, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True), nn.MaxPool3d(pool))
        self.net = nn.Sequential(block(6, c, (1, 2, 2)), block(c, 2 * c, (1, 2, 2)), block(2 * c, 4 * c, (3, 2, 2)), block(4 * c, 4 * c, (3, 1, 1)))
        self.mlp = nn.Sequential(nn.Linear(3, 16), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * c + 16, 64), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x, f):
        return self.head(torch.cat([self.net(x).mean(dim=(2, 3, 4)), self.mlp(f)], dim=1))[:, 0]


class Trip(torch.utils.data.Dataset):
    def __init__(self, mm, rows, train):
        self.mm = mm; self.rows = rows.reset_index(drop=True); self.train = train
        self.q = self.rows[["q_lo", "q_hi"]].to_numpy(np.float32); self.r = self.rows.row.to_numpy()
        self.y = self.rows.label.clip(lower=0).to_numpy(np.float32)
        da, db = self.rows.dist_a.to_numpy(np.float32), self.rows.dist_b.to_numpy(np.float32)
        self.f = np.stack([da / 8.0, db / 8.0, (da - db) / 8.0], axis=1).astype(np.float32)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        x = self.mm[self.r[i]].astype(np.float32)
        lo, hi = self.q[i]; x = np.clip((x - lo) / (hi - lo + 1e-6), 0.0, 3.0)
        f = self.f[i].copy(); y = self.y[i]
        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.5: x = x[:, :, ::-1, :]
            if rng.random() < 0.5: x = x[:, :, :, ::-1]
            if rng.random() < 0.5: x = x[:, ::-1]
            x = np.rot90(x, rng.integers(0, 4), axes=(2, 3))
            x = x * rng.uniform(0.8, 1.25)
            if rng.random() < 0.5:                       # swap the A/B slots (and the label, and the distances)
                x = x[[0, 1, 4, 5, 2, 3]]; f = np.array([f[1], f[0], -f[2]], np.float32); y = 1.0 - y
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(f), torch.tensor(y)


def train_model(mm, tr, epochs, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dl = torch.utils.data.DataLoader(Trip(mm, tr, True), batch_size=64, shuffle=True, num_workers=0, drop_last=True)
    m = CompNet().to(device); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(dl))
    for ep in range(epochs):
        m.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, f, y in dl:
            x, f, y = x.to(device), f.to(device), y.to(device)
            loss = F.binary_cross_entropy_with_logits(m(x, f), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step(); sch.step()
            tot += float(loss.detach()); nb += 1
        print(f"    epoch {ep + 1}/{epochs}: loss {tot / max(nb, 1):.4f} ({time.time() - t0:.0f}s)", flush=True)
    return m


@torch.no_grad()
def score(m, mm, rows, device):
    m.eval(); dl = torch.utils.data.DataLoader(Trip(mm, rows, False), batch_size=256, shuffle=False, num_workers=0)
    return np.concatenate([torch.sigmoid(m(x.to(device), f.to(device))).cpu().numpy() for x, f, _ in dl])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "work/d117"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    d = Path(args.data); mm = np.load(d / "crops.npy", mmap_mode="r")
    rows = pd.read_parquet(d / "rows.parquet"); rows["emb"] = rows.dataset.str[:4]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trn, ev = rows[rows.split == "train"], rows[rows.split == "eval"]
    print(f"train triplets {len(trn):,}; eval candidates {len(ev):,}; device {dev}", flush=True)
    p = pd.Series(np.nan, index=rows.index)
    folds = [("44b6", trn[trn.emb == "6bba"], rows[rows.emb == "44b6"])]
    for k in range(5):
        films = (ROOT / f"work/d79/mitosis_fold{k}.films").read_text().split(",")
        folds.append((f"fold{k}", trn[~trn.dataset.isin(films)], rows[rows.dataset.isin(films)]))
    for name, tr, te in folds:
        acc = np.zeros(len(te))
        for s in range(args.seeds):
            print(f"{name} seed {s}: {len(tr):,} train triplets", flush=True)
            m = train_model(mm, tr, args.epochs, dev, seed=hash((name, s)) % 10000)
            acc += score(m, mm, te, dev)
            torch.save(m.state_dict(), d / f"comp_{name}_s{s}.pt")
        p.loc[te.index] = acc / args.seeds
    rows["p_a"] = p
    rows.drop(columns=["emb"]).to_parquet(d / "rows_scored.parquet", index=False)
    t = rows[rows.split == "train"]
    print(f"\nout-of-fold triplet accuracy (held-out GT triplets): {((t.p_a >= 0.5) == (t.label == 1)).mean():.4f}, AUC {roc_auc_score(t.label, t.p_a):.4f}")
    e = rows[(rows.split == "eval") & (rows.label >= 0)]
    print(f"eval candidates with a label: {len(e)} (keep {int((e.label == 1).sum())}, retarget {int((e.label == 0).sum())}); AUC {roc_auc_score(e.label, e.p_a):.4f}")
    D = 62805 + 3150 + 3261; fix, brk = (1 + 0.9074) / D, 2.0 / D
    ea = rows[rows.split == "eval"]
    for tau in (0.02, 0.05, 0.1, 0.2, 0.3):
        sel = ea[ea.p_a < tau]; nf = int((sel.label == 0).sum()); nb = int((sel.label == 1).sum())
        print(f"  retarget when P(current) < {tau:4.2f}: {len(sel):6,} moves, fixes {nf:4d}, breaks {nb:4d}, unlabelled {int((sel.label == -1).sum()):6,} -> value {nf * fix - nb * brk:+.5f}")


if __name__ == "__main__":
    main()
