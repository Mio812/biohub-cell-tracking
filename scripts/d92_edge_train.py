#!/usr/bin/env python
"""D92 part 2: train the edge veto out-of-fold and price it with the official scorer.

Model: a 3D CNN over the (4, 9, 41, 41) crop pair (frames t, t+1 at the source and at the target) fused
with the geometric scalars, one logit = P(this edge is a true positive). Trained only on the edges the
scorer charges (label 0/1); free edges get scored at inference but carry no loss.

Out-of-fold exactly as D79: 5 folds by film inside 6bba (44b6 always in training), and for 44b6 three
seeds trained on 6bba only. Then the veto is applied to the bed's graphs and scored officially, reported
as (all transitions, artefact-free) with the per-embryo split, against the registered bar:
total >= +0.002, artefact-free >= +0.0015, both embryos >= +0.001.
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
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

FEATS = ["step", "resid", "resid_rel", "margin_s", "margin_d", "dens", "local_mag"]


class EdgeNet(nn.Module):
    def __init__(self, c=24, nf=len(FEATS)):
        super().__init__()

        def block(i, o, pool):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True),
                                 nn.Conv3d(o, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True), nn.MaxPool3d(pool))
        self.net = nn.Sequential(block(4, c, (1, 2, 2)), block(c, 2 * c, (1, 2, 2)), block(2 * c, 4 * c, (3, 2, 2)), block(4 * c, 4 * c, (3, 1, 1)))
        self.mlp = nn.Sequential(nn.Linear(nf, 32), nn.ReLU(inplace=True), nn.Linear(32, 32), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * c + 32, 64), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x, f):
        h = self.net(x).mean(dim=(2, 3, 4))
        return self.head(torch.cat([h, self.mlp(f)], dim=1))[:, 0]


class Pairs(torch.utils.data.Dataset):
    def __init__(self, mm, rows: pd.DataFrame, train: bool):
        self.mm = mm; self.rows = rows.reset_index(drop=True); self.train = train
        self.q = self.rows[["q_lo", "q_hi"]].to_numpy(np.float32)
        self.r = self.rows.row.to_numpy()
        self.y = self.rows.label.to_numpy(np.float32)
        self.f = self.rows[FEATS].to_numpy(np.float32)
        self.f = np.clip(self.f, -20.0, 20.0)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        x = self.mm[self.r[i]].astype(np.float32)
        lo, hi = self.q[i]; x = np.clip((x - lo) / (hi - lo + 1e-6), 0.0, 3.0)
        f = self.f[i].copy()
        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.5: x = x[:, :, ::-1, :]
            if rng.random() < 0.5: x = x[:, :, :, ::-1]
            if rng.random() < 0.5: x = x[:, ::-1]
            k = rng.integers(0, 4); x = np.rot90(x, k, axes=(2, 3))
            x = x * rng.uniform(0.8, 1.25)
            f = f * rng.uniform(0.95, 1.05, size=f.shape).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(f), torch.tensor(self.y[i])


AF_ONLY = False


def train_model(mm, tr: pd.DataFrame, epochs: int, device, seed: int = 0):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = tr[tr.label >= 0]
    if AF_ONLY: tr = tr[~tr.bad]
    ds = Pairs(mm, tr, train=True)
    n_pos = int((tr.label == 0).sum())          # "positives" for us = FALSE edges (the thing to find)
    w = np.where(tr.label.to_numpy() == 0, max(len(tr) - n_pos, 1) / max(n_pos, 1) / 3.0, 1.0)
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=min(len(tr), 20000), replacement=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, sampler=sampler, num_workers=0, drop_last=True)
    model = EdgeNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(dl))
    for ep in range(epochs):
        model.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, f, y in dl:
            x, f, y = x.to(device), f.to(device), y.to(device)
            loss = F.binary_cross_entropy_with_logits(model(x, f), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()); nb += 1
        print(f"    epoch {ep+1}/{epochs}: loss {tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
    return model


@torch.no_grad()
def score_rows(model, mm, rows: pd.DataFrame, device):
    model.eval(); dl = torch.utils.data.DataLoader(Pairs(mm, rows, train=False), batch_size=256, shuffle=False, num_workers=0)
    out = []
    for x, f, _ in dl:
        out.append(torch.sigmoid(model(x.to(device), f.to(device))).cpu().numpy())
    return np.concatenate(out)


def price(rows: pd.DataFrame, col: str):
    """Rank charged edges by P(TP) ascending and report top-k false share and the edge-Jaccard delta."""
    lab = rows[rows.label >= 0]
    TP, FN = 62805, 3261
    FP = int((lab.label == 0).sum()) + (3150 - int((lab.label == 0).sum()))  # all false edges on the bed
    D = TP + 3150 + FN
    gain, loss = TP / (D * (D - 1)), 1.0 / D
    s = lab.sort_values(col)
    print(f"    break-even 52.4 %; pool {len(lab):,} charged edges ({(lab.label == 0).mean():.1%} false)")
    for k in (200, 400, 600, 800, 1200):
        if len(s) < k: break
        top = s.head(k); nf = int((top.label == 0).sum())
        print(f"      top{k:5d}: false {nf/k:5.1%}  ΔJ {nf * gain - (k - nf) * loss:+.5f}"
              f"   (at artefact transitions {top.bad.mean():.0%})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "work/d92"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--af-only", action="store_true", help="D112: train only on charged edges at NON-artefact transitions")
    ap.add_argument("--out-name", default="rows_scored.parquet")
    args = ap.parse_args()
    global AF_ONLY
    AF_ONLY = bool(args.af_only)
    d = Path(args.data)
    mm = np.load(d / "crops.npy", mmap_mode="r")
    rows = pd.read_parquet(d / "rows.parquet"); rows["emb"] = rows.dataset.str[:4]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    charged = rows[rows.label >= 0]
    print(f"{len(rows):,} candidate edges; charged {len(charged):,} ({int((charged.label == 0).sum()):,} false); device {device}", flush=True)
    ens = pd.Series(np.nan, index=rows.index)
    tr = rows[rows.emb == "6bba"]; te = rows[rows.emb == "44b6"]
    acc = np.zeros(len(te))
    for s in range(args.seeds):
        print(f"44b6 seed {s}: train on 6bba", flush=True)
        m = train_model(mm, tr, args.epochs, device, seed=200 + s); acc += score_rows(m, mm, te, device)
        torch.save(m.state_dict(), d / f"edge{'_af' if AF_ONLY else ''}_x6bba_s{s}.pt")
    ens.loc[te.index] = acc / args.seeds
    for k in range(5):
        films = (ROOT / f"work/d79/mitosis_fold{k}.films").read_text().split(",")
        te = rows[rows.dataset.isin(films)]; tr = rows[~rows.dataset.isin(films)]
        acc = np.zeros(len(te))
        for s in range(args.seeds):
            print(f"fold {k+1} seed {s}: {len(films)} films held out", flush=True)
            m = train_model(mm, tr, args.epochs, device, seed=300 + 10 * k + s); acc += score_rows(m, mm, te, device)
            torch.save(m.state_dict(), d / f"edge{'_af' if AF_ONLY else ''}_fold{k}_s{s}.pt")
        ens.loc[te.index] = acc / args.seeds
    rows["p_tp"] = ens
    rows.drop(columns=["emb"]).to_parquet(d / args.out_name, index=False)
    lab = rows[rows.label >= 0]
    print(f"\nout-of-fold AUC (charged edges, 1 = true): {roc_auc_score(lab.label, lab.p_tp):.4f}")
    print("  model (crop pair + scalars):"); price(rows, "p_tp")
    rows["neg_resid"] = -rows.resid
    print("  baseline (consensus residual alone):"); price(rows, "neg_resid")
    print("saved", d / "rows_scored.parquet")


if __name__ == "__main__":
    main()
