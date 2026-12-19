"""Re-evaluate the earlier CNN+BiLSTM+attention model on held-out PEOPLE.

The original project (84.96% test accuracy) used a random stratified split, so
the same volunteers appeared in training and test. This script trains the same
architecture (copied from the course project's model.py) on the leave-two-
volunteers-out folds used by csi_mae.py, with the original optimiser settings
(Adam, lr 1e-3, weight decay 1e-4, cosine schedule) and a fixed epoch budget.

Usage:
  python baseline_cnnlstm.py --fold f0 --threads 4
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from csi_mae import FOLDS, label_subset, load_fold


class CNNLSTMHybrid(nn.Module):
    """Same architecture as the earlier WiAR project (multi-scale CNN -> 2-layer BiLSTM -> attention)."""

    def __init__(self, input_size=30, cnn_out=64, kernels=(3, 5, 7), hidden=128, layers=2,
                 num_classes=16, dropout=0.5):
        super().__init__()
        self.cnn_layers = nn.ModuleList([
            nn.Sequential(nn.Conv1d(input_size, cnn_out, k, padding=k // 2), nn.BatchNorm1d(cnn_out),
                          nn.ReLU(), nn.Dropout(dropout * 0.4)) for k in kernels])
        self.cnn_combine = nn.Sequential(
            nn.Conv1d(cnn_out * len(kernels), cnn_out * 2, 3, padding=1), nn.BatchNorm1d(cnn_out * 2),
            nn.ReLU(), nn.Dropout(dropout * 0.4))
        self.lstm = nn.LSTM(cnn_out * 2, hidden, layers, batch_first=True, dropout=dropout,
                            bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.Tanh(), nn.Linear(2 * hidden, 1))
        self.fc = nn.Sequential(
            nn.Linear(2 * hidden, 256), nn.ReLU(), nn.Dropout(dropout), nn.BatchNorm1d(256),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.BatchNorm1d(128),
            nn.Linear(128, num_classes))

    def forward(self, x):
        h = x.transpose(1, 2)
        h = self.cnn_combine(torch.cat([layer(h) for layer in self.cnn_layers], dim=1)).transpose(1, 2)
        out, _ = self.lstm(h)
        w = F.softmax(self.attention(out), dim=1)
        return self.fc((out * w).sum(dim=1))


def run(Xtr, ytr, Xte, yte, frac, epochs, seed, bs=32):
    torch.manual_seed(seed)
    idx = torch.from_numpy(label_subset(ytr.numpy(), frac, seed))
    Xs, ys = Xtr[idx], ytr[idx]
    model = CNNLSTMHybrid()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    steps = math.ceil(len(Xs) / bs)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xs))
        for it in range(steps):
            j = perm[it * bs:(it + 1) * bs]
            if len(j) < 2:  # BatchNorm needs more than one sample
                continue
            loss = F.cross_entropy(model(Xs[j]), ys[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(Xte[i:i + 256]).argmax(1) for i in range(0, len(Xte), 256)]).numpy()
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wiar_350.npz")
    ap.add_argument("--fold", default="f0", choices=list(FOLDS) + ["random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--epochs_low", type=int, default=100)
    ap.add_argument("--fracs", default="1.0,0.1")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    Xtr, ytr, Xte, yte = load_fold(args.data, args.fold, args.seed)
    result = {"fold": args.fold, "strategy": "cnn_bilstm", "seed": args.seed,
              "n_train": len(Xtr), "n_test": len(Xte)}
    t0 = time.time()
    for frac in [float(f) for f in args.fracs.split(",")]:
        key = f"{int(round(frac * 100))}"
        ep = args.epochs if frac >= 1.0 else args.epochs_low
        acc, f1 = run(Xtr, ytr, Xte, yte, frac, ep, args.seed)
        result[f"ft{key}_acc"], result[f"ft{key}_f1"] = acc, f1
        print(f"[{args.fold} cnn_bilstm] labels {key}%: acc {acc:.4f} f1 {f1:.4f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    result["total_min"] = round((time.time() - t0) / 60, 2)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
