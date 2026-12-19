"""Difficulty-guided masked pretraining for WiFi CSI activity recognition (WiAR).

One run = one (fold, strategy, seed). It pretrains a small masked autoencoder on
unlabeled CSI from the training volunteers, then measures how useful the encoder
is for recognising 16 activities of people it has never seen.

Strategies
  supervised    no pretraining; the encoder is trained from scratch on labels
  random        MAE with random masking (standard baseline)
  random_diff   random masking + difficulty estimator trained (lambda=1) but NOT
                used for masking (alpha stays 0). Matched control: same losses
                and compute as hard_mask, only the mask choice differs.
  hard_mask     learned difficulty; the hardest units are MASKED
                (Hard Patches Mining / DAH-CrossMAE direction)
  hard_visible  learned difficulty; the hardest units are kept VISIBLE
                (the direction used by CIG-MAE's information-guided masking)
  energy_mask   no learning; units with the highest motion energy (temporal std)
                are MASKED (simple physics-style heuristic)

Design (mirrors the DAH-CrossMAE thesis where it makes sense for 1-D CSI)
  * CSI sample (350 x 30) -> 25 time patches of 14 steps x 30 subcarriers (--patch 14)
  * Transformer encoder sees only visible patches
  * CrossMAE-style decoder: one query per masked patch cross-attends to the
    visible encoder tokens; masked patches never attend to each other
  * Difficulty head on full-pass encoder tokens, trained with the pairwise
    ranking loss of the thesis (BCE on sigma(d_i - d_j) vs 1[l_i > l_j])
  * EMA teacher (cosine momentum 0.996 -> 1) scores all 25 patches before masking
  * Curriculum: alpha = 0 for the first 10% of epochs, then linear to 0.5
  * Reconstruction targets are globally standardised CSI, NOT per-patch
    normalised: per-patch normalisation turns near-static patches into
    amplified noise, which would make "difficulty" mean "noise".

Evaluation (fixed budgets, last-epoch numbers, no test-set model selection)
  * linear probe on frozen mean-pooled features (100% and 10% of labels)
  * full fine-tuning (100% and 10% of labels)
  * mechanism: Spearman correlations between predicted difficulty, measured
    per-patch reconstruction loss and motion energy on the held-out people
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

STRATEGIES = ["supervised", "random", "random_diff", "hard_mask", "hard_visible", "energy_mask"]
LEARNED = {"hard_mask", "hard_visible"}
USES_DIFF_LOSS = {"random_diff", "hard_mask", "hard_visible"}
# Leave-two-volunteers-out folds: every volunteer is held out exactly once.
FOLDS = {"f0": ("A", "B"), "f1": ("C", "D"), "f2": ("E", "F"), "f3": ("G", "H"), "f4": ("I", "J")}


# ----------------------------------------------------------------------------- data
def load_fold(path, fold, seed, norm="global"):
    d = np.load(path)
    X, y, vol = d["X"], d["y"], d["vol"]
    if norm == "static":
        # Remove each recording's own time-averaged subcarrier profile (the static
        # channel). In WiAR that profile identifies the volunteer, not the activity.
        X = X - X.mean(axis=1, keepdims=True)
    if fold == "random":  # stratified 70/30 split over all volunteers (in-distribution reference)
        rng = np.random.RandomState(seed)
        tr = np.zeros(len(y), bool)
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            tr[idx[: int(round(0.7 * len(idx)))]] = True
        te = ~tr
    else:
        held = FOLDS[fold]
        te = np.isin(vol, held)
        tr = ~te
    Xtr, Xte = X[tr], X[te]
    mu = Xtr.mean(axis=(0, 1), keepdims=True)          # per-subcarrier stats from training people only
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    return (torch.from_numpy(Xtr.astype(np.float32)), torch.from_numpy(y[tr]),
            torch.from_numpy(Xte.astype(np.float32)), torch.from_numpy(y[te]))


def label_subset(y, frac, seed):
    """Stratified subset of label indices (at least one per class)."""
    if frac >= 1.0:
        return np.arange(len(y))
    rng = np.random.RandomState(seed + 1000)
    keep = []
    y = np.asarray(y)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        keep.extend(idx[: max(1, int(round(frac * len(idx))))])
    return np.sort(np.asarray(keep))


def patchify(x, p):
    b, t, c = x.shape
    n = t // p
    return x[:, : n * p].reshape(b, n, p * c)


def motion_energy(patches, p, c=30):
    b, n, _ = patches.shape
    return patches.reshape(b, n, p, c).std(dim=2).mean(dim=-1)  # (B, N)


def gather_tokens(x, idx):
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


# ----------------------------------------------------------------------------- model
def sincos_1d(n, dim):
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    omega = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim)
    pe[:, 0::2] = torch.sin(pos * omega)
    pe[:, 1::2] = torch.cos(pos * omega)
    return pe.unsqueeze(0)


class Encoder(nn.Module):
    def __init__(self, n_tokens, patch_dim, dim=128, depth=4, heads=4):
        super().__init__()
        self.embed = nn.Linear(patch_dim, dim)
        self.register_buffer("pos", sincos_1d(n_tokens, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, patches, keep_idx=None):
        h = self.embed(patches) + self.pos
        if keep_idx is not None:
            h = gather_tokens(h, keep_idx)
        return self.norm(self.blocks(h))


class CrossBlock(nn.Module):
    """Query-only block: masked queries attend to visible tokens, never to each other."""

    def __init__(self, dim, heads):
        super().__init__()
        self.nq, self.nkv, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q, kv):
        kv = self.nkv(kv)
        q = q + self.attn(self.nq(q), kv, kv, need_weights=False)[0]
        return q + self.mlp(self.n2(q))


class CrossDecoder(nn.Module):
    def __init__(self, n_tokens, enc_dim, patch_dim, dim=128, depth=2, heads=4):
        super().__init__()
        self.proj = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.register_buffer("pos", sincos_1d(n_tokens, dim))
        self.blocks = nn.ModuleList([CrossBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, patch_dim)

    def forward(self, enc_visible, keep_idx, mask_idx):
        pos = self.pos.expand(enc_visible.size(0), -1, -1)
        kv = self.proj(enc_visible) + gather_tokens(pos, keep_idx)
        q = self.mask_token + gather_tokens(pos, mask_idx)
        for blk in self.blocks:
            q = blk(q, kv)
        return self.head(self.norm(q))


class CSIMAE(nn.Module):
    def __init__(self, n_tokens, patch_dim, dim=128, depth=4, dec_depth=2, heads=4):
        super().__init__()
        self.encoder = Encoder(n_tokens, patch_dim, dim, depth, heads)
        self.decoder = CrossDecoder(n_tokens, dim, patch_dim, dim, dec_depth, heads)
        self.diff_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def reconstruct(self, patches, keep_idx, mask_idx):
        pred = self.decoder(self.encoder(patches, keep_idx), keep_idx, mask_idx)
        target = gather_tokens(patches, mask_idx)
        return ((pred - target) ** 2).mean(-1)  # per masked unit loss (B, K)

    def difficulty(self, patches):
        return self.diff_head(self.encoder(patches)).squeeze(-1)  # (B, N), higher = harder


def choose_mask(scores, n_tokens, n_mask, alpha, direction, batch):
    """Random masking, with a fraction alpha of the chosen set picked by score.

    direction='mask':    the alpha * n_mask highest-score units are forced into the masked set
    direction='visible': the alpha * n_keep highest-score units are forced into the visible set
    The rest of the set is filled at random, so the mask stays stochastic.
    """
    prio = torch.rand(batch, n_tokens)
    if scores is not None and alpha > 0:
        if direction == "mask":
            k = int(round(alpha * n_mask))
            if k > 0:
                prio.scatter_(1, scores.topk(k, dim=1).indices, 2.0)
        else:
            k = int(round(alpha * (n_tokens - n_mask)))
            if k > 0:
                prio.scatter_(1, scores.topk(k, dim=1).indices, -1.0)
    order = prio.argsort(dim=1, descending=True)
    mask_idx = order[:, :n_mask].sort(dim=1).values
    keep_idx = order[:, n_mask:].sort(dim=1).values
    return keep_idx, mask_idx


def rank_loss(d, l):
    """Pairwise ranking loss of the thesis: BCE(sigma(d_i - d_j), 1[l_i > l_j]) over i != j."""
    k = d.size(1)
    off = ~torch.eye(k, dtype=torch.bool)
    logits = (d.unsqueeze(2) - d.unsqueeze(1))[:, off]
    target = (l.unsqueeze(2) > l.unsqueeze(1)).float()[:, off]
    return F.binary_cross_entropy_with_logits(logits, target)


def rowwise_spearman(a, b):
    ra = a.argsort(1).argsort(1).float()
    rb = b.argsort(1).argsort(1).float()
    ra = ra - ra.mean(1, keepdim=True)
    rb = rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1) + 1e-8)


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


# ----------------------------------------------------------------------------- pretraining
def pretrain(model, Xtr, args, log):
    p, n_tokens = args.patch, Xtr.shape[1] // args.patch
    n_mask = int(round(args.mask_ratio * n_tokens))
    strategy = args.strategy
    use_diff = strategy in USES_DIFF_LOSS
    teacher = None
    if strategy in LEARNED:
        teacher = copy.deepcopy(model)
        for prm in teacher.parameters():
            prm.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.pt_lr, betas=(0.9, 0.95), weight_decay=0.05)
    bs = args.pt_bs
    steps = math.ceil(len(Xtr) / bs)
    total = steps * args.pt_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps * max(1, args.pt_epochs // 10), total))
    warm_ep = max(1, int(round(0.1 * args.pt_epochs)))
    step = 0
    curves = []
    for ep in range(args.pt_epochs):
        alpha = 0.0 if ep < warm_ep else args.alpha_max * (ep - warm_ep + 1) / (args.pt_epochs - warm_ep)
        if strategy in ("random", "random_diff", "supervised"):
            alpha = 0.0
        model.train()
        perm = torch.randperm(len(Xtr))
        t0, s_rec, s_dif, s_rho, nb = time.time(), 0.0, 0.0, 0.0, 0
        for it in range(steps):
            patches = patchify(Xtr[perm[it * bs:(it + 1) * bs]], p)
            b = patches.size(0)
            scores = None
            if alpha > 0 and strategy in LEARNED:
                with torch.no_grad():
                    scores = teacher.difficulty(patches)
            elif alpha > 0 and strategy == "energy_mask":
                scores = motion_energy(patches, p)
            direction = "visible" if strategy == "hard_visible" else "mask"
            keep_idx, mask_idx = choose_mask(scores, n_tokens, n_mask, alpha, direction, b)
            per_unit = model.reconstruct(patches, keep_idx, mask_idx)
            loss = per_unit.mean()
            s_rec += loss.item()
            if use_diff:
                d_masked = torch.gather(model.difficulty(patches), 1, mask_idx)
                ld = rank_loss(d_masked, per_unit.detach())
                loss = loss + args.lam * ld
                s_dif += ld.item()
                s_rho += rowwise_spearman(d_masked.detach(), per_unit.detach()).mean().item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            step += 1
            if teacher is not None:  # EMA teacher, cosine momentum 0.996 -> 1.0
                m = 1.0 - (1.0 - 0.996) * (math.cos(math.pi * step / total) + 1) / 2
                with torch.no_grad():
                    for pt, ps in zip(teacher.parameters(), model.parameters()):
                        pt.mul_(m).add_(ps.detach(), alpha=1 - m)
            nb += 1
        row = {"epoch": ep + 1, "alpha": round(alpha, 4), "rec_loss": s_rec / nb,
               "sec": round(time.time() - t0, 2)}
        if use_diff:
            row.update({"rank_loss": s_dif / nb, "train_spearman": s_rho / nb})
        curves.append(row)
        if (ep + 1) % max(1, args.pt_epochs // 10) == 0 or ep == 0:
            log(f"  pretrain ep {ep + 1:3d}/{args.pt_epochs} " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "epoch"))
    return curves


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def features(encoder, X, p, bs=256):
    encoder.eval()
    return torch.cat([encoder(patchify(X[i:i + bs], p)).mean(1) for i in range(0, len(X), bs)]).numpy()


def linear_probe(encoder, Xtr, ytr, Xte, yte, p, frac, seed):
    ftr, fte = features(encoder, Xtr, p), features(encoder, Xte, p)
    idx = label_subset(ytr.numpy(), frac, seed)
    sc = StandardScaler().fit(ftr[idx])
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(ftr[idx]), ytr.numpy()[idx])
    pred = clf.predict(sc.transform(fte))
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


def finetune(encoder, Xtr, ytr, Xte, yte, args, frac, seed):
    torch.manual_seed(seed)
    enc = copy.deepcopy(encoder)
    head = nn.Sequential(nn.LayerNorm(args.dim), nn.Linear(args.dim, 16))
    params = list(enc.parameters()) + list(head.parameters())
    idx = torch.from_numpy(label_subset(ytr.numpy(), frac, seed))
    Xs, ys = Xtr[idx], ytr[idx]
    epochs = args.ft_epochs if frac >= 1.0 else args.ft_epochs_low
    steps = math.ceil(len(Xs) / args.bs)
    opt = torch.optim.AdamW(params, lr=args.ft_lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps * 3, steps * epochs))
    for _ in range(epochs):
        enc.train()
        perm = torch.randperm(len(Xs))
        for it in range(steps):
            j = perm[it * args.bs:(it + 1) * args.bs]
            logits = head(enc(patchify(Xs[j], args.patch)).mean(1))
            loss = F.cross_entropy(logits, ys[j], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            sched.step()
    enc.eval()
    with torch.no_grad():
        pred = torch.cat([head(enc(patchify(Xte[i:i + 256], args.patch)).mean(1)).argmax(1)
                          for i in range(0, len(Xte), 256)]).numpy()
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


@torch.no_grad()
def mechanism(model, X, args, rounds=8):
    """Per-patch reconstruction loss under random masks vs predicted difficulty and motion energy."""
    model.eval()
    p, n_tokens = args.patch, X.shape[1] // args.patch
    n_mask = int(round(args.mask_ratio * n_tokens))
    g = torch.Generator().manual_seed(123)
    loss_sum = torch.zeros(len(X), n_tokens)
    cnt = torch.zeros(len(X), n_tokens)
    for _ in range(rounds):
        for i in range(0, len(X), 256):
            patches = patchify(X[i:i + 256], p)
            b = patches.size(0)
            order = torch.rand(b, n_tokens, generator=g).argsort(1)
            mask_idx, keep_idx = order[:, :n_mask].sort(1).values, order[:, n_mask:].sort(1).values
            per_unit = model.reconstruct(patches, keep_idx, mask_idx)
            loss_sum[i:i + b].scatter_add_(1, mask_idx, per_unit)
            cnt[i:i + b].scatter_add_(1, mask_idx, torch.ones_like(per_unit))
    unit_loss = loss_sum / cnt.clamp(min=1)
    energy = torch.cat([motion_energy(patchify(X[i:i + 256], p), p) for i in range(0, len(X), 256)])
    out = {"test_rec_loss": float(unit_loss.mean()),
           "spearman_energy_vs_loss": float(rowwise_spearman(energy, unit_loss).mean())}
    if args.strategy in USES_DIFF_LOSS:
        diff = torch.cat([model.difficulty(patchify(X[i:i + 256], p)) for i in range(0, len(X), 256)])
        out["spearman_diff_vs_loss"] = float(rowwise_spearman(diff, unit_loss).mean())
        out["spearman_diff_vs_energy"] = float(rowwise_spearman(diff, energy).mean())
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wiar_350.npz")
    ap.add_argument("--fold", default="f0", choices=list(FOLDS) + ["random"])
    ap.add_argument("--strategy", default="random", choices=STRATEGIES)
    ap.add_argument("--seed", type=int, default=0)
    # Laptop-CPU budget: 25 tokens of 14 time steps, width 64, 3 encoder layers.
    ap.add_argument("--patch", type=int, default=14)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--mask_ratio", type=float, default=0.75)
    ap.add_argument("--alpha_max", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--pt_epochs", type=int, default=40)
    ap.add_argument("--pt_bs", type=int, default=128)
    ap.add_argument("--pt_lr", type=float, default=1e-3)
    ap.add_argument("--ft_epochs", type=int, default=20)
    ap.add_argument("--ft_epochs_low", type=int, default=60)
    ap.add_argument("--ft_lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fracs", default="1.0,0.1")
    ap.add_argument("--out", default="results")
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--norm", default="global", choices=["global", "static"],
                    help="global: training-fold z-score only; static: first subtract each sample's mean profile")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.join(args.out, "curves"), exist_ok=True)
    tag = f"{args.fold}_{args.strategy}_s{args.seed}"
    logf = open(os.path.join(args.out, f"log_{tag}.txt"), "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    Xtr, ytr, Xte, yte = load_fold(args.data, args.fold, args.seed, args.norm)
    n_tokens, patch_dim = Xtr.shape[1] // args.patch, args.patch * Xtr.shape[2]
    log(f"[{tag}] train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}  tokens {n_tokens}  threads {args.threads}")
    model = CSIMAE(n_tokens, patch_dim, args.dim, args.depth)
    result = {"fold": args.fold, "strategy": args.strategy, "seed": args.seed,
              "mask_ratio": args.mask_ratio, "alpha_max": args.alpha_max, "pt_epochs": args.pt_epochs,
              "n_train": len(Xtr), "n_test": len(Xte),
              "data": os.path.basename(args.data), "norm": args.norm}

    t0 = time.time()
    if args.strategy != "supervised":
        curves = pretrain(model, Xtr, args, log)
        with open(os.path.join(args.out, "curves", f"{tag}.json"), "w") as f:
            json.dump(curves, f)
        result["pretrain_min"] = round((time.time() - t0) / 60, 2)
        result.update(mechanism(model, Xte, args))
        log(f"  mechanism: " + json.dumps({k: round(v, 4) for k, v in result.items()
                                           if k.startswith(("spearman", "test_rec"))}))
        if args.save_ckpt:
            os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.out, "ckpt", f"{tag}.pt"))

    for frac in [float(f) for f in args.fracs.split(",")]:
        key = f"{int(round(frac * 100))}"
        acc, f1 = linear_probe(model.encoder, Xtr, ytr, Xte, yte, args.patch, frac, args.seed)
        result[f"lp{key}_acc"], result[f"lp{key}_f1"] = acc, f1
        t1 = time.time()
        acc, f1 = finetune(model.encoder, Xtr, ytr, Xte, yte, args, frac, args.seed)
        result[f"ft{key}_acc"], result[f"ft{key}_f1"] = acc, f1
        log(f"  labels {key:>3}%: linear-probe acc {result[f'lp{key}_acc']:.4f} | fine-tune acc {acc:.4f} "
            f"f1 {f1:.4f} ({(time.time() - t1) / 60:.1f} min)")
    result["total_min"] = round((time.time() - t0) / 60, 2)
    with open(os.path.join(args.out, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    log(f"[{tag}] done in {result['total_min']} min")


if __name__ == "__main__":
    main()
