"""Aggregate results.jsonl into tables (markdown + JSON) and paper figures (PNG).

Works on partial results: whatever folds have finished are summarised.

Usage:
  python make_report.py --results results --figdir ../my_project/figures
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

LOVO = ["f0", "f1", "f2", "f3", "f4"]
ORDER = ["supervised", "random", "random_diff", "energy_mask", "hard_visible", "hard_mask"]
LABEL = {
    "supervised": "Supervised only (no pretraining)",
    "random": "MAE, random masking",
    "random_diff": "MAE, random + difficulty loss (control)",
    "energy_mask": "MAE, mask high-motion patches (heuristic)",
    "hard_visible": "MAE, keep hard patches visible",
    "hard_mask": "MAE, mask hard patches (thesis method)",
}
SHORT = {"supervised": "Supervised", "random": "MAE random", "random_diff": "Random + diff. loss",
         "energy_mask": "Energy mask", "hard_visible": "Hard visible", "hard_mask": "Hard mask"}
ACTIVITIES = ["horizontal arm wave", "high arm wave", "two hands wave", "high throw", "draw X",
              "draw tick", "toss paper", "forward kick", "side kick", "bend", "hand clap", "walk",
              "phone call", "drink water", "sit down", "squat"]

# Chart chrome and palette (validated: scripts/validate_palette.js, light mode, all pairs).
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
COLOR = {"hard_mask": BLUE, "hard_visible": ORANGE}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 8.5,
    "axes.titlecolor": INK, "axes.titleweight": "semibold", "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "legend.fontsize": 7.5, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def by(rows, fold_set):
    out = defaultdict(dict)  # strategy -> fold -> row
    for r in rows:
        if r["fold"] in fold_set:
            out[r["strategy"]][r["fold"]] = r
    return out


def mean_sd(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def fmt(m, s, pct=True):
    if m is None:
        return "-"
    k = 100 if pct else 1
    return f"{m * k:.1f} ± {s * k:.1f}" if pct else f"{m:.3f} ± {s:.3f}"


def summarise(rows):
    lovo = by(rows, set(LOVO))
    rnd = by(rows, {"random"})
    metrics = ["ft10_acc", "ft100_acc", "lp10_acc", "lp100_acc", "ft10_f1", "ft100_f1"]
    table = {}
    for s in ORDER + ["cnn_bilstm"]:
        if s not in lovo:
            continue
        table[s] = {m: mean_sd([r.get(m) for r in lovo[s].values()]) for m in metrics}
        table[s]["folds"] = sorted(lovo[s])
        for m in ["spearman_diff_vs_loss", "spearman_energy_vs_loss", "spearman_diff_vs_energy",
                  "test_rec_loss", "pretrain_min"]:
            table[s][m] = mean_sd([r.get(m) for r in lovo[s].values()])
    paired = {}
    for a, b in [("hard_mask", "random_diff"), ("hard_mask", "random"), ("hard_visible", "random_diff"),
                 ("hard_mask", "hard_visible"), ("energy_mask", "random"), ("random", "supervised"),
                 ("hard_mask", "energy_mask"), ("random_diff", "random")]:
        if a in lovo and b in lovo:
            common = sorted(set(lovo[a]) & set(lovo[b]))
            for m in ["ft10_acc", "ft100_acc", "lp100_acc"]:
                d = [lovo[a][f][m] - lovo[b][f][m] for f in common]
                if d:
                    paired[f"{a} - {b} | {m}"] = {"mean": float(np.mean(d)), "per_fold": d,
                                                  "wins": int(sum(x > 0 for x in d)), "n": len(d)}
    split = {}
    for s in ["supervised", "random", "hard_mask", "cnn_bilstm"]:
        if s in rnd and "random" in rnd[s]:
            split[s] = {"random_split_ft100": rnd[s]["random"]["ft100_acc"],
                        "random_split_ft10": rnd[s]["random"]["ft10_acc"]}
            if s in table:
                split[s]["unseen_ft100"] = table[s]["ft100_acc"][0]
                split[s]["unseen_ft10"] = table[s]["ft10_acc"][0]
    return lovo, table, paired, split


def summarise_prep(prep):
    """prep: list of (label, results_dir). Returns label -> strategy -> metric -> (mean, sd, n), per-fold."""
    out = {}
    for label, d in prep:
        p = os.path.join(d, "results.jsonl")
        if not os.path.exists(p):
            continue
        lovo = by(load(p), set(LOVO))
        out[label] = {s: {"ft100_acc": mean_sd([r["ft100_acc"] for r in lovo[s].values()]),
                          "ft10_acc": mean_sd([r["ft10_acc"] for r in lovo[s].values()]),
                          "per_fold_ft100": {f: lovo[s][f]["ft100_acc"] for f in sorted(lovo[s])},
                          "per_fold_ft10": {f: lovo[s][f]["ft10_acc"] for f in sorted(lovo[s])}}
                      for s in ["supervised", "random"] if s in lovo}
    return out


def prep_markdown(prep_tab, confounds):
    L = []
    if confounds:
        c = confounds
        L += ["## Why models fail on unseen people: person-specific cues in the input", "",
              "Logistic regression, 5-fold stratified cross-validation over all recordings "
              "(`diagnose_confounds.py`, original preprocessing).", "",
              "| Features (30 per recording) | Predicts the volunteer | Predicts the activity |", "|---|---|---|",
              f"| Static profile (time-averaged amplitude per subcarrier) | "
              f"{c['static_profile_predicts_volunteer'] * 100:.1f}% | {c['static_profile_predicts_activity'] * 100:.1f}% |",
              f"| Dynamic profile (mean absolute deviation from that average) | "
              f"{c['dynamic_profile_predicts_volunteer'] * 100:.1f}% | {c['dynamic_profile_predicts_activity'] * 100:.1f}% |",
              f"| Chance (largest class) | {c['chance_volunteer'] * 100:.1f}% | {c['chance_activity'] * 100:.1f}% |", "",
              f"Share of the variance of log(recording length) explained by the volunteer: "
              f"{c['log_length_variance_explained_by_volunteer']:.2f}; by the activity: "
              f"{c['log_length_variance_explained_by_activity']:.2f}.", ""]
        if "handcrafted_rf_across_volunteers" in c:
            L += ["### A second, independent model: random forest on hand-made motion features", "",
                  "Within one volunteer (5-fold CV): " + ", ".join(
                      f"{v} {a * 100:.0f}%" for v, a in c["handcrafted_rf_within_volunteer_cv"].items()) + ".", "",
                  "| Train on -> test on | Accuracy | Predictions in the top-2 classes | "
                  "Distinct top prediction over the 16 true classes |", "|---|---|---|---|"]
            for k, r in c["handcrafted_rf_across_volunteers"].items():
                L.append(f"| {k} | {r['accuracy'] * 100:.1f}% | "
                         f"{r['share_of_predictions_in_top2_classes'] * 100:.0f}% | "
                         f"{r['distinct_top_predicted_class_over_true_classes']} |")
            L += ["", "A label mix-up between volunteer groups would map each true class to one consistent "
                  "other class (about 16 distinct top predictions). Instead, predictions collapse onto a few "
                  "classes: a distribution shift between people and sessions, not a labelling error.", ""]
    if prep_tab:
        L += ["## Effect of preprocessing on unseen people (fine-tune accuracy, %, mean ± SD over the 5 folds)", "",
              "| Preprocessing | Model | Folds | All labels | 10% of labels |", "|---|---|---|---|---|"]
        for label, per_s in prep_tab.items():
            for s, t in per_s.items():
                L.append(f"| {label} | {SHORT[s]} | {t['ft100_acc'][2]} | {fmt(*t['ft100_acc'][:2])} | "
                         f"{fmt(*t['ft10_acc'][:2])} |")
        L.append("")
    return L


def fig_prep(prep_tab, path):
    rows = [(label, per_s["supervised"]) for label, per_s in prep_tab.items() if "supervised" in per_s]
    if not rows:
        return
    panels = [("per_fold_ft100", "Supervised, all labels"), ("per_fold_ft10", "Supervised, 10% of labels")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.45 * len(rows) + 1.1), sharey=True)
    for ax, (m, title) in zip(axes, panels):
        for i, (label, t) in enumerate(rows):
            vals = np.array(list(t[m].values())) * 100
            c = BLUE if i == len(rows) - 1 else GRAY
            ax.scatter(vals, np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), s=9, color=c,
                       alpha=0.45, linewidths=0, zorder=2)
            mu, sd = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0)
            ax.hlines(i, mu - sd, mu + sd, color=c, linewidth=1.5, zorder=3)
            ax.scatter([mu], [i], s=34, color=c, edgecolors="white", linewidths=1.2, zorder=4)
            ax.text(mu, i + 0.3, f"{mu:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.axvline(100 / 16, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.text(100 / 16 + 0.6, -0.55, "chance", fontsize=6.5, color=INK2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Accuracy on unseen people (%)")
        style_axis(ax)
        ax.set_ylim(-0.7, len(rows) - 0.3)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([label for label, _ in rows])
    fig.text(0.0, -0.04, "Dots: the 5 folds (2 held-out volunteers each). Large dot: mean; line: ±1 SD.",
             fontsize=7, color=INK2)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def write_markdown(table, paired, split, lovo, path, header="", extra=None):
    L = ["# Results summary (generated by make_report.py)", "", header, "",
         "Unseen-people protocol: 5 folds, each holds out 2 of the 10 WiAR volunteers "
         "(A-B, C-D, E-F, G-H, I-J). Mean ± SD across folds, accuracy in %. Last-epoch numbers, "
         "no model selection on test data. One seed.", "",
         "| Strategy | Folds | Fine-tune 10% labels | Fine-tune 100% | Linear probe 10% | Linear probe 100% | Macro-F1 FT 10% |",
         "|---|---|---|---|---|---|---|"]
    for s in ORDER + ["cnn_bilstm"]:
        if s in table:
            t = table[s]
            L.append(f"| {LABEL.get(s, s)} | {len(t['folds'])} | {fmt(*t['ft10_acc'][:2])} | "
                     f"{fmt(*t['ft100_acc'][:2])} | {fmt(*t['lp10_acc'][:2])} | {fmt(*t['lp100_acc'][:2])} | "
                     f"{fmt(*t['ft10_f1'][:2])} |")
    L += ["", "## Paired differences (same folds), percentage points", "",
          "| Comparison | Metric | Mean difference | Folds where first is better | Per fold |", "|---|---|---|---|---|"]
    for k, v in paired.items():
        pair, m = k.split(" | ")
        L.append(f"| {pair} | {m} | {v['mean'] * 100:+.1f} | {v['wins']}/{v['n']} | "
                 + ", ".join(f"{x * 100:+.1f}" for x in v["per_fold"]) + " |")
    L += ["", "## Mechanism (held-out people, Spearman rank correlation per sample, mean over folds)", "",
          "| Strategy | difficulty vs measured loss | motion energy vs measured loss | difficulty vs motion energy | test reconstruction MSE | pretrain minutes |",
          "|---|---|---|---|---|---|"]
    for s in ORDER:
        if s in table and s != "supervised":
            t = table[s]
            L.append(f"| {LABEL[s]} | {fmt(*t['spearman_diff_vs_loss'][:2], pct=False)} | "
                     f"{fmt(*t['spearman_energy_vs_loss'][:2], pct=False)} | "
                     f"{fmt(*t['spearman_diff_vs_energy'][:2], pct=False)} | "
                     f"{fmt(*t['test_rec_loss'][:2], pct=False)} | {fmt(*t['pretrain_min'][:2], pct=False)} |")
    if split:
        L += ["", "## Same people in train and test (random 70/30 split) vs unseen people", "",
              "| Strategy | Random split, 100% labels | Unseen people, 100% labels | Random split, 10% labels | Unseen people, 10% labels |",
              "|---|---|---|---|---|"]
        for s, v in split.items():
            L.append(f"| {LABEL.get(s, s)} | {v['random_split_ft100'] * 100:.1f} | "
                     f"{v.get('unseen_ft100', float('nan')) * 100:.1f} | {v['random_split_ft10'] * 100:.1f} | "
                     f"{v.get('unseen_ft10', float('nan')) * 100:.1f} |")
    L += ["", "## Per-fold fine-tune accuracy, 10% labels (%)", "",
          "| Strategy | " + " | ".join(LOVO) + " |", "|---|" + "---|" * len(LOVO)]
    for s in ORDER + ["cnn_bilstm"]:
        if s in lovo:
            L.append(f"| {SHORT.get(s, s)} | " + " | ".join(
                f"{lovo[s][f]['ft10_acc'] * 100:.1f}" if f in lovo[s] else "-" for f in LOVO) + " |")
    if extra:
        L += [""] + extra
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def style_axis(ax, xgrid=True):
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    else:
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_lovo(lovo, path):
    panels = [("ft10_acc", "Fine-tune, 10% of labels"), ("ft100_acc", "Fine-tune, all labels"),
              ("lp100_acc", "Linear probe, all labels")]
    strategies = [s for s in ORDER if s in lovo]
    if not strategies:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    y = np.arange(len(strategies))
    for ax, (m, title) in zip(axes, panels):
        for i, s in enumerate(strategies):
            vals = np.array([r[m] for r in lovo[s].values()]) * 100
            c = COLOR.get(s, GRAY)
            ax.scatter(vals, np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), s=9, color=c,
                       alpha=0.45, linewidths=0, zorder=2)
            mu = vals.mean()
            sd = vals.std(ddof=1) if len(vals) > 1 else 0
            ax.hlines(i, mu - sd, mu + sd, color=c, linewidth=1.5, zorder=3)
            ax.scatter([mu], [i], s=34, color=c, edgecolors="white", linewidths=1.2, zorder=4)
            ax.text(mu, i + 0.32, f"{mu:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.axvline(100 / 16, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.text(100 / 16, -0.62, " chance", fontsize=6.5, color=INK2, va="center", ha="left")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Accuracy on unseen people (%)")
        style_axis(ax)
        ax.set_ylim(-0.8, len(strategies) - 0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([SHORT[s] for s in strategies])
    fig.text(0.0, -0.06, "Dots: the 5 folds (2 held-out volunteers each). Large dot: mean; line: ±1 SD.",
             fontsize=7, color=INK2)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def fig_split(split, path):
    items = [s for s in ["supervised", "random", "hard_mask", "cnn_bilstm"]
             if s in split and "unseen_ft100" in split[s]]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    for i, s in enumerate(items):
        a, b = split[s]["random_split_ft100"] * 100, split[s]["unseen_ft100"] * 100
        ax.hlines(i, b, a, color=AXIS, linewidth=1.5, zorder=1)
        ax.scatter([a], [i], s=34, color=GRAY, edgecolors="white", linewidths=1.2, zorder=3,
                   label="Same people in train and test" if i == 0 else None)
        ax.scatter([b], [i], s=34, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3,
                   label="Unseen people" if i == 0 else None)
        ax.text(a, i + 0.16, f"{a:.1f}", va="bottom", ha="center", fontsize=7, color=INK)
        ax.text(b, i + 0.16, f"{b:.1f}", va="bottom", ha="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([SHORT.get(s, "CNN+BiLSTM") for s in items])
    ax.set_xlabel("Fine-tune accuracy, all labels (%)")
    ax.set_ylim(-0.6, len(items) - 0.4)
    hi = max(split[s]["random_split_ft100"] for s in items) * 100
    ax.set_xlim(0, hi + 8)
    ax.axvline(100 / 16, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
    ax.text(100 / 16 + 0.8, len(items) - 0.5, "chance", fontsize=6.5, color=INK2, va="bottom")
    style_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2, handletextpad=0.2, columnspacing=1.0)
    fig.savefig(path)
    plt.close(fig)


def fig_curves(curve_dir, path, pt_epochs=40):
    series = [("random_diff", "Random masks + difficulty loss", AQUA),
              ("hard_visible", "Keep hard patches visible", ORANGE),
              ("hard_mask", "Mask hard patches", BLUE)]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    drawn = False
    for s, name, c in series:
        runs = []
        for f in LOVO:
            p = os.path.join(curve_dir, f"{f}_{s}_s0.json")
            if os.path.exists(p):
                with open(p) as fh:
                    runs.append([row["train_spearman"] for row in json.load(fh)])
        if not runs:
            continue
        arr = np.array(runs)
        ep = np.arange(1, arr.shape[1] + 1)
        ax.plot(ep, arr.mean(0), color=c, linewidth=1.5, label=name, solid_capstyle="round")
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    warm = max(1, int(round(0.1 * pt_epochs)))
    ax.axvline(warm + 0.5, color=INK2, linewidth=1.0, linestyle=(0, (6, 4)))
    ax.text(warm + 1.2, 0.05, "curriculum starts\n(alpha 0 to 0.5)", fontsize=6.5, color=INK2, va="bottom")
    ax.set_xlabel("Pretraining epoch")
    ax.set_ylabel("Rank correlation\n(predicted vs measured difficulty)")
    ax.set_ylim(0, 1)
    style_axis(ax, xgrid=False)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    fig.savefig(path)
    plt.close(fig)


def fig_example(ckpt, data_path, path, norm="global"):
    import torch
    from csi_mae import CSIMAE, load_fold, motion_energy, patchify
    if not os.path.exists(ckpt):
        return
    Xtr, ytr, Xte, yte = load_fold(data_path, "f0", 0, norm)
    raw = np.load(data_path)
    te_mask = np.isin(raw["vol"], ("A", "B"))
    Xraw = raw["X"][te_mask]
    p = 14
    model = CSIMAE(Xte.shape[1] // p, p * Xte.shape[2], 64, 3)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    cls = 2  # "two hands wave": first held-out example, chosen by rule, not by result
    i = int(np.where(yte.numpy() == cls)[0][0])
    x = Xte[i:i + 1]
    patches = patchify(x, p)
    n = patches.shape[1]
    n_mask = int(round(0.75 * n))
    with torch.no_grad():
        diff = model.difficulty(patches)[0].numpy()
        energy = motion_energy(patches, p)[0].numpy()
        g = torch.Generator().manual_seed(7)
        s, c = torch.zeros(n), torch.zeros(n)
        for _ in range(256):
            order = torch.rand(1, n, generator=g).argsort(1)
            mi, ki = order[:, :n_mask].sort(1).values, order[:, n_mask:].sort(1).values
            pu = model.reconstruct(patches, ki, mi)[0]
            s.index_add_(0, mi[0], pu)
            c.index_add_(0, mi[0], torch.ones_like(pu))
        loss = (s / c.clamp(min=1)).numpy()

    def norm(v):
        return (v - v.min()) / (v.max() - v.min() + 1e-9)

    centers = np.arange(n) * p + p / 2
    top = np.argsort(-diff)[: int(round(0.5 * n_mask))]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.12})
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    vmin, vmax = np.percentile(Xraw[i], [2, 98])  # robust range: a few dropout packets would flatten the colours
    im = a1.imshow(Xraw[i].T, aspect="auto", origin="lower", cmap=cmap, extent=[0, n * p, 0, 30],
                   interpolation="nearest", vmin=vmin, vmax=vmax)
    a1.set_ylabel("Subcarrier")
    a1.set_title(f"Held-out volunteer, activity '{ACTIVITIES[cls]}': CSI amplitude and per-patch difficulty",
                 loc="left")
    for k in range(1, n):
        a1.axvline(k * p, color="white", linewidth=0.4, alpha=0.6)
    cb = fig.colorbar(im, ax=a1, pad=0.01, fraction=0.025)
    cb.set_label("dB", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=INK2)
    for k in top:
        a2.axvspan(k * p, (k + 1) * p, color="#efefef", zorder=0, linewidth=0)
    a2.plot(centers, norm(loss), color=ORANGE, linewidth=1.5, marker="o", ms=3.5, label="Measured reconstruction loss")
    a2.plot(centers, norm(diff), color=BLUE, linewidth=1.5, marker="o", ms=3.5, label="Predicted difficulty")
    a2.plot(centers, norm(energy), color=AQUA, linewidth=1.5, marker="o", ms=3.5, label="Motion energy (std over time)")
    a2.set_ylabel("Scaled to 0-1 per sample")
    a2.set_xlabel("Time step (patch = 14 steps)")
    a2.set_xlim(0, n * p)
    style_axis(a2, xgrid=False)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    a2.text(0.0, 1.02, "Shaded: the patches the curriculum forces into the mask at alpha = 0.5",
            transform=a2.transAxes, fontsize=6.5, color=INK2)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/wiar_350.npz")
    ap.add_argument("--norm", default="global", choices=["global", "static"])
    ap.add_argument("--figdir", default="../my_project/figures")
    ap.add_argument("--header", default="", help="one line describing the preprocessing of --results")
    ap.add_argument("--prep", nargs="*", default=[],
                    help='preprocessing variants to compare, as "Label=results_dir" (last one = main)')
    ap.add_argument("--confounds", default="results/confounds.json")
    args = ap.parse_args()
    rows = load(os.path.join(args.results, "results.jsonl"))
    lovo, table, paired, split = summarise(rows)
    prep_tab = summarise_prep([tuple(p.split("=", 1)) for p in args.prep])
    confounds = None
    if os.path.exists(args.confounds):
        with open(args.confounds) as f:
            confounds = json.load(f)
    os.makedirs(args.figdir, exist_ok=True)
    write_markdown(table, paired, split, lovo, os.path.join(args.results, "summary.md"), args.header,
                   prep_markdown(prep_tab, confounds))
    with open(os.path.join(args.results, "summary.json"), "w") as f:
        json.dump({"table": table, "paired": paired, "split": split, "preprocessing": prep_tab,
                   "confounds": confounds}, f, indent=1)
    if prep_tab:  # optional comparison of preprocessing variants (only with --prep)
        fig_prep(prep_tab, os.path.join(args.figdir, "fig0_preprocessing_unseen_people.png"))
    fig_lovo(lovo, os.path.join(args.figdir, "fig1_masking_strategies_unseen_people.png"))
    fig_split(split, os.path.join(args.figdir, "fig2_seen_vs_unseen_people.png"))
    fig_curves(os.path.join(args.results, "curves"), os.path.join(args.figdir, "fig3_difficulty_learning.png"))
    fig_example(os.path.join(args.results, "ckpt", "f0_hard_mask_s0.pt"), args.data,
                os.path.join(args.figdir, "fig4_difficulty_example.png"), args.norm)
    print(open(os.path.join(args.results, "summary.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
