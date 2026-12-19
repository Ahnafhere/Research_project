# Where should a masked autoencoder look? A pilot on WiFi CSI and unseen people

A small, CPU-only study. A masked autoencoder (MAE) is pretrained on WiFi channel state information (CSI) from the public **WiAR** dataset, and six ways of choosing what to mask are compared on **people the model has never seen**.

| Strategy | What it does |
|---|---|
| `supervised` | No pretraining. The encoder is trained from scratch on labels. |
| `random` | Standard MAE: hide a random 75% of the time patches. |
| `random_diff` | Random masks, plus the same difficulty predictor and ranking loss as below. This is the matched control: it isolates the effect of *where* we mask. |
| `hard_mask` | Learn which patches are hard to reconstruct, then **mask** the hard ones, with an easy-to-hard curriculum (as in Hard Patches Mining, CVPR 2023, and DAH-CrossMAE). |
| `hard_visible` | The same learned difficulty, used the opposite way: **keep** the hard patches visible (the direction taken by CIG-MAE, IEEE IoT Journal 2026). |
| `energy_mask` | No learning: mask the patches with the most signal motion (a physics heuristic). |

All strategies share the same encoder (3-layer Transformer, width 64, 25 time patches of 14 packets), a cross-attention decoder in the style of CrossMAE, the same masking ratio (0.75) and the same compute budget.

## Evaluation

- **Unseen people:** five folds, each holding out two of the ten volunteers (A+B, C+D, E+F, G+H, I+J).
- **Seen people (reference):** a stratified random 70/30 split, the protocol most WiAR papers report.
- **Downstream:** a linear probe and full fine-tuning, with 100% and 10% of the training labels. We report accuracy and macro-F1.
- **Mechanism checks:** Spearman correlations between the predicted difficulty, the measured reconstruction loss, and the signal motion energy, measured on the held-out people.

## Reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install numpy scipy scikit-learn matplotlib csiread tqdm

# 1. Convert WiAR (volunteer_1 ... volunteer_10 folders) to one array file
.\.venv\Scripts\python prepare_wiar.py --data "PATH\TO\WiAR\data" --out data/wiar_350.npz

# 2. Run all 33 jobs (resumable: finished jobs are skipped)
.\.venv\Scripts\python run_study.py --workers 2 --threads 2

# 3. Why do models fail on unseen people? (data diagnostics, about 2 minutes)
.\.venv\Scripts\python diagnose_confounds.py --data data/wiar_350.npz --out results/confounds.json

# 4. Tables and figures
.\.venv\Scripts\python make_report.py --results results --figdir ../my_project/figures
```

One job: `python csi_mae.py --fold f1 --strategy hard_mask --seed 0`.

Two optional preprocessing variants exist: `prepare_wiar.py --length_mode resample` stretches every recording to 350 steps, and `csi_mae.py --norm static` subtracts each recording's time-averaged profile. Together they made the first fold worse (6.1% vs 16.8% fine-tune accuracy), so the main study does not use them.

Preprocessing follows the earlier CNN–BiLSTM study: Intel 5300 CSI read with `csiread`, scaled amplitude, first transmit antenna, dB, mean over the three receive antennas, clipped to [−20, 70] dB, and cropped or padded to 350 packets.

`baseline_cnnlstm.py` runs the earlier CNN–BiLSTM model on the same folds. It is too slow on a laptop CPU (an LSTM over 350 steps), so it was not part of the pilot.

## Results

See `results/summary.md` (generated), `results/results.jsonl` (one line per run) and `results/confounds.json` (data diagnostics).

## Limits

One seed per configuration, a small model, and short training (40 pretraining epochs), all on a laptop CPU. One dataset (WiAR), whose held-out people were recorded with the same hardware. Treat the numbers as a pilot, not a benchmark.

## Data

WiAR: L. Guo et al., "WiAR: A Public Dataset for Wifi-based Activity Recognition," IEEE Access, 2019. The data is not included in this repository.
