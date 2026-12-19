"""Run the study as a queue of independent jobs (safe to stop and resume).

Each job appends one JSON line to <out>/results.jsonl. Jobs already present in
that file are skipped, so re-running a plan resumes where it stopped.

Plans
  full          v1: original preprocessing (crop/pad, global z-score)   -> results/
  v2            corrected preprocessing (resampled length + static
                profile removed), same 33 jobs                          -> results_v2/
  v1_baselines  v1 supervised + random on folds f1-f4 (f0 already run)  -> results/
  ablation      supervised only, each correction on its own             -> results_abl_*/
  after_v1      v2, then v1_baselines, then ablation
  pilot         tiny timing check                                       -> results_pilot/

Usage:
  python run_study.py --plan after_v1 --workers 2 --threads 2
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
MAE_STRATEGIES = ["supervised", "random", "random_diff", "hard_mask", "hard_visible", "energy_mask"]
LOVO = ["f0", "f1", "f2", "f3", "f4"]
V1 = ["--data", "data/wiar_350.npz", "--norm", "global", "--out", "results"]
V2 = ["--data", "data/wiar_rs350.npz", "--norm", "static", "--out", "results_v2"]
ABL_RESAMPLE = ["--data", "data/wiar_rs350.npz", "--norm", "global", "--out", "results_abl_resample"]
ABL_STATIC = ["--data", "data/wiar_350.npz", "--norm", "static", "--out", "results_abl_static"]


def study(seeds, common):
    jobs = []
    for seed in seeds:
        for fold in LOVO:
            for s in MAE_STRATEGIES:
                jobs.append(("mae", fold, s, seed, common + (["--save_ckpt"] if fold == "f0" else [])))
        for s in ["supervised", "random", "hard_mask"]:
            jobs.append(("mae", "random", s, seed, common))
    return jobs


def plan_jobs(plan, seeds):
    if plan == "pilot":
        return [("mae", "f0", "hard_mask", 0, ["--pt_epochs", "4", "--ft_epochs", "2",
                                                   "--ft_epochs_low", "4", "--out", "results_pilot"]),
                ("cnn", "f0", "cnn_bilstm", 0, ["--epochs", "1", "--epochs_low", "2",
                                                 "--out", "results_pilot"])]
    if plan == "full":
        return study(seeds, V1)
    if plan == "v2":
        return study(seeds, V2)
    v1_base = [("mae", f, s, seed, V1) for seed in seeds for f in LOVO[1:] for s in ["supervised", "random"]]
    ablation = [("mae", f, "supervised", seed, common) for seed in seeds
                for common in (ABL_RESAMPLE, ABL_STATIC) for f in LOVO]
    if plan == "v1_baselines":
        return v1_base
    if plan == "ablation":
        return ablation
    if plan == "after_v1":
        return study(seeds, V2) + v1_base + ablation
    raise ValueError(plan)


def cnn_jobs(seeds):
    """Earlier CNN+BiLSTM model on the same folds. Slow on a laptop CPU (LSTM over
    350 steps): run with --with_cnn on a GPU machine or Colab."""
    return [("cnn", fold, "cnn_bilstm", seeds[0], [])
            for fold in LOVO + ["random"]]


def out_dir(job):
    extra = job[4]
    return extra[extra.index("--out") + 1] if "--out" in extra else "results"


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                keys.add((r["fold"], r["strategy"], r["seed"]))
    return keys


def run_job(job, threads):
    kind, fold, strategy, seed, extra = job
    script = "csi_mae.py" if kind == "mae" else "baseline_cnnlstm.py"
    cmd = [PY, os.path.join(HERE, script), "--fold", fold, "--seed", str(seed), "--threads", str(threads)]
    if kind == "mae":
        cmd += ["--strategy", strategy]
    cmd += extra
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
    print(f"[{time.strftime('%H:%M:%S')}] {out_dir(job):<21} {fold:>6} {strategy:<13} seed {seed}: "
          f"{status} in {(time.time() - t0) / 60:.1f} min", flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-2000:], flush=True)


def keep_awake():
    """Ask Windows not to sleep while this process runs (reset automatically on exit)."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="full",
                    choices=["full", "v2", "v1_baselines", "ablation", "after_v1", "pilot"])
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--with_cnn", action="store_true", help="also run the earlier CNN+BiLSTM model")
    args = ap.parse_args()
    keep_awake()
    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = plan_jobs(args.plan, seeds)
    if args.with_cnn and args.plan == "full":
        jobs += cnn_jobs(seeds)
    if args.plan != "pilot":
        done = {d: done_keys(os.path.join(HERE, d, "results.jsonl")) for d in {out_dir(j) for j in jobs}}
        jobs = [j for j in jobs if (j[1], j[2], j[3]) not in done[out_dir(j)]]
    print(f"{len(jobs)} jobs to run with {args.workers} workers x {args.threads} threads", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for job in jobs:
            pool.submit(run_job, job, args.threads)
    print("all jobs finished", flush=True)


if __name__ == "__main__":
    main()
