"""Convert the raw WiAR CSI files into one cached array file.

Preprocessing follows the earlier CNN+LSTM WiAR project (same loader logic):
  scaled CSI -> magnitude -> first TX antenna -> dB -> mean over 3 RX antennas
  -> clip to [-20, 70] dB -> fixed length 350 (centre crop, or centre pad with
  the sample's own per-subcarrier mean).

Output: data/wiar_350.npz with
  X   float32 (N, 350, 30)   CSI magnitude in dB
  y   int64   (N,)           activity id 0..15
  vol <U1     (N,)           volunteer letter A..J
  raw_len int64 (N,)         original sequence length

Usage:
  python prepare_wiar.py --data "D:/hybrid (1)/data" --out data/wiar_350.npz
  python prepare_wiar.py --data "D:/hybrid (1)/data" --out data/wiar_rs350.npz --length_mode resample
"""
import argparse
import glob
import os
import time
from collections import Counter

import numpy as np
from csiread import Intel

# Folder layout of the local WiAR copy (same map as the earlier project).
VOLUNTEER_FOLDER_MAP = {
    "A": "volunteer_1/volunteer_a_all_data",
    "B": "volunteer_2/volunteer_b_all_data",
    "C": "volunteer_3/volunteer_c_all_data",
    "D": "volunteer_4/volunteerD_1",
    "E": "volunteer_5/volunteerE_1",
    "F": "volunteer_6/volunteer_f_all_data",
    "G": "volunteer_7/volunteer_7",
    "H": "volunteer_8/volunteer_8",
    "I": "volunteer_9/volunteer_9",
    "J": "volunteer_10/volunteer_10",
}
TARGET_LEN = 350


def parse_activity(path):
    name = os.path.basename(path)
    if name.endswith(".dat"):
        name = name[:-4]
    parts = name.split("_")
    if len(parts) >= 3 and parts[0] == "csi" and parts[1].startswith("a"):
        try:
            return int(parts[1][1:]) - 1
        except ValueError:
            return None
    return None


def read_csi(path):
    try:
        reader = Intel(path, if_report=False)
    except TypeError:
        reader = Intel(path)
    reader.read()
    if len(reader.csi) == 0:
        return None
    mag = np.abs(reader.get_scaled_csi())          # (t, 30, nrx, ntx)
    db = 20.0 * np.log10(mag[:, :, :, 0] + 1e-10)   # first TX antenna
    db = db.mean(axis=2)                              # mean over RX -> (t, 30)
    return np.clip(db, -20.0, 70.0).astype(np.float32)


def fix_length(x, target=TARGET_LEN):
    t = x.shape[0]
    if t >= target:
        start = (t - target) // 2
        return x[start:start + target]
    pad_total = target - t
    before = pad_total // 2
    after = pad_total - before
    fill = x.mean(axis=0, keepdims=True)
    return np.concatenate([np.repeat(fill, before, 0), x, np.repeat(fill, after, 0)], 0)


def resample_length(x, target=TARGET_LEN):
    """Linearly resample the whole recording to `target` time steps.

    WiAR recording lengths depend mostly on the volunteer (session), not on the
    activity, so resampling removes a person-specific cue instead of padding it in.
    """
    t = x.shape[0]
    src = np.linspace(0.0, t - 1.0, target)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (src - lo)[:, None]
    return ((1.0 - w) * x[lo] + w * x[hi]).astype(np.float32)


def list_files(folder):
    files = glob.glob(os.path.join(folder, "*.dat"))
    if not files:  # volunteers D and E ship without the .dat extension
        files = [f for f in glob.glob(os.path.join(folder, "*"))
                 if os.path.isfile(f) and os.path.basename(f).startswith("csi_a")
                 and not f.endswith(".txt")]
    return sorted(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="WiAR root folder containing volunteer_1 ... volunteer_10")
    ap.add_argument("--out", default="data/wiar_350.npz")
    ap.add_argument("--length_mode", default="crop_pad", choices=["crop_pad", "resample"],
                    help="crop_pad: centre crop/pad (the earlier project); resample: stretch to 350 steps")
    args = ap.parse_args()
    to_length = fix_length if args.length_mode == "crop_pad" else resample_length

    X, y, vol, raw_len = [], [], [], []
    failed = 0
    t0 = time.time()
    for letter, sub in VOLUNTEER_FOLDER_MAP.items():
        folder = os.path.join(args.data, sub)
        if not os.path.isdir(folder):
            print(f"[skip] volunteer {letter}: folder not found ({folder})")
            continue
        n_before = len(y)
        for f in list_files(folder):
            act = parse_activity(f)
            if act is None:
                continue
            csi = read_csi(f)
            if csi is None or csi.shape[0] < 20:
                failed += 1
                continue
            X.append(to_length(csi))
            y.append(act)
            vol.append(letter)
            raw_len.append(csi.shape[0])
        print(f"[ok] volunteer {letter}: {len(y) - n_before} samples")

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    vol = np.asarray(vol)
    raw_len = np.asarray(raw_len, dtype=np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y, vol=vol, raw_len=raw_len)

    print(f"\nSaved {args.out}: X{X.shape}, {len(np.unique(y))} activities, "
          f"{len(np.unique(vol))} volunteers, failed files: {failed}, {time.time() - t0:.1f}s")
    print("per volunteer:", dict(sorted(Counter(vol.tolist()).items())))
    print("per activity :", dict(sorted(Counter(y.tolist()).items())))
    print(f"raw length: min {raw_len.min()}, median {int(np.median(raw_len))}, "
          f"mean {raw_len.mean():.1f}, max {raw_len.max()}")
    print(f"dB values: mean {X.mean():.2f}, std {X.std():.2f}")


if __name__ == "__main__":
    main()
