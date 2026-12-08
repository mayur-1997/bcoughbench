"""
KDD_download_vibravox.py
========================
Download Vibravox speech_clean subset — all 5 BC sensors + AC reference.
Saves paired (AC, BC) wav files for each sensor separately.

Output structure:
  wearable_sim/bc_sim/vibravox_pairs/
      forehead_accelerometer/    train/  val/  test/
      soft_in_ear_microphone/    train/  val/  test/
      rigid_in_ear_microphone/   train/  val/  test/
      temple_vibration_pickup/   train/  val/  test/
      throat_microphone/         train/  val/  test/
  AC files shared via:
      wearable_sim/bc_sim/vibravox_pairs/ac_shared/  train/  val/  test/

AC audio is saved ONCE in ac_shared/ and reused across all sensors.
Estimated total disk: ~60-70 GB (AC once + 5 BC sets)
Estimated time: 1-3 hours depending on network speed

Run from: ~/WFM/foundation_models/OPERA
Usage:
    conda activate opera
    PYTHONPATH="" python wearable_sim/bc_sim/KDD_download_vibravox.py

Resume: re-running skips already-saved files automatically.
"""

import os
import sys
import json
import time
import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
SR        = 16000
OUT_DIR   = "wearable_sim/bc_sim/vibravox_pairs"
HF_REPO   = "Cnam-LMSSC/vibravox"
SUBSET    = "speech_clean"

AC_COL    = "audio.headset_microphone"

# All 5 BC sensors — key = HuggingFace column name, value = local folder name
BC_SENSORS = {
    "audio.forehead_accelerometer":   "forehead_accelerometer",
    "audio.soft_in_ear_microphone":   "soft_in_ear_microphone",
    "audio.rigid_in_ear_microphone":  "rigid_in_ear_microphone",
    "audio.temple_vibration_pickup":  "temple_vibration_pickup",
    "audio.throat_microphone":        "throat_microphone",
}

SPLITS = {
    "train":      "train",
    "validation": "val",
    "test":       "test",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def resample_if_needed(arr: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == SR:
        return arr.astype(np.float32)
    t = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
    t = torchaudio.functional.resample(t, orig_sr, SR)
    return t.squeeze(0).numpy()


def normalize(arr: np.ndarray) -> np.ndarray:
    peak = np.abs(arr).max()
    return (arr / peak).astype(np.float32) if peak > 1e-6 else arr.astype(np.float32)


def save_wav(arr: np.ndarray, sr: int, path: str) -> bool:
    try:
        sf.write(path, arr, sr, subtype="PCM_16")
        return True
    except Exception as e:
        print(f"\n  [warn] save failed {path}: {e}")
        return False


def get_audio(example, col_name):
    """
    Try both column access patterns:
      example["audio.headset_microphone"]
      example["audio"]["headset_microphone"]
    Returns (array, sampling_rate) or raises KeyError.
    """
    # Pattern 1: flat dotted key
    try:
        feat = example[col_name]
        return np.array(feat["array"]), int(feat["sampling_rate"])
    except (KeyError, TypeError):
        pass

    # Pattern 2: nested dict
    try:
        parts = col_name.split(".")          # ["audio", "sensor_name"]
        feat  = example[parts[0]][parts[1]]
        return np.array(feat["array"]), int(feat["sampling_rate"])
    except (KeyError, TypeError):
        pass

    raise KeyError(f"Cannot find column '{col_name}' in example keys: {list(example.keys())}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: HuggingFace datasets not installed.")
        print("Run: pip install datasets==2.20.0")
        sys.exit(1)

    # Create all output directories up front
    ac_base = os.path.join(OUT_DIR, "ac_shared")
    for split_name in SPLITS.values():
        os.makedirs(os.path.join(ac_base, split_name), exist_ok=True)
    for sensor_dir in BC_SENSORS.values():
        for split_name in SPLITS.values():
            os.makedirs(os.path.join(OUT_DIR, sensor_dir, split_name), exist_ok=True)

    total_stats = {}
    grand_start = time.time()

    for hf_split, local_split in SPLITS.items():
        print(f"\n{'='*65}")
        print(f"Split: {hf_split}  →  {local_split}")
        print(f"{'='*65}")

        print("Connecting to HuggingFace (streaming)...")
        ds = load_dataset(
            HF_REPO,
            SUBSET,
            split=hf_split,
            streaming=True,
            trust_remote_code=True,
        )

        ac_dir    = os.path.join(ac_base, local_split)
        bc_dirs   = {
            col: os.path.join(OUT_DIR, folder, local_split)
            for col, folder in BC_SENSORS.items()
        }

        # Per-sensor counters
        saved   = {col: 0 for col in BC_SENSORS}
        skipped = {col: 0 for col in BC_SENSORS}
        errors  = {col: 0 for col in BC_SENSORS}
        ac_saved = 0

        for idx, example in enumerate(tqdm(ds, desc=f"  {local_split}")):

            # ── AC file (shared, saved once) ──────────────────────────────────
            ac_path = os.path.join(ac_dir, f"{idx:06d}_ac.wav")
            ac_arr  = None

            if not os.path.exists(ac_path):
                try:
                    raw, raw_sr = get_audio(example, AC_COL)
                    ac_arr = normalize(resample_if_needed(raw, raw_sr))
                    if save_wav(ac_arr, SR, ac_path):
                        ac_saved += 1
                except Exception as e:
                    print(f"\n  [error] AC idx={idx}: {e}")
                    continue   # skip this example entirely if AC fails
            # else: AC already saved, we still need it for nothing (BC only needs its own file)

            # ── BC files (one per sensor) ─────────────────────────────────────
            for bc_col, bc_dir in bc_dirs.items():
                bc_path = os.path.join(bc_dir, f"{idx:06d}_bc.wav")

                # Skip if already saved
                if os.path.exists(bc_path):
                    skipped[bc_col] += 1
                    continue

                try:
                    raw, raw_sr = get_audio(example, bc_col)
                    bc_arr = normalize(resample_if_needed(raw, raw_sr))
                    if save_wav(bc_arr, SR, bc_path):
                        saved[bc_col] += 1
                    else:
                        errors[bc_col] += 1
                except Exception as e:
                    errors[bc_col] += 1
                    if errors[bc_col] <= 3:   # only print first few errors
                        print(f"\n  [error] BC {bc_col} idx={idx}: {e}")

        # ── Split summary ─────────────────────────────────────────────────────
        print(f"\n  AC files saved: {ac_saved}")
        print(f"  {'Sensor':<35} {'saved':>6} {'skipped':>8} {'errors':>7}")
        print(f"  {'-'*58}")
        for bc_col, folder in BC_SENSORS.items():
            print(f"  {folder:<35} {saved[bc_col]:>6} {skipped[bc_col]:>8} {errors[bc_col]:>7}")

        total_stats[local_split] = {
            "ac_saved": ac_saved,
            "sensors": {
                folder: {
                    "saved":   saved[bc_col],
                    "skipped": skipped[bc_col],
                    "errors":  errors[bc_col],
                }
                for bc_col, folder in BC_SENSORS.items()
            }
        }

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - grand_start
    print(f"\n{'='*65}")
    print(f"Download complete in {elapsed/60:.1f} min")
    print(f"{'='*65}")

    print("\nPair counts per sensor per split:")
    header = f"  {'Sensor':<35} {'train':>7} {'val':>7} {'test':>7}"
    print(header)
    print(f"  {'-'*58}")
    for folder in BC_SENSORS.values():
        counts = []
        for split_name in ["train", "val", "test"]:
            d = os.path.join(OUT_DIR, folder, split_name)
            n = len(list(Path(d).glob("*_bc.wav")))
            counts.append(n)
        print(f"  {folder:<35} {counts[0]:>7} {counts[1]:>7} {counts[2]:>7}")

    print("\nAC shared pairs:")
    for split_name in ["train", "val", "test"]:
        d = os.path.join(ac_base, split_name)
        n = len(list(Path(d).glob("*_ac.wav")))
        print(f"  {split_name}: {n}")

    # Save stats JSON
    stats_path = os.path.join(OUT_DIR, "download_stats.json")
    with open(stats_path, "w") as f:
        json.dump(total_stats, f, indent=2)
    print(f"\nStats saved to: {stats_path}")

    # Disk usage estimate
    print("\nEstimated disk usage:")
    total_bytes = 0
    for root, dirs, files in os.walk(OUT_DIR):
        for fname in files:
            fp = os.path.join(root, fname)
            try:
                total_bytes += os.path.getsize(fp)
            except OSError:
                pass
    print(f"  {total_bytes / 1e9:.1f} GB used in {OUT_DIR}")


if __name__ == "__main__":
    main()