"""
KDD_apply_bc_simulation.py
==========================
Apply all 5 Vibravox EBEN reverse models to CoughBench cough datasets,
creating simulated bone-conducted (BC) versions of all cough audio.

Models used (pre-trained, published by Hauret et al. 2024):
  Cnam-LMSSC/EBEN_reverse_forehead_accelerometer
  Cnam-LMSSC/EBEN_reverse_soft_in_ear_microphone
  Cnam-LMSSC/EBEN_reverse_rigid_in_ear_microphone
  Cnam-LMSSC/EBEN_reverse_temple_vibration_pickup
  Cnam-LMSSC/EBEN_reverse_throat_microphone

Input datasets (reuses existing CoughBench audio paths):
  CoughVID, Coswara, CIDRZ, COPD-CC, CovidUK

Output structure:
  datasets/bc_simulated/{sensor_name}/{dataset_name}/
      {original_filename}.wav   ← simulated BC version

Workflow:
  1. Load each dataset's file list from existing feature .npy files
  2. Apply EBEN reverse model to each clip (2s centre-crop at 16kHz)
  3. Save simulated BC wav to output directory
  4. Resume: skips already-processed files automatically

Run from: ~/WFM/foundation_models/OPERA
Usage:
    conda activate eben_sim
    PYTHONPATH="" python wearable_sim/bc_sim/KDD_apply_bc_simulation.py

    # Single sensor only
    PYTHONPATH="" python wearable_sim/bc_sim/KDD_apply_bc_simulation.py \
        --sensor forehead_accelerometer

    # Single dataset only
    PYTHONPATH="" python wearable_sim/bc_sim/KDD_apply_bc_simulation.py \
        --dataset coughvid

Estimated time: ~1-2 GPU hours per sensor (5 sensors = ~8 hours total)
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
SR        = 16000
CLIP_SAMP = SR * 2        # 2s = 32000 samples — matches CoughBench protocol
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_BASE  = "datasets/bc_simulated"

ALL_SENSORS = [
    "forehead_accelerometer",
    "soft_in_ear_microphone",
    "rigid_in_ear_microphone",
    "temple_vibration_pickup",
    "throat_microphone",
]

# ── Dataset file lists ────────────────────────────────────────────────────────
# Each entry: (dataset_name, how_to_get_file_list)
# We load file paths the same way your existing pipeline does

def get_coughvid_files():
    """Load ALL unique CoughVID file paths across all tasks."""
    import glob as _glob
    all_files = set()
    for npy in _glob.glob("feature/coughvid_new_eval/sound_dir_loc_*.npy"):
        try:
            paths = np.load(npy, allow_pickle=True).tolist()
            for p in paths: all_files.add(str(p))
        except: pass
    if not all_files:
        for npy in _glob.glob("feature/coughvid_eval/sound_dir_loc_*.npy"):
            try:
                paths = np.load(npy, allow_pickle=True).tolist()
                for p in paths: all_files.add(str(p))
            except: pass
    result = [p for p in all_files if os.path.exists(p)]
    print(f"  CoughVID: {len(result)} unique files across all tasks")
    return result


def get_coswara_files():
    """Load ALL unique Coswara file paths across all tasks."""
    import glob as _glob
    all_files = set()
    for npy in _glob.glob("feature/coswara_new_eval/filenames_*.npy"):
        try:
            paths = np.load(npy, allow_pickle=True).tolist()
            for p in paths: all_files.add(str(p))
        except: pass
    if not all_files:
        for npy in _glob.glob("feature/coswara_eval/filenames_*.npy"):
            try:
                paths = np.load(npy, allow_pickle=True).tolist()
                for p in paths: all_files.add(str(p))
            except: pass
    result = [p for p in all_files if os.path.exists(p)]
    print(f"  Coswara: {len(result)} unique files across all tasks")
    return result


def get_cidrz_files():
    import pandas as pd
    csv = "datasets/CIDRZ/cidrz_matched.csv"
    df  = pd.read_csv(csv)
    base = "datasets/CIDRZ/"
    def fix(p):
        if not str(p).startswith("/"):
            p = base + str(p).lstrip("./")
        return str(p)
    return [fix(p) for p in df["filepath"].tolist() if os.path.exists(fix(p))]


def get_copd_files():
    files = []
    for split in ["train", "test"]:
        for label in ["COPD", "Healthy"]:
            d = f"datasets/COPD_CC/COPD_CC_16k/{split}/{label}"
            if os.path.isdir(d):
                files += [str(p) for p in Path(d).glob("*.wav")]
    return files


def get_coviduk_files():
    npy = "feature/coviduk_new_eval/sound_dir_loc_gender_cough.npy"
    if not os.path.exists(npy):
        npy = "feature/coviduk_eval/sound_dir_loc_gender_cough.npy"
    if not os.path.exists(npy):
        return []
    paths = np.load(npy, allow_pickle=True).tolist()
    return [str(p) for p in paths if os.path.exists(str(p))]


DATASETS = {
    "coughvid": get_coughvid_files,
    "coswara":  get_coswara_files,
    "cidrz":    get_cidrz_files,
    "copd_cc":  get_copd_files,
    "coviduk":  get_coviduk_files,
}


# ── Audio helpers ─────────────────────────────────────────────────────────────
def load_and_crop(path: str) -> torch.Tensor:
    """
    Load wav file, resample to 16kHz, centre-crop to 2s.
    Returns tensor (1, 1, CLIP_SAMP) ready for EBEN.
    """
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y[:, 0]

    # Resample if needed
    if sr != SR:
        t = torch.tensor(y).unsqueeze(0)
        y = torchaudio.functional.resample(t, sr, SR).squeeze(0).numpy()

    # Centre crop or pad to CLIP_SAMP
    if len(y) >= CLIP_SAMP:
        start = (len(y) - CLIP_SAMP) // 2
        y = y[start: start + CLIP_SAMP]
    else:
        y = np.pad(y, (0, CLIP_SAMP - len(y)))

    # Normalize
    peak = np.abs(y).max()
    if peak > 1e-6:
        y = y / peak

    return torch.tensor(y, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1,1,T)


def apply_eben(model, audio_tensor: torch.Tensor) -> np.ndarray:
    """
    Apply EBEN reverse model to (1,1,T) tensor.
    Returns simulated BC audio as numpy array (T,).
    EBEN requires input length to be a multiple of its stride —
    cut_to_valid_length handles this.
    """
    audio_tensor = audio_tensor.to(DEVICE)
    audio_tensor = model.cut_to_valid_length(audio_tensor)
    with torch.no_grad():
        out, _ = model(audio_tensor)
    out_np = out.squeeze().cpu().numpy()

    # Normalize output
    peak = np.abs(out_np).max()
    if peak > 1e-6:
        out_np = out_np / peak
    return out_np.astype(np.float32)


def out_path(sensor: str, dataset: str, src_path: str) -> str:
    """
    Compute output path with unique filename.
    Uses parent_folder__filename.wav to handle datasets like Coswara
    where all files share the same name (cough-shallow.wav) but live
    in unique subject-ID subdirectories.
    e.g. datasets/bc_simulated/temple_vibration_pickup/coswara/
             iV3Db6t1T8b7c5HQY2TwxIhjbzD3__cough-shallow.wav
    """
    p       = Path(src_path)
    fname   = p.name                      # e.g. cough-shallow.wav
    parent  = p.parent.name               # e.g. subject ID or date folder
    # Only prepend parent if filename alone is not unique enough
    # Use parent__fname so it's always safe across all datasets
    unique_name = f"{parent}__{fname}"
    out_dir = os.path.join(OUT_BASE, sensor, dataset)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, unique_name)


# ── Main simulation loop ──────────────────────────────────────────────────────
def simulate_sensor(sensor: str, datasets_to_run: list, args):
    print(f"\n{'='*65}")
    print(f"Sensor: {sensor}")
    print(f"Model:  Cnam-LMSSC/EBEN_reverse_{sensor}")
    print(f"{'='*65}")

    # Load EBEN reverse model
    print("Loading model...")
    from vibravox.torch_modules.dnn.eben_generator import EBENGenerator
    model = EBENGenerator.from_pretrained(f"Cnam-LMSSC/EBEN_reverse_{sensor}")
    model.eval().to(DEVICE)
    print(f"  Loaded on {DEVICE}  ({sum(p.numel() for p in model.parameters()):,} params)")

    sensor_stats = {}

    for ds_name in datasets_to_run:
        print(f"\n  Dataset: {ds_name}")

        # Get file list
        try:
            files = DATASETS[ds_name]()
        except Exception as e:
            print(f"  [skip] Could not load file list: {e}")
            continue

        if not files:
            print(f"  [skip] No files found for {ds_name}")
            continue

        print(f"  Files: {len(files)}")

        saved   = 0
        skipped = 0
        errors  = 0
        t0      = time.time()

        for src in tqdm(files, desc=f"    {ds_name}", leave=False):
            dst = out_path(sensor, ds_name, src)

            # Resume: skip if already done
            if os.path.exists(dst):
                skipped += 1
                continue

            try:
                audio   = load_and_crop(src)
                bc_audio = apply_eben(model, audio)

                # Pad/trim to exactly CLIP_SAMP in case EBEN trimmed slightly
                if len(bc_audio) < CLIP_SAMP:
                    bc_audio = np.pad(bc_audio, (0, CLIP_SAMP - len(bc_audio)))
                else:
                    bc_audio = bc_audio[:CLIP_SAMP]

                sf.write(dst, bc_audio, SR, subtype="PCM_16")
                saved += 1

            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"\n  [error] {Path(src).name}: {e}")

        elapsed = time.time() - t0
        rate    = saved / elapsed if elapsed > 0 else 0
        print(f"  {ds_name}: saved={saved}  skipped={skipped}  "
              f"errors={errors}  ({rate:.1f} files/s)")

        sensor_stats[ds_name] = {
            "saved": saved, "skipped": skipped,
            "errors": errors, "total": len(files)
        }

    # Free GPU memory before next sensor
    del model
    torch.cuda.empty_cache()

    return sensor_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sensor",  type=str, default="all",
                   help=f"Sensor name or 'all'. Options: {ALL_SENSORS}")
    p.add_argument("--dataset", type=str, default="all",
                   help=f"Dataset name or 'all'. Options: {list(DATASETS.keys())}")
    args = p.parse_args()

    # Resolve sensors
    if args.sensor == "all":
        sensors = ALL_SENSORS
    elif args.sensor in ALL_SENSORS:
        sensors = [args.sensor]
    else:
        print(f"ERROR: unknown sensor '{args.sensor}'")
        sys.exit(1)

    # Resolve datasets
    if args.dataset == "all":
        datasets_to_run = list(DATASETS.keys())
    elif args.dataset in DATASETS:
        datasets_to_run = [args.dataset]
    else:
        print(f"ERROR: unknown dataset '{args.dataset}'")
        sys.exit(1)

    print(f"\nBC Simulation using pre-trained EBEN reverse models")
    print(f"(Hauret et al., Vibravox, Speech Communication 2025)")
    print(f"Device:   {DEVICE}")
    print(f"Sensors:  {sensors}")
    print(f"Datasets: {datasets_to_run}")
    print(f"Output:   {OUT_BASE}/")

    all_stats  = {}
    total_start = time.time()

    for sensor in sensors:
        stats = simulate_sensor(sensor, datasets_to_run, args)
        all_stats[sensor] = stats

    # ── Final summary ─────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print(f"\n{'='*65}")
    print(f"Simulation complete in {total_elapsed/60:.1f} min")
    print(f"{'='*65}")

    print(f"\nFiles generated per sensor per dataset:")
    header = f"  {'Sensor':<35}" + "".join(f" {d:>10}" for d in datasets_to_run)
    print(header)
    print(f"  {'-'*60}")
    for sensor in sensors:
        row = f"  {sensor:<35}"
        for ds in datasets_to_run:
            n = all_stats.get(sensor, {}).get(ds, {}).get("saved", 0) + \
                all_stats.get(sensor, {}).get(ds, {}).get("skipped", 0)
            row += f" {n:>10}"
        print(row)

    # Disk usage
    total_bytes = 0
    for root, dirs, files in os.walk(OUT_BASE):
        for fname in files:
            try:
                total_bytes += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    print(f"\nTotal disk used: {total_bytes/1e9:.1f} GB in {OUT_BASE}/")

    # Save stats JSON
    stats_path = os.path.join(OUT_BASE, "simulation_stats.json")
    os.makedirs(OUT_BASE, exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"Stats saved to: {stats_path}")


if __name__ == "__main__":
    main()