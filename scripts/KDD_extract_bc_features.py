"""
KDD_extract_bc_features.py
==========================
Extract FM embeddings from simulated BC cough audio for all 5 sensors.
Reuses existing labels/splits from original CoughBench feature dirs.
Saves BC features to feature/bc_sim/{sensor}/{dataset}_eval/

Feature format mirrors existing pipeline exactly:
  {model}{dim}_feature_{task}.npy   ← BC features (new)
  label_{task}.npy                  ← copied from original (unchanged)
  split_{task}.npy                  ← copied from original (unchanged)
  sound_dir_loc_{task}.npy          ← BC audio paths (new)

Run from: ~/WFM/foundation_models/OPERA
Usage:
    conda activate opera

    # All sensors, all datasets, all models
    python wearable_sim/bc_sim/KDD_extract_bc_features.py

    # Single sensor + model (for testing)
    python wearable_sim/bc_sim/KDD_extract_bc_features.py \
        --sensor temple_vibration_pickup --model HeAR --dim 512

    # Single dataset
    python wearable_sim/bc_sim/KDD_extract_bc_features.py \
        --dataset cidrz --sensor forehead_accelerometer

Estimated time: ~1 GPU hour per sensor (5 sensors = ~5 hours total)
"""

import os
FM_ROOT = os.environ.get("FM_ROOT", os.path.abspath(".."))
import sys
import shutil
import argparse
import numpy as np
import torch
import librosa
from pathlib import Path
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
SR        = 16000
CLIP_SAMP = SR * 2
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BC_BASE   = "datasets/bc_simulated"
FEAT_BASE = "feature/bc_sim"

ALL_SENSORS = [
    "forehead_accelerometer",
    "soft_in_ear_microphone",
    "rigid_in_ear_microphone",
    "temple_vibration_pickup",
    "throat_microphone",
]

MODEL_CONFIGS = {
    "operaCT": 768,
    "operaCE": 1280,
    "operaGT": 384,
    "HeAR":    512,
    "M2D":     3840,
}

# ── Dataset configs ───────────────────────────────────────────────────────────
# Each entry: (original_feature_dir, tasks, npy_pattern, has_modality)
DATASET_CONFIGS = {
    "coughvid": {
        "orig_dir": "feature/coughvid_new_eval",
        "tasks": [
            ("covid",       "sound_dir_loc_covid.npy"),
            ("symptomatic", "sound_dir_loc_symptomatic.npy"),
            ("respiratory", "sound_dir_loc_respiratory.npy"),
            ("gender",      "sound_dir_loc_gender.npy"),
            ("age",         "sound_dir_loc_age.npy"),
            ("wetdry",      "sound_dir_loc_wetdry.npy"),
            ("wheezing",    "sound_dir_loc_wheezing.npy"),
            ("severity",    "sound_dir_loc_severity.npy"),
            # Regression task
            ("age_reg",     "sound_dir_loc_age_reg.npy"),
        ],
        "bc_dataset": "coughvid",
    },
    "coswara": {
        "orig_dir": "feature/coswara_new_eval",
        "tasks": [
            ("symptomatic_cough-shallow", "filenames_symptomatic_cough-shallow.npy"),
            ("sex_cough-shallow",         "filenames_sex_cough-shallow.npy"),
            ("smoker_cough-shallow",      "filenames_smoker_cough-shallow.npy"),
            ("coughtype",                 "filenames_coughtype.npy"),
            # Regression task
            ("age_cough-shallow",         "filenames_age_cough-shallow.npy"),
        ],
        "bc_dataset": "coswara",
    },
    "cidrz": {
        "orig_dir": "feature/cidrz_eval",
        "tasks": [
            ("tb",      None),   # built from CSV (classification)
            ("sex",     None),
            ("smoking", None),
            ("age",     "cidrz_reg_age"),  # regression — special builder
        ],
        "bc_dataset": "cidrz",
    },
    "copd_cc": {
        "orig_dir": "feature/copd_eval",
        "tasks": [
            ("copd", None),      # built from directory
        ],
        "bc_dataset": "copd_cc",
    },
    "coviduk": {
        "orig_dir": "feature/coviduk_new_eval",
        "tasks": [
            ("covid_cough",       "sound_dir_loc_covid_cough.npy"),
            ("symptomatic_cough", "sound_dir_loc_symptomatic_cough.npy"),
            ("asthma_cough",      "sound_dir_loc_asthma_cough.npy"),
            ("gender_cough",      "sound_dir_loc_gender_cough.npy"),
            ("smoker_cough",      "sound_dir_loc_smoker_cough.npy"),
            ("age_cough",         "sound_dir_loc_age_cough.npy"),
        ],
        "bc_dataset": "coviduk",
    },
}


# ── BC path mapping ───────────────────────────────────────────────────────────
def bc_path(orig_path: str, sensor: str, dataset: str) -> str:
    """
    Map original audio path to its simulated BC equivalent.
    Uses parent__filename.wav naming (matches KDD_apply_bc_simulation.py).
    """
    p      = Path(str(orig_path))
    parent = p.parent.name
    fname  = p.name
    return os.path.join(BC_BASE, sensor, dataset, f"{parent}__{fname}")


def remap_paths(orig_paths, sensor: str, dataset: str):
    """Remap a list of original paths to BC paths. Returns (bc_paths, valid_mask)."""
    bc_paths  = []
    valid     = []
    missing   = 0
    for p in orig_paths:
        bp = bc_path(str(p), sensor, dataset)
        bc_paths.append(bp)
        exists = os.path.exists(bp)
        valid.append(exists)
        if not exists:
            missing += 1
    if missing > 0:
        print(f"  [warn] {missing}/{len(orig_paths)} BC files missing")
    return np.array(bc_paths), np.array(valid)


# ── Audio loading ─────────────────────────────────────────────────────────────
def load_clip(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) < CLIP_SAMP:
        y = np.pad(y, (0, CLIP_SAMP - len(y)))
    else:
        y = y[:CLIP_SAMP]
    return y


# ── Model loaders ─────────────────────────────────────────────────────────────
def load_hear():
    sys.path.insert(0, FM_ROOT + "")
    from transformers import AutoModel
    import importlib
    au = importlib.import_module("hear.python.data_processing.audio_utils")
    m = AutoModel.from_pretrained("google/hear-pytorch")
    m.eval()
    if torch.cuda.is_available():
        m = m.cuda()
    return m, au.preprocess_audio


def hear_emb(model, pre, wav):
    clips = []
    for s in range(0, max(len(wav) - CLIP_SAMP + 1, 1), SR):
        c = wav[s: s + CLIP_SAMP]
        if len(c) < CLIP_SAMP:
            c = np.pad(c, (0, CLIP_SAMP - len(c)))
        clips.append(c)
    b = torch.tensor(np.array(clips), dtype=torch.float32)
    if torch.cuda.is_available():
        b = b.cuda()
    with torch.no_grad():
        return model(pre(b), return_dict=True).pooler_output.cpu().numpy().mean(0)


def load_m2d():
    sys.path.insert(0, FM_ROOT + "/m2d/examples")
    from portable_m2d import PortableM2D
    w = (FM_ROOT + "/evar/"
         "m2d_vit_base-80x608p16x16p16k-250826-AS+Resp400K/checkpoint-50.pth")
    m = PortableM2D(weight_file=w)
    m.eval()
    if torch.cuda.is_available():
        m = m.cuda()
    return m


def m2d_emb(model, wav):
    if len(wav) < SR:
        wav = np.pad(wav, (0, SR - len(wav)))
    t = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)
    if torch.cuda.is_available():
        t = t.cuda()
    with torch.no_grad():
        return model(t).mean(1).squeeze(0).cpu().numpy()


# ── Core feature extractor ────────────────────────────────────────────────────
def extract_features(model_name: str, dim: int,
                     bc_paths: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    Extract features from BC audio files.
    Invalid (missing) files get zero vectors.
    Returns array of shape (N, dim).
    """
    n_files = len(bc_paths)
    feats   = np.zeros((n_files, dim), dtype=np.float32)

    if model_name in ("operaCT", "operaCE", "operaGT"):
        from src.benchmark.model_util import extract_opera_feature
        valid_paths = bc_paths[valid].tolist()
        if not valid_paths:
            return feats
        input_sec = 8.18 if model_name == "operaGT" else 2.0
        valid_feats = np.array(
            extract_opera_feature(valid_paths, pretrain=model_name,
                                  input_sec=input_sec, dim=dim)
        ).squeeze()
        if valid_feats.ndim == 1:
            valid_feats = valid_feats.reshape(1, -1)
        feats[valid] = valid_feats

    elif model_name == "HeAR":
        model, pre = load_hear()
        valid_idx  = np.where(valid)[0]
        for i in tqdm(valid_idx, desc=f"  HeAR BC"):
            try:
                wav = load_clip(bc_paths[i])
                feats[i] = hear_emb(model, pre, wav)
            except Exception as e:
                print(f"  [error] HeAR {Path(bc_paths[i]).name}: {e}")

    elif model_name == "M2D":
        model     = load_m2d()
        valid_idx = np.where(valid)[0]
        for i in tqdm(valid_idx, desc=f"  M2D BC"):
            try:
                wav = load_clip(bc_paths[i])
                feats[i] = m2d_emb(model, wav)
            except Exception as e:
                print(f"  [error] M2D {Path(bc_paths[i]).name}: {e}")

    return feats


# ── CIDRZ file list builder ───────────────────────────────────────────────────
def build_cidrz_paths(task: str):
    """Rebuild CIDRZ file paths from CSV (mirrors cidrz_processing_v1.py)."""
    import pandas as pd
    CIDRZ_DIR = "datasets/CIDRZ/"
    csv       = CIDRZ_DIR + "cidrz_matched.csv"
    df        = pd.read_csv(csv)

    if task == "tb":
        df = df[df["ground_truth_tb"].isin(["pos", "neg"])].copy()
    elif task == "sex":
        df = df[df["sex"].isin(["m", "f"])].copy()
    elif task == "smoking":
        df = df[df["tobacco_use"].isin(["current", "stopped", "never"])].copy()
    elif task == "cidrz_reg_age":
        # Regression — filter by valid age values (mirrors cidrz_regression_processing.py)
        import pandas as _pd
        df["age"] = _pd.to_numeric(df["age"], errors="coerce")
        df = df[df["age"].notna() & (df["age"] >= 5) & (df["age"] <= 100)].copy()

    def fix(p):
        if not str(p).startswith("/"):
            p = CIDRZ_DIR + str(p).lstrip("./")
        return str(p)

    return np.array([fix(p) for p in df["filepath"].tolist()])


def build_copd_paths():
    """Rebuild COPD-CC file paths from directory structure."""
    files = []
    for split in ["train", "test"]:
        for label in ["COPD", "Healthy"]:
            d = f"datasets/COPD_CC/COPD_CC_16k/{split}/{label}"
            if os.path.isdir(d):
                files += [str(p) for p in sorted(Path(d).glob("*.wav"))]
    return np.array(files)


# ── Per-dataset extraction ────────────────────────────────────────────────────
def process_dataset(ds_name: str, sensor: str, model_name: str, dim: int):
    cfg      = DATASET_CONFIGS[ds_name]
    orig_dir = cfg["orig_dir"]
    bc_ds    = cfg["bc_dataset"]

    # Output directory
    out_dir  = os.path.join(FEAT_BASE, sensor, f"{ds_name}_eval")
    os.makedirs(out_dir, exist_ok=True)

    uf = model_name + str(dim)

    for task_entry in cfg["tasks"]:
        task, npy_name = task_entry

        # Output feature path
        feat_out = os.path.join(out_dir, f"{uf}_feature_{task}.npy")
        if os.path.exists(feat_out):
            print(f"  [skip] {uf}_feature_{task}.npy already exists")
            continue

        print(f"\n  {ds_name} | task={task} | model={uf}")

        # ── Get original audio paths ──────────────────────────────────────────
        # Special case: CIDRZ age regression uses special builder
        actual_task = task
        if task == "cidrz_reg_age":
            actual_task = "age"   # feature file saved as *_feature_age.npy
            orig_paths  = build_cidrz_paths("cidrz_reg_age")
        elif npy_name is not None and npy_name != "cidrz_reg_age":
            # Load from saved npy
            npy_path = os.path.join(orig_dir, npy_name)
            if not os.path.exists(npy_path):
                print(f"  [skip] npy not found: {npy_path}")
                continue
            orig_paths = np.load(npy_path, allow_pickle=True)
        else:
            # Build from source
            if ds_name == "cidrz":
                orig_paths = build_cidrz_paths(task)
            elif ds_name == "copd_cc":
                orig_paths = build_copd_paths()
            else:
                print(f"  [error] no npy and no builder for {ds_name} {task}")
                continue

        # Use actual_task for all output file naming
        task = actual_task

        print(f"  Original files: {len(orig_paths)}")

        # ── Copy labels and splits from original dir ──────────────────────────
        for suffix in ["label", "split"]:
            src = os.path.join(orig_dir, f"{suffix}_{task}.npy")
            dst = os.path.join(out_dir,  f"{suffix}_{task}.npy")
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"  Copied {suffix}_{task}.npy")

        # Also copy barcode / phone / other metadata npy if present
        for prefix in ["barcode", "phone"]:
            src = os.path.join(orig_dir, f"{prefix}_{task}.npy")
            dst = os.path.join(out_dir,  f"{prefix}_{task}.npy")
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)

        # ── Remap to BC paths ─────────────────────────────────────────────────
        bc_paths, valid = remap_paths(orig_paths, sensor, bc_ds)
        n_valid = valid.sum()
        print(f"  BC files found: {n_valid}/{len(orig_paths)}")

        if n_valid == 0:
            print(f"  [error] No BC files found — skipping")
            continue

        # Save BC path list for reference
        bc_loc_out = os.path.join(out_dir, f"bc_sound_dir_loc_{task}.npy")
        if not os.path.exists(bc_loc_out):
            np.save(bc_loc_out, bc_paths)

        # ── Extract features ──────────────────────────────────────────────────
        feats = extract_features(model_name, dim, bc_paths, valid)
        np.save(feat_out, feats)
        print(f"  Saved: {feat_out}  shape={feats.shape}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sensor",  default="all",
                   help=f"Sensor or 'all'. Options: {ALL_SENSORS}")
    p.add_argument("--model",   default="all",
                   help=f"Model or 'all'. Options: {list(MODEL_CONFIGS.keys())}")
    p.add_argument("--dim",     type=int, default=None,
                   help="Embedding dim (auto-detected if --model is specific)")
    p.add_argument("--dataset", default="all",
                   help=f"Dataset or 'all'. Options: {list(DATASET_CONFIGS.keys())}")
    args = p.parse_args()

    # Resolve sensors
    sensors = ALL_SENSORS if args.sensor == "all" else [args.sensor]

    # Resolve models
    if args.model == "all":
        models = list(MODEL_CONFIGS.items())
    else:
        dim = args.dim if args.dim else MODEL_CONFIGS[args.model]
        models = [(args.model, dim)]

    # Resolve datasets
    datasets = list(DATASET_CONFIGS.keys()) if args.dataset == "all" \
               else [args.dataset]

    print(f"\nBC Feature Extraction")
    print(f"Device:   {DEVICE}")
    print(f"Sensors:  {sensors}")
    print(f"Models:   {[m for m, d in models]}")
    print(f"Datasets: {datasets}")
    print(f"Output:   {FEAT_BASE}/")
    print()

    for sensor in sensors:
        print(f"\n{'='*60}")
        print(f"Sensor: {sensor}")
        print(f"{'='*60}")

        for model_name, dim in models:
            print(f"\n  Model: {model_name}{dim}")

            for ds_name in datasets:
                print(f"\n  --- {ds_name} ---")
                try:
                    process_dataset(ds_name, sensor, model_name, dim)
                except Exception as e:
                    print(f"  [ERROR] {ds_name} {model_name}: {e}")
                    import traceback
                    traceback.print_exc()

    print(f"\n{'='*60}")
    print("Feature extraction complete.")
    print(f"{'='*60}")

    # Summary
    print("\nFeature files per sensor:")
    for sensor in sensors:
        total = 0
        for ds_name in datasets:
            d = os.path.join(FEAT_BASE, sensor, f"{ds_name}_eval")
            if os.path.isdir(d):
                n = len([f for f in os.listdir(d) if f.endswith("_feature_") or
                         "feature" in f and f.endswith(".npy")])
                total += n
        print(f"  {sensor}: {total} feature files")


if __name__ == "__main__":
    main()