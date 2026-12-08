"""
KDD_bc_linear_eval.py
=====================
Linear probe evaluation on BC simulated features.
Mirrors linear_eval_v1.py and linear_eval_regression_v1.py exactly,
pointing at feature/bc_sim/{sensor}/ directories.

BCoughBench task IDs (independent of CoughBench):

Classification tasks (9):
  BC-D1  CIDRZ TB detection
  BC-D2  COPD-CC COPD detection
  BC-D3  Coswara symptomatic/healthy
  BC-D4  CoughVID symptomatic/healthy
  BC-D5  CovidUK COVID detection
  BC-M1  Coswara sex classification
  BC-M2  CIDRZ sex classification
  BC-C1  CoughVID wet/dry cough
  BC-C2  Coswara cough type

Regression tasks (3):
  BC-R1  CoughVID age (continuous, MAE)
  BC-R2  Coswara age (continuous, MAE)
  BC-R3  CIDRZ age (continuous, MAE)

Run from: ~/WFM/foundation_models/OPERA
Usage:
    conda activate opera

    # All sensors, all tasks, all models
    python wearable_sim/bc_sim/KDD_bc_linear_eval.py

    # Single sensor
    python wearable_sim/bc_sim/KDD_bc_linear_eval.py \
        --sensor temple_vibration_pickup

    # Single task
    python wearable_sim/bc_sim/KDD_bc_linear_eval.py \
        --sensor forehead_accelerometer --task D08

Estimated time: ~2-3 hours total (all sensors, all tasks, all models)
"""

import os
import sys
import json
import argparse
import collections
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from torch.utils.data import DataLoader
from src.model.models_eval import LinearHead, LinearHeadR

# ── Config ────────────────────────────────────────────────────────────────────
FEAT_BASE   = "feature/bc_sim"
RESULTS_DIR = "results/bc_sim"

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

# ── Classification task definitions ──────────────────────────────────────────
# Each: (task_id, dataset_eval_dir, feature_suffix, split_suffix, n_classes, description)
CLASSIFICATION_TASKS = [
    ("BC-D1", "cidrz_eval",    "tb",                       "tb",                       2, "CIDRZ TB/non-TB"),
    ("BC-D2", "copd_cc_eval",  "copd",                     "copd_val",                 2, "COPD-CC COPD/Healthy"),
    ("BC-D3", "coswara_eval",  "symptomatic_cough-shallow","symptomatic_cough-shallow",2, "Coswara Symptomatic"),
    ("BC-D4", "coughvid_eval", "symptomatic",              "symptomatic",              2, "CoughVID Symptomatic"),
    ("BC-D5", "coviduk_eval",  "covid_cough",              "covid_cough",              2, "CovidUK COVID"),
    ("BC-M1", "coswara_eval",  "sex_cough-shallow",        "sex_cough-shallow",        2, "Coswara Sex"),
    ("BC-M2", "cidrz_eval",    "sex",                      "sex",                      2, "CIDRZ Sex"),
    ("BC-C1", "coughvid_eval", "wetdry",                   "wetdry",                   2, "CoughVID Wet/Dry"),
    ("BC-C2", "coswara_eval",  "coughtype",                "coughtype",                2, "Coswara Cough Type"),
]

# ── Regression task definitions ───────────────────────────────────────────────
# Each: (task_id, dataset_eval_dir, feature_suffix, split_suffix, description)
REGRESSION_TASKS = [
    ("BC-R1", "coughvid_eval", "age_reg",          "age_reg",          "CoughVID Age (yr)"),
    ("BC-R2", "coswara_eval",  "age_cough-shallow","age_cough-shallow", "Coswara Age (yr)"),
    ("BC-R3", "cidrz_eval",    "age",              "age",               "CIDRZ Age (yr)"),
]

# Smartphone baselines from CoughBench (for delta reporting)
PHONE_BASELINES = {
    "BC-D1": 0.648, "BC-D2": 0.832, "BC-D3": 0.846,
    "BC-D4": 0.647, "BC-D5": 0.697, "BC-M1": 0.924,
    "BC-M2": 0.954, "BC-C1": 0.711, "BC-C2": 0.809,
    "BC-R1": 9.61,  "BC-R2": 9.12,  "BC-R3": 10.29,
}

# Mean-predictor baselines for regression (MAD)
MAD_BASELINES = {
    "BC-R1": 10.29, "BC-R2": 11.31, "BC-R3": 10.35,
}


# ── Dataset classes ───────────────────────────────────────────────────────────
class FeatureDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data  = data[0]
        self.label = data[1]

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        return (torch.tensor(self.data[idx],  dtype=torch.float),
                torch.tensor(self.label[idx], dtype=torch.long))


class FeatureDatasetR(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data  = data[0]
        self.label = data[1]

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        return (torch.tensor(self.data[idx],  dtype=torch.float),
                torch.tensor(self.label[idx], dtype=torch.float))


class DecayLearningRate(pl.Callback):
    def __init__(self, weight=0.97):
        self.old_lrs = []
        self.weight  = weight

    def on_train_start(self, trainer, pl_module):
        for optimizer in trainer.optimizers:
            self.old_lrs.append([g["lr"] for g in optimizer.param_groups])

    def on_train_epoch_end(self, trainer, pl_module):
        for opt_idx, optimizer in enumerate(trainer.optimizers):
            new_lrs = []
            for p_idx, pg in enumerate(optimizer.param_groups):
                new_lr = self.old_lrs[opt_idx][p_idx] * self.weight
                pg["lr"] = new_lr
                new_lrs.append(new_lr)
            self.old_lrs[opt_idx] = new_lrs


# ── Data loader helpers ───────────────────────────────────────────────────────
def load_cls_data(sensor, ds_eval_dir, feature_suffix, split_suffix, use_feature):
    """Load classification features, labels, splits for a given sensor."""
    feat_dir = os.path.join(FEAT_BASE, sensor, ds_eval_dir)
    x  = np.load(os.path.join(feat_dir, f"{use_feature}_feature_{feature_suffix}.npy")).squeeze()
    y  = np.load(os.path.join(feat_dir, f"label_{feature_suffix}.npy"), allow_pickle=True)
    sp = np.load(os.path.join(feat_dir, f"split_{split_suffix}.npy"),   allow_pickle=True)
    y  = np.array(y).astype(int)
    sp = np.array(sp)
    return x[sp=="train"], y[sp=="train"], x[sp=="val"], y[sp=="val"], x[sp=="test"], y[sp=="test"]


def load_reg_data(sensor, ds_eval_dir, feature_suffix, split_suffix, use_feature):
    """Load regression features, labels, splits for a given sensor."""
    feat_dir = os.path.join(FEAT_BASE, sensor, ds_eval_dir)
    x  = np.load(os.path.join(feat_dir, f"{use_feature}_feature_{feature_suffix}.npy")).squeeze()
    y  = np.load(os.path.join(feat_dir, f"label_{feature_suffix}.npy"),
                 allow_pickle=True).astype(float).reshape(-1, 1)
    sp = np.load(os.path.join(feat_dir, f"split_{split_suffix}.npy"), allow_pickle=True)
    sp = np.array(sp)
    return (x[sp=="train"], y[sp=="train"],
            x[sp=="val"],   y[sp=="val"],
            x[sp=="test"],  y[sp=="test"])


# ── Evaluation functions ──────────────────────────────────────────────────────
def eval_classification(sensor, ds_eval_dir, feature_suffix, split_suffix,
                        n_classes, use_feature, task_id,
                        l2=1e-5, lr=1e-4, epochs=64, batch=64):
    """Run one classification evaluation. Returns (auc, se@sp95, ece)."""
    x_tr, y_tr, x_va, y_va, x_te, y_te = load_cls_data(
        sensor, ds_eval_dir, feature_suffix, split_suffix, use_feature)

    print(f"    Train: {collections.Counter(y_tr.tolist())}")
    print(f"    Val:   {collections.Counter(y_va.tolist())}")
    print(f"    Test:  {collections.Counter(y_te.tolist())}")

    feat_dim = x_tr.shape[1]

    tr_loader = DataLoader(FeatureDataset((x_tr, y_tr)), batch_size=batch, num_workers=2, shuffle=True)
    va_loader = DataLoader(FeatureDataset((x_va, y_va)), batch_size=batch, num_workers=2, shuffle=False)
    te_loader = DataLoader(FeatureDataset((x_te, y_te)), batch_size=batch, num_workers=2, shuffle=False)

    model = LinearHead(feat_dim=feat_dim, classes=n_classes, l2_strength=l2)

    ckpt_dir = os.path.join("cks/bc_sim", sensor, task_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        monitor="valid_auc", mode="max", dirpath=ckpt_dir,
        filename=f"{use_feature}-{{epoch:02d}}-{{valid_auc:.3f}}"
    )
    trainer = pl.Trainer(
        max_epochs=epochs, accelerator="gpu", devices=1, logger=False,
        callbacks=[DecayLearningRate(0.97), ckpt_cb],
        gradient_clip_val=1.0, log_every_n_steps=1, enable_progress_bar=False
    )
    trainer.fit(model, tr_loader, va_loader)
    ckpt = ckpt_cb.best_model_path if ckpt_cb.best_model_path else None
    res  = trainer.test(dataloaders=te_loader, ckpt_path=ckpt)
    auc  = float(res[0]["test_auc"])
    se   = float(res[0].get("test_se_at_sp95", float("nan")))
    ece  = float(res[0].get("test_ece",         float("nan")))
    return auc, se, ece


def eval_regression(sensor, ds_eval_dir, feature_suffix, split_suffix,
                    use_feature, task_id,
                    l2=1e-5, lr=1e-4, epochs=64, batch=64, head="mlp_small"):
    """Run one regression evaluation. Returns MAE."""
    x_tr, y_tr, x_va, y_va, x_te, y_te = load_reg_data(
        sensor, ds_eval_dir, feature_suffix, split_suffix, use_feature)

    train_mean = float(np.mean(y_tr))
    train_std  = float(np.std(y_tr))
    feat_dim   = x_tr.shape[1]

    print(f"    Train N={len(x_tr)} Val N={len(x_va)} Test N={len(x_te)}")
    print(f"    Target mean={train_mean:.2f} std={train_std:.2f}")

    tr_loader = DataLoader(FeatureDatasetR((x_tr, y_tr)), batch_size=batch, num_workers=2, shuffle=True)
    va_loader = DataLoader(FeatureDatasetR((x_va, y_va)), batch_size=batch, num_workers=2, shuffle=False)
    te_loader = DataLoader(FeatureDatasetR((x_te, y_te)), batch_size=batch, num_workers=2, shuffle=False)

    model = LinearHeadR(feat_dim=feat_dim, output_dim=1,
                        l2_strength=l2, head=head,
                        mean=train_mean, std=train_std)

    ckpt_dir = os.path.join("cks/bc_sim", sensor, task_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        monitor="valid_MAE", mode="min", dirpath=ckpt_dir,
        filename=f"{use_feature}-{{epoch:02d}}-{{valid_MAE:.3f}}"
    )
    early_stop = EarlyStopping(monitor="valid_MAE", min_delta=0.001, patience=10, mode="min")

    trainer = pl.Trainer(
        max_epochs=epochs, accelerator="gpu", devices=1, logger=False,
        callbacks=[DecayLearningRate(0.97), ckpt_cb, early_stop],
        gradient_clip_val=1.0, log_every_n_steps=1, enable_progress_bar=False
    )
    trainer.fit(model, tr_loader, va_loader)
    ckpt = ckpt_cb.best_model_path if ckpt_cb.best_model_path else None
    res = trainer.test(dataloaders=te_loader, ckpt_path=ckpt)
    return float(res[0]["test_MAE"])


# ── Per-sensor evaluation ─────────────────────────────────────────────────────
def evaluate_sensor(sensor: str, args):
    print(f"\n{'='*65}")
    print(f"Sensor: {sensor}")
    print(f"{'='*65}")

    os.makedirs(os.path.join(RESULTS_DIR, sensor), exist_ok=True)
    results_path = os.path.join(RESULTS_DIR, sensor, "results.json")

    # Load existing results if resuming
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
    else:
        results = {}

    models = list(MODEL_CONFIGS.items())
    n_seeds = args.n_run

    # Filter tasks if specific task requested
    cls_tasks = CLASSIFICATION_TASKS
    reg_tasks = REGRESSION_TASKS
    if args.task != "all":
        cls_tasks = [t for t in CLASSIFICATION_TASKS if t[0] == args.task]
        reg_tasks = [t for t in REGRESSION_TASKS if t[0] == args.task]

    # ── Classification ────────────────────────────────────────────────────────
    for task_id, ds_dir, feat_suf, split_suf, n_cls, desc in cls_tasks:
        print(f"\n  [{task_id}] {desc}")

        for model_name, dim in models:
            use_feature = model_name + str(dim)
            result_key  = f"{task_id}_{use_feature}"

            if result_key in results and not args.overwrite:
                r = results[result_key]
                print(f"  [skip] {result_key} already done — "
                      f"auc={r['auc_mean']:.3f} se={r['se_mean']:.3f} ece={r['ece_mean']:.4f}")
                continue

            print(f"\n  {use_feature}")

            # Check feature file exists
            feat_path = os.path.join(
                FEAT_BASE, sensor, ds_dir,
                f"{use_feature}_feature_{feat_suf}.npy")
            if not os.path.exists(feat_path):
                print(f"  [skip] feature file missing: {feat_path}")
                continue

            auc_scores, se_scores, ece_scores = [], [], []

            for seed in range(n_seeds):
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)

                try:
                    auc, se, ece = eval_classification(
                        sensor, ds_dir, feat_suf, split_suf,
                        n_cls, use_feature, task_id)
                    auc_scores.append(auc)
                    se_scores.append(se)
                    ece_scores.append(ece)
                    print(f"    seed {seed}: auc={auc:.3f} se={se:.3f} ece={ece:.4f}")
                except Exception as e:
                    print(f"    seed {seed} ERROR: {e}")

            if not auc_scores:
                continue

            phone  = PHONE_BASELINES.get(task_id, float("nan"))
            result = {
                "task":      task_id,
                "desc":      desc,
                "model":     use_feature,
                "sensor":    sensor,
                "auc_mean":  float(np.mean(auc_scores)),
                "auc_std":   float(np.std(auc_scores)),
                "se_mean":   float(np.nanmean(se_scores)),
                "se_std":    float(np.nanstd(se_scores)),
                "ece_mean":  float(np.nanmean(ece_scores)),
                "ece_std":   float(np.nanstd(ece_scores)),
                "phone_auc": phone,
                "delta_auc": float(np.mean(auc_scores)) - phone,
                "seeds":     auc_scores,
            }
            results[result_key] = result
            print(f"  ✓ {result_key}: auc={result['auc_mean']:.3f}±{result['auc_std']:.3f} "
                  f"Δ={result['delta_auc']:+.3f} se={result['se_mean']:.3f} ece={result['ece_mean']:.4f}")

            # Save after each model (resume-friendly)
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)

    # ── Regression ───────────────────────────────────────────────────────────
    for task_id, ds_dir, feat_suf, split_suf, desc in reg_tasks:
        print(f"\n  [{task_id}] {desc}")

        for model_name, dim in models:
            use_feature = model_name + str(dim)
            result_key  = f"{task_id}_{use_feature}"

            if result_key in results and not args.overwrite:
                r = results[result_key]
                print(f"  [skip] {result_key} already done — mae={r['mae_mean']:.3f}")
                continue

            print(f"\n  {use_feature}")

            feat_path = os.path.join(
                FEAT_BASE, sensor, ds_dir,
                f"{use_feature}_feature_{feat_suf}.npy")
            if not os.path.exists(feat_path):
                print(f"  [skip] feature file missing: {feat_path}")
                continue

            mae_scores = []

            for seed in range(n_seeds):
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)

                try:
                    mae = eval_regression(
                        sensor, ds_dir, feat_suf, split_suf,
                        use_feature, task_id, head=args.head)
                    mae_scores.append(mae)
                    print(f"    seed {seed}: mae={mae:.3f}")
                except Exception as e:
                    print(f"    seed {seed} ERROR: {e}")

            if not mae_scores:
                continue

            phone = PHONE_BASELINES.get(task_id, float("nan"))
            mad   = MAD_BASELINES.get(task_id, float("nan"))
            result = {
                "task":       task_id,
                "desc":       desc,
                "model":      use_feature,
                "sensor":     sensor,
                "mae_mean":   float(np.mean(mae_scores)),
                "mae_std":    float(np.std(mae_scores)),
                "mad":        mad,
                "phone_mae":  phone,
                "delta_mae":  float(np.mean(mae_scores)) - phone,
                "seeds":      mae_scores,
            }
            results[result_key] = result
            print(f"  ✓ {result_key}: mae={result['mae_mean']:.3f}±{result['mae_std']:.3f} "
                  f"Δ={result['delta_mae']:+.3f} (phone={phone:.2f} MAD={mad:.2f})")

            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)

    return results


# ── Summary table ─────────────────────────────────────────────────────────────
def print_summary(all_results: dict):
    print(f"\n{'='*100}")
    print("BCoughBench Results Summary")
    print(f"{'='*100}")

    # Classification summary — best model per task per sensor
    print("\nClassification AUROC (best model per sensor):")
    header = f"{'Task':<30} {'Phone':>7}" + "".join(
        f" {s[:7]:>9}" for s in ALL_SENSORS)
    print(header)
    print("-" * 100)

    for task_id, _, _, _, _, desc in CLASSIFICATION_TASKS:
        phone = PHONE_BASELINES.get(task_id, float("nan"))
        row   = f"{desc[:30]:<30} {phone:>7.3f}"
        for sensor in ALL_SENSORS:
            best_auc = float("nan")
            for model_name, dim in MODEL_CONFIGS.items():
                key = f"{task_id}_{model_name}{dim}"
                r   = all_results.get(sensor, {}).get(key, {})
                if r and r.get("auc_mean", 0) > best_auc:
                    best_auc = r["auc_mean"]
            row += f" {best_auc:>9.3f}" if not np.isnan(best_auc) else f" {'—':>9}"
        print(row)

    # Regression summary
    print("\nAge Regression MAE (best model per sensor):")
    header = f"{'Task':<30} {'Phone':>7} {'MAD':>6}" + "".join(
        f" {s[:7]:>9}" for s in ALL_SENSORS)
    print(header)
    print("-" * 100)

    for task_id, _, _, _, desc in REGRESSION_TASKS:
        phone = PHONE_BASELINES.get(task_id, float("nan"))
        mad   = MAD_BASELINES.get(task_id, float("nan"))
        row   = f"{desc:<30} {phone:>7.2f} {mad:>6.2f}"
        for sensor in ALL_SENSORS:
            best_mae = float("inf")
            for model_name, dim in MODEL_CONFIGS.items():
                key = f"{task_id}_{model_name}{dim}"
                r   = all_results.get(sensor, {}).get(key, {})
                if r and r.get("mae_mean", float("inf")) < best_mae:
                    best_mae = r["mae_mean"]
            row += f" {best_mae:>9.2f}" if best_mae < float("inf") else f" {'—':>9}"
        print(row)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sensor",    default="all",
                   help=f"Sensor or 'all'. Options: {ALL_SENSORS}")
    p.add_argument("--task",      default="all",
                   help="Task ID (BC-D1, BC-R1, etc.) or 'all'")
    p.add_argument("--model",     default="all",
                   help="Model name or 'all'")
    p.add_argument("--n_run",     type=int, default=5,
                   help="Number of seeds (default: 5)")
    p.add_argument("--head",      default="mlp_small",
                   choices=["linear", "mlp", "mlp_small"],
                   help="Regression head architecture")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-run even if results exist")
    args = p.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    sensors = ALL_SENSORS if args.sensor == "all" else [args.sensor]

    all_results = {}
    for sensor in sensors:
        sensor_results = evaluate_sensor(sensor, args)
        all_results[sensor] = sensor_results

    # Save combined results
    combined_path = os.path.join(RESULTS_DIR, "all_results.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to: {combined_path}")

    print_summary(all_results)


if __name__ == "__main__":
    main()