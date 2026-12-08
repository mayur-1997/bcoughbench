# BCoughBench: Respiratory Foundation Models Under Body-Coupled Wearable Sensors

Code and results for **BCoughBench**, a benchmark that asks whether respiratory audio foundation models still work when cough audio comes from a **body-coupled wearable sensor** (in-ear, throat, forehead or temple) instead of a smartphone microphone.

> **Paper:** M. Sanap, P. Desikan, E. Lobaton. *BCoughBench: Benchmarking Respiratory Acoustic Foundation Models Under Body-Coupled Wearable Sensor Conditions.* KDD Workshop on Reliable Scientific Foundation Models (RelSciFM), 2026. [arXiv:2606.25116](https://arxiv.org/abs/2606.25116)

![BCoughBench pipeline](docs/pipeline.png)

## How it works

Respiratory foundation models are trained and benchmarked on smartphone recordings, but wearables pick up sound through skin and bone, which removes much of the high-frequency content. BCoughBench measures how much that costs, without collecting new data:

1. **Smartphone cough clips** from five labeled datasets (CoughVID, Coswara, CIDRZ, COPD-CC, COVID-19 UK) are resampled to 16 kHz mono and cut to 2 s.
2. **Body-coupled simulation.** Pretrained **EBEN** reverse models from the Vibravox project (air conduction → body conduction) convert every clip into five wearable versions: **forehead accelerometer, soft in-ear microphone, rigid in-ear microphone, temple vibration pickup and throat microphone**.
3. **Frozen foundation models.** Five encoders (**OPERA-CT, OPERA-CE, OPERA-GT, HeAR, M2D+Resp**) embed the original and simulated clips once; the embeddings are reused for every task.
4. **Evaluation.** A linear probe is trained for each task–sensor combination on **9 classification tasks** (disease, demographic and cough type), and an MLP-small head on **3 age-regression tasks**, 5 seeds each. The foundation models are never adapted to the wearable audio, and every result is compared with the smartphone baseline (Δ = body-coupled − phone).

Metrics: **AUROC**, **sensitivity at 95% specificity (Se@Sp95)**, which is treated as clinically unusable below 0.20, **expected calibration error (ECE)**, and **MAE** against a mean-predictor baseline for regression.

## Results

**Mean AUROC over the 9 classification tasks** (best model per task):

| Condition | Mean AUROC | Δ vs. phone |
|---|---|---|
| Smartphone | 0.785 | – |
| Soft in-ear microphone | 0.723 | −0.062 |
| Forehead accelerometer | 0.722 | −0.063 |
| Rigid in-ear microphone | 0.717 | −0.068 |
| Throat microphone | 0.713 | −0.072 |
| Temple vibration pickup | 0.689 | −0.096 |

**Per task** (phone AUROC vs. range across the five sensors):

| Task | Phone | Body-coupled | Mean Δ |
|---|---|---|---|
| TB / non-TB (CIDRZ) | 0.648 | 0.559–0.618 | −0.063 |
| COPD / healthy (COPD-CC) | 0.832 | 0.733–0.825 | −0.032 |
| Symptomatic (Coswara) | 0.846 | 0.749–0.787 | −0.073 |
| Symptomatic (CoughVID) | 0.647 | 0.582–0.615 | −0.043 |
| COVID / non-COVID (COVID-19 UK) | 0.697 | 0.684–0.703 | −0.004 |
| Sex (Coswara) | 0.924 | 0.871–0.934 | −0.024 |
| Sex (CIDRZ) | 0.954 | 0.596–0.628 | **−0.341** |
| Wet / dry cough (CoughVID) | 0.711 | 0.635–0.732 | −0.039 |
| Shallow / heavy cough (Coswara) | 0.809 | 0.771–0.782 | −0.034 |

**Key findings**

- Every wearable condition costs accuracy; the **temple pickup** hurts most and the **soft in-ear** least.
- **Sex classification on CIDRZ collapses** (0.954 → about 0.6), while **COVID detection is almost unaffected**.
- No model reaches the clinical sensitivity threshold (Se@Sp95 ≥ 0.20) on most disease tasks under any wearable sensor.
- **Age regression is robust**. With HeAR, CoughVID age error even improves under the forehead accelerometer (MAE 9.61 → 8.97 years).

Full per-sensor, per-model and per-seed numbers (AUROC, Se@Sp95, ECE, MAE) are in [`results/`](results/).

## Repository layout

```
scripts/
  KDD_download_vibravox.py      download reference Vibravox recordings
  KDD_apply_bc_simulation.py    create the 5 body-coupled versions of each dataset with EBEN
  KDD_extract_bc_features.py    embed simulated audio with the 5 foundation models
  KDD_bc_linear_eval.py         train/evaluate probes: AUROC, Se@Sp95, ECE, MAE
patches/                        small changes to OPERA (model loading, Coswara processing)
results/                        all_results.json + one results.json per sensor
environment_eben_sim.yml        conda environment for the EBEN simulation
environment_opera.yml           conda environment for feature extraction and evaluation
docs/                           figures
```

## Running it

This repo builds on the [OPERA](https://github.com/evelyn0414/OPERA) benchmark code.

```bash
# 1. OPERA + BCoughBench changes
git clone https://github.com/evelyn0414/OPERA.git
cd OPERA
git apply ../bcoughbench/patches/models_eval.patch
git apply ../bcoughbench/patches/coswara_processing.patch
mkdir -p wearable_sim/bc_sim && cp ../bcoughbench/scripts/*.py wearable_sim/bc_sim/

# 2. Environments
conda env create -n eben_sim -f ../bcoughbench/environment_eben_sim.yml
conda env create -n opera    -f ../bcoughbench/environment_opera.yml

# 3. Pipeline (run from the OPERA folder; see --help on each script)
export FM_ROOT=..          # folder that holds OPERA and the other model repos (HeAR, M2D)
conda activate eben_sim
python wearable_sim/bc_sim/KDD_apply_bc_simulation.py
conda activate opera
python wearable_sim/bc_sim/KDD_extract_bc_features.py --dataset cidrz --sensor forehead_accelerometer
python wearable_sim/bc_sim/KDD_bc_linear_eval.py
```

The EBEN models are downloaded automatically from Hugging Face ([Cnam-LMSSC](https://huggingface.co/Cnam-LMSSC), `EBEN_reverse_*`).

### Data

No audio, embeddings or labels are included. Get each dataset from its official source under its own license; the OPERA repository lists sources and access terms for CoughVID, Coswara and COVID-19 UK. CIDRZ and COPD-CC are available from their providers on request.

## Citation

```bibtex
@inproceedings{sanap2026bcoughbench,
  title     = {BCoughBench: Benchmarking Respiratory Acoustic Foundation Models Under Body-Coupled Wearable Sensor Conditions},
  author    = {Sanap, Mayur and Desikan, Prasanna and Lobaton, Edgar},
  booktitle = {KDD Workshop on Reliable Scientific Foundation Models (RelSciFM)},
  year      = {2026},
  eprint    = {2606.25116},
  archivePrefix = {arXiv}
}
```

## Acknowledgements

Built on [OPERA](https://github.com/evelyn0414/OPERA) (MIT), with EBEN body-conduction models from Cnam-LMSSC and the HeAR and M2D foundation models. Work done at Centific Global Solutions and North Carolina State University.
