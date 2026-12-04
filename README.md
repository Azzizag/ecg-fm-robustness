# Robustness and Calibration of ECG Foundation Models under Acquisition Artifacts

Code and summary results for the paper

> A. A. Ghofur, B. Erfianto, A. L. Prasasti, and A. Rizal, "Robustness and Calibration of ECG Foundation Models under Acquisition Artifacts," accepted at the 6th International Conference on Intelligent Cybernetics Technology & Applications (ICICyTA 2026).

This work is also the final project (Tugas Akhir) of Azziz Abdul Ghofur, S1 Informatika, Telkom University.

## Overview

Three public ECG foundation models (ECGFounder, ECG-JEPA, HuBERT-ECG) are used as frozen encoders with a linear probe and compared with a ResNet1D trained from scratch on the PTB-XL superdiagnostic task. Test records are corrupted with baseline wander, muscle artifact and electrode motion from the MIT-BIH Noise Stress Test Database and with white noise at 24 to 0 dB SNR. Each model is evaluated with its original preprocessing (setting P) and with a common filter front-end (setting R). ECGFounder is then fine-tuned with four schemes (plain, augmentation, two-view, CCFT), with electrode motion left out of training.

## Repository layout

| Path | Content |
|---|---|
| `ecgfm_robust/data.py` | PTB-XL loading, superdiagnostic labels, folds, quality flags |
| `ecgfm_robust/leads.py` | Lead order, derived limb leads, missing-lead scenarios |
| `ecgfm_robust/corruptions.py` | NSTDB noise, white noise, powerline, gain and low-resolution corruptions |
| `ecgfm_robust/preprocess.py` | Input pipeline of each model (setting P) and the common front-end (setting R) |
| `ecgfm_robust/encoders.py` | Adapters for ECGFounder, ECG-JEPA and HuBERT-ECG |
| `ecgfm_robust/probe.py` | Linear probe and temperature scaling |
| `ecgfm_robust/finetune.py` | ResNet1D baseline and the fine-tuning schemes |
| `ecgfm_robust/metrics.py` | AUROC, ECE, corruption error, patient-level bootstrap |
| `scripts/run_benchmark.py` | Stage 1: frozen encoders on clean and corrupted test sets |
| `scripts/train_ccft.py`, `scripts/eval_finetuned.py` | Stage 2: training and evaluation of the fine-tuned models |
| `scripts/analyze.py` | mCE, bootstrap comparisons with Holm correction |
| `scripts/make_figures.py` | Figures and tables |
| `scripts/run_all.sh` | Runs all phases in order |
| `tests/test_core.py` | Unit tests for SNR scaling, lead relations, noise splits and metrics |
| `results/summary/` | Summary tables produced by `analyze.py` |
| `figures/` | Figures used in the paper and the main results table |

Figures in the paper: Fig. 1 = `fig04p_auroc_vs_snr_P`, Fig. 2 = `fig06p_calibration_P`, Fig. 3 = `fig03_effective_snr`, Fig. 4 = `fig12_stage2_ccft`.

## Setup

Tested on Ubuntu (WSL2) with Python 3.10 and an NVIDIA GPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD
python -m pytest -q tests
```

For RTX 50-series GPUs, install `torch` and `torchvision` from the CUDA 12.8 index before `requirements.txt`:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`

## Data

PTB-XL v1.0.3 and the MIT-BIH Noise Stress Test Database are available on PhysioNet.

```bash
mkdir -p ~/data && cd ~/data
pip install awscli
aws s3 sync --no-sign-request s3://physionet-open/ptb-xl/1.0.3/ ptb-xl --exclude "records100/*"
wget -r -N -c -np https://physionet.org/files/nstdb/1.0.0/
export PTBXL=~/data/ptb-xl
export NSTDB=~/data/physionet.org/files/nstdb/1.0.0
```

Check the data before running the experiments:

```bash
python scripts/check_data.py --ptbxl $PTBXL --nstdb $NSTDB
```

## Pretrained models

```bash
git clone https://github.com/PKUDigitalHealth/ECGFounder.git
git clone https://github.com/sehunfromdaegu/ECG_JEPA.git
git clone https://github.com/Edoar-do/HuBERT-ECG.git && pip install -e HuBERT-ECG
pip install huggingface_hub gdown
huggingface-cli download PKUDigitalHealth/ECGFounder 12_lead_ECGFounder.pth --local-dir ECGFounder/checkpoint
mkdir -p ECG_JEPA/weights && gdown 1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l -O ECG_JEPA/weights/multiblock_epoch100.pth
```

HuBERT-ECG (`Edoardo-BS/hubert-ecg-base`) is loaded from Hugging Face at run time. Licenses: ECGFounder and ECG-JEPA are MIT, HuBERT-ECG is CC BY-NC 4.0.

The HuBERT-ECG layer was selected on the validation fold (fold 9):

```bash
python scripts/probe_layers.py --ptbxl $PTBXL --hf Edoardo-BS/hubert-ecg-base --setting P --out results/layers_hubert_P
```

## Running the experiments

```bash
bash scripts/run_all.sh all
```

The phases can also be run one by one (`1` stage 1, `2` baseline, `3` stage 2, `5` analysis and figures). Phase `4` is an optional lambda sensitivity run that is not reported in the paper. Finished steps are skipped when the script is started again.

Main settings:

- Folds 1 to 8 for training, fold 9 for validation, fold 10 for testing. Fold 10 is not used for any model or hyper-parameter choice.
- Synthetic corruptions on the 1,645 test records without quality annotations. The 513 annotated records are used for natural noise.
- Noise added in millivolts before model-specific preprocessing, scaled per lead to 24, 18, 12, 6 and 0 dB. Each NSTDB recording is split into a training segment (60%) and a test segment (40%).
- One temperature fitted on clean fold-9 predictions and kept fixed for all test conditions.
- Corruption error relative to the mean of three ResNet1D seeds; ECE with 15 equal-width bins; paired bootstrap over patients (1,000 replicates) with Holm correction.

## Results

`figures/table_main.csv` contains the clean macro AUROC, mCE, relative drop and mean ECE of the frozen encoders and the baseline. `results/summary/` contains the per-condition metrics (`all_conditions.csv`), mCE (`mce.csv`), bootstrap comparisons (`bootstrap_vs_ref.csv`), missing-lead results (`lead_loss.csv`), powerline, gain and low-resolution conditions (`pipeline_checks.csv`) and the natural-noise analysis (`natural_ci.json`, `natural_vs_synthetic.json`).
