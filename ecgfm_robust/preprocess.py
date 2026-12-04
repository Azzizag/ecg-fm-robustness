"""Model-specific input pipelines, replicated from each official repository.

Input to every function: x12 of shape (12, 5000), PTB-XL lead order
(I, II, III, aVR, aVL, aVF, V1..V6), 500 Hz, millivolts, already corrupted
if this is a corrupted test condition.

Sources checked (October 2026):
  ECGFounder  github.com/PKUDigitalHealth/ECGFounder  dataset.py, util.py
  ECG-JEPA    github.com/sehunfromdaegu/ECG_JEPA      ecg_data.py, models.py
  HuBERT-ECG  github.com/Edoar-do/HuBERT-ECG          hubert_ecg/utils.py, dataset.py
  ECG-FM      github.com/Jwoo5/fairseq-signals        scripts/preprocess/ecg/preprocess.py

Notes on the official code:
  * ECGFounder dataset.py computes a resampled signal and then overwrites it
    with z_score_normalization(data); ptbxl_eval.py applies no bandpass at
    all, while the README says to follow dataset.py "strictly, including
    filtering". We follow dataset.py: filter_bandpass then z-score.
  * ECGFounder's z-score is computed over the whole (12, T) array, not per
    lead. Kept as-is to match the checkpoint.
  * ECG-JEPA's linear_eval uses PTB-XL fold 10 as its only held-out set. Here,
    hyper-parameters are selected on fold 9 instead.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, medfilt, resample, decimate

from .leads import JEPA_8_IDX

FS = 500


# ------------------------------------------------------- shared front-end
def common_frontend(x, fs=FS):
    """Setting R ("representation"): one identical filter for every model,
    applied before each model's own resampling/normalisation, with the
    models' own filters switched off. Then the noise that reaches each
    encoder is the same and differences reflect the learned representation.
    50 Hz notch (Q=30) + 4th-order Butterworth band-pass 0.5-40 Hz, zero-phase."""
    b, a = iirnotch(50, 30, fs)
    y = filtfilt(b, a, x, axis=1)
    b, a = butter(N=4, Wn=[0.5, 40], btype="bandpass", fs=fs)
    return filtfilt(b, a, y, axis=1)


# --------------------------------------------------------------- ECGFounder
def ecgfounder_filter(x, fs=FS):
    b, a = iirnotch(50, 30, fs)
    y = filtfilt(b, a, x, axis=1)
    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=fs)
    y = filtfilt(b, a, y, axis=1)
    k = int(0.4 * fs) + 1
    k += (k % 2 == 0)
    baseline = np.stack([medfilt(c, kernel_size=k) for c in y])
    return y - baseline


def prep_ecgfounder(x12, use_filter=True):
    """-> (12, 5000) float32. 10 s at 500 Hz, global z-score."""
    y = ecgfounder_filter(x12) if use_filter else x12
    y = (y - y.mean()) / (y.std() + 1e-8)
    return y.astype(np.float32)


# ----------------------------------------------------------------- ECG-JEPA
def prep_jepa(x12):
    """-> (8, 2500) float32. Leads I, II, V1..V6, 250 Hz via FFT resample,
    raw millivolts (no normalisation, no filter), exactly as ecg_data.waves_ptbxl."""
    y = resample(x12, 2500, axis=1)
    return y[JEPA_8_IDX].astype(np.float32)


# --------------------------------------------------------------- HuBERT-ECG
def _hubert_fir(x, fs=FS, band=(0.05, 47)):
    try:
        from biosppy.signals.tools import filter_signal  # same call as the repo
        y, _, _ = filter_signal(signal=x, ftype="FIR", band="bandpass",
                                order=int(0.3 * fs), frequency=list(band),
                                sampling_rate=fs)
        return y
    except ImportError as e:  # do not silently fall back: results would differ
        raise ImportError("pip install biosppy peakutils  (HuBERT-ECG uses biosppy's FIR)") from e


def _minmax_per_lead(x, eps=1e-8):
    mn = x.min(axis=1, keepdims=True)
    mx = x.max(axis=1, keepdims=True)
    return 2 * (x - mn) / (mx - mn + eps) - 1


def prep_hubert(x12, use_filter=True):
    """-> (2, 6000) float32: two 5-s crops, each flattened 12x2500 then
    decimated by 5 (100 Hz), as in hubert_ecg.dataset. Average the two
    embeddings downstream to cover the full 10 s record.
    Note: min-max scaling is computed on the full 10 s record before
    cropping; a single large artifact spike compresses the whole lead."""
    y = _hubert_fir(x12) if use_filter else x12
    y = _minmax_per_lead(y)
    crops = []
    for start in (0, 2500):
        seg = y[:, start:start + 2500].reshape(-1)   # lead-major flatten
        crops.append(decimate(seg, 5))
    return np.stack(crops).astype(np.float32)


# ------------------------------------------------------------------- ECG-FM
def prep_ecgfm(x12):
    """-> (2, 12, 2500) float32: per-lead z-score at 500 Hz, two 5-s segments.
    (ECG-FM itself must be run through fairseq-signals.)"""
    y = x12 - x12.mean(axis=1, keepdims=True)
    sd = y.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0                       # 'zero' constant-lead strategy
    y = y / sd
    return np.stack([y[:, :2500], y[:, 2500:5000]]).astype(np.float32)


# ------------------------------------------------------- supervised baseline
def prep_baseline(x12):
    """Baseline CNN trained from scratch on PTB-XL: per-lead z-score with the
    TRAIN-SET mean/std is the PTB-XL benchmark convention; here a per-record
    version is used so the function is stateless."""
    y = x12 - x12.mean(axis=1, keepdims=True)
    return (y / (y.std(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


PIPELINES = {
    "ecgfounder": prep_ecgfounder,
    "jepa": prep_jepa,
    "hubert": prep_hubert,
    "ecgfm": prep_ecgfm,
    "baseline": prep_baseline,
}


def model_input(name, x12, setting="P"):
    """Setting P = official pipeline (deployment view).
    Setting R = shared front-end, model filters off (representation view)."""
    if setting == "P":
        return PIPELINES[name](x12)
    if setting != "R":
        raise ValueError(setting)
    y = common_frontend(x12)
    if name == "ecgfounder":
        return prep_ecgfounder(y, use_filter=False)
    if name == "hubert":
        return prep_hubert(y, use_filter=False)
    return PIPELINES[name](y)
