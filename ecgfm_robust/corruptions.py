"""Acquisition-time corruptions for 12-lead ECG.

Design rules:
1. Corruptions are applied to the raw signal in millivolts at the native
   sampling rate (500 Hz for PTB-XL), BEFORE any model-specific
   preprocessing. A real artifact happens at the electrode, not after the
   model's filter.
2. Noise is added to the 8 independent leads (I, II, V1..V6) and the four
   derived limb leads are recomputed, so Einthoven's law still holds.
3. SNR is defined per lead on mean-removed power:
       SNR_dB = 10 * log10( var(x_lead) / var(noise_lead) )
   This is NOT the same definition used by PhysioNet's `nst` program
   (which is based on QRS amplitude), so numbers are not directly
   comparable with NSTDB records 118e*/119e*.
4. NSTDB noise records are split in time into disjoint pools: the train
   pool may be used for augmentation during fine-tuning, the test pool is
   used only to build corrupted test sets. This prevents the model from
   being evaluated on the very noise samples it was trained on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import resample_poly

from .leads import IDX, INDEPENDENT_8, derive_limb_leads

SNR_LEVELS_DB = [24, 18, 12, 6, 0]          # severity 1..5
LOWRES_LEVELS_HZ = [250, 200, 150, 125, 100]  # severity 1..5
GAIN_LEVELS = [0.5, 2.0]


def _recompute_derived(x12: np.ndarray) -> np.ndarray:
    out = x12.copy()
    for name, sig in derive_limb_leads(x12[IDX["I"]], x12[IDX["II"]]).items():
        out[IDX[name]] = sig
    return out


def scale_noise_to_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale a 1-D noise segment so that var(clean)/var(scaled) = 10^(snr/10)."""
    p_signal = np.var(clean)
    noise = noise - noise.mean()
    p_noise = np.var(noise)
    if p_signal < 1e-12 or p_noise < 1e-12:
        return np.zeros_like(clean)
    k = np.sqrt(p_signal / (p_noise * 10.0 ** (snr_db / 10.0)))
    return k * noise


@dataclass
class NoiseBank:
    """Holds NSTDB noise records resampled to the target rate.

    records: dict name -> array (2, N) at `fs`. Use `from_nstdb` to load.
    """
    records: dict
    fs: int
    train_frac: float = 0.6
    guard_s: float = 10.0
    _pools: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        guard = int(self.guard_s * self.fs)
        for name, rec in self.records.items():
            n = rec.shape[1]
            cut = int(n * self.train_frac)
            self._pools[name] = {
                "train": (0, cut - guard),
                "test": (cut + guard, n),
            }

    @classmethod
    def from_nstdb(cls, nstdb_dir: str, fs: int = 500, **kw) -> "NoiseBank":
        import wfdb  # local import so the module works without wfdb for tests
        recs = {}
        for name in ("bw", "ma", "em"):
            sig, fields = wfdb.rdsamp(f"{nstdb_dir}/{name}")
            fs_in = int(fields["fs"])           # 360 Hz for NSTDB; read, don't assume
            sig = sig.T.astype(np.float64)      # (2, N)
            recs[name] = resample_poly(sig, fs, fs_in, axis=1)
        return cls(recs, fs, **kw)

    def sample(self, name: str, length: int, pool: str, rng: np.random.Generator) -> np.ndarray:
        """Return a (2, length) noise segment from the requested pool."""
        lo, hi = self._pools[name][pool]
        if hi - lo <= length:
            raise ValueError(f"pool '{pool}' of '{name}' too short for {length} samples")
        start = rng.integers(lo, hi - length)
        return self.records[name][:, start:start + length]


def add_nstdb_noise(x12, bank: NoiseBank, kind: str, snr_db: float, rng,
                    pool: str = "test", lead_mode: str = "independent"):
    """Add NSTDB noise ('bw' | 'ma' | 'em') to the 8 independent leads.

    lead_mode:
      'independent': each lead gets its own random segment and channel.
      'shared': one segment for all leads (channel 0 to limb, 1 to chest),
                mimicking a common artifact source.
    """
    T = x12.shape[1]
    out = x12.copy()
    if lead_mode == "shared":
        seg = bank.sample(kind, T, pool, rng)
    for name in INDEPENDENT_8:
        i = IDX[name]
        if lead_mode == "independent":
            seg = bank.sample(kind, T, pool, rng)
            ch = rng.integers(0, 2)
        else:
            ch = 0 if name in ("I", "II") else 1
        out[i] = x12[i] + scale_noise_to_snr(x12[i], seg[ch], snr_db)
    return _recompute_derived(out)


def add_powerline(x12, fs, snr_db, rng, mains_hz=50.0, harmonic_ratio=0.0):
    """Sinusoidal mains interference with one shared random phase."""
    T = x12.shape[1]
    t = np.arange(T) / fs
    phase = rng.uniform(0, 2 * np.pi)
    base = np.sin(2 * np.pi * mains_hz * t + phase)
    if harmonic_ratio > 0 and 2 * mains_hz < fs / 2:
        base = base + harmonic_ratio * np.sin(2 * np.pi * 2 * mains_hz * t + phase)
    out = x12.copy()
    for name in INDEPENDENT_8:
        i = IDX[name]
        out[i] = x12[i] + scale_noise_to_snr(x12[i], base, snr_db)
    return _recompute_derived(out)


def add_white_noise(x12, snr_db, rng):
    out = x12.copy()
    for name in INDEPENDENT_8:
        i = IDX[name]
        out[i] = x12[i] + scale_noise_to_snr(x12[i], rng.standard_normal(x12.shape[1]), snr_db)
    return _recompute_derived(out)


def apply_gain(x12, gain):
    """Amplitude calibration error. Models that z-score are invariant to this;
    models fed raw millivolts (ECG-JEPA) are not."""
    return x12 * gain


def lowres(x12, fs, fs_low, pad_s=1.0):
    """Simulate a low-bandwidth device: anti-aliased decimation then upsampling.
    Reflect-padding avoids polyphase edge transients; without it the first
    samples carried most of the change and filters downstream amplified it."""
    from math import gcd
    g = gcd(int(fs), int(fs_low))
    pad = int(pad_s * fs)
    xp = np.pad(x12, ((0, 0), (pad, pad)), mode="reflect")
    down = resample_poly(xp, fs_low // g, fs // g, axis=1)
    up = resample_poly(down, fs // g, fs_low // g, axis=1)
    return up[:, pad: pad + x12.shape[1]]


def measured_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    noise = noisy - clean
    return 10 * np.log10(np.var(clean) / np.var(noise))
