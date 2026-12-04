"""Sanity tests for the parts of the pipeline where a silent bug would
invalidate every result: SNR scaling, lead physics, noise-pool leakage,
input shapes/invariances per model, and the metric implementations.

Run:  python -m pytest -q tests
"""
import numpy as np
import pytest

from ecgfm_robust import corruptions as C
from ecgfm_robust import preprocess as P
from ecgfm_robust import metrics as M
from ecgfm_robust.leads import IDX, INDEPENDENT_8, LEAD_SCENARIOS, apply_lead_scenario, derive_limb_leads

FS = 500
RNG = np.random.default_rng(0)


def einthoven_ecg(seed=1):
    import neurokit2 as nk
    x = nk.ecg_simulate(duration=10, sampling_rate=FS, method="multileads",
                        random_state=seed).values.T.astype(np.float64)
    for name, sig in derive_limb_leads(x[IDX["I"]], x[IDX["II"]]).items():
        x[IDX[name]] = sig
    return x


def fake_noise_bank():
    """Stand-in for NSTDB (360 Hz, 2 channels, 30 min). Real runs use
    NoiseBank.from_nstdb(path); this only exercises the mechanics."""
    n = 360 * 60 * 30
    r = np.random.default_rng(42)
    bw = np.cumsum(r.standard_normal((2, n)), axis=1) * 0.001
    ma = r.standard_normal((2, n)) * 0.05
    em = (r.random((2, n)) < 0.001) * r.standard_normal((2, n)) * 2.0 + 0.01 * r.standard_normal((2, n))
    from scipy.signal import resample_poly
    recs = {k: resample_poly(v, FS, 360, axis=1) for k, v in {"bw": bw, "ma": ma, "em": em}.items()}
    return C.NoiseBank(recs, FS)


X = einthoven_ecg()
BANK = fake_noise_bank()


def assert_einthoven(x, tol=1e-9):
    d = derive_limb_leads(x[IDX["I"]], x[IDX["II"]])
    for name, sig in d.items():
        assert np.max(np.abs(x[IDX[name]] - sig)) < tol, name


@pytest.mark.parametrize("snr", C.SNR_LEVELS_DB)
@pytest.mark.parametrize("kind", ["bw", "ma", "em"])
def test_nstdb_snr_exact_and_physics(kind, snr):
    y = C.add_nstdb_noise(X, BANK, kind, snr, np.random.default_rng(1))
    for name in INDEPENDENT_8:
        i = IDX[name]
        assert abs(C.measured_snr_db(X[i], y[i]) - snr) < 1e-6
    assert_einthoven(y)


@pytest.mark.parametrize("snr", C.SNR_LEVELS_DB)
def test_powerline_and_white(snr):
    for y in (C.add_powerline(X, FS, snr, np.random.default_rng(2)),
              C.add_white_noise(X, snr, np.random.default_rng(3))):
        for name in INDEPENDENT_8:
            assert abs(C.measured_snr_db(X[IDX[name]], y[IDX[name]]) - snr) < 1e-6
        assert_einthoven(y)


def test_noise_pools_disjoint():
    for name, pools in BANK._pools.items():
        (a0, a1), (b0, b1) = pools["train"], pools["test"]
        assert a1 < b0, name
        gap = (b0 - a1) / FS
        assert gap >= 2 * BANK.guard_s - 1e-9


def test_lead_scenarios():
    full, m = apply_lead_scenario(X, LEAD_SCENARIOS["full"])
    assert np.allclose(full, X) and m.sum() == 12
    limb, m = apply_lead_scenario(X, LEAD_SCENARIOS["limb_only"])
    assert m.sum() == 6 and np.allclose(limb[:6], X[:6]) and np.all(limb[6:] == 0)
    single, m = apply_lead_scenario(X, LEAD_SCENARIOS["single_I"])
    assert m.sum() == 1 and np.all(single[1:] == 0)


def test_lowres_keeps_length_and_removes_high_freq():
    from scipy.signal import welch
    x = X + C.add_white_noise(X, 10, np.random.default_rng(5)) - X   # add broadband content
    y = C.lowres(x, FS, 100)
    assert y.shape == x.shape
    f, p_x = welch(x[0] - x[0].mean(), fs=FS, nperseg=1024)
    _, p_y = welch(y[0] - y[0].mean(), fs=FS, nperseg=1024)
    hf = f > 55
    assert p_y[hf].sum() < 0.01 * p_x[hf].sum()      # >99% of power above 55 Hz removed
    lf = (f > 1) & (f < 35)
    assert abs(p_y[lf].sum() / p_x[lf].sum() - 1) < 0.05  # diagnostic band preserved


def test_shapes():
    assert P.prep_ecgfounder(X).shape == (12, 5000)
    assert P.prep_jepa(X).shape == (8, 2500)
    assert P.prep_hubert(X).shape == (2, 6000)
    assert P.prep_ecgfm(X).shape == (2, 12, 2500)


def test_gain_invariance_contrast():
    """Normalising pipelines ignore a global gain error; ECG-JEPA (raw mV) does not."""
    g = C.apply_gain(X, 2.0)
    assert np.allclose(P.prep_ecgfounder(X), P.prep_ecgfounder(g), atol=1e-4)
    assert np.allclose(P.prep_ecgfm(X), P.prep_ecgfm(g), atol=1e-4)
    assert np.allclose(P.prep_hubert(X), P.prep_hubert(g), atol=1e-4)
    assert np.allclose(P.prep_jepa(g), 2.0 * P.prep_jepa(X), atol=1e-4)


def test_ecgfounder_notch_hides_powerline():
    """ECGFounder's own 50 Hz notch removes most mains noise before the model
    sees it, so its powerline robustness is a property of the filter, not of
    the learned representation. The study must report both settings."""
    y = C.add_powerline(X, FS, 0, np.random.default_rng(4))
    with_f = P.prep_ecgfounder(y, use_filter=True) - P.prep_ecgfounder(X, use_filter=True)
    no_f = P.prep_ecgfounder(y, use_filter=False) - P.prep_ecgfounder(X, use_filter=False)
    assert np.std(with_f) < 0.1 * np.std(no_f)


def test_record_level_normalisation_leaks_artifact_into_clean_half():
    """A 100 ms electrode-motion-like transient in the FIRST 5 s also shrinks
    the CLEAN second 5-s crop, because HuBERT-ECG (min-max) and ECG-FM
    (z-score) normalise over the whole 10-s record before cropping."""
    z = X.copy()
    L, n = IDX["II"], int(0.1 * FS)
    z[L, 1000:1000 + n] += 5 * np.ptp(X[L]) * np.sin(np.pi * np.arange(n) / n)
    seg = slice(500, 1000)                       # lead II inside a flattened HuBERT crop
    a, b = P.prep_hubert(X), P.prep_hubert(z)
    assert b[1, seg].std() < 0.5 * a[1, seg].std()
    f, g = P.prep_ecgfm(X), P.prep_ecgfm(z)
    assert g[1, L].std() < 0.75 * f[1, L].std()


def test_metrics():
    r = np.random.default_rng(0)
    p = r.random((20000, 3))
    y = (r.random((20000, 3)) < p).astype(int)            # calibrated by construction
    assert M.macro_ece(y, p) < 0.02
    assert M.macro_ece(y, np.clip(p * 0.3 + 0.7, 0, 1)) > 0.2
    Z = r.standard_normal((500, 32))
    Q, _ = np.linalg.qr(r.standard_normal((32, 32)))
    assert abs(M.linear_cka(Z, Z @ Q) - 1) < 1e-9          # rotation invariant
    assert M.linear_cka(Z, r.standard_normal((500, 32))) < 0.2
    assert M.corruption_error([0.9, 0.8], [0.9, 0.8]) == pytest.approx(1.0)
    assert M.relative_drop(0.9, 0.7) == pytest.approx(0.5)


def test_paired_bootstrap_detects_difference():
    r = np.random.default_rng(1)
    y = (r.random((800, 2)) < 0.3).astype(int)
    good = np.clip(y * 0.6 + r.random((800, 2)) * 0.5, 0, 1)
    bad = r.random((800, 2))
    mean, lo, hi, p = M.paired_bootstrap(y, good, bad, n=300)
    assert lo > 0 and p < 0.01


# ---------------------------------------------------------------- audit fixes
def _eff_snr(prep, clean, noisy):
    a, b = prep(clean).astype(np.float64), prep(noisy).astype(np.float64)
    return 10 * np.log10(np.var(a) / np.var(b - a))


def test_setting_R_equalises_noise_reaching_each_model():
    """Same nominal 6 dB white noise: in Setting P the effective SNR inside the
    pipelines differs by several dB (filters remove different amounts); with
    the shared front-end (Setting R) the spread must shrink."""
    xn = C.add_white_noise(X, 6, np.random.default_rng(1))
    names = ["ecgfounder", "jepa", "hubert", "ecgfm", "baseline"]
    spread = {}
    for setting in ("P", "R"):
        v = [_eff_snr(lambda x, n=n: P.model_input(n, x, setting), X, xn) for n in names]
        spread[setting] = max(v) - min(v)
    assert spread["P"] > 4.0
    assert spread["R"] < 0.5 * spread["P"]


def test_common_frontend_removes_mains_and_drift():
    t = np.arange(X.shape[1]) / FS
    hum = 0.5 * np.sin(2 * np.pi * 50 * t)
    drift = 1.0 * np.sin(2 * np.pi * 0.1 * t)
    y = P.common_frontend(X + hum + drift) - P.common_frontend(X)
    assert np.std(y[:, 500:-500]) < 0.05 * np.std(hum + drift)


def test_cluster_bootstrap_is_wider_when_records_repeat_per_patient():
    r = np.random.default_rng(3)
    n_pat, rep = 150, 4
    yp = (r.random((n_pat, 2)) < 0.3).astype(int)
    y = np.repeat(yp, rep, 0)
    pa = np.clip(np.repeat(yp * 0.4 + r.random((n_pat, 2)) * 0.6, rep, 0), 0, 1)
    pb = np.clip(np.repeat(yp * 0.2 + r.random((n_pat, 2)) * 0.8, rep, 0), 0, 1)
    g = np.repeat(np.arange(n_pat), rep)
    _, lo_i, hi_i, _ = M.paired_bootstrap(y, pa, pb, n=300, seed=0)
    _, lo_c, hi_c, _ = M.paired_bootstrap(y, pa, pb, n=300, seed=0, groups=g)
    assert (hi_c - lo_c) > 1.4 * (hi_i - lo_i)       # ignoring clusters understates uncertainty


def test_youden_threshold_and_operating_point():
    r = np.random.default_rng(4)
    y = (r.random((4000, 2)) < 0.3).astype(int)
    p = np.clip(0.5 * y + 0.5 * r.random((4000, 2)), 0, 1)
    th = M.youden_thresholds(y, p)
    sens, spec = M.sens_spec_at(y, p, th)
    assert 0.4 < th.mean() < 0.6 and sens > 0.9 and spec > 0.9
    shifted = np.clip(p + 0.3, 0, 1)                  # a calibration shift that AUROC cannot see
    assert abs(M.macro_auroc(y, shifted) - M.macro_auroc(y, p)) < 0.02
    assert M.sens_spec_at(y, shifted, th)[1] < spec - 0.3


def test_bootstrap_ci_and_reliability():
    r = np.random.default_rng(6)
    p = r.random((3000, 2))
    y = (r.random((3000, 2)) < p).astype(int)
    est, lo, hi = M.bootstrap_ci(y, p, n=200)
    assert lo < est < hi and hi - lo < 0.05
    conf, acc, cnt = M.reliability_curve(y, p, 10)
    m = cnt > 50
    assert np.nanmax(np.abs(conf[m] - acc[m])) < 0.06     # calibrated by construction
    assert cnt.sum() == y.size


def test_load_checkpoint_accepts_numpy_extras(tmp_path):
    """Regression: torch>=2.6 (weights_only=True) refused the official ECGFounder
    checkpoint because it also pickles a numpy scalar next to the state_dict."""
    import torch
    from ecgfm_robust.encoders import load_checkpoint
    w = torch.randn(3, 2)
    p = tmp_path / "ck.pth"
    torch.save({"state_dict": {"module.w": w}, "best_auc": np.float64(0.91)}, p)
    ck = load_checkpoint(p)
    assert torch.equal(ck["state_dict"]["module.w"], w)
    p2 = tmp_path / "plain.pt"
    torch.save({"w": w}, p2)           # plain tensors still use the safe path
    assert torch.equal(load_checkpoint(p2)["w"], w)


def test_fast_macro_auroc_matches_sklearn_including_ties():
    rng = np.random.default_rng(3)
    y = (rng.random((700, 5)) < [0.4, 0.25, 0.2, 0.2, 0.1]).astype(int)
    p = rng.random((700, 5))
    p[:200] = np.round(p[:200], 1)               # many ties
    assert abs(M.fast_macro_auroc(y, p) - M.macro_auroc(y, p)) < 1e-12
