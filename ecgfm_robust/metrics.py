"""Metrics: discrimination, calibration, robustness, representation drift."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def macro_auroc(y, p):
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def fast_macro_auroc(y, p):
    """Same value as macro_auroc (Mann-Whitney U with average ranks for ties, which is
    exactly sklearn's ROC AUC), vectorised over classes. Much faster; used inside
    the bootstrap loops, where macro_auroc dominated the run time."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    r = rankdata(np.asarray(p, dtype=np.float64), axis=0)       # average ranks for ties
    n1 = y.sum(0).astype(np.float64)
    n0 = y.shape[0] - n1
    u = (r * y).sum(0) - n1 * (n1 + 1) / 2
    return float(np.mean(u / (n1 * n0)))


def per_class_auroc(y, p):
    return [float(roc_auc_score(y[:, k], p[:, k])) for k in range(y.shape[1])]


def youden_thresholds(y, p):
    """Per-class threshold maximising sensitivity + specificity - 1.
    Fit on CLEAN validation predictions, then frozen for every test condition:
    this measures how the operating point a clinician would actually use
    behaves under corruption (AUROC alone cannot show that)."""
    from sklearn.metrics import roc_curve
    th = []
    for k in range(y.shape[1]):
        fpr, tpr, t = roc_curve(y[:, k], p[:, k])
        th.append(float(t[np.argmax(tpr - fpr)]))
    return np.array(th)


def sens_spec_at(y, p, th):
    pred = p >= th[None, :]
    sens = [(pred[:, k] & (y[:, k] == 1)).sum() / max((y[:, k] == 1).sum(), 1) for k in range(y.shape[1])]
    spec = [(~pred[:, k] & (y[:, k] == 0)).sum() / max((y[:, k] == 0).sum(), 1) for k in range(y.shape[1])]
    return float(np.mean(sens)), float(np.mean(spec))


def macro_auprc(y, p):
    return float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def ece_binary(y, p, n_bins=15):
    """Expected calibration error for one binary label, equal-width bins."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def macro_ece(y, p, n_bins=15):
    return float(np.mean([ece_binary(y[:, k], p[:, k], n_bins) for k in range(y.shape[1])]))


def macro_brier(y, p):
    return float(np.mean((p - y) ** 2))


def corruption_error(auroc_model_by_sev, auroc_ref_by_sev):
    """ImageNet-C style CE for one corruption family, using 1-AUROC as error,
    normalised by a reference model (the from-scratch baseline).
    CE = sum_s (1 - AUROC_model[s]) / sum_s (1 - AUROC_ref[s])"""
    a = np.asarray(auroc_model_by_sev)
    r = np.asarray(auroc_ref_by_sev)
    den = (1 - r).sum()
    if den < 1e-9:          # reference is perfect at every severity: CE undefined
        return float("nan")
    return float((1 - a).sum() / den)


def relative_drop(auroc_clean, auroc_corrupt):
    """Fraction of above-chance performance lost: (clean - corrupt)/(clean - 0.5)."""
    return float((auroc_clean - auroc_corrupt) / (auroc_clean - 0.5))


def linear_cka(X, Y):
    """Linear CKA between two (n, d) embedding matrices (Kornblith et al., 2019)."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")))


def mean_shift(X, Y):
    """Norm of the shift of the embedding centroid, relative to the clean spread.
    Linear CKA centres each matrix, so it is blind to a shift that moves every
    embedding the same way so it is reported
    together with the paired cosine."""
    return float(np.linalg.norm(Y.mean(0) - X.mean(0)) / (np.sqrt(np.trace(np.cov(X.T))) + 1e-12))


def mean_cosine(X, Y):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return float(np.mean(np.sum(Xn * Yn, axis=1)))


def paired_bootstrap(y, p_a, p_b, metric=fast_macro_auroc, n=1000, seed=0, groups=None):
    """CI of metric(p_a) - metric(p_b) on the SAME resampled records.
    groups: patient id per record. PTB-XL has more records than patients, so
    records of one patient are correlated; resampling patients (cluster
    bootstrap) gives honest, slightly wider intervals. Use it.
    Resamples that lose all positives (or negatives) of a class are redrawn."""
    rng = np.random.default_rng(seed)
    N = len(y)
    if groups is not None:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    diffs = []
    while len(diffs) < n:
        if groups is None:
            i = rng.integers(0, N, N)
        else:
            pick = rng.integers(0, len(members), len(members))
            i = np.concatenate([members[g] for g in pick])
        if (y[i].sum(0) == 0).any() or (y[i].sum(0) == len(i)).any():
            continue
        diffs.append(metric(y[i], p_a[i]) - metric(y[i], p_b[i]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two_sided = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(diffs.mean()), float(lo), float(hi), float(min(p_two_sided, 1.0))


def bootstrap_ci(y, p, metric=fast_macro_auroc, n=1000, seed=0, groups=None, alpha=0.05):
    """Point estimate on the full set + percentile CI from a (patient-clustered)
    bootstrap. Used for the error bands in the paper figures."""
    rng = np.random.default_rng(seed)
    N = len(y)
    if groups is not None:
        uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    vals = []
    while len(vals) < n:
        if groups is None:
            i = rng.integers(0, N, N)
        else:
            i = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        if (y[i].sum(0) == 0).any() or (y[i].sum(0) == len(i)).any():
            continue
        vals.append(metric(y[i], p[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y, p)), float(lo), float(hi)


def reliability_curve(y, p, n_bins=15):
    """Pooled over classes: per bin (mean predicted, observed frequency, count)."""
    y, p = np.ravel(y), np.ravel(p)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        conf.append(p[m].mean() if m.any() else np.nan)
        acc.append(y[m].mean() if m.any() else np.nan)
        cnt.append(int(m.sum()))
    return np.array(conf), np.array(acc), np.array(cnt)
