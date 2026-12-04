"""Linear probe on frozen embeddings, plus temperature scaling."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from .metrics import macro_auroc

# The grid starts at 1e-5 because a narrower grid [1e-3, 10] selected its lower
# edge for the ECGFounder embeddings.
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def fit_probe(Z_tr, y_tr, Z_va, y_va, C_grid=C_GRID, seed=0):
    """Select C on the validation fold (PTB-XL fold 9). Never on fold 10."""
    scaler = StandardScaler().fit(Z_tr)
    Ztr, Zva = scaler.transform(Z_tr), scaler.transform(Z_va)
    best, grid = None, {}
    for C in C_grid:
        clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000, random_state=seed))
        clf.fit(Ztr, y_tr)
        auc = macro_auroc(y_va, clf.predict_proba(Zva))
        grid[C] = float(auc)
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    if best[1] in (min(C_grid), max(C_grid)):
        print(f"[probe] WARNING: selected C={best[1]} is at the edge of the grid {list(C_grid)}; "
              f"widen the grid before trusting this result")
    return {"scaler": scaler, "clf": best[2], "C": best[1], "val_auroc": best[0], "grid": grid}


def predict_logits(probe, Z):
    Zs = probe["scaler"].transform(Z)
    return np.stack([e.decision_function(Zs) for e in probe["clf"].estimators_], axis=1)


def fit_temperature(logits_va, y_va):
    """One shared temperature, fitted on CLEAN validation data only.
    The study question is whether this calibration survives corruption."""
    def nll(t):
        p = 1 / (1 + np.exp(-logits_va / t))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(y_va * np.log(p) + (1 - y_va) * np.log(1 - p))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def sigmoid(z, T=1.0):
    return expit(np.asarray(z, dtype=np.float64) / T)   # numerically stable, no overflow warning
