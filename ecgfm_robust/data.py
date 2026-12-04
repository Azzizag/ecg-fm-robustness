"""PTB-XL v1.0.3 loading: superdiagnostic labels, official folds, quality flags."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from .leads import LEADS_12

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
QUALITY_COLS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = list(range(1, 9)), 9, 10   # official recommendation


def load_ptbxl_meta(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]

    def to_super(codes: dict):
        # PTB-XL benchmark convention: any diagnostic code counts, whatever its
        # likelihood value. Kept for comparability with the benchmark.
        return sorted({scp.loc[c, "diagnostic_class"] for c in codes if c in scp.index})

    df["superdiagnostic"] = df["scp_codes"].apply(to_super)
    df = df[df["superdiagnostic"].map(len) > 0].copy()
    for k in SUPERCLASSES:
        df[k] = df["superdiagnostic"].apply(lambda s, k=k: int(k in s))
    for c in QUALITY_COLS:
        if c in df.columns:
            df[c + "_flag"] = df[c].notna() & (df[c].astype(str).str.strip() != "")
    df["any_quality_flag"] = df[[c + "_flag" for c in QUALITY_COLS if c + "_flag" in df]].any(axis=1)
    return df


def split(df: pd.DataFrame):
    return (df[df.strat_fold.isin(TRAIN_FOLDS)],
            df[df.strat_fold == VAL_FOLD],
            df[df.strat_fold == TEST_FOLD])


def labels(df: pd.DataFrame) -> np.ndarray:
    return df[SUPERCLASSES].values.astype(int)


def load_signal(root: str | Path, filename_hr: str) -> np.ndarray:
    """-> (12, 5000) float64 in mV, PTB-XL lead order."""
    import wfdb
    sig, fields = wfdb.rdsamp(str(Path(root) / filename_hr))
    assert int(fields["fs"]) == 500, fields["fs"]
    names = [n.upper() for n in fields["sig_name"]]
    assert names == [n.upper() for n in LEADS_12], f"unexpected lead order {names}"
    return np.nan_to_num(sig.T.astype(np.float64))
