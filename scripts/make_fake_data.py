"""Build a tiny FAKE PTB-XL + NSTDB folder with the real file formats, so the
whole pipeline can be smoke-tested without downloading anything.
Labels are synthetic (heart-rate based) and carry no clinical meaning.

    python scripts/make_fake_data.py --out fake_data --n 300
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def ecg12(hr, seed):
    import neurokit2 as nk
    x = nk.ecg_simulate(duration=10, sampling_rate=500, heart_rate=hr, method="multileads",
                        random_state=seed).values.T
    I, II = x[0], x[1]
    x[2], x[3], x[4], x[5] = II - I, -(I + II) / 2, I - II / 2, II - I / 2
    return x


def main(out, n, hard=False):
    rng = np.random.default_rng(0)
    root = Path(out) / "ptbxl"
    (root / "records500" / "00000").mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(1, n + 1):
        cls = rng.integers(0, 3)                       # 0 NORM, 1 CD(brady-ish), 2 STTC(tachy-ish)
        if hard:   # overlapping classes so that metrics are not saturated at 1.0
            hr = {0: 70, 1: 60, 2: 84}[int(cls)] + rng.normal(0, 9)
        else:
            hr = {0: 70, 1: 48, 2: 115}[int(cls)] + rng.normal(0, 6)
        x = ecg12(hr, k)
        name = f"{k:05d}_hr"
        wfdb.wrsamp(name, fs=500, units=["mV"] * 12, sig_name=LEADS, p_signal=x.T,
                    fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12,
                    write_dir=str(root / "records500" / "00000"))
        code = {0: "NORM", 1: "IVCD", 2: "NDT"}[int(cls)]
        rows.append({"ecg_id": k, "patient_id": k, "scp_codes": str({code: 100.0}),
                     "strat_fold": int(rng.integers(1, 11)),
                     "filename_hr": f"records500/00000/{name}",
                     "baseline_drift": ", I-AVF" if rng.random() < 0.1 else np.nan,
                     "static_noise": np.nan, "burst_noise": np.nan, "electrodes_problems": np.nan})
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    pd.DataFrame({"diagnostic": [1, 1, 1], "diagnostic_class": ["NORM", "CD", "STTC"]},
                 index=["NORM", "IVCD", "NDT"]).to_csv(root / "scp_statements.csv")

    nst = Path(out) / "nstdb"
    nst.mkdir(parents=True, exist_ok=True)
    m = 360 * 60 * 30
    r = np.random.default_rng(1)
    fake = {"bw": np.cumsum(r.standard_normal((m, 2)), 0) * 0.002,
            "ma": r.standard_normal((m, 2)) * 0.05,
            "em": (r.random((m, 2)) < 0.002) * r.standard_normal((m, 2)) * 1.5 + 0.02 * r.standard_normal((m, 2))}
    for name, sig in fake.items():
        sig = sig - sig.mean(0)
        wfdb.wrsamp(name, fs=360, units=["mV", "mV"], sig_name=["noise1", "noise2"], p_signal=sig,
                    fmt=["16", "16"], adc_gain=[1000.0, 1000.0], baseline=[0, 0], write_dir=str(nst))
    print("fake data written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fake_data")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--hard", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.n, bool(a.hard))
