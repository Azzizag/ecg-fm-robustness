"""Step 0 after downloading: check the data before any experiment.

    python scripts/check_data.py --ptbxl $PTBXL --nstdb $NSTDB

Prints basic dataset statistics and stops with an error if a file does not
match the expected format.
"""
import argparse
from collections import Counter

import numpy as np

from ecgfm_robust import data as D


def main(a):
    meta = D.load_ptbxl_meta(a.ptbxl)
    tr, va, te = D.split(meta)
    print(f"records with >=1 superclass: {len(meta)}  (train {len(tr)}, val {len(va)}, test {len(te)})")
    for name, df in (("train", tr), ("val", va), ("test", te)):
        y = D.labels(df)
        print(f"  {name:5s} positives per class " + ", ".join(f"{c}={int(v)}" for c, v in zip(D.SUPERCLASSES, y.sum(0))))
    base = te[~te.any_quality_flag]
    print(f"test fold 10: {len(te)} records, {int(te.any_quality_flag.sum())} with a quality flag "
          f"-> corruption base {len(base)} ({100 * len(base) / len(te):.1f}%)")
    for c in D.QUALITY_COLS:
        print(f"  {c:20s} flagged in test: {int(te[c + '_flag'].sum())}")
    yb = D.labels(base)
    print("  corruption-base positives: " + ", ".join(f"{c}={int(v)}" for c, v in zip(D.SUPERCLASSES, yb.sum(0))))
    rep = Counter(Counter(te.patient_id).values())
    print(f"test patients: {te.patient_id.nunique()}; records per patient: {dict(sorted(rep.items()))}")
    leak = set(tr.patient_id) & set(te.patient_id)
    print(f"patients shared between train and test: {len(leak)} (must be 0)")
    x = D.load_signal(a.ptbxl, te.iloc[0]["filename_hr"])
    print(f"first test record: shape {x.shape}, amplitude range {x.min():.2f} to {x.max():.2f} mV")
    if a.nstdb:
        import wfdb
        for n in ("bw", "ma", "em"):
            h = wfdb.rdheader(f"{a.nstdb}/{n}")
            print(f"NSTDB {n}: fs={h.fs} Hz, channels={h.n_sig}, samples={h.sig_len} ({h.sig_len / h.fs / 60:.1f} min)")
    assert not leak, "patient leakage between folds"
    assert x.shape == (12, 5000)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--nstdb")
    main(ap.parse_args())
