"""Layer-wise linear probe for HuBERT-ECG, using ONLY train (folds 1-8) and
validation (fold 9). Fold 10 is never loaded, so choosing a layer here does
not touch the test set.

Why: the HuBERT-ECG paper only reports fine-tuning, so there is no official
frozen embedding. For HuBERT-style models the last layer is not guaranteed to
be the most linearly separable one. Pick the layer with the best fold-9 AUROC,
then pass it to run_benchmark.py with --hubert_layer.

    python scripts/probe_layers.py --ptbxl $PTBXL --hf Edoardo-BS/hubert-ecg-base --setting P --out results/layers_hubert_P
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ecgfm_robust import data as D
from ecgfm_robust import encoders as E
from ecgfm_robust import probe as PR


def extract(enc, root, df, bs=32):
    out = []
    ids = df.index.tolist()
    for i in range(0, len(ids), bs):
        xs = [D.load_signal(root, df.loc[e, "filename_hr"]).astype(np.float64) for e in ids[i:i + bs]]
        out.append(enc.all_layers(xs))
    return np.concatenate(out, axis=1)          # (L, N, 768)


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = D.load_ptbxl_meta(a.ptbxl)
    tr, va, _ = D.split(meta)                    # test fold deliberately unused
    if a.limit:
        tr, va = tr.head(a.limit), va.head(a.limit // 4)
    ytr, yva = D.labels(tr), D.labels(va)
    keep = (ytr.sum(0) > 0) & (yva.sum(0) > 0)
    ytr, yva = ytr[:, keep], yva[:, keep]
    enc = E.HuBERTEncoder(a.hf or None, device=a.device, setting=a.setting)
    Htr, Hva = extract(enc, a.ptbxl, tr), extract(enc, a.ptbxl, va)
    res = {}
    for L in range(Htr.shape[0]):
        p = PR.fit_probe(Htr[L], ytr, Hva[L], yva, seed=a.seed)
        res[L] = {"val_auroc": float(p["val_auroc"]), "C": p["C"]}
        print(f"layer {L:2d}: val AUROC {p['val_auroc']:.4f} (C={p['C']})")
    best = max(res, key=lambda k: res[k]["val_auroc"])
    last = max(res)
    summary = {"setting": a.setting, "per_layer": res, "best_layer": best,
               "best_val_auroc": res[best]["val_auroc"], "last_layer": last,
               "last_val_auroc": res[last]["val_auroc"],
               "note": "selected on fold 9 only; fold 10 not loaded"}
    json.dump(summary, open(out / "layers.json", "w"), indent=2)
    print(f"best layer {best} (val {res[best]['val_auroc']:.4f}) vs last layer {last} "
          f"(val {res[last]['val_auroc']:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--hf", default="Edoardo-BS/hubert-ecg-base")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--setting", default="P", choices=["P", "R"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/layers_hubert")
    main(ap.parse_args())
