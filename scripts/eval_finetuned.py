"""Evaluate a Stage-2 checkpoint (train_ccft.py) on clean + all corrupted test sets.
Also used for the from-scratch baseline, which is the mCE reference.

    python scripts/eval_finetuned.py --ptbxl PATH --nstdb PATH --backbone baseline \
        --ckpt runs/baseline_clean_s0/best.pt --name baseline --out results/baseline
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from run_benchmark import CORE_FAMILIES, PIPELINE_CHECKS, conditions, corrupt, eff_snr_db, record_rng  # noqa: E402

from ecgfm_robust import corruptions as C
from ecgfm_robust import data as D
from ecgfm_robust import finetune as FT
from ecgfm_robust import metrics as M
from ecgfm_robust import probe as PR


def predict(model, bb, root, df, cond, bank, seed, bs, dev):
    """Returns LOGITS (not probabilities) so that temperature scaling can be applied."""
    P, Z = [], []
    ids = df.index.tolist()
    for i in range(0, len(ids), bs):
        xs = [bb.prep(corrupt(D.load_signal(root, df.loc[e, "filename_hr"]), cond, bank,
                              record_rng(e, cond, seed))) for e in ids[i:i + bs]]
        with torch.no_grad():
            logit, z = model(torch.from_numpy(np.stack(xs)).to(dev))
        P.append(logit.float().cpu().numpy())
        Z.append(z.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(Z)


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
    meta = D.load_ptbxl_meta(a.ptbxl)
    tr, va, te_full = D.split(meta)
    if a.limit:   # must mirror run_benchmark.py so that test sets match for the bootstrap
        tr, va, te_full = tr.head(a.limit), va.head(a.limit // 4), te_full.head(a.limit // 4)
    te = te_full[~te_full["any_quality_flag"]] if a.exclude_flagged else te_full
    keep = (D.labels(tr).sum(0) > 0) & (D.labels(va).sum(0) > 0) & (D.labels(te).sum(0) > 0)
    yva, yte = D.labels(va)[:, keep], D.labels(te)[:, keep]
    classes = [c for c, k in zip(D.SUPERCLASSES, keep) if k]
    bb = FT.Backbone(a.backbone, a.repo, None, setting=a.setting)
    model = FT.Classifier(bb, int(keep.sum()))
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.to(dev).eval()
    bank = C.NoiseBank.from_nstdb(a.nstdb)

    clean = ("clean", 0, None)
    lva, _ = predict(model, bb, a.ptbxl, va, clean, bank, a.seed, a.bs, dev)
    T = PR.fit_temperature(lva, yva)          # same recipe as stage 1: clean fold 9 only
    thr = M.youden_thresholds(yva, PR.sigmoid(lva))
    print(f"[{a.name}] T={T:.3f}")
    diag_ids = te.index[: min(64, len(te))]
    diag_clean = [D.load_signal(a.ptbxl, te.loc[e, "filename_hr"]) for e in diag_ids]
    rows, Zc = [], None
    for cond in conditions():
        logit, z = predict(model, bb, a.ptbxl, te, cond, bank, a.seed, a.bs, dev)
        p, p_cal = PR.sigmoid(logit), PR.sigmoid(logit, T)
        diag_corr = [corrupt(x, cond, bank, record_rng(e, cond, a.seed)) for e, x in zip(diag_ids, diag_clean)]
        Zc = z if cond[0] == "clean" else Zc
        sens, spec = M.sens_spec_at(yte, p, thr)
        group = ("core" if cond[0] in CORE_FAMILIES else "pipeline_check" if cond[0] in PIPELINE_CHECKS
                 else "lead_loss" if cond[0].startswith("leads:") else "clean")
        row = {"encoder": a.name, "setting": a.setting, "corruption": cond[0], "group": group,
               "severity": cond[1], "param": cond[2],
               "snr_eff_db": eff_snr_db(bb, diag_clean, diag_corr) if cond[0] != "clean" else None,
               "macro_auroc": M.macro_auroc(yte, p), "macro_auprc": M.macro_auprc(yte, p),
               "sens_at_val_thr": sens, "spec_at_val_thr": spec,
               "ece_raw": M.macro_ece(yte, p), "ece_tempscaled": M.macro_ece(yte, p_cal),
               "ece_tempscaled_10bins": M.macro_ece(yte, p_cal, 10), "ece_tempscaled_20bins": M.macro_ece(yte, p_cal, 20),
               "brier": M.macro_brier(yte, p_cal),
               "cos_vs_clean": M.mean_cosine(Zc, z), "centroid_shift": M.mean_shift(Zc, z),
               "cka_vs_clean": M.linear_cka(Zc, z)}
        for c, v in zip(classes, M.per_class_auroc(yte, p)):
            row[f"auroc_{c}"] = v
        rows.append(row)
        np.save(out / f"pred_{cond[0]}_{cond[1]}_{cond[2]}.npy", p)
        print(cond[0], cond[1], round(row["macro_auroc"], 4))
    # natural noise on the FULL clean test fold, identical to run_benchmark.py
    lf, _ = predict(model, bb, a.ptbxl, te_full, clean, bank, a.seed, a.bs, dev)
    pf, yfull = PR.sigmoid(lf), D.labels(te_full)[:, keep]
    flag = te_full["any_quality_flag"].values
    nat = {}
    for nm, m in (("flagged", flag), ("not_flagged", ~flag), ("full_fold10", np.ones_like(flag))):  # full = literature protocol
        ok = m.sum() > 0 and (yfull[m].sum(0) > 0).all() and (yfull[m].sum(0) < m.sum()).all()
        nat[nm] = {"n": int(m.sum()), "macro_auroc": M.macro_auroc(yfull[m], pf[m]) if ok else None}
    np.save(out / "pred_natural_full.npy", pf)
    np.save(out / "y_natural_full.npy", yfull)
    np.save(out / "flag_natural_full.npy", flag)
    np.save(out / "groups_natural_full.npy", te_full["patient_id"].values)

    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    np.save(out / "y_test.npy", yte)
    np.save(out / "groups_test.npy", te["patient_id"].values)
    json.dump({**vars(a), "val_thresholds": thr.tolist(), "classes": classes, "T": T},
              open(out / "eval_args.json", "w"), indent=2)
    json.dump({"encoder": a.name, "classes": classes, "T": T, "val_thresholds": thr.tolist(),
               "natural_noise": nat, "n_val": len(va), "n_test_base": len(te), "n_test_full": len(te_full),
               "exclude_flagged": a.exclude_flagged}, open(out / "summary.json", "w"), indent=2)
    print("natural-noise subsets:", nat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--nstdb", required=True)
    ap.add_argument("--backbone", required=True, choices=["baseline", "ecgfounder", "jepa"])
    ap.add_argument("--repo")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude_flagged", type=int, default=1)
    ap.add_argument("--setting", default="P", choices=["P", "R"])
    main(ap.parse_args())
