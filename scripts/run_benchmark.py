"""Stage-1 experiment: frozen encoder + linear probe on clean PTB-XL,
evaluated on clean and corrupted copies of the test fold.

    python scripts/run_benchmark.py --ptbxl PATH --nstdb PATH --encoder toy --out results/toy

For real encoders add --repo (ECGFounder / ECG_JEPA clone) and --ckpt, or
--hf for HuBERT-ECG. Use --limit for a quick dry run.
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ecgfm_robust import corruptions as C
from ecgfm_robust import data as D
from ecgfm_robust import encoders as E
from ecgfm_robust import metrics as M
from ecgfm_robust import probe as PR
from ecgfm_robust.leads import LEAD_SCENARIOS, apply_lead_scenario

FS = 500


def conditions():
    yield ("clean", 0, None)
    for kind in ("bw", "ma", "em"):
        for s, snr in enumerate(C.SNR_LEVELS_DB, 1):
            yield (kind, s, snr)
    for s, snr in enumerate(C.SNR_LEVELS_DB, 1):
        yield ("powerline", s, snr)
        yield ("white", s, snr)
    for s, f in enumerate(C.LOWRES_LEVELS_HZ, 1):
        yield ("lowres", s, f)
    for g in C.GAIN_LEVELS:
        yield ("gain", 0, g)
    for name in LEAD_SCENARIOS:
        if name != "full":
            yield ("leads:" + name, 0, name)


def corrupt(x, cond, bank, rng):
    kind, _, p = cond
    if kind == "clean":
        return x
    if kind in ("bw", "ma", "em"):
        return C.add_nstdb_noise(x, bank, kind, p, rng, pool="test")
    if kind == "powerline":
        return C.add_powerline(x, FS, p, rng)
    if kind == "white":
        return C.add_white_noise(x, p, rng)
    if kind == "lowres":
        return C.lowres(x, FS, p)
    if kind == "gain":
        return C.apply_gain(x, p)
    if kind.startswith("leads:"):
        return apply_lead_scenario(x, LEAD_SCENARIOS[p])[0]
    raise ValueError(kind)


def record_rng(ecg_id, cond, seed):
    """Same corruption for a given record/condition across ALL encoders:
    differences between models are then never due to different noise draws."""
    key = f"{ecg_id}|{cond[0]}|{cond[1]}|{cond[2]}|{seed}".encode()
    return np.random.default_rng(zlib.crc32(key))


_CACHE = {}   # test-fold signals are re-read ~38 times; ~0.5 GB for 2.2k records


def embed(enc, root, df, cond, bank, seed, bs=32, cache=False):
    out = []
    ids = df.index.tolist()
    for i in range(0, len(ids), bs):
        xs = []
        for eid in ids[i:i + bs]:
            if cache and eid in _CACHE:
                x = _CACHE[eid]
            else:
                x = D.load_signal(root, df.loc[eid, "filename_hr"]).astype(np.float32)
                if cache:
                    _CACHE[eid] = x
            x = x.astype(np.float64)
            xs.append(corrupt(x, cond, bank, record_rng(eid, cond, seed)))
        out.append(enc.embed_batch(xs))
    return np.concatenate(out)


CORE_FAMILIES = ("bw", "ma", "em", "white")              # enter mCE
PIPELINE_CHECKS = ("powerline", "lowres", "gain")          # reported separately: they mostly
                                                           # test whether a filter/normaliser exists


def eff_snr_db(enc, xs_clean, xs_corr):
    """SNR measured in the model's INPUT space (after its preprocessing).
    The nominal SNR is defined on the raw signal; filters inside a pipeline
    remove part of the noise, so the same nominal SNR reaches different
    models at different strengths. Report this next to every result."""
    a = np.concatenate([np.ravel(enc.prep(x)) for x in xs_clean]).astype(np.float64)
    b = np.concatenate([np.ravel(enc.prep(x)) for x in xs_corr]).astype(np.float64)
    d = np.var(b - a)
    return float("inf") if d < 1e-20 else float(10 * np.log10(np.var(a) / d))


def make_encoder(a):
    kw = {"setting": a.setting}
    if a.encoder in ("ecgfounder", "jepa"):
        kw.update(repo_dir=a.repo, ckpt=a.ckpt, device=a.device)
    elif a.encoder == "hubert":
        kw.update(hf_id_or_dir=a.hf, device=a.device, layer=a.hubert_layer)
    return E.REGISTRY[a.encoder](**kw)


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = D.load_ptbxl_meta(a.ptbxl)
    tr, va, te_full = D.split(meta)
    if a.limit:
        tr, va, te_full = tr.head(a.limit), va.head(a.limit // 4), te_full.head(a.limit // 4)
    # Base for synthetic corruption: records WITHOUT PTB-XL quality flags, so that
    # "clean" really is clean and added noise is not stacked on existing noise.
    te = te_full[~te_full["any_quality_flag"]] if a.exclude_flagged else te_full
    ytr, yva, yte = D.labels(tr), D.labels(va), D.labels(te)
    keep = (ytr.sum(0) > 0) & (yva.sum(0) > 0) & (yte.sum(0) > 0)   # fake data has 3 of 5 classes
    ytr, yva, yte = ytr[:, keep], yva[:, keep], yte[:, keep]
    classes = [c for c, k in zip(D.SUPERCLASSES, keep) if k]

    enc = make_encoder(a)
    tag = f"{a.encoder}_{a.setting}"
    if a.encoder == "hubert" and a.hubert_layer is not None:
        tag = f"hubert_L{a.hubert_layer}_{a.setting}"
    bank = C.NoiseBank.from_nstdb(a.nstdb, fs=FS)

    t0 = time.time()
    clean = ("clean", 0, None)
    Ztr = embed(enc, a.ptbxl, tr, clean, bank, a.seed)
    Zva = embed(enc, a.ptbxl, va, clean, bank, a.seed)
    probe = PR.fit_probe(Ztr, ytr, Zva, yva, seed=a.seed)
    lva = PR.predict_logits(probe, Zva)
    T = PR.fit_temperature(lva, yva)
    thr = M.youden_thresholds(yva, PR.sigmoid(lva))
    print(f"[{tag}] probe C={probe['C']} val AUROC={probe['val_auroc']:.4f} T={T:.3f}")
    print(f"[{tag}] val AUROC per C: " + ", ".join(f"{k:g}={v:.4f}" for k, v in probe["grid"].items()))

    diag_ids = te.index[: min(64, len(te))]
    diag_clean = [D.load_signal(a.ptbxl, te.loc[e, "filename_hr"]) for e in diag_ids]

    rows, Zte_clean = [], None
    for cond in ([("clean", 0, None)] if a.clean_only else conditions()):
        Z = embed(enc, a.ptbxl, te, cond, bank, a.seed, cache=True)
        if cond[0] == "clean":
            Zte_clean = Z
        logit = PR.predict_logits(probe, Z)
        p_raw, p_cal = PR.sigmoid(logit), PR.sigmoid(logit, T)
        sens, spec = M.sens_spec_at(yte, p_raw, thr)
        diag_corr = [corrupt(x, cond, bank, record_rng(e, cond, a.seed)) for e, x in zip(diag_ids, diag_clean)]
        group = ("core" if cond[0] in CORE_FAMILIES else "pipeline_check" if cond[0] in PIPELINE_CHECKS
                 else "lead_loss" if cond[0].startswith("leads:") else "clean")
        row = {"encoder": tag, "setting": a.setting, "corruption": cond[0], "group": group,
               "severity": cond[1], "param": cond[2],
               "snr_eff_db": eff_snr_db(enc, diag_clean, diag_corr) if cond[0] != "clean" else None,
               "macro_auroc": M.macro_auroc(yte, p_raw), "macro_auprc": M.macro_auprc(yte, p_raw),
               "sens_at_val_thr": sens, "spec_at_val_thr": spec,
               "ece_raw": M.macro_ece(yte, p_raw), "ece_tempscaled": M.macro_ece(yte, p_cal),
               "ece_tempscaled_10bins": M.macro_ece(yte, p_cal, 10), "ece_tempscaled_20bins": M.macro_ece(yte, p_cal, 20),
               "brier": M.macro_brier(yte, p_cal),
               "cos_vs_clean": M.mean_cosine(Zte_clean, Z), "centroid_shift": M.mean_shift(Zte_clean, Z),
               "cka_vs_clean": M.linear_cka(Zte_clean, Z)}
        for c, v in zip(classes, M.per_class_auroc(yte, p_raw)):
            row[f"auroc_{c}"] = v
        if a.matched_leads and cond[0].startswith("leads:"):
            # Upper bound: a probe trained on embeddings of the SAME reduced lead set.
            # full - matched = information lost; matched - zero_fill = robustness gap.
            Ztr_m = embed(enc, a.ptbxl, tr, cond, bank, a.seed)
            Zva_m = embed(enc, a.ptbxl, va, cond, bank, a.seed)
            pm = PR.fit_probe(Ztr_m, ytr, Zva_m, yva, seed=a.seed)
            row["macro_auroc_matched_probe"] = M.macro_auroc(yte, PR.sigmoid(PR.predict_logits(pm, Z)))
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("auroc_")})
        np.save(out / f"pred_{cond[0]}_{cond[1]}_{cond[2]}.npy", p_raw)

    # natural noise: PTB-XL's own quality flags, on the FULL clean test fold
    Zfull = embed(enc, a.ptbxl, te_full, clean, bank, a.seed, cache=True)
    yfull = D.labels(te_full)[:, keep]
    pf = PR.sigmoid(PR.predict_logits(probe, Zfull))
    nat = {}
    flag = te_full["any_quality_flag"].values
    for name, m in (("flagged", flag), ("not_flagged", ~flag), ("full_fold10", np.ones_like(flag))):  # full = literature protocol
        ok = m.sum() > 0 and (yfull[m].sum(0) > 0).all() and (yfull[m].sum(0) < m.sum()).all()
        nat[name] = {"n": int(m.sum()), "macro_auroc": M.macro_auroc(yfull[m], pf[m]) if ok else None}
    np.save(out / "pred_natural_full.npy", pf)
    np.save(out / "y_natural_full.npy", yfull)
    np.save(out / "flag_natural_full.npy", flag)
    np.save(out / "groups_natural_full.npy", te_full["patient_id"].values)

    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    np.save(out / "y_test.npy", yte)
    np.save(out / "groups_test.npy", te["patient_id"].values)
    json.dump({"encoder": tag, "classes": classes, "C": probe["C"], "T": T,
               "probe_val_auroc_by_C": {str(k): v for k, v in probe["grid"].items()},
               "hubert_layer": a.hubert_layer if a.encoder == "hubert" else None, "val_thresholds": thr.tolist(),
               "natural_noise": nat, "n_train": len(tr), "n_val": len(va), "n_test_base": len(te),
               "n_test_full": len(te_full), "exclude_flagged": a.exclude_flagged,
               "minutes": (time.time() - t0) / 60}, open(out / "summary.json", "w"), indent=2)
    print("natural-noise subsets:", nat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--nstdb", required=True)
    ap.add_argument("--encoder", default="toy", choices=list(E.REGISTRY))
    ap.add_argument("--repo"), ap.add_argument("--ckpt"), ap.add_argument("--hf")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--setting", default="P", choices=["P", "R"],
                    help="P = official pipelines, R = shared front-end (representation view)")
    ap.add_argument("--exclude_flagged", type=int, default=1,
                    help="1: corrupt only test records without PTB-XL quality flags")
    ap.add_argument("--clean_only", type=int, default=0,
                    help="1: sanity gate only (clean test fold, no corruptions)")
    ap.add_argument("--hubert_layer", type=int, default=None,
                    help="HuBERT-ECG hidden-state index for the embedding (default: last). "
                         "Choose it with scripts/probe_layers.py on fold 9, never on fold 10")
    ap.add_argument("--matched_leads", type=int, default=0,
                    help="1: also fit a probe per reduced-lead scenario (upper bound, slower)")
    main(ap.parse_args())
