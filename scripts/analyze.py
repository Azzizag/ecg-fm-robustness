"""Aggregate Stage-1 / Stage-2 runs.

    python scripts/analyze.py --runs results/* --ref baseline_P --out results/summary

Outputs
  mce.csv              mCE over the CORE families (bw, ma, em, white) + reference-free mean relative drop
  pipeline_checks.csv  powerline / lowres / gain, reported apart from mCE
  lead_loss.csv        zero-fill vs matched-probe decomposition (if --matched_leads was used)
  bootstrap_vs_ref.csv patient-clustered paired bootstrap per condition, Holm-adjusted
  natural_vs_synthetic.json  H4: Spearman rank correlation between synthetic and natural-noise robustness
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ecgfm_robust import metrics as M

CORE = ["bw", "ma", "em", "white"]
CHECKS = ["powerline", "lowres", "gain"]


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, j in enumerate(order):
        run = max(run, (m - rank) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {pd.read_csv(Path(r) / "results.csv").encoder.iloc[0]: Path(r)
            for r in a.runs if (Path(r) / "results.csv").exists()}      # skips e.g. results/summary
    df = pd.concat([pd.read_csv(p / "results.csv") for p in runs.values()], ignore_index=True)
    df["param"] = df["param"].astype(str)
    clean = df[df.corruption == "clean"].set_index("encoder")["macro_auroc"]
    df["rel_drop"] = [M.relative_drop(clean[e], v) for e, v in zip(df.encoder, df.macro_auroc)]

    # mCE reference = AUROC curve averaged over ALL runs whose tag starts with --ref
    # (e.g. baseline_P -> baseline_P_s0, _s1, _s2). A single seed made the reference
    # itself vary by about 3 to 5 percent between seeds.
    ref_tags = sorted(e for e in df.encoder.unique() if e.startswith(a.ref))
    if not ref_tags:
        raise ValueError(f"no run tag starts with --ref {a.ref}")
    print("mCE reference = mean of", ref_tags)
    ref_curve = {fam: df[df.encoder.isin(ref_tags) & (df.corruption == fam)]
                 .groupby("severity").macro_auroc.mean().sort_index().values for fam in CORE}
    rows = []
    for enc in df.encoder.unique():
        row = {"encoder": enc, "clean_auroc": clean[enc]}
        for fam in CORE:
            m = df[(df.encoder == enc) & (df.corruption == fam)].sort_values("severity")
            r = ref_curve[fam]
            if len(m) and len(r):
                row[f"CE_{fam}"] = M.corruption_error(m.macro_auroc.values, r)
                row[f"snr_eff_mean_{fam}"] = float(m.snr_eff_db.replace(np.inf, np.nan).mean())
        row["mCE"] = float(np.nanmean([v for k, v in row.items() if k.startswith("CE_")]))
        core = df[(df.encoder == enc) & df.corruption.isin(CORE)]
        row["mean_rel_drop_core"] = float(core.rel_drop.mean())
        row["mean_ece_tempscaled_core"] = float(core.ece_tempscaled.mean()) if "ece_tempscaled" in core else np.nan
        rows.append(row)
    ce = pd.DataFrame(rows).sort_values("mCE")
    ce.to_csv(out / "mce.csv", index=False)
    df[df.corruption.isin(CHECKS)].to_csv(out / "pipeline_checks.csv", index=False)
    ll = df[df.corruption.str.startswith("leads:")]
    if "macro_auroc_matched_probe" in ll:
        ll = ll.assign(info_loss=lambda d: d.encoder.map(clean) - d.macro_auroc_matched_probe,
                       robustness_gap=lambda d: d.macro_auroc_matched_probe - d.macro_auroc)
    ll.to_csv(out / "lead_loss.csv", index=False)

    # patient-clustered paired bootstrap vs the reference run
    ref_dir = runs[ref_tags[0]]          # paired bootstrap needs one prediction set: first seed
    print("bootstrap reference =", ref_tags[0])
    y = np.load(ref_dir / "y_test.npy")
    g = np.load(ref_dir / "groups_test.npy", allow_pickle=True) if (ref_dir / "groups_test.npy").exists() else None
    boot = []
    for enc, r in runs.items():
        if enc == a.ref:
            continue
        if (r / "y_test.npy").exists() and not np.array_equal(np.load(r / "y_test.npy"), y):
            raise ValueError(f"{enc}: test set differs from reference; bootstrap would be invalid")
        for f in sorted(r.glob("pred_*.npy")):
            if "natural" in f.name or not (ref_dir / f.name).exists():
                continue
            mean, lo, hi, p = M.paired_bootstrap(y, np.load(f), np.load(ref_dir / f.name), n=a.n_boot, groups=g)
            boot.append({"encoder": enc, "condition": f.stem[5:], "dAUROC_vs_ref": mean,
                         "ci_lo": lo, "ci_hi": hi, "p": p})
    bt = pd.DataFrame(boot)
    if len(bt):
        bt["p_holm"] = holm(bt.p.values)
    bt.to_csv(out / "bootstrap_vs_ref.csv", index=False)

    # H4: does robustness to synthetic artifacts predict robustness to natural noise?
    nat = {}
    for enc, r in runs.items():
        s = json.load(open(r / "summary.json")) if (r / "summary.json").exists() else {}
        nn = s.get("natural_noise", {})
        if nn.get("flagged", {}).get("macro_auroc") is not None:
            nat[enc] = nn["not_flagged"]["macro_auroc"] - nn["flagged"]["macro_auroc"]
    res = {"natural_drop": nat}
    # One point per MODEL, setting P, stage 1 only. Stage-2 recipes and the R setting are
    # variants of the same model and would make the points dependent; baseline seeds are
    # averaged into one point.
    def model_key(e):
        if "_lam" in e or not (e.endswith("_P") or "_P_s" in e):
            return None
        return "baseline" if e.startswith(a.ref) else e
    ce_i = ce.set_index("encoder")
    pts = {}
    for e in nat:
        k = model_key(e)
        if k is not None and e in ce_i.index:
            pts.setdefault(k, []).append((ce_i.loc[e, "mean_rel_drop_core"], nat[e]))
    pts = {k: tuple(np.mean(v, axis=0)) for k, v in pts.items()}
    res["h4_points"] = {k: {"synthetic_rel_drop": float(v[0]), "natural_drop": float(v[1])} for k, v in pts.items()}
    if len(pts) >= 3:
        rho, p = spearmanr([v[0] for v in pts.values()], [v[1] for v in pts.values()])
        res.update({"spearman_rho": float(rho), "p": float(p), "n_models": len(pts),
                    "note": "one point per model (setting P, stage 1); descriptive only, n is tiny"})
    json.dump(res, open(out / "natural_vs_synthetic.json", "w"), indent=2)
    df.to_csv(out / "all_conditions.csv", index=False)
    print(ce.round(4).to_string(index=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", required=True, help="tag prefix of the reference runs, e.g. baseline_P (all seeds are averaged for mCE)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default="results/summary")
    main(ap.parse_args())
