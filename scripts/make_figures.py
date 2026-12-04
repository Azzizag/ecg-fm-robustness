"""Paper figures and tables from the result folders.

    python scripts/make_figures.py --runs results/* --runs_train runs/* \
        --ptbxl $PTBXL --nstdb $NSTDB --out figures

Every figure is written as vector PDF (for LaTeX) and 300-dpi PNG (for Word /
slides). A figure whose inputs are missing is skipped with a message, so the
script can be run at any stage of the project.

Use --watermark "FAKE DATA" when running on fake data, so a smoke-test
figure can never be mistaken for a result.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
from ecgfm_robust import metrics as M          # noqa: E402
from ecgfm_robust import viz as V              # noqa: E402

CORE = ["bw", "ma", "em", "white"]
XLAB = ["clean"] + [str(s) for s in V.SNR_LEVELS]
STAGE2 = re.compile(r"^(?P<model>[a-z]+)_(?P<mode>clean|aug|ccft)_lam(?P<lam>[0-9.]+)_s(?P<seed>\d+)$")
INDEX = []


# ----------------------------------------------------------------- loading
class Run:
    def __init__(self, path):
        self.path = Path(path)
        self.df = pd.read_csv(self.path / "results.csv")
        self.tag = str(self.df.encoder.iloc[0])
        self.summary = json.load(open(self.path / "summary.json")) if (self.path / "summary.json").exists() else {}
        m = STAGE2.match(self.tag)
        self.recipe = None
        if m:
            self.model, self.recipe = m["model"], (m["mode"], float(m["lam"]), int(m["seed"]))
            self.setting = str(self.df.setting.iloc[0])
            self.seed = int(m["seed"])
        else:
            tok = self.tag.split("_")
            self.model = tok[0]
            self.setting = tok[1] if len(tok) > 1 and tok[1] in ("P", "R") else str(self.df.setting.iloc[0])
            sd = [t for t in tok if re.fullmatch(r"s\d+", t)]
            self.seed = int(sd[0][1:]) if sd else 0
        self.y = np.load(self.path / "y_test.npy") if (self.path / "y_test.npy").exists() else None
        g = self.path / "groups_test.npy"
        self.groups = np.load(g, allow_pickle=True) if g.exists() else None

    def pred(self, corruption, severity, param):
        f = self.path / f"pred_{corruption}_{severity}_{param}.npy"
        return np.load(f) if f.exists() else None

    def curve(self, fam, col="macro_auroc"):
        """Values at [clean, 24, 18, 12, 6, 0] dB."""
        c = self.df[self.df.corruption == "clean"][col].values[:1]
        f = self.df[self.df.corruption == fam].sort_values("severity")[col].values
        return np.concatenate([c, f]) if len(f) == 5 else None


def load_runs(paths):
    runs = []
    for p in paths:
        if (Path(p) / "results.csv").exists():
            runs.append(Run(p))
    return runs


def stage1(runs, setting):
    """One run per model for a setting (seed 0 preferred), stage-1 style runs only."""
    out = {}
    for r in sorted(runs, key=lambda r: r.seed):
        if r.recipe is None and r.setting == setting and r.model not in out:
            out[r.model] = r
    return [out[m] for m in V.MODEL_ORDER if m in out] + [r for m, r in out.items() if m not in V.MODEL_ORDER]


def add_ci(runs, n_boot, cache_file):
    """Patient-clustered bootstrap CI of macro AUROC for every run x condition (cached)."""
    cache = pd.read_csv(cache_file) if Path(cache_file).exists() else pd.DataFrame(
        columns=["tag", "corruption", "severity", "param", "lo", "hi", "n_boot"])
    rows = []
    for r in runs:
        if r.y is None:
            continue
        for idx, row in r.df.iterrows():
            key = (r.tag, row.corruption, int(row.severity), str(row.param))
            hit = cache[(cache.tag == key[0]) & (cache.corruption == key[1]) & (cache.severity == key[2])
                        & (cache.param.astype(str) == key[3]) & (cache.n_boot == n_boot)]
            if len(hit):
                lo, hi = float(hit.lo.iloc[0]), float(hit.hi.iloc[0])
            else:
                p = r.pred(row.corruption, int(row.severity), row.param if pd.notna(row.param) else None)
                if p is None:
                    p = r.pred(row.corruption, int(row.severity), "None")
                if p is None:
                    continue
                _, lo, hi = M.bootstrap_ci(r.y, p, n=n_boot, groups=r.groups)
                rows.append(dict(zip(["tag", "corruption", "severity", "param"], key), lo=lo, hi=hi, n_boot=n_boot))
            r.df.loc[idx, "auroc_lo"], r.df.loc[idx, "auroc_hi"] = lo, hi
    if rows:
        new = pd.DataFrame(rows)
        cache = new if cache.empty else pd.concat([cache, new], ignore_index=True)
        cache.to_csv(cache_file, index=False)


def note(name, shows, supports):
    INDEX.append((name, shows, supports))


def legend_for(ax_or_fig, models, loc="lower center", ncol=None, **kw):
    hs = [plt.Line2D([], [], color=V.style(m)["color"], marker=V.style(m)["marker"], lw=1.3, ms=4.5,
                     label=V.style(m)["label"]) for m in models]
    ax_or_fig.legend(handles=hs, loc=loc, ncol=ncol or len(hs), **kw)


# ----------------------------------------------------------------- figures
def fig_protocol(out, wm):
    fig, ax = plt.subplots(figsize=(V.COL2, 1.9))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    boxes = [
        (0.5, 10, 14.5, 14, "PTB-XL fold 10\nno quality flags\n12 lead, 500 Hz,\nmV"),
        (18.5, 10, 16, 14, "Acquisition artifact\nNSTDB bw, ma, em;\nwhite noise\n24 to 0 dB SNR"),
        (38.5, 19.5, 17, 11.5, "Setting P\nofficial model\npreprocessing"),
        (38.5, 3, 17, 11.5, "Setting R\nshared front-end\n0.5-40 Hz, 50 Hz notch"),
        (59.5, 10, 16, 14, "Frozen encoder\nECGFounder\nECG-JEPA\nHuBERT-ECG"),
        (79.5, 10, 20, 14, "Linear probe\ntrained on clean\nfolds 1-8\nAUROC, ECE, Sens/Spec"),
    ]
    for x, y, w, h, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc="#f6f6f3", ec=V.AXIS, lw=0.7))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.9, color=V.INK, linespacing=1.25)
    arrows = [((15.5, 17), (18, 17)), ((35, 18.5), (38, 24)), ((35, 15.5), (38, 9)),
              ((56, 24), (59, 19)), ((56, 9), (59, 15)), ((76, 17), (79, 17))]
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=V.INK2, lw=0.8))
    p = V.save(fig, out, "fig01_protocol", wm)
    note("fig01_protocol", "Alur protokol evaluasi tahap 1, termasuk dua setelan P dan R", "Bagian Metode")
    return p


def fig_example_traces(out, wm, ptbxl, nstdb, ecg_id):
    from ecgfm_robust import corruptions as C, data as D
    from ecgfm_robust.leads import IDX
    meta = D.load_ptbxl_meta(ptbxl)
    te = meta[(meta.strat_fold == 10) & (~meta.any_quality_flag)]
    eid = ecg_id if ecg_id in te.index else te.index[0]
    x = D.load_signal(ptbxl, te.loc[eid, "filename_hr"])
    bank = C.NoiseBank.from_nstdb(nstdb)
    rng = lambda: np.random.default_rng(7)
    rows = [("Clean", x),
            ("Baseline wander, 6 dB", C.add_nstdb_noise(x, bank, "bw", 6, rng())),
            ("Muscle artifact, 6 dB", C.add_nstdb_noise(x, bank, "ma", 6, rng())),
            ("Electrode motion, 6 dB", C.add_nstdb_noise(x, bank, "em", 6, rng())),
            ("White noise, 6 dB", C.add_white_noise(x, 6, rng()))]
    t = np.arange(x.shape[1]) / 500
    sel = (t >= 2) & (t < 6)
    fig, axs = plt.subplots(len(rows), 1, figsize=(V.COL1, 3.3), sharex=True)
    for ax, (lab, s) in zip(axs, rows):
        if lab != "Clean":
            ax.plot(t[sel], x[IDX["II"], sel], color=V.AXIS, lw=0.8)
        ax.plot(t[sel], s[IDX["II"], sel], color=V.INK, lw=0.7)
        ax.set_ylabel("mV", fontsize=6)
        ax.text(0.01, 0.97, lab, transform=ax.transAxes, va="top", fontsize=6.3, color=V.INK2)
        ax.grid(axis="x", visible=False)
    axs[-1].set_xlabel("Time (s), lead II")
    p = V.save(fig, out, "fig02_example_artifacts", wm)
    note("fig02_example_artifacts", f"Satu rekaman uji (ecg_id {eid}) lead II, bersih dan tiap artefak pada 6 dB; garis abu-abu = sinyal bersih",
         "Bagian Metode (ilustrasi korupsi)")
    return p


def fig_eff_snr(runs, out, wm):
    fam = CORE + ["powerline"]
    panels = [(s, stage1(runs, s)) for s in ("P", "R")]
    panels = [(s, rs) for s, rs in panels if rs and "snr_eff_db" in rs[0].df]
    if not panels:
        return None
    fig, axs = plt.subplots(1, len(panels), figsize=(V.COL2 if len(panels) > 1 else V.COL1, 1.7),
                            squeeze=False)
    rows = [r.model for r in panels[0][1]]           # same rows in every panel (baseline only exists in P)
    for k, (ax, (s, rs)) in enumerate(zip(axs[0], panels)):
        by = {r.model: r for r in rs}
        mat = np.full((len(rows), len(fam)), np.nan)
        for i, m in enumerate(rows):
            r = by.get(m)
            if r is None:
                ax.text((len(fam) - 1) / 2, i, "not applicable (trained once, setting P)", ha="center",
                        va="center", fontsize=5.5, color=V.INK2)
                continue
            for j, f in enumerate(fam):
                v = r.df[(r.df.corruption == f) & (r.df.severity == 4)].snr_eff_db.values
                if len(v) and pd.notna(v[0]) and np.isfinite(v[0]):
                    mat[i, j] = v[0]
        im = ax.imshow(np.clip(mat, 0, 40), cmap=V.SEQ, vmin=0, vmax=40, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6,
                            color="white" if mat[i, j] > 24 else V.INK)
        ax.set_xticks(range(len(fam)), [V.FAMILY_LABEL[f].replace(" ", "\n", 1) for f in fam])
        ax.set_yticks(range(len(rows)), [V.style(m)["label"] for m in rows])
        if k > 0:
            ax.tick_params(labelleft=False)
        ax.set_title(f"Setting {s}")
        ax.grid(False)
    cb = fig.colorbar(im, ax=axs[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("Effective SNR (dB)")
    fig.suptitle("SNR at the model input for a nominal 6 dB artifact (higher = less noise reaches the model)",
                 fontsize=7, y=1.04)
    cb.outline.set_visible(False)
    p = V.save(fig, out, "fig03_effective_snr", wm)
    note("fig03_effective_snr", "SNR efektif di input tiap model pada SNR nominal 6 dB, setelan P vs R", "H2 / RQ3 (peran praproses)")
    return p


def fig_auroc_curves(runs, out, wm, col="macro_auroc", name="fig04_auroc_vs_snr", ylabel="Macro AUROC",
                     shows="AUROC makro (CI 95% bootstrap per pasien) terhadap SNR, per keluarga artefak inti",
                     supports="RQ1, H1", only=("P", "R")):
    settings = [s for s in only if stage1(runs, s)]
    if not settings:
        return None
    fig, axs = plt.subplots(len(settings), len(CORE), figsize=(V.COL2, 1.65 * len(settings) + 0.35),
                            sharex=True, sharey=True, squeeze=False)
    models = []
    for i, s in enumerate(settings):
        rs = stage1(runs, s)
        for j, fam in enumerate(CORE):
            ax = axs[i, j]
            for r in rs:
                yv = r.curve(fam, col)
                if yv is None:
                    continue
                st = V.style(r.model)
                xs = np.arange(len(yv))
                ax.plot(xs, yv, color=st["color"], marker=st["marker"], ms=3.5, lw=1.2, zorder=3)
                if col == "macro_auroc" and "auroc_lo" in r.df:
                    lo, hi = r.curve(fam, "auroc_lo"), r.curve(fam, "auroc_hi")
                    if lo is not None and not np.isnan(lo).all():
                        ax.fill_between(xs, lo, hi, color=st["color"], alpha=0.13, lw=0, zorder=2)
                if r.model not in models:
                    models.append(r.model)
            if i == 0:
                ax.set_title(V.FAMILY_LABEL[fam])
            if j == 0:
                ax.set_ylabel(f"Setting {s}\n{ylabel}")
            ax.set_xticks(range(6), XLAB)
    for ax in axs[-1]:
        ax.set_xlabel("SNR (dB)")
    legend_for(fig, models, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(bottom=0.27 if len(settings) == 1 else 0.17, hspace=0.3, wspace=0.12)
    p = V.save(fig, out, name, wm)
    note(name, shows, supports)
    return p


def baseline_runs(runs):
    return [r for r in runs if r.recipe is None and r.model == "baseline"]


def ref_curve(runs, fam):
    """mCE reference: AUROC curve [clean, 24..0 dB] averaged over all baseline seeds.
    The baseline is trained once (setting P) and serves as reference for P and R."""
    cs = [r.curve(fam) for r in baseline_runs(runs) if r.curve(fam) is not None]
    return np.mean(cs, axis=0) if cs else None


def mce_table(runs, setting, ref_model="baseline"):
    rs = [r for r in stage1(runs, setting) if r.model != ref_model]
    bl = baseline_runs(runs)
    if not bl or not rs:
        return None
    rows = []
    for r in rs + bl:
        ce = [M.corruption_error(r.curve(f)[1:], ref_curve(runs, f)[1:]) for f in CORE
              if r.curve(f) is not None and ref_curve(runs, f) is not None]
        clean = r.curve(CORE[0])[0] if r.curve(CORE[0]) is not None else np.nan
        drops = [M.relative_drop(clean, v) for f in CORE if r.curve(f) is not None for v in r.curve(f)[1:]]
        ece = r.df[r.df.corruption.isin(CORE)]
        rows.append({"model": r.model, "setting": setting, "clean_auroc": clean,
                     "mCE": float(np.nanmean(ce)) if ce else np.nan,
                     "mean_rel_drop": float(np.mean(drops)) if drops else np.nan,
                     "ece_clean": float(np.asarray(r.df[r.df.corruption == "clean"].get("ece_tempscaled", pd.Series([np.nan])))[0]),
                     "ece_core_mean": float(ece["ece_tempscaled"].mean()) if "ece_tempscaled" in ece else np.nan})
    t = pd.DataFrame(rows)
    b = t[t.model == ref_model]
    if len(b) > 1:   # one baseline row = mean over seeds
        t = pd.concat([t[t.model != ref_model], b.mean(numeric_only=True).to_frame().T.assign(model=ref_model)],
                      ignore_index=True)
    t["setting"] = setting
    return t


def fig_mce(runs, out, wm):
    tabs = [t for t in (mce_table(runs, "P"), mce_table(runs, "R")) if t is not None]
    if not tabs:
        return None
    fig, axs = plt.subplots(1, len(tabs), figsize=(V.COL1 * (1 if len(tabs) == 1 else 1.9), 1.6),
                            sharey=True, sharex=True, squeeze=False)
    for ax, t in zip(axs[0], tabs):
        t = t[t.model != "baseline"]
        yy = np.arange(len(t))[::-1]
        ax.barh(yy, t.mCE, height=0.55, color=[V.style(m)["color"] for m in t.model], edgecolor="white", lw=1.5)
        ax.axvline(1.0, color=V.INK2, lw=0.8)
        ax.text(1.0, -0.75, " baseline = 1", fontsize=6, color=V.INK2, ha="left", va="center")
        ax.set_ylim(-1.0, len(t) - 0.4)
        for y_, v in zip(yy, t.mCE):
            ax.text(v, y_, f" {v:.2f}", va="center", fontsize=6, color=V.INK)
        ax.set_yticks(yy, [V.style(m)["label"] for m in t.model])
        ax.set_title(f"Setting {t.setting.iloc[0] if len(t) else ''}")
        ax.grid(axis="y", visible=False)
    fig.supxlabel("mCE over baseline wander, muscle artifact, electrode motion, white noise (lower = more robust)",
                  fontsize=6.8, color=V.INK2, y=-0.06)
    p = V.save(fig, out, "fig05_mce", wm)
    note("fig05_mce", "mCE tiap foundation model relatif terhadap baseline (garis = 1), setelan P dan R", "H1, H2")
    return p


def fig_calibration(runs, out, wm, setting="R", fam="em", rel_sev=4, rel_par="6", name="fig06_calibration"):
    rs = stage1(runs, setting) or stage1(runs, "P")
    if not rs or "ece_tempscaled" not in rs[0].df:
        return None
    rel = [r for r in rs if "T" in r.summary and r.y is not None][:3]   # probe runs with a fitted temperature
    fig = plt.figure(figsize=(V.COL2, 2.2))
    gs = fig.add_gridspec(1, 1 + len(rel), width_ratios=[1.4] + [1] * len(rel), wspace=0.28, left=0.07, right=0.99)
    ax = fig.add_subplot(gs[0])
    for r in rs:
        yv = r.curve(fam, "ece_tempscaled")
        if yv is not None and not np.isnan(yv).all():
            st = V.style(r.model)
            ax.plot(range(6), yv, color=st["color"], marker=st["marker"], ms=3.5)
    ax.set_xticks(range(6), XLAB)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("ECE, temperature-scaled")
    ax.set_title(f"{V.FAMILY_LABEL[fam]}, setting {rs[0].setting}")
    first = None
    for k, r in enumerate(rel):
        a = fig.add_subplot(gs[k + 1], sharey=first)
        first = first or a
        T = r.summary.get("T", 1.0)
        a.plot([0, 1], [0, 1], color=V.AXIS, lw=0.8)
        for (cor, sev, par), shade, lab in ((("clean", 0, "None"), "#b8b6ae", "clean"),
                                             ((fam, rel_sev, rel_par), V.style(r.model)["color"], f"{rel_par} dB")):
            p = r.pred(cor, sev, par)
            if p is None:
                continue
            z = np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))
            conf, acc, cnt = M.reliability_curve(r.y, 1 / (1 + np.exp(-z / T)))
            m = cnt >= 10
            a.plot(conf[m], acc[m], color=shade, marker="o", ms=2.8, lw=1.1, label=lab)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_title(V.style(r.model)["label"], fontsize=6.6)
        a.set_xticks([0, 0.5, 1])
        if k == 0:
            a.set_ylabel("Observed frequency")
            a.legend(loc="upper left", fontsize=5.8)
        else:
            a.tick_params(labelleft=False)
    if rel:
        fig.text(0.5 + 0.35 * 0.5, 0.06, "Predicted probability (bins with at least 10 predictions)",
                 ha="center", fontsize=6.6, color=V.INK2)
    legend_for(fig, [r.model for r in rs], loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.subplots_adjust(bottom=0.3)
    p = V.save(fig, out, name, wm)
    note(name, f"Kiri: ECE (setelah temperature scaling di data bersih) vs SNR, setelan {setting}. Kanan: diagram reliabilitas bersih vs {rel_par} dB, maksimal 3 model probe",
         "H3 / RQ2")
    return p


def fig_operating_point(runs, out, wm, setting="R"):
    rs = stage1(runs, setting) or stage1(runs, "P")
    if not rs or "sens_at_val_thr" not in rs[0].df:
        return None
    fig, axs = plt.subplots(2, len(CORE), figsize=(V.COL2, 3.0), sharex=True, sharey="row")
    for j, fam in enumerate(CORE):
        for i, col in enumerate(("sens_at_val_thr", "spec_at_val_thr")):
            ax = axs[i, j]
            for r in rs:
                yv = r.curve(fam, col)
                if yv is not None:
                    st = V.style(r.model)
                    ax.plot(range(6), yv, color=st["color"], marker=st["marker"], ms=3.5)
            if i == 0:
                ax.set_title(V.FAMILY_LABEL[fam])
            if j == 0:
                ax.set_ylabel("Sensitivity" if i == 0 else "Specificity")
            ax.set_xticks(range(6), XLAB)
    for ax in axs[-1]:
        ax.set_xlabel("SNR (dB)")
    legend_for(fig, [r.model for r in rs], loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(bottom=0.19, hspace=0.22, wspace=0.12)
    p = V.save(fig, out, "fig07_operating_point", wm)
    note("fig07_operating_point", f"Sensitivitas dan spesifisitas makro pada ambang Youden dari fold 9 bersih, dibekukan, setelan {rs[0].setting}",
         "Metrik titik operasi (audit #3)")
    return p


def fig_perclass(runs, out, wm, setting="R"):
    rs = stage1(runs, setting) or stage1(runs, "P")
    if not rs:
        return None
    classes = [c[6:] for c in rs[0].df.columns if c.startswith("auroc_") and c not in ("auroc_lo", "auroc_hi")]
    if not classes:
        return None
    mats = []
    for fam in CORE:
        mat = np.full((len(rs), len(classes)), np.nan)
        for i, r in enumerate(rs):
            c = r.df[r.df.corruption == "clean"]
            d = r.df[(r.df.corruption == fam) & (r.df.severity == 4)]
            if len(d):
                mat[i] = [c[f"auroc_{k}"].values[0] - d[f"auroc_{k}"].values[0] for k in classes]
        mats.append(mat)
    lim = max(0.02, np.nanmax(np.abs(mats)))
    fig, axs = plt.subplots(1, len(CORE), figsize=(V.COL2, 1.25 + 0.18 * len(rs)), sharey=True)
    for ax, fam, mat in zip(axs, CORE, mats):
        im = ax.imshow(mat, cmap=V.DIV, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.6,
                            color="white" if abs(mat[i, j]) > 0.6 * lim else V.INK)
        ax.set_xticks(range(len(classes)), classes)
        ax.set_title(f"{V.FAMILY_LABEL[fam]}, 6 dB")
        ax.grid(False)
    axs[0].set_yticks(range(len(rs)), [V.style(r.model)["label"] for r in rs])
    cb = fig.colorbar(im, ax=axs.tolist(), fraction=0.02, pad=0.01)
    cb.set_label("AUROC drop")
    cb.outline.set_visible(False)
    p = V.save(fig, out, "fig08_perclass_drop", wm)
    note("fig08_perclass_drop", f"Penurunan AUROC per superclass pada 6 dB, setelan {rs[0].setting}; merah = turun, biru = naik", "H6")
    return p


def fig_representation(runs, out, wm, setting="R"):
    rs = stage1(runs, setting) or stage1(runs, "P")
    if not rs:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(V.COL2 * 0.75, 2.0))
    for r in rs:
        st = V.style(r.model)
        yv = r.curve("em", "cos_vs_clean")
        if yv is not None:
            axs[0].plot(range(6), yv, color=st["color"], marker=st["marker"], ms=3.5)
        d = r.df[r.df.corruption.isin(CORE)]
        clean = r.df[r.df.corruption == "clean"].macro_auroc.values[0]
        axs[1].scatter(1 - d.cos_vs_clean, clean - d.macro_auroc, s=12, color=st["color"], marker=st["marker"],
                       edgecolors=V.edge(st), linewidths=0.5, zorder=3)
    axs[0].set_xticks(range(6), XLAB)
    axs[0].set_xlabel("SNR (dB)")
    axs[0].set_ylabel("Paired cosine to clean")
    axs[0].set_title("Electrode motion")
    axs[1].set_xlabel("Embedding drift (1 minus cosine)")
    axs[1].set_ylabel("AUROC drop")
    axs[1].set_title("All core conditions")
    legend_for(fig, [r.model for r in rs], loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.3, wspace=0.35)
    p = V.save(fig, out, "fig09_representation_drift", wm)
    note("fig09_representation_drift", "Pergeseran embedding (cosine berpasangan) dan hubungannya dengan penurunan AUROC", "Analisis representasi")
    return p


def fig_leadloss(runs, out, wm, setting="P"):
    from matplotlib.patches import Patch
    rs = [r for r in stage1(runs, setting) if "macro_auroc_matched_probe" in r.df]
    if not rs:
        return None
    scen = [c for c in rs[0].df.corruption.unique() if str(c).startswith("leads:")]
    fig, ax = plt.subplots(figsize=(V.COL2 * 0.75, 2.0))
    w = 0.8 / (2 * len(rs))
    for k, r in enumerate(rs):
        clean = r.df[r.df.corruption == "clean"].macro_auroc.values[0]
        st = V.style(r.model)
        for i, sc in enumerate(scen):
            row = r.df[r.df.corruption == sc].iloc[0]
            info = clean - row.macro_auroc_matched_probe          # what the leads carried
            gap = row.macro_auroc_matched_probe - row.macro_auroc  # what zero-fill costs on top
            x0 = i - 0.4 + (2 * k) * w + w / 2
            ax.bar(x0, info, w * 0.92, color=st["color"], alpha=0.38, edgecolor="white", lw=0.8)
            ax.bar(x0 + w, gap, w * 0.92, color=st["color"], edgecolor="white", lw=0.8)
    ax.axhline(0, color=V.AXIS, lw=0.8)
    ax.set_xticks(range(len(scen)), [str(s).split(":")[1].replace("_", " ") for s in scen])
    ax.set_ylabel("AUROC difference")
    ax.set_title(f"Lead loss, setting {setting}")
    hs = [Patch(fc=V.MUTED, alpha=0.38, label="information lost: full minus matched probe"),
          Patch(fc=V.MUTED, label="robustness gap: matched probe minus zero-fill")]
    hs += [plt.Line2D([], [], color=V.style(r.model)["color"], marker=V.style(r.model)["marker"], lw=0,
                      label=V.style(r.model)["label"]) for r in rs]
    ax.legend(handles=hs, loc="upper left", fontsize=5.8, ncol=1)
    p = V.save(fig, out, "fig10_lead_loss", wm)
    note("fig10_lead_loss", "Dekomposisi penurunan AUROC saat lead hilang; batang pudar = informasi hilang, batang penuh = celah ketahanan; nilai negatif berarti probe matched tidak lebih baik dari zero-fill",
         "Sumbu lead hilang (audit #5)")
    return p


def fig_natural(runs, out, wm, n_boot):
    pts = []
    for s in ("P", "R"):
        for r in stage1(runs, s):
            f = r.path
            if not (f / "pred_natural_full.npy").exists():
                continue
            p, y = np.load(f / "pred_natural_full.npy"), np.load(f / "y_natural_full.npy")
            flag, g = np.load(f / "flag_natural_full.npy"), np.load(f / "groups_natural_full.npy", allow_pickle=True)
            for lab, m in (("no flag", ~flag), ("quality flag", flag)):
                ok = m.sum() > 20 and (y[m].sum(0) > 0).all() and (y[m].sum(0) < m.sum()).all()
                if ok:
                    est, lo, hi = M.bootstrap_ci(y[m], p[m], n=n_boot, groups=g[m])
                    pts.append((s, r.model, lab, est, lo, hi, int(m.sum())))
    if not pts:
        print("  skip fig11: not enough records with all classes present")
        return None
    if not any(pt[2] == "quality flag" for pt in pts):
        print("  fig11: flagged subset too small (<=20 records or a class missing); only unflagged points drawn")
    d = pd.DataFrame(pts, columns=["setting", "model", "subset", "auroc", "lo", "hi", "n"])
    d.to_csv(Path(out) / "natural_noise_points.csv", index=False)
    fig, ax = plt.subplots(figsize=(V.COL1, 1.9))
    labels = []
    for i, (key, grp) in enumerate(d.groupby(["setting", "model"], sort=False)):
        st = V.style(key[1])
        for j, sub in enumerate(("no flag", "quality flag")):
            g = grp[grp.subset == sub]
            if len(g):
                yv = i + (j - 0.5) * 0.3
                ax.errorbar(g.auroc.to_numpy(), yv, xerr=np.vstack([(g.auroc - g.lo).to_numpy(), (g.hi - g.auroc).to_numpy()]), fmt=st["marker"],
                            color=st["color"] if j == 0 else V.INK2, ms=4, lw=1, capsize=0)
        labels.append(f"{st['label']} ({key[0]})")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Macro AUROC (95% CI, patient bootstrap)")
    ax.set_title("Natural noise: coloured = no flag, grey = flagged")
    ax.grid(axis="y", visible=False)
    p = V.save(fig, out, "fig11_natural_noise", wm)
    note("fig11_natural_noise", "AUROC pada rekaman fold 10 tanpa vs dengan label kualitas buruk PTB-XL", "H4 (deskriptif)")
    return p


def fig_stage2(runs, out, wm):
    rs = [r for r in runs if r.recipe is not None]
    if not rs:
        return None
    rows = []
    ref_em = ref_curve(runs, "em")     # same reference as fig05 / table: mean of baseline seeds
    for r in rs:
        em = r.curve("em")
        ce = M.corruption_error(em[1:], ref_em[1:]) if (ref_em is not None and em is not None) else np.nan
        mode, lam, seed = r.recipe
        rows.append({"model": r.model, "recipe": f"{mode}" + (f" λ={lam:g}" if mode == "ccft" else ""),
                     "seed": seed, "clean_auroc": em[0] if em is not None else np.nan, "CE_em_heldout": ce})
    d = pd.DataFrame(rows)
    d.to_csv(Path(out) / "stage2_points.csv", index=False)
    order = [o for o in ["clean", "aug", "ccft λ=0", "ccft λ=0.1", "ccft λ=0.5", "ccft λ=1"] if o in set(d.recipe)]
    base = d[d.recipe == "clean"].groupby("model").clean_auroc.mean()
    fig, axs = plt.subplots(1, 2, figsize=(V.COL2 * 0.8, 1.9), sharey=True)
    for i, rec in enumerate(order[::-1]):
        g = d[d.recipe == rec]
        for model, gm in g.groupby("model"):
            st = V.style(model)
            axs[0].scatter(gm.CE_em_heldout, [i] * len(gm), color=st["color"], marker=st["marker"], s=14,
                           edgecolors=V.edge(st), linewidths=0.5, zorder=3)
            axs[0].plot([gm.CE_em_heldout.mean()] * 2, [i - 0.25, i + 0.25], color=V.INK, lw=1.4)
            diff = gm.clean_auroc - base.get(model, np.nan)
            axs[1].scatter(diff, [i] * len(gm), color=st["color"], marker=st["marker"], s=14,
                           edgecolors=V.edge(st), linewidths=0.5, zorder=3)
            axs[1].plot([diff.mean()] * 2, [i - 0.25, i + 0.25], color=V.INK, lw=1.4)
    PAPER = {"clean": "Plain FT", "aug": "Augmentation", "ccft λ=0": "Two-view (λ = 0)",
             "ccft λ=0.1": "CCFT (λ = 0.1)", "ccft λ=0.5": "CCFT (λ = 0.5)", "ccft λ=1": "CCFT (λ = 1)"}
    axs[0].set_yticks(range(len(order)), [PAPER.get(o, o) for o in order[::-1]])
    axs[0].set_xlabel("CE on held-out electrode motion\n(lower = better; markers = seeds, bar = mean)")
    axs[1].axvline(-0.01, color=V.INK2, lw=0.8)
    axs[1].axvline(0, color=V.AXIS, lw=0.8)
    axs[1].text(-0.01, -0.85, " non-inferiority margin -0.01", fontsize=5.8, color=V.INK2, va="center")
    axs[1].set_ylim(-1.2, len(order) - 0.5)
    axs[1].xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    axs[1].set_xlabel("Clean AUROC minus plain fine-tuning")
    for a in axs:
        a.grid(axis="y", visible=False)
    legend_for(fig, sorted(set(d.model), key=lambda m: V.MODEL_ORDER.index(m) if m in V.MODEL_ORDER else 99),
               loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.subplots_adjust(bottom=0.33, wspace=0.12)
    p = V.save(fig, out, "fig12_stage2_ccft", wm)
    note("fig12_stage2_ccft", "Tahap 2: CE pada EM held-out dan non-inferioritas AUROC bersih per resep (titik = seed)", "H5 / RQ4")
    return p


def fig_training(train_dirs, out, wm):
    logs = []
    for d in train_dirs:
        f = Path(d) / "train_log.json"
        if f.exists():
            j = json.load(open(f))
            logs.append((Path(d).name, pd.DataFrame(j["log"])))
    if not logs:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(V.COL2 * 0.8, 1.8), sharey=True)
    for k, (name, lg) in enumerate(logs[:8]):
        c = V.SLOTS[k % 4] if k < 4 else V.MUTED
        axs[0].plot(lg.epoch, lg.val_clean, color=c, lw=1.0, label=name)
        axs[1].plot(lg.epoch, lg.val_corrupt, color=c, lw=1.0)
    axs[0].set_title("Fold 9, clean")
    axs[1].set_title("Fold 9, training-pool corruption")
    axs[0].set_ylabel("Macro AUROC")
    for a in axs:
        a.set_xlabel("Epoch")
    axs[0].legend(fontsize=5.5, loc="lower right")
    p = V.save(fig, out, "figS1_training_curves", wm)
    note("figS1_training_curves", "Kurva validasi tahap 2 (maks. 8 run; lampiran)", "Lampiran / reproduktibilitas")
    return p


def tables(runs, out):
    parts = [t for t in (mce_table(runs, "P"), mce_table(runs, "R")) if t is not None]
    if not parts:
        return None
    t = pd.concat(parts)
    t = t[~((t.model == "baseline") & (t.setting == "R"))]   # baseline exists once (trained in P)
    t.loc[t.model == "baseline", "setting"] = "--"
    t.to_csv(Path(out) / "table_main.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{Clean performance and robustness. Foundation models: frozen encoder + linear probe; ResNet1D: trained from scratch, mean of 3 seeds (mCE reference). ECE is temperature-scaled on clean fold 9 (-- = not applicable).}",
             r"\label{tab:main}", r"\begin{tabular}{llcccc}", r"\toprule",
             r"Model & Set. & AUROC$_\mathrm{clean}$ & mCE$\downarrow$ & Rel. drop$\downarrow$ & ECE$_\mathrm{core}\downarrow$ \\",
             r"\midrule"]
    for _, r in t.iterrows():
        fmt = lambda v, f: "--" if pd.isna(v) else format(v, f)
        lines.append(f"{V.style(r.model)['label']} & {r.setting} & {fmt(r.clean_auroc, '.3f')} & {fmt(r.mCE, '.2f')} & "
                     f"{fmt(r.mean_rel_drop, '.3f')} & {fmt(r.ece_core_mean, '.3f')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (Path(out) / "table_main.tex").write_text("\n".join(lines))
    note("table_main.tex / .csv", "Tabel utama: AUROC bersih, mCE, penurunan relatif, ECE rata-rata (P dan R); butuh paket LaTeX booktabs",
         "H1, H2, H3")
    return Path(out) / "table_main.tex"


def main(a):
    V.setup()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.runs)
    print(f"{len(runs)} result folders:", [r.tag for r in runs])
    if runs and a.n_boot > 0:
        add_ci([r for r in runs if r.recipe is None], a.n_boot, out / "ci_cache.csv")
    made = [fig_protocol(out, a.watermark)]
    if a.ptbxl and a.nstdb:
        made.append(fig_example_traces(out, a.watermark, a.ptbxl, a.nstdb, a.ecg_id))
    for f in (fig_eff_snr, fig_auroc_curves, fig_mce, fig_calibration, fig_operating_point,
              fig_perclass, fig_representation, fig_leadloss):
        made.append(f(runs, out, a.watermark))
    made.append(fig_auroc_curves(runs, out, a.watermark, name="fig04p_auroc_vs_snr_P",
                                 shows="Versi paper: AUROC makro terhadap SNR, setelan P saja (satu baris)",
                                 supports="RQ1, H1", only=("P",)))
    made.append(fig_calibration(runs, out, a.watermark, setting="P", fam="em", rel_sev=5, rel_par="0",
                                name="fig06p_calibration_P"))
    made.append(fig_natural(runs, out, a.watermark, max(a.n_boot, 200)))
    made.append(fig_stage2(runs, out, a.watermark))
    made.append(fig_training(a.runs_train or [], out, a.watermark))
    made.append(tables(runs, out))
    with open(out / "INDEX.md", "w") as fh:
        fh.write("# Indeks gambar dan tabel\n\n| Berkas | Isi | Mendukung |\n|---|---|---|\n")
        for n, s, sup in INDEX:
            fh.write(f"| {n} | {s} | {sup} |\n")
    print("written:", [str(m) for m in made if m])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--runs_train", nargs="*", default=[])
    ap.add_argument("--ptbxl")
    ap.add_argument("--nstdb")
    ap.add_argument("--ecg_id", type=int, default=-1)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--watermark", default="")
    ap.add_argument("--out", default="figures")
    main(ap.parse_args())
