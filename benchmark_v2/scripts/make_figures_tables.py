#!/usr/bin/env python
"""Aggregate results into manuscript tables, figures and a values file.

Outputs (results/manuscript/):
  table_synthetic_<cond>.csv / .md / .tex   mean +/- SD over test phantoms,
                                            Wilcoxon p vs CryoUnroll
  table_real_heldout.csv / .md / .tex       held-out projection FRC/NCC
  table_runtime.csv / .md                   seconds per tomogram, same GPU
  fig1_synthetic_slices.png/.pdf            XY and XZ slices, all methods
  fig2_synthetic_fsc.png/.pdf               FSC, wedge-FSC, Z/X cone FSC
  fig3_conditions.png/.pdf                  PCC / wedge-FSC across conditions
  fig4_real_slices.png/.pdf                 real tomogram, all methods
  fig5_real_heldout.png/.pdf                FRC of held-out tilts vs angle
  manuscript_values.json                    every number quoted in the text
Run after run_synthetic.py and run_real.py.  Missing parts are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubench import metrics as M               # noqa: E402
from cubench.realdata import read_mrc          # noqa: E402

ORDER = ["WBP", "SIRT", "TV", "cryoCARE", "IsoNet", "DeepDeWedge", "ICON",
         "CryoUnroll-paper", "CryoUnroll-large", "CryoUnroll-SS-paper", "CryoUnroll-SS-large"]
# Okabe-Ito (colour-blind safe); CryoUnroll variants share one hue and are
# distinguished by line style (secondary encoding)
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#CC79A7", "#D55E00"]
STYLE = {"WBP": (OI[0], "-"), "SIRT": (OI[2], "-"), "TV": (OI[5], "-"), "cryoCARE": (OI[3], "-"),
         "IsoNet": (OI[1], "-"), "DeepDeWedge": (OI[6], "-"), "ICON": ("#7F7F7F", "-"),
         "CryoUnroll-paper": (OI[7], "-"), "CryoUnroll-large": (OI[7], "--"),
         "CryoUnroll-SS-paper": (OI[7], ":"), "CryoUnroll-SS-large": (OI[7], "-.")}
METRICS = [("pcc", "PCC", 3), ("snr_linear", "SNR (ratio)", 2), ("psnr_db", "PSNR (dB)", 1),
           ("ssim", "SSIM", 3), ("fsc05_res_nm", "Res. FSC=0.5 (nm)", 1), ("fsc_auc", "FSC-AUC", 3),
           ("wedge_fsc_auc", "Wedge FSC-AUC", 3), ("anisotropy_z_over_x", "Z/X resolution", 2)]
REF = "CryoUnroll-paper"


def ordered(methods):
    return [m for m in ORDER if m in methods] + sorted(set(methods) - set(ORDER))


def fmt(m, s, d):
    return f"{m:.{d}f} ± {s:.{d}f}"


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")


def write_table(df, out, name, caption):
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(f"**{caption}**\n\n" + df.to_markdown(index=False) + "\n")
    (out / f"{name}.tex").write_text(df.to_latex(index=False, escape=True, caption=caption))


# ------------------------------------------------------------- synthetic
def synthetic(scfg, out, vals):
    import matplotlib.pyplot as plt
    import pandas as pd
    sd = Path(scfg["out_dir"])
    f = sd / "metrics_per_phantom.csv"
    if not f.exists():
        print("no synthetic metrics; skipping")
        return
    df = pd.read_csv(f)
    timing = json.loads((sd / "timing.json").read_text()) if (sd / "timing.json").exists() else {}
    for cond, g in df.groupby("condition"):
        rows = []
        ref = g[g.method == REF].sort_values("seed")
        for meth in ordered(g.method.unique()):
            gm = g[g.method == meth].sort_values("seed")
            r = {"Method": meth, "n": len(gm)}
            for k, lab, d in METRICS:
                r[lab] = fmt(gm[k].mean(), gm[k].std(), d)
                vals[f"synth.{cond}.{meth}.{k}.mean"] = round(float(gm[k].mean()), d + 1)
                vals[f"synth.{cond}.{meth}.{k}.sd"] = round(float(gm[k].std()), d + 1)
                if meth != REF and len(ref) == len(gm) and len(gm) >= 5:
                    p = M.paired_test(gm[k].values, ref[k].values)
                    vals[f"synth.{cond}.{meth}.{k}.p_vs_ref"] = p
            if meth != REF and len(ref) == len(gm) and len(gm) >= 5:
                r["p (PCC vs CryoUnroll)"] = f"{M.paired_test(gm.pcc.values, ref.pcc.values):.3g}"
            rows.append(r)
        write_table(pd.DataFrame(rows), out, f"table_synthetic_{cond}",
                    f"Synthetic benchmark, condition '{cond}' (mean ± SD over {g.seed.nunique()} held-out phantoms)")
    # runtime table
    rows = []
    for cond, d in timing.items():
        for meth, t in d.items():
            r = {"Condition": cond, "Method": meth}
            for k, v in t.items():
                r[k] = f"{np.mean(v):.2f} ± {np.std(v):.2f}" if isinstance(v, list) else f"{v:.1f}"
                vals[f"synth.{cond}.{meth}.{k}.mean"] = float(np.mean(v))
            rows.append(r)
    if rows:
        env = json.loads((sd / "environment.json").read_text()) if (sd / "environment.json").exists() else {}
        write_table(pd.DataFrame(rows), out, "table_runtime_synthetic",
                    f"Wall-clock time (s) per test tomogram on {env.get('gpu', 'the same GPU')}")
        vals["hardware"] = env
    # Figure: FSC curves (main)
    cz = np.load(sd / "fsc_curves.npz") if (sd / "fsc_curves.npz").exists() else None
    if cz is not None:
        fig, axs = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
        for ax, key, title in zip(axs, ["fsc", "wedge_fsc", "fsc_z", "fsc_x"],
                                  ["FSC vs ground truth", "FSC inside missing wedge",
                                   "Cone FSC along Z (beam)", "Cone FSC along X"]):
            for meth in ordered({k.split("|")[1] for k in cz.files if k.startswith("main|")}):
                if f"main|{meth}|{key}" not in cz.files:
                    continue
                c = np.nanmean(cz[f"main|{meth}|{key}"], 0)
                fr = cz[f"main|{meth}|freq"][0]
                col, ls = STYLE.get(meth, ("#444", "-"))
                ax.plot(fr, c, color=col, ls=ls, lw=1.6, label=meth)
            ax.axhline(0.5, color="#999", lw=0.8, ls=":")
            ax.set_title(title, fontsize=10); ax.set_xlabel("Spatial frequency (1/voxel)")
            ax.set_xlim(0, 0.5); ax.grid(alpha=0.2)
        axs[0].set_ylabel("Correlation"); axs[-1].legend(fontsize=7, frameon=False, loc="upper right")
        save(fig, out, "fig2_synthetic_fsc"); plt.close(fig)
    # Figure: slices of one test phantom, main condition
    seed = sorted(df.seed.unique())[0]
    meths = ordered(df[df.condition == "main"].method.unique())
    gt = read_mrc(Path(scfg["data_dir"]) / "gt" / f"phantom_{seed}.mrc")[0]
    vols = [("Ground truth", gt)] + [(m, read_mrc(sd / "recs" / "main" / m / f"phantom_{seed}.mrc")[0])
                                     for m in meths if (sd / "recs" / "main" / m / f"phantom_{seed}.mrc").exists()]
    _slices_figure(vols, out, "fig1_synthetic_slices", ref=gt)
    # Figure: across conditions
    conds = [c for c in scfg["conditions"] if c in df.condition.unique()]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, k, lab in zip(axs, ["pcc", "wedge_fsc_auc"], ["PCC", "Wedge FSC-AUC"]):
        for meth in ordered(df.method.unique()):
            ys = [df[(df.condition == c) & (df.method == meth)][k] for c in conds]
            if not all(len(y) for y in ys):
                continue
            col, ls = STYLE.get(meth, ("#444", "-"))
            ax.errorbar(range(len(conds)), [y.mean() for y in ys], [y.std() for y in ys],
                        color=col, ls=ls, marker="o", ms=4, lw=1.4, capsize=2, label=meth)
        ax.set_xticks(range(len(conds)), conds); ax.set_ylabel(lab); ax.grid(alpha=0.2)
    axs[1].legend(fontsize=7, frameon=False)
    save(fig, out, "fig3_conditions"); plt.close(fig)


def _slices_figure(vols, out, name, ref=None):
    import matplotlib.pyplot as plt
    n = len(vols)
    nz, ny, nx = vols[0][1].shape
    fig, axs = plt.subplots(2, n, figsize=(1.9 * n, 1.9 * (1 + nz / ny) + 0.4),
                            gridspec_kw={"height_ratios": [ny, nz]})
    axs = np.atleast_2d(axs).reshape(2, n)
    for j, (lab, v) in enumerate(vols):
        if ref is not None and lab != "Ground truth":
            v = M.affine_fit(v, ref)
        xy = v[nz // 2 - 2:nz // 2 + 3].mean(0)
        xz = v[:, ny // 2 - 2:ny // 2 + 3].mean(1)
        lo, hi = np.percentile(xy, [1, 99.5])
        axs[0, j].imshow(xy, cmap="gray", vmin=lo, vmax=hi)
        axs[1, j].imshow(xz, cmap="gray", vmin=lo, vmax=hi)
        axs[0, j].set_title(lab, fontsize=8)
        for a in axs[:, j]:
            a.set_xticks([]); a.set_yticks([])
    axs[0, 0].set_ylabel("XY", fontsize=8); axs[1, 0].set_ylabel("XZ", fontsize=8)
    fig.tight_layout()
    save(fig, out, name)
    plt.close(fig)


# ----------------------------------------------------------------- real
def real(rcfg, out, vals):
    import matplotlib.pyplot as plt
    import pandas as pd
    rd = Path(rcfg["out_dir"])
    f = rd / "heldout_summary.csv"
    if f.exists():
        s = pd.read_csv(f)
        rows = []
        for _, r in s.iterrows():
            rows.append({"Test": r.condition, "Method": r.method, "Held-out tilts": int(r.n_tilts),
                         "FRC-AUC": fmt(r.frc_auc_mean, r.frc_auc_sd, 3),
                         "NCC": fmt(r.ncc_mean, r.ncc_sd, 3),
                         "p vs CryoUnroll": "" if pd.isna(r.get("p_vs_cryounroll_frc", np.nan))
                         else f"{r.p_vs_cryounroll_frc:.3g}"})
            for k in ("frc_auc_mean", "frc_auc_sd", "ncc_mean", "ncc_sd", "p_vs_cryounroll_frc"):
                if k in r and not pd.isna(r[k]):
                    vals[f"real.{r.condition}.{r.method}.{k}"] = float(r[k])
        write_table(pd.DataFrame(rows), out, "table_real_heldout",
                    "Real data: agreement of re-projections with measured, withheld tilt images")
        d = pd.read_csv(rd / "heldout_per_tilt.csv")
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for meth in ordered(d[d.condition == "wedge"].method.unique()):
            g = d[(d.condition == "wedge") & (d.method == meth)].sort_values("angle")
            col, ls = STYLE.get(meth, ("#444", "-"))
            ax.plot(g.angle, g.frc_auc, color=col, ls=ls, marker="o", ms=4, lw=1.4, label=meth)
        ax.set_xlabel("Withheld tilt angle (°)"); ax.set_ylabel("FRC-AUC vs measured image")
        ax.grid(alpha=0.2); ax.legend(fontsize=7, frameon=False)
        save(fig, out, "fig5_real_heldout"); plt.close(fig)
    t = rd / "timing.json"
    if t.exists():
        rows = []
        for cond, dd in json.loads(t.read_text()).items():
            for meth, tt in dd.items():
                for k, v in tt.items():
                    rows.append({"Condition": cond, "Method": meth, "Measure": k, "Seconds": round(v, 1)})
                    vals[f"real.{cond}.{meth}.{k}"] = float(v)
        write_table(pd.DataFrame(rows), out, "table_runtime_real", "Real data: wall-clock time (s)")
    base = rd / "recs" / "full"
    if base.exists():
        vols = []
        for meth in ordered([p.name for p in base.iterdir()]):
            fs = sorted((base / meth).glob("*.mrc"))
            if fs:
                vols.append((meth, read_mrc(fs[0])[0]))
        if vols:
            _slices_figure(vols, out, "fig4_real_slices")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-config", default="configs/synthetic.yaml")
    ap.add_argument("--real-config", default="configs/real.yaml")
    ap.add_argument("--out", default="results/manuscript")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vals = {}
    synthetic(yaml.safe_load(open(a.synthetic_config)), out, vals)
    real(yaml.safe_load(open(a.real_config)), out, vals)
    (out / "manuscript_values.json").write_text(json.dumps(vals, indent=1, default=float))
    print(f"wrote {len(vals)} values and tables/figures to {out}")


if __name__ == "__main__":
    main()
