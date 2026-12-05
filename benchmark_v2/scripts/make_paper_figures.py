#!/usr/bin/env python
"""Publication Figures 2-4 for the Proteins manuscript.

  Figure2_synthetic_slices.png  XY/XZ slices of one test phantom, all methods (main condition)
  Figure3_real_slices.png       XY/XZ slices of experimental tomogram TS_99_9
  Figure4_fsc.png               FSC vs ground truth, wedge FSC, wedge-FSC area per phantom

Run from the repository root after run_synthetic.py (metrics step) and run_real.py:
    python scripts/make_paper_figures.py [--seed 9000] [--out results/paper_figures]
Real-data reconstructions from the synthetic-to-real test are found automatically
(any *.mrc under results/real whose path contains 'sim2real'); pass --sim2real DIR to override.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubench import metrics as M               # noqa: E402
from cubench.realdata import read_mrc          # noqa: E402

import matplotlib                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titlelocation": "left",
})

SHORT = {"WBP": "WBP", "SIRT": "SIRT", "TV": "TV", "IsoNet": "IsoNet", "DeepDeWedge": "DDW",
         "CryoUnroll-SS-paper": "CU-paper SS", "CryoUnroll-SS-large": "CU-large SS",
         "CryoUnroll-paper": "CU-paper sup.", "CryoUnroll-large": "CU-large sup."}
SHORT2 = {"DeepDeWedge": "Deep-\nDeWedge", "CryoUnroll-SS-paper": "CU-paper\nself-sup.",
          "CryoUnroll-SS-large": "CU-large\nself-sup.", "CryoUnroll-paper": "CU-paper\nsupervised",
          "CryoUnroll-large": "CU-large\nsupervised"}
LABEL = {"WBP": "WBP", "SIRT": "SIRT", "TV": "TV", "IsoNet": "IsoNet", "DeepDeWedge": "DeepDeWedge",
         "CryoUnroll-SS-paper": "CryoUnroll-paper\nself-supervised",
         "CryoUnroll-SS-large": "CryoUnroll-large\nself-supervised",
         "CryoUnroll-paper": "CryoUnroll-paper\nsupervised",
         "CryoUnroll-large": "CryoUnroll-large\nsupervised"}
# comparators in muted Okabe-Ito hues; CryoUnroll variants share vermillion, told apart by line style
COL = {"WBP": "#999999", "SIRT": "#BBBBBB", "TV": "#56B4E9", "IsoNet": "#E69F00",
       "DeepDeWedge": "#CC79A7", "CryoUnroll-SS-paper": "#D55E00", "CryoUnroll-SS-large": "#D55E00",
       "CryoUnroll-paper": "#D55E00", "CryoUnroll-large": "#D55E00"}
LS = {"CryoUnroll-SS-paper": ":", "CryoUnroll-SS-large": (0, (1, 3)), "CryoUnroll-paper": "--",
      "CryoUnroll-large": "-"}
SYN_ORDER = ["WBP", "SIRT", "TV", "IsoNet", "DeepDeWedge", "CryoUnroll-SS-paper",
             "CryoUnroll-paper", "CryoUnroll-large"]
FSC_ORDER = ["WBP", "TV", "IsoNet", "DeepDeWedge", "CryoUnroll-SS-paper", "CryoUnroll-paper",
             "CryoUnroll-large"]


def letter(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


def scalebar(ax, px, label, shape):
    h, w = shape
    x0, y0 = w * 0.06, h * 0.92
    ax.plot([x0, x0 + px], [y0, y0], color="white", lw=2, solid_capstyle="butt")
    ax.text(x0 + px + w * 0.03, y0, label, color="white", fontsize=7, ha="left", va="center")


def slab(v, axis, half=2):
    c = v.shape[axis] // 2
    return np.take(v, range(c - half, c + half + 1), axis=axis).mean(axis)


def slices_grid(vols, path, bar_px, bar_label, ref=None, width=7.2, common=False):
    n = len(vols)
    nz, ny, nx = vols[0][1].shape
    fig, axs = plt.subplots(2, n, figsize=(width, width / n * (1 + nz / ny) + 0.55),
                            gridspec_kw={"height_ratios": [ny, nz], "hspace": 0.04, "wspace": 0.04})
    lohi = None
    for j, (lab, v) in enumerate(vols):
        if ref is not None and not lab.startswith("Ground"):
            v = M.affine_fit(v, ref)
        xy, xz = slab(v, 0), slab(v, 1)
        if not common or lohi is None:
            cy, cx = xy.shape[0] // 8, xy.shape[1] // 8
            core = xy[cy:-cy, cx:-cx]
            lohi = np.percentile(core, [1, 99.5])
            if lohi[1] <= lohi[0]:
                lohi = (core.min(), core.max() + 1e-6)
            nzv, nyv, nxv = v.shape
            c3 = v[:, nyv // 8:-nyv // 8, nxv // 8:-nxv // 8]
            edge = np.concatenate([v[:, :, :nxv // 8].ravel(), v[:, :, -nxv // 8:].ravel()])
            print(f"  {lab.replace(chr(10), ' '):38s} centre SD {c3.std():.4g}  zero-fraction {np.mean(c3 == 0):.3f}"
                  f" | edge SD {edge.std():.4g}  zero-fraction {np.mean(edge == 0):.3f}")
        for i, im in enumerate((xy, xz)):
            axs[i, j].imshow(im, cmap="gray", vmin=lohi[0], vmax=lohi[1], interpolation="nearest")
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            for sp in axs[i, j].spines.values():
                sp.set_visible(False)
        axs[0, j].set_title(lab, fontsize=7, loc="center", va="bottom")
    axs[0, 0].set_ylabel("XY (central)", fontsize=7)
    axs[1, 0].set_ylabel("XZ\n(Z = beam)", fontsize=7)
    scalebar(axs[0, 0], bar_px, bar_label, (ny, nx))
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig2(scfg, out, seed):
    sd = Path(scfg["out_dir"])
    gt = read_mrc(Path(scfg["data_dir"]) / "gt" / f"phantom_{seed}.mrc")[0]
    vols = [("Ground\ntruth", gt)]
    for m in SYN_ORDER:
        p = sd / "recs" / "main" / m / f"phantom_{seed}.mrc"
        if p.exists():
            vols.append((SHORT2.get(m, m), read_mrc(p)[0]))
        else:
            print("missing", p)
    # every reconstruction affine-fitted to the ground truth and shown on the ground truth's grey scale
    slices_grid(vols, out / "Figure2_synthetic_slices.png", 20, "20 nm", ref=gt, common=True)


def fig3(rcfg, out, sim2real_dir):
    rd = Path(rcfg["out_dir"])
    base = rd / "recs" / "inrange"
    vols = []
    for m in ["WBP", "TV", "CryoUnroll-SS-paper"]:
        fs = sorted((base / m).glob("*.mrc")) if (base / m).exists() else []
        if fs:
            vols.append((SHORT2.get(m, m), read_mrc(fs[0])[0]))
        else:
            print("missing real reconstruction for", m, "in", base / m)
    cand = sorted(Path(sim2real_dir).rglob("*.mrc")) if sim2real_dir else \
        sorted(p for p in rd.rglob("*.mrc") if "sim2real" in str(p))
    print("sim2real files found:", [str(p) for p in cand])
    for tag, lab in (("paper", "CU-paper\nsynthetic-trained"),
                     ("large", "CU-large\nsynthetic-trained")):
        hit = [p for p in cand if tag in p.name.lower() or tag in p.parent.name.lower()]
        hit = [p for p in hit if "wedge" not in str(p).lower() and "inrange" not in str(p).lower()] or hit
        if hit:
            vols.append((lab, read_mrc(hit[0])[0]))
            print(f"  using {hit[0]} for {tag}")
    if not vols:
        print("no real reconstructions found; Figure 3 skipped")
        return
    shp = vols[0][1].shape
    vols = [(l, v) for l, v in vols if v.shape == shp] or vols
    # no ground truth: each panel on its own 1-99.5 % range
    slices_grid(vols, out / "Figure3_real_slices.png", 100, "100 nm")


def fig4(scfg, out):
    import pandas as pd
    sd = Path(scfg["out_dir"])
    cz = np.load(sd / "fsc_curves.npz")
    df = pd.read_csv(sd / "metrics_per_phantom.csv")
    vox = scfg["phantom"]["voxel_nm"]
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.42)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, key, title in ((axs[0], "fsc", "All frequencies"),
                           (axs[1], "wedge_fsc", "Inside the missing wedge")):
        for m in FSC_ORDER:
            k = f"main|{m}|{key}"
            if k not in cz.files:
                continue
            c = np.asarray(cz[k], float)
            fr = np.asarray(cz[f"main|{m}|freq"][0], float) / vox
            mu, sdv = np.nanmean(c, 0), np.nanstd(c, 0)
            ax.fill_between(fr[1:], (mu - sdv)[1:], (mu + sdv)[1:], color=COL[m], alpha=0.15, lw=0)
            ax.plot(fr[1:], mu[1:], color=COL[m], ls=LS.get(m, "-"), lw=1.3 if m.startswith("Cryo") else 1.0,
                    label=LABEL[m].replace("\n", " "))
        ax.axhline(0.5, color="#777777", lw=0.6, ls=":")
        ax.set_xlim(0, 0.5 / vox); ax.set_ylim(-0.15, 1.02)
        ax.set_xlabel("Spatial frequency (1/nm)"); ax.set_title(title)
    axs[0].set_ylabel("Fourier shell correlation")
    axs[0].text(0.49 / vox, 0.52, "0.5", fontsize=7, color="#777777", ha="right", va="bottom")
    # C: wedge-FSC area per phantom
    ax = axs[2]
    g = df[df.condition == "main"]
    meths = [m for m in FSC_ORDER if m in set(g.method)]
    rng = np.random.default_rng(0)
    for i, m in enumerate(meths):
        y = g[g.method == m].sort_values("seed").wedge_fsc_auc.values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=9, color=COL[m], alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color="black", lw=1.2)
    ax.set_xticks(range(len(meths)))
    ax.set_xticklabels([SHORT[m] for m in meths], rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_ylabel("Wedge FSC area")
    ax.set_title("Wedge FSC area per phantom")
    ax.set_ylim(-0.02, 0.8); ax.margins(x=0.04)
    for a, s in zip(axs, "ABC"):
        letter(a, s)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.36, -0.30), fontsize=7)
    fig.savefig(out / "Figure4_fsc.png")
    plt.close(fig)
    print("wrote", out / "Figure4_fsc.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-config", default="configs/synthetic.yaml")
    ap.add_argument("--real-config", default="configs/real.yaml")
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--sim2real", default=None)
    ap.add_argument("--out", default="results/paper_figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    scfg = yaml.safe_load(open(a.synthetic_config))
    rcfg = yaml.safe_load(open(a.real_config))
    for f, args in ((fig2, (scfg, out, a.seed)), (fig4, (scfg, out)), (fig3, (rcfg, out, a.sim2real))):
        try:
            f(*args)
        except Exception as e:                  # keep going so the other figures are still made
            print(f"{f.__name__} failed: {e!r}")


if __name__ == "__main__":
    main()
