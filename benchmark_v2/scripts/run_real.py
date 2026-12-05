#!/usr/bin/env python
"""Real-data benchmark (no ground truth).

Steps:
  prepare    align (IMOD .xf), bin to target pixel size, normalise, make
             even/odd splits (frame split if provided, else alternate tilts)
  classical  WBP / SIRT / TV on the test run (timed) + inputs for external tools
  train      self-supervised CryoUnroll on the *training* runs only:
             (a) full tilt range, (b) restricted range for the wedge test
  cryounroll reconstruct the test run (timed)
  external   cryoCARE / IsoNet / DeepDeWedge / ICON on the test run
  wedgetest  missing-wedge cross-validation: every method reconstructs from
             |theta| <= theta_cut tilts of one split; its re-projections at the
             withheld |theta| > theta_cut tilts are compared (FRC) with the
             measured images of the other split.  Also the in-range variant.
  summary    tables (csv) for the manuscript

  python scripts/run_real.py --config configs/real.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubench import metrics as M                                 # noqa: E402
from cubench import realdata as R                                # noqa: E402
from cubench.external import match_orientation, run_tool, write_tlt  # noqa: E402

STEPS = ["prepare", "classical", "train", "cryounroll", "external", "wedgetest", "summary"]
TOOLNAME = {"cryocare": "cryoCARE", "isonet": "IsoNet", "deepdewedge": "DeepDeWedge", "icon": "ICON"}


def runs_from_cfg(cfg):
    if cfg["source"] == "portal":
        man = Path(cfg["data_dir"]) / "raw" / "manifest.json"
        if not man.exists():
            sys.exit("run scripts/download_real.py first")
        return json.loads(man.read_text())
    return cfg["local"]["runs"]


def pdir(cfg, run):
    return Path(cfg["data_dir"]) / "prepared" / run


def load_prepared(cfg, run):
    d = pdir(cfg, run)
    out = json.loads((d / "meta.json").read_text())
    for k in ("full", "even", "odd"):
        out[k] = R.read_mrc(d / f"{k}.mrc")[0]
    out["angles"] = np.array(out["angles"])
    out["angles_even"] = np.array(out["angles_even"])
    out["angles_odd"] = np.array(out["angles_odd"])
    return out


# ------------------------------------------------------------------ prepare
def step_prepare(cfg, log):
    for r in runs_from_cfg(cfg):
        d = pdir(cfg, r["name"])
        if (d / "meta.json").exists():
            continue
        raw, _ = R.read_mrc(r["stack"])
        ang = R.read_tlt(r["tlt"])
        xf = R.read_xf(r["xf"]) if r.get("xf") else None
        if raw.shape[0] != len(ang) or (xf is not None and len(xf[0]) != len(ang)):
            sys.exit(f"{r['name']}: {raw.shape[0]} images, {len(ang)} angles, "
                     f"{None if xf is None else len(xf[0])} xf lines - inconsistent")
        hp = dict(highpass_sigma_px=cfg.get("highpass_sigma_px", 0.0), taper_px=cfg.get("edge_taper_px", 0))
        full, a_sorted, pix = R.prepare_stack(raw, ang, xf, r["pixel_A"], cfg["target_pixel_A"], **hp)
        split = cfg["split"]
        if split in ("auto", "frames") and r.get("even") and r.get("odd"):
            ev, _, _ = R.prepare_stack(R.read_mrc(r["even"])[0], ang, xf, r["pixel_A"], cfg["target_pixel_A"], **hp)
            od, _, _ = R.prepare_stack(R.read_mrc(r["odd"])[0], ang, xf, r["pixel_A"], cfg["target_pixel_A"], **hp)
            ae = ao = a_sorted
            used = "frames"
        else:
            if split == "frames":
                sys.exit(f"{r['name']}: split=frames but no even/odd stacks given")
            ev, ae, od, ao = R.tilt_split(full, a_sorted)
            used = "tilts"
        nz = int(round(cfg["thickness_nm"] * 10 / pix)) // 2 * 2
        for k, a in (("full", full), ("even", ev), ("odd", od)):
            R.write_mrc(d / f"{k}.mrc", a, pix)
        meta = {"name": r["name"], "pixel_A": pix, "nz": nz, "split": used,
                "angles": a_sorted.tolist(), "angles_even": list(map(float, ae)),
                "angles_odd": list(map(float, ao))}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        log(f"prepared {r['name']}: {full.shape} @ {pix:.2f} A, nz={nz}, split={used}")


def split_runs(cfg):
    names = [r["name"] for r in runs_from_cfg(cfg)]
    test = names[cfg["test_run"]]
    train = [n for n in names if n != test]
    if not train:
        print("WARNING: only one run - CryoUnroll is trained on the test run itself "
              "(self-supervised); held-out tilts are still never used.")
        train = [test]
    return train, test


def rdir(cfg, cond, method):
    return Path(cfg["out_dir"]) / "recs" / cond / method


class Timing:
    def __init__(self, path):
        self.p = Path(path)
        self.d = json.loads(self.p.read_text()) if self.p.exists() else {}

    def add(self, cond, method, key, v):
        self.d.setdefault(cond, {}).setdefault(method, {})[key] = v
        self.p.parent.mkdir(parents=True, exist_ok=True)
        self.p.write_text(json.dumps(self.d, indent=1))


# ------------------------------------------------- conditions / inputs
def conditions(cfg, T):
    """Return dict cond -> (input stack, input angles, target stack, target angles).
    full     : all tilts of the full-dose data (visual comparison, runtime)
    wedge    : one split, |theta|<=cut  -> targets: other split, |theta|>cut
    inrange  : one split, all tilts     -> targets: other split, all tilts
    """
    cut = cfg["wedge_test"]["theta_cut"]
    ii, it = R.wedge_test_split(T["angles_even"], T["angles_odd"], cut)
    return {
        "full": (T["full"], T["angles"], None, None),
        "wedge": (T["even"][ii], T["angles_even"][ii], T["odd"][it], T["angles_odd"][it]),
        "inrange": (T["even"], T["angles_even"], T["odd"], T["angles_odd"]),
    }


def _halves(stack, ang):
    i = np.arange(len(ang))
    return stack[i % 2 == 0], ang[i % 2 == 0], stack[i % 2 == 1], ang[i % 2 == 1]


# ---------------------------------------------------------------- classical
def step_classical(cfg, log, timing):
    from cubench import classical as C
    dev = cfg["device"]
    _, test = split_runs(cfg)
    T = load_prepared(cfg, test)
    for cond, (y, ang, _, _) in conditions(cfg, T).items():
        for name, fn, kw in (("WBP", C.wbp, cfg["classical"]["wbp"]),
                             ("SIRT", C.sirt, cfg["classical"]["sirt"]),
                             ("TV", C.tv_pdhg, cfg["classical"]["tv"])):
            out = rdir(cfg, cond, name) / f"{test}.mrc"
            if out.exists():
                continue
            rec, secs = C.timed(fn, y, ang, T["nz"], device=dev, **kw)
            R.write_mrc(out, rec, T["pixel_A"])
            timing.add(cond, name, "reconstruct_s", secs)
        # inputs for external tools: WBP of the input and of its two halves
        d = Path(cfg["out_dir"]) / "tool_inputs" / cond
        if not (d / "wbp_odd.mrc").exists():
            e, ae, o, ao = _halves(y, ang)
            R.write_mrc(d / "wbp_full.mrc", C.wbp(y, ang, T["nz"], device=dev, **cfg["classical"]["wbp"]), T["pixel_A"])
            R.write_mrc(d / "wbp_even.mrc", C.wbp(e, ae, T["nz"], device=dev, **cfg["classical"]["wbp"]), T["pixel_A"])
            R.write_mrc(d / "wbp_odd.mrc", C.wbp(o, ao, T["nz"], device=dev, **cfg["classical"]["wbp"]), T["pixel_A"])
            R.write_mrc(d / "stack.mrc", y, T["pixel_A"])
            write_tlt(d / "stack.tlt", ang)
        log(f"classical done: {cond}")


# -------------------------------------------------------------------- train
def step_train(cfg, log, timing):
    from cubench.train import train_self_supervised
    train, _ = split_runs(cfg)
    cut = cfg["wedge_test"]["theta_cut"]
    ss = cfg["cryounroll"]["self_supervised"]
    data = [load_prepared(cfg, n) for n in train]
    for cond in ("full", "wedge"):
        tomos = []
        for T in data:
            ke = np.abs(T["angles_even"]) <= cut + 1e-6 if cond == "wedge" else slice(None)
            ko = np.abs(T["angles_odd"]) <= cut + 1e-6 if cond == "wedge" else slice(None)
            tomos.append({"even": T["even"][ke], "odd": T["odd"][ko],
                          "angles_even": T["angles_even"][ke], "angles_odd": T["angles_odd"][ko],
                          "nz": T["nz"]})
        for var in cfg["cryounroll"]["variants"]:
            d = Path(cfg["out_dir"]) / "models" / cond / f"CryoUnroll-SS-{var}"
            if (d / "model.pt").exists():
                continue
            _, info = train_self_supervised(tomos, d, variant=var, nonneg=False,
                                            device=cfg["device"], seed=cfg["seed"],
                                            z_margin=cfg["cryounroll"].get("z_margin", 0),
                                            det_mask_in_model=cfg["cryounroll"].get("det_mask_in_model", False),
                                            **ss)
            timing.add(cond, f"CryoUnroll-SS-{var}", "train_s", info["train_seconds"])
            log(f"trained CryoUnroll-SS-{var} ({cond}) in {info['train_seconds']:.0f}s")


# --------------------------------------------------------------- cryounroll
def step_cryounroll(cfg, log, timing):
    import torch
    from cubench.model import CryoUnroll
    dev = cfg["device"]
    _, test = split_runs(cfg)
    T = load_prepared(cfg, test)
    for cond, (y, ang, _, _) in conditions(cfg, T).items():
        mcond = "wedge" if cond == "wedge" else "full"
        for var in cfg["cryounroll"]["variants"]:
            name = f"CryoUnroll-SS-{var}"
            mp = Path(cfg["out_dir"]) / "models" / mcond / name / "model.pt"
            out = rdir(cfg, cond, name) / f"{test}.mrc"
            if out.exists() or not mp.exists():
                continue
            model = CryoUnroll(variant=var, nonneg=False,
                               z_margin=cfg["cryounroll"].get("z_margin", 0)).to(dev)
            model.load_state_dict(torch.load(mp, map_location=dev))
            model.eval()
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            rec = model.reconstruct(y, ang, T["nz"], device=dev,
                                    use_det_mask=cfg["cryounroll"].get("det_mask_in_model", False))
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            timing.add(cond, name, "reconstruct_s", time.perf_counter() - t0)
            R.write_mrc(out, rec, T["pixel_A"])
        log(f"CryoUnroll done: {cond}")


# ----------------------------------------------------------------- external
def step_external(cfg, ext, log, timing, dry_run=False):
    _, test = split_runs(cfg)
    T = load_prepared(cfg, test)
    ny = T["full"].shape[1]
    for cond, (y, ang, _, _) in conditions(cfg, T).items():
        d = (Path(cfg["out_dir"]) / "tool_inputs" / cond).resolve()
        for tool in cfg["external"]["tools"]:
            name = TOOLNAME[tool]
            out = rdir(cfg, cond, name) / f"{test}.mrc"
            if out.exists():
                continue
            work = (Path(cfg["out_dir"]) / "external_work" / cond / tool).resolve()
            ctx = dict(work=str(work), gpu=cfg["gpu"], name=test, full=str(d / "wbp_full.mrc"),
                       even=str(d / "wbp_even.mrc"), odd=str(d / "wbp_odd.mrc"),
                       stack=str(d / "stack.mrc"), tlt=str(d / "stack.tlt"), pix=T["pixel_A"],
                       tmin=float(np.min(ang)), tmax=float(np.max(ang)), mw=int(round(180 - (np.max(ang) - np.min(ang)))), nz=T["nz"],
                       ny_minus1=ny - 1, out=str(work / "output.mrc"))
            vol, secs = run_tool(tool, ext[tool], ctx, dry_run=dry_run, log=log)
            if vol is None:
                continue
            vol, k, c = match_orientation(vol, R.read_mrc(d / "wbp_full.mrc")[0], log=log)
            R.write_mrc(out, vol, T["pixel_A"])
            timing.add(cond, name, "total_s", secs)
        log(f"external done: {cond}")


# ---------------------------------------------------------------- wedge test
def step_wedgetest(cfg, log):
    import torch
    from cubench.geometry_torch import get_operator
    _, test = split_runs(cfg)
    T = load_prepared(cfg, test)
    fmax = cfg["wedge_test"]["frc_fmax"]
    dev = cfg["device"] if torch.cuda.is_available() else "cpu"
    rows, curves = [], {}
    for cond in ("wedge", "inrange"):
        _, _, tgt, tang = conditions(cfg, T)[cond]
        nu = tgt.shape[-1]
        op = get_operator(tang, T["nz"], nu, device=dev)
        valid = op.detector_mask().cpu().numpy()
        base = Path(cfg["out_dir"]) / "recs" / cond
        for mdir in sorted(base.iterdir()) if base.exists() else []:
            p = mdir / f"{test}.mrc"
            if not p.exists():
                continue
            vol = R.read_mrc(p)[0]
            with torch.no_grad():
                rp = op.forward(torch.as_tensor(vol, device=dev)).cpu().numpy()
            aucs, nccs, f, cv = M.heldout_projection_scores(rp, tgt, valid, fmax)
            curves[f"{cond}|{mdir.name}"] = cv
            for a, A_, n in zip(tang, aucs, nccs):
                rows.append({"condition": cond, "method": mdir.name, "angle": float(a),
                             "frc_auc": float(A_), "ncc": float(n)})
        log(f"held-out projection test done: {cond}")
    import pandas as pd
    out = Path(cfg["out_dir"])
    pd.DataFrame(rows).to_csv(out / "heldout_per_tilt.csv", index=False)
    np.savez_compressed(out / "heldout_frc_curves.npz", freq=f, **curves)


def step_summary(cfg, log):
    import pandas as pd
    out = Path(cfg["out_dir"])
    df = pd.read_csv(out / "heldout_per_tilt.csv")
    ref = "CryoUnroll-SS-paper"
    rows = []
    for (cond, meth), g in df.groupby(["condition", "method"]):
        r = {"condition": cond, "method": meth, "n_tilts": len(g),
             "frc_auc_mean": g.frc_auc.mean(), "frc_auc_sd": g.frc_auc.std(),
             "ncc_mean": g.ncc.mean(), "ncc_sd": g.ncc.std()}
        gr = df[(df.condition == cond) & (df.method == ref)].sort_values("angle")
        gm = g.sort_values("angle")
        if meth != ref and len(gr) == len(gm):
            r["p_vs_cryounroll_frc"] = M.paired_test(gm.frc_auc.values, gr.frc_auc.values)
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(out / "heldout_summary.csv", index=False)
    log("\n" + s.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--external-config", default="configs/external.yaml")
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    ext = yaml.safe_load(open(a.external_config))
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    logf = open(Path(cfg["out_dir"]) / "run.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    timing = Timing(Path(cfg["out_dir"]) / "timing.json")
    if "prepare" in a.steps: step_prepare(cfg, log)
    if "classical" in a.steps: step_classical(cfg, log, timing)
    if "train" in a.steps: step_train(cfg, log, timing)
    if "cryounroll" in a.steps: step_cryounroll(cfg, log, timing)
    if "external" in a.steps: step_external(cfg, ext, log, timing, a.dry_run)
    if "wedgetest" in a.steps: step_wedgetest(cfg, log)
    if "summary" in a.steps: step_summary(cfg, log)


if __name__ == "__main__":
    main()
