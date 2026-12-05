#!/usr/bin/env python
"""Synthetic benchmark (exact ground truth).

Steps (run all, or a subset with --steps):
  generate   ground-truth phantoms + simulated tilt series (+ even/odd halves)
  classical  WBP, SIRT, TV-PDHG on the test phantoms (timed)
  train      CryoUnroll: supervised (per condition, per variant) and
             self-supervised (main condition)
  cryounroll reconstruct the test phantoms with the trained models (timed)
  external   cryoCARE / IsoNet / DeepDeWedge / ICON (main condition)
  metrics    ground-truth metrics for every method -> results/synthetic/*.csv

Example:
  python scripts/run_synthetic.py --config configs/synthetic.yaml
  python scripts/run_synthetic.py --steps external --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubench import metrics as M                      # noqa: E402
from cubench import phantoms                          # noqa: E402
from cubench.realdata import read_mrc, write_mrc      # noqa: E402

STEPS = ["generate", "classical", "train", "cryounroll", "external", "external_ds", "metrics"]


def angles_of(c):
    return np.arange(-c["tilt_max"], c["tilt_max"] + 1e-6, c["tilt_step"], dtype=np.float64)


def seeds(cfg, split):
    n = cfg["phantom"][f"n_{split}"]
    base = {"train": 1000, "val": 5000, "test": 9000}[split]
    return list(range(base, base + n))


def gt_path(cfg, s):
    return Path(cfg["data_dir"]) / "gt" / f"phantom_{s}.mrc"


def ts_path(cfg, cond, s, kind):          # kind: full/even/odd (tilt stacks) or wbp_full...
    return Path(cfg["data_dir"]) / cond / f"phantom_{s}_{kind}.mrc"


def rec_path(cfg, cond, method, s):
    return Path(cfg["out_dir"]) / "recs" / cond / method / f"phantom_{s}.mrc"


def load_gt(cfg, s):
    return read_mrc(gt_path(cfg, s))[0]


class Timing:
    def __init__(self, path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

    def add(self, cond, method, key, secs):
        self.d.setdefault(cond, {}).setdefault(method, {}).setdefault(key, []).append(secs)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d, indent=1))


# ------------------------------------------------------------------ steps
def step_generate(cfg, log):
    shape = tuple(cfg["phantom"]["shape"])
    try:
        import torch
        from cubench.geometry_torch import TomoOperator
        dev = cfg["device"] if torch.cuda.is_available() else "cpu"

        def fwd(v, ang):
            op = TomoOperator(ang, v.shape[0], v.shape[2], device=dev)
            with torch.no_grad():
                return op.forward(torch.as_tensor(v, device=dev)).cpu().numpy()
    except ImportError:
        from cubench.geometry_np import forward as fwd
    for split in ["train", "val", "test"]:
        for s in seeds(cfg, split):
            if not gt_path(cfg, s).exists():
                write_mrc(gt_path(cfg, s), phantoms.make_phantom(s, shape), cfg["phantom"]["voxel_nm"] * 10)
    log("phantoms written")
    # tilt series are only stored for the test phantoms (training simulates on the fly)
    for cond, c in cfg["conditions"].items():
        ang = angles_of(c)
        for s in seeds(cfg, "test"):
            if ts_path(cfg, cond, s, "full").exists():
                continue
            rng = np.random.default_rng(zlib.crc32(f"{cond}-{s}".encode()))
            full, even, odd, _ = phantoms.simulate_tilt_series(load_gt(cfg, s), ang, c["snr"], rng, fwd)
            for k, a in (("full", full), ("even", even), ("odd", odd)):
                write_mrc(ts_path(cfg, cond, s, k), a, cfg["phantom"]["voxel_nm"] * 10)
            (ts_path(cfg, cond, s, "full").with_suffix(".tlt")).write_text(
                "\n".join(f"{a:.2f}" for a in ang) + "\n")
        log(f"tilt series written for condition {cond}")


def step_classical(cfg, log, timing):
    from cubench import classical as C
    dev = cfg["device"]
    nz = cfg["phantom"]["shape"][0]
    vs = cfg["phantom"]["voxel_nm"] * 10
    for cond, c in cfg["conditions"].items():
        ang = angles_of(c)
        for s in seeds(cfg, "test"):
            y = read_mrc(ts_path(cfg, cond, s, "full"))[0]
            for name, fn, kw in (("WBP", C.wbp, cfg["classical"]["wbp"]),
                                 ("SIRT", C.sirt, cfg["classical"]["sirt"]),
                                 ("TV", C.tv_pdhg, cfg["classical"]["tv"])):
                out = rec_path(cfg, cond, name, s)
                if out.exists():
                    continue
                rec, secs = C.timed(fn, y, ang, nz, device=dev, **kw)
                write_mrc(out, rec, vs)
                timing.add(cond, name, "reconstruct_s", secs)
            # WBP of even/odd halves (inputs for cryoCARE / DeepDeWedge)
            for half in ("even", "odd"):
                p = ts_path(cfg, cond, s, f"wbp_{half}")
                if not p.exists():
                    yh = read_mrc(ts_path(cfg, cond, s, half))[0]
                    write_mrc(p, C.wbp(yh, ang, nz, device=dev, **cfg["classical"]["wbp"]), vs)
            p = ts_path(cfg, cond, s, "wbp_full")
            if not p.exists():
                write_mrc(p, read_mrc(rec_path(cfg, cond, "WBP", s))[0], vs)
        log(f"classical done: {cond}")


def _model_dir(cfg, cond, tag):
    return Path(cfg["out_dir"]) / "models" / cond / tag


def step_train(cfg, log, timing):
    import torch
    from cubench.train import train_self_supervised, train_supervised
    from cubench.geometry_torch import TomoOperator
    dev = cfg["device"]
    gt_tr = [load_gt(cfg, s) for s in seeds(cfg, "train")]
    gt_va = [load_gt(cfg, s) for s in seeds(cfg, "val")]
    cu = cfg["cryounroll"]
    for cond, c in cfg["conditions"].items():
        ang = angles_of(c)
        for var in cu["variants"]:
            d = _model_dir(cfg, cond, f"CryoUnroll-{var}")
            if (d / "model.pt").exists():
                continue
            _, info = train_supervised(gt_tr, gt_va, ang, c["snr"], d, variant=var, nonneg=True,
                                       device=dev, seed=cfg["seed"], **cu["supervised"])
            timing.add(cond, f"CryoUnroll-{var}", "train_s", info["train_seconds"])
            log(f"trained supervised {var} on {cond} in {info['train_seconds']:.0f}s")
        if cond in cu["self_supervised"].get("conditions", []):
            # self-supervised: only noisy even/odd measurements of the training phantoms
            ss = {k: v for k, v in cu["self_supervised"].items() if k != "conditions"}
            for var in cu["variants"]:
                d = _model_dir(cfg, cond, f"CryoUnroll-SS-{var}")
                if (d / "model.pt").exists():
                    continue
                nz, ny, nx = gt_tr[0].shape
                op = TomoOperator(ang, nz, nx, device=dev)
                tomos = []
                for i, g in enumerate(gt_tr):
                    rng = np.random.default_rng(10_000 + i)
                    with torch.no_grad():
                        fwd = lambda v, a: op.forward(torch.as_tensor(v, device=dev)).cpu().numpy()
                        _, e, o, _ = phantoms.simulate_tilt_series(g, ang, c["snr"], rng, fwd)
                    tomos.append({"even": e, "odd": o, "angles_even": ang, "angles_odd": ang, "nz": nz})
                _, info = train_self_supervised(tomos, d, variant=var, nonneg=True, device=dev,
                                                seed=cfg["seed"], **ss)
                timing.add(cond, f"CryoUnroll-SS-{var}", "train_s", info["train_seconds"])
                log(f"trained self-supervised {var} on {cond} in {info['train_seconds']:.0f}s")


def step_cryounroll(cfg, log, timing):
    import torch
    from cubench.model import CryoUnroll
    dev = cfg["device"]
    nz = cfg["phantom"]["shape"][0]
    vs = cfg["phantom"]["voxel_nm"] * 10
    for cond, c in cfg["conditions"].items():
        ang = angles_of(c)
        mdir = Path(cfg["out_dir"]) / "models" / cond
        for d in sorted(mdir.glob("CryoUnroll*")):
            if not (d / "model.pt").exists():
                continue
            name = d.name
            var = name.split("-")[-1]
            model = CryoUnroll(variant=var, nonneg=True).to(dev)
            model.load_state_dict(torch.load(d / "model.pt", map_location=dev))
            model.eval()
            for s in seeds(cfg, "test"):
                out = rec_path(cfg, cond, name, s)
                if out.exists():
                    continue
                y = read_mrc(ts_path(cfg, cond, s, "full"))[0]
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                rec = model.reconstruct(y, ang, nz, device=dev)
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                timing.add(cond, name, "reconstruct_s", time.perf_counter() - t0)
                write_mrc(out, rec, vs)
        log(f"CryoUnroll reconstructions done: {cond}")


def step_external(cfg, ext_cfg, log, timing, dry_run=False):
    from cubench.external import match_orientation, run_tool
    vs = cfg["phantom"]["voxel_nm"] * 10
    nz, ny, nx = cfg["phantom"]["shape"]
    for cond in cfg["external"]["conditions"]:
        c = cfg["conditions"][cond]
        for tool in cfg["external"]["tools"]:
            name = {"cryocare": "cryoCARE", "isonet": "IsoNet", "deepdewedge": "DeepDeWedge",
                    "icon": "ICON"}[tool]
            for s in seeds(cfg, "test"):
                out = rec_path(cfg, cond, name, s)
                if out.exists():
                    continue
                work = Path(cfg["out_dir"]) / "external_work" / cond / tool / f"phantom_{s}"
                ctx = dict(work=str(work.resolve()), gpu=cfg["gpu"], name=f"phantom_{s}",
                           full=str(ts_path(cfg, cond, s, "wbp_full").resolve()),
                           even=str(ts_path(cfg, cond, s, "wbp_even").resolve()),
                           odd=str(ts_path(cfg, cond, s, "wbp_odd").resolve()),
                           stack=str(ts_path(cfg, cond, s, "full").resolve()),
                           tlt=str(ts_path(cfg, cond, s, "full").with_suffix(".tlt").resolve()),
                           pix=vs, tmin=-c["tilt_max"], tmax=c["tilt_max"], mw=int(round(180 - 2 * c["tilt_max"])), nz=nz,
                           ny_minus1=ny - 1, out=str((work / "output.mrc").resolve()))
                vol, secs = run_tool(tool, ext_cfg[tool], ctx, dry_run=dry_run, log=log)
                if vol is None:
                    continue
                ref = read_mrc(ts_path(cfg, cond, s, "wbp_full"))[0]
                vol, k, ncc = match_orientation(vol, ref, log=log)
                write_mrc(out, vol, vs)
                timing.add(cond, name, "total_s", secs)
            log(f"external {tool} done: {cond}")

def step_external_dataset(cfg, log, timing, dry_run=False):
    """IsoNet / DeepDeWedge used as in practice: ONE model fitted per dataset
    (condition) on n_fit test tomograms together, then applied to all test
    tomograms. Self-supervised, so fitting on the test tomograms is the
    standard use of these tools (no ground truth is involved)."""
    import re
    import subprocess
    from cubench.external import match_orientation
    vs = cfg["phantom"]["voxel_nm"] * 10
    ext = cfg.get("external_dataset", {})
    n_fit = ext.get("n_fit", 5)
    conda = "$HOME/miniconda3/bin/conda run --no-capture-output -n"
    for cond in cfg["external"]["conditions"]:
        c = cfg["conditions"][cond]
        mw = int(round(180 - 2 * c["tilt_max"]))
        test = seeds(cfg, "test")
        fit = test[:n_fit]
        for tool in ext.get("tools", ["deepdewedge", "isonet"]):
            name = {"isonet": "IsoNet", "deepdewedge": "DeepDeWedge"}[tool]
            todo = [s for s in test if not rec_path(cfg, cond, name, s).exists()]
            if not todo:
                continue
            work = (Path(cfg["out_dir"]) / "external_ds" / cond / tool).resolve()
            work.mkdir(parents=True, exist_ok=True)
            full = {s: str(ts_path(cfg, cond, s, "wbp_full").resolve()) for s in test}
            even = {s: str(ts_path(cfg, cond, s, "wbp_even").resolve()) for s in test}
            odd = {s: str(ts_path(cfg, cond, s, "wbp_odd").resolve()) for s in test}
            if tool == "deepdewedge":
                f0 = " ".join(f"--tomo0-files {even[s]}" for s in fit)
                f1 = " ".join(f"--tomo1-files {odd[s]}" for s in fit)
                a0 = " ".join(f"--tomo0-files {even[s]}" for s in test)
                a1 = " ".join(f"--tomo1-files {odd[s]}" for s in test)
                cmds = [
                    f"{conda} ddw ddw prepare-data {f0} {f1} --subtomo-size 64 --subtomo-extraction-strides 32 --subtomo-extraction-strides 32 --subtomo-extraction-strides 32 --standardize-full-tomos --val-fraction 0.1 --project-dir {work} --overwrite --seed 42",
                    f"{conda} ddw ddw fit-model --unet-params-dict '{{\"chans\": 32, \"num_downsample_layers\": 3, \"drop_prob\": 0.0}}' --adam-params-dict '{{\"lr\": 0.0004}}' --num-epochs {ext.get('ddw_epochs', 200)} --batch-size 5 --subtomo-size 64 --mw-angle {mw} --gpu 0 --num-workers 4 --project-dir {work} --logger csv --seed 42",
                    f"{conda} ddw ddw refine-tomogram {a0} {a1} --model-checkpoint-file \"$(find {work}/logs -name '*.ckpt' | grep -i val_loss | sort -t= -k3 -g | head -1)\" --subtomo-size 64 --mw-angle {mw} --standardize-full-tomos --recompute-normalization --batch-size 8 --num-workers 4 --gpu 0 --output-dir {work}/refined",
                ]
                outdir = work / "refined"
            else:
                links = " && ".join(f"ln -sf {full[s]} tomos/phantom_{s}.mrc" for s in test)
                iso = f"{conda} isonet env PYTHONPATH=$HOME python $HOME/IsoNet/bin/isonet.py"
                per = max(10, int(round(ext.get("isonet_subtomos_total", 100) / n_fit)))
                cmds = [
                    f"mkdir -p tomos_fit tomos && {links}",
                    " && ".join(f"ln -sf {full[s]} tomos_fit/phantom_{s}.mrc" for s in fit),
                    f"{iso} prepare_star tomos_fit --output_star fit.star --pixel_size {vs} --number_subtomos {per}",
                    f"{iso} make_mask fit.star --mask_folder mask",
                    f"{iso} extract fit.star --cube_size 64",
                    f"{iso} refine subtomo.star --gpuID 0 --iterations {ext.get('isonet_iterations', 30)}",
                    f"{iso} prepare_star tomos --output_star all.star --pixel_size {vs} --number_subtomos 1",
                    f"{iso} predict all.star results/model_iter{ext.get('isonet_iterations', 30):02d}.h5 --gpuID 0 --output_dir corrected",
                ]
                outdir = work / "corrected"
            t0 = time.perf_counter()
            ok = True
            for cmd in cmds:
                log(f"[{tool}/{cond}] $ {cmd[:300]}{'...' if len(cmd) > 300 else ''}")
                if dry_run:
                    continue
                r = subprocess.run(cmd, shell=True, cwd=work, capture_output=True, text=True)
                (work / "log.txt").open("a").write(f"$ {cmd}\n{r.stdout}\n{r.stderr}\n")
                if r.returncode != 0:
                    log(f"[{tool}/{cond}] FAILED (exit {r.returncode}); see {work/'log.txt'}")
                    ok = False
                    break
            if dry_run or not ok:
                continue
            secs = time.perf_counter() - t0
            timing.add(cond, name, "total_dataset_s", secs)
            files = sorted(outdir.glob("*.mrc"))
            for s in test:
                hit = [f for f in files if re.search(rf"(^|[^0-9]){s}([^0-9]|$)", f.name)]
                if not hit:
                    log(f"[{tool}/{cond}] no output found for phantom_{s} in {outdir}")
                    continue
                vol = read_mrc(hit[0])[0]
                ref = read_mrc(ts_path(cfg, cond, s, "wbp_full"))[0]
                vol, k, ncc = match_orientation(vol, ref, log=log)
                write_mrc(rec_path(cfg, cond, name, s), vol, vs)
            log(f"[{tool}/{cond}] done in {secs/3600:.1f} h; fitted on {len(fit)} tomograms, applied to {len(test)}")


def step_metrics(cfg, log):
    import pandas as pd
    rows, curves = [], {}
    vnm = cfg["phantom"]["voxel_nm"]
    for cond, c in cfg["conditions"].items():
        base = Path(cfg["out_dir"]) / "recs" / cond
        if not base.exists():
            continue
        for mdir in sorted(base.iterdir()):
            for s in seeds(cfg, "test"):
                p = mdir / f"phantom_{s}.mrc"
                if not p.exists():
                    continue
                m, cv = M.gt_metrics(read_mrc(p)[0], load_gt(cfg, s), c["tilt_max"], vnm)
                rows.append({"condition": cond, "method": mdir.name, "seed": s, **m})
                for k, v in cv.items():
                    curves.setdefault(f"{cond}|{mdir.name}|{k}", []).append(v)
        log(f"metrics: {cond}")
    df = pd.DataFrame(rows)
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "metrics_per_phantom.csv", index=False)
    np.savez_compressed(out / "fsc_curves.npz", **{k: np.array(v) for k, v in curves.items()})
    log(f"wrote {len(df)} rows to {out/'metrics_per_phantom.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--external-config", default="configs/external.yaml")
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--dry-run", action="store_true", help="print external commands only")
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
    _record_environment(Path(cfg["out_dir"]) / "environment.json")
    if "generate" in a.steps: step_generate(cfg, log)
    if "classical" in a.steps: step_classical(cfg, log, timing)
    if "train" in a.steps: step_train(cfg, log, timing)
    if "cryounroll" in a.steps: step_cryounroll(cfg, log, timing)
    if "external" in a.steps: step_external(cfg, ext, log, timing, a.dry_run)
    if "external_ds" in a.steps: step_external_dataset(cfg, log, timing, a.dry_run)
    if "metrics" in a.steps: step_metrics(cfg, log)


def _record_environment(path):
    info = {"python": sys.version}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    import platform
    info["cpu"] = platform.processor() or platform.machine()
    Path(path).write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
