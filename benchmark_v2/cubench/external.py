"""Wrappers for external packages (cryoCARE, IsoNet, ICON, DeepDeWedge).

Each tool runs in its own environment through templated shell commands taken
from the YAML config (configs/*.yaml -> external:).  Placeholders available in
command templates:

  {work}  working directory for this tool/tomogram   {gpu}   GPU id
  {full} {even} {odd}   WBP tomograms (MRC) of full / even / odd data
  {stack} {tlt}         aligned tilt stack (MRC) and tilt-angle file
  {pix}   pixel size (A)   {tmin} {tmax}  tilt range (deg)   {name} tomogram name
  {out}   expected output MRC path (must be written by the commands)

The wrappers only prepare inputs, run the commands, time them, and read back
the output.  Command syntax changes between versions of these packages, so the
templates must be checked against `--help` of the installed versions (use
`--dry-run` to print them first).
"""
from __future__ import annotations

import json
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from .realdata import read_mrc, write_mrc


def write_tool_configs(tool: str, work: Path, ctx: dict):
    """Write the JSON/YAML config files some tools need."""
    work.mkdir(parents=True, exist_ok=True)
    if tool == "cryocare":
        (work / "train_data_config.json").write_text(json.dumps({
            "even": [ctx["even"]], "odd": [ctx["odd"]], "patch_shape": [64, 64, 64],
            "num_slices": 1200, "split": 0.9, "tilt_axis": "Y",
            "n_normalization_samples": 500, "path": str(work / "train_data")}, indent=1))
        (work / "train_config.json").write_text(json.dumps({
            "train_data": str(work / "train_data"), "epochs": 100, "steps_per_epoch": 200,
            "batch_size": 16, "unet_kern_size": 3, "unet_n_depth": 3, "unet_n_first": 16,
            "learning_rate": 0.0004, "model_name": "model", "path": str(work),
            "gpu_id": int(ctx["gpu"])}, indent=1))
        (work / "predict_config.json").write_text(json.dumps({
            "path": str(work / "model.tar.gz"), "even": ctx["even"], "odd": ctx["odd"],
            "n_tiles": [2, 4, 4], "output": str(work / "denoised"), "overwrite": True,
            "gpu_id": int(ctx["gpu"])}, indent=1))
    if tool == "deepdewedge":
        # Field names follow the DeepDeWedge tutorial config; verify with
        # `ddw prepare-data --help` etc. for your installed version.
        (work / "config.yaml").write_text(f"""shared:
  project_dir: "{work}"
  tomo0_files: ["{ctx['even']}"]
  tomo1_files: ["{ctx['odd']}"]
  subtomo_size: 64
  mw_angle: {180 - (ctx['tmax'] - ctx['tmin'])}
  num_workers: 4
  gpu: {ctx['gpu']}
  seed: 42

prepare_data:
  mask_files: []
  min_nonzero_mask_fraction_in_subtomo: 0.3
  subtomo_extraction_strides: [32, 32, 32]
  val_fraction: 0.1

fit_model:
  unet_params_dict:
    chans: 32
    num_downsample_layers: 3
    drop_prob: 0.0
  adam_params_dict:
    lr: 0.0004
  num_epochs: 200
  batch_size: 5
  update_subtomo_missing_wedges_every_n_epochs: 10
  check_val_every_n_epochs: 10
  save_n_models_with_lowest_val_loss: 5
  save_n_models_with_lowest_fitting_loss: 5
  save_model_every_n_epochs: 50
  logger: "csv"

refine_tomogram:
  tomo0_files: ["{ctx['even']}"]
  tomo1_files: ["{ctx['odd']}"]
  model_checkpoint_file: null
  subtomo_size: 64
  subtomo_extraction_strides: [32, 32, 32]
  batch_size: 10
""")


def run_tool(tool: str, tcfg: dict, ctx: dict, dry_run=False, log=print):
    """Run one external tool on one tomogram.  Returns (volume|None, seconds)."""
    work = Path(ctx["work"])
    work.mkdir(parents=True, exist_ok=True)
    write_tool_configs(tool, work, ctx)
    prefix = tcfg.get("env_prefix", "")
    out = Path(ctx["out"])
    t0 = time.perf_counter()
    for tmpl in tcfg["commands"]:
        cmd = (prefix + " " + tmpl.format(**ctx)).strip()
        log(f"[{tool}] $ {cmd}")
        if dry_run:
            continue
        r = subprocess.run(cmd, shell=True, cwd=work, capture_output=True, text=True)
        (work / "log.txt").open("a").write(f"$ {cmd}\n{r.stdout}\n{r.stderr}\n")
        if r.returncode != 0:
            log(f"[{tool}] FAILED (exit {r.returncode}); see {work/'log.txt'}")
            return None, float("nan")
    secs = time.perf_counter() - t0
    if dry_run:
        return None, float("nan")
    if not out.exists():
        # allow glob patterns in 'output_glob'
        g = tcfg.get("output_glob")
        hits = sorted(work.glob(g.format(**ctx))) if g else []
        if not hits:
            log(f"[{tool}] output not found: {out}")
            return None, secs
        out = hits[-1]
    vol, _ = read_mrc(out)
    return vol, secs


# ------------------------------------------------------- orientation match
_CANDIDATES = {
    "zyx": lambda v: v,
    "zyx_flipz": lambda v: v[::-1],
    "yzx": lambda v: v.transpose(1, 0, 2),          # IMOD tilt output without rotx
    "yzx_flipz": lambda v: v.transpose(1, 0, 2)[::-1],
}


def match_orientation(vol, ref, log=print):
    """Find the axis order/flip that best matches the reference WBP (NCC of
    low-passed volumes) and return the re-oriented, centre-cropped/padded
    volume.  External tools differ in output conventions (e.g. ICON/IMOD
    write Y and Z swapped unless rotated)."""
    from scipy.ndimage import zoom
    best, best_c, best_k = None, -2, None
    for k, f in _CANDIDATES.items():
        v = np.ascontiguousarray(f(vol))
        v = _fit_shape(v, ref.shape)
        a = zoom(v, 0.25, order=1); b = zoom(ref, 0.25, order=1)
        a = (a - a.mean()).ravel(); b = (b - b.mean()).ravel()
        c = float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12))
        if c > best_c:
            best, best_c, best_k = v, c, k
    log(f"orientation: {best_k} (NCC to WBP {best_c:.3f})")
    if best is None:
        raise ValueError(f"cannot match output shape {vol.shape} to {ref.shape}")
    return best.astype(np.float32), best_k, best_c


def _fit_shape(v, shape):
    out = np.zeros(shape, dtype=np.float32)
    sl_in, sl_out = [], []
    for n_in, n_out in zip(v.shape, shape):
        if n_in >= n_out:
            a = (n_in - n_out) // 2
            sl_in.append(slice(a, a + n_out)); sl_out.append(slice(0, n_out))
        else:
            a = (n_out - n_in) // 2
            sl_in.append(slice(0, n_in)); sl_out.append(slice(a, a + n_in))
    out[tuple(sl_out)] = v[tuple(sl_in)]
    return out


def write_tlt(path, angles):
    Path(path).write_text("\n".join(f"{a:.2f}" for a in angles) + "\n")
