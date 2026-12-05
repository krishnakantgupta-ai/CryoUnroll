#!/usr/bin/env python
"""Apply the high-pass/edge-taper step to already-prepared real tilt series
(data/real/prepared) without needing the raw stacks, and set a new slab
thickness. The old files are kept in data/real/prepared_v1.

  python scripts/postprocess_prepared.py --config configs/real.yaml
"""
import argparse, json, shutil, sys
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubench import realdata as R

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/real.yaml")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
root = Path(cfg["data_dir"]) / "prepared"
bak = Path(cfg["data_dir"]) / "prepared_v1"
if not bak.exists():
    shutil.copytree(root, bak)
    print("backup ->", bak)
sig, tap = cfg.get("highpass_sigma_px", 40), cfg.get("edge_taper_px", 32)
for d in sorted(bak.iterdir()):
    meta = json.loads((d / "meta.json").read_text())
    for k in ("full", "even", "odd"):
        st, pix = R.read_mrc(d / f"{k}.mrc")
        R.write_mrc(root / d.name / f"{k}.mrc", R.highpass_taper(st, sig, tap), pix)
    meta["nz"] = int(round(cfg["thickness_nm"] * 10 / meta["pixel_A"])) // 2 * 2
    meta["highpass_sigma_px"], meta["edge_taper_px"] = sig, tap
    (root / d.name / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{d.name}: high-pass sigma={sig}px, taper={tap}px, nz={meta['nz']}")
