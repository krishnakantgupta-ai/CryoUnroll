#!/usr/bin/env python
"""Quick test: apply the SUPERVISED CryoUnroll models trained on synthetic
phantoms (+/-45 deg 'wedge45' condition, 1 nm voxels = real pixel size) to the
real test tomogram, and score them with the same held-out-tilt test.

Inputs are the real stacks WITHOUT high-pass (data/real/prepared_v1), rescaled
so their per-tilt std matches the synthetic tilt series. Reprojections are
high-passed with the same filter as the v2 targets before comparison.

  python scripts/sim2real_test.py
"""
import json, sys
from pathlib import Path
import numpy as np, torch, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubench import realdata as R, metrics as M
from cubench.model import CryoUnroll
from cubench.geometry_torch import get_operator

dev = "cuda" if torch.cuda.is_available() else "cpu"
rcfg = yaml.safe_load(open("configs/real.yaml"))
run = "TS_99_9"
v1 = Path("data/real/prepared_v1") / run
v2 = Path("data/real/prepared") / run
meta = json.loads((v2 / "meta.json").read_text())
nz = meta["nz"]
ang = {k: np.array(meta[a]) for k, a in (("full", "angles"), ("even", "angles_even"), ("odd", "angles_odd"))}
raw = {k: R.read_mrc(v1 / f"{k}.mrc")[0] for k in ("full", "even", "odd")}
tgt = {k: R.read_mrc(v2 / f"{k}.mrc")[0] for k in ("even", "odd")}
syn = R.read_mrc("data/synthetic/wedge45/phantom_9000_full.mrc")[0]
scale = float(syn.std() / raw["full"].std())
print(f"device {dev}; intensity scale real->synthetic = {scale:.3f}")
cut = rcfg["wedge_test"]["theta_cut"]
ii, it = R.wedge_test_split(ang["even"], ang["odd"], cut)
tests = {"wedge": (raw["even"][ii], ang["even"][ii], tgt["odd"][it], ang["odd"][it]),
         "inrange": (raw["even"], ang["even"], tgt["odd"], ang["odd"])}
out = Path("results/real/sim2real"); out.mkdir(parents=True, exist_ok=True)
rows = []
for var in ("paper", "large"):
    mp = Path(f"results/synthetic/models/wedge45/CryoUnroll-{var}/model.pt")
    if not mp.exists():
        print("missing", mp); continue
    for zm in (0, 20):
        m = CryoUnroll(variant=var, nonneg=True, z_margin=zm).to(dev)
        m.load_state_dict(torch.load(mp, map_location=dev)); m.eval()
        for cond, (y, a_in, tg, a_tg) in tests.items():
            rec = m.reconstruct(y * scale, a_in, nz, device=dev, use_det_mask=True)
            name = f"sim2real-{var}-zm{zm}"
            R.write_mrc(out / f"{cond}_{name}.mrc", rec, meta["pixel_A"])
            op = get_operator(a_tg, nz, tg.shape[-1], device=dev)
            with torch.no_grad():
                rp = op.forward(torch.as_tensor(rec, device=dev)).cpu().numpy()
            rp = R.highpass_taper(rp, rcfg.get("highpass_sigma_px", 40), rcfg.get("edge_taper_px", 32))
            valid = op.detector_mask().cpu().numpy()
            aucs, nccs, *_ = M.heldout_projection_scores(rp, tg, valid, rcfg["wedge_test"]["frc_fmax"])
            rows.append((cond, name, aucs.mean(), aucs.std(), nccs.mean()))
            print(f"{cond:8s} {name:22s} FRC-AUC {aucs.mean():.3f} +/- {aucs.std():.3f}   NCC {nccs.mean():.3f}")
# same scoring for the existing v2 results, for side-by-side reference
for cond in ("wedge", "inrange"):
    _, _, tg, a_tg = tests[cond]
    op = get_operator(a_tg, nz, tg.shape[-1], device=dev)
    for meth in ("WBP", "SIRT", "TV", "CryoUnroll-SS-paper"):
        p = Path(f"results/real/recs/{cond}/{meth}/{run}.mrc")
        if not p.exists(): continue
        with torch.no_grad():
            rp = op.forward(torch.as_tensor(R.read_mrc(p)[0], device=dev)).cpu().numpy()
        rp = R.highpass_taper(rp, rcfg.get("highpass_sigma_px", 40), rcfg.get("edge_taper_px", 32))
        aucs, nccs, *_ = M.heldout_projection_scores(rp, tg, op.detector_mask().cpu().numpy(), rcfg["wedge_test"]["frc_fmax"])
        print(f"{cond:8s} {meth:22s} FRC-AUC {aucs.mean():.3f} +/- {aucs.std():.3f}   NCC {nccs.mean():.3f}")
