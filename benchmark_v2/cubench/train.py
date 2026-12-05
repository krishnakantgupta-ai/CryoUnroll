"""Training of CryoUnroll.

supervised  - synthetic data only: MSE to the ground truth on random Y-slabs,
              fresh noise every step, independent validation phantoms.
self-supervised (no ground truth; used for real data, and on synthetic data
              to show that it approaches the supervised model):
   L = L_MC + lambda_EI * L_EI
   L_MC : cross-split measurement consistency, ||M (A f(y_even) - y_odd)||^2
          (and even/odd swapped).  Noise in the two splits is independent, so
          this is an unbiased proxy of the clean-data fit (Noise2Noise /
          Noise2Inverse principle).  M masks detector pixels whose rays leave
          the reconstructed box.
   L_EI : equivariant-imaging loss (Chen, Tachella & Davies, 2021): a cube
          cut from the current reconstruction is randomly rotated in 3D,
          re-measured with the same tilt geometry (plus noise of the measured
          level) and reconstructed again; the network must return the rotated
          cube.  Because rotation moves information in and out of the missing
          wedge, this is what teaches wedge filling without ground truth.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .geometry_torch import get_operator
from .model import CryoUnroll


def _sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(dev).startswith("mps"):
        torch.mps.synchronize()


def _phys_forward(op, x):
    return op.forward(x) / op.scale


def _add_noise(y_clean, snr, gen):
    var = y_clean.var(dim=(1, 2), keepdim=True)
    return y_clean + torch.randn(y_clean.shape, generator=gen).to(y_clean.device) * (var / snr).sqrt()


# --------------------------------------------------------------- supervised
def train_supervised(gt_train, gt_val, angles, snr, out_dir, variant="paper", nonneg=True,
                     iters=4000, slab=32, lr=1e-3, device="cuda", seed=0, log_every=100,
                     val_every=500):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    nz, ny, nx = gt_train[0].shape
    op = get_operator(angles, nz, nx, device=device)
    model = CryoUnroll(variant=variant, nonneg=nonneg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    gts = [torch.as_tensor(g) for g in gt_train]
    log, best, t0 = [], math.inf, time.perf_counter()
    for it in range(1, iters + 1):
        g = gts[rng.integers(len(gts))]
        y0 = rng.integers(0, ny - slab + 1)
        x = g[:, y0:y0 + slab].to(device)
        with torch.no_grad():
            y = _add_noise(_phys_forward(op, x), snr, gen)
        rec = model(y, op)
        loss = F.mse_loss(rec, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if it % log_every == 0:
            log.append({"iter": it, "loss": loss.item(), "alpha": model.alpha.detach().cpu().tolist()})
        if it % val_every == 0 or it == iters:
            v = validate_supervised(model, gt_val, angles, snr, device)
            log.append({"iter": it, "val_mse": v})
            if v < best:
                best = v
                torch.save(model.state_dict(), out_dir / "model.pt")
    _sync(device)
    info = {"train_seconds": time.perf_counter() - t0, "best_val_mse": best, "iters": iters,
            "variant": variant, "snr": snr, "angles": list(map(float, angles)), "log": log}
    (out_dir / "train_log.json").write_text(json.dumps(info, indent=1))
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device))
    return model, info


@torch.no_grad()
def validate_supervised(model, gt_val, angles, snr, device, slab=32, seed=123):
    gen = torch.Generator().manual_seed(seed)
    nz, ny, nx = gt_val[0].shape
    op = get_operator(angles, nz, nx, device=device)
    errs = []
    for g in gt_val:
        for y0 in range(0, ny - slab + 1, ny // 3):
            x = torch.as_tensor(g[:, y0:y0 + slab]).to(device)
            y = _add_noise(_phys_forward(op, x), snr, gen)
            errs.append(F.mse_loss(model(y, op), x).item())
    return float(np.mean(errs))


# ---------------------------------------------------------- self-supervised
def _random_rotation(gen, device):
    q = torch.randn(4, generator=gen).to(device)
    q = q / q.norm()
    a, b, c, d = q
    return torch.stack([
        torch.stack([a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)]),
        torch.stack([2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)]),
        torch.stack([2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d])])


def _rotate_cube(cube, R):
    theta = torch.cat([R, torch.zeros(3, 1, device=cube.device, dtype=R.dtype)], 1)[None].to(cube.dtype)
    grid = F.affine_grid(theta, (1, 1) + tuple(cube.shape), align_corners=False)
    return F.grid_sample(cube[None, None], grid, align_corners=False, padding_mode="zeros")[0, 0]


def _sphere(n, device):
    r = torch.arange(n, dtype=torch.float32).to(device) - (n - 1) / 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    rr = (zz**2 + yy**2 + xx**2).sqrt()
    return torch.clamp((n / 2 - 2 - rr) / 2, 0, 1)        # soft edge


def train_self_supervised(tomos, out_dir, variant="paper", nonneg=False, iters=4000,
                          slab=48, cube=48, lam_ei=1.0, lr=1e-3, device="cuda", seed=0,
                          log_every=100, z_margin=0, det_mask_in_model=False):
    """tomos: list of dicts with keys
         even, odd             physical tilt stacks (M_e, ny, nu), (M_o, ny, nu)
         angles_even, angles_odd  (equal for a frame split; interleaved for a
                               tilt split - then L_MC compares re-projections
                               at the *other* split's angles, Noise2Inverse-style)
         nz                    slab thickness in voxels
    Tomograms may have different geometries (operators are cached per geometry).
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CryoUnroll(variant=variant, nonneg=nonneg, z_margin=z_margin).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    prep = []
    for t in tomos:
        nz, nu = int(t["nz"]), t["even"].shape[-1]
        ops = {k: get_operator(t[f"angles_{k}"], nz, nu, device=device) for k in ("even", "odd")}
        c = min(cube, nz, slab)
        if t["even"].shape == t["odd"].shape and np.allclose(t["angles_even"], t["angles_odd"]):
            d = (np.asarray(t["even"]) - np.asarray(t["odd"])).astype(np.float64)
            sd = np.sqrt(d.var(axis=(1, 2)).mean() / 2.0)
        else:   # tilt split: estimate from high-frequency residual of each image
            hp = np.asarray(t["even"], np.float64)
            hp = hp - 0.25 * (np.roll(hp, 1, -1) + np.roll(hp, -1, -1) + np.roll(hp, 1, -2) + np.roll(hp, -1, -2))
            sd = np.sqrt(hp.var() / 1.25)
        prep.append({"t": t, "nz": nz, "nu": nu, "ops": ops, "cube": c, "sigma": float(sd),
                     "ops_c": {k: get_operator(t[f"angles_{k}"], c, c, device=device) for k in ("even", "odd")},
                     "mask": {k: ops[k].detector_mask()[:, None, :].float() for k in ("even", "odd")},
                     "sph": _sphere(c, device)})
    log, t0 = [], time.perf_counter()
    for it in range(1, iters + 1):
        P = prep[rng.integers(len(prep))]
        t, nz, nu = P["t"], P["nz"], P["nu"]
        ny = t["even"].shape[1]
        sl = min(slab, ny)
        y0 = rng.integers(0, ny - sl + 1)
        a, b = ("even", "odd") if it % 2 else ("odd", "even")
        yin = torch.as_tensor(t[a][:, y0:y0 + sl]).to(device)
        ytg = torch.as_tensor(t[b][:, y0:y0 + sl]).to(device)
        xh = model(yin, P["ops"][a], det_mask=P["mask"][a] if det_mask_in_model else None)
        opb, mb = P["ops"][b], P["mask"][b]
        r = (opb.forward(xh) - ytg * opb.scale) * mb
        l_mc = (r ** 2).sum() / (mb.sum() * sl) / (ytg * opb.scale).var().clamp_min(1e-12)
        # equivariant imaging on a random cube, measured with the input geometry
        c = min(P["cube"], sl)
        zlo = z_margin if nz - 2 * z_margin >= c else 0
        z0 = rng.integers(zlo, nz - zlo - c + 1)
        x0 = rng.integers(0, nu - c + 1)
        sph = P["sph"] if c == P["cube"] else _sphere(c, device)
        opc = P["ops_c"][a] if c == P["cube"] else get_operator(t[f"angles_{a}"], c, c, device=device)
        cb = xh[z0:z0 + c, :c, x0:x0 + c] * sph
        xg = _rotate_cube(cb, _random_rotation(gen, device))
        yg = _phys_forward(opc, xg)
        yg = yg + torch.randn(yg.shape, generator=gen).to(device) * P["sigma"]
        xg2 = model(yg, opc, support=False)
        l_ei = F.mse_loss(xg2 * sph, xg * sph) / xg.var().clamp_min(1e-12)
        loss = l_mc + lam_ei * l_ei
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if it % log_every == 0:
            log.append({"iter": it, "l_mc": l_mc.item(), "l_ei": l_ei.item(),
                        "alpha": model.alpha.detach().cpu().tolist()})
    _sync(device)
    torch.save(model.state_dict(), out_dir / "model.pt")
    info = {"train_seconds": time.perf_counter() - t0, "iters": iters, "variant": variant,
            "lam_ei": lam_ei, "z_margin": z_margin, "det_mask_in_model": det_mask_in_model, "log": log}
    (out_dir / "train_log.json").write_text(json.dumps(info, indent=1))
    return model, info
