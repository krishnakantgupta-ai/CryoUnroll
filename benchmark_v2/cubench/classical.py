"""Classical reconstructions on the *same* operator and hardware as CryoUnroll:
WBP, SIRT and total-variation regularised least squares (Chambolle-Pock /
PDHG).  Used both as baselines and for the runtime comparison."""
from __future__ import annotations

import time

import torch

from .geometry_torch import get_operator


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def wbp(y_phys, angles, nz, device="cuda", cutoff=0.35, falloff=0.035):
    y = torch.as_tensor(y_phys, device=device)
    op = get_operator(angles, nz, y.shape[-1], device=device)
    return op.wbp(y, cutoff, falloff).cpu().numpy()


@torch.no_grad()
def sirt(y_phys, angles, nz, device="cuda", n_iter=50, relax=1.0, nonneg=False, slab=64):
    """SIRT: x <- x + relax * C A^T R (y - A x), R/C = inverse row/column sums.
    Y rows are independent, so the tomogram is processed in slabs."""
    y_all = torch.as_tensor(y_phys)
    M, ny, nu = y_all.shape
    op = get_operator(angles, nz, nu, device=device)
    out = torch.zeros(nz, ny, nu)
    for y0 in range(0, ny, slab):
        y = y_all[:, y0:y0 + slab].to(device) * op.scale
        s = y.shape[1]
        R = 1.0 / op.forward(torch.ones(nz, s, nu, device=device)).clamp_min(1e-6)
        C = 1.0 / op.adjoint(torch.ones_like(y)).clamp_min(1e-6)
        x = torch.zeros(nz, s, nu, device=device)
        for _ in range(n_iter):
            x = x + relax * C * op.adjoint(R * (y - op.forward(x)))
            if nonneg:
                x.clamp_(min=0)
        out[:, y0:y0 + s] = x.cpu()
    return out.numpy()


def _grad(x):
    g = torch.zeros((3,) + x.shape, device=x.device, dtype=x.dtype)
    g[0, :-1] = x[1:] - x[:-1]
    g[1, :, :-1] = x[:, 1:] - x[:, :-1]
    g[2, :, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
    return g


def _div(p):
    d = torch.zeros_like(p[0])
    d[:-1] += p[0, :-1]; d[1:] -= p[0, :-1]
    d[:, :-1] += p[1, :, :-1]; d[:, 1:] -= p[1, :, :-1]
    d[:, :, :-1] += p[2, :, :, :-1]; d[:, :, 1:] -= p[2, :, :, :-1]
    return d


@torch.no_grad()
def tv_pdhg(y_phys, angles, nz, device="cuda", lam=0.01, n_iter=200, nonneg=False,
            slab=64, halo=8):
    """min_x 0.5||Ax - y||^2 + lam * TV(x)  (isotropic 3D TV), Chambolle-Pock.
    ``lam`` is relative to the normalised operator/data scale (y scaled to
    unit std)."""
    y_all = torch.as_tensor(y_phys)
    M, ny, nu = y_all.shape
    op = get_operator(angles, nz, nu, device=device)
    out = torch.zeros(nz, ny, nu)
    L = (1.0 + 12.0) ** 0.5            # ||[A; grad]|| <= sqrt(||A||^2 + 12)
    tau = sigma = 1.0 / L
    for y0 in range(0, ny, slab):
        a, b = max(0, y0 - halo), min(ny, y0 + slab + halo)
        y = y_all[:, a:b].to(device) * op.scale
        ys = y.std().clamp_min(1e-12)
        y = y / ys
        x = torch.zeros(nz, b - a, nu, device=device)
        xb, p, q = x.clone(), torch.zeros((3,) + x.shape, device=device), torch.zeros_like(y)
        for _ in range(n_iter):
            q = (q + sigma * (op.forward(xb) - y)) / (1 + sigma)
            p = p + sigma * _grad(xb)
            nrm = p.pow(2).sum(0, keepdim=True).sqrt().clamp_min(lam) / lam
            p = p / nrm
            x_new = x - tau * (op.adjoint(q) - _div(p))
            if nonneg:
                x_new.clamp_(min=0)
            xb = 2 * x_new - x
            x = x_new
        e = min(y0 + slab, ny)
        out[:, y0:e] = (x[:, y0 - a:y0 - a + (e - y0)] * ys).cpu()
    return out.numpy()


def timed(fn, *args, device="cuda", **kw):
    _sync(device)
    t0 = time.perf_counter()
    r = fn(*args, device=device, **kw)
    _sync(device)
    return r, time.perf_counter() - t0
