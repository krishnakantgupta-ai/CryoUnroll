"""PyTorch implementation of the geometry in :mod:`cubench.geometry_np`.

Identical arithmetic to the NumPy reference (tests/test_torch_matches_numpy.py
checks this on the GPU machine).  All operators work on a single volume
``v[z, y, x]`` and tilt stack ``p[m, y, u]``; the Y rows are independent, so
any Y slab of a tomogram can be processed on its own.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from . import geometry_np as gnp


class TomoOperator:
    """Linear single-axis projector A and its exact adjoint A^T.

    ``scale`` normalises the operator so that ||A|| = 1 (set with
    :meth:`normalise`), which makes unit gradient steps stable, as assumed by
    the unrolled network (step sizes initialised to 1).
    """

    def __init__(self, angles_deg, nz: int, nx: int, device="cuda", nu=None,
                 dtype=torch.float32):
        self.angles = [float(a) for a in angles_deg]
        self.nz, self.nx = int(nz), int(nx)
        self.nu = int(nx if nu is None else nu)
        self.device = torch.device(device)
        self.dtype = dtype
        self.scale = 1.0
        self._w = []
        for a in self.angles:
            gi0, gi1, w0, w1, step = gnp.ray_weights(a, self.nz, self.nx, self.nu)
            self._w.append((
                torch.as_tensor(gi0.ravel()).to(self.device),
                torch.as_tensor(gi1.ravel()).to(self.device),
                torch.as_tensor(w0, device=self.device, dtype=dtype),
                torch.as_tensor(w1, device=self.device, dtype=dtype),
                float(step), gi0.shape[0]))
        # interpolating backprojector (for WBP / FBP); indices are computed in
        # NumPy float64 and moved to the device (MPS has no float64 support)
        zc = np.arange(self.nz, dtype=np.float64) - (self.nz - 1) / 2
        xc = np.arange(self.nx, dtype=np.float64) - (self.nx - 1) / 2
        self._bp = []
        dth = gnp.angle_weights(self.angles)
        for m, a in enumerate(self.angles):
            th = np.deg2rad(a)
            u = xc[None, :] * np.cos(th) - zc[:, None] * np.sin(th) + (self.nu - 1) / 2
            i0 = np.floor(u).astype(np.int64)
            f = u - i0
            i1 = i0 + 1
            w0 = (1 - f) * ((i0 >= 0) & (i0 < self.nu))
            w1 = f * ((i1 >= 0) & (i1 < self.nu))
            T = lambda a_, dt=torch.long: torch.as_tensor(a_, device=self.device, dtype=dt)
            self._bp.append((T(np.clip(i0, 0, self.nu - 1).ravel()), T(np.clip(i1, 0, self.nu - 1).ravel()),
                             T(w0.astype(np.float32), dtype), T(w1.astype(np.float32), dtype), float(dth[m])))

    # ------------------------------------------------------------------ A
    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        nz, ny, nx = vol.shape
        assert nz == self.nz and nx == self.nx, (vol.shape, self.nz, self.nx)
        V = vol.permute(0, 2, 1).reshape(nz * nx, ny)
        outs = []
        for gi0, gi1, w0, w1, step, ns in self._w:
            g0 = V.index_select(0, gi0).view(ns, self.nu, ny)
            g1 = V.index_select(0, gi1).view(ns, self.nu, ny)
            s = (w0[..., None] * g0 + w1[..., None] * g1).sum(0)       # (nu, ny)
            outs.append((step * self.scale) * s.t())
        return torch.stack(outs, 0)

    __call__ = forward

    # ---------------------------------------------------------------- A^T
    def adjoint(self, proj: torch.Tensor) -> torch.Tensor:
        nm, ny, nu = proj.shape
        out = torch.zeros(self.nz * self.nx, ny, device=proj.device, dtype=proj.dtype)
        for m, (gi0, gi1, w0, w1, step, ns) in enumerate(self._w):
            pT = proj[m].t() * (step * self.scale)                      # (nu, ny)
            out = out.index_add(0, gi0, (w0[..., None] * pT[None]).reshape(-1, ny))
            out = out.index_add(0, gi1, (w1[..., None] * pT[None]).reshape(-1, ny))
        return out.view(self.nz, self.nx, ny).permute(0, 2, 1)

    # ------------------------------------------------------- backprojection
    def backproject(self, q: torch.Tensor) -> torch.Tensor:
        """Interpolating backprojection sum_theta dtheta q_theta(u)."""
        nm, ny, nu = q.shape
        out = torch.zeros(self.nz * self.nx, ny, device=q.device, dtype=q.dtype)
        for m, (i0, i1, w0, w1, dth) in enumerate(self._bp):
            qT = q[m].t()                                               # (nu, ny)
            out = out + dth * (w0.reshape(-1, 1) * qT.index_select(0, i0)
                               + w1.reshape(-1, 1) * qT.index_select(0, i1))
        return out.view(self.nz, self.nx, ny).permute(0, 2, 1)

    def wbp(self, proj: torch.Tensor, cutoff=0.35, falloff=0.035) -> torch.Tensor:
        """Weighted backprojection of *physical* (un-normalised) projections."""
        return self.backproject(ramp_filter(proj, cutoff, falloff))

    # --------------------------------------------------------- utilities
    @torch.no_grad()
    def normalise(self, ny: int = 4, iters: int = 30, seed: int = 0):
        """Power iteration for ||A||; sets self.scale so that ||A|| = 1."""
        self.scale = 1.0
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(self.nz, ny, self.nx, generator=g).to(self.device)
        lam = 1.0
        for _ in range(iters):
            x = self.adjoint(self.forward(x))
            lam = x.norm().item()
            x = x / lam
        self.scale = 1.0 / np.sqrt(lam)
        return np.sqrt(lam)

    def detector_mask(self) -> torch.Tensor:
        m = gnp.valid_detector_mask(self.angles, self.nz, self.nx, self.nu)
        return torch.as_tensor(m).to(self.device)


def ramp_filter(proj: torch.Tensor, cutoff=0.35, falloff=0.035) -> torch.Tensor:
    n = proj.shape[-1]
    npad = int(2 ** np.ceil(np.log2(2 * n)))
    f = torch.fft.rfftfreq(npad).to(proj.device)
    h = f.abs()
    if falloff > 0:
        h = h * torch.where(f > cutoff, torch.exp(-((f - cutoff) ** 2) / (2 * falloff ** 2)),
                            torch.ones_like(f))
    else:
        h = h * (f <= cutoff)
    P = torch.fft.rfft(proj, n=npad, dim=-1)
    return torch.fft.irfft(P * h, n=npad, dim=-1)[..., :n]


@lru_cache(maxsize=64)
def _cached(angles: tuple, nz: int, nx: int, device: str, nu: int):
    op = TomoOperator(list(angles), nz, nx, device=device, nu=nu)
    op.normalise()
    return op


def get_operator(angles, nz, nx, device="cuda", nu=None) -> TomoOperator:
    """Cached, normalised operator (||A|| = 1) for a given geometry."""
    nu = nx if nu is None else nu
    return _cached(tuple(round(float(a), 4) for a in angles), int(nz), int(nx), str(device), int(nu))
