"""Crowded synthetic 'cellular' tomograms with exact ground truth.

Each phantom is a slab (default 96 x 192 x 192 voxels at a nominal 1 nm/voxel)
containing, at random positions/orientations:
  * lipid vesicles with a resolved bilayer (two Gaussian leaflets ~4 nm apart)
    and membrane-anchored proteins,
  * globular macromolecular complexes built from clustered sub-units
    (ribosome-like, 20-28 nm),
  * barrel-shaped complexes (proteasome-like cylinders with ring structure),
  * curved filaments (actin-like tubes, ~7 nm diameter).
All dimensions are randomised from a seed, so training and test phantoms are
drawn independently (different seed ranges).

The generator is deterministic given the seed and is written to disk with the
seed list so that the benchmark can be deposited (e.g. on Zenodo) and
reproduced exactly.
"""
from __future__ import annotations

import numpy as np


def _add_local(vol, center, radius, fn):
    """Evaluate fn(dz,dy,dx) on a local box around center and add it."""
    nz, ny, nx = vol.shape
    r = int(np.ceil(radius))
    c = np.round(center).astype(int)
    lo = np.maximum(c - r, 0)
    hi = np.minimum(c + r + 1, [nz, ny, nx])
    if np.any(hi <= lo):
        return
    zz, yy, xx = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]),
                             np.arange(lo[2], hi[2]), indexing="ij")
    vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += fn(zz - center[0], yy - center[1],
                                                      xx - center[2]).astype(vol.dtype)


def _rand_rot(rng):
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def _vesicle(vol, ctr, R, rng, amp=1.0):
    sep, sig = 2.0, 0.9            # leaflets at R +/- 2 voxels (~4 nm bilayer)

    def f(dz, dy, dx):
        r = np.sqrt(dz**2 + dy**2 + dx**2)
        g = (np.exp(-((r - (R - sep))**2) / (2 * sig**2))
             + np.exp(-((r - (R + sep))**2) / (2 * sig**2)))
        lumen = 0.08 * (r < R - sep - 1)
        return amp * (0.9 * g) + lumen
    _add_local(vol, ctr, R + 6, f)
    # membrane-anchored proteins on the outer surface
    for _ in range(rng.integers(3, 12)):
        d = rng.standard_normal(3)
        d /= np.linalg.norm(d)
        p = ctr + d * (R + 5)
        s = rng.uniform(1.8, 3.0)
        _add_local(vol, p, 4 * s, lambda z, y, x, s=s: 0.7 * np.exp(-(z*z+y*y+x*x) / (2*s*s)))


def _globular(vol, ctr, rng):
    rad = rng.uniform(9, 13)
    n_sub = rng.integers(4, 9)
    for _ in range(n_sub):
        off = rng.standard_normal(3)
        off = off / np.linalg.norm(off) * rng.uniform(0, rad * 0.55)
        s = rng.uniform(2.5, 4.5)
        a = rng.uniform(0.5, 1.0)
        _add_local(vol, ctr + off, 4 * s,
                   lambda z, y, x, s=s, a=a: a * np.exp(-(z*z+y*y+x*x) / (2*s*s)))


def _barrel(vol, ctr, rng):
    R = _rand_rot(rng)
    L, rad = rng.uniform(13, 17), rng.uniform(5, 7)

    def f(dz, dy, dx):
        v = np.stack([dz, dy, dx], -1) @ R          # body frame
        a, rr = v[..., 0], np.sqrt(v[..., 1]**2 + v[..., 2]**2)
        body = 1.0 / (1 + np.exp((rr - rad) / 0.8)) / (1 + np.exp((np.abs(a) - L / 2) / 0.8))
        rings = 0.75 + 0.25 * np.cos(2 * np.pi * a / (L / 4))
        return 0.8 * body * rings
    _add_local(vol, ctr, max(L, 2 * rad) / 2 + 4, f)


def _filament(vol, rng, slab_lo, slab_hi):
    nz, ny, nx = vol.shape
    p = np.array([rng.uniform(slab_lo + 6, slab_hi - 6), rng.uniform(0, ny), rng.uniform(0, nx)])
    d = rng.standard_normal(3)
    d[0] *= 0.3
    d /= np.linalg.norm(d)
    length = rng.uniform(60, 160)
    rad, amp = 3.5, 0.58
    for _ in range(int(length / 2)):
        _add_local(vol, p, rad * 3,
                   lambda z, y, x: amp * 0.5 * np.exp(-(z*z + y*y + x*x) / (2 * (rad / 1.6)**2)))
        d = d + 0.06 * rng.standard_normal(3)
        d[0] *= 0.9
        d /= np.linalg.norm(d)
        p = p + 2 * d
        p[0] = np.clip(p[0], slab_lo + 5, slab_hi - 5)


def make_phantom(seed: int, shape=(96, 192, 192), slab_frac: float = 0.8) -> np.ndarray:
    """Return a float32 ground-truth volume v[z,y,x] in [0, ~1.5]."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    vol = np.zeros(shape, dtype=np.float32)
    slab_lo = nz * (1 - slab_frac) / 2
    slab_hi = nz - slab_lo
    placed = []                                    # (center, radius)

    def free(c, r):
        return all(np.linalg.norm(c - pc) > r + pr + 2 for pc, pr in placed)

    def rand_center(r):
        zlo, zhi = slab_lo + r + 1, slab_hi - r - 1
        if zhi <= zlo:
            return None
        return np.array([rng.uniform(zlo, zhi), rng.uniform(r, ny - r), rng.uniform(r, nx - r)])

    # vesicles
    for _ in range(rng.integers(2, 5)):
        R = rng.uniform(12, min(34, (slab_hi - slab_lo) / 2 - 7))
        for _try in range(50):
            c = rand_center(R + 6)
            if c is not None and free(c, R + 6):
                _vesicle(vol, c, R, rng)
                placed.append((c, R + 6))
                break
    # complexes
    for _ in range(rng.integers(30, 60)):
        kind = rng.random()
        r = 14 if kind < 0.65 else 10
        for _try in range(30):
            c = rand_center(r)
            if c is not None and free(c, r):
                (_globular if kind < 0.65 else _barrel)(vol, c, rng)
                placed.append((c, r))
                break
    # filaments (may cross other objects, as in cells)
    for _ in range(rng.integers(2, 6)):
        _filament(vol, rng, slab_lo, slab_hi)
    return vol


def simulate_tilt_series(vol, angles_deg, snr: float, rng, forward):
    """Noise-free projections plus Gaussian noise at a per-tilt SNR.

    Returns (full, even, odd): even/odd are two independent half-dose
    realisations (noise variance 2*sigma^2 each) and full = (even+odd)/2,
    mimicking an even/odd frame split of a dose-fractionated acquisition.
    SNR is defined as var(signal)/var(noise) of the full-dose projection.
    """
    clean = forward(vol, angles_deg)
    sig2 = clean.var(axis=(1, 2), keepdims=True) / snr
    even = clean + rng.standard_normal(clean.shape).astype(np.float32) * np.sqrt(2 * sig2)
    odd = clean + rng.standard_normal(clean.shape).astype(np.float32) * np.sqrt(2 * sig2)
    full = 0.5 * (even + odd)
    return full.astype(np.float32), even.astype(np.float32), odd.astype(np.float32), clean
