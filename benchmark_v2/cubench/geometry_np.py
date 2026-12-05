"""NumPy reference implementation of the single-axis parallel-beam geometry.

Conventions (used everywhere in this package)
---------------------------------------------
* Volumes are arrays ``v[z, y, x]`` (MRC order nz, ny, nx).  Z is the beam
  axis at zero tilt, Y is the tilt axis, X is perpendicular to both.
* Tilt series are arrays ``p[m, y, u]`` (n_tilts, ny, nu) with the tilt axis
  along Y (i.e. an aligned stack as produced by IMOD ``newstack -xform``).
* Angles are in degrees.

Because the tilt axis is Y, the 3D problem separates into independent 2D
problems, one per Y row.  For a detector coordinate ``u`` and tilt ``theta``
the ray through the slab hits the voxel row ``z`` at

    x(u, z) = u / cos(theta) + z * tan(theta)

so the line integral is  p_theta(u) = (1/cos theta) * sum_z v(z, x(u, z)),
with linear interpolation along x only (Joseph-type projector).  This is exact
for a slab that is zero outside the reconstructed box.

``forward`` and ``adjoint`` below are exact adjoints of each other (checked in
tests/test_core.py).  ``backproject_fbp`` is the classical interpolating
backprojector used for (weighted/filtered) backprojection.
"""
from __future__ import annotations

import numpy as np


def _centered(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) - (n - 1) / 2.0


def ray_weights(theta_deg: float, nz: int, nx: int, nu: int | None = None):
    """Joseph-type interpolation indices/weights for one tilt.

    For |theta| <= 45 deg the ray is sampled once per z-row (interpolating in
    x); otherwise once per x-column (interpolating in z), so the sampling step
    along the ray never exceeds sqrt(2) voxels.

    Returns flat indices gi0, gi1 into a volume viewed as v.transpose(0,2,1)
    .reshape(nz*nx, ny) (shape: n_steps x nu), weights w0, w1 (zero where the
    sample falls outside the box) and the path length per step.
    """
    nu = nx if nu is None else nu
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    uc = _centered(nu)[None, :]
    if abs(c) >= abs(s):                      # step along z, interpolate x
        zc = _centered(nz)[:, None]
        pos = uc / c + zc * (s / c) + (nx - 1) / 2.0
        n_lim = nx
        step = 1.0 / abs(c)
    else:                                     # step along x, interpolate z
        xc = _centered(nx)[:, None]
        # x = u/c + z*tan  ->  z = (x*c - u)/s
        pos = (xc * c - uc) / s + (nz - 1) / 2.0
        n_lim = nz
        step = 1.0 / abs(s)
    i0 = np.floor(pos).astype(np.int64)
    f = pos - i0
    i1 = i0 + 1
    w0 = (1.0 - f) * ((i0 >= 0) & (i0 < n_lim))
    w1 = f * ((i1 >= 0) & (i1 < n_lim))
    i0 = np.clip(i0, 0, n_lim - 1)
    i1 = np.clip(i1, 0, n_lim - 1)
    if abs(c) >= abs(s):
        z = np.arange(nz)[:, None]
        gi0, gi1 = z * nx + i0, z * nx + i1
    else:
        x = np.arange(nx)[:, None]
        gi0, gi1 = i0 * nx + x, i1 * nx + x
    return gi0, gi1, w0.astype(np.float32), w1.astype(np.float32), step


def forward(vol: np.ndarray, angles_deg, nu: int | None = None) -> np.ndarray:
    """Project v[z,y,x] -> p[m,y,u]."""
    nz, ny, nx = vol.shape
    nu = nx if nu is None else nu
    V = vol.transpose(0, 2, 1).reshape(nz * nx, ny)
    out = np.zeros((len(angles_deg), ny, nu), dtype=np.float32)
    for m, a in enumerate(angles_deg):
        gi0, gi1, w0, w1, step = ray_weights(a, nz, nx, nu)
        s = (w0[..., None] * V[gi0] + w1[..., None] * V[gi1]).sum(axis=0)  # (nu, ny)
        out[m] = (step * s).T
    return out


def adjoint(proj: np.ndarray, angles_deg, nz: int, nx: int) -> np.ndarray:
    """Exact adjoint of :func:`forward`: p[m,y,u] -> v[z,y,x]."""
    nm, ny, nu = proj.shape
    out = np.zeros((nz * nx, ny), dtype=np.float64)
    for m, a in enumerate(angles_deg):
        gi0, gi1, w0, w1, step = ray_weights(a, nz, nx, nu)
        pT = proj[m].T.astype(np.float64) * step            # (nu, ny)
        np.add.at(out, gi0.ravel(), (w0[..., None] * pT[None]).reshape(-1, ny))
        np.add.at(out, gi1.ravel(), (w1[..., None] * pT[None]).reshape(-1, ny))
    return out.reshape(nz, nx, ny).transpose(0, 2, 1).astype(np.float32)


def ramp_filter(proj: np.ndarray, cutoff: float = 0.5, falloff: float = 0.0,
                hann: bool = False) -> np.ndarray:
    """Ramp-filter projections along u (last axis).

    Frequencies are in cycles/pixel (Nyquist = 0.5).  ``cutoff``/``falloff``
    mimic IMOD's radial filter: unity up to ``cutoff`` then a Gaussian falloff
    of width ``falloff``.  Zero padding to 2n avoids wrap-around.
    """
    n = proj.shape[-1]
    npad = int(2 ** np.ceil(np.log2(2 * n)))
    f = np.fft.rfftfreq(npad)
    h = np.abs(f)
    if hann:
        h = h * 0.5 * (1 + np.cos(np.pi * f / 0.5))
    if falloff > 0:
        h = h * np.where(f > cutoff, np.exp(-((f - cutoff) ** 2) / (2 * falloff ** 2)), 1.0)
    else:
        h = h * (f <= cutoff)
    P = np.fft.rfft(proj, n=npad, axis=-1)
    q = np.fft.irfft(P * h, n=npad, axis=-1)[..., :n]
    return q.astype(np.float32)


def backproject_fbp(q: np.ndarray, angles_deg, nz: int, nx: int) -> np.ndarray:
    """Interpolating backprojection v(x,z) = sum_theta dtheta * q_theta(u),
    u = x cos(theta) - z sin(theta).  With ramp-filtered q this is FBP/WBP."""
    nm, ny, nu = q.shape
    ang = np.asarray(angles_deg, dtype=np.float64)
    dth = angle_weights(ang)
    zc = _centered(nz)[:, None]
    xc = _centered(nx)[None, :]
    out = np.zeros((nz, ny, nx), dtype=np.float64)
    for m, a in enumerate(ang):
        th = np.deg2rad(a)
        upos = xc * np.cos(th) - zc * np.sin(th) + (nu - 1) / 2.0   # (nz, nx)
        i0 = np.floor(upos).astype(np.int64)
        f = upos - i0
        i1 = i0 + 1
        w0 = (1 - f) * ((i0 >= 0) & (i0 < nu))
        w1 = f * ((i1 >= 0) & (i1 < nu))
        i0 = np.clip(i0, 0, nu - 1)
        i1 = np.clip(i1, 0, nu - 1)
        qm = q[m]                                           # (ny, nu)
        out += dth[m] * (w0[:, None, :] * qm[:, i0].transpose(1, 0, 2)
                         + w1[:, None, :] * qm[:, i1].transpose(1, 0, 2))
    return out.astype(np.float32)


def angle_weights(angles_deg) -> np.ndarray:
    """Angular integration weights (radians) for possibly uneven sampling."""
    a = np.sort(np.deg2rad(np.asarray(angles_deg, dtype=np.float64)))
    order = np.argsort(np.deg2rad(np.asarray(angles_deg, dtype=np.float64)))
    if len(a) == 1:
        w = np.array([np.pi])
    else:
        mids = 0.5 * (a[1:] + a[:-1])
        lo = np.concatenate([[a[0] - (mids[0] - a[0])], mids])
        hi = np.concatenate([mids, [a[-1] + (a[-1] - mids[-1])]])
        w = hi - lo
    out = np.empty_like(w)
    out[order] = w
    return out


def wbp(proj: np.ndarray, angles_deg, nz: int, nx: int, cutoff=0.35,
        falloff=0.035) -> np.ndarray:
    """Weighted backprojection with an IMOD-like radial filter."""
    return backproject_fbp(ramp_filter(proj, cutoff, falloff), angles_deg, nz, nx)


def valid_detector_mask(angles_deg, nz: int, nx: int, nu: int | None = None):
    """Detector pixels whose ray stays inside the box for the whole slab.

    Used to restrict data-consistency losses on real data, where the real
    specimen extends beyond the reconstructed box (interior problem).
    Returns bool array (n_tilts, nu).
    """
    nu = nx if nu is None else nu
    out = np.zeros((len(angles_deg), nu), dtype=bool)
    uc = _centered(nu)
    for m, a in enumerate(angles_deg):
        th = np.deg2rad(a)
        half = ((nx - 1) / 2.0 - (nz - 1) / 2.0 * abs(np.tan(th))) * np.cos(th)
        out[m] = np.abs(uc) <= max(half - 1, 0)
    return out
