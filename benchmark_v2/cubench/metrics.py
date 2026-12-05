"""Quantitative metrics (NumPy only, so they can be unit-tested anywhere).

Ground-truth metrics (synthetic data)
------------------------------------
Every method returns densities on its own arbitrary scale, so before MSE/PSNR/
SSIM each reconstruction is mapped to the ground truth by the least-squares
affine fit  a*x + b  (identical treatment for all methods).  PCC and FSC are
scale invariant.

* FSC against the ground truth uses the 0.5 threshold, the criterion that
  corresponds to the 0.143 half-map criterion when one of the two maps is
  noise-free (Rosenthal & Henderson, 2003).
* FSC-AUC: mean FSC over all shells up to Nyquist (area under the curve,
  normalised to [0, 1]); this captures gains that do not move the 0.5
  crossing (Reviewer 1).
* Wedge-FSC: the FSC restricted to Fourier voxels inside the missing wedge
  (|k_z| > |k_x| tan(theta_max + 5 deg); the 5 deg margin excludes voxels
  next to the last measured plane that interpolation partly fills).  A reconstruction with no missing-wedge
  restoration has wedge-FSC ~ 0; this is a direct measure of recovered
  missing-wedge information (Reviewer 2).
* Directional (cone) FSC along Z and X quantifies anisotropy.

Real-data metric (no ground truth)
----------------------------------
* Held-out projection FRC: a reconstruction computed from a subset of tilts
  is re-projected at tilts that were *not* used, and compared to the
  measured images at those tilts (independent noise) by Fourier ring
  correlation.  For tilts outside the input range this measures genuine
  missing-wedge prediction on real data (cf. ICON/MBIR validation: Deng et
  al., 2016; Yan et al., 2019; Cardone et al., 2005).
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ basics
def affine_fit(x: np.ndarray, ref: np.ndarray, mask=None) -> np.ndarray:
    xs, rs = (x, ref) if mask is None else (x[mask], ref[mask])
    A = np.stack([xs.ravel().astype(np.float64), np.ones(xs.size)], 1)
    (a, b), *_ = np.linalg.lstsq(A, rs.ravel().astype(np.float64), rcond=None)
    return (a * x + b).astype(np.float32)


def mse(x, ref):
    return float(np.mean((x.astype(np.float64) - ref) ** 2))


def psnr(x, ref):
    """PSNR in dB with peak = max(ref) - min(ref)."""
    peak = float(ref.max() - ref.min())
    return float(10 * np.log10(peak ** 2 / max(mse(x, ref), 1e-20)))


def snr_linear(x, ref):
    """Signal-to-error power ratio var(ref)/MSE (a plain ratio, not dB)."""
    return float(np.var(ref.astype(np.float64)) / max(mse(x, ref), 1e-20))


def pcc(x, ref):
    a = x.astype(np.float64).ravel() - x.mean()
    b = ref.astype(np.float64).ravel() - ref.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b) + 1e-30))


def ssim3d(x, ref, sigma=1.5):
    """Gaussian-window SSIM (Wang et al., 2004) in 3D."""
    from scipy.ndimage import gaussian_filter
    x = x.astype(np.float64)
    y = ref.astype(np.float64)
    L = float(y.max() - y.min())
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mx, my = gaussian_filter(x, sigma), gaussian_filter(y, sigma)
    sxx = gaussian_filter(x * x, sigma) - mx * mx
    syy = gaussian_filter(y * y, sigma) - my * my
    sxy = gaussian_filter(x * y, sigma) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx**2 + my**2 + C1) * (sxx + syy + C2))
    return float(s.mean())


# ---------------------------------------------------------------- Fourier
def _freq_grid(shape):
    """Frequencies (cycles/voxel) for a volume v[z,y,x]; radius normalised so
    that 0.5 = Nyquist along each axis."""
    kz = np.fft.fftfreq(shape[0])[:, None, None]
    ky = np.fft.fftfreq(shape[1])[None, :, None]
    kx = np.fft.fftfreq(shape[2])[None, None, :]
    r = np.sqrt(kz**2 + ky**2 + kx**2)
    return kz, ky, kx, r


def fsc(a, b, n_shells=None, region=None):
    """FSC between volumes a and b.  ``region`` is an optional boolean mask in
    Fourier space (same shape) restricting the voxels used.
    Returns (freq [cycles/voxel], fsc, n_voxels_per_shell)."""
    A = np.fft.fftn(a.astype(np.float64))
    B = np.fft.fftn(b.astype(np.float64))
    *_, r = _freq_grid(a.shape)
    n_shells = n_shells or min(a.shape) // 2
    edges = np.linspace(0, 0.5, n_shells + 1)
    idx = np.digitize(r, edges) - 1
    valid = (idx >= 0) & (idx < n_shells)
    if region is not None:
        valid &= region
    idx = np.where(valid, idx, n_shells)
    num = np.bincount(idx.ravel(), (A * np.conj(B)).real.ravel(), n_shells + 1)[:n_shells]
    pa = np.bincount(idx.ravel(), (np.abs(A) ** 2).ravel(), n_shells + 1)[:n_shells]
    pb = np.bincount(idx.ravel(), (np.abs(B) ** 2).ravel(), n_shells + 1)[:n_shells]
    cnt = np.bincount(idx.ravel(), None, n_shells + 1)[:n_shells]
    f = 0.5 * (edges[1:] + edges[:-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num / np.sqrt(pa * pb)
    c[cnt == 0] = np.nan
    return f, c, cnt


def crossing(freq, curve, threshold):
    """First frequency at which the curve drops below ``threshold`` (linear
    interpolation between shells).  Returns Nyquist (0.5) if it never does."""
    c = np.nan_to_num(curve, nan=0.0)
    below = np.where(c < threshold)[0]
    below = below[below > 0]
    if len(below) == 0:
        return float(freq[-1])
    i = below[0]
    f0, f1, c0, c1 = freq[i - 1], freq[i], c[i - 1], c[i]
    return float(f0 + (c0 - threshold) * (f1 - f0) / (c0 - c1 + 1e-12))


def auc(freq, curve, fmax=0.5):
    m = freq <= fmax
    c = np.clip(np.nan_to_num(curve[m]), 0, 1)
    return float(np.trapezoid(c, freq[m]) / (freq[m][-1] - freq[m][0])) if m.sum() > 1 else float("nan")


def wedge_mask(shape, theta_max_deg):
    """True inside the missing wedge: |k_z| > |k_x| * tan(theta_max)."""
    kz, ky, kx, _ = _freq_grid(shape)
    m = np.abs(kz) > np.abs(kx) * np.tan(np.deg2rad(theta_max_deg)) + 1e-12
    return np.broadcast_to(m, shape)


def cone_mask(shape, axis: str, half_angle_deg=30.0):
    kz, ky, kx, r = _freq_grid(shape)
    k = {"z": kz, "y": ky, "x": kx}[axis]
    return np.broadcast_to(np.abs(k) >= r * np.cos(np.deg2rad(half_angle_deg)), shape)


def gt_metrics(rec, gt, theta_max, voxel_nm=1.0, prefix="", wedge_margin=5.0):
    """All ground-truth metrics for one reconstruction."""
    fit = affine_fit(rec, gt)
    f, c, _ = fsc(rec, gt)
    _, cw, _ = fsc(rec, gt, region=wedge_mask(gt.shape, theta_max + wedge_margin))
    _, cz, _ = fsc(rec, gt, region=cone_mask(gt.shape, "z"))
    _, cx, _ = fsc(rec, gt, region=cone_mask(gt.shape, "x"))
    f05 = crossing(f, c, 0.5)
    out = {
        "mse": mse(fit, gt), "psnr_db": psnr(fit, gt), "snr_linear": snr_linear(fit, gt),
        "pcc": pcc(rec, gt), "ssim": ssim3d(fit, gt),
        "fsc05_freq": f05, "fsc05_res_nm": voxel_nm / f05 if f05 > 0 else float("inf"),
        "fsc_auc": auc(f, c), "wedge_fsc_auc": auc(f, cw),
        "fscz05_freq": crossing(f, cz, 0.5), "fscx05_freq": crossing(f, cx, 0.5),
    }
    out["anisotropy_z_over_x"] = out["fscz05_freq"] / max(out["fscx05_freq"], 1e-6)
    curves = {"freq": f, "fsc": c, "wedge_fsc": cw, "fsc_z": cz, "fsc_x": cx}
    return {prefix + k: v for k, v in out.items()}, curves


# ----------------------------------------------------- real-data metrics
def frc_2d(a, b, n_rings=None, mask=None):
    """Fourier ring correlation of two images (after optional real-space
    mask/taper).  Returns (freq, frc)."""
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    if mask is not None:
        a, b = a * mask, b * mask
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.sqrt(fy**2 + fx**2)
    n_rings = n_rings or min(a.shape) // 2
    edges = np.linspace(0, 0.5, n_rings + 1)
    idx = np.digitize(r, edges) - 1
    idx = np.where((idx >= 0) & (idx < n_rings), idx, n_rings)
    num = np.bincount(idx.ravel(), (A * np.conj(B)).real.ravel(), n_rings + 1)[:n_rings]
    pa = np.bincount(idx.ravel(), (np.abs(A)**2).ravel(), n_rings + 1)[:n_rings]
    pb = np.bincount(idx.ravel(), (np.abs(B)**2).ravel(), n_rings + 1)[:n_rings]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (edges[1:] + edges[:-1]), num / np.sqrt(pa * pb)


def tapered_mask(shape, valid_cols=None, edge=16):
    """Separable cosine taper; ``valid_cols`` (bool, len nu) restricts X."""
    ny, nu = shape
    def taper(n, lo, hi):
        w = np.zeros(n)
        w[lo:hi] = 1.0
        e = min(edge, max((hi - lo) // 4, 1))
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, e))
        w[lo:lo + e] = ramp
        w[hi - e:hi] = ramp[::-1]
        return w
    wy = taper(ny, 0, ny)
    if valid_cols is not None and valid_cols.any():
        cols = np.where(valid_cols)[0]
        wx = taper(nu, cols[0], cols[-1] + 1)
    else:
        wx = taper(nu, 0, nu)
    return wy[:, None] * wx[None, :]


def heldout_projection_scores(reproj, measured, valid_cols=None, fmax=0.25):
    """Compare re-projections with measured held-out tilt images.

    reproj, measured: (n_heldout, ny, nu).  Returns per-tilt FRC-AUC up to
    ``fmax`` cycles/pixel and the per-tilt normalised cross-correlation after
    a low-pass to ``fmax`` (both scale-invariant)."""
    aucs, nccs, curves = [], [], []
    for m in range(reproj.shape[0]):
        vc = None if valid_cols is None else valid_cols[m]
        msk = tapered_mask(reproj.shape[1:], vc)
        f, c = frc_2d(reproj[m], measured[m], mask=msk)
        curves.append(c)
        aucs.append(auc(f, c, fmax))
        nccs.append(pcc(_lowpass2d(reproj[m] * msk, fmax), _lowpass2d(measured[m] * msk, fmax)))
    return np.array(aucs), np.array(nccs), f, np.array(curves)


def _lowpass2d(img, fmax):
    F = np.fft.fft2(img - img.mean())
    fy = np.fft.fftfreq(img.shape[0])[:, None]
    fx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.fft.ifft2(F * (np.sqrt(fy**2 + fx**2) <= fmax)).real


# ------------------------------------------------------------ statistics
def paired_test(a, b):
    """Two-sided Wilcoxon signed-rank test of paired samples a vs b."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.allclose(a, b):
        return float("nan")
    return float(wilcoxon(a, b).pvalue)


def bootstrap_ci(x, n=5000, seed=0, alpha=0.05):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
