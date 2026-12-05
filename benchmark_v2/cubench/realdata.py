"""Real tilt-series preparation: alignment, binning, normalisation, splits."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform


# ------------------------------------------------------------------- I/O
def read_mrc(path):
    """Read an MRC file -> (float32 array, voxel size in A or None).
    Uses mrcfile when installed; otherwise a minimal MRC2014 reader."""
    try:
        import mrcfile
    except ImportError:
        return _read_mrc_min(path)
    with mrcfile.open(path, permissive=True) as m:
        data = np.asarray(m.data, dtype=np.float32).copy()
        vs = float(m.voxel_size.x) if m.voxel_size.x else None
    return data, vs


def write_mrc(path, data, voxel_size=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        import mrcfile
    except ImportError:
        return _write_mrc_min(path, data, voxel_size)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(data, dtype=np.float32))
        if voxel_size:
            m.voxel_size = voxel_size


_MODES = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}


def _read_mrc_min(path):
    with open(path, "rb") as f:
        h = f.read(1024)
        ints = np.frombuffer(h[:40], "<i4")
        nx, ny, nz, mode = ints[0], ints[1], ints[2], ints[3]
        mx = np.frombuffer(h[28:32], "<i4")[0]
        cella = np.frombuffer(h[40:52], "<f4")
        next_ = np.frombuffer(h[92:96], "<i4")[0]
        f.seek(1024 + next_)
        d = np.fromfile(f, dtype=np.dtype(_MODES[int(mode)]).newbyteorder("<"), count=nx * ny * nz)
    vs = float(cella[0] / mx) if mx else None
    return d.reshape(nz, ny, nx).astype(np.float32), vs


def _write_mrc_min(path, data, voxel_size=None):
    d = np.ascontiguousarray(data, dtype="<f4")
    if d.ndim == 2:
        d = d[None]
    nz, ny, nx = d.shape
    h = np.zeros(256, "<i4")
    h[0:3] = (nx, ny, nz); h[3] = 2; h[7:10] = (nx, ny, nz)
    vs = voxel_size or 1.0
    hf = h.view("<f4")
    hf[10:13] = (nx * vs, ny * vs, nz * vs); hf[13:16] = 90.0
    h[16:19] = (1, 2, 3)
    hf[19], hf[20], hf[21] = d.min(), d.max(), d.mean()
    h[27] = 20140
    b = bytearray(h.tobytes())
    b[208:212] = b"MAP "
    b[212:216] = bytes([0x44, 0x44, 0, 0])
    with open(path, "wb") as f:
        f.write(bytes(b)); f.write(d.tobytes())


def read_xf(path):
    rows = [list(map(float, l.split())) for l in open(path) if l.strip()]
    a = np.array(rows)
    A = a[:, :4].reshape(-1, 2, 2)          # [[A11, A12], [A21, A22]]
    d = a[:, 4:6]                           # DX, DY
    return A, d


def read_tlt(path):
    return np.array([float(l.split()[0]) for l in open(path) if l.strip()])


# ------------------------------------------------------------- geometry
def apply_xf(img, A, d, order=1):
    """Apply an IMOD .xf line to one image (as newstack -xform).

    IMOD maps raw coordinates (x, y), relative to the image centre, to aligned
    coordinates x' = A x + d.  We sample raw = A^-1 (x' - d).  Arrays are
    indexed [row=y, col=x]."""
    ny, nx = img.shape
    c = np.array([(ny - 1) / 2.0, (nx - 1) / 2.0])            # (y, x) centre
    Ainv = np.linalg.inv(A)
    M = np.array([[Ainv[1, 1], Ainv[1, 0]], [Ainv[0, 1], Ainv[0, 0]]])   # (row,col) order
    drc = np.array([d[1], d[0]])
    offset = c - M @ (c + drc)
    return affine_transform(img, M, offset=offset, order=order, mode="constant",
                            cval=float(img.mean()))


def fourier_bin(img, factor):
    """Fourier cropping by an integer or float factor (anti-aliased)."""
    if factor == 1:
        return img.astype(np.float32)
    ny, nx = img.shape
    my, mx = int(round(ny / factor)) // 2 * 2, int(round(nx / factor)) // 2 * 2
    F = np.fft.fftshift(np.fft.fft2(img))
    cy, cx = ny // 2, nx // 2
    Fc = F[cy - my // 2:cy + my // 2, cx - mx // 2:cx + mx // 2]
    out = np.fft.ifft2(np.fft.ifftshift(Fc)).real * (my * mx) / (ny * nx)
    return out.astype(np.float32)


def normalise_tilts(stack, invert=True, edge_frac=0.0):
    """Per-tilt standardisation; inverts contrast so protein is positive."""
    out = np.empty_like(stack, dtype=np.float32)
    for i, im in enumerate(stack):
        e = int(edge_frac * min(im.shape))
        core = im[e:im.shape[0] - e, e:im.shape[1] - e] if e else im
        mu, sd = core.mean(), core.std() + 1e-8
        out[i] = ((mu - im) if invert else (im - mu)) / sd
    return out


def highpass_taper(stack, sigma_px=40.0, taper_px=32):
    """Remove slow background per tilt (subtract a Gaussian-blurred copy),
    re-standardise, and taper the image borders to zero with a cosine edge."""
    from scipy.ndimage import gaussian_filter
    out = np.empty_like(stack, dtype=np.float32)
    ny, nx = stack.shape[1:]
    def ramp(n):
        w = np.ones(n)
        e = min(taper_px, n // 4)
        if e > 0:
            r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, e))
            w[:e] = r; w[-e:] = r[::-1]
        return w
    win = ramp(ny)[:, None] * ramp(nx)[None, :]
    for i, im in enumerate(stack):
        h = im - gaussian_filter(im, sigma_px) if sigma_px and sigma_px > 0 else im - im.mean()
        h = (h - h.mean()) / (h.std() + 1e-8)
        out[i] = (h * win).astype(np.float32)
    return out


def prepare_stack(raw, angles, xf=None, pixel_A=None, target_A=10.0, invert=True,
                  highpass_sigma_px=0.0, taper_px=0):
    """raw (n, ny, nx) -> aligned, binned, normalised stack with tilt axis
    along Y, sorted by tilt angle.  Returns (stack, angles, pixel_A_out)."""
    raw = np.asarray(raw, dtype=np.float32)
    factor = 1.0 if (pixel_A is None or target_A is None) else target_A / pixel_A
    out = []
    for i in range(raw.shape[0]):
        im = raw[i]
        if xf is not None:
            A, d = xf
            im = apply_xf(im, A[i], d[i])
        out.append(fourier_bin(im, factor) if factor > 1.01 else im)
    st = np.stack(out)
    order = np.argsort(angles)
    st = normalise_tilts(st[order], invert=invert)
    if highpass_sigma_px or taper_px:
        st = highpass_taper(st, highpass_sigma_px, taper_px)
    return st, np.asarray(angles)[order], (pixel_A * factor if pixel_A else None)


# ---------------------------------------------------------------- splits
def tilt_split(stack, angles):
    """Even/odd split by tilt index (fallback when frames are unavailable).
    Returns (even_stack, even_angles, odd_stack, odd_angles)."""
    idx = np.arange(len(angles))
    e, o = idx % 2 == 0, idx % 2 == 1
    return stack[e], angles[e], stack[o], angles[o]


def wedge_test_split(angles_in, angles_target, theta_cut):
    """Indices for the artificial-missing-wedge test: inputs are tilts with
    |theta| <= theta_cut from one split, targets are tilts with |theta| >
    theta_cut from the other (independent) split."""
    a_in = np.where(np.abs(angles_in) <= theta_cut + 1e-6)[0]
    a_tg = np.where(np.abs(angles_target) > theta_cut + 1e-6)[0]
    return a_in, a_tg
