"""Unit tests that need only NumPy/SciPy (run: python -m pytest tests -q)."""
import numpy as np
import pytest

from cubench import geometry_np as g
from cubench import metrics as M
from cubench import phantoms, realdata as R


def test_adjoint_exact():
    rng = np.random.default_rng(0)
    nz, ny, nx = 20, 3, 36
    ang = np.arange(-70, 71, 5.0)
    v = rng.standard_normal((nz, ny, nx)).astype(np.float32)
    p = rng.standard_normal((len(ang), ny, nx)).astype(np.float32)
    lhs = float((g.forward(v, ang) * p).sum())
    rhs = float((v * g.adjoint(p, ang, nz, nx)).sum())
    assert abs(lhs - rhs) / abs(lhs) < 1e-5


def test_line_integral_and_fbp_amplitude():
    n = 128
    z, x = np.mgrid[:n, :n] - (n - 1) / 2
    disk = ((x**2 + z**2) < 30**2).astype(np.float32)[:, None, :]
    ang = np.arange(-89.5, 90, 1.0)
    pr = g.forward(disk, ang)
    assert np.allclose(pr[:, 0, n // 2], 60, atol=1.0)          # chord through centre
    rec = g.backproject_fbp(g.ramp_filter(pr), ang, n, n)
    assert abs(rec[54:74, 0, 54:74].mean() - 1) < 0.05
    assert abs(rec[2:12, 0, 2:12].mean()) < 0.05


def test_wbp_has_no_wedge_information():
    v = phantoms.make_phantom(3, (64, 96, 96))
    ang = np.arange(-60, 61, 3.0)
    rec = g.wbp(g.forward(v, ang), ang, 64, 96)
    m, _ = M.gt_metrics(rec, v, 60)
    assert m["wedge_fsc_auc"] < 0.1          # WBP cannot fill the wedge
    assert m["pcc"] > 0.4
    m2, _ = M.gt_metrics(v, v, 60)
    assert m2["wedge_fsc_auc"] > 0.95 and m2["pcc"] > 0.999


def test_phantom_deterministic():
    a = phantoms.make_phantom(7, (48, 64, 64))
    b = phantoms.make_phantom(7, (48, 64, 64))
    c = phantoms.make_phantom(8, (48, 64, 64))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_simulated_noise_level():
    rng = np.random.default_rng(1)
    v = phantoms.make_phantom(2, (48, 64, 64))
    ang = np.arange(-60, 61, 6.0)
    full, e, o, clean = phantoms.simulate_tilt_series(v, ang, 0.5, rng, g.forward)
    snr = clean.var() / (full - clean).var()
    assert 0.4 < snr < 0.6


def test_xf_shift_convention():
    img = np.zeros((64, 64), np.float32)
    img[20, 30] = 1.0
    out = R.apply_xf(img, np.eye(2), np.array([5.0, -3.0]), order=1)   # DX=5, DY=-3
    yy, xx = np.unravel_index(np.argmax(out), out.shape)
    assert (yy, xx) == (17, 35)


def test_xf_rotation_convention():
    img = np.zeros((65, 65), np.float32)
    img[32, 42] = 1.0                                   # +10 px in x from centre
    th = np.deg2rad(90)
    A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    out = R.apply_xf(img, A, np.zeros(2), order=1)
    yy, xx = np.unravel_index(np.argmax(out), out.shape)
    assert (yy, xx) == (42, 32)                         # (x, y)=(10,0) -> (0,10)


def test_fourier_bin_preserves_mean():
    rng = np.random.default_rng(0)
    im = rng.random((128, 96)).astype(np.float32) + 3
    b = R.fourier_bin(im, 4)
    assert b.shape == (32, 24) and abs(b.mean() - im.mean()) < 1e-3


def test_fsc_crossing_interpolation():
    f = np.linspace(0.01, 0.5, 50)
    c = 1 - f / 0.5
    assert abs(M.crossing(f, c, 0.5) - 0.25) < 0.01


def test_heldout_scores_detect_signal():
    rng = np.random.default_rng(0)
    v = phantoms.make_phantom(4, (48, 64, 96))
    ang = np.array([50.0, 55.0, 60.0])
    clean = g.forward(v, ang)
    meas = clean + rng.standard_normal(clean.shape).astype(np.float32) * clean.std()
    good, *_ = M.heldout_projection_scores(clean, meas, fmax=0.25)
    bad, *_ = M.heldout_projection_scores(rng.standard_normal(clean.shape), meas, fmax=0.25)
    assert good.mean() > bad.mean() + 0.2


def test_tilt_and_wedge_splits():
    ang = np.arange(-60, 61, 3.0)
    st = np.arange(len(ang))[:, None, None] * np.ones((1, 2, 2))
    e, ae, o, ao = R.tilt_split(st, ang)
    assert len(set(ae) & set(ao)) == 0 and len(ae) + len(ao) == len(ang)
    ii, it = R.wedge_test_split(ae, ao, 45)
    assert np.all(np.abs(ae[ii]) <= 45) and np.all(np.abs(ao[it]) > 45)
