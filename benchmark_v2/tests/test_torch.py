"""Checks that need PyTorch (run on the GPU machine: python -m pytest tests -q)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cubench import geometry_np as g                       # noqa: E402
from cubench.geometry_torch import TomoOperator           # noqa: E402
from cubench.model import CryoUnroll                       # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _data():
    rng = np.random.default_rng(0)
    nz, ny, nx = 24, 5, 40
    ang = np.arange(-60, 61, 5.0)
    v = rng.standard_normal((nz, ny, nx)).astype(np.float32)
    p = rng.standard_normal((len(ang), ny, nx)).astype(np.float32)
    return nz, ny, nx, ang, v, p


def test_forward_matches_numpy():
    nz, ny, nx, ang, v, _ = _data()
    op = TomoOperator(ang, nz, nx, device=DEV)
    t = op.forward(torch.as_tensor(v, device=DEV)).cpu().numpy()
    assert np.allclose(t, g.forward(v, ang), atol=1e-3, rtol=1e-4)


def test_adjoint_matches_numpy_and_is_adjoint():
    nz, ny, nx, ang, v, p = _data()
    op = TomoOperator(ang, nz, nx, device=DEV)
    a = op.adjoint(torch.as_tensor(p, device=DEV)).cpu().numpy()
    assert np.allclose(a, g.adjoint(p, ang, nz, nx), atol=1e-3, rtol=1e-4)
    lhs = (op.forward(torch.as_tensor(v, device=DEV)).cpu().numpy() * p).sum()
    assert abs(lhs - (v * a).sum()) / abs(lhs) < 1e-4


def test_wbp_matches_numpy():
    nz, ny, nx, ang, v, p = _data()
    op = TomoOperator(ang, nz, nx, device=DEV)
    t = op.wbp(torch.as_tensor(p, device=DEV)).cpu().numpy()
    assert np.allclose(t, g.wbp(p, ang, nz, nx), atol=1e-3, rtol=1e-3)


def test_normalise():
    nz, ny, nx, ang, *_ = _data()
    op = TomoOperator(ang, nz, nx, device=DEV)
    op.normalise()
    x = torch.randn(nz, 3, nx, device=DEV)
    for _ in range(30):
        x = op.adjoint(op.forward(x)); x = x / x.norm()
    assert abs(op.adjoint(op.forward(x)).norm().item() - 1) < 0.02


def test_model_starts_as_physics_only_and_runs_backward():
    nz, ny, nx, ang, v, _ = _data()
    from cubench.geometry_torch import get_operator
    op = get_operator(ang, nz, nx, device=DEV)
    m = CryoUnroll("paper").to(DEV)
    y = torch.as_tensor(g.forward(np.abs(v), ang), device=DEV)
    out = m(y, op)
    assert out.shape == (nz, ny, nx)
    out.mean().backward()
    assert m.alpha.grad is not None
    # zero-initialised last layer: regulariser output is exactly zero at start
    assert float(m.regs[0](torch.randn(nz, ny, nx, device=DEV)).abs().max()) == 0.0


def test_real_data_options_zsupport_and_detmask():
    from cubench.geometry_torch import get_operator
    nz, ny, nx = 40, 6, 48
    ang = np.arange(-45, 46, 3.0)
    op = get_operator(ang, nz, nx, device=DEV)
    m = CryoUnroll("paper", nonneg=False, z_margin=6).to(DEV)
    y = torch.randn(len(ang), ny, nx, device=DEV)
    dm = op.detector_mask()[:, None, :].float()
    out = m(y, op, det_mask=dm)
    assert torch.isfinite(out).all()
    assert out[:3].abs().max().item() == 0.0 and out[-3:].abs().max().item() == 0.0   # support
    out.pow(2).mean().backward()
    m.eval()
    rec = m.reconstruct(y.cpu().numpy(), ang, nz, device=DEV, slab=4)
    assert rec.shape == (nz, ny, nx) and np.isfinite(rec).all()


def test_highpass_taper():
    from cubench.realdata import highpass_taper
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:64, :80]
    st = (rng.standard_normal((3, 64, 80)) + 5 * xx / 80).astype(np.float32)   # slow ramp
    h = highpass_taper(st, sigma_px=10, taper_px=8)
    assert abs(np.corrcoef(h[0].ravel(), xx.ravel())[0, 1]) < 0.1
    assert np.allclose(h[:, 0, :], 0) and np.allclose(h[:, :, 0], 0)
