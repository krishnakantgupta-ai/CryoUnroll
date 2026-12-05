"""CryoUnroll: unrolled physics-constrained gradient descent.

Faithful to the manuscript (Section 2.2):
    x^0     = init(y)                                  (WBP, or max(0, A^T y))
    g^k     = A^T (A x^k - y)
    x~^k    = x^k - alpha_k g^k                        (alpha_k learnable, init 1)
    x^{k+1} = P( x~^k + beta * R_k(x~^k) )             (beta = 0.1 fixed)
with R_k a stage-specific 3-layer 3D CNN (1->16->16->1, PReLU, last layer
zero-initialised) and P = ReLU (non-negativity) or identity.

A, A^T are the exact, normalised (||A|| = 1) operators of
:mod:`cubench.geometry_torch`, so unit step sizes are stable.

Two variants are provided:
  * ``paper``  - exactly the published architecture (K=3, width 16, 3 layers);
  * ``large``  - K=6, width 32, 5 dilated layers (receptive field 21^3),
                 reported as an ablation of capacity.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint

from .geometry_torch import TomoOperator, get_operator


class Regulariser(nn.Module):
    def __init__(self, width=16, n_layers=3, dilations=None):
        super().__init__()
        dilations = dilations or [1] * n_layers
        layers, cin = [], 1
        for i in range(n_layers):
            last = i == n_layers - 1
            cout = 1 if last else width
            d = dilations[i]
            conv = nn.Conv3d(cin, cout, 3, padding=d, dilation=d)
            if last:
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)
            else:
                nn.init.kaiming_normal_(conv.weight, nonlinearity="leaky_relu")
                nn.init.zeros_(conv.bias)
            layers.append(conv)
            if not last:
                layers.append(nn.PReLU(cout))
            cin = cout
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # x: (nz, ny, nx)
        return self.net(x[None, None])[0, 0]


VARIANTS = {
    "paper": dict(K=3, width=16, n_layers=3, dilations=[1, 1, 1]),
    "large": dict(K=6, width=32, n_layers=5, dilations=[1, 2, 4, 2, 1]),
}


def _res(r, M):
    return r if M is None else r * M


class CryoUnroll(nn.Module):
    def __init__(self, variant="paper", beta=0.1, nonneg=True, init="wbp", z_margin=0,
                 wbp_cutoff=0.35, wbp_falloff=0.035):
        super().__init__()
        cfg = VARIANTS[variant]
        self.K = cfg["K"]
        self.beta = beta
        self.nonneg = nonneg
        self.init = init
        # z_margin > 0: support constraint - the top/bottom z_margin slices of the
        # box are forced to zero (soft 8-voxel edge). Used for real data, where
        # otherwise unexplained low-frequency signal is parked on the box faces.
        self.z_margin = int(z_margin)
        self.checkpoint = True        # gradient checkpointing of A^T(Ax-y) to save memory
        self.wbp_cutoff, self.wbp_falloff = wbp_cutoff, wbp_falloff
        self.alpha = nn.Parameter(torch.ones(self.K))
        self.regs = nn.ModuleList(
            Regulariser(cfg["width"], cfg["n_layers"], cfg["dilations"]) for _ in range(self.K))
        # learnable global scale mapping the WBP initialisation into the
        # normalised-operator units (initialised by least squares at first use)
        self.register_buffer("init_scale", torch.tensor(0.0))

    def _P(self, x):
        return torch.relu(x) if self.nonneg else x

    def _zsupport(self, nz, device):
        if self.z_margin <= 0 or nz <= 2 * self.z_margin + 2:
            return None
        z = torch.arange(nz, device=device, dtype=torch.float32)
        d = torch.minimum(z, nz - 1 - z) - self.z_margin           # <0 inside the margin
        return torch.clamp(d / 8, 0, 1).view(nz, 1, 1)

    def forward(self, y_phys: torch.Tensor, op: TomoOperator, return_all=False,
                det_mask=None, support=True):
        """y_phys: physical tilt stack (M, ny, nu) for this operator's angles.
        det_mask: optional (M, 1, nu) mask of detector pixels whose rays stay
        inside the box; residuals outside it are ignored (interior problem).
        support: apply the z-support constraint (if z_margin > 0)."""
        y = y_phys * op.scale                    # normalised units
        zs = self._zsupport(op.nz, y.device) if support else None
        Pz = (lambda v: self._P(v) * zs) if zs is not None else self._P
        M = det_mask
        if self.init == "wbp":
            x = op.wbp(y_phys, self.wbp_cutoff, self.wbp_falloff)
            if self.init_scale.item() == 0.0:
                with torch.no_grad():            # scale so that A x ~ y (LS, valid rays only)
                    Ax = _res(op.forward(x), M)
                    sc = ((Ax * _res(y, M)).sum() / (Ax * Ax).sum().clamp_min(1e-12)).item()
                    self.init_scale.fill_(sc if sc > 1e-3 else 1.0)
            x = Pz(x * self.init_scale)
        else:
            x = Pz(op.adjoint(y))
        xs = [x]
        for k in range(self.K):
            if self.training and self.checkpoint:
                g = torch.utils.checkpoint.checkpoint(
                    lambda v: op.adjoint(_res(op.forward(v) - y, M)), x, use_reentrant=False)
            else:
                g = op.adjoint(_res(op.forward(x) - y, M))
            xt = x - self.alpha[k] * g
            if self.training and self.checkpoint:
                # checkpoint the CNN too: its 3D activations dominate memory
                r = torch.utils.checkpoint.checkpoint(self.regs[k], xt, use_reentrant=False)
            else:
                r = self.regs[k](xt)
            x = Pz(xt + self.beta * r)
            xs.append(x)
        return xs if return_all else x

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def reconstruct(self, y_phys, angles, nz, device="cuda", slab=32, halo=None, use_det_mask=None):
        """Reconstruct a full tomogram slab-by-slab along Y (exact: the
        geometry is separable in Y; the CNN halo is cropped)."""
        if halo is None:
            # receptive-field radius along Y: K stages x sum of dilations
            per_stage = sum(m.dilation[0] for m in self.regs[0].net if isinstance(m, nn.Conv3d))
            halo = self.K * per_stage + 2
        M, ny, nu = y_phys.shape
        op = get_operator(angles, nz, nu, device=device)
        if use_det_mask is None:
            use_det_mask = self.z_margin > 0          # real-data setting
        dm = op.detector_mask()[:, None, :].float() if use_det_mask else None
        out = torch.zeros(nz, ny, nu, device="cpu")
        y_phys = torch.as_tensor(y_phys)
        for y0 in range(0, ny, slab):
            y1 = min(y0 + slab, ny)
            a, b = max(0, y0 - halo), min(ny, y1 + halo)
            rec = self.forward(y_phys[:, a:b].to(device), op, det_mask=dm)
            out[:, y0:y1] = rec[:, y0 - a:y0 - a + (y1 - y0)].cpu()
        return out.numpy()
