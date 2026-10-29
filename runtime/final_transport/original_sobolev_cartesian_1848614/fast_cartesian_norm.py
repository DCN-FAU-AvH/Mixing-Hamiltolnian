"""Direct solution of the ORIGINAL Cartesian discrete mix-norm.

The replicate-Neumann dimensionless five-point Laplacian has DCT-II modes
cos(pi*k*(i+1/2)/N), eigenvalues -4*sin(pi*k/(2*N))**2.  No epsilon,
continuum wave-number replacement, energy-form norm, or polar operator is used.
The norm uses the original central/interior and one-sided/boundary gradients.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.fft import dctn, idctn


def original_stencil_numpy(u):
    """Literal original addition order, including all four replicate walls."""
    p = np.pad(u, ((1, 1), (1, 1)), mode='edge')
    return p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0*u


def original_gradient_norm_numpy(u, h):
    ux = np.zeros_like(u)
    uy = np.zeros_like(u)
    ux[1:-1, :] = (u[2:, :] - u[:-2, :])/(2*h)
    uy[:, 1:-1] = (u[:, 2:] - u[:, :-2])/(2*h)
    ux[0, :] = (u[1, :] - u[0, :])/h
    ux[-1, :] = (u[-1, :] - u[-2, :])/h
    uy[:, 0] = (u[:, 1] - u[:, 0])/h
    uy[:, -1] = (u[:, -1] - u[:, -2])/h
    return float(np.sqrt(np.sum(ux**2 + uy**2)*(h**2)))


class FastCartesianNorm:
    """FP64 DCT solve; solve(theta) -> eta, norm, diagnostics.

    Production uses N=500,h=1/500. Other square grids are for qualification.
    Uniform cell area makes weighted and unweighted relative residuals equal.
    A subsequent original Torch-stencil guard is REQUIRED by the driver;
    this NumPy diagnostic is an additional independent check, not a substitute.
    """
    def __init__(self, N=500, h=None, residual_tol=1e-8, workers=1):
        if isinstance(N, bool) or int(N) != N or N < 2:
            raise ValueError('N must be an integer >= 2')
        self.N = int(N)
        self.h = 1.0/N if h is None else float(h)
        if not np.isfinite(self.h) or self.h <= 0:
            raise ValueError('h must be finite and positive')
        if not np.isfinite(residual_tol) or not 0 < residual_tol <= 1e-6:
            raise ValueError('Residual tolerance must be positive and no looser than original 1e-6')
        self.tol = float(residual_tol)
        self.workers = int(workers)
        lam = -4*np.sin(np.pi*np.arange(self.N)/(2*self.N))**2
        self.eigenvalues = lam[:, None] + lam[None, :]
        self.inverse = np.zeros_like(self.eigenvalues)
        np.divide(1.0, self.eigenvalues, out=self.inverse, where=self.eigenvalues != 0)

    def solve(self, theta, *, meanfree_rhs=None):
        """Optional RHS must be formed by original Torch theta-mean(theta).

        DCT zero mode is set to zero (Neumann gauge). Any tiny nonzero
        compatibility defect left by finite-precision mean removal is included
        in the true residual; it is never hidden by a second RHS projection.
        """
        started = time.perf_counter()
        theta = np.asarray(theta)
        if theta.dtype != np.float64 or theta.shape != (self.N, self.N):
            raise ValueError('theta must have exact float64 square grid shape')
        if not np.isfinite(theta).all():
            raise ValueError('theta has non-finite entries')
        rhs = theta - theta.mean() if meanfree_rhs is None else np.asarray(meanfree_rhs)
        if rhs.dtype != np.float64 or rhs.shape != theta.shape or not np.isfinite(rhs).all():
            raise ValueError('meanfree_rhs must be finite float64 with theta shape')
        b = (self.h**2)*rhs
        hat = dctn(b, type=2, norm='ortho', workers=self.workers)
        hat *= self.inverse
        hat[0, 0] = 0.0
        eta = idctn(hat, type=2, norm='ortho', workers=self.workers)
        eta -= eta.mean()
        defect = original_stencil_numpy(eta) - b
        bnorm = float(np.linalg.norm(b))
        absolute = float(np.linalg.norm(defect))
        relative = absolute/(bnorm if bnorm > 0 else 1.0)
        value = original_gradient_norm_numpy(eta, self.h)
        passed = bool(np.isfinite(eta).all() and np.isfinite(value) and np.isfinite(relative) and relative <= self.tol)
        return eta, value, {
            'status': 'PASS' if passed else 'FAILED_TRUE_RESIDUAL',
            'relative_true_residual': relative,
            'absolute_true_residual': absolute,
            'weighted_absolute_true_residual': self.h*absolute,
            'rhs_l2': bnorm,
            'rhs_mean': float(rhs.mean()),
            'potential_mean': float(eta.mean()),
            'residual_tolerance': self.tol,
            'original_norm_cg_tolerance': 1e-6,
            'seconds': time.perf_counter() - started,
        }
