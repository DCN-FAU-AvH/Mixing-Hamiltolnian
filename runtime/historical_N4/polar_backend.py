"""Polar FP64 CUDA graphs over the revised marker objective.

The existing full-trajectory cache and graph-backed objective are inherited.
Only five fixed-shape Torch arithmetic blocks are captured. The original
Newton finite/convergence/determinant decisions remain on the host in order;
no Polar Triton approximation, validation trajectory, or extra norm is added.
"""
import torch

from cached_marker import CachedMarkerModel
from graph_cached_marker import GraphCachedMarkerModel
from graph_marker import C1CudaGraphs, SplitC1Arithmetic, solve_after_check
from utils.tools_polar import (
    _get_5circles_centers, _doswell_profile,
    _doswell_velocity_cartesian, _doswell_jacobian_cartesian,
)


class FixedPolarBasis:
    """Original basis/Jacobian arithmetic with immutable geometry tensors.

    The original helpers recreate these three constant device tensors on every
    call. Their same Python values, float64 dtype, order and device are retained;
    creation is moved to setup to permit CUDA graph capture without host copies.
    """
    def __init__(self, x0, R_max=0.5):
        centers = _get_5circles_centers(R_max)
        self.cx_t = torch.tensor([c[0] for c in centers], device=x0.device, dtype=x0.dtype)
        self.cy_t = torch.tensor([c[1] for c in centers], device=x0.device, dtype=x0.dtype)
        self.radii = torch.tensor([c[2] for c in centers], device=x0.device, dtype=x0.dtype)

    def basis(self, X):
        """
        Evaluates the two Doswell-type basis functions at Cartesian coordinates X.
        X: tensor of shape (2, N_particles) where X[0] is x, X[1] is y.

        Basis 1: Single Doswell vortex centered at origin.
        Basis 2: 5-circles Doswell (one center + four around).

        Returns: b1, b2 of shape (2, N_particles).
        """
        x = X[0]
        y = X[1]

        # --- Basis 1: single Doswell ---
        b1_x, b1_y = _doswell_velocity_cartesian(x, y)
        b1 = torch.stack((b1_x, b1_y), dim=0)

        # --- Basis 2: 5-circles Doswell (vectorized over all 5 centers) ---
        cx_t, cy_t, radii = self.cx_t, self.cy_t, self.radii

        # Offsets for all centers × all particles: (5, N)
        dx = x.unsqueeze(0) - cx_t.unsqueeze(1)
        dy = y.unsqueeze(0) - cy_t.unsqueeze(1)

        # Doswell velocity for all 5×N combinations
        eps = 1e-12
        r = torch.sqrt(dx ** 2 + dy ** 2 + eps ** 2)
        h, _ = _doswell_profile(r)
        g = h / r
        vx = -dy * g
        vy = dx * g

        # Cutoff: w(r) = (1 - (r/R)^2)^3 for r < R, else 0
        d = r / radii.unsqueeze(1)
        base = (1.0 - d ** 2).clamp(min=0.0)
        w = base ** 3

        # Sum over 5 centers
        b2_x = (vx * w).sum(dim=0)
        b2_y = (vy * w).sum(dim=0)
        b2 = torch.stack((b2_x, b2_y), dim=0)

        return b1, b2

    def jacobian(self, X):
        """
        Evaluates the Jacobians of the two Doswell-type basis functions.
        Returns: gb1, gb2 of shape (2, 2, N_particles).
        Indices: gb[i, j, k] = d(v_i)/d(x_j) at particle k.
        """
        x = X[0]
        y = X[1]

        # --- Basis 1: single Doswell Jacobian ---
        dvx_dx, dvx_dy, dvy_dx, dvy_dy = _doswell_jacobian_cartesian(x, y)
        gb1 = torch.stack((
            torch.stack((dvx_dx, dvx_dy), dim=0),
            torch.stack((dvy_dx, dvy_dy), dim=0)
        ), dim=0)

        # --- Basis 2: 5-circles Jacobian (vectorized over all 5 centers) ---
        cx_t, cy_t, radii = self.cx_t, self.cy_t, self.radii

        dx = x.unsqueeze(0) - cx_t.unsqueeze(1)  # (5, N)
        dy = y.unsqueeze(0) - cy_t.unsqueeze(1)  # (5, N)

        eps = 1e-12
        r2 = dx ** 2 + dy ** 2 + eps ** 2
        r = torch.sqrt(r2)

        # Doswell profile and derived quantities
        h, hp = _doswell_profile(r)
        g = h / r
        Q = (hp * r - h) / (r * r2)

        # Velocities
        vx = -dy * g
        vy = dx * g

        # Jacobian components
        jxx = -dx * dy * Q
        jxy = -g - dy ** 2 * Q
        jyx = g + dx ** 2 * Q
        jyy = dx * dy * Q

        # Cutoff w and derivative wp
        d = r / radii.unsqueeze(1)
        base = (1.0 - d ** 2).clamp(min=0.0)
        w = base ** 3
        wp = 3.0 * (base ** 2) * (-2.0 * r / (radii.unsqueeze(1) ** 2))

        # Chain rule: d/dx [v * w] = J * w + v * (dw/dr * dr/dx)
        dw_dx = wp * dx / r
        dw_dy = wp * dy / r

        # Sum over 5 centers
        gb2_xx = (jxx * w + vx * dw_dx).sum(dim=0)
        gb2_xy = (jxy * w + vx * dw_dy).sum(dim=0)
        gb2_yx = (jyx * w + vy * dw_dx).sum(dim=0)
        gb2_yy = (jyy * w + vy * dw_dy).sum(dim=0)

        gb2 = torch.stack((
            torch.stack((gb2_xx, gb2_xy), dim=0),
            torch.stack((gb2_yx, gb2_yy), dim=0)
        ), dim=0)

        return gb1, gb2


def polar_residual_body(x, y, u, dt, tol, basis):
    mid = (x + y) / 2
    velocity = sum(uk * b for uk, b in zip(u, basis(mid)))
    res = y - x - dt * velocity
    finite = torch.isfinite(res).all()
    converged = torch.max(torch.abs(res)) <= tol * (1 + torch.max(torch.abs(x)))
    return mid, res, finite, converged


def polar_forward_matrix(mid, u, dt, jacobian):
    a = -dt / 2 * sum(uk * g for uk, g in zip(u, jacobian(mid)))
    a[0, 0] += 1
    a[1, 1] += 1
    det = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    singular = torch.any(torch.abs(det) < 1e-14)
    return a, det, singular


def polar_reverse_matrix(x, xnext, u, dt, jacobian):
    xm = (x + xnext) / 2
    jac = sum(uk * j for uk, j in zip(u, jacobian(xm)))
    a = -dt / 2 * jac.transpose(0, 1)
    a[0, 0] += 1
    a[1, 1] += 1
    det = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    singular = torch.any(torch.abs(det) < 1e-14)
    return xm, a, det, singular


def polar_reverse_update(xm, a, det, p, gradient_row, dt, basis):
    mid = solve_after_check(a, p, det)
    previous_p = 2 * mid - p
    pm = (p + previous_p) / 2
    updated = gradient_row.clone()
    for k, v in enumerate(basis(xm)):
        updated[k] += dt * torch.sum(pm * v)
    return previous_p, updated


class PolarCudaGraphs(C1CudaGraphs):
    """Polar blocks with the reviewed graph host control flow unchanged.

    `_capture`, `_check`, `step`, and `reverse` are inherited. Their three
    forward and two reverse boundaries, original guards, maxiter=30, tolerance
    and clone-on-return semantics therefore remain intact. No eager science
    fallback or optional trajectory comparison runs during initialization.
    """
    @torch.no_grad()
    def __init__(self, x0, dt, tol=2e-16, maxiter=30, check_limit=None):
        if not torch.cuda.is_available() or x0.device.type != 'cuda':
            raise RuntimeError('PolarCudaGraphs requires CUDA.')
        if x0.dtype != torch.float64 or x0.ndim != 2 or x0.shape[0] != 2:
            raise ValueError('Expected Polar state shape (2,N), float64.')
        SplitC1Arithmetic.__init__(self, dt, tol, maxiter, check_limit)
        self.shape = tuple(x0.shape)
        self.device = x0.device
        self.geometry = FixedPolarBasis(x0)
        self.x = x0.detach().clone()
        self.y = x0.detach().clone()
        self.xnext = x0.detach().clone()
        self.u = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.p = torch.zeros_like(self.x)
        self.gradient_row = torch.zeros_like(self.u)

        # Necessary graph setup only. Each graph is captured and replayed before
        # warming any dependent graph. Zero controls give nonsingular matrices.
        self.residual_graph, self.residual_output = self._capture(
            lambda: polar_residual_body(
                self.x, self.y, self.u, self.dt, self.tol, self.geometry.basis))
        self.matrix_graph, self.matrix_output = self._capture(
            lambda: polar_forward_matrix(
                self.residual_output[0], self.u, self.dt, self.geometry.jacobian))

        def update():
            a, det, _ = self.matrix_output
            self.y.copy_(self.y - solve_after_check(a, self.residual_output[1], det))
            return self.y

        self.update_graph, self.update_output = self._capture(update)
        self.reverse_matrix_graph, self.reverse_matrix_output = self._capture(
            lambda: polar_reverse_matrix(
                self.x, self.xnext, self.u, self.dt, self.geometry.jacobian))
        self.reverse_update_graph, self.reverse_update_output = self._capture(
            lambda: polar_reverse_update(
                *self.reverse_matrix_output[:3], self.p, self.gradient_row,
                self.dt, self.geometry.basis))
        torch.cuda.synchronize(self.device)


class PolarCachedMarkerModel(GraphCachedMarkerModel):
    """D1/D2 model: revised objective, one trajectory cache, Polar graph blocks.

    Q is passed as `control_matrix` to the shared MarkerModel constructor.
    The inherited penalty uses `.5*dt*sum(u*(u@Q))` and coordinate gradient
    `dt*(u@Q)`, retaining both off-diagonal terms of the fixed contract.
    """
    def __init__(self, config, *args, **kwargs):
        CachedMarkerModel.__init__(self, config, *args, **kwargs)
        self.kernels = PolarCudaGraphs(
            self.x0, self.dt, self.midpoint_tol, check_limit=self.check_limit)
        self.backend = 'polar_torch_cuda_graph'
