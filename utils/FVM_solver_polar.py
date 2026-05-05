import torch
import numpy as np
import scipy.sparse as sp
from typing import Callable, Optional, Tuple

from utils.tools_polar import (
    initialize_polar_grid,
    b1doswell_polar_fvm,
    b2_5circles_polar_fvm,
)


# ============================================================
# Sparse helpers
# ============================================================
def scipy_sparse_to_torch_coo(A, device, dtype=torch.float64):
    A_coo = A.tocoo()
    indices = torch.tensor(
        np.array([A_coo.row, A_coo.col]), device=device, dtype=torch.long
    )
    values = torch.tensor(np.array(A_coo.data), device=device, dtype=dtype)
    out = torch.sparse_coo_tensor(indices, values, size=A_coo.shape,
                                  device=device, dtype=dtype)
    return out.coalesce()


def spmv(A, x):
    if x.dim() == 1:
        x2 = x.unsqueeze(1)
    else:
        x2 = x
    return torch.sparse.mm(A, x2).squeeze(1)


def bicgstab(matvec, b, x0=None, tol=1e-10, maxiter=200):
    nrm_b = torch.linalg.norm(b)
    if nrm_b == 0:
        return torch.zeros_like(b), 0, 0.0
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    r_hat = r.clone()
    rho_old = torch.tensor(1.0, device=b.device, dtype=b.dtype)
    alpha = torch.tensor(1.0, device=b.device, dtype=b.dtype)
    omega = torch.tensor(1.0, device=b.device, dtype=b.dtype)
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    for it in range(1, maxiter + 1):
        rho_new = torch.dot(r_hat, r)
        if rho_new == 0:
            break
        beta = (rho_new / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = matvec(p)
        denom = torch.dot(r_hat, v)
        if denom == 0:
            break
        alpha = rho_new / denom
        s = r - alpha * v
        if torch.linalg.norm(s) / nrm_b < tol:
            x = x + alpha * p
            return x, it, (torch.linalg.norm(b - matvec(x)) / nrm_b).item()
        t = matvec(s)
        t_dot_t = torch.dot(t, t)
        if t_dot_t == 0:
            break
        omega = torch.dot(t, s) / t_dot_t
        x = x + alpha * p + omega * s
        r = s - omega * t
        rel = (torch.linalg.norm(r) / nrm_b).item()
        if rel < tol:
            return x, it, rel
        if omega == 0:
            break
        rho_old = rho_new
    return x, maxiter, (torch.linalg.norm(b - matvec(x)) / nrm_b).item()


def cg(matvec, b, x0=None, tol=1e-10, maxiter=800):
    nrm_b = torch.linalg.norm(b)
    if nrm_b == 0:
        return torch.zeros_like(b), 0, 0.0
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    p = r.clone()
    rs_old = torch.dot(r, r)
    for it in range(1, maxiter + 1):
        Ap = matvec(p)
        denom = torch.dot(p, Ap)
        if denom == 0:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.dot(r, r)
        if torch.sqrt(rs_new).div(nrm_b).item() < tol:
            return x, it, torch.sqrt(rs_new).div(nrm_b).item()
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x, maxiter, (torch.linalg.norm(b - matvec(x)) / nrm_b).item()


# ============================================================
# Advection matrix assembly (polar grid)
# ============================================================
def _get_value(x):
    if hasattr(x, 'item'):
        return x.item()
    return x


def get_advection_matrix_sparse(grid, vr, vphi):
    from scipy.sparse import coo_matrix
    Nr = grid['Nr']
    Nphi = grid['Nphi']
    dr = _get_value(grid['dr'])
    dphi = _get_value(grid['dphi'])
    r_c = grid['r_centers'].cpu().numpy()
    r_f = grid['r_faces'].cpu().numpy()
    vr_np = vr.cpu().numpy()
    vphi_np = vphi.cpu().numpy()
    dim = Nr * Nphi
    rows, cols, data = [], [], []

    def add(r, c, v):
        rows.extend(r)
        cols.extend(c)
        data.extend(v)

    # Radial advection
    coef_F = r_f[:, None] * vr_np * 0.5
    inv_vol = 1.0 / (r_c * dr)
    for i in range(1, Nr):
        j_range = np.arange(Nphi)
        idx_L = (i - 1) * Nphi + j_range
        idx_R = i * Nphi + j_range
        flux_val = coef_F[i, j_range]
        add(idx_R, idx_L, (-flux_val * inv_vol[i]).tolist())
        add(idx_L, idx_R, (flux_val * inv_vol[i - 1]).tolist())

    # Azimuthal advection (periodic)
    coef_G = vphi_np * 0.5
    for i in range(Nr):
        factor_base = 1.0 / (r_c[i] * dphi)
        j_range = np.arange(Nphi)
        idx_L = i * Nphi + j_range
        idx_R = i * Nphi + ((j_range + 1) % Nphi)
        flux_val = coef_G[i, j_range]
        add(idx_R, idx_L, (-flux_val * factor_base).tolist())
        add(idx_L, idx_R, (flux_val * factor_base).tolist())

    return coo_matrix((data, (rows, cols)), shape=(dim, dim), dtype=np.float64).tocsc()


# ============================================================
# Laplacian matrix (polar grid, for mix-norm)
# ============================================================
def get_laplacian_matrix_sparse(grid):
    from scipy.sparse import coo_matrix
    Nr = grid['Nr']
    Nphi = grid['Nphi']
    dr = _get_value(grid['dr'])
    dphi = _get_value(grid['dphi'])
    r_c = grid['r_centers'].cpu().numpy()
    r_f = grid['r_faces'].cpu().numpy()
    dim = Nr * Nphi
    rows, cols, data = [], [], []

    def add(r, c, v):
        rows.extend(r)
        cols.extend(c)
        data.extend(v)

    factor_base = 1.0 / (dr * dr)
    for i in range(Nr):
        inv_r = 1.0 / r_c[i]
        if i < Nr - 1:
            coef = (r_f[i + 1] * inv_r) * factor_base
            curr = i * Nphi + np.arange(Nphi)
            nxt = (i + 1) * Nphi + np.arange(Nphi)
            add(curr.tolist(), nxt.tolist(), np.full(Nphi, coef).tolist())
            add(curr.tolist(), curr.tolist(), np.full(Nphi, -coef).tolist())
        if i > 0:
            coef = (r_f[i] * inv_r) * factor_base
            curr = i * Nphi + np.arange(Nphi)
            prv = (i - 1) * Nphi + np.arange(Nphi)
            add(curr.tolist(), curr.tolist(), np.full(Nphi, -coef).tolist())
            add(curr.tolist(), prv.tolist(), np.full(Nphi, coef).tolist())

    factor_phi = 1.0 / (dphi * dphi)
    for i in range(Nr):
        geom = (1.0 / (r_c[i] ** 2)) * factor_phi
        js = np.arange(Nphi)
        j_nxt = (js + 1) % Nphi
        j_prv = (js - 1) % Nphi
        row = i * Nphi + js
        add(row.tolist(), (i * Nphi + j_nxt).tolist(), np.full(Nphi, geom).tolist())
        add(row.tolist(), (i * Nphi + js).tolist(), np.full(Nphi, -2.0 * geom).tolist())
        add(row.tolist(), (i * Nphi + j_prv).tolist(), np.full(Nphi, geom).tolist())

    return coo_matrix((data, (rows, cols)), shape=(dim, dim), dtype=np.float64).tocsc()


# ============================================================
# MixNorm on polar grid
# ============================================================
class MixNormPolar:
    def __init__(self, theta, grid):
        self.theta = theta
        self.grid = grid

    def _get_neg_laplacian_reg(self, device, dtype):
        key = "neg_laplacian_reg_torch"
        eps_key = "neg_laplacian_reg_eps"
        epsilon = 1e-8
        cached = self.grid.get(key, None)
        cached_eps = self.grid.get(eps_key, None)
        if (cached is not None and cached.device == device
                and cached.dtype == dtype and cached_eps == epsilon):
            return cached
        L = get_laplacian_matrix_sparse(self.grid)
        neg_L = -L
        dim = neg_L.shape[0]
        neg_L_reg = neg_L + epsilon * sp.eye(dim, format="csc")
        A_torch = scipy_sparse_to_torch_coo(neg_L_reg, device=device, dtype=dtype)
        self.grid[key] = A_torch
        self.grid[eps_key] = epsilon
        return A_torch

    def solve(self):
        Nr = self.grid["Nr"]
        Nphi = self.grid["Nphi"]
        device = self.theta.device
        dtype = self.theta.dtype
        A = self._get_neg_laplacian_reg(device, dtype)

        f = self.theta.reshape(-1).clone()
        area = self.grid["Area"].reshape(-1)
        total_area = torch.sum(area)
        mean_f = torch.sum(f * area) / total_area
        f = f - mean_f

        def matvec(x):
            return spmv(A, x)

        eta, _, _ = cg(matvec, f, x0=None, tol=1e-10, maxiter=800)
        mean_eta = torch.sum(eta * area) / total_area
        eta = eta - mean_eta

        val_sq = torch.sum(eta * f * area)
        val_sq = torch.clamp(val_sq, min=0.0)
        mix_norm_val = torch.sqrt(val_sq)
        return eta.reshape(Nr, Nphi), mix_norm_val


# ============================================================
# Forward FVM solver on polar grid with time-dependent controls
# ============================================================
class State_FVM_Polar:
    def __init__(self, grid, time_steps, u1, u2, device, R_max=0.5):
        self.grid = grid
        self.time_steps = time_steps
        self.u1 = u1
        self.u2 = u2
        self.device = device
        self.R_max = R_max

    @torch.no_grad()
    def solve(self):
        grid = self.grid
        Nr = grid["Nr"]
        Nphi = grid["Nphi"]
        dt = (self.time_steps[1] - self.time_steps[0]).item()
        M_t = len(self.time_steps) - 1

        # Assemble advection matrices for both bases
        vr1, vphi1 = b1doswell_polar_fvm(grid)
        vr2, vphi2 = b2_5circles_polar_fvm(grid, self.R_max)

        A1_scipy = get_advection_matrix_sparse(grid, vr1, vphi1)
        A2_scipy = get_advection_matrix_sparse(grid, vr2, vphi2)
        A1 = scipy_sparse_to_torch_coo(A1_scipy, device=self.device)
        A2 = scipy_sparse_to_torch_coo(A2_scipy, device=self.device)

        # Initial condition: theta_0 = tanh(Y / delta)
        Y = grid["R"] * torch.sin(grid["Phi"])
        delta = 0.01
        theta = torch.zeros(M_t + 1, Nr, Nphi, device=self.device, dtype=torch.float64)
        theta[0] = torch.tanh(Y / delta)

        n = Nr * Nphi
        factor = 0.5 * dt

        for k in range(M_t):
            if k % max(1, M_t // 10) == 0:
                print(f"  FVM Step {k}/{M_t}")
            th_old = theta[k].reshape(n)
            c1 = self.u1[k]
            c2 = self.u2[k]

            rhs = th_old - factor * (c1 * spmv(A1, th_old) + c2 * spmv(A2, th_old))

            def matvec(x, _c1=c1, _c2=c2):
                return x + factor * (_c1 * spmv(A1, x) + _c2 * spmv(A2, x))

            x, _, _ = bicgstab(matvec, rhs, x0=th_old, tol=1e-10, maxiter=300)
            theta[k + 1] = x.reshape(Nr, Nphi)

        return theta
