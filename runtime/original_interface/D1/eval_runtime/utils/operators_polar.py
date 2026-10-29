import torch
import numpy as np
from scipy.sparse import coo_matrix

def get_value(x):
    # Utility to get Python float from a number (handles torch tensors via .item())
    if hasattr(x, 'item'):
        return x.item()
    return x

def get_advection_matrix_sparse(grid, vr, vphi):
    Nr = grid['Nr']; Nphi = grid['Nphi']
    dr = get_value(grid['dr']); dphi = get_value(grid['dphi'])
    # Move torch tensors to NumPy for assembly
    r_c = grid['r_centers'].cpu().numpy()
    r_f = grid['r_faces'].cpu().numpy()
    vr = vr.cpu().numpy(); vphi = vphi.cpu().numpy()
    dim = Nr * Nphi
    rows, cols, data = [], [], []
    def add(r, c, v):
        rows.extend(r); cols.extend(c); data.extend(v)
    # --- 1. Radial Advection terms ---
    coef_F = r_f[:, None] * vr * 0.5  # shape: (Nr+1, Nphi)
    i_idx = np.arange(1, Nr)         # interior radial indices
    inv_vol = 1.0 / (r_c * dr)       # inverse cell volumes
    for i in i_idx:
        j_range = np.arange(Nphi)
        idx_L = (i - 1) * Nphi + j_range      # left cell index
        idx_R = i * Nphi + j_range            # right cell index
        flux_val = coef_F[i, j_range]         # flux through face i
        # Skew-symmetric update: off-diagonals only
        f_R = -1.0 * flux_val * inv_vol[i]    # affects right cell from left cell's theta
        add(idx_R, idx_L, f_R)
        f_L = 1.0 * flux_val * inv_vol[i-1]   # affects left cell from right cell's theta
        add(idx_L, idx_R, f_L)
    # --- 2. Azimuthal Advection terms (periodic in Phi) ---
    coef_G = vphi * 0.5
    for i in range(Nr):
        factor_base = 1.0 / (r_c[i] * dphi)
        j_range = np.arange(Nphi)
        idx_L = i * Nphi + j_range
        idx_R = i * Nphi + ((j_range + 1) % Nphi)  # wrap-around for periodic boundary
        flux_val = coef_G[i, j_range]
        # Off-diagonal skew-symmetric updates
        f_R = -1.0 * flux_val * factor_base
        add(idx_R, idx_L, f_R)
        f_L = 1.0 * flux_val * factor_base
        add(idx_L, idx_R, f_L)
    # Assemble COO matrix and convert to CSC for efficiency
    return coo_matrix((data, (rows, cols)), shape=(dim, dim), dtype=np.float64).tocsc()

def get_laplacian_matrix_sparse(grid):
    Nr = grid['Nr']; Nphi = grid['Nphi']
    dr = get_value(grid['dr']); dphi = get_value(grid['dphi'])
    # grid radii to NumPy for assembly
    r_c = grid['r_centers'].cpu().numpy()
    r_f = grid['r_faces'].cpu().numpy()
    dim = Nr * Nphi
    rows, cols, data = [], [], []
    def add(r, c, v):
        rows.extend(r); cols.extend(c); data.extend(v)
    factor_base = 1.0 / (dr * dr)
    # Radial second-derivative (with variable coefficients)
    for i in range(Nr):
        inv_r = 1.0 / r_c[i]
        if i < Nr - 1:
            coef = (r_f[i+1] * inv_r) * factor_base
            curr = i * Nphi + np.arange(Nphi)
            nxt = (i+1) * Nphi + np.arange(Nphi)
            add(curr, nxt, np.full(Nphi, coef))
            add(curr, curr, np.full(Nphi, -coef))
        if i > 0:
            coef = (r_f[i] * inv_r) * factor_base
            curr = i * Nphi + np.arange(Nphi)
            prv = (i-1) * Nphi + np.arange(Nphi)
            add(curr, curr, np.full(Nphi, -coef))
            add(curr, prv, np.full(Nphi, coef))
    # Azimuthal second-derivative (periodic)
    factor_phi = 1.0 / (dphi * dphi)
    for i in range(Nr):
        geom = (1.0 / (r_c[i]**2)) * factor_phi
        js = np.arange(Nphi); j_nxt = (js + 1) % Nphi; j_prv = (js - 1) % Nphi
        row = i * Nphi + js
        add(row, i * Nphi + j_nxt, np.full(Nphi, geom))
        add(row, i * Nphi + js,    np.full(Nphi, -2.0 * geom))
        add(row, i * Nphi + j_prv, np.full(Nphi, geom))
    return coo_matrix((data, (rows, cols)), shape=(dim, dim), dtype=np.float64).tocsc()