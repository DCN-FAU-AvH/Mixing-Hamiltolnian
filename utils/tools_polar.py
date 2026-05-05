import torch
import numpy as np


# ============================================================
# Constants
# ============================================================
VBAR = 2.59807

# Do NOT change — must match reference algorithms for comparison.
RADIUS_SCALE = 1.0


# ============================================================
# Helper: Doswell angular velocity profile and derivatives
# ============================================================
def _doswell_profile(r):
    """
    Computes h(r) = vbar * sech^2(r) * tanh(r) and its derivative h'(r).
    The velocity magnitude is g(r) = h(r)/r.
    """
    sech2 = 1.0 / (torch.cosh(r) ** 2)
    tanh_r = torch.tanh(r)
    h = VBAR * sech2 * tanh_r
    # h'(r) = vbar * sech^2(r) * [sech^2(r) - 2*tanh^2(r)]
    hp = VBAR * sech2 * (sech2 - 2.0 * tanh_r ** 2)
    return h, hp


def _doswell_velocity_cartesian(dx, dy, eps=1e-12):
    """
    Doswell velocity at offset (dx, dy) from vortex center.
    Returns (vx, vy).
    """
    r = torch.sqrt(dx ** 2 + dy ** 2 + eps ** 2)
    h, _ = _doswell_profile(r)
    g = h / r
    vx = -dy * g
    vy = dx * g
    return vx, vy


def _doswell_jacobian_cartesian(dx, dy, eps=1e-12):
    """
    Jacobian of Doswell velocity at offset (dx, dy) from vortex center.
    Returns (dvx_dx, dvx_dy, dvy_dx, dvy_dy).
    """
    r2 = dx ** 2 + dy ** 2 + eps ** 2
    r = torch.sqrt(r2)
    h, hp = _doswell_profile(r)
    g = h / r
    # Q(r) = [h'(r)*r - h(r)] / r^3
    Q = (hp * r - h) / (r * r2)

    dvx_dx = -dx * dy * Q
    dvx_dy = -g - dy ** 2 * Q
    dvy_dx = g + dx ** 2 * Q
    dvy_dy = dx * dy * Q

    return dvx_dx, dvx_dy, dvy_dx, dvy_dy


# ============================================================
# Cutoff function for 5-circles basis
# ============================================================
def _cutoff(r_loc, radius, eps=1e-12):
    """
    C^2 smooth cutoff: w(r) = (1 - (r/R)^2)^3 for r < R, else 0.
    Also returns w'(r) = dw/dr.
    """
    d = r_loc / radius
    mask = d < 1.0
    w = torch.zeros_like(r_loc)
    wp = torch.zeros_like(r_loc)
    if mask.any():
        dm = d[mask]
        base = 1.0 - dm ** 2
        w[mask] = base ** 3
        # w'(r) = 3*(1 - (r/R)^2)^2 * (-2r/R^2)
        wp[mask] = 3.0 * (base ** 2) * (-2.0 * r_loc[mask] / (radius ** 2))
    return w, wp


# ============================================================
# 5-circles geometry
# ============================================================
def _get_5circles_centers(R_max=0.5, radius_scale=None):
    """
    Returns list of (cx, cy, radius) for the 5-circles configuration.
    One center + four around it, fitting inside a disk of radius R_max.

    radius_scale > 1.0 enlarges cutoff radii so satellite vortices extend
    beyond the tightly-packed default, giving stronger radial velocity near
    the disk boundary (where the default cutoff goes to zero).
    """
    if radius_scale is None:
        radius_scale = RADIUS_SCALE
    sqrt2 = np.sqrt(2.0)
    r1 = R_max / (sqrt2 + 1.0)
    r0 = R_max - 2.0 * r1
    dist = r0 + r1
    centers = [
        (0.0, 0.0, r0 * radius_scale),
        (dist, 0.0, r1 * radius_scale),
        (0.0, dist, r1 * radius_scale),
        (-dist, 0.0, r1 * radius_scale),
        (0.0, -dist, r1 * radius_scale),
    ]
    return centers


# ============================================================
# Basis functions: vectorized over all 5 centers simultaneously
# ============================================================
def get_b1_b2_polar(X, R_max=0.5):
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
    centers = _get_5circles_centers(R_max)
    cx_t = torch.tensor([c[0] for c in centers], device=x.device, dtype=x.dtype)
    cy_t = torch.tensor([c[1] for c in centers], device=x.device, dtype=x.dtype)
    radii = torch.tensor([c[2] for c in centers], device=x.device, dtype=x.dtype)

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


def get_grad_b1_b2_polar(X, R_max=0.5):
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
    centers = _get_5circles_centers(R_max)
    cx_t = torch.tensor([c[0] for c in centers], device=x.device, dtype=x.dtype)
    cy_t = torch.tensor([c[1] for c in centers], device=x.device, dtype=x.dtype)
    radii = torch.tensor([c[2] for c in centers], device=x.device, dtype=x.dtype)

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


# ============================================================
# L^2 norms of stream functions (for Gram matrix / penalty)
# ============================================================
def compute_stream_function_norms(R_max=0.5, N_quad=2000):
    """
    Computes ||h_k||^2_{L^2(B_{R_max})} for the two Doswell basis functions.

    Basis 1 (single Doswell, no cutoff):
      psi_1(r) = (VBAR/2)[tanh^2(R_max) - tanh^2(r)],  psi_1(R_max)=0.
      ||h_1||^2 = 2*pi * int_0^{R_max} psi_1(r)^2 r dr.

    Basis 2 (5-circles with cutoff):
      Each vortex i at center (cx_i, cy_i) with cutoff radius R_i has
      psi_i(r_loc) = int_{r_loc}^{R_i} VBAR*sech^2(s)*tanh(s)*w(s/R_i) ds
      for r_loc < R_i, and 0 otherwise.
      psi_2(x,y) = sum_i psi_i(||(x,y)-(cx_i,cy_i)||).
      ||h_2||^2 integrated on a 2D Cartesian grid.

    Returns: (norm_h1_sq, norm_h2_sq)
    """
    import torch

    # --- Basis 1: radial integration ---
    r = torch.linspace(0, R_max, N_quad, dtype=torch.float64)
    dr = r[1] - r[0]
    tanh_r = torch.tanh(r)
    tanh_R = float(np.tanh(R_max))
    psi1 = (VBAR / 2.0) * (tanh_R**2 - tanh_r**2)
    # 2*pi * int psi^2 r dr  (trapezoidal rule)
    integrand1 = psi1**2 * r
    norm_h1_sq = float(2 * np.pi * torch.trapezoid(integrand1, r))

    # --- Basis 2: 2D Cartesian integration over B_{R_max} ---
    N_2d = 1000  # grid points per axis
    x_lin = torch.linspace(-R_max, R_max, N_2d, dtype=torch.float64)
    dx = float(x_lin[1] - x_lin[0])
    xx, yy = torch.meshgrid(x_lin, x_lin, indexing='ij')
    mask_disk = (xx**2 + yy**2) <= R_max**2

    centers = _get_5circles_centers(R_max)

    # Precompute radial profile psi_vortex(r; R_cutoff) on a fine 1D grid
    # for each cutoff radius
    psi2 = torch.zeros_like(xx)
    r_fine = torch.linspace(0, R_max * 2, 5000, dtype=torch.float64)
    dr_fine = float(r_fine[1] - r_fine[0])
    for cx, cy, radius in centers:
        # Build cumulative integral from R_cutoff to 0:
        #   psi(r) = int_r^R h(s)*w(s/R) ds
        r_1d = torch.linspace(0, radius, 5000, dtype=torch.float64)
        dr_1d = float(r_1d[1] - r_1d[0])
        sech2 = 1.0 / torch.cosh(r_1d)**2
        tanh_1d = torch.tanh(r_1d)
        h_1d = VBAR * sech2 * tanh_1d
        d_1d = r_1d / radius
        w_1d = ((1.0 - d_1d**2).clamp(min=0.0))**3
        integrand = h_1d * w_1d
        # Cumulative integral from right: psi(r) = int_r^R f(s) ds
        cum_from_right = torch.flip(
            torch.cumulative_trapezoid(torch.flip(integrand, [0]),
                                       dx=dr_1d),
            [0]
        )
        # Pad so psi(R) = 0
        psi_radial = torch.cat([cum_from_right, torch.zeros(1, dtype=torch.float64)])

        # Evaluate on 2D grid
        r_loc = torch.sqrt((xx - cx)**2 + (yy - cy)**2)
        # Interpolate from 1D radial profile
        idx = (r_loc / dr_1d).clamp(max=len(r_1d) - 1.001)
        idx_lo = idx.long().clamp(max=len(psi_radial) - 2)
        frac = idx - idx_lo.float()
        psi_loc = psi_radial[idx_lo] * (1 - frac) + psi_radial[idx_lo + 1] * frac
        # Zero outside cutoff
        psi_loc[r_loc >= radius] = 0.0
        psi2 += psi_loc

    psi2[~mask_disk] = 0.0
    norm_h2_sq = float(torch.sum(psi2**2) * dx * dx)

    return norm_h1_sq, norm_h2_sq


# ============================================================
# Polar grid initialization (for FVM post-processing)
# ============================================================
def initialize_polar_grid(Nr, Nphi, R_max, device):
    """
    Initializes a polar grid for FVM computations.
    """
    r_faces = torch.linspace(0, R_max, Nr + 1, device=device, dtype=torch.float64)
    dphi = 2 * np.pi / Nphi
    phi_centers = torch.linspace(0, 2 * np.pi, Nphi + 1, device=device, dtype=torch.float64)[:-1]

    dr = r_faces[1] - r_faces[0]
    r_centers = r_faces[:-1] + 0.5 * dr

    R_c, Phi_c = torch.meshgrid(r_centers, phi_centers, indexing='ij')
    Area = R_c * dr * dphi

    grid = {
        "Nr": Nr,
        "Nphi": Nphi,
        "R_max": R_max,
        "dr": dr.item(),
        "dphi": dphi,
        "r_faces": r_faces,
        "r_centers": r_centers,
        "R": R_c,
        "Phi": Phi_c,
        "Area": Area,
    }
    return grid


# ============================================================
# Polar FVM basis: returns (vr_faces, vphi_centers) for matrix assembly
# ============================================================
def b1doswell_polar_fvm(grid):
    """
    Basis 1 for FVM: single Doswell vortex.
    Returns (vr_faces, vphi_centers) for advection matrix assembly.
    """
    r = grid['R']
    sech2 = 1.0 / (torch.cosh(r) ** 2)
    g = torch.zeros_like(r)
    mask = r > 1e-6
    r_safe = r[mask]
    sech_sq = 1.0 / (torch.cosh(r_safe) ** 2)
    g[mask] = (VBAR / r_safe) * sech_sq * torch.tanh(r_safe)
    g[~mask] = VBAR
    vphi = r * g
    vr_faces = torch.zeros(grid['Nr'] + 1, grid['Nphi'],
                           device=r.device, dtype=torch.float64)
    return vr_faces, vphi


def b2_5circles_polar_fvm(grid, R_max=0.5):
    """
    Basis 2 for FVM: 5-circles Doswell configuration.
    Returns (vr_faces, vphi_centers) for advection matrix assembly.
    """
    device = grid['R'].device
    centers = _get_5circles_centers(R_max)

    # Coordinates at radial faces
    r_f = grid['r_faces']
    phi_c = grid['Phi'][0, :]
    R_rf, Phi_rf = torch.meshgrid(r_f, phi_c, indexing='ij')
    X_rf = R_rf * torch.cos(Phi_rf)
    Y_rf = R_rf * torch.sin(Phi_rf)

    # Coordinates at cell centers
    X_rc = grid['R'] * torch.cos(grid['Phi'])
    Y_rc = grid['R'] * torch.sin(grid['Phi'])

    u_rf = torch.zeros_like(X_rf)
    v_rf = torch.zeros_like(Y_rf)
    u_rc = torch.zeros_like(X_rc)
    v_rc = torch.zeros_like(Y_rc)

    for cx, cy, radius in centers:
        # On radial faces
        dx_f = X_rf - cx
        dy_f = Y_rf - cy
        r_loc_f = torch.sqrt(dx_f ** 2 + dy_f ** 2 + 1e-24)
        vx_f, vy_f = _doswell_velocity_cartesian(dx_f, dy_f)
        w_f, _ = _cutoff(r_loc_f, radius)
        u_rf = u_rf + vx_f * w_f
        v_rf = v_rf + vy_f * w_f

        # On cell centers
        dx_c = X_rc - cx
        dy_c = Y_rc - cy
        r_loc_c = torch.sqrt(dx_c ** 2 + dy_c ** 2 + 1e-24)
        vx_c, vy_c = _doswell_velocity_cartesian(dx_c, dy_c)
        w_c, _ = _cutoff(r_loc_c, radius)
        u_rc = u_rc + vx_c * w_c
        v_rc = v_rc + vy_c * w_c

    # Convert Cartesian velocity to polar components
    vr_faces = u_rf * torch.cos(Phi_rf) + v_rf * torch.sin(Phi_rf)
    vphi_centers = -u_rc * torch.sin(grid['Phi']) + v_rc * torch.cos(grid['Phi'])

    # No radial flow at center and boundary
    vr_faces[0, :] = 0.0
    vr_faces[-1, :] = 0.0

    return vr_faces, vphi_centers
