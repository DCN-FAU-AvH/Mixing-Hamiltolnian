"""Candidate face-average velocities for the unchanged polar central assembler.

Only spatial face sampling changes. No time, control, norm, penalty, optimizer,
or linear-solve policy is defined here. The potential is the paper's smooth
zero-trace streamfunction, not a fit or a modified velocity field.

The original assembler's angular slot j connects cells j and j+1, hence takes
the flux at angular vertex j+1. Angular vertices are periodic without a duplicate
2*pi endpoint. All copies of the origin have one value; the outer trace is zero.
"""
from __future__ import annotations

import numpy as np

VBAR = 2.59807
R_MAX = 0.5
QUADRATURE_ORDER = 32


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


def five_centers(radius=R_MAX):
    satellite = radius / (np.sqrt(2.0) + 1.0)
    central = radius - 2.0 * satellite
    distance = central + satellite
    return ((0.0, 0.0, central), (distance, 0.0, satellite),
            (0.0, distance, satellite), (-distance, 0.0, satellite),
            (0.0, -distance, satellite))


def streamfunction_values(x, y, basis, radius=R_MAX, order=QUADRATURE_ORDER):
    """Smooth zero-trace psi; basis 2 uses fixed Gauss-Legendre quadrature.

    psi_1=.5 VBAR(tanh(r)^2-tanh(R)^2).
    psi_2=-sum_i integral_rho^Ri VBAR sech(s)^2 tanh(s)
                             (1-s^2/Ri^2)^3 ds, zero for rho>=Ri.
    The integral approximation changes neither the continuum definition nor
    the shared-vertex algebra. Its accuracy is independently checked at order64.
    """
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64),
                               np.asarray(y, dtype=np.float64))
    if basis == 1:
        return (VBAR / 2.0) * (np.tanh(np.hypot(x, y)) ** 2 - np.tanh(radius) ** 2)
    if basis != 2:
        raise ValueError("basis must be 1 or 2")
    if order < 2:
        raise ValueError("quadrature order must be at least 2")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    psi = np.zeros_like(x)
    for cx, cy, cutoff_radius in five_centers(radius):
        rho = np.hypot(x - cx, y - cy)
        inside = rho < cutoff_radius
        lower = rho[inside]
        half = (cutoff_radius - lower) / 2.0
        middle = (cutoff_radius + lower) / 2.0
        integral = np.zeros_like(lower)
        for node, weight in zip(nodes, weights):
            s = middle + half * node
            integrand = (VBAR * np.tanh(s) / np.cosh(s) ** 2
                         * (1.0 - (s / cutoff_radius) ** 2) ** 3)
            integral += weight * integrand
        psi[inside] -= half * integral
    return psi


def grid_geometry(grid):
    """Validate the current cell-centered, uniform radial/periodic convention."""
    nr, nphi = int(grid["Nr"]), int(grid["Nphi"])
    if nr < 1 or nphi < 3:
        raise ValueError("At least one radial cell and three angular cells required")
    rf = as_numpy(grid["r_faces"])
    rc = as_numpy(grid["r_centers"])
    dr, dp = float(grid["dr"]), float(grid["dphi"])
    phi_centers = as_numpy(grid["Phi"])[0]
    eps = np.finfo(np.float64).eps
    if rf.shape != (nr + 1,) or rc.shape != (nr,):
        raise ValueError("Unexpected radial geometry shape")
    if not np.allclose(rf, np.arange(nr + 1) * dr, rtol=0, atol=32 * eps):
        raise ValueError("Expected original uniform radial faces starting at zero")
    if not np.allclose(rc, (rf[:-1] + rf[1:]) / 2, rtol=0, atol=32 * eps):
        raise ValueError("Expected original radial cell centers")
    if not np.allclose(phi_centers, (np.arange(nphi) + .5) * dp,
                       rtol=0, atol=64 * eps):
        raise ValueError("Expected original angular cell centers (j+.5)*dphi")
    if abs(nphi * dp - 2 * np.pi) > 64 * eps:
        raise ValueError("Expected a complete periodic circle")
    area = rc[:, None] * dr * dp * np.ones((1, nphi))
    if "Area" in grid and not np.allclose(as_numpy(grid["Area"]), area,
                                         rtol=64 * eps, atol=0):
        raise ValueError("Unexpected polar cell areas")
    return nr, nphi, rf, dr, dp, area


def vertex_streamfunction(grid, basis, order=QUADRATURE_ORDER):
    nr, nphi, rf, dr, dp, area = grid_geometry(grid)
    phi_vertices = np.arange(nphi) * dp
    x = rf[:, None] * np.cos(phi_vertices)[None, :]
    y = rf[:, None] * np.sin(phi_vertices)[None, :]
    if basis == 1:
        # Preserve the exact radial symmetry rather than recomputing r through
        # hypot(r*cos(phi),r*sin(phi)), whose angular roundoff creates tiny
        # artificial radial fluxes in the centered-vortex analytic benchmark.
        radial = (VBAR/2.0)*(np.tanh(rf)**2-np.tanh(float(rf[-1]))**2)
        psi = np.broadcast_to(radial[:,None], (nr+1,nphi)).copy()
    else:
        psi = streamfunction_values(x, y, basis, float(rf[-1]), order)
    # These are exact continuum trace identities, not trajectory clipping.
    origin_before = float(np.max(np.abs(psi[0] - psi[0, 0])))
    outer_before = float(np.max(np.abs(psi[-1])))
    psi[0, :] = psi[0, 0]
    psi[-1, :] = 0.0
    return psi, dict(origin_trace_spread_before_assignment=origin_before,
                     outer_trace_max_before_assignment=outer_before,
                     radial_cells=nr, angular_cells=nphi, quadrature_order=order,
                     continuum_basis="smooth zero-trace Doswell streamfunction")


def face_averages_from_vertices(grid, psi):
    """Return original-assembler-shaped vr/vphi and integrated face fluxes.

    Fr[i,j] is positive-r flux at r_i over angular cell j.
    Fphi[i,j] is positive-phi flux over radial cell i at angular vertex j.
    The returned vphi slot j uses Fphi[i,j+1], as original assembly requires.
    """
    nr, nphi, rf, dr, dp, area = grid_geometry(grid)
    psi = np.asarray(psi, dtype=np.float64)
    if psi.shape != (nr + 1, nphi) or not np.isfinite(psi).all():
        raise ValueError("Invalid shared vertex potential")
    if np.any(psi[0] != psi[0, 0]) or np.any(psi[-1] != psi[-1, 0]):
        raise ValueError("Center and outer boundary traces must be constant")
    radial_flux = psi - np.roll(psi, -1, axis=1)
    angular_flux = psi[1:] - psi[:-1]
    vr = np.zeros_like(radial_flux)
    vr[1:] = radial_flux[1:] / (rf[1:, None] * dp)
    vphi = np.roll(angular_flux, -1, axis=1) / dr
    return vr, vphi, radial_flux, angular_flux


def compatible_face_velocities(grid, basis, order=QUADRATURE_ORDER):
    """NumPy adapter; call the original get_advection_matrix_sparse unchanged."""
    psi, diagnostics = vertex_streamfunction(grid, basis, order)
    vr, vphi, radial_flux, angular_flux = face_averages_from_vertices(grid, psi)
    return vr, vphi, diagnostics


def compatible_face_velocities_torch(grid, basis, order=QUADRATURE_ORDER):
    """Optional production adapter, imported only by a later approved evaluator.

    Matrix construction is setup work. It is deliberately CPU float64 and
    converts the two face arrays to the original grid device. Nothing is cached
    across different grids. This does not execute transport or a norm solve.
    """
    import torch
    vr, vphi, diagnostics = compatible_face_velocities(grid, basis, order)
    device = grid["R"].device
    return (torch.as_tensor(vr, dtype=torch.float64, device=device),
            torch.as_tensor(vphi, dtype=torch.float64, device=device), diagnostics)
