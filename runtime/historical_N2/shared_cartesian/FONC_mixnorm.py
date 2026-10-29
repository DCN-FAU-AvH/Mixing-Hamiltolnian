import math
import time
import torch
from shared_cartesian.tools import b1b2, v_combine  # grad_v_combine unused with ||v||^2 reg
from shared_cartesian.mix_norm import MixNorm
import gc

# Ensure all new floating tensors default to float64 (double)
torch.set_default_dtype(torch.float64)

# ============================================================
# Helpers
# ============================================================
def clear_cache(reason: str = ""):
    """Release Python refs, run GC, and return unused CUDA cache to the driver."""
    gc.collect()
    if torch.cuda.is_available():
        # Release blocks held by the caching allocator
        torch.cuda.empty_cache()
        # Collect any CUDA-IPC shared allocations if applicable (multi-proc)
        torch.cuda.ipc_collect()

def _finite(x: torch.Tensor, name: str = "var"):
    if not torch.isfinite(x).all():
        nbad = int((~torch.isfinite(x)).sum().item())
        raise RuntimeError(f"[finite-check] {name} has {nbad} non-finite entries.")

def _nz(x: torch.Tensor) -> torch.Tensor:
    # Preserves input dtype (now float64 by default)
    return torch.nan_to_num(x)

def _as_like_tensor(x, like: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(dtype=like.dtype, device=like.device).view_as(like)
    return torch.full_like(like, float(x))

# ============================================================
# Discrete differential ops on a cell-centered grid with face data
# ============================================================
@torch.no_grad()
def build_face_velocities_from_cell(v_c: torch.Tensor, h: float):
    """
    v_c: (2,H,W) cell-centered velocities (float64)
    returns vx_f, vy_f with shapes:
      vx_f: (H, W+1)   face-normal velocity on vertical faces (including walls)
      vy_f: (H+1, W)   face-normal velocity on horizontal faces (including walls)
    with zero-normal velocity at the physical walls.
    """
    device, dtype = v_c.device, v_c.dtype
    H, W = v_c.shape[1], v_c.shape[2]
    vx, vy = v_c[0], v_c[1]

    # interior faces by averaging adjacent cells
    vx_f = torch.zeros((H, W + 1), device=device, dtype=dtype)
    vy_f = torch.zeros((H + 1, W), device=device, dtype=dtype)

    # interior vertical faces j=1..W-1
    if W > 1:
        vx_f[:, 1:-1] = 0.5 * (vx[:, :-1] + vx[:, 1:])
    # interior horizontal faces i=1..H-1
    if H > 1:
        vy_f[1:-1, :] = 0.5 * (vy[:-1, :] + vy[1:, :])

    # walls are already zero (no-normal-flow)
    return vx_f, vy_f

@torch.no_grad()
def div_faces(vx_f: torch.Tensor, vy_f: torch.Tensor, h: float):
    """
    Divergence at cell centers from face velocities.
    vx_f: (H, W+1), vy_f: (H+1, W)  -> returns (H, W)
    """
    return (vx_f[:, 1:] - vx_f[:, :-1]) / h + (vy_f[1:, :] - vy_f[:-1, :]) / h

@torch.no_grad()
def laplace_neumann(p: torch.Tensor, h: float):
    """
    5-pt Laplacian with homogeneous Neumann BC (zero normal derivative),
    implemented by mirrored neighbors at the domain edges (no F.pad).
    p: (H,W)
    """
    H, W = p.shape
    # neighbors with replicate-at-boundary
    pL = torch.cat([p[:, :1], p[:, :-1]], dim=1)
    pR = torch.cat([p[:, 1:], p[:, -1:]], dim=1)
    pD = torch.cat([p[:1, :], p[:-1, :]], dim=0)
    pU = torch.cat([p[1:, :], p[-1:, :]], dim=0)
    return (pL + pR + pD + pU - 4.0 * p) / (h * h)

@torch.no_grad()
def grad_p_to_faces(p: torch.Tensor, h: float):
    """
    Gradient of cell-centered scalar p to faces (consistent with div_faces).
    Returns gx_f: (H, W+1), gy_f: (H+1, W)
      gx_f[:,1:-1]=(p[:,1:]-p[:,:-1])/h, walls zero.
    """
    H, W = p.shape
    gx = torch.zeros((H, W + 1), device=p.device, dtype=p.dtype)
    gy = torch.zeros((H + 1, W), device=p.device, dtype=p.dtype)
    if W > 1:
        gx[:, 1:-1] = (p[:, 1:] - p[:, :-1]) / h
    if H > 1:
        gy[1:-1, :] = (p[1:, :] - p[:-1, :]) / h
    return gx, gy

@torch.no_grad()
def cg_poisson_neumann(rhs: torch.Tensor, h: float, tol=1e-12, max_iter=500):
    """
    Solve Laplace p = rhs with homogeneous Neumann BC and mean-zero constraint.
    We remove the mean of rhs and return p with zero mean.
    """
    b = rhs - rhs.mean()
    # initial guess
    p = torch.zeros_like(b)

    def A(x):  # Laplace with Neumann
        return laplace_neumann(x, h)

    r = b - A(p)
    z = r  # Jacobi preconditioner ~ identity (adequate for small grids)
    pdir = z.clone()
    rz_old = torch.dot(r.reshape(-1), z.reshape(-1))

    for _ in range(max_iter):
        Ap = A(pdir)
        denom = torch.dot(pdir.reshape(-1), Ap.reshape(-1)) + 1e-30
        alpha = rz_old / denom
        p = p + alpha * pdir
        r = r - alpha * Ap
        if torch.norm(r).item() <= tol * torch.norm(b).item():
            break
        z = r  # (could use diagonal of Laplacian as precond; identity is OK here)
        rz_new = torch.dot(r.reshape(-1), z.reshape(-1))
        beta = rz_new / (rz_old + 1e-30)
        pdir = z + beta * pdir
        rz_old = rz_new

    # enforce zero mean (Neumann Laplacian nullspace)
    return p - p.mean()

@torch.no_grad()
def project_to_div_free_faces(vx_f: torch.Tensor, vy_f: torch.Tensor, h: float):
    """
    Helmholtz–Hodge projection on faces with wall-normal velocity fixed to 0.
    """
    # compute discrete divergence at cells
    div = div_faces(vx_f, vy_f, h)
    # solve Laplace p = div (mean-zero)
    p = cg_poisson_neumann(div, h)
    # subtract grad p from face velocities
    gx, gy = grad_p_to_faces(p, h)
    vx_p = vx_f - gx
    vy_p = vy_f - gy
    # enforce walls remain zero-normal
    vx_p[:, 0] = 0.0
    vx_p[:, -1] = 0.0
    vy_p[0, :] = 0.0
    vy_p[-1, :] = 0.0
    return vx_p, vy_p

# ============================================================
# Finite-volume advection operator using face velocities
# ============================================================
@torch.no_grad()
def L_operator_faces(phi_c: torch.Tensor,
                     vx_f: torch.Tensor,
                     vy_f: torch.Tensor,
                     h: float) -> torch.Tensor:
    """
    Conservative operator L(phi) = -div( v phi ) using face-centered velocities.
      phi_c: (H,W)
      vx_f:  (H,W+1) vertical faces (walls included)
      vy_f:  (H+1,W) horizontal faces (walls included)
    Central interpolation of phi to faces.
    """
    H, W = phi_c.shape
    device, dtype = phi_c.device, phi_c.dtype

    # interpolate phi to faces (central)
    # vertical interior faces: H x (W-1)
    if W > 1:
        phi_fx_int = 0.5 * (phi_c[:, :-1] + phi_c[:, 1:])
    else:
        phi_fx_int = torch.zeros((H, 0), device=device, dtype=dtype)
    # horizontal interior faces: (H-1) x W
    if H > 1:
        phi_fy_int = 0.5 * (phi_c[:-1, :] + phi_c[1:, :])
    else:
        phi_fy_int = torch.zeros((0, W), device=device, dtype=dtype)

    # build full flux arrays including walls (which have zero normal velocity)
    flux_x = torch.zeros((H, W + 1), device=device, dtype=dtype)
    flux_y = torch.zeros((H + 1, W), device=device, dtype=dtype)
    if W > 1:
        flux_x[:, 1:-1] = vx_f[:, 1:-1] * phi_fx_int
    if H > 1:
        flux_y[1:-1, :] = vy_f[1:-1, :] * phi_fy_int

    # divergence of fluxes (cell-centered)
    div_x = (flux_x[:, 1:] - flux_x[:, :-1]) / h
    div_y = (flux_y[1:, :] - flux_y[:-1, :]) / h
    return _nz(-(div_x + div_y))

# ============================================================
# Linear solver (GMRES, plus safe fallbacks)
# ============================================================
@torch.no_grad()
def gmres(A_apply, b, x0=None, tol=1e-12, max_iter=2000, restart=40):
    b_flat = b.reshape(-1)
    x = b.clone() if x0 is None else x0.clone()

    def _res(xx):
        return _nz(b - A_apply(xx))

    r = _res(x)
    beta0 = torch.norm(r).item()
    if beta0 == 0.0:
        return x

    bnorm = torch.norm(b_flat).item()
    tol_abs = tol * (bnorm if bnorm > 0 else 1.0)

    m = int(restart)
    device, dtype = b.device, b.dtype

    for _ in range(0, max_iter, m):
        V = []
        Hm = torch.zeros((m + 1, m), dtype=dtype, device=device)
        g = torch.zeros((m + 1,), dtype=dtype, device=device)

        v0 = (r / (beta0 + 1e-30)).reshape(-1)
        V.append(v0); g[0] = beta0
        cs, ss = [], []
        happy = False

        for j in range(m):
            vj = V[j].reshape_as(b)
            w = A_apply(vj).reshape(-1)

            for i in range(j + 1):
                Hm[i, j] = torch.dot(V[i], w)
                w = w - Hm[i, j] * V[i]
            Hm[j + 1, j] = torch.norm(w)

            if Hm[j + 1, j].item() < 1e-30:
                for k in range(j):
                    c, s = cs[k], ss[k]
                    Hm[k, j], Hm[k + 1, j] = c * Hm[k, j] + s * Hm[k + 1, j], -s * Hm[k, j] + c * Hm[k + 1, j]
                happy = True
            else:
                V.append(w / (Hm[j + 1, j] + 1e-30))
                for k in range(j):
                    c, s = cs[k], ss[k]
                    Hm[k, j], Hm[k + 1, j] = c * Hm[k, j] + s * Hm[k + 1, j], -s * Hm[k, j] + c * Hm[k + 1, j]
                hjj, hj1j = Hm[j, j], Hm[j + 1, j]
                denom = torch.sqrt(hjj * hjj + hj1j * hj1j) + 1e-30
                c, s = hjj / denom, hj1j / denom
                cs.append(c); ss.append(s)
                Hm[j, j] = c * hjj + s * hj1j
                Hm[j + 1, j] = torch.tensor(0.0, dtype=dtype, device=device)
                g[j], g[j + 1] = c * g[j], -s * g[j]

            if abs(g[j + 1].item()) < tol_abs:
                last = j; happy = True; break

        if not happy:
            last = m - 1

        y = torch.zeros((last + 1,), dtype=dtype, device=device)
        for i in range(last, -1, -1):
            y[i] = (g[i] - torch.dot(Hm[i, i + 1:last + 1], y[i + 1:last + 1])) / (Hm[i, i] + 1e-30)

        dx = torch.zeros_like(b_flat)
        for i in range(last + 1):
            dx += y[i] * V[i]
        x = _nz(x + dx.reshape_as(b))

        r = _res(x); beta0 = torch.norm(r).item()
        if beta0 < tol_abs:
            return x

    return x

@torch.no_grad()
def solve_linear_with_fallback(A_op, RHS, x0, kind: str, dt_sub: float):
    # 1) GMRES
    x_try = gmres(A_op, RHS, x0=x0, tol=1e-12, max_iter=2000, restart=40)
    if torch.isfinite(x_try).all():
        return x_try

    # 2) Tikhonov hall pass
    reg = 1e-8
    for _ in range(6):
        def A_reg(z): return _nz(A_op(z) + reg * z)
        x_try = gmres(A_reg, RHS, x0=x0, tol=1e-12, max_iter=2000, restart=40)
        if torch.isfinite(x_try).all():
            return x_try
        reg *= 10.0

    # 3) Damped fixed point (never blows up due to _nz)
    x = x0.clone()
    a = 0.5 * dt_sub
    w = 0.6
    for _ in range(300):
        if kind == "fwd":
            x_new = RHS + a * A_op(x)  # since A_op(z) = L(z) with sign folded in
        else:
            x_new = RHS - a * A_op(x)
        x = _nz(w * x + (1.0 - w) * x_new)
    return x

# ============================================================
# Cost functional: J = 0.5*||mix(theta(T))||^2 + 0.5*γ ∫∫ ||v||^2
# ============================================================
def Cost_J(XY, time, gamma1, gamma2, mix_norm_T, v):
    J1 = 0.5 * (mix_norm_T ** 2)
    J2 = (gamma1 / 2.0) * torch.sum(v ** 2) / (XY.shape[1] * XY.shape[2] * time.shape[0])
    return J1 + J2

# ============================================================
# Forward solver: CN(midpoint) with face-velocity fluxes (div-free)
# ============================================================
class State:
    def __init__(self, XY, h, time, u1, u2, device, example):
        self.XY = XY.to(device, dtype=torch.float64)
        self.h = float(h)
        self.time = time.to(device, dtype=torch.float64)
        self.u1 = u1.contiguous().to(device, dtype=torch.float64)
        self.u2 = u2.contiguous().to(device, dtype=torch.float64)
        self.device = device
        self.example = example
        # ensure basis fields are float64
        b1n, b2n = b1b2(self.XY)
        self.b1_n = b1n.to(device, dtype=torch.float64)
        self.b2_n = b2n.to(device, dtype=torch.float64)

    @staticmethod
    def _n2c(f_n: torch.Tensor) -> torch.Tensor:
        if f_n.dim() == 3:
            return 0.25 * (f_n[:, :-1, :-1] + f_n[:, 1:, :-1] + f_n[:, :-1, 1:] + f_n[:, 1:, 1:])
        else:
            return 0.25 * (f_n[:-1, :-1] + f_n[1:, :-1] + f_n[:-1, 1:] + f_n[1:, 1:])

    def _v_center_cell(self, t_idx: int) -> torch.Tensor:
        M = self.u1.shape[0]; T_steps = self.time.shape[0]
        ctrl_idx = int(min(((t_idx + 0.5) * M) // (T_steps - 1), M - 1))
        v_nodal = self.u1[ctrl_idx] * self.b1_n + self.u2[ctrl_idx] * self.b2_n  # (2,N+1,N+1)
        return self._n2c(v_nodal)  # (2,N,N)

    @torch.no_grad()
    def solve(self):
        Np1 = self.XY.shape[1]
        H = W = Np1 - 1
        T_steps = self.time.shape[0]

        theta = torch.zeros((T_steps, H, W), device=self.device, dtype=torch.float64)

        # IC (cell-centered) in float64
        Y = self.XY[1]
        Yc = 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:] + Y[1:, 1:])
        if self.example == "example1":
            theta[0] = torch.tanh((Yc - 0.5) / 0.01).to(torch.float64)
        elif self.example == "example2":
            theta[0] = torch.sin(2 * torch.pi * Yc).to(torch.float64)
        else:
            theta[0] = Yc.to(torch.float64)

        cfl_max = 0.9

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _interface_forward_started = time.perf_counter()
        for n in range(T_steps - 1):
            dt = float((self.time[n + 1] - self.time[n]).item())

            with torch.no_grad():
                v_mid_c = 0.5 * (self._v_center_cell(n) + self._v_center_cell(n + 1))  # (2,H,W)
                v_mid_c = _nz(v_mid_c.to(torch.float64)); _finite(v_mid_c, "v_mid(fwd)")

            # build and project face velocities once for this step
            vx_f_raw, vy_f_raw = build_face_velocities_from_cell(v_mid_c, self.h)
            vx_f, vy_f = project_to_div_free_faces(vx_f_raw, vy_f_raw, self.h)

            # choose substeps so both forward/adjoint share the same schedule
            spd = torch.sqrt(v_mid_c[0] ** 2 + v_mid_c[1] ** 2)
            vmax = torch.nan_to_num(spd, nan=0.0, posinf=0.0, neginf=0.0).max().item()
            nsub = max(1, int(math.ceil((vmax * dt / self.h) / cfl_max)))
            dt_sub = dt / nsub

            x = theta[n].clone()
            for _ in range(nsub):
                Lx = L_operator_faces(x, vx_f, vy_f, self.h)
                RHS = _nz(x + 0.5 * dt_sub * Lx); _finite(RHS, "RHS(fwd)")

                def A_op(z):
                    return _nz(L_operator_faces(z, vx_f, vy_f, self.h))

                # Solve (I - 0.5 dt L) x^{n+1} = RHS  -> using A_op in solve
                def A_lin(z):  # linear operator (I - 0.5 dt L)
                    return _nz(z - 0.5 * dt_sub * A_op(z))

                x = solve_linear_with_fallback(A_lin, RHS, x, kind="fwd", dt_sub=dt_sub)
                _finite(x, "theta(substep)")
                del Lx, RHS

            del vx_f_raw, vy_f_raw, vx_f, vy_f, v_mid_c, spd
            theta[n + 1] = x

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.forward_seconds = time.perf_counter() - _interface_forward_started
        clear_cache("State.solve done")
        return theta

# ============================================================
# Adjoint: backward CN with SAME face-velocity operator (skew-symmetric)
# ============================================================
class Adjoint:
    def __init__(self, XY, h, time, u1, u2, rho_T, device):
        self.XY = XY.to(device, dtype=torch.float64)
        self.h = float(h)
        self.time = time.to(device, dtype=torch.float64)
        self.u1 = u1.contiguous().to(device, dtype=torch.float64)
        self.u2 = u2.contiguous().to(device, dtype=torch.float64)
        self.rho_T = rho_T.to(device, dtype=torch.float64)
        self.device = device
        b1n, b2n = b1b2(self.XY)
        self.b1_n = b1n.to(device, dtype=torch.float64)
        self.b2_n = b2n.to(device, dtype=torch.float64)

    @staticmethod
    def _n2c(f_n: torch.Tensor) -> torch.Tensor:
        if f_n.dim() == 3:
            return 0.25 * (f_n[:, :-1, :-1] + f_n[:, 1:, :-1] + f_n[:, :-1, 1:] + f_n[:, 1:, 1:])
        else:
            return 0.25 * (f_n[:-1, :-1] + f_n[1:, :-1] + f_n[:-1, 1:] + f_n[1:, 1:])

    def _v_center_cell(self, t_idx: int) -> torch.Tensor:
        M = self.u1.shape[0]; T_steps = self.time.shape[0]
        ctrl_idx = int(min(((t_idx + 0.5) * M) // (T_steps - 1), M - 1))
        v_nodal = self.u1[ctrl_idx] * self.b1_n + self.u2[ctrl_idx] * self.b2_n
        return self._n2c(v_nodal)

    @torch.no_grad()
    def solve(self):
        Np1 = self.XY.shape[1]
        H = W = Np1 - 1
        T_steps = self.time.shape[0]

        rho = torch.zeros((T_steps, H, W), device=self.device, dtype=torch.float64)

        # terminal condition -> cell-centered (float64)
        eta = self.rho_T
        if eta.shape == (Np1, Np1):
            eta = self._n2c(eta)
        if eta.shape != (H, W):
            raise ValueError(f"[Adjoint] rho_T must be (N,N)=({H},{W}); got {tuple(self.rho_T.shape)}")
        eta = _nz(eta); _finite(eta, "eta_T")
        rho[-1] = eta

        cfl_max = 0.9

        for n in range(T_steps - 2, -1, -1):
            dt = float((self.time[n + 1] - self.time[n]).item())

            with torch.no_grad():
                v_mid_c = 0.5 * (self._v_center_cell(n) + self._v_center_cell(n + 1))
                v_mid_c = _nz(v_mid_c.to(torch.float64)); _finite(v_mid_c, f"v_mid(adj,n={n})")

            # SAME face velocities and projection as forward
            vx_f_raw, vy_f_raw = build_face_velocities_from_cell(v_mid_c, self.h)
            vx_f, vy_f = project_to_div_free_faces(vx_f_raw, vy_f_raw, self.h)

            spd = torch.sqrt(v_mid_c[0] ** 2 + v_mid_c[1] ** 2)
            vmax = torch.nan_to_num(spd, nan=0.0, posinf=0.0, neginf=0.0).max().item()
            nsub = max(1, int(math.ceil((vmax * dt / self.h) / cfl_max)))
            dt_sub = dt / nsub

            x = _nz(rho[n + 1].clone()); _finite(x, f"rho[n+1] start n={n}")

            for _ in range(nsub):
                # Discrete adjoint for CN with skew-symmetric L:
                # (I + 0.5 dt L) ρ^n = (I - 0.5 dt L) ρ^{n+1}
                Lx = L_operator_faces(x, vx_f, vy_f, self.h)
                RHS = _nz(x - 0.5 * dt_sub * Lx); _finite(RHS, f"RHS(adj,n={n})")

                def A_op(z):  # L(z) with same v
                    return _nz(L_operator_faces(z, vx_f, vy_f, self.h))

                def A_lin(z):  # (I + 0.5 dt L) · z
                    return _nz(z + 0.5 * dt_sub * A_op(z))

                x = solve_linear_with_fallback(A_lin, RHS, x, kind="adj", dt_sub=dt_sub)
                _finite(x, f"rho(substep,n={n})")
                del Lx, RHS

            rho[n] = x
            del vx_f_raw, vy_f_raw, vx_f, vy_f, v_mid_c, spd

        clear_cache("Adjoint.solve done")
        return rho

# ============================================================
# Optimality (unchanged logic, now everything is float64 on device)
# ============================================================
class Optimality():
    def __init__(self, XY, h, time, gamma1, gamma2, theta, rho, u1, u2):
        b1_n, b2_n = b1b2(XY.to(theta.device, dtype=torch.float64))
        def _n2c(f):  # -> cell
            return 0.25*(f[:, :-1, :-1] + f[:, 1:, :-1] + f[:, :-1, 1:] + f[:, 1:, 1:])
        self.b1 = _n2c(b1_n).to(theta.device, dtype=torch.float64)   # (2,N,N)
        self.b2 = _n2c(b2_n).to(theta.device, dtype=torch.float64)

        self.XY = XY.to(theta.device, dtype=torch.float64)
        self.h = float(h)
        self.time = time.to(theta.device, dtype=torch.float64)
        self.gamma1 = float(gamma1)
        self.gamma2 = float(gamma2)
        self.theta = theta      # (T,N,N) float64
        self.rho = rho          # (T,N,N) float64
        self.u1 = u1.to(theta.device, dtype=torch.float64)  # (M,)
        self.u2 = u2.to(theta.device, dtype=torch.float64)  # (M,)
        self.divide_num = max(1, self.time.shape[0] // max(1, self.u1.shape[0]))

        self.grad_rho = self.nabla_rho(self.rho)  # (T,2,N,N)

    def nabla_rho(self, rho):
        T, H, W = rho.shape
        g = torch.empty((T, 2, H, W), dtype=rho.dtype, device=rho.device)
        # ∂y
        g[:, 0, 1:-1, :] = (rho[:, 2:, :] - rho[:, :-2, :]) / (2 * self.h)
        g[:, 0, 0,     :] = (rho[:, 1,  :] - rho[:, 0,   :]) / self.h
        g[:, 0, -1,    :] = (rho[:, -1, :] - rho[:, -2,  :]) / self.h
        # ∂x
        g[:, 1, :, 1:-1] = (rho[:, :, 2:] - rho[:, :, :-2]) / (2 * self.h)
        g[:, 1, :, 0   ] = (rho[:, :, 1 ] - rho[:, :, 0   ]) / self.h
        g[:, 1, :, -1  ] = (rho[:, :, -1] - rho[:, :, -2  ]) / self.h
        return g

    @torch.no_grad()
    def solve_GD(self):
        grad_u1 = torch.zeros_like(self.u1)
        grad_u2 = torch.zeros_like(self.u2)

        int_subtime = self.time.max() / self.u1.shape[0]
        H, W = self.XY.shape[1], self.XY.shape[2]

        # (b_i, b_j) inner-products (normalized by area)
        b1b1 = torch.sum(self.b1[0] * self.b1[0] + self.b1[1] * self.b1[1]) / (H * W)
        b2b1 = torch.sum(self.b2[0] * self.b1[0] + self.b2[1] * self.b1[1]) / (H * W)
        b1b2 = torch.sum(self.b1[0] * self.b2[0] + self.b1[1] * self.b2[1]) / (H * W)
        b2b2 = torch.sum(self.b2[0] * self.b2[0] + self.b2[1] * self.b2[1]) / (H * W)

        length_time = self.time.max() / self.u1.shape[0]
        T = self.time.shape[0]
        M = self.u1.shape[0]

        for i in range(M):
            start_time = i * self.divide_num
            end_time = T if i == M - 1 else (i + 1) * self.divide_num

            theta_seg = self.theta[start_time:end_time]
            grad_rho_seg = self.grad_rho[start_time:end_time]
            prod_b1 = grad_rho_seg[:, 0, :, :] * self.b1[0] + grad_rho_seg[:, 1, :, :] * self.b1[1]
            prod_b2 = grad_rho_seg[:, 0, :, :] * self.b2[0] + grad_rho_seg[:, 1, :, :] * self.b2[1]

            int_theta_rho_b1 = length_time * torch.sum(theta_seg * prod_b1, dim=[1, 2]) / (H * W)
            int_theta_rho_b1 = torch.sum(int_theta_rho_b1) / (end_time - start_time)

            int_theta_rho_b2 = length_time * torch.sum(theta_seg * prod_b2, dim=[1, 2]) / (H * W)
            int_theta_rho_b2 = torch.sum(int_theta_rho_b2) / (end_time - start_time)

            grad_u1[i] = self.u1[i] * self.gamma1 * b1b1 + self.u2[i] * self.gamma2 * b1b2 + int_theta_rho_b1 / int_subtime
            grad_u2[i] = self.u1[i] * self.gamma1 * b2b1 + self.u2[i] * self.gamma2 * b2b2 + int_theta_rho_b2 / int_subtime

        return grad_u1, grad_u2

# ============================================================
# One FONC iteration (forward, adjoint, gradients, line search)
# with diagnostic checks for mass/energy/<θ,ρ>
# ============================================================
@torch.no_grad()
def FONCs(
    XY, h, time, u1, u2, gamma1, gamma2, grad_b1, grad_b2,
    iter, d_old, device, DJ_d_old_norm, J_base,
    grad_u1_prev, grad_u2_prev, example, basis=None
):
    """
    One FONC iteration:
      - forward solve (theta)
      - terminal MixNorm and adjoint (rho)
      - optimality gradients wrt controls (grad_u1, grad_u2)
      - Armijo backtracking with PR+ conjugate direction
      - diagnostics: mass(theta), energy(theta), <theta,rho> (area-weighted)

    Notes on memory:
      * Everything runs under no_grad() in float64.
      * Temporaries are deleted ASAP; clear_cache() is called on accept/reject.
      * We only keep diagnostics for the accepted step (or fallback).
    """
    # --- ensure dtype/device once, up front ---
    XY   = XY.to(device=device, dtype=torch.float64)
    time = time.to(device=device, dtype=torch.float64)
    u1   = u1.to(device=device, dtype=torch.float64)
    u2   = u2.to(device=device, dtype=torch.float64)

    # default placeholders (in case we hit the fallback branch)
    mass_theta  = None
    energy_theta = None
    theta_rho   = None
    DJ_d_norm   = DJ_d_old_norm

    if iter == 1:
        # forward
        theta = State(XY, h, time, u1, u2, device, example).solve()

        # terminal functional + adjoint
        eta_T, mix_norm_T = MixNorm(theta[-1], h).solve()
        eta_T = _nz(eta_T).to(device=device, dtype=torch.float64)
        rho   = Adjoint(XY, h, time, u1, u2, eta_T, device).solve()

        # diagnostics at the CURRENT iterate (kept for printing; final ones returned after accept)
        cell_area = h * h
        mass0   = (theta.sum(dim=(1, 2)) * cell_area)
        energy0 = (0.5 * (theta * theta).sum(dim=(1, 2)) * cell_area)
        tr0     = (cell_area * (theta * rho).reshape(theta.shape[0], -1).sum(dim=1))
        print("Initial Diagnostics:")
        print(f"[check] mass(theta) max: {float(mass0.max()): .3e}, min: {float(mass0.min()): .3e}")
        print(f"[check] E(theta)    max: {float(energy0.max()): .3e}, min: {float(energy0.min()): .3e}")
        print(f"[check] <theta,rho> max: {float(tr0.max()): .3e},  min: {float(tr0.min()): .3e}")
        del mass0, energy0, tr0

        # gradient wrt controls
        grad_u1, grad_u2 = Optimality(
            XY, h, time, gamma1, gamma2, theta, rho, u1, u2
        ).solve_GD()
        if basis == "b1":
            grad_u2.zero_()
        elif basis == "b2":
            grad_u1.zero_()

        # control regularization with ||v||^2
        b1, b2 = b1b2(XY)
        b1 = b1.to(device=device, dtype=torch.float64)
        b2 = b2.to(device=device, dtype=torch.float64)
        v  = v_combine(u1, u2, b1, b2).to(device=device, dtype=torch.float64)
        J_base = 0.5 * (mix_norm_T.to(torch.float64) ** 2) + (gamma1 / 2.0) * (v.square().sum() / (XY.shape[1] * XY.shape[2] * time.shape[0]))
        print(f"J: {float(J_base):.4e}")

        # search direction (neg. gradient)
        d_old = torch.stack((-grad_u1, -grad_u2), dim=1)

        # store current grad norm^2 (for logging)
        g_curr    = torch.stack((grad_u1, grad_u2), dim=1).reshape(-1)
        DJ_d_old_norm = torch.dot(g_curr, g_curr)
        print(f"DJ_d_old_norm: {float(DJ_d_old_norm):.4e}")

        # housekeeping
        del b1, b2, v, eta_T, rho, g_curr

    # set slope with current gradient (if not in scope, use previous)
    g1_curr = grad_u1 if 'grad_u1' in locals() else grad_u1_prev.to(device=device, dtype=torch.float64).view_as(u1)
    g2_curr = grad_u2 if 'grad_u2' in locals() else grad_u2_prev.to(device=device, dtype=torch.float64).view_as(u2)

    eta        = 1.0
    gamma_eta  = 0.5
    c1         = 1e-5

    # slope g^T d (must be negative for Armijo to succeed)
    DJ_dn_t = (g1_curr * d_old[:, 0]).sum() + (g2_curr * d_old[:, 1]).sum()
    DJ_dn   = float(DJ_dn_t.item())
    if DJ_dn >= 0.0:
        # reset to steepest descent
        d_old = torch.stack((-g1_curr, -g2_curr), dim=1)
        DJ_dn = -float((g1_curr.square().sum() + g2_curr.square().sum()).item())

    J_out = None

    while True:
        # trial controls
        u1_try = u1 + eta * d_old[:, 0]
        u2_try = u2 + eta * d_old[:, 1]

        # forward with trial controls
        theta_try = State(XY, h, time, u1_try, u2_try, device, example).solve()
        eta_T_try, mix_norm_T_try = MixNorm(theta_try[-1], h).solve()
        eta_T_try = _nz(eta_T_try).to(device=device, dtype=torch.float64)
        rho_try   = Adjoint(XY, h, time, u1_try, u2_try, eta_T_try, device).solve()

        # diagnostics for trial (only keep if accepted)
        cell_area = h * h
        mass_try   = (theta_try.sum(dim=(1, 2)) * cell_area)
        energy_try = (0.5 * (theta_try * theta_try).sum(dim=(1, 2)) * cell_area)
        tr_try     = (cell_area * (theta_try * rho_try).reshape(theta_try.shape[0], -1).sum(dim=1))
        print(f"[check] mass(theta) max: {float(mass_try.max()): .3e}, min: {float(mass_try.min()): .3e}")
        print(f"[check] E(theta)    max: {float(energy_try.max()): .3e}, min: {float(energy_try.min()): .3e}")
        print(f"[check] <theta,rho> max: {float(tr_try.max()): .3e},  min: {float(tr_try.min()): .3e}")

        # objective at trial
        b1, b2 = b1b2(XY)
        b1 = b1.to(device=device, dtype=torch.float64)
        b2 = b2.to(device=device, dtype=torch.float64)
        v_try = v_combine(u1_try, u2_try, b1, b2).to(device=device, dtype=torch.float64)
        J_try = 0.5 * (mix_norm_T_try.to(torch.float64) ** 2) + (gamma1 / 2.0) * (v_try.square().sum() / (XY.shape[1] * XY.shape[2] * time.shape[0]))
        print(f"J_try: {float(J_try):.4e}, J_base: {float(J_base):.4e}, Armijo RHS: {float(J_base + c1 * eta * DJ_dn):.4e}, eta: {eta:.4e}")

        # Armijo test
        if J_try <= J_base + c1 * eta * DJ_dn:
            print(f"eta: {eta:.4e}")

            # accept
            u1 = u1_try; u2 = u2_try

            # new gradient at accepted controls
            g1_new, g2_new = Optimality(
                XY, h, time, gamma1, gamma2, theta_try, rho_try, u1, u2
            ).solve_GD()
            if basis == "b1":
                g2_new.zero_()
            elif basis == "b2":
                g1_new.zero_()

            # PR+ beta
            g_prev   = torch.stack((g1_curr, g2_curr), dim=1).reshape(-1)
            g_new    = torch.stack((g1_new,  g2_new ), dim=1).reshape(-1)
            DJ_d_norm = torch.dot(g_new, g_new)
            y_vec     = g_new - g_prev
            num       = torch.dot(g_new, y_vec)
            den       = torch.dot(g_prev, g_prev) + torch.tensor(1e-30, dtype=torch.float64, device=device)
            beta_pr   = torch.clamp(num / den, min=0.0)

            d = torch.stack((-g1_new + beta_pr * d_old[:, 0],
                             -g2_new + beta_pr * d_old[:, 1]), dim=1)

            # carry forward state/gradients/diagnostics
            grad_u1, grad_u2 = g1_new, g2_new
            theta            = theta_try
            J_out            = J_try

            # keep diagnostics for the accepted iterate
            mass_theta   = mass_try
            energy_theta = energy_try
            theta_rho    = tr_try

            # cleanup temporaries
            del v_try, b1, b2, eta_T_try, rho_try, g_prev, g_new, y_vec, num, den
            clear_cache("Armijo accept")
            break

        elif eta < 1e-6:
            print("eta too small (fallback)")
            # fallback: keep old direction/gradient; recompute theta at current (u1,u2)
            d           = d_old
            grad_u1     = g1_curr
            grad_u2     = g2_curr
            theta       = State(XY, h, time, u1, u2, device, example).solve()
            rho         = Adjoint(XY, h, time, u1, u2, MixNorm(theta[-1], h).solve()[0], device).solve()
            eta_T_cur, mix_norm_T_cur = MixNorm(theta[-1], h).solve()

            b1, b2 = b1b2(XY)
            b1 = b1.to(device=device, dtype=torch.float64)
            b2 = b2.to(device=device, dtype=torch.float64)
            v_cur = v_combine(u1, u2, b1, b2).to(device=device, dtype=torch.float64)
            J_out = 0.5 * (mix_norm_T_cur.to(torch.float64) ** 2) + (gamma1 / 2.0) * (v_cur.square().sum() / (XY.shape[1] * XY.shape[2] * time.shape[0]))

            # diagnostics at fallback
            cell_area = h * h
            mass_theta   = (theta.sum(dim=(1, 2)) * cell_area)
            energy_theta = (0.5 * (theta * theta).sum(dim=(1, 2)) * cell_area)
            theta_rho    = (cell_area * (theta * rho).reshape(theta.shape[0], -1).sum(dim=1))

            # cleanup
            del v_cur, b1, b2, eta_T_cur
            clear_cache("Armijo fallback")
            break

        else:
            # reject & backtrack
            del theta_try, rho_try, v_try, b1, b2, eta_T_try, mass_try, energy_try, tr_try
            clear_cache("Armijo reject")
            eta *= gamma_eta

    return J_out, u1, u2, theta, d, DJ_d_norm, grad_u1, grad_u2, mass_theta, energy_theta, theta_rho
