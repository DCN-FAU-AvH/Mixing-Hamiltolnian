import torch
import math
import gc
from utils.tools import get_b1_b2
import torch.nn.functional as F

# Ensure all new floating tensors default to float64 (double)
torch.set_default_dtype(torch.float64)

def initialize(L, N, T, M_t, device):
    """
    Initializes the spatial grid and time points for FVM.
    """
    x = torch.linspace(0, L, N + 1, device=device)
    y = torch.linspace(0, L, N + 1, device=device)
    Y, X = torch.meshgrid(y, x, indexing='ij')
    XY = torch.stack((X, Y), dim=0)
    time = torch.linspace(0, T, M_t + 1, device=device)
    return XY, time

def v_combine(u1, u2, b1, b2):
    """
    Broadcasts the control coefficients over the basis fields so the returned
    velocity matches the spatial shape of b1/b2.
    """
    u1_t = torch.as_tensor(u1, dtype=b1.dtype, device=b1.device)
    u2_t = torch.as_tensor(u2, dtype=b2.dtype, device=b2.device)

    if u1_t.ndim == 0:
        return u1_t * b1 + u2_t * b2

    expand_shape = u1_t.shape + (1,) * b1.ndim
    return u1_t.reshape(expand_shape) * b1 + u2_t.reshape(expand_shape) * b2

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
    Central (arithmetic-average) interpolation of phi to faces.
    """
    H, W = phi_c.shape
    device, dtype = phi_c.device, phi_c.dtype

    flux_x = torch.zeros((H, W + 1), device=device, dtype=dtype)
    flux_y = torch.zeros((H + 1, W), device=device, dtype=dtype)

    # --- X-direction (vertical interior faces) ---
    if W > 1:
        phi_face_x = 0.5 * (phi_c[:, :-1] + phi_c[:, 1:])   # (H, W-1)
        flux_x[:, 1:-1] = vx_f[:, 1:-1] * phi_face_x

    # --- Y-direction (horizontal interior faces) ---
    if H > 1:
        phi_face_y = 0.5 * (phi_c[:-1, :] + phi_c[1:, :])   # (H-1, W)
        flux_y[1:-1, :] = vy_f[1:-1, :] * phi_face_y

    # Divergence of fluxes (cell-centered)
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
# Forward solver: implicit-midpoint with face-velocity fluxes (div-free)
# ============================================================
class State_FVM:
    def __init__(self, XY, h, time, device, u1, u2):
        self.XY = XY.to(device, dtype=torch.float64)
        self.h = float(h)
        self.time = time.to(device, dtype=torch.float64)
        self.device = device
        self.u1 = u1.to(device, dtype=torch.float64)
        self.u2 = u2.to(device, dtype=torch.float64)

    @torch.no_grad()
    def solve(self):
        # Calculate cell centers for velocity evaluation
        # self.XY is nodal (vertices) with shape (2, N+1, N+1)
        X_n = self.XY[0]
        Y_n = self.XY[1]

        # Average nodes to get centers (H, W) where H=N, W=N
        X_c = 0.25 * (X_n[:-1, :-1] + X_n[1:, :-1] + X_n[:-1, 1:] + X_n[1:, 1:])
        Y_c = 0.25 * (Y_n[:-1, :-1] + Y_n[1:, :-1] + Y_n[:-1, 1:] + Y_n[1:, 1:])
        XY_c = torch.stack((X_c, Y_c), dim=0)
        b1_c, b2_c = get_b1_b2(XY_c)

        Np1 = self.XY.shape[1]
        H = W = Np1 - 1
        T_steps = self.time.shape[0]

        if self.u1.shape[0] != T_steps - 1 or self.u2.shape[0] != T_steps - 1:
            raise ValueError(
                "State_FVM expects u1 and u2 to have length len(time) - 1."
            )

        theta = torch.zeros((T_steps, H, W), device=self.device, dtype=torch.float64)

        # IC (cell-centered) in float64
        # We can reuse Y_c calculated above for the initial condition
        theta[0] = torch.tanh((Y_c - 0.5) / 0.01).to(torch.float64)

        cfl_max = 0.9
        midpoint_iters = 10

        for n in range(T_steps - 1):
            t_n = self.time[n]
            t_np1 = self.time[n + 1]
            dt = float((t_np1 - t_n).item())

            with torch.no_grad():
                v_mid_c = v_combine(self.u1[n], self.u2[n], b1_c, b2_c)
                v_mid_c = _nz(v_mid_c)
                _finite(v_mid_c, "v_mid(fwd)")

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
                x_curr = x
                L_curr = L_operator_faces(x_curr, vx_f, vy_f, self.h)
                x_next = _nz(x_curr + dt_sub * L_curr)

                for _ in range(midpoint_iters):
                    x_mid = 0.5 * (x_curr + x_next)
                    L_mid = L_operator_faces(x_mid, vx_f, vy_f, self.h)
                    x_next = _nz(x_curr + dt_sub * L_mid)

                x = x_next
                _finite(x, "theta(substep)")
                del x_curr, L_curr, x_next

            del vx_f_raw, vy_f_raw, vx_f, vy_f, spd
            theta[n + 1] = x

        clear_cache("State.solve done")
        return theta


class MixNorm:
    def __init__(self, theta_all, h):
        # theta_all: (T, H, W)
        self.theta_all = theta_all
        self.h = h

    @torch.no_grad()
    def solve(self):
        T_steps = self.theta_all.shape[0]
        mix_norms = torch.zeros(T_steps, device=self.theta_all.device)
        # Compute per time step
        for i in range(T_steps):
            _, val = self.solve_poisson_and_mixnorm(self.theta_all[i], self.h)
            mix_norms[i] = val
        return None, mix_norms

    def solve_poisson_and_mixnorm(self, f, h):
        N = f.shape[0]
        f_compat = f - f.mean()
        b = (h**2) * f_compat.flatten()
        def A_func(x):
            u = x.view(N, N)
            u_pad = F.pad(u.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode='replicate').squeeze()
            Au = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1] - 4.0 * u)
            return Au.flatten()

        # Simple CG
        x = torch.zeros_like(b); r = b - A_func(x); p = r.clone(); rsold = torch.dot(r, r)
        for _ in range(500):
            Ap = A_func(p); alpha = rsold / (torch.dot(p, Ap) + 1e-20)
            x += alpha * p; r -= alpha * Ap; rsnew = torch.dot(r, r)
            if rsnew < 1e-10: break
            p = r + (rsnew / rsold) * p; rsold = rsnew
        
        u = x.view(N, N)
        ux = torch.zeros_like(u); uy = torch.zeros_like(u)
        ux[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2 * h)
        uy[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * h)
        mn = torch.sqrt(torch.sum(ux**2 + uy**2) * (h**2))
        return u, mn
