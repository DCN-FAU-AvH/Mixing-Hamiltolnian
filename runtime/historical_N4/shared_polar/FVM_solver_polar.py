import time
import torch
import scipy.sparse as sp
from shared_polar.shared_raw_solvers import scipy_sparse_to_torch_coo, spmv, bicgstab, cg
from shared_polar.shared_operators_polar import get_advection_matrix_sparse, get_laplacian_matrix_sparse
from shared_polar.shared_polar_fields import b1doswell_polar, b_5circles_polar


class MixNormPolar:
    """H^{-1}-type mix-norm on a polar grid.

    This implementation keeps the *solve* on GPU by:
      1) assembling the Laplacian once (SciPy, CPU) and converting it to a
         torch sparse tensor on the target device;
      2) solving the resulting SPD system with Conjugate Gradients (CG) using
         GPU sparse matvecs (torch.sparse.mm).

    Notes
    -----
    * SciPy is used only for *one-time* sparse matrix assembly.
    * The linear solve and all reductions are performed in torch on GPU.
    """

    def __init__(self, theta: torch.Tensor, grid: dict):
        self.theta = theta
        self.grid = grid

    def _get_neg_laplacian_reg(self, device: torch.device, dtype: torch.dtype):
        """Return (-Δ + εI) as a torch sparse COO tensor cached in grid."""
        key = "neg_laplacian_reg_torch"
        eps_key = "neg_laplacian_reg_eps"

        epsilon = 1e-8
        cached = self.grid.get(key, None)
        cached_eps = self.grid.get(eps_key, None)
        if cached is not None and cached.device == device and cached.dtype == dtype and cached_eps == epsilon:
            return cached

        # Assemble on CPU (SciPy) and convert to torch sparse on GPU.
        torch.cuda.synchronize(device)
        assembly_start = time.perf_counter()
        L = get_laplacian_matrix_sparse(self.grid)  # SciPy sparse
        neg_L = -L
        dim = neg_L.shape[0]
        neg_L_reg = neg_L + epsilon * sp.eye(dim, format="csc")

        A_torch = scipy_sparse_to_torch_coo(neg_L_reg, device=device, dtype=dtype)
        self.grid[key] = A_torch
        self.grid[eps_key] = epsilon
        torch.cuda.synchronize(device)
        self.grid['norm_matrix_assembly_seconds'] = time.perf_counter() - assembly_start
        return A_torch

    def solve(self):
        Nr = self.grid["Nr"]
        Nphi = self.grid["Nphi"]
        device = self.theta.device
        dtype = self.theta.dtype

        A = self._get_neg_laplacian_reg(device=device, dtype=dtype)

        # Build RHS on GPU, enforcing mean-free compatibility condition.
        f = self.theta.reshape(-1).clone()
        area = self.grid["Area"].reshape(-1)
        total_area = torch.sum(area)
        mean_f = torch.sum(f * area) / total_area
        f = f - mean_f

        def matvec(x: torch.Tensor) -> torch.Tensor:
            return spmv(A, x)

        # Solve A eta = f on GPU using CG (A is SPD after regularisation).
        eta, _iters, _rel = cg(matvec, f, x0=None, tol=1e-10, maxiter=800)

        # Gauge-fix: remove mean from eta.
        mean_eta = torch.sum(eta * area) / total_area
        eta = eta - mean_eta

        # Mix-norm value: sqrt( <eta, f>_Area )
        val_sq = torch.sum(eta * f * area)
        val_sq = torch.clamp(val_sq, min=0.0)
        mix_norm_val = torch.sqrt(val_sq)

        return eta.reshape(Nr, Nphi), mix_norm_val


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
        vr1, vphi1 = b1doswell_polar(grid)
        vr2, vphi2 = b_5circles_polar(grid, self.R_max)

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

        torch.cuda.synchronize(self.device)
        forward_start = time.perf_counter()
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

        torch.cuda.synchronize(self.device)
        self.forward_seconds = time.perf_counter() - forward_start
        return theta
