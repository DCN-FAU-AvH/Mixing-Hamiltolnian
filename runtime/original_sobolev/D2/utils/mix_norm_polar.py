import torch
import scipy.sparse as sp

from utils.operators_polar import get_laplacian_matrix_sparse
from utils.util import scipy_sparse_to_torch_coo, spmv, cg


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
        L = get_laplacian_matrix_sparse(self.grid)  # SciPy sparse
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