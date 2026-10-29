import os
import time
import logging
import pytz

from typing import Callable, Optional, Tuple

import torch


# -----------------------------------------------------------------------------
# Logging / output folder utilities (kept compatible with your original util.py)
# -----------------------------------------------------------------------------


def create_tests_folder(parent_folder: str = "", prefix: str = "", postfix: str = "") -> str:
    """Create a timestamped folder under CWD/.../parent_folder.

    The timestamp is rendered in Europe/Berlin timezone to match your original
    implementation.
    """
    time_stamp = int(time.time())
    time_zone = pytz.timezone("Europe/Berlin")
    test_time = pytz.datetime.datetime.fromtimestamp(time_stamp, time_zone)
    test_time = test_time.strftime("%Y%m%d-%H%M%S")
    tests_folder = os.getcwd() + f"/{parent_folder}/{prefix}{test_time}{postfix}"
    os.makedirs(tests_folder, exist_ok=True)
    print(f"\nWorking in folder {tests_folder}\n")
    return tests_folder


def logging_setup():
    """Create a logger and an output folder, returning (logger, save_folder)."""
    logger = logging.getLogger("my_logger")
    logger.setLevel(logging.DEBUG)

    save_folder = create_tests_folder(parent_folder="results", prefix="")
    file_handler = logging.FileHandler(save_folder + "/0_scenario.txt")
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)
    return logger, save_folder


# -----------------------------------------------------------------------------
# GPU sparse helpers + iterative solvers (used by main.py / main_basis.py / mix)
# -----------------------------------------------------------------------------


def scipy_sparse_to_torch_coo(A, device: torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Convert a SciPy sparse matrix to a torch sparse COO tensor on `device`.

    SciPy is used only for assembly; once converted, all matvecs/solves can run
    on GPU via torch.sparse.mm.
    """
    A_coo = A.tocoo()
    indices = torch.tensor(
        [A_coo.row, A_coo.col],
        device=device,
        dtype=torch.long,
    )
    values = torch.tensor(A_coo.data, device=device, dtype=dtype)
    out = torch.sparse_coo_tensor(indices, values, size=A_coo.shape, device=device, dtype=dtype)
    return out.coalesce()


def spmv(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Sparse matrix-vector multiply y = A x, where A is torch sparse COO/CSR.

    x must be 1D (n,) or 2D (n,1). Returns 1D (n,).
    """
    if x.dim() == 1:
        x2 = x.unsqueeze(1)
    elif x.dim() == 2 and x.shape[1] == 1:
        x2 = x
    else:
        raise ValueError("spmv expects x shape (n,) or (n,1)")
    y2 = torch.sparse.mm(A, x2)
    return y2.squeeze(1)


def bicgstab(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    x0: Optional[torch.Tensor] = None,
    tol: float = 1e-10,
    maxiter: int = 200,
) -> Tuple[torch.Tensor, int, float]:
    """BiCGSTAB iterative solver implemented in torch.

    Solves A x = b using only matvec(...) calls. Runs on whichever device `b`
    resides on (GPU for your use case).
    """
    device = b.device
    dtype = b.dtype
    nrm_b = torch.linalg.norm(b)
    if nrm_b == 0:
        return torch.zeros_like(b), 0, 0.0

    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    r_hat = r.clone()

    rho_old = torch.tensor(1.0, device=device, dtype=dtype)
    alpha = torch.tensor(1.0, device=device, dtype=dtype)
    omega = torch.tensor(1.0, device=device, dtype=dtype)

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
        # Early convergence
        if torch.linalg.norm(s) / nrm_b < tol:
            x = x + alpha * p
            rel = (torch.linalg.norm(b - matvec(x)) / nrm_b).item()
            return x, it, rel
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

    rel = (torch.linalg.norm(b - matvec(x)) / nrm_b).item()
    return x, maxiter, rel


def cg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    x0: Optional[torch.Tensor] = None,
    tol: float = 1e-10,
    maxiter: int = 800,
) -> Tuple[torch.Tensor, int, float]:
    """Conjugate Gradient (CG) solver in torch for SPD systems.

    Used for the regularised Poisson solve in mix_norm_polar.py.
    """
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
        rel = torch.sqrt(rs_new).div(nrm_b).item()
        if rel < tol:
            return x, it, rel
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new

    rel = (torch.linalg.norm(b - matvec(x)) / nrm_b).item()
    return x, maxiter, rel