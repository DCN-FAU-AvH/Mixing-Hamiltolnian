import os
import argparse
import time

from final_report import write_final_report
from fixed_control_regularization import CONTROL_PENALTY_MATRIX

import numpy as np
import torch

from utils.tools_polar import initialize_polar, b1doswell_polar, b_5circles_polar
from utils.operators_polar import get_advection_matrix_sparse
from utils.mix_norm_polar import MixNormPolar
from utils.plot import plot_u1u2_step, plot_theta, plot_mixnorm_ln, plot_properties
from utils.util import scipy_sparse_to_torch_coo, spmv, bicgstab


def solve_forward(grid, time_steps, u1, u2, A1, A2):
    """Forward state solve using Crank–Nicolson on GPU.

    Time step:
        (I + 0.5 dt A(u_k)) θ_{k+1} = (I - 0.5 dt A(u_k)) θ_k
    where A(u_k) = u1[k]*A1 + u2[k]*A2.

    A1, A2 are torch sparse tensors on the same device as u1/u2.
    """
    Nr = grid["Nr"]
    Nphi = grid["Nphi"]
    dt = (time_steps[1] - time_steps[0]).item()
    M_t = len(time_steps) - 1
    device = u1.device

    theta = torch.zeros(M_t + 1, Nr, Nphi, device=device, dtype=torch.float64)

    # Initial condition (unchanged)
    R_grid = grid["R"]
    Phi_grid = grid["Phi"]
    Y = R_grid * torch.sin(Phi_grid)
    delta = 0.01
    theta[0] = torch.tanh(Y / delta)

    n = Nr * Nphi
    factor = 0.5 * dt

    for k in range(M_t):
        th_old = theta[k].reshape(n)
        c1 = u1[k]
        c2 = u2[k]

        # rhs = (I - factor*A) th_old
        rhs = th_old - factor * (c1 * spmv(A1, th_old) + c2 * spmv(A2, th_old))

        def matvec(x: torch.Tensor) -> torch.Tensor:
            return x + factor * (c1 * spmv(A1, x) + c2 * spmv(A2, x))

        x, _iters, _rel = bicgstab(matvec, rhs, x0=th_old, tol=1e-10, maxiter=300)
        theta[k + 1] = x.reshape(Nr, Nphi)

    eta_T, mix_norm_T = MixNormPolar(theta[-1], grid).solve()
    J_state = 0.5 * (mix_norm_T ** 2)
    return theta, J_state, eta_T, mix_norm_T


def solve_adjoint(grid, time_steps, u1, u2, eta_T, A1_T, A2_T):
    """Adjoint solve using Crank–Nicolson on GPU.

    Backward step:
        (I + 0.5 dt A(u_k)^T) ρ_k = (I - 0.5 dt A(u_k)^T) ρ_{k+1}
    """
    Nr = grid["Nr"]
    Nphi = grid["Nphi"]
    dt = (time_steps[1] - time_steps[0]).item()
    M_t = len(time_steps) - 1
    device = u1.device

    rho = torch.zeros(M_t + 1, Nr, Nphi, device=device, dtype=torch.float64)
    rho[M_t] = eta_T * grid["Area"]

    n = Nr * Nphi
    factor = 0.5 * dt

    for k in range(M_t - 1, -1, -1):
        r_new = rho[k + 1].reshape(n)
        c1 = u1[k]
        c2 = u2[k]

        rhs = r_new - factor * (c1 * spmv(A1_T, r_new) + c2 * spmv(A2_T, r_new))

        def matvec(x: torch.Tensor) -> torch.Tensor:
            return x + factor * (c1 * spmv(A1_T, x) + c2 * spmv(A2_T, x))

        x, _iters, _rel = bicgstab(matvec, rhs, x0=r_new, tol=1e-10, maxiter=300)
        rho[k] = x.reshape(Nr, Nphi)

    return rho


def streamfunction_penalty(dt, u1, u2, control_matrix):
    # The agreed Q=lambda*M includes the two Doswell modes' cross term.
    return 0.5 * dt * torch.sum(
        control_matrix[0, 0] * u1 ** 2
        + 2.0 * control_matrix[0, 1] * u1 * u2
        + control_matrix[1, 1] * u2 ** 2
    )


def compute_gradient(grid, time_steps, u1, u2, theta, rho, control_matrix, A1, A2):
    dt = (time_steps[1] - time_steps[0]).item()
    M_t = len(time_steps) - 1
    grad1 = torch.zeros_like(u1)
    grad2 = torch.zeros_like(u2)

    theta_rho = torch.sum(theta * rho, dim=(1, 2))

    n = grid["Nr"] * grid["Nphi"]

    for k in range(M_t):
        theta_bar = 0.5 * (theta[k] + theta[k + 1])
        rho_bar = 0.5 * (rho[k] + rho[k + 1])

        th_flat = theta_bar.reshape(n)
        div1 = spmv(A1, th_flat).reshape_as(theta_bar)
        div2 = spmv(A2, th_flat).reshape_as(theta_bar)

        sens1 = -torch.sum(rho_bar * div1)
        sens2 = -torch.sum(rho_bar * div2)

        grad1[k] = dt * (control_matrix[0, 0] * u1[k] + control_matrix[0, 1] * u2[k] + sens1)
        grad2[k] = dt * (control_matrix[1, 0] * u1[k] + control_matrix[1, 1] * u2[k] + sens2)

    mass = torch.sum(theta * grid["Area"], dim=(1, 2))
    energy = 0.5 * torch.sum(theta ** 2 * grid["Area"], dim=(1, 2))
    return grad1, grad2, mass, energy, theta_rho


def main():
    parser = argparse.ArgumentParser(description="Original polar Sobolev algorithm; D1=init1, D2=init2.")
    parser.add_argument("--case", choices=("D1", "D2"), required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)

    # Hardcoded GPU target (user requested cuda:0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, but this script is configured for cuda:0.")
    device = torch.device("cuda:0")

    R_val = 0.5
    Nr = 500
    Nphi = 500
    T = 5.0
    Mt = 5000
    Mv = Mt
    control_matrix = torch.tensor(CONTROL_PENALTY_MATRIX, device=device, dtype=torch.float64)

    print("Initializing...")
    grid, time_steps, u1, u2 = initialize_polar(R_val, Nr, Nphi, T, Mt, Mv, device, {"D1": "init1", "D2": "init2"}[args.case])

    print("Computing Basis...")
    b1_basis = b1doswell_polar(grid)
    b2_basis = b_5circles_polar(grid, R_max=R_val)

    print("Assembling Matrices (SciPy CPU -> torch sparse GPU)...")
    A1_scipy = get_advection_matrix_sparse(grid, b1_basis[0], b1_basis[1]).tocsc()
    A2_scipy = get_advection_matrix_sparse(grid, b2_basis[0], b2_basis[1]).tocsc()
    A1 = scipy_sparse_to_torch_coo(A1_scipy, device=device, dtype=torch.float64)
    A2 = scipy_sparse_to_torch_coo(A2_scipy, device=device, dtype=torch.float64)
    A1_T = A1.transpose(0, 1).coalesce()
    A2_T = A2.transpose(0, 1).coalesce()

    history_t = time_steps.detach().cpu().numpy()
    dt = (time_steps[1] - time_steps[0]).item()
    domain_area = torch.sum(grid["Area"])

    # Timing endpoints only; no per-call observers or recording.
    torch.cuda.synchronize(device)
    computation_start = time.perf_counter()
    print("Initial Forward...")
    theta, J_state, eta_T, _ = solve_forward(grid, time_steps, u1, u2, A1, A2)
    J = J_state + streamfunction_penalty(dt, u1, u2, control_matrix)
    print(f"Initial Cost J = {J.item():.6e}")

    # Mix-norm trajectory
    mix_norm_traj = []
    for k_idx in range(theta.shape[0]):
        _, mn = MixNormPolar(theta[k_idx], grid).solve()
        mix_norm_traj.append(mn.item())
    mix_norm_traj = np.array(mix_norm_traj)

    rho = solve_adjoint(grid, time_steps, u1, u2, eta_T, A1_T, A2_T)
    g1, g2, mass, energy, tr = compute_gradient(grid, time_steps, u1, u2, theta, rho, control_matrix, A1, A2)

    d1 = -g1
    d2 = -g2
    gnorm = torch.sqrt(torch.sum(d1 ** 2) + torch.sum(d2 ** 2))
    if gnorm.item() > 0:
        d1 = d1 / gnorm
        d2 = d2 / gnorm

    eta = 1000.0
    c1 = 1e-4
    gamma_eta = 0.5
    stop_eta = 1e-8

    print("Optimization Loop...")
    for iter_k in range(1, 101):
        slope = (torch.dot(g1, d1) + torch.dot(g2, d2)).item()
        if slope >= 0:
            print(f"  [Iter {iter_k}] Slope >= 0. Resetting.")
            d1 = -g1
            d2 = -g2
            gnorm = torch.sqrt(torch.sum(d1 ** 2) + torch.sum(d2 ** 2))
            if gnorm.item() > 0:
                d1 = d1 / gnorm
                d2 = d2 / gnorm
            slope = (torch.dot(g1, d1) + torch.dot(g2, d2)).item()
            eta = 5.0

        success = False
        current_eta = eta
        while True:
            u1_t = u1 + current_eta * d1
            u2_t = u2 + current_eta * d2

            theta_try, J_state_try, eta_T_try, _ = solve_forward(grid, time_steps, u1_t, u2_t, A1, A2)
            J_try = J_state_try + streamfunction_penalty(dt, u1_t, u2_t, control_matrix)

            if J_try.item() <= J.item() + c1 * current_eta * slope:
                print(f"Iter {iter_k:02d}: Accepted eta={current_eta:.4e}, J={J_try.item():.6e}")
                u1 = u1_t
                u2 = u2_t
                J = J_try
                theta = theta_try

                rho = solve_adjoint(grid, time_steps, u1, u2, eta_T_try, A1_T, A2_T)
                g1_new, g2_new, mass, energy, tr = compute_gradient(
                    grid, time_steps, u1, u2, theta, rho, control_matrix, A1, A2
                )

                g_dot_g = torch.sum(g1 ** 2) + torch.sum(g2 ** 2)
                g_new_dot_diff = torch.sum(g1_new * (g1_new - g1)) + torch.sum(g2_new * (g2_new - g2))
                beta = max(0.0, (g_new_dot_diff / (g_dot_g + 1e-20)).item())

                d1_un = -g1_new + beta * d1
                d2_un = -g2_new + beta * d2
                d_norm_new = torch.sqrt(torch.sum(d1_un ** 2) + torch.sum(d2_un ** 2))
                if d_norm_new.item() > 0:
                    d1 = d1_un / d_norm_new
                    d2 = d2_un / d_norm_new
                else:
                    d1 = d1_un
                    d2 = d2_un

                g1 = g1_new
                g2 = g2_new
                eta = current_eta * 1.5
                success = True

                mix_norm_traj = []
                for k_idx in range(theta.shape[0]):
                    _, mn = MixNormPolar(theta[k_idx], grid).solve()
                    mix_norm_traj.append(mn.item())
                mix_norm_traj = np.array(mix_norm_traj)
                break

            if current_eta < stop_eta:
                print("Line search failed.")
                success = False
                break
            current_eta *= gamma_eta

        if not success:
            break

    torch.cuda.synchronize(device)
    computation_seconds = time.perf_counter() - computation_start
    save_folder = args.out
    write_final_report(
        case=args.case,
        save_folder=save_folder,
        times=history_t,
        mix_norm=mix_norm_traj,
        computation_seconds=computation_seconds,
        accepted_iterations=iter_k if success else iter_k - 1,
        original_stop_reason="MAX_100_ITERATIONS" if success else "LINE_SEARCH_FAILED",
        final_objective=float(J.item()),
        gpu_model=torch.cuda.get_device_name(device),
    )
    os.makedirs(save_folder, exist_ok=True)
    np.savez(
        f"{save_folder}/data_polar.npz",
        theta=theta.detach().cpu().numpy(),
        u1=u1.detach().cpu().numpy(),
        u2=u2.detach().cpu().numpy(),
        t=history_t,
        mix_norm=mix_norm_traj,
        mass=mass.detach().cpu().numpy(),
        energy=energy.detach().cpu().numpy(),
        theta_rho=tr.detach().cpu().numpy(),
        R=grid["R"].detach().cpu().numpy(),
        Phi=grid["Phi"].detach().cpu().numpy(),
    )

    plot_u1u2_step(history_t, u1.detach().cpu().numpy(), u2.detach().cpu().numpy(), save_folder)
    plot_theta(theta.detach().cpu().numpy(), save_folder, grid["R"].detach().cpu().numpy(), grid["Phi"].detach().cpu().numpy())
    plot_mixnorm_ln(history_t, mix_norm_traj, save_folder)
    plot_properties(
        history_t,
        mass.detach().cpu().numpy(),
        energy.detach().cpu().numpy(),
        tr.detach().cpu().numpy(),
        save_folder,
    )
    print("Done.")


if __name__ == "__main__":
    main()
