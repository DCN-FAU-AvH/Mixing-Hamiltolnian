"""
Doswell-frontogenesis optimization (N = 2 modes) on the unit disk.

Solves the reduced-order optimal control problem of Section 5.3 in polar
coordinates: the domain is the disk {|x - x_c| < R} with x_c = (0.5, 0.5),
R = 0.5, and the two basis fields are (i) the standard Doswell vortex
v_Doswell centered at x_c and (ii) a five-cell multi-vortex Doswell-type
field formed by superposing five Doswell vortices with cubic radial cutoffs.

The Lagrangian forward/adjoint dynamics are integrated on a polar grid by
the implicit midpoint rule with no-penetration enforced via a radial cutoff;
the optimizer is the same projected Polak-Ribiere CG with Armijo line search
used for the cellular case. After convergence, the optimized controls are
re-evaluated by an Eulerian polar finite-volume transport solver and the
H^{-1} mix-norm is reported.

Run:
    python main_polar.py --init 1 --R_u 10.0     # constant initial guess
    python main_polar.py --init 2 --R_u 10.0     # cos/sin initial guess
"""
import argparse
import numpy as np
import torch
import time
import os
from utils.FONC_polar import FONCs_Lagrangian_Polar, State_ODE_Polar
from utils.plot_polar import (
    plot_interface_evolution_polar,
    plot_interface_length_polar,
    plot_controls_polar,
    plot_cost_convergence_polar,
    plot_theta_polar,
    plot_mixnorm_polar,
)
from utils.FVM_solver_polar import State_FVM_Polar, MixNormPolar
from utils.tools_polar import initialize_polar_grid
from utils.tools import project_to_L2_ball_pair, l2_norm_pair
from utils.util import logging_setup


def main():
    if torch.cuda.is_available():
        device = 'cuda:0'
    else:
        device = 'cpu'
        num_cores = os.cpu_count()
        torch.set_num_threads(num_cores)
        print(f"Configured PyTorch to use {num_cores} CPU threads.")

    logger, save_folder = logging_setup()
    logger.info(f"Using device: {device}")
    logger.info("Running Doswell Polar Optimization (1 Doswell + 5 Doswell)")

    # ----------------------------------------------------------------
    # Parameters (calibrated to match FONC-Doswell-Polar project)
    # ----------------------------------------------------------------
    R_max = 0.5       # Disk radius
    T = 5.0           # Time horizon (Doswell needs longer T than cellular)
    M_t = 5000        # Number of time steps (dt = 0.005)
    N_pts = 100000     # Marker points (50K sufficient for length measurement)

    epsilon_tol = 1e-4
    # Penalty on ||u||^2 (coefficient norm): gamma_k = lam for all k.
    # The Doswell basis functions have very different L^2 norms, so a pure
    # L^2(Omega) penalty on psi creates an impractical imbalance; using
    # equal weights corresponds to penalizing the coefficient vector directly.
    gamma1 = 1e-5
    gamma2 = 1e-5
    parser = argparse.ArgumentParser()
    parser.add_argument('--init', type=int, default=1, choices=[1, 2],
                        help='control init: 1=constant, 2=cosine/sine')
    parser.add_argument('--R_u', type=float, default=10.0,
                        help='radius of the L^2(0,T;R^N) ball for projected-gradient')
    args = parser.parse_args()
    control_init_type = args.init
    R_u = args.R_u

    # ----------------------------------------------------------------
    # Discretization
    # ----------------------------------------------------------------
    time_arr = torch.linspace(0, T, M_t + 1, device=device, dtype=torch.float64)

    # Initial interface: horizontal diameter of the disk from (-R_max, 0) to (R_max, 0)
    x_init = torch.linspace(-R_max, R_max, N_pts, device=device, dtype=torch.float64)
    y_init = torch.zeros(N_pts, device=device, dtype=torch.float64)
    XY_init = torch.stack((x_init, y_init), dim=0)

    # Initialize controls
    if control_init_type == 1:
        u1 = torch.ones_like(time_arr[:-1])
        u2 = torch.ones_like(time_arr[:-1])
    elif control_init_type == 2:
        u1 = torch.cos(torch.pi * time_arr[:-1] / T / 2)
        u2 = torch.sin(torch.pi * time_arr[:-1] / T / 2)
    else:
        raise ValueError("control_init_type must be 1 or 2")

    # Ensure the initial control is feasible for the projected-gradient method.
    dt_step = (time_arr[1] - time_arr[0]).item()
    u1, u2 = project_to_L2_ball_pair(u1, u2, R_u, dt_step)
    logger.info(f"Projected-gradient radius R_u = {R_u}; "
                f"||u_0||_L2 = {l2_norm_pair(u1, u2, dt_step):.4e}")

    iter_count = 1
    J_old = None      # Will be set from first iteration
    DJ_d = 1.0
    grad_u1 = grad_u2 = 1.0
    d = torch.zeros((M_t, 2), device=device, dtype=torch.float64)
    eta_prev = None

    J_history = []
    t_start = time.time()

    # ----------------------------------------------------------------
    # Optimization Loop
    # ----------------------------------------------------------------
    while True:
        J_new, u1, u2, d, DJ_d, grad_u1, grad_u2, eta_prev = FONCs_Lagrangian_Polar(
            XY_init, time_arr, u1, u2, gamma1, gamma2,
            iter_count, d, device, DJ_d,
            J_old if J_old is not None else 1e10,
            grad_u1, grad_u2,
            R_max=R_max, eta_prev=eta_prev, checkpoint_interval=5000,
            R_u=R_u,
        )

        J_val = J_new if isinstance(J_new, float) else J_new.item()
        J_history.append(J_val)

        if J_old is not None:
            convergence = abs(J_val - J_old) / (1.0 + abs(J_val))
        else:
            convergence = float('inf')

        t_iter = time.time()
        u_norm = l2_norm_pair(u1, u2, dt_step)
        status = 'active' if u_norm >= 0.999 * R_u else 'inactive'
        print(f"Iter: {iter_count} | J: {J_val:.4e} | Converge: {convergence:.3e} "
              f"| ||u||_L2: {u_norm:.4e}/{R_u} ({status}) | Time: {t_iter - t_start:.2f}s")

        if convergence < epsilon_tol and iter_count > 1:
            print("Optimal Control Converged!")
            break

        if iter_count >= 1000:
            print("Max Iterations reached.")
            break

        J_old = J_val
        iter_count += 1

    t_end = time.time()
    final_u_norm = l2_norm_pair(u1, u2, dt_step)
    logger.info(f"Final ||u*||_L2 = {final_u_norm:.4e}  (R_u = {R_u}, "
                f"ratio = {final_u_norm / R_u:.4e})")
    print(f"Total Optimization Time: {t_end - t_start:.2f}s")

    # ----------------------------------------------------------------
    # Post-optimization: FVM and Mix-norm on polar grid (GPU)
    # ----------------------------------------------------------------
    # Free GPU memory before post-optimization
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    Nr = 1000
    Nphi = 1000

    logger.info("Initializing polar grid for FVM...")
    grid = initialize_polar_grid(Nr, Nphi, R_max, device)
    time_fvm = torch.linspace(0, T, M_t + 1, device=device, dtype=torch.float64)

    logger.info("Starting FVM solver on polar grid...")
    fvm_solver = State_FVM_Polar(grid, time_fvm, u1, u2, device, R_max)
    theta_FVM = fvm_solver.solve()

    logger.info("Computing MixNorm trajectory...")
    mix_norm_traj = []
    for k in range(theta_FVM.shape[0]):
        if k % 500 == 0:
            print(f"  MixNorm Step {k}/{theta_FVM.shape[0]}")
        _, mn = MixNormPolar(theta_FVM[k], grid).solve()
        mix_norm_traj.append(mn.item())
    mix_norm_traj = np.array(mix_norm_traj)

    # Move FVM results to CPU and free GPU before visualization
    theta_FVM_cpu = theta_FVM.cpu()
    grid_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in grid.items()}
    time_fvm_cpu = time_fvm.cpu()
    del theta_FVM, grid, fvm_solver
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ----------------------------------------------------------------
    # Visualization (on CPU — full ODE trajectory is too large for GPU)
    # ----------------------------------------------------------------
    print("Generating visual plots...")

    cpu = 'cpu'
    u1_cpu = u1.cpu()
    u2_cpu = u2.cpu()
    time_arr_cpu = time_arr.cpu()

    N_pts_vis = 200000
    x_init_vis = torch.linspace(-R_max, R_max, N_pts_vis, device=cpu, dtype=torch.float64)
    y_init_vis = torch.zeros(N_pts_vis, device=cpu, dtype=torch.float64)
    XY_init_vis = torch.stack((x_init_vis, y_init_vis), dim=0)

    # Interface evolution with remeshing for visualization
    visual_solver = State_ODE_Polar(XY_init_vis, time_arr_cpu, u1_cpu, u2_cpu, cpu, R_max, do_remesh=True)
    X_traj_visual = visual_solver.solve()
    plot_interface_evolution_polar(X_traj_visual, save_folder, R_max)
    plot_interface_length_polar(X_traj_visual, time_arr_cpu, save_folder)
    plot_controls_polar(time_arr_cpu.numpy(), u1_cpu.numpy(), u2_cpu.numpy(), save_folder)
    plot_cost_convergence_polar(J_history, save_folder)

    # Theta and mix-norm on polar grid
    plot_theta_polar(theta_FVM_cpu, grid_cpu['R'], grid_cpu['Phi'], save_folder)
    plot_mixnorm_polar(time_fvm_cpu.numpy(), mix_norm_traj, save_folder)

    # Save data
    np.savez(
        os.path.join(save_folder, "data_polar.npz"),
        u1=u1.cpu().numpy(),
        u2=u2.cpu().numpy(),
        t=time_arr.cpu().numpy(),
        mix_norm=mix_norm_traj,
        J_history=np.array(J_history),
    )

    print("Run Complete.")


if __name__ == "__main__":
    main()