"""
Cellular-flow optimization (N = 2 modes) on the unit square.

Solves the reduced-order optimal control problem of Section 5.2:
maximize the length of an advected material interface under an L^2 penalty
on the control coefficients, with a projected Polak-Ribiere conjugate-gradient
optimizer using an Armijo line search and Lagrangian (marker-tracking)
forward/adjoint dynamics integrated by the implicit midpoint rule.

The two basis stream functions are h_k(x,y) = sin(k*pi*x)*sin(k*pi*y), k = 1, 2.
After the optimizer converges, the resulting controls (u_1(t), u_2(t)) are
re-evaluated by an Eulerian finite-volume transport solver and the H^{-1}
mix-norm of the transported scalar is reported alongside the geometric
length history.

Run:
    python main.py --init 1 --R_u 10.0     # constant initial guess
    python main.py --init 2 --R_u 10.0     # cos/sin initial guess
"""
import argparse
import numpy as np
import torch
import time
import os
import pytz
from utils.FONC import FONCs_Lagrangian
from utils.plot import plot_interface_evolution, plot_interface_length, plot_controls, plot_cost_convergence, plot_theta, plot_mixnorm
from utils.FVM_solver import initialize, State_FVM, MixNorm
from utils.util import logging_setup
from utils.ODE_solver import State_ODE
from utils.tools import project_to_L2_ball_pair, l2_norm_pair

def main():
    # utilize all available CPU cores.
    if torch.cuda.is_available():
        device = 'cuda:0'
        # On GPU, parallelism is automatic.
    else:
        device = 'cpu'
        num_cores = os.cpu_count()
        torch.set_num_threads(num_cores)
        print(f"Configured PyTorch to use {num_cores} CPU threads for parallel particle tracking.")

    # Logging setup
    logger, save_folder = logging_setup()
    logger.info(f"Using device: {device}")

    # Geometry & Time Parameters
    L = 1.0          
    T = 1.0
    M_t = 1000       
    N_pts = 100000     # Dense initial tracking for geometric interface-length measurement.
    
    epsilon_tol = 1e-6
    # L^2(Omega) penalty: gamma_k = lam * ||h_k||^2_{L^2(Omega)}
    # For cellular basis h_k = sin(k*pi*x)*sin(k*pi*y) on [0,1]^2:
    #   ||h_k||^2_{L^2} = 1/4 for all k.
    lam = 4e-5
    norm_hk_sq = 0.25   # ||h_k||^2_{L^2(Omega)} = 1/4
    gamma1 = lam * norm_hk_sq  # = 1e-5
    gamma2 = lam * norm_hk_sq  # = 1e-5
    parser = argparse.ArgumentParser()
    parser.add_argument('--init', type=int, default=1, choices=[1, 2],
                        help='control init: 1=constant, 2=cosine/sine')
    parser.add_argument('--R_u', type=float, default=10.0,
                        help='radius of the L^2(0,T;R^N) ball for projected-gradient')
    args = parser.parse_args()
    control_init_type = args.init
    R_u = args.R_u

    # Discretization
    time_arr = torch.linspace(0, T, M_t + 1, device=device, dtype=torch.float64)
    x_init = torch.linspace(0, L, N_pts, device=device, dtype=torch.float64)
    y_init = torch.full((N_pts,), 0.5 * L, device=device, dtype=torch.float64)
    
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
    J_old = 1e10
    DJ_d = 1.0
    grad_u1 = grad_u2 = 1.0
    d = torch.zeros((M_t, 2), device=device, dtype=torch.float64)

    J_history = []
    t_start = time.time()

    # Optimization Loop
    while True:
        J_new, u1, u2, X_traj, d, DJ_d, grad_u1, grad_u2 = FONCs_Lagrangian(
            XY_init, time_arr, u1, u2, gamma1, gamma2,
            iter_count, d, device, DJ_d, J_old, grad_u1, grad_u2,
            R_u=R_u,
        )

        J_val = J_new if isinstance(J_new, float) else J_new.item()
        J_history.append(J_val)

        convergence = abs(J_val - J_old) / (1.0 + abs(J_val))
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
    # Post-optimization: FVM and Mix-norm (GPU)
    # ----------------------------------------------------------------
    # Free GPU memory before post-optimization
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    N = 1000
    h = L / N
    XY_grid, time_fvm = initialize(L, N, T, M_t, device)

    logger.info("Starting FVM solver...")
    fvm_solver = State_FVM(XY_grid, h, time_fvm, device, u1, u2)
    theta_FVM = fvm_solver.solve()

    # Calculate MixNorm
    mix_norm_solver = MixNorm(theta_FVM, h)
    _, mix_norm = mix_norm_solver.solve()

    # Move FVM results to CPU and free GPU before visualization
    theta_FVM_cpu = theta_FVM.cpu()
    time_fvm_cpu = time_fvm.cpu()
    mix_norm_cpu = mix_norm.cpu()
    del theta_FVM, fvm_solver
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ----------------------------------------------------------------
    # Visualization (on CPU — full ODE trajectory may be too large for GPU)
    # ----------------------------------------------------------------
    print("Generating visual plots...")

    cpu = 'cpu'
    u1_cpu = u1.cpu()
    u2_cpu = u2.cpu()
    time_arr_cpu = time_arr.cpu()

    N_pts_vis = 200000
    x_init_vis = torch.linspace(0, L, N_pts_vis, device=cpu, dtype=torch.float64)
    y_init_vis = torch.full((N_pts_vis,), 0.5 * L, device=cpu, dtype=torch.float64)
    XY_init_vis = torch.stack((x_init_vis, y_init_vis), dim=0)

    visual_solver = State_ODE(XY_init_vis, time_arr_cpu, u1_cpu, u2_cpu, cpu, do_remesh=True)
    X_traj_visual = visual_solver.solve()
    plot_interface_evolution(X_traj_visual, save_folder)
    plot_interface_length(X_traj_visual, time_arr_cpu, save_folder)
    plot_controls(time_arr_cpu.numpy(), u1_cpu.numpy(), u2_cpu.numpy(), save_folder)
    plot_cost_convergence(J_history, save_folder)

    plot_theta(theta_FVM_cpu.numpy(), save_folder)
    plot_mixnorm(time_fvm_cpu.numpy(), mix_norm_cpu.numpy(), save_folder)

    # Save data
    np.savez(
        os.path.join(save_folder, "data.npz"),
        u1=u1_cpu.numpy(),
        u2=u2_cpu.numpy(),
        t=time_arr_cpu.numpy(),
        mix_norm=mix_norm_cpu.numpy(),
        J_history=np.array(J_history),
    )

    print("Run Complete.")

if __name__ == "__main__":
    main()