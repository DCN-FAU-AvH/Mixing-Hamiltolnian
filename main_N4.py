"""
N=4 cellular-flow optimization experiment.

Uses 4 basis functions h_k(x,y) = sin(k*pi*x)*sin(k*pi*y), k=1..4.
Reuses existing plotting and mix-norm utilities from utils/.
"""
import argparse
import numpy as np
import torch
import time
import os
import math
import gc

from utils.plot import (plot_interface_evolution, plot_interface_length,
                        plot_controls, plot_cost_convergence, plot_theta, plot_mixnorm)
from utils.FVM_solver import initialize, MixNorm, build_face_velocities_from_cell, \
    project_to_div_free_faces, L_operator_faces, clear_cache, _nz, _finite
from utils.ODE_solver import compute_length, terminal_length_gradient, reparameterize_interface
from utils.tools import project_to_L2_ball_stack, l2_norm_stack
from utils.util import logging_setup

torch.set_default_dtype(torch.float64)

N_BASIS = 4  # number of cellular-flow modes


# ============================================================
# Basis functions and Jacobians for k = 1..N_BASIS
# ============================================================

def get_basis(X):
    """
    Returns list of N_BASIS basis fields, each of shape (2, *spatial_dims).
    v_k = nabla^perp h_k = (-dh_k/dy, dh_k/dx)
    h_k = sin(k*pi*x) * sin(k*pi*y)
    """
    x = X[0]
    y = X[1]
    basis = []
    for k in range(1, N_BASIS + 1):
        kpi = k * math.pi
        skx = torch.sin(kpi * x)
        ckx = torch.cos(kpi * x)
        sky = torch.sin(kpi * y)
        cky = torch.cos(kpi * y)
        bx = -kpi * skx * cky   # -dh/dy
        by =  kpi * ckx * sky   #  dh/dx
        basis.append(torch.stack((bx, by), dim=0))
    return basis


def get_grad_basis(X):
    """
    Returns list of N_BASIS Jacobians, each of shape (2, 2, N_particles).
    gb[i,j] = d(v_k_i)/d(x_j)
    """
    x = X[0]
    y = X[1]
    grads = []
    for k in range(1, N_BASIS + 1):
        kpi = k * math.pi
        k2pi2 = kpi * kpi
        skx = torch.sin(kpi * x)
        ckx = torch.cos(kpi * x)
        sky = torch.sin(kpi * y)
        cky = torch.cos(kpi * y)

        gb_xx = -k2pi2 * ckx * cky
        gb_xy =  k2pi2 * skx * sky
        gb_yx = -k2pi2 * skx * sky
        gb_yy =  k2pi2 * ckx * cky

        gb = torch.stack((
            torch.stack((gb_xx, gb_xy), dim=0),
            torch.stack((gb_yx, gb_yy), dim=0),
        ), dim=0)
        grads.append(gb)
    return grads


# ============================================================
# ODE solvers (N=4 version)
# ============================================================

def forward_solve(XY_init, time_arr, u, device, do_remesh=False):
    """
    Forward ODE with implicit midpoint.
    u: (M_t, N_BASIS) control tensor
    Returns X_traj: (M_t+1, 2, N_pts)
    """
    T_steps = time_arr.shape[0]
    N_pts = XY_init.shape[1]
    X_traj = torch.zeros((T_steps, 2, N_pts), device=device, dtype=torch.float64)
    X_traj[0] = XY_init

    for n in range(T_steps - 1):
        X_curr = X_traj[n]
        dt = time_arr[n + 1] - time_arr[n]

        # Predictor
        basis_curr = get_basis(X_curr)
        v_guess = sum(u[n, k] * basis_curr[k] for k in range(N_BASIS))
        X_next = X_curr + dt * v_guess

        # Implicit midpoint corrector
        for _ in range(5):
            X_mid = 0.5 * (X_curr + X_next)
            basis_mid = get_basis(X_mid)
            v_mid = sum(u[n, k] * basis_mid[k] for k in range(N_BASIS))
            X_next = X_curr + dt * v_mid

        if do_remesh:
            X_traj[n + 1] = reparameterize_interface(X_next, N_pts)
        else:
            X_traj[n + 1] = X_next

    return X_traj


def adjoint_solve(X_traj, time_arr, u, device, epsilon=1e-8):
    """
    Adjoint ODE backward in time.
    Returns pX_traj: (M_t+1, 2, N_pts)
    """
    T_steps = time_arr.shape[0]
    N_pts = X_traj.shape[2]
    pX_traj = torch.zeros((T_steps, 2, N_pts), device=device, dtype=torch.float64)

    pX_traj[-1] = -terminal_length_gradient(X_traj[-1], epsilon)

    for n in range(T_steps - 1, 0, -1):
        dt = time_arr[n] - time_arr[n - 1]
        pX_curr = pX_traj[n]
        X_mid = 0.5 * (X_traj[n] + X_traj[n - 1])

        grads_mid = get_grad_basis(X_mid)
        gv_mid = sum(u[n - 1, k] * grads_mid[k] for k in range(N_BASIS))

        pX_prev = pX_curr.clone()
        for _ in range(5):
            pX_mid = 0.5 * (pX_curr + pX_prev)
            pX_dot_x = -(gv_mid[0, 0] * pX_mid[0] + gv_mid[1, 0] * pX_mid[1])
            pX_dot_y = -(gv_mid[0, 1] * pX_mid[0] + gv_mid[1, 1] * pX_mid[1])
            pX_prev = pX_curr - dt * torch.stack((pX_dot_x, pX_dot_y), dim=0)

        pX_traj[n - 1] = pX_prev

    return pX_traj


# ============================================================
# Cost and gradient
# ============================================================

def compute_cost(X_traj, u, gamma, dt):
    """
    Discrete cost with L^2(Omega) penalty:
    J = -Length(X(T)) + (dt/2) * gamma * sum_{k,n} u_{k,n}^2
    where gamma = lam * ||h_k||^2_{L^2(Omega)} (same for all k in orthogonal basis).
    """
    length = compute_length(X_traj[-1])
    reg = 0.5 * dt * gamma * torch.sum(u**2)
    return -length + reg


def get_gradient(X_traj, pX_traj, u, gamma, dt):
    """
    Assembles the control gradient for all N_BASIS modes.
    Returns grad_u: (M_t, N_BASIS)
    """
    M = u.shape[0]
    grad_u = torch.zeros_like(u)

    for n in range(M):
        X_mid = 0.5 * (X_traj[n] + X_traj[n + 1])
        pX_mid = 0.5 * (pX_traj[n] + pX_traj[n + 1])
        basis_mid = get_basis(X_mid)

        for k in range(N_BASIS):
            inner = pX_mid[0] * basis_mid[k][0] + pX_mid[1] * basis_mid[k][1]
            grad_u[n, k] = gamma * u[n, k] * dt + torch.sum(inner) * dt

    # Gradient clipping (same as FONC.py)
    max_g = torch.max(torch.abs(grad_u))
    if max_g > 1.0:
        grad_u = grad_u / max_g

    return grad_u


# ============================================================
# Optimization step (CG + Armijo, matching FONC.py exactly)
# ============================================================

@torch.no_grad()
def optimization_step(
    XY_init, time_arr, u, gamma,
    iter_count, d_old, device, DJ_d_old_norm, J_base,
    grad_u_prev, epsilon=1e-8, R_u=float('inf')
):
    dt = (time_arr[1] - time_arr[0]).item()

    if iter_count == 1:
        X_traj = forward_solve(XY_init, time_arr, u, device)
        pX_traj = adjoint_solve(X_traj, time_arr, u, device, epsilon)
        grad_u = get_gradient(X_traj, pX_traj, u, gamma, dt)
        J_base = compute_cost(X_traj, u, gamma, dt)
        print(f"Initial Cost J: {float(J_base):.4e}")

        d_old = -grad_u.clone()
        max_d = torch.max(torch.abs(d_old))
        if max_d > 0.5:
            d_old = 0.5 * (d_old / max_d)
        DJ_d_old_norm = torch.sum(grad_u**2)

    g_curr = grad_u if 'grad_u' in locals() else grad_u_prev
    DJ_d_norm = torch.sum(g_curr**2)

    eta = 1.0
    gamma_eta = 0.5
    c1 = 1e-5

    # Slope validation
    DJ_dn = float(torch.sum(g_curr * d_old).item())
    if DJ_dn >= 0.0:
        d_old = -g_curr.clone()
        max_d = torch.max(torch.abs(d_old))
        if max_d > 0.5:
            d_old = 0.5 * (d_old / max_d)
        DJ_dn = float(torch.sum(g_curr * d_old).item())

    J_out = None

    # Armijo line search
    while True:
        u_try = u + eta * d_old
        X_try = forward_solve(XY_init, time_arr, u_try, device)
        J_try = compute_cost(X_try, u_try, gamma, dt)

        if J_try <= J_base + c1 * eta * DJ_dn:
            print(f"Accepted step eta: {eta:.4e} | J_try: {float(J_try):.4e}")
            u = u_try

            # Projected-gradient step: orthogonal projection onto
            # {u : ||u||_{L^2(0,T;R^N)} <= R_u}. No-op when inactive.
            u_proj = project_to_L2_ball_stack(u, R_u, dt)
            if u_proj is not u:
                u = u_proj
                X_try = forward_solve(XY_init, time_arr, u, device)
                J_try = compute_cost(X_try, u, gamma, dt)

            pX_try = adjoint_solve(X_try, time_arr, u, device, epsilon)
            g_new = get_gradient(X_try, pX_try, u, gamma, dt)

            # Polak-Ribière CG
            g_prev_flat = g_curr.reshape(-1)
            g_new_flat = g_new.reshape(-1)
            DJ_d_norm = torch.dot(g_new_flat, g_new_flat)
            y_vec = g_new_flat - g_prev_flat
            num = torch.dot(g_new_flat, y_vec)
            den = torch.dot(g_prev_flat, g_prev_flat) + 1e-30
            beta_pr = torch.clamp(num / den, min=0.0)

            d = -g_new + beta_pr * d_old
            max_d_new = torch.max(torch.abs(d))
            if max_d_new > 0.5:
                d = 0.5 * (d / max_d_new)

            grad_u = g_new
            X_traj = X_try
            J_out = J_try
            break

        elif eta < 1e-8:
            print("Eta too small. Falling back to previous step.")
            d = d_old
            grad_u = g_curr
            X_traj = forward_solve(XY_init, time_arr, u, device)
            J_out = compute_cost(X_traj, u, gamma, dt)
            DJ_d_norm = torch.sum(grad_u**2)
            break
        else:
            eta *= gamma_eta

    return J_out, u, X_traj, d, DJ_d_norm, grad_u


# ============================================================
# FVM forward solver (N=4 version, reuses helpers from FVM_solver.py)
# ============================================================

class State_FVM_N4:
    """FVM forward solver for N=4 cellular flow, reusing FVM infrastructure."""
    def __init__(self, XY, h, time, device, u):
        self.XY = XY.to(device, dtype=torch.float64)
        self.h = float(h)
        self.time = time.to(device, dtype=torch.float64)
        self.device = device
        self.u = u.to(device, dtype=torch.float64)

    @torch.no_grad()
    def solve(self):
        X_n = self.XY[0]
        Y_n = self.XY[1]
        X_c = 0.25 * (X_n[:-1, :-1] + X_n[1:, :-1] + X_n[:-1, 1:] + X_n[1:, 1:])
        Y_c = 0.25 * (Y_n[:-1, :-1] + Y_n[1:, :-1] + Y_n[:-1, 1:] + Y_n[1:, 1:])
        XY_c = torch.stack((X_c, Y_c), dim=0)
        basis_c = get_basis(XY_c)

        Np1 = self.XY.shape[1]
        H = W = Np1 - 1
        T_steps = self.time.shape[0]

        theta = torch.zeros((T_steps, H, W), device=self.device, dtype=torch.float64)
        theta[0] = torch.tanh((Y_c - 0.5) / 0.01).to(torch.float64)

        cfl_max = 0.9
        midpoint_iters = 10

        for n in range(T_steps - 1):
            t_n = self.time[n]
            t_np1 = self.time[n + 1]
            dt = float((t_np1 - t_n).item())

            with torch.no_grad():
                v_mid_c = sum(self.u[n, k] * basis_c[k] for k in range(N_BASIS))
                v_mid_c = _nz(v_mid_c)
                _finite(v_mid_c, "v_mid(fwd)")

            vx_f_raw, vy_f_raw = build_face_velocities_from_cell(v_mid_c, self.h)
            vx_f, vy_f = project_to_div_free_faces(vx_f_raw, vy_f_raw, self.h)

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

        clear_cache("State_FVM_N4.solve done")
        return theta


# ============================================================
# Custom controls plot for N=4
# ============================================================

def plot_controls_N4(time_arr, u, save_folder):
    """Plots the 4 optimized controls, analogous to plot_controls for N=2."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if hasattr(time_arr, 'cpu'):
        time_arr = time_arr.cpu().numpy()
    if hasattr(u, 'cpu'):
        u = u.cpu().numpy()

    plt.figure(figsize=(8, 6))
    colors = ['red', 'blue', 'green', 'orange']
    for k in range(N_BASIS):
        u_plot = np.append(u[:, k], u[-1, k])
        plt.plot(time_arr, u_plot, color=colors[k], label=rf'$u_{k+1}(t)$')

    plt.margins(x=0)
    plt.xlim(time_arr[0], time_arr[-1])
    plt.xlabel(r'$t$')
    plt.ylabel(r'$u_k(t)$')
    plt.legend()
    plt.savefig(os.path.join(save_folder, 'controls_u1u2u3u4.png'), bbox_inches='tight')
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    if torch.cuda.is_available():
        device = 'cuda:0'
    else:
        device = 'cpu'
        num_cores = os.cpu_count()
        torch.set_num_threads(num_cores)
        print(f"Configured PyTorch to use {num_cores} CPU threads.")

    # Logging setup
    logger, save_folder = logging_setup()
    logger.info(f"Using device: {device}")

    parser = argparse.ArgumentParser()
    parser.add_argument('--R_u', type=float, default=10.0,
                        help='radius of the L^2(0,T;R^N) ball for projected-gradient')
    args = parser.parse_args()
    R_u = args.R_u

    # Parameters (same as main.py)
    L = 1.0
    T = 1.0
    M_t = 1000
    N_pts = 500000
    epsilon_tol = 1e-6
    # L^2(Omega) penalty: gamma_k = lam * ||h_k||^2_{L^2(Omega)}
    # For cellular basis h_k = sin(k*pi*x)*sin(k*pi*y) on [0,1]^2:
    #   ||h_k||^2_{L^2} = 1/4 for all k.
    lam = 4e-5
    norm_hk_sq = 0.25   # ||h_k||^2_{L^2(Omega)} = 1/4
    gamma = lam * norm_hk_sq  # = 1e-5

    # Discretization
    time_arr = torch.linspace(0, T, M_t + 1, device=device, dtype=torch.float64)
    x_init = torch.linspace(0, L, N_pts, device=device, dtype=torch.float64)
    y_init = torch.full((N_pts,), 0.5 * L, device=device, dtype=torch.float64)
    XY_init = torch.stack((x_init, y_init), dim=0)

    # Initial controls: modes 1,2 active at 1.0, modes 3,4 start at 0
    # Starting all modes at 1.0 creates too chaotic a flow for adjoint-based optimization.
    u = torch.zeros((M_t, N_BASIS), device=device, dtype=torch.float64)
    u[:, 0] = 1.0
    u[:, 1] = 1.0

    # Ensure the initial control is feasible for the projected-gradient method.
    dt_step = (time_arr[1] - time_arr[0]).item()
    u = project_to_L2_ball_stack(u, R_u, dt_step)
    logger.info(f"Projected-gradient radius R_u = {R_u}; "
                f"||u_0||_L2 = {l2_norm_stack(u, dt_step):.4e}")

    iter_count = 1
    J_old = 1e10
    DJ_d = 1.0
    grad_u_prev = torch.ones((M_t, N_BASIS), device=device, dtype=torch.float64)
    d = torch.zeros((M_t, N_BASIS), device=device, dtype=torch.float64)

    J_history = []
    t_start = time.time()

    # Optimization Loop
    while True:
        J_new, u, X_traj, d, DJ_d, grad_u_prev = optimization_step(
            XY_init, time_arr, u, gamma,
            iter_count, d, device, DJ_d, J_old, grad_u_prev,
            R_u=R_u,
        )

        J_val = J_new if isinstance(J_new, float) else J_new.item()
        J_history.append(J_val)

        convergence = abs(J_val - J_old) / (1.0 + abs(J_val))
        t_iter = time.time()
        u_norm = l2_norm_stack(u, dt_step)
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
    final_u_norm = l2_norm_stack(u, dt_step)
    logger.info(f"Final ||u*||_L2 = {final_u_norm:.4e}  (R_u = {R_u}, "
                f"ratio = {final_u_norm / R_u:.4e})")
    print(f"Total Optimization Time: {t_end - t_start:.2f}s")

    # ----------------------------------------------------------------
    # Post-optimization: FVM and Mix-norm (same as main.py)
    # ----------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    N = 1000
    h = L / N
    XY_grid, time_fvm = initialize(L, N, T, M_t, device)

    logger.info("Starting FVM solver...")
    fvm_solver = State_FVM_N4(XY_grid, h, time_fvm, device, u)
    theta_FVM = fvm_solver.solve()

    # Calculate MixNorm (reuse existing MixNorm class)
    mix_norm_solver = MixNorm(theta_FVM, h)
    _, mix_norm = mix_norm_solver.solve()

    # Move FVM results to CPU
    theta_FVM_cpu = theta_FVM.cpu()
    time_fvm_cpu = time_fvm.cpu()
    mix_norm_cpu = mix_norm.cpu()
    del theta_FVM, fvm_solver
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ----------------------------------------------------------------
    # Visualization (same structure as main.py)
    # ----------------------------------------------------------------
    print("Generating visual plots...")

    cpu = 'cpu'
    u_cpu = u.cpu()
    time_arr_cpu = time_arr.cpu()

    N_pts_vis =1000000
    x_init_vis = torch.linspace(0, L, N_pts_vis, device=cpu, dtype=torch.float64)
    y_init_vis = torch.full((N_pts_vis,), 0.5 * L, device=cpu, dtype=torch.float64)
    XY_init_vis = torch.stack((x_init_vis, y_init_vis), dim=0)

    # Visualization forward solve on CPU (N=4 version)
    X_traj_visual = forward_solve(XY_init_vis, time_arr_cpu, u_cpu, cpu, do_remesh=True)

    # Reuse existing plot functions
    plot_interface_evolution(X_traj_visual, save_folder)
    plot_interface_length(X_traj_visual, time_arr_cpu, save_folder)
    plot_controls_N4(time_arr_cpu, u_cpu, save_folder)
    plot_cost_convergence(J_history, save_folder)

    plot_theta(theta_FVM_cpu.numpy(), save_folder)
    plot_mixnorm(time_fvm_cpu.numpy(), mix_norm_cpu.numpy(), save_folder)

    # Save data
    np.savez(
        os.path.join(save_folder, "data.npz"),
        u=u_cpu.numpy(),
        t=time_arr_cpu.numpy(),
        mix_norm=mix_norm_cpu.numpy(),
        J_history=np.array(J_history),
    )

    print("Run Complete.")

if __name__ == "__main__":
    main()
