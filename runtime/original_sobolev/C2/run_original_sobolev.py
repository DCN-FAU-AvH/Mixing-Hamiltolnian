"""Original Cartesian Sobolev algorithm; formal C1/C2 inputs, minimal reporting."""
import argparse
import json
import logging
import os
from pathlib import Path
from scipy.stats import linregress
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import time
from utils.tools import initialize, b1b2_grad
from utils.FONC_mixnorm import FONCs
from utils.mix_norm import MixNorm
from utils.plot import plot_mixnorm, plot_mixnorm_ln, plot_theta, plot_u1u2_step, plot_properties

def main(case, out):
    # Case inputs retain the existing formal experiments, independently of
    # the original single-basis entrypoint defaults. The numerical utils
    # and FONCs optimization loop are copied from the original source.
    example, u_init, basis = "example1", ("init1" if case == "C1" else "init2"), None
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    save_folder = str(out)
    logger = logging.getLogger('my_logger')
    logger.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler(out / "0_scenario.txt")
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    # Parameters
    L = 1.0
    N = 500
    h = L / N
    T = 1.0
    M_t = 1000
    M_v = M_t
    epsilon = 1e-6      # convergence tolerance for cost
    gamma1 = 1e-5       # regularization weight for control (u1)
    gamma2 = 1e-5       # regularization weight for control (u2)
    
    logger.info("Optimization with original FONCs and both basis controls:")
    logger.info(f"Basis: {basis} | example: {example} | u_init: {u_init}")
    logger.info(f"h: {h} | T: {T} | M_t: {M_t} | M_v: {M_v} | epsilon: {epsilon} "
                f"| gamma1: {gamma1} | gamma2: {gamma2}")
    
    # Initialize grid, time, and initial control guess
    XY, t, u1, u2 = initialize(L, N, T, M_t, M_v, device, u_init)
    # Enforce control restriction: only one basis is active
    if basis == "b1":
        u2 = u2 * 0.0  # restrict to b1 (zero out u2)
    elif basis == "b2":
        u1 = u1 * 0.0  # restrict to b2 (zero out u1)
    
    # Precompute spatial gradients of b1, b2 (required by FONCs signature)
    grad_b1, grad_b2 = b1b2_grad(XY)
    
    # Initialize optimization loop variables
    iter_count = 1
    J_prev = 1e10               # previous cost (start with a large number)
    DJ_d_norm_prev = 1.0        # previous gradient norm (for CG normalization)
    grad_u1_prev = torch.zeros_like(u1)
    grad_u2_prev = torch.zeros_like(u2)
    # Initial conjugate direction d (zeros)
    d = torch.zeros((M_v, 2), device=device, dtype=torch.float64)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    optimization_started = time.perf_counter()
    
    # Optimization loop
    while True:
        # Perform one FONC iteration (with basis restriction)
        J_new, u1, u2, theta, d, DJ_d_norm, grad_u1, grad_u2, mass_theta, energy_theta, theta_rho = FONCs(
            XY, h, t, u1, u2, gamma1, gamma2, grad_b1, grad_b2,
            iter_count, d, device, DJ_d_norm_prev, J_prev,
            grad_u1_prev, grad_u2_prev, example, basis
        )
        # Convert J_new (which might be tensor) to float for convergence check
        J_val = float(J_new) if isinstance(J_new, torch.Tensor) else J_new
        
        # Convergence check (relative change in J)
        diff = abs(J_val - J_prev) / (1.0 + abs(J_val))
        log_line = (f"Iter: {iter_count} | J: {J_val:.3e} | Convergence: {diff:.3e}")
        logger.info(log_line); print(log_line)
        if diff < epsilon:
            print("Converged!")
            logger.info("Converged successfully.")
            break
        
        # Prepare for next iteration
        J_prev = J_val
        iter_count += 1
        DJ_d_norm_prev = DJ_d_norm
        grad_u1_prev = grad_u1.detach().clone()
        grad_u2_prev = grad_u2.detach().clone()
    
    # The only added in-loop-related measurement brackets the original loop.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_s = time.perf_counter() - optimization_started
    logger.info(f"Total time: {total_s:.2f}s")
    record = dict(
        case=case, algorithm="ORIGINAL_FONCs_CONTROL_COST_ONLY",
        status="ORIGINAL_OBJECTIVE_CHANGE_STOP", completed=False,
        optimizer_wall_seconds=total_s,
        optimizer_time_scope="Original loop only; setup and final report excluded",
        final_iteration=iter_count, final_objective=J_val, original_change=diff,
        example=example, initial=u_init, active_basis=basis,
        gamma1=gamma1, gamma2=gamma2, L=L, N=N, T=T, M_t=M_t, M_v=M_v,
        projection_cg=dict(tolerance=1e-12, max_iterations=500),
        norm_cg=dict(tolerance=1e-6, max_iterations=1000),
        gmres=dict(tolerance=1e-12, max_iterations=2000, restart=40),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        added_runtime_residual_guards=False, recovery_checkpoints=False,
        numerical_stationarity_claimed=False,
        decay_rates=None)
    (out / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)
    report_started = time.perf_counter()
    
    # Compute mix-norm over time for the optimized theta field
    M_steps = M_t + 1  # number of time steps
    mix_norm = torch.zeros((M_steps, 1), dtype=torch.float32, device=device)
    for i in range(M_steps):
        _, mix_val = MixNorm(theta[i, :, :], h).solve()
        mix_norm[i, 0] = mix_val
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    record["history_norm_wall_seconds"] = time.perf_counter() - report_started
    # Original final reporting copies remain outside the optimization bracket.
    t_np         = t.cpu().numpy()
    u1_np        = u1.cpu().numpy()
    u2_np        = u2.cpu().numpy()
    mix_norm_np  = mix_norm.cpu().numpy()
    # Fixed-window rates are published immediately when final norms exist.
    # Invalid windows remain explicit; no samples or fit windows are selected.
    record["decay_rates"] = {
        "half_primary": fit_fixed_window(t_np, mix_norm_np, len(t_np) // 2),
        "full_auxiliary": fit_fixed_window(t_np, mix_norm_np, 0),
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)
    theta_np     = theta.cpu().numpy()
    mass_theta_np   = mass_theta.cpu().numpy()
    energy_theta_np = energy_theta.cpu().numpy()
    theta_rho_np    = theta_rho.cpu().numpy()
    
    # Save all results to a .npz file
    np.savez_compressed(f"{save_folder}/results.npz",
                        t=t_np, u1=u1_np, u2=u2_np,
                        theta=theta_np, mix_norm=mix_norm_np,
                        mass_theta=mass_theta_np,
                        energy_theta=energy_theta_np,
                        theta_rho=theta_rho_np)
    logger.info(f"Results saved to {save_folder}/results.npz")
    
    # Generate plots
    plot_u1u2_step(t_np, u1_np, u2_np, save_folder, basis=basis)                     # control time coefficients
    plot_theta(theta_np, save_folder)                                   # theta snapshots
    plot_mixnorm(t_np, mix_norm_np, save_folder)                        # mix-norm vs time (log-log)
    plot_mixnorm_ln(t_np, mix_norm_np, save_folder)                     # mix-norm vs time (semi-log)
    plot_properties(t_np, mass_theta, energy_theta, theta_rho, save_folder)  # mass, energy, and <θ,ρ> diagnostics
    logger.info(f"Plots saved in folder {save_folder}")
    record.update(completed=True, report_seconds=time.perf_counter() - report_started)
    (out / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)

def fit_fixed_window(times, norms, first):
    xs = np.asarray(times).reshape(-1)[first:]
    ys = np.asarray(norms).reshape(-1)[first:]
    row = dict(window=[float(xs[0]), float(xs[-1])], first_index=first,
               samples=len(xs), saved_norm_dtype=str(ys.dtype),
               method="scipy.stats.linregress(time, log(norm))",
               decay_rate=None, r_squared=None)
    if not np.isfinite(xs).all() or not np.isfinite(ys).all() or np.any(ys <= 0):
        row["status"] = "UNDEFINED_NONPOSITIVE_OR_NONFINITE_INPUT"
        return row
    try:
        fit = linregress(xs, np.log(ys))
    except ValueError as exc:
        row.update(status="UNDEFINED_REGRESSION", reason=str(exc))
        return row
    if not np.isfinite(fit.slope) or not np.isfinite(fit.rvalue):
        row["status"] = "UNDEFINED_REGRESSION"
        return row
    row.update(status="DEFINED", decay_rate=-float(fit.slope),
               r_squared=float(fit.rvalue ** 2), slope=float(fit.slope),
               intercept=float(fit.intercept))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=["C1", "C2"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(case=args.case, out=args.out)
