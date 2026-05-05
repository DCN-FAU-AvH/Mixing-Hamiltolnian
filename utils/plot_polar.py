import matplotlib
matplotlib.rcParams['agg.path.chunksize'] = 10000
import matplotlib.pyplot as plt
import numpy as np
import os
from utils.ODE_solver import compute_length
from utils.colormap import parula
from matplotlib import colors
from scipy.stats import linregress


def plot_interface_evolution_polar(X_traj, save_folder, R_max=0.5):
    """
    Plots the geometric evolution of the interface on a circular domain.
    X_traj: tensor of shape (T_steps, 2, N_pts).
    """
    T_steps = X_traj.shape[0]
    idxs = np.round(np.linspace(0, T_steps - 1, 6)).astype(int)

    for i in idxs:
        data = X_traj[i].cpu().numpy()

        plt.figure(figsize=(6, 6), dpi=150)
        plt.plot(data[0, :], data[1, :], color='red', linewidth=2)

        # Domain boundary circle (centered at origin)
        theta_circ = np.linspace(0, 2 * np.pi, 200)
        x_circ = R_max * np.cos(theta_circ)
        y_circ = R_max * np.sin(theta_circ)
        plt.plot(x_circ, y_circ, 'k-', linewidth=2)

        plt.xlim(-R_max * 1.05, R_max * 1.05)
        plt.ylim(-R_max * 1.05, R_max * 1.05)
        plt.axis('off')
        plt.gca().set_aspect('equal', adjustable='box')

        file_path = os.path.join(save_folder, f'interface_t{i}.png')
        plt.savefig(file_path, bbox_inches='tight', pad_inches=0)
        plt.close()


def plot_interface_length_polar(X_traj, time, save_folder):
    """
    Plots the geometric interface length with exponential fit.
    """
    time_np = time.cpu().numpy()
    lengths = compute_length(X_traj).cpu().numpy()

    plt.rcParams.update({'font.size': 14})

    # Normal scale
    plt.figure(figsize=(8, 6))
    plt.plot(time_np, lengths, color='blue', linewidth=2, label=r'$\mathcal{L}(t)$')
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\mathcal{L}(t)$')
    plt.legend()
    plt.savefig(os.path.join(save_folder, 'length_normal.png'), bbox_inches='tight')
    plt.close()

    # Log scale with exponential fit
    plt.figure(figsize=(8, 6))
    plt.plot(time_np, lengths, color='blue', linewidth=2, label=r'$\mathcal{L}(t)$')

    fit_mask = np.isfinite(time_np) & np.isfinite(lengths) & (lengths > 0)
    fit_start = time_np.shape[0] // 4
    fit_indices = np.where(fit_mask)[0]
    fit_indices = fit_indices[fit_indices >= fit_start]

    if fit_indices.size >= 2:
        t_fit = time_np[fit_indices]
        log_lengths_fit = np.log(lengths[fit_indices])
        slope, intercept = linregress(t_fit, log_lengths_fit)[:2]
        prefactor = np.exp(intercept)
        fitted_lengths = prefactor * np.exp(slope * time_np)
        plt.plot(
            time_np,
            fitted_lengths,
            'r--',
            linewidth=2,
            label=fr'${prefactor:.2f} \times e^{{{slope:.2f}\,t}}$'
        )
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\mathcal{L}(t)$')
    plt.yscale('log')
    plt.legend()
    plt.savefig(os.path.join(save_folder, 'length_log.png'), bbox_inches='tight')
    plt.close()


def plot_controls_polar(time_arr, u1, u2, save_folder):
    """Plots the optimized controls."""
    plt.figure(figsize=(8, 6))

    if hasattr(time_arr, 'cpu'):
        time_arr = time_arr.cpu().numpy()
    if hasattr(u1, 'cpu'):
        u1 = u1.cpu().numpy()
    if hasattr(u2, 'cpu'):
        u2 = u2.cpu().numpy()

    u1_plot = np.append(u1, u1[-1])
    u2_plot = np.append(u2, u2[-1])

    plt.plot(time_arr, u1_plot, color='red', label=r'$u_1(t)$')
    plt.plot(time_arr, u2_plot, color='blue', label=r'$u_2(t)$')
    plt.margins(x=0)
    plt.xlim(time_arr[0], time_arr[-1])
    plt.xlabel(r'$t$')
    plt.ylabel(r'$u_1(t) & u_2(t)$')
    plt.legend()
    plt.savefig(os.path.join(save_folder, 'controls_u1u2.png'), bbox_inches='tight')
    plt.close()


def plot_cost_convergence_polar(J_history, save_folder):
    plt.figure(figsize=(8, 6))
    plt.plot(J_history, color='green', linewidth=2, marker='o')
    plt.margins(x=0)
    plt.xlabel('Iteration')
    plt.ylabel(r'$J_h$')
    plt.savefig(os.path.join(save_folder, 'cost_convergence.png'), bbox_inches='tight')
    plt.close()


def plot_theta_polar(theta, R_grid, Phi_grid, save_folder):
    """
    Plots theta on the circular polar domain.
    theta: (T, Nr, Nphi) tensor
    R_grid, Phi_grid: (Nr, Nphi) tensors
    """
    T = theta.shape[0]
    idxs = np.round(np.linspace(0, T - 1, 6)).astype(int)

    theta_cpu = theta.detach().cpu().numpy()
    r = R_grid.detach().cpu().numpy()
    phi = Phi_grid.detach().cpu().numpy()

    if r.ndim == 2:
        r = r[:, 0]
    if phi.ndim == 2:
        phi = phi[0, :]

    r = r.flatten()
    phi = phi.flatten()

    vmin = np.nanmin(theta_cpu[0])
    vmax = np.nanmax(theta_cpu[0])
    norm = colors.Normalize(vmin=vmin, vmax=vmax)

    for i in idxs:
        fig = plt.figure(figsize=(8, 8), dpi=150)
        ax = fig.add_subplot(111, projection='polar')

        # Wrap azimuthally
        theta_wrap = np.concatenate((theta_cpu[i], theta_cpu[i][:, 0:1]), axis=1)
        phi_wrap = np.concatenate((phi, [phi[0] + 2 * np.pi]))

        # Add center point
        r_final = np.concatenate(([0.0], r))
        center_val = np.mean(theta_wrap[0, :])
        theta_center = np.full((1, theta_wrap.shape[1]), center_val)
        theta_final = np.concatenate((theta_center, theta_wrap), axis=0)

        Phi_mesh, R_mesh = np.meshgrid(phi_wrap, r_final)

        ax.pcolormesh(Phi_mesh, R_mesh, theta_final,
                      cmap=parula, shading='gouraud', norm=norm,
                      edgecolors='none', rasterized=True)

        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.grid(False)
        ax.spines['polar'].set_visible(False)

        plt.savefig(os.path.join(save_folder, f"theta_polar_{i}.png"),
                    bbox_inches='tight', pad_inches=0)
        plt.close(fig)


def plot_mixnorm_polar(t, mix_norm, save_folder):
    t = np.asarray(t).flatten()
    mix_norm = np.asarray(mix_norm).flatten()

    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))
    plt.plot(t, mix_norm, label=r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$',
             color='b', linewidth=2)

    idx = max(1, len(t) // 25)
    if len(t) > idx + 2:
        t_fit = t[idx:]
        log_mix = np.log(mix_norm[idx:] + 1e-30)
        slope, intercept = linregress(t_fit, log_mix)[:2]
        k = np.exp(intercept)
        b = slope
        ref_line = k * np.exp(b * t)
        plt.plot(t, ref_line, 'r--',
                 label=fr'${k:.2f} \times e^{{{b:.2f}\,t}}$', linewidth=2)

    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$')
    plt.yscale('log')
    plt.legend()
    plt.savefig(save_folder + '/mixnorm.png', bbox_inches='tight', format='png')
    plt.close()
