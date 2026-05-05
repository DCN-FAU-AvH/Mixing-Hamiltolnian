import matplotlib
matplotlib.rcParams['agg.path.chunksize'] = 10000
import matplotlib.pyplot as plt
import numpy as np
import os
from utils.ODE_solver import compute_length
from utils.colormap import parula
from matplotlib import colors
from scipy.stats import linregress
import matplotlib.ticker as mticker

def plot_interface_evolution(X_traj, save_folder):
    """Plots the geometric evolution of the interface at various time steps."""
    T_steps = X_traj.shape[0]
    idxs = np.round(np.linspace(0, T_steps - 1, 6)).astype(int)
    
    for i in idxs:
        data = X_traj[i].cpu().numpy()
        
        plt.figure(figsize=(6, 6), dpi=150)
        plt.plot(data[0, :], data[1, :], color='red', linewidth=2)
        plt.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], 'k-', linewidth=2)
        
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.axis('off')
        plt.gca().set_aspect('equal', adjustable='box')
        
        file_path = os.path.join(save_folder, f'interface_t{i}.png')
        plt.savefig(file_path, bbox_inches='tight', pad_inches=0)
        plt.close()

def plot_interface_length(X_traj, time, save_folder):
    """Plots the geometric interface length computed from segment distances."""
    time_np = time.cpu().numpy()
    lengths = compute_length(X_traj).cpu().numpy()

    plt.rcParams.update({'font.size': 14})

    plt.figure(figsize=(8, 6))
    plt.plot(time_np, lengths, color='blue', linewidth=2, label=r'$\mathcal{L}(t)$')
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\mathcal{L}(t)$')
    # plt.title('Growth of Interface Length')
    plt.legend()
    plt.savefig(os.path.join(save_folder, 'length_normal.png'), bbox_inches='tight')
    plt.close()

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
    # plt.title('Growth of Interface Length')
    plt.legend()
    plt.savefig(os.path.join(save_folder, 'length_log.png'), bbox_inches='tight')
    plt.close()

def plot_controls(time_arr, u1, u2, save_folder):
    """Plots the optimized controls."""
    plt.figure(figsize=(8, 6))
    
    # Convert to numpy if they are tensors
    if hasattr(time_arr, 'cpu'): time_arr = time_arr.cpu().numpy()
    if hasattr(u1, 'cpu'): u1 = u1.cpu().numpy()
    if hasattr(u2, 'cpu'): u2 = u2.cpu().numpy()
    
    # Append the last control value so the arrays match the length of time_arr
    # This extends the drawn lines perfectly to t=1.0
    u1_plot = np.append(u1, u1[-1])
    u2_plot = np.append(u2, u2[-1])
    
    plt.plot(time_arr, u1_plot, color='red', label=r'$u_1(t)$')
    plt.plot(time_arr, u2_plot, color='blue', label=r'$u_2(t)$')
    
    plt.margins(x=0)
    
    # Explicitly enforce the x-axis limits to go from 0 to the maximum time
    plt.xlim(time_arr[0], time_arr[-1])
    
    plt.xlabel(r'$t$')
    plt.ylabel(r'$u_1(t) & u_2(t)$')
    plt.legend()
    plt.savefig(os.path.join(save_folder, 'controls_u1u2.png'), bbox_inches='tight')
    plt.close()
    
def plot_cost_convergence(J_history, save_folder):
    plt.figure(figsize=(8, 6))
    plt.plot(J_history, color='green', linewidth=2, marker='o')
    plt.margins(x=0)
    plt.xlabel('Iteration')
    plt.ylabel(r'$J_h$')
    plt.savefig(os.path.join(save_folder, 'cost_convergence.png'), bbox_inches='tight')
    plt.close()

def plot_theta(theta, save_folder):
    """
    Plots the Eulerian scalar field (theta).
    theta: shape (M_t+1, H, W)
    """
    # Normalization from the first frame to keep colors consistent
    vmin, vmax = np.nanmin(theta[0]), np.nanmax(theta[0])
    norm = colors.Normalize(vmin=vmin, vmax=vmax)

    idxs = np.round(np.linspace(0, theta.shape[0]-1, 6)).astype(int)

    for i in idxs:
        fig = plt.figure(figsize=(8, 8), dpi=200)
        plt.imshow(theta[i], extent=(0, 1, 0, 1), origin='lower',
                   cmap=parula, interpolation='bicubic', norm=norm)
        plt.axis('off')
        
        file_path = os.path.join(save_folder, f"theta_{i}.png")
        fig.savefig(file_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

def plot_mixnorm(t, mix_norm, save_folder):
    t = np.asarray(t).flatten()
    mix_norm = np.asarray(mix_norm).flatten()

    # Proceed with plotting
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))

    # Plot the actual data
    plt.plot(t, mix_norm, label=r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$', color='b', linewidth=2)

    # Estimate decay parameters
    idx = 40
    t_fit = t[idx:]  
    log_mix_norm = np.log(mix_norm[idx:])
    slope, intercept = linregress(t_fit, log_mix_norm)[:2]
    k = np.exp(intercept)  
    b = slope  

    # Create reference line
    ref_line_full = k * np.exp(b * t)
    plt.plot(t, ref_line_full, 'r--', label=fr'${k:.2f} \times e^{{{b:.2f}\,t}}$', linewidth=2)

    # Set axis labels and scales
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$')
    plt.yscale('log')
    plt.legend()

    # Save the figure
    # plt.savefig(save_folder + '/mixnorm.eps', bbox_inches='tight', format='eps')
    plt.savefig(save_folder + '/mixnorm.png', bbox_inches='tight', format='png')
    plt.close()
