import matplotlib.pyplot as plt
from utils.colormap import parula
import matplotlib.ticker as mticker
import os
import numpy as np
from scipy.stats import linregress
from matplotlib import colors

def plot_u1_step(t, u1, save_folder):
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))
    if len(t) == len(u1) + 1:
        t_plot = []
        u_plot = []
        for i in range(len(u1)):
            t_plot.append(t[i])
            t_plot.append(t[i+1])
            u_plot.append(u1[i])
            u_plot.append(u1[i])
        plt.plot(t_plot, u_plot, color='r', linewidth=2)
    else:
        plt.plot(t, u1, color='r')
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$v$')
    
    # Format y-axis to one decimal place
    ax = plt.gca()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    
    plt.savefig(save_folder + '/v.eps', bbox_inches='tight', format='eps')
    plt.close()

def plot_u1u2_step(t, u1, u2, save_folder):
    """Plots two control signals u1 and u2."""
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))
    
    if len(t) == len(u1) + 1:
        t_plot = []
        u1_plot = []
        u2_plot = []
        for i in range(len(u1)):
            t_plot.extend([t[i], t[i+1]])
            u1_plot.extend([u1[i], u1[i]])
            u2_plot.extend([u2[i], u2[i]])
        plt.plot(t_plot, u1_plot, color='r', linewidth=2, label=r'$v_1(t)$')
        plt.plot(t_plot, u2_plot, color='b', linewidth=2, label=r'$v_2(t)$')
    else:
        plt.plot(t, u1, color='r', linewidth=2, label=r'$v_1(t)$')
        plt.plot(t, u2, color='b', linewidth=2, label=r'$v_2(t)$')
        
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$v_1(t)&v_2(t)$')
    plt.legend()
    
    # Format y-axis to one decimal place
    ax = plt.gca()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    
    plt.savefig(save_folder + '/v1v2.eps', bbox_inches='tight', format='eps')
    # plt.show() # Uncomment if you want to display immediately in a notebook environment
    plt.close()

def plot_theta(theta, save_folder, R_grid=None, Phi_grid=None):
    vmin = np.nanmin(theta[0])
    vmax = np.nanmax(theta[0])
    norm = colors.Normalize(vmin=-1.0, vmax=1.0) 

    idxs = np.round(np.linspace(0, theta.shape[0]-1, 6)).astype(int)

    for i in idxs:
        fig = plt.figure(figsize=(6, 6), dpi=300)
        
        if R_grid is not None and Phi_grid is not None:
            ax = fig.add_subplot(111, projection='polar')
            
            theta_wrap = np.concatenate((theta[i], theta[i][:, 0:1]), axis=1)
            R_wrap = np.concatenate((R_grid, R_grid[:, 0:1]), axis=1)
            Phi_wrap = np.concatenate((Phi_grid, Phi_grid[:, 0:1] + 2*np.pi), axis=1)
            
            center_val = np.mean(theta_wrap[0, :])
            theta_center = np.full((1, theta_wrap.shape[1]), center_val)
            R_center = np.zeros((1, R_wrap.shape[1]))
            Phi_center = Phi_wrap[0:1, :]
            
            theta_final = np.concatenate((theta_center, theta_wrap), axis=0)
            R_final = np.concatenate((R_center, R_wrap), axis=0)
            Phi_final = np.concatenate((Phi_center, Phi_wrap), axis=0)
            
            mesh = ax.pcolormesh(Phi_final, R_final, theta_final, 
                                 cmap=parula, shading='gouraud', norm=norm, 
                                 edgecolors='face', linewidth=0.01, antialiased=True, rasterized=True)
            ax.set_yticklabels([])
            ax.set_xticklabels([])
            ax.grid(False)
            ax.spines['polar'].set_visible(False)
        else:
            img = theta[i].copy()
            plt.imshow(img, origin='lower', cmap=parula, interpolation='bicubic', norm=norm)
            plt.axis('off')
            
        fig.savefig(os.path.join(save_folder, f"theta_{i}.png"), bbox_inches='tight', pad_inches=0)
        plt.close(fig)

def plot_mixnorm_ln(t, mix_norm, save_folder):
    t = np.asarray(t).flatten()
    mix_norm = np.asarray(mix_norm).flatten()
    mask = mix_norm > 1e-16
    t_plot = t[mask]
    mix_norm_plot = mix_norm[mask]
    
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))
    plt.plot(t_plot, mix_norm_plot, label=r'$\Vert \theta_h\Vert_{\dot{H}^{-1}(\Omega)}$', color='b', linewidth=2)
    
    if len(t_plot) > 10:
        idx_start = int(len(t_plot) * 0.2)
        t_fit = t_plot[idx_start:]
        log_mix_norm = np.log(mix_norm_plot[idx_start:])
        slope, intercept = linregress(t_fit, log_mix_norm)[:2]
        k = np.exp(intercept)
        b = slope
        ref_line = k * np.exp(b * t_plot)
        label_str = r'${:.2f} \times e^{{{:.2f}\,t}}$'.format(k, b)
        plt.plot(t_plot, ref_line, 'r--', label=label_str, linewidth=2)
    
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\Vert \theta_h\Vert_{\dot{H}^{-1}(\Omega)}$')
    plt.yscale('log')
    plt.legend()
    plt.savefig(save_folder + '/ln_mixnorm.eps', bbox_inches='tight', format='eps')
    plt.close()

def plot_mixnorm(t, mix_norm, save_folder):
    t = np.asarray(t).flatten()
    mix_norm = np.asarray(mix_norm).flatten()

    # Proceed with plotting
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))

    # Plot the actual data
    plt.plot(t, mix_norm, label=r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$', color='b', linewidth=2)

    # Estimate decay parameters
    idx = 500
    t_fit = t[idx:]  # Skip the first 10 points for fitting
    t_log = np.log(t_fit)
    log_mix_norm = np.log(mix_norm[idx:])
    slope, intercept = linregress(t_log, log_mix_norm)[:2]
    k = np.exp(intercept)  # This is the intercept in the log-log scale
    b = slope  # This is the slope in the log-log scale

    # Create reference line
    ref_line_full = k * np.power(t, b)
    plt.plot(t, ref_line_full, 'r--', label=fr'${k:.2f} \times t^{{{b:.2f}}}$', linewidth=2)

    # Set axis labels and scales
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$')
    plt.xscale('log')
    plt.yscale('log')

    ax = plt.gca()
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10)*0.1))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    
    plt.legend()

    # Save the figure
    plt.savefig(save_folder + '/mixnorm.eps', bbox_inches='tight', format='eps')
    plt.close()

def plot_properties(t, mass_theta, energy_theta, theta_rho, save_folder):
    t = np.asarray(t).flatten()
    if hasattr(mass_theta, 'cpu'): mass_theta = mass_theta.cpu().numpy()
    if hasattr(energy_theta, 'cpu'): energy_theta = energy_theta.cpu().numpy()
    if hasattr(theta_rho, 'cpu'): theta_rho = theta_rho.cpu().numpy()
    
    mass_theta = np.abs(mass_theta).flatten()
    delta_E = np.abs(energy_theta - energy_theta[0]).flatten()
    delta_theta_rho = np.abs(theta_rho - theta_rho[-1]).flatten()
    
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # mask_m = mass_theta > 1e-16
    # if np.any(mask_m):
    #     ax.plot(t[mask_m], mass_theta[mask_m], label=r'$\vert M_h(\theta_h(t)) \vert$', color='blue', linewidth=2, linestyle='--')
    
    # mask_e = delta_E > 1e-16
    # if np.any(mask_e):
    #     ax.plot(t[mask_e], delta_E[mask_e], label=r'$\vert E_h(\theta_h(t)) - E_h(\theta_h(0)) \vert$', color='black', linewidth=2, linestyle='--')
    
    # mask_tr = delta_theta_rho > 1e-16
    # if np.any(mask_tr):
    #     ax.plot(t[mask_tr], delta_theta_rho[mask_tr], label=r'$\vert \langle \theta_h(t), \rho_h(t)\rangle_{X_h} - \langle \theta_h(T), \rho_h(T)\rangle_{X_h} \vert$', color='red', linewidth=2, linestyle='--')
    
    ax.plot(t, mass_theta, label=r'$\vert M_h(\theta_h(t)) \vert$', color='blue', linewidth=2, linestyle='--')
    ax.plot(t, delta_E, label=r'$\vert E_h(\theta_h(t)) - E_h(\theta_h(0)) \vert$', color='black', linewidth=2, linestyle='--')
    ax.plot(t, delta_theta_rho, label=r'$\vert \langle \theta_h(t), \rho_h(t)\rangle_{X_h} - \langle \theta_h(T), \rho_h(T)\rangle_{X_h} \vert$', color='red', linewidth=2, linestyle='--')

    plt.xlabel(r'$t$')
    plt.yscale('log') 
    plt.ylim(0, 1e-3)
    plt.margins(x=0)
    plt.legend()
    plt.savefig(save_folder + '/properties.eps', bbox_inches='tight', format='eps')
    plt.close()
