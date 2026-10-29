import matplotlib.pyplot as plt
from utils.colormap import parula
import matplotlib.ticker as mticker
import os
import numpy as np
from scipy.stats import linregress
from matplotlib import colors

def plot_u1u2(t, u1, u2, save_folder):
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))
    plt.plot(t, u1, color='r')
    plt.plot(t, u2, color='b')
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$v_1 & v_2$')
    plt.legend([r'$v_1$', r'$v_2$'])
    plt.savefig(save_folder + '/v1v2.eps', bbox_inches='tight', format='eps')

def plot_u1u2_step(t, u1, u2, save_folder, basis=None):
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))

    # Accept numpy / torch / list inputs
    t = np.asarray(t).reshape(-1)
    u1 = np.asarray(u1).reshape(-1)
    u2 = np.asarray(u2).reshape(-1)

    n = u1.shape[0]  # expects len(t) == n+1

    # Decide what to plot
    plot_u1 = (basis is None) or (basis == "b1")
    plot_u2 = (basis is None) or (basis == "b2")

    # Horizontal segments
    for i in range(n):
        if plot_u1:
            plt.plot([t[i], t[i+1]], [u1[i], u1[i]], color='r',
                     label=(r'$v_1$' if i == 0 else '__nolabel__'))
        if plot_u2:
            plt.plot([t[i], t[i+1]], [u2[i], u2[i]], color='b',
                     label=(r'$v_2$' if i == 0 else '__nolabel__'))

    # Vertical connectors
    for i in range(n - 1):
        if plot_u1:
            plt.plot([t[i+1], t[i+1]], [u1[i], u1[i+1]], color='r', label='__nolabel__')
        if plot_u2:
            plt.plot([t[i+1], t[i+1]], [u2[i], u2[i+1]], color='b', label='__nolabel__')

    plt.margins(x=0)
    plt.xlabel(r'$t$')

    # Labels, legend, and filename consistent with what’s plotted
    if plot_u1 and plot_u2:
        plt.ylabel(r'$v_1 \ \& \ v_2$')
        filename = 'v1v2.eps'
    elif plot_u1:
        plt.ylabel(r'$v_1$')
        filename = 'v1.eps'
    else:
        plt.ylabel(r'$v_2$')
        filename = 'v2.eps'

    plt.legend()
    plt.savefig(f"{save_folder}/{filename}", bbox_inches='tight', format='eps')
    plt.close()

def plot_u1u2_step_trig(t, u1, u2, save_folder):
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))
    for i in range(t.shape[0]-1):
        plt.plot([t[i], t[i+1]], [u1[i], u1[i]], color='r')
        plt.plot([t[i], t[i+1]], [u2[i], u2[i]], color='b')

    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$u_1 & u_2$')
    plt.legend([r'$u_1$', r'$u_2$'])
    plt.savefig(save_folder + '/u1u2.eps', bbox_inches='tight', format='eps')

def plot_J(J_save, iter, save_folder):
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))
    plt.plot(iter, J_save, label=r'$J$', color='b')
    plt.xlabel('Iterations')
    plt.ylabel(r'$J$')
    plt.legend()
    plt.savefig(save_folder + '/J.eps', bbox_inches='tight', format='eps')

def plot_theta_T(theta_T, save_folder):
    plt.figure(figsize=(6, 6), dpi=300)
    plt.imshow(theta_T, extent=(0,1,0,1), origin='lower', cmap=parula, interpolation='bicubic')
    plt.colorbar(fraction=0.05, pad=0.1, aspect=20) 
    plt.savefig(save_folder + '/theta_T.eps', bbox_inches='tight', pad_inches=0)

def plot_mixnorm_ln(t, mix_norm, save_folder):
    t = np.asarray(t).flatten()
    mix_norm = np.asarray(mix_norm).flatten()

    # Proceed with plotting
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))

    # Plot the actual data
    plt.plot(t, mix_norm, label=r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$', color='b', linewidth=2)

    # Estimate decay parameters
    idx = t.shape[0] // 2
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
    idx = t.shape[0] // 2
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

def plot_theta(theta, save_folder):
    # normalization from the *first* frame
    vmin = np.nanmin(theta[0])
    vmax = np.nanmax(theta[0])
    norm = colors.Normalize(vmin=vmin, vmax=vmax)  # consistent scaling

    # choose 6 snapshots, including first and last
    idxs = np.round(np.linspace(0, theta.shape[0]-1, 6)).astype(int)

    for i in idxs:
        fig = plt.figure(figsize=(6, 6), dpi=300)
        plt.imshow(theta[i], extent=(0,1,0,1), origin='lower',
                   cmap=parula, interpolation='bicubic', norm=norm)
        plt.axis('off')
        fig.savefig(os.path.join(save_folder, f"theta_{i}.png"),
                    bbox_inches='tight', pad_inches=0)
        plt.close(fig)

def plot_rho(rho, save_folder):
    # normalization from the *first* frame
    vmin = np.nanmin(rho[0])
    vmax = np.nanmax(rho[0])
    norm = colors.Normalize(vmin=vmin, vmax=vmax)  # consistent scaling

    # choose 6 snapshots, including first and last
    idxs = np.round(np.linspace(0, rho.shape[0]-1, 6)).astype(int)

    for i in idxs:
        fig = plt.figure(figsize=(6, 6), dpi=300)
        plt.imshow(rho[i], extent=(0,1,0,1), origin='lower',
                   cmap=parula, interpolation='bicubic', norm=norm)
        plt.axis('off')
        fig.savefig(os.path.join(save_folder, f"rho_{i}.eps"),
                    bbox_inches='tight', pad_inches=0, format='eps')
        plt.close(fig)

def plot_mass(t, mass_theta, save_folder):
    t = np.asarray(t).flatten()
    mass_theta = mass_theta.cpu().numpy().flatten()

    # Proceed with plotting
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))

    # Plot the actual data
    plt.plot(t, mass_theta, label=r'$M_h(t)$', color='b', linewidth=2)
    plt.axhline(0, color='r', linestyle='--', linewidth=2)

    # find the maximum scientific notation for y-axis
    max_mass = np.max(np.abs(mass_theta))
    if max_mass == 0:
        exponent = 0
    else:
        exponent = int(np.floor(np.log10(max_mass)))

    # Set axis labels and scales
    plt.ylim([-10**(exponent+1), 10**(exponent+1)])
    plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    # plt.yscale('log')
    plt.margins(x=0)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$M_h(t)$')
    plt.legend()
    plt.savefig(save_folder + '/mass.eps', bbox_inches='tight', format='eps')
    plt.close()

def plot_energy(t, energy_theta, save_folder):
    t = np.asarray(t).flatten()
    energy_theta = energy_theta.cpu().numpy().flatten()
    delta_E = energy_theta - energy_theta[0]

    # Proceed with plotting
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))

    # Plot the actual data
    plt.plot(t, delta_E, label=r'$E_h(t)-E_h(0)$', color='b', linewidth=2)
    plt.axhline(0, color='r', linestyle='--', linewidth=2)

    max_delta_E = np.max(np.abs(delta_E))
    if max_delta_E == 0:
        exponent = 0
    else:
        exponent = int(np.floor(np.log10(max_delta_E)))
    
    plt.ylim([-10**(exponent+1), 10**(exponent+1)])
    plt.margins(x=0)
    plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    plt.xlabel(r'$t$')
    plt.ylabel(r'$E_h(t)-E_h(0)$')
    plt.legend()
    plt.savefig(save_folder + '/energy.eps', bbox_inches='tight', format='eps')
    plt.close()

def plot_theta_rho(t, theta_rho, save_folder):
    t = np.asarray(t).flatten()
    theta_rho = theta_rho.cpu().numpy().flatten()
    delta_theta_rho = theta_rho - theta_rho[-1]

    # Proceed with plotting
    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(8, 6))

    # Plot the actual data
    plt.plot(t, delta_theta_rho, label=r'$\int_{\Omega} \theta_h(t) \rho_h(t) \, dx - \int_{\Omega} \theta_h(T) \rho_h(T) \, dx$', color='b', linewidth=2)
    plt.axhline(delta_theta_rho[-1], color='r', linestyle='--', linewidth=2)

    max_theta_rho = np.max(np.abs(delta_theta_rho))
    if max_theta_rho == 0:
        exponent = 0
    else:
        exponent = int(np.floor(np.log10(max_theta_rho)))
    # Set axis labels and scales
    # plt.ylim([theta_rho[0]*0.99, theta_rho[0]*1.01])
    plt.ylim([-10**(exponent+1), 10**(exponent+1)])
    plt.margins(x=0)
    plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    plt.xlabel(r'$t$')
    plt.ylabel(r'$\vert \langle \theta_h(t), \rho_h(t)\rangle_{X_h} - \langle \theta_h(T), \rho_h(T)\rangle_{X_h} \vert$')
    plt.legend()
    plt.savefig(save_folder + '/theta_rho.eps', bbox_inches='tight', format='eps')
    plt.close()

def plot_properties(t, mass_theta, energy_theta, theta_rho, save_folder):
    t = np.asarray(t).flatten()
    mass_theta = mass_theta.abs().cpu().numpy().flatten()
    delta_E = (energy_theta - energy_theta[0]).abs().cpu().numpy().flatten()
    delta_theta_rho = (theta_rho - theta_rho[-1]).abs().cpu().numpy().flatten()

    # Proceed with plotting
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(t, mass_theta, label=r'$\vert M_h(\theta_h(t)) \vert$', color='blue', linewidth=2, linestyle='--')
    ax.plot(t, delta_E, label=r'$\vert E_h(\theta_h(t))-E_h(\theta_h(0)) \vert$', color='black', linewidth=2, linestyle='--')
    ax.plot(t, delta_theta_rho, label=r'$\vert \langle \theta_h(t), \rho_h(t)\rangle_{X_h} - \langle \theta_h(T), \rho_h(T)\rangle_{X_h} \vert$', color='red', linewidth=2, linestyle='--')

    # Set axis labels and scales
    ax.set_yscale('log')
    ax.set_ylim([0, 1e-3])
    ax.margins(x=0)
    ax.set_xlabel(r'$t$')
    ax.legend()

    fig.savefig(save_folder + '/properties.eps', bbox_inches='tight', format='eps')
    plt.close(fig)

