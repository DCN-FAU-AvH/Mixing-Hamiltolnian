import torch
import numpy as np

def initialize_polar(R_max, Nr, Nphi, T, M_t, M_v, device, u_init):
    dr = R_max / Nr
    r_faces = torch.linspace(0, R_max, Nr + 1, device=device, dtype=torch.float64)
    r_centers = (r_faces[:-1] + r_faces[1:]) / 2.0

    dphi = 2 * np.pi / Nphi
    phi_faces = torch.linspace(0, 2 * np.pi, Nphi + 1, device=device, dtype=torch.float64)
    phi_centers = (phi_faces[:-1] + phi_faces[1:]) / 2.0

    R, Phi = torch.meshgrid(r_centers, phi_centers, indexing='ij')
    Area = R * dr * dphi  # area elements on GPU

    grid = {
        'Nr': Nr, 'Nphi': Nphi,
        'dr': float(dr), 'dphi': float(dphi),            # store as Python floats for convenience
        'r_faces': r_faces, 'r_centers': r_centers,
        'R': R, 'Phi': Phi, 'Area': Area
    }
    time_steps = torch.linspace(0, T, M_t + 1, device=device, dtype=torch.float64)
    # Initialize two control vectors u1, u2 on the device
    if u_init == 'init1':
        # Constant initialization for u1, u2
        u1 = torch.ones(M_v, device=device, dtype=torch.float64)
        u2 = torch.ones(M_v, device=device, dtype=torch.float64)
        return grid, time_steps, u1, u2
    elif u_init == 'init2':
        u1 = torch.zeros(M_v, device=device, dtype=torch.float64)
        u2 = torch.zeros(M_v, device=device, dtype=torch.float64)
        # Oscillatory initialization for u1, u2
        for i in range(M_v):    
            u1[i] = torch.cos(np.pi * time_steps[i] / 2)
            u2[i] = torch.sin(np.pi * time_steps[i] / 2)
    return grid, time_steps, u1, u2

def b1doswell_polar(grid):
    r = grid['R']  # torch tensor (radius at cell centers) on GPU
    vbar = 2.59807
    # Define angular velocity profile g(r)
    g = torch.zeros_like(r)
    mask = r > 1e-6
    r_safe = r[mask]
    sech_sq = 1.0 / (torch.cosh(r_safe) ** 2)
    g[mask] = (vbar / r_safe) * sech_sq * torch.tanh(r_safe)
    g[~mask] = vbar  # limit as r->0
    # Convert angular velocity to flow field (v_phi = r * g)
    vphi = r * g
    # No radial flow for this basis (vr_faces = 0 on all faces)
    vr_faces = torch.zeros(grid['Nr'] + 1, grid['Nphi'], device=r.device, dtype=torch.float64)
    vphi_faces = vphi.clone()  # v_phi at cell centers (interpolate to faces implicitly by clone)
    return vr_faces, vphi_faces

def b_5circles_polar(grid, R_max=0.5):
    """
    Basis 2: 5 Doswell Circles (four around one center).
    Combines multiple vortex profiles.
    """
    device = grid['R'].device; dtype = grid['R'].dtype
    # Geometric parameters for circle placement
    sqrt2 = np.sqrt(2.0)
    r1 = R_max / (sqrt2 + 1.0)
    r0 = R_max - 2.0 * r1
    dist = r0 + r1
    # Define centers of five circles (one in center + four around)
    centers = [
        (0.0, 0.0, r0),           # Center
        ( dist,  0.0, r1),        # East
        ( 0.0,  dist, r1),        # North
        (-dist,  0.0, r1),        # West
        ( 0.0, -dist, r1)         # South
    ]
    # Coordinates on radial faces and cell centers (for interpolation)
    r_f = grid['r_faces']              # (Nr+1,)
    phi_c = grid['Phi'][0, :]         # 1D array of azimuth angles
    R_rf, Phi_rf = torch.meshgrid(r_f, phi_c, indexing='ij')   # coords at radial faces
    X_rf = R_rf * torch.cos(Phi_rf); Y_rf = R_rf * torch.sin(Phi_rf)
    X_rc = grid['R'] * torch.cos(grid['Phi'])
    Y_rc = grid['R'] * torch.sin(grid['Phi'])
    # Define a function for a Doswell vortex centered at (cx, cy) with radius
    def get_doswell_vortex(x, y, cx, cy, radius):
        dx = x - cx; dy = y - cy
        r_loc = torch.sqrt(dx**2 + dy**2)
        vbar = 2.59807
        # Base Doswell angular velocity profile
        g = torch.zeros_like(r_loc)
        mask_nonzero = r_loc > 1e-6
        r_safe = r_loc[mask_nonzero]
        sech_sq = 1.0 / (torch.cosh(r_safe) ** 2)
        g[mask_nonzero] = (vbar / r_safe) * sech_sq * torch.tanh(r_safe)
        g[~mask_nonzero] = vbar
        # Smooth cutoff window for radius
        cutoff = torch.zeros_like(r_loc)
        mask_in = r_loc < radius
        d = r_loc[mask_in] / radius
        cutoff[mask_in] = (1.0 - d**2) ** 3  # C^2 continuous cutoff
        # Combine base profile and cutoff to get velocity components
        u = torch.zeros_like(x); v = torch.zeros_like(y)
        # In polar coords, v_theta = r * g * cutoff;
        # Convert to Cartesian (u = -y/r * v_theta, v = x/r * v_theta)
        u[mask_in] = -dy[mask_in] * g[mask_in] * cutoff[mask_in]
        v[mask_in] =  dx[mask_in] * g[mask_in] * cutoff[mask_in]
        return u, v

    # Initialize velocity fields on faces (radial) and centers (cell-centered)
    u_rf = torch.zeros_like(X_rf); v_rf = torch.zeros_like(Y_rf)
    u_rc = torch.zeros_like(X_rc); v_rc = torch.zeros_like(Y_rc)
    dirs = [1.0, 1.0, 1.0, 1.0, 1.0]  # direction multipliers for each vortex
    # Sum contributions from each circle
    for idx, (cx, cy, rad) in enumerate(centers):
        d = dirs[idx]
        du, dv = get_doswell_vortex(X_rf, Y_rf, cx, cy, rad)  # contribution on radial faces
        u_rf += d * du; v_rf += d * dv
        du, dv = get_doswell_vortex(X_rc, Y_rc, cx, cy, rad)  # contribution on cell centers
        u_rc += d * du; v_rc += d * dv
    # Convert (u,v) in Cartesian to (v_r, v_phi) in polar for output
    vr_faces = u_rf * torch.cos(Phi_rf) + v_rf * torch.sin(Phi_rf)
    vphi_faces = -u_rc * torch.sin(grid['Phi']) + v_rc * torch.cos(grid['Phi'])
    # Enforce no radial flow at center and boundary
    vr_faces[0, :] = 0.0
    vr_faces[-1, :] = 0.0
    return vr_faces, vphi_faces
