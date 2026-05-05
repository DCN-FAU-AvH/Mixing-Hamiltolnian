import torch
from utils.tools import get_b1_b2, project_to_L2_ball_pair
from utils.ODE_solver import State_ODE, Adjoint_ODE, compute_length


def compute_cost(X_traj, u1, u2, gamma1, gamma2, dt):
    """
    Discrete cost with L^2(Omega) penalty on the stream function:
    J = -Length(X(T)) + (dt/2) * sum_k gamma_k * sum_n u_{k,n}^2
    where gamma_k = lam * ||h_k||^2_{L^2(Omega)}.
    """
    terminal_length_term = compute_length(X_traj[-1])
    reg_term = 0.5 * dt * (gamma1 * torch.sum(u1**2) + gamma2 * torch.sum(u2**2))
    return -terminal_length_term + reg_term


def get_gradient(X_traj, pX_traj, u1, u2, gamma1, gamma2, dt):
    """
    Assembles the discrete gradient of J w.r.t. u_k:
      dJ/du_{k,n} = gamma_k * u_{k,n} * dt + dt * sum_j p_mid . v_k(X_mid)
    where gamma_k = lam * ||h_k||^2_{L^2(Omega)}.
    """
    M = u1.shape[0]
    grad_u1 = torch.zeros_like(u1)
    grad_u2 = torch.zeros_like(u2)

    for n in range(M):
        X_mid = 0.5 * (X_traj[n] + X_traj[n+1])
        pX_mid = 0.5 * (pX_traj[n] + pX_traj[n+1])

        b1, b2 = get_b1_b2(X_mid)

        term1 = pX_mid[0] * b1[0] + pX_mid[1] * b1[1]
        term2 = pX_mid[0] * b2[0] + pX_mid[1] * b2[1]

        # Exact discrete gradient scales with the dt step
        grad_u1[n] = gamma1 * u1[n] * dt + torch.sum(term1) * dt
        grad_u2[n] = gamma2 * u2[n] * dt + torch.sum(term2) * dt

    # --- CRITICAL FIX: GRADIENT CLIPPING ---
    # Chaotic advection causes exponentially growing adjoints (Lyapunov ~ 10^17).
    # We MUST clip the gradient vector to a max norm of 1.0 to prevent impossible
    # expected decreases in the Armijo line search.
    max_g = torch.max(torch.abs(torch.stack((grad_u1, grad_u2))))
    if max_g > 1.0:
        grad_u1 = grad_u1 / max_g
        grad_u2 = grad_u2 / max_g

    return grad_u1, grad_u2

@torch.no_grad()
def FONCs_Lagrangian(
    XY_init, time, u1, u2, gamma1, gamma2,
    iter_count, d_old, device, DJ_d_old_norm, J_base,
    grad_u1_prev, grad_u2_prev, epsilon=1e-8, R_u=float('inf')
):
    dt = (time[1] - time[0]).item()

    if iter_count == 1:
        # Initial Forward & Backward Passes
        X_traj = State_ODE(XY_init, time, u1, u2, device).solve()
        pX_traj = Adjoint_ODE(X_traj, time, u1, u2, device, epsilon).solve()

        # Initial Gradients
        grad_u1, grad_u2 = get_gradient(X_traj, pX_traj, u1, u2, gamma1, gamma2, dt)

        # Initial Cost
        J_base = compute_cost(X_traj, u1, u2, gamma1, gamma2, dt)
        print(f"Initial Cost J: {float(J_base):.4e}")

        # Initial Descent Direction (Negative Gradient)
        d_old = torch.stack((-grad_u1, -grad_u2), dim=1)

        # Prevent initial search direction from being excessively huge
        max_d = torch.max(torch.abs(d_old))
        if max_d > 0.5: d_old = 0.5 * (d_old / max_d)

        g_curr = torch.stack((grad_u1, grad_u2), dim=1).reshape(-1)
        DJ_d_old_norm = torch.dot(g_curr, g_curr)

    g1_curr = grad_u1 if 'grad_u1' in locals() else grad_u1_prev
    g2_curr = grad_u2 if 'grad_u2' in locals() else grad_u2_prev
    DJ_d_norm = g1_curr.square().sum() + g2_curr.square().sum()

    eta = 1.0
    gamma_eta = 0.5
    # Relaxed Armijo constant for highly non-convex chaotic landscapes
    c1 = 1e-5

    # Slope validation
    DJ_dn_t = (g1_curr * d_old[:, 0]).sum() + (g2_curr * d_old[:, 1]).sum()
    DJ_dn = float(DJ_dn_t.item())
    if DJ_dn >= 0.0:
        d_old = torch.stack((-g1_curr, -g2_curr), dim=1)
        max_d = torch.max(torch.abs(d_old))
        if max_d > 0.5: d_old = 0.5 * (d_old / max_d)
        DJ_dn = float(((g1_curr * d_old[:, 0]).sum() + (g2_curr * d_old[:, 1]).sum()).item())

    J_out = None

    # Armijo Line Search
    while True:
        u1_try = u1 + eta * d_old[:, 0]
        u2_try = u2 + eta * d_old[:, 1]

        # Forward pass on trial controls
        X_try = State_ODE(XY_init, time, u1_try, u2_try, device).solve()
        J_try = compute_cost(X_try, u1_try, u2_try, gamma1, gamma2, dt)

        # Armijo Condition (Now expecting a reasonable strict decrease)
        if J_try <= J_base + c1 * eta * DJ_dn:
            print(f"Accepted step eta: {eta:.4e} | J_try: {float(J_try):.4e}")
            u1, u2 = u1_try, u2_try

            # Projected-gradient step: orthogonal projection onto
            # {u : ||u||_{L^2(0,T;R^2)} <= R_u}. No-op when inactive.
            u1_proj, u2_proj = project_to_L2_ball_pair(u1, u2, R_u, dt)
            if u1_proj is not u1:
                u1, u2 = u1_proj, u2_proj
                X_try = State_ODE(XY_init, time, u1, u2, device).solve()
                J_try = compute_cost(X_try, u1, u2, gamma1, gamma2, dt)

            # Recompute Adjoints and New Gradients for accepted step
            pX_try = Adjoint_ODE(X_try, time, u1, u2, device, epsilon).solve()
            g1_new, g2_new = get_gradient(X_try, pX_try, u1, u2, gamma1, gamma2, dt)

            # Polak-Ribiere Conjugate Gradient Update
            g_prev = torch.stack((g1_curr, g2_curr), dim=1).reshape(-1)
            g_new = torch.stack((g1_new, g2_new), dim=1).reshape(-1)
            DJ_d_norm = torch.dot(g_new, g_new)

            y_vec = g_new - g_prev
            num = torch.dot(g_new, y_vec)
            den = torch.dot(g_prev, g_prev) + 1e-30
            beta_pr = torch.clamp(num / den, min=0.0)

            d = torch.stack((-g1_new + beta_pr * d_old[:, 0],
                             -g2_new + beta_pr * d_old[:, 1]), dim=1)

            max_d_new = torch.max(torch.abs(d))
            if max_d_new > 0.5: d = 0.5 * (d / max_d_new)

            grad_u1, grad_u2 = g1_new, g2_new
            X_traj = X_try
            J_out = J_try
            break

        elif eta < 1e-8: # Lowered fallback threshold
            print("Eta too small. Falling back to previous step.")
            d = d_old
            grad_u1, grad_u2 = g1_curr, g2_curr
            X_traj = State_ODE(XY_init, time, u1, u2, device).solve()
            J_out = compute_cost(X_traj, u1, u2, gamma1, gamma2, dt)
            DJ_d_norm = grad_u1.square().sum() + grad_u2.square().sum()
            break

        else:
            eta *= gamma_eta

    return J_out, u1, u2, X_traj, d, DJ_d_norm, grad_u1, grad_u2
