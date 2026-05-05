import torch
from utils.tools import project_to_L2_ball_pair
from utils.tools_polar import get_b1_b2_polar, get_grad_b1_b2_polar
from utils.ODE_solver import compute_length


def terminal_length_gradient(XY, epsilon=1e-8):
    """
    Exact gradient of the polyline length with respect to the interface points.
    """
    grad = torch.zeros_like(XY)
    if XY.shape[1] < 2:
        return grad
    diffs = XY[:, 1:] - XY[:, :-1]
    dist = torch.sqrt(torch.sum(diffs ** 2, dim=0) + epsilon ** 2)
    tangents = diffs / dist.unsqueeze(0)
    grad[:, 0] = -tangents[:, 0]
    grad[:, -1] = tangents[:, -1]
    if XY.shape[1] > 2:
        grad[:, 1:-1] = tangents[:, :-1] - tangents[:, 1:]
    return grad


class State_ODE_Polar:
    """Forward ODE solver for particle tracking using Doswell polar bases."""

    def __init__(self, XY_init, time, u1, u2, device, R_max=0.5, do_remesh=False):
        self.XY_init = XY_init.to(device, dtype=torch.float64)
        self.time = time.to(device, dtype=torch.float64)
        self.u1 = u1.to(device, dtype=torch.float64)
        self.u2 = u2.to(device, dtype=torch.float64)
        self.device = device
        self.R_max = R_max
        self.do_remesh = do_remesh
        self.num_points = self.XY_init.shape[1]

    def _step(self, X_curr, n):
        """Single implicit-midpoint time step from index n to n+1."""
        dt = self.time[n + 1] - self.time[n]
        u1_n = self.u1[n]
        u2_n = self.u2[n]

        b1_curr, b2_curr = get_b1_b2_polar(X_curr, self.R_max)
        v_guess = u1_n * b1_curr + u2_n * b2_curr
        X_next = X_curr + dt * v_guess

        for _ in range(3):
            X_mid = 0.5 * (X_curr + X_next)
            b1_mid, b2_mid = get_b1_b2_polar(X_mid, self.R_max)
            v_mid = u1_n * b1_mid + u2_n * b2_mid
            X_next = X_curr + dt * v_mid

        return X_next

    def solve(self):
        """Full forward solve storing entire trajectory (needed for adjoint computation)."""
        T_steps = self.time.shape[0]
        N_pts = self.num_points

        X_traj = torch.zeros((T_steps, 2, N_pts), device=self.device, dtype=torch.float64)
        X_traj[0] = self.XY_init

        for n in range(T_steps - 1):
            X_next = self._step(X_traj[n], n)
            if self.do_remesh:
                X_traj[n + 1] = _reparameterize_interface(X_next, self.num_points)
            else:
                X_traj[n + 1] = X_next

        return X_traj

    def solve_terminal(self):
        """Returns only the terminal state X(T)."""
        X_curr = self.XY_init.clone()
        for n in range(self.time.shape[0] - 1):
            X_curr = self._step(X_curr, n)
        return X_curr

    def solve_checkpointed(self, checkpoint_interval=100):
        """Forward solve storing only every checkpoint_interval-th step.
        Returns (X_ckpts, ckpt_indices) where X_ckpts[i] = X_traj[ckpt_indices[i]].
        """
        T_steps = self.time.shape[0]

        ckpt_indices = list(range(0, T_steps, checkpoint_interval))
        if ckpt_indices[-1] != T_steps - 1:
            ckpt_indices.append(T_steps - 1)
        num_ckpts = len(ckpt_indices)

        X_ckpts = torch.zeros((num_ckpts, 2, self.num_points), device=self.device, dtype=torch.float64)
        X_ckpts[0] = self.XY_init

        X_curr = self.XY_init.clone()
        ckpt_idx = 1

        for n in range(T_steps - 1):
            X_curr = self._step(X_curr, n)
            if ckpt_idx < num_ckpts and (n + 1) == ckpt_indices[ckpt_idx]:
                X_ckpts[ckpt_idx] = X_curr
                ckpt_idx += 1

        return X_ckpts, ckpt_indices


class Adjoint_ODE_Polar:
    """Adjoint ODE solver for Doswell polar bases."""

    def __init__(self, X_traj, time, u1, u2, device, R_max=0.5, epsilon=1e-8):
        self.X_traj = X_traj
        self.time = time.to(device, dtype=torch.float64)
        self.u1 = u1.to(device, dtype=torch.float64)
        self.u2 = u2.to(device, dtype=torch.float64)
        self.device = device
        self.R_max = R_max
        self.epsilon = epsilon

    def solve(self):
        T_steps = self.time.shape[0]
        N_pts = self.X_traj.shape[2]

        pX_traj = torch.zeros((T_steps, 2, N_pts), device=self.device, dtype=torch.float64)
        pX_traj[-1] = -terminal_length_gradient(self.X_traj[-1], self.epsilon)

        for n in range(T_steps - 1, 0, -1):
            dt = self.time[n] - self.time[n - 1]
            pX_curr = pX_traj[n]
            X_mid = 0.5 * (self.X_traj[n] + self.X_traj[n - 1])

            u1_n = self.u1[n - 1]
            u2_n = self.u2[n - 1]

            gb1, gb2 = get_grad_b1_b2_polar(X_mid, self.R_max)
            gv_mid = u1_n * gb1 + u2_n * gb2

            pX_prev = pX_curr.clone()
            for _ in range(3):
                pX_mid = 0.5 * (pX_curr + pX_prev)
                pX_dot_x = -(gv_mid[0, 0] * pX_mid[0] + gv_mid[1, 0] * pX_mid[1])
                pX_dot_y = -(gv_mid[0, 1] * pX_mid[0] + gv_mid[1, 1] * pX_mid[1])
                pX_prev = pX_curr - dt * torch.stack((pX_dot_x, pX_dot_y), dim=0)

            pX_traj[n - 1] = pX_prev

        return pX_traj


def _reparameterize_interface(XY, num_points, epsilon=1e-12):
    """Redistributes an open polyline to equally spaced arc-length samples."""
    if XY.shape[1] < 2:
        return XY.repeat(1, num_points)

    diffs = XY[:, 1:] - XY[:, :-1]
    seg_lengths = torch.sqrt(torch.sum(diffs ** 2, dim=0))
    keep = torch.ones(XY.shape[1], dtype=torch.bool, device=XY.device)
    keep[1:] = seg_lengths > epsilon
    compact_XY = XY[:, keep]

    if compact_XY.shape[1] < 2:
        return compact_XY.repeat(1, num_points)

    compact_diffs = compact_XY[:, 1:] - compact_XY[:, :-1]
    compact_lengths = torch.sqrt(torch.sum(compact_diffs ** 2, dim=0))
    total_length = torch.sum(compact_lengths)

    if total_length <= epsilon:
        return compact_XY[:, :1].repeat(1, num_points)

    cumulative = torch.zeros(compact_XY.shape[1], device=XY.device, dtype=XY.dtype)
    cumulative[1:] = torch.cumsum(compact_lengths, dim=0)
    targets = torch.linspace(0.0, 1.0, num_points, device=XY.device, dtype=XY.dtype) * total_length

    seg_idx = torch.searchsorted(cumulative[1:], targets, right=False)
    seg_idx = torch.clamp(seg_idx, max=compact_lengths.shape[0] - 1)
    left_s = cumulative[seg_idx]
    right_s = cumulative[seg_idx + 1]

    left_pts = compact_XY[:, seg_idx]
    right_pts = compact_XY[:, seg_idx + 1]

    alpha = (targets - left_s) / (right_s - left_s + epsilon)
    reparam_XY = left_pts + (right_pts - left_pts) * alpha.unsqueeze(0)
    reparam_XY[:, 0] = compact_XY[:, 0]
    reparam_XY[:, -1] = compact_XY[:, -1]
    return reparam_XY


def compute_cost_polar(X_traj, u1, u2, gamma1, gamma2, dt):
    """
    Discrete cost with L^2(Omega) penalty on the stream function:
    J = -Length(X(T)) + (dt/2) * sum_k gamma_k * sum_n u_{k,n}^2
    where gamma_k = lam * ||h_k||^2_{L^2(Omega)}.
    """
    terminal_length = compute_length(X_traj[-1])
    reg_term = 0.5 * dt * (gamma1 * torch.sum(u1 ** 2) + gamma2 * torch.sum(u2 ** 2))
    return -terminal_length + reg_term


def _cost_from_terminal(X_terminal, u1, u2, gamma1, gamma2, dt):
    """Cost using only the terminal state (for line search, avoids full trajectory)."""
    terminal_length = compute_length(X_terminal)
    reg_term = 0.5 * dt * (gamma1 * torch.sum(u1 ** 2) + gamma2 * torch.sum(u2 ** 2))
    return -terminal_length + reg_term


def get_gradient_polar(X_traj, pX_traj, u1, u2, gamma1, gamma2, dt, R_max=0.5):
    """
    Assembles the discrete gradient with L^2(Omega) penalty:
    dJ/du_{k,n} = gamma_k * u_{k,n} * dt + dt * sum_j p_mid . v_k(X_mid)
    where gamma_k = lam * ||h_k||^2_{L^2(Omega)}.
    Vectorized: processes time steps in chunks to avoid a slow Python loop over M=5000 steps.
    """
    M = u1.shape[0]
    N = X_traj.shape[2]

    # Compute all trajectory midpoints at once
    X_mids = 0.5 * (X_traj[:-1] + X_traj[1:])    # (M, 2, N)
    pX_mids = 0.5 * (pX_traj[:-1] + pX_traj[1:])  # (M, 2, N)

    grad_u1 = torch.zeros_like(u1)
    grad_u2 = torch.zeros_like(u2)

    # Process in chunks to balance memory vs Python overhead.
    # Each chunk batches c×N particles into get_b1_b2_polar which internally expands
    # to 5×c×N for the 5-circle computation, so keep chunks moderate.
    chunk_size = 10
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        c = end - start

        # Reshape (c, 2, N) → (2, c*N) to batch-evaluate all particles across c time steps
        X_flat = X_mids[start:end].permute(1, 0, 2).reshape(2, c * N)
        b1_flat, b2_flat = get_b1_b2_polar(X_flat, R_max)  # (2, c*N) each

        # Reshape back: (2, c*N) → (c, 2, N)
        b1 = b1_flat.reshape(2, c, N).permute(1, 0, 2)
        b2 = b2_flat.reshape(2, c, N).permute(1, 0, 2)

        pX_c = pX_mids[start:end]  # (c, 2, N)

        # Dot product summed over particles → (c,) scalar per time step
        term1 = (pX_c[:, 0, :] * b1[:, 0, :] + pX_c[:, 1, :] * b1[:, 1, :]).sum(dim=-1)
        term2 = (pX_c[:, 0, :] * b2[:, 0, :] + pX_c[:, 1, :] * b2[:, 1, :]).sum(dim=-1)

        grad_u1[start:end] = gamma1 * u1[start:end] * dt + term1 * dt
        grad_u2[start:end] = gamma2 * u2[start:end] * dt + term2 * dt

    return grad_u1, grad_u2


def _adjoint_and_gradient_checkpointed(
    X_ckpts, ckpt_indices, solver, time, u1, u2,
    gamma1, gamma2, device, R_max=0.5, epsilon=1e-8
):
    """
    Fused adjoint + gradient computation with gradient checkpointing.

    For each segment (backward):
      1. Recompute forward X_seg from checkpoint
      2. Run sequential adjoint backward, storing pX_seg for the segment
      3. Vectorized gradient computation using X_seg and pX_seg (batched, fast)
      4. Free segment tensors

    Peak memory per segment: 2 × (seg_len+1) × 2 × N_pts × 8 bytes.
    With checkpoint_interval=2500 and N_pts=100K: ~2 × 4 GB = 8 GB.
    """
    dt_val = (time[1] - time[0]).item()
    N_pts = X_ckpts.shape[2]
    N = N_pts
    num_segments = len(ckpt_indices) - 1

    grad_u1 = torch.zeros_like(u1)
    grad_u2 = torch.zeros_like(u2)

    # Terminal adjoint condition
    pX_curr = -terminal_length_gradient(X_ckpts[-1], epsilon)

    # Process segments backward
    for seg in range(num_segments - 1, -1, -1):
        seg_start = ckpt_indices[seg]
        seg_end = ckpt_indices[seg + 1]
        seg_len = seg_end - seg_start

        # 1. Recompute forward trajectory for this segment
        X_seg = torch.zeros((seg_len + 1, 2, N_pts), device=device, dtype=torch.float64)
        X_seg[0] = X_ckpts[seg]
        for i in range(seg_len):
            X_seg[i + 1] = solver._step(X_seg[i], seg_start + i)

        # 2. Sequential adjoint backward through segment, storing pX_seg
        pX_seg = torch.zeros((seg_len + 1, 2, N_pts), device=device, dtype=torch.float64)
        pX_seg[seg_len] = pX_curr

        for i in range(seg_len, 0, -1):
            n_global = seg_start + i
            dt = time[n_global] - time[n_global - 1]

            X_mid = 0.5 * (X_seg[i] + X_seg[i - 1])
            u1_n = u1[n_global - 1]
            u2_n = u2[n_global - 1]

            gb1, gb2 = get_grad_b1_b2_polar(X_mid, R_max)
            gv_mid = u1_n * gb1 + u2_n * gb2

            pX_prev = pX_seg[i].clone()
            for _ in range(3):
                pX_mid_val = 0.5 * (pX_seg[i] + pX_prev)
                pX_dot_x = -(gv_mid[0, 0] * pX_mid_val[0] + gv_mid[1, 0] * pX_mid_val[1])
                pX_dot_y = -(gv_mid[0, 1] * pX_mid_val[0] + gv_mid[1, 1] * pX_mid_val[1])
                pX_prev = pX_seg[i] - dt * torch.stack((pX_dot_x, pX_dot_y), dim=0)

            pX_seg[i - 1] = pX_prev

        # Carry adjoint state to next segment
        pX_curr = pX_seg[0]

        # 3. Vectorized gradient computation for this segment
        #    Same logic as get_gradient_polar but operating on segment tensors.
        X_mids = 0.5 * (X_seg[:-1] + X_seg[1:])      # (seg_len, 2, N)
        pX_mids = 0.5 * (pX_seg[:-1] + pX_seg[1:])    # (seg_len, 2, N)

        chunk_size = 10
        for cs in range(0, seg_len, chunk_size):
            ce = min(cs + chunk_size, seg_len)
            c = ce - cs

            X_flat = X_mids[cs:ce].permute(1, 0, 2).reshape(2, c * N)
            b1_flat, b2_flat = get_b1_b2_polar(X_flat, R_max)

            b1 = b1_flat.reshape(2, c, N).permute(1, 0, 2)
            b2 = b2_flat.reshape(2, c, N).permute(1, 0, 2)

            pX_c = pX_mids[cs:ce]

            term1 = (pX_c[:, 0, :] * b1[:, 0, :] + pX_c[:, 1, :] * b1[:, 1, :]).sum(dim=-1)
            term2 = (pX_c[:, 0, :] * b2[:, 0, :] + pX_c[:, 1, :] * b2[:, 1, :]).sum(dim=-1)

            g_start = seg_start + cs
            g_end = seg_start + ce
            grad_u1[g_start:g_end] = gamma1 * u1[g_start:g_end] * dt_val + term1 * dt_val
            grad_u2[g_start:g_end] = gamma2 * u2[g_start:g_end] * dt_val + term2 * dt_val

        # 4. Free segment memory
        del X_seg, pX_seg, X_mids, pX_mids

    return grad_u1, grad_u2


@torch.no_grad()
def FONCs_Lagrangian_Polar(
    XY_init, time, u1, u2, gamma1, gamma2,
    iter_count, d_old, device, DJ_d_old_norm, J_base,
    grad_u1_prev, grad_u2_prev, R_max=0.5, epsilon=1e-8,
    eta_prev=None, checkpoint_interval=2500, cg_restart_freq=10,
    R_u=float('inf')
):
    """
    One iteration of the FONC optimization with Polak-Ribiere CG and Armijo line search.
    Uses gradient checkpointing to avoid storing full forward/adjoint trajectories.
    """
    dt = (time[1] - time[0]).item()

    if iter_count == 1:
        # Initial Forward (checkpointed) & Backward+Gradient (fused)
        solver = State_ODE_Polar(XY_init, time, u1, u2, device, R_max)
        X_ckpts, ckpt_indices = solver.solve_checkpointed(checkpoint_interval)

        grad_u1, grad_u2 = _adjoint_and_gradient_checkpointed(
            X_ckpts, ckpt_indices, solver, time, u1, u2,
            gamma1, gamma2, device, R_max, epsilon
        )

        J_base = _cost_from_terminal(X_ckpts[-1], u1, u2, gamma1, gamma2, dt)
        print(f"Initial Cost J: {float(J_base):.4e}")

        del X_ckpts

        # Initial descent direction: clamped (preserves relative magnitudes)
        d_old = torch.stack((-grad_u1, -grad_u2), dim=1)
        max_d = torch.max(torch.abs(d_old))
        if max_d > 0.5:
            d_old = 0.5 * (d_old / max_d)

        g_curr = torch.stack((grad_u1, grad_u2), dim=1).reshape(-1)
        DJ_d_old_norm = torch.dot(g_curr, g_curr)

    g1_curr = grad_u1 if 'grad_u1' in locals() else grad_u1_prev
    g2_curr = grad_u2 if 'grad_u2' in locals() else grad_u2_prev

    # Adaptive initial step: start from previous accepted eta (with 2x growth to allow recovery),
    # capped at 10. Direction is now clamped (max component ~0.5), so eta=10 gives
    # effective max step ~5.0 per control (matching Cartesian version).
    if eta_prev is not None:
        eta = min(eta_prev * 2.0, 10.0)
    else:
        eta = 10.0
    gamma_eta = 0.5
    c1 = 1e-4     # Armijo constant (relaxed to accept slightly larger steps)
    stop_eta = 1e-10

    # Periodic CG restart: reset to steepest descent every cg_restart_freq iterations
    force_restart = (iter_count > 1 and (iter_count - 1) % cg_restart_freq == 0)

    # Slope validation
    DJ_dn_t = (g1_curr * d_old[:, 0]).sum() + (g2_curr * d_old[:, 1]).sum()
    DJ_dn = float(DJ_dn_t.item())
    if DJ_dn >= 0.0 or force_restart:
        if force_restart:
            print(f"CG restart at iter {iter_count}")
        # Reset to steepest descent with clamping
        d_old = torch.stack((-g1_curr, -g2_curr), dim=1)
        max_d = torch.max(torch.abs(d_old))
        if max_d > 0.5:
            d_old = 0.5 * (d_old / max_d)
        DJ_dn = float(((g1_curr * d_old[:, 0]).sum() + (g2_curr * d_old[:, 1]).sum()).item())

    J_out = None
    current_eta = eta

    # Armijo Line Search.
    # Uses solve_terminal() to avoid allocating any trajectory for failed steps.
    while True:
        u1_try = u1 + current_eta * d_old[:, 0]
        u2_try = u2 + current_eta * d_old[:, 1]

        solver_try = State_ODE_Polar(XY_init, time, u1_try, u2_try, device, R_max)
        X_terminal = solver_try.solve_terminal()
        J_try = _cost_from_terminal(X_terminal, u1_try, u2_try, gamma1, gamma2, dt)

        if J_try <= J_base + c1 * current_eta * DJ_dn:
            print(f"Accepted step eta: {current_eta:.4e} | J_try: {float(J_try):.4e}")
            u1, u2 = u1_try, u2_try

            # Projected-gradient step: orthogonal projection onto
            # {u : ||u||_{L^2(0,T;R^2)} <= R_u}. No-op when inactive.
            u1_proj, u2_proj = project_to_L2_ball_pair(u1, u2, R_u, dt)
            if u1_proj is not u1:
                u1, u2 = u1_proj, u2_proj
                J_try = _cost_from_terminal(
                    State_ODE_Polar(XY_init, time, u1, u2, device, R_max).solve_terminal(),
                    u1, u2, gamma1, gamma2, dt,
                )

            # Checkpointed forward + fused adjoint/gradient on accepted step
            solver_acc = State_ODE_Polar(XY_init, time, u1, u2, device, R_max)
            X_ckpts, ckpt_indices = solver_acc.solve_checkpointed(checkpoint_interval)
            g1_new, g2_new = _adjoint_and_gradient_checkpointed(
                X_ckpts, ckpt_indices, solver_acc, time, u1, u2,
                gamma1, gamma2, device, R_max, epsilon
            )
            del X_ckpts

            # Polak-Ribiere CG update
            g_dot_g = torch.sum(g1_curr ** 2) + torch.sum(g2_curr ** 2)
            g_new_dot_diff = (torch.sum(g1_new * (g1_new - g1_curr))
                              + torch.sum(g2_new * (g2_new - g2_curr)))
            beta = max(0.0, (g_new_dot_diff / (g_dot_g + 1e-20)).item())

            d1_un = -g1_new + beta * d_old[:, 0]
            d2_un = -g2_new + beta * d_old[:, 1]
            d = torch.stack((d1_un, d2_un), dim=1)

            # Clamp direction (preserves relative magnitudes, prevents overflow)
            max_d = torch.max(torch.abs(d))
            if max_d > 0.5:
                d = 0.5 * (d / max_d)

            DJ_d_norm = torch.sum(g1_new ** 2) + torch.sum(g2_new ** 2)
            grad_u1, grad_u2 = g1_new, g2_new
            J_out = J_try
            accepted_eta = current_eta
            break

        elif current_eta < stop_eta:
            print("Eta too small. Falling back to previous step.")
            d = d_old
            grad_u1, grad_u2 = g1_curr, g2_curr
            J_out = _cost_from_terminal(
                State_ODE_Polar(XY_init, time, u1, u2, device, R_max).solve_terminal(),
                u1, u2, gamma1, gamma2, dt
            )
            DJ_d_norm = grad_u1.square().sum() + grad_u2.square().sum()
            accepted_eta = current_eta
            break

        else:
            current_eta *= gamma_eta

    return J_out, u1, u2, d, DJ_d_norm, grad_u1, grad_u2, accepted_eta
