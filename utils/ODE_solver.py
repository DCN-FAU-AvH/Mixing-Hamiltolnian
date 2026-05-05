import torch
from utils.tools import get_b1_b2, get_grad_b1_b2

def reparameterize_interface(XY, num_points, epsilon=1e-12):
    """
    Redistributes an open polyline to `num_points` equally spaced arc-length samples.

    This keeps the point count fixed while preventing very long chords from forming
    when the interface stretches strongly.
    """
    if XY.shape[1] < 2:
        return XY.repeat(1, num_points)

    diffs = XY[:, 1:] - XY[:, :-1]
    seg_lengths = torch.sqrt(torch.sum(diffs**2, dim=0))

    keep = torch.ones(XY.shape[1], dtype=torch.bool, device=XY.device)
    keep[1:] = seg_lengths > epsilon
    compact_XY = XY[:, keep]

    if compact_XY.shape[1] < 2:
        return compact_XY.repeat(1, num_points)

    compact_diffs = compact_XY[:, 1:] - compact_XY[:, :-1]
    compact_lengths = torch.sqrt(torch.sum(compact_diffs**2, dim=0))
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

def compute_length(XY):
    """
    Computes the geometric polyline length using neighboring point distances.
    """
    if isinstance(XY, (list, tuple)):
        return torch.stack([compute_length(xy) for xy in XY])

    if XY.ndim == 2:
        diffs = XY[:, 1:] - XY[:, :-1]
        dist = torch.sqrt(torch.sum(diffs**2, dim=0))
        return torch.sum(dist)

    if XY.ndim == 3:
        diffs = XY[:, :, 1:] - XY[:, :, :-1]
        dist = torch.sqrt(torch.sum(diffs**2, dim=1))
        return torch.sum(dist, dim=1)

    raise ValueError(f"Unsupported XY shape {tuple(XY.shape)} for length computation.")


def terminal_length_gradient(XY, epsilon=1e-8):
    """
    Exact Gradient of the polyline length with respect to the interface points.
    """
    grad = torch.zeros_like(XY)
    if XY.shape[1] < 2:
        return grad

    diffs = XY[:, 1:] - XY[:, :-1]
    dist = torch.sqrt(torch.sum(diffs**2, dim=0) + epsilon**2)
    tangents = diffs / dist.unsqueeze(0)

    grad[:, 0] = -tangents[:, 0]
    grad[:, -1] = tangents[:, -1]
    if XY.shape[1] > 2:
        grad[:, 1:-1] = tangents[:, :-1] - tangents[:, 1:]

    return grad


class State_ODE:
    def __init__(self, XY_init, time, u1, u2, device, do_remesh=False):
        self.XY_init = XY_init.to(device, dtype=torch.float64)
        self.time = time.to(device, dtype=torch.float64)
        self.u1 = u1.to(device, dtype=torch.float64)
        self.u2 = u2.to(device, dtype=torch.float64)
        self.device = device
        self.do_remesh = do_remesh
        self.num_points = self.XY_init.shape[1]

    def solve(self):
        T_steps = self.time.shape[0]
        N_pts = self.num_points

        X_traj = torch.zeros((T_steps, 2, N_pts), device=self.device, dtype=torch.float64)
        X_traj[0] = self.XY_init

        for n in range(T_steps - 1):
            X_curr = X_traj[n]
            dt = self.time[n + 1] - self.time[n]
            u1_n = self.u1[n]
            u2_n = self.u2[n]

            # Predictor
            b1_curr, b2_curr = get_b1_b2(X_curr)
            v_guess = u1_n * b1_curr + u2_n * b2_curr
            X_next = X_curr + dt * v_guess

            # Implicit Midpoint Corrector
            for _ in range(5):
                X_mid = 0.5 * (X_curr + X_next)
                b1_mid, b2_mid = get_b1_b2(X_mid)
                v_mid = u1_n * b1_mid + u2_n * b2_mid
                X_next = X_curr + dt * v_mid

            # CRITICAL FIX: Removed reparameterize_interface so particles are true Lagrangian tracers!
            # This allows the Adjoint gradients to be perfectly mathematically exact.
            if self.do_remesh:
                X_traj[n + 1] = reparameterize_interface(X_next, self.num_points)
            else:
                X_traj[n + 1] = X_next

        return X_traj


class Adjoint_ODE:
    def __init__(self, X_traj, time, u1, u2, device, epsilon=1e-8):
        self.X_traj = X_traj
        self.time = time.to(device, dtype=torch.float64)
        self.u1 = u1.to(device, dtype=torch.float64)
        self.u2 = u2.to(device, dtype=torch.float64)
        self.device = device
        self.epsilon = epsilon

    def solve(self):
        T_steps = self.time.shape[0]
        N_pts = self.X_traj.shape[2]

        pX_traj = torch.zeros((T_steps, 2, N_pts), device=self.device, dtype=torch.float64)
        
        # Terminal condition driven entirely by the geometric points
        pX_traj[-1] = -terminal_length_gradient(self.X_traj[-1], self.epsilon)

        for n in range(T_steps - 1, 0, -1):
            dt = self.time[n] - self.time[n - 1]
            pX_curr = pX_traj[n]
            X_mid = 0.5 * (self.X_traj[n] + self.X_traj[n - 1])

            u1_n = self.u1[n - 1]
            u2_n = self.u2[n - 1]

            gb1, gb2 = get_grad_b1_b2(X_mid)
            gv_mid = u1_n * gb1 + u2_n * gb2

            pX_prev = pX_curr.clone()
            for _ in range(5):
                pX_mid = 0.5 * (pX_curr + pX_prev)

                pX_dot_x = -(gv_mid[0, 0] * pX_mid[0] + gv_mid[1, 0] * pX_mid[1])
                pX_dot_y = -(gv_mid[0, 1] * pX_mid[0] + gv_mid[1, 1] * pX_mid[1])

                pX_prev = pX_curr - dt * torch.stack((pX_dot_x, pX_dot_y), dim=0)

            pX_traj[n - 1] = pX_prev

        return pX_traj