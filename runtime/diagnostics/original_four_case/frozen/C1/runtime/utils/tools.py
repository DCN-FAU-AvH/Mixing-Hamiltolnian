import torch


def stable_sinpi_cospi(x, k=1):
    """Evaluate sin(k*pi*x), cos(k*pi*x) after exact integer reduction.

    The paired values retain exact sine zeros at integer arguments and cosine
    zeros at half-integers. This preserves the cellular boundary tangency in
    floating point. The velocity and analytic Jacobian use the same pair;
    coordinates are never projected or changed.
    """
    z = k * x
    nearest = torch.round(z)
    delta = z - nearest
    parity = 1 - 2 * torch.remainder(nearest, 2)
    sine = parity * torch.sin(torch.pi * delta)
    cosine = parity * torch.sin(torch.pi * (.5 - torch.abs(delta)))
    return sine, cosine


def project_to_L2_ball_pair(u1, u2, R_u, dt):
    """Orthogonal projection of (u1, u2) onto the L^2(0,T;R^2)-ball of radius R_u.
    Discrete norm: ||u||^2 = dt * sum_n (u1_n^2 + u2_n^2)."""
    norm_sq = dt * (u1.pow(2).sum() + u2.pow(2).sum())
    norm = torch.sqrt(norm_sq)
    if norm.item() > R_u:
        factor = R_u / norm
        return u1 * factor, u2 * factor
    return u1, u2


def project_to_L2_ball_stack(u, R_u, dt):
    """Orthogonal projection of u (shape [M_t, N]) onto the L^2(0,T;R^N)-ball of radius R_u."""
    norm_sq = dt * u.pow(2).sum()
    norm = torch.sqrt(norm_sq)
    if norm.item() > R_u:
        return u * (R_u / norm)
    return u


def l2_norm_pair(u1, u2, dt):
    """Discrete L^2(0,T;R^2) norm of (u1, u2)."""
    return torch.sqrt(dt * (u1.pow(2).sum() + u2.pow(2).sum())).item()


def l2_norm_stack(u, dt):
    """Discrete L^2(0,T;R^N) norm of u (shape [M_t, N])."""
    return torch.sqrt(dt * u.pow(2).sum()).item()


def get_b1_b2(X):
    """
    Evaluates the two cellular flow basis functions at continuous coordinates X.
    X: tensor of shape (2, N_particles) where X[0] is x, X[1] is y.
    Returns: b1, b2 of shape (2, N_particles)
    """
    x = X[0]
    y = X[1]
    
    sx, cx = stable_sinpi_cospi(x)
    sy, cy = stable_sinpi_cospi(y)
    # Basis 1
    b1_x = -torch.pi * sx * cy
    b1_y =  torch.pi * cx * sy
    b1 = torch.stack((b1_x, b1_y), dim=0)
    
    # Basis 2
    sx, cx = stable_sinpi_cospi(x, 2)
    sy, cy = stable_sinpi_cospi(y, 2)
    b2_x = -2 * torch.pi * sx * cy
    b2_y =  2 * torch.pi * cx * sy
    b2 = torch.stack((b2_x, b2_y), dim=0)
    
    return b1, b2

def get_grad_b1_b2(X):
    """
    Evaluates the Jacobians (gradients) of the two cellular flow basis functions.
    Returns: gb1, gb2 of shape (2, 2, N_particles).
    Indices: gb[i, j, k] corresponds to partial derivative of component i with respect to coordinate j.
    """
    x = X[0]
    y = X[1]
    
    sx, cx = stable_sinpi_cospi(x)
    sy, cy = stable_sinpi_cospi(y)
    # Jacobian of Basis 1
    gb1_xx = -torch.pi**2 * cx * cy
    gb1_xy =  torch.pi**2 * sx * sy
    gb1_yx = -torch.pi**2 * sx * sy
    gb1_yy =  torch.pi**2 * cx * cy
    gb1 = torch.stack((
        torch.stack((gb1_xx, gb1_xy), dim=0),
        torch.stack((gb1_yx, gb1_yy), dim=0)
    ), dim=0)
    
    # Jacobian of Basis 2
    sx, cx = stable_sinpi_cospi(x, 2)
    sy, cy = stable_sinpi_cospi(y, 2)
    gb2_xx = -4 * torch.pi**2 * cx * cy
    gb2_xy =  4 * torch.pi**2 * sx * sy
    gb2_yx = -4 * torch.pi**2 * sx * sy
    gb2_yy =  4 * torch.pi**2 * cx * cy
    gb2 = torch.stack((
        torch.stack((gb2_xx, gb2_xy), dim=0),
        torch.stack((gb2_yx, gb2_yy), dim=0)
    ), dim=0)
    
    return gb1, gb2
