"""Four cellular modes extracted from the revised main_N4 mathematical basis.

h_k = sin(k*pi*x) sin(k*pi*y), b_k = (-d_y h_k, d_x h_k), k=1..4.
The basis Jacobian is the rotated spatial Hessian of h_k, not a control
Hessian. The existing midpoint/adjoint requires only this 2-by-2 Jacobian.
The stable paired trigonometric evaluation is shared with the retained C case.
No solver, optimizer, spatial quadrature or Gram assembly is imported here.
"""
import math
import torch
from utils.tools import stable_sinpi_cospi


MODES = 4


def get_basis(X):
    x, y = X[0], X[1]
    basis = []
    for k in range(1, MODES + 1):
        kpi = k * math.pi
        skx, ckx = stable_sinpi_cospi(x, k)
        sky, cky = stable_sinpi_cospi(y, k)
        bx = -kpi * skx * cky
        by = kpi * ckx * sky
        basis.append(torch.stack((bx, by), dim=0))
    return basis


def get_grad_basis(X):
    x, y = X[0], X[1]
    grads = []
    for k in range(1, MODES + 1):
        kpi = k * math.pi
        k2pi2 = kpi * kpi
        skx, ckx = stable_sinpi_cospi(x, k)
        sky, cky = stable_sinpi_cospi(y, k)
        gb_xx = -k2pi2 * ckx * cky
        gb_xy = k2pi2 * skx * sky
        gb_yx = -k2pi2 * skx * sky
        gb_yy = k2pi2 * ckx * cky
        grads.append(torch.stack((torch.stack((gb_xx, gb_xy), dim=0),
                                  torch.stack((gb_yx, gb_yy), dim=0)), dim=0))
    return grads
