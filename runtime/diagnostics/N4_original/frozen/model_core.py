"""Reviewed marker model with an isolated four-mode Cartesian basis extension.

The full-trajectory cache subclasses supply objective(); no checkpoint-based
forward replay is retained here. Q is supplied by the fixed shared contract.
"""
import time
import torch

from utils.validated_midpoint import midpoint_step, adjoint_step
from utils.ODE_solver import compute_length, terminal_length_gradient
from utils.tools import get_b1_b2, get_grad_b1_b2
from utils.tools_polar import get_b1_b2_polar, get_grad_b1_b2_polar


class RunLimit(RuntimeError):
    pass


class MarkerModel:
    def __init__(self, config, device="cuda", checkpoint=64, epsilon=1e-8,
                 midpoint_tol=2e-16, control_matrix=None,
                 deadline=float("inf"), radius=10.):
        self.config = config.copy()
        self.device = device
        self.n, self.m, self.T = config["markers"], config["steps"], config["T"]
        self.dt = self.T / self.m
        self.epsilon = epsilon
        if control_matrix is None:
            raise ValueError("The fixed shared Q contract must be supplied")
        # The symmetric fixed matrix is source-reviewed; no runtime Gram,
        # eigensolve, symmetry calculation or diagnostic copy is performed.
        self.control_matrix = torch.as_tensor(control_matrix, dtype=torch.float64, device=device)
        self.midpoint_tol = midpoint_tol
        self.checkpoint = checkpoint  # Original reverse traversal grouping only.
        self.deadline = deadline
        self.interrupted = False
        self.radius = radius
        if config["polar"]:
            self.basis = get_b1_b2_polar
            self.jacobian = get_grad_b1_b2_polar
            xx = torch.linspace(-.5, .5, self.n, dtype=torch.float64, device=device)
            yy = torch.zeros_like(xx)
        else:
            self.basis = get_b1_b2
            self.jacobian = get_grad_b1_b2
            if config["modes"] == 4:
                from n4_basis import get_basis, get_grad_basis
                self.basis = get_basis
                self.jacobian = get_grad_basis
            xx = torch.linspace(0, 1, self.n, dtype=torch.float64, device=device)
            yy = torch.full_like(xx, .5)
        self.x0 = torch.stack((xx, yy))

    def check_limit(self):
        if self.interrupted or time.monotonic() >= self.deadline:
            raise RunLimit("Signal or wall-time budget reached")

    def initial_control(self):
        u = torch.zeros((self.m, self.config["modes"]), dtype=torch.float64, device=self.device)
        if self.config["initial"] == "constant":
            u[:, :2] = 1.
        elif self.config["polar"]:
            # Established D2: phase=pi*t/2 on [0,5], without division by T.
            t = torch.linspace(0, self.T, self.m + 1, dtype=torch.float64,
                               device=self.device)[:-1]
            phase = torch.pi * t / 2
            u[:, 0], u[:, 1] = torch.cos(phase), torch.sin(phase)
        else:
            phase = torch.arange(self.m, dtype=torch.float64, device=self.device) * torch.pi / (2 * self.m)
            u[:, 0], u[:, 1] = torch.cos(phase), torch.sin(phase)
        return u

    def step(self, x, un):
        return midpoint_step(x, self.dt, un, self.basis, self.jacobian, tol=self.midpoint_tol)

    def control_penalty(self, u):
        weighted = u @ self.control_matrix
        return .5*self.dt*torch.sum(u*weighted), self.dt*weighted
