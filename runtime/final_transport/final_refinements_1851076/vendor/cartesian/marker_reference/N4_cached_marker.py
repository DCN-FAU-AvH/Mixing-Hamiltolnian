"""Full-trajectory cache for the existing discrete marker objective.

The caller selects the reviewed model_core import before importing this
module. No dynamics, objective, gradient scale, or optimizer policy is changed.
Model geometry/integrator parameters must remain fixed for the model lifetime.
Only deadlines/interrupted flags and trial controls are expected to change.
"""
import torch

from model_core import (MarkerModel, compute_length,
    terminal_length_gradient, adjoint_step)


class CachedMarkerModel(MarkerModel):
    """Store one complete trajectory; reuse it only for an equal control.

    With the formal dimensions the single float64 buffer uses 1,601,600,000
    bytes. Small dimensions are allowed for software fixtures. A failed or
    interrupted evaluation always invalidates the key, including failures in
    the reverse pass. This class is intentionally not thread-safe/reentrant.
    """
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if self.checkpoint < 1:
            raise ValueError('checkpoint must be positive')
        self._trajectory = None
        self._cache_control = None
        self._cache_complete = False
        self._forward_sweeps_started = 0
        self._forward_sweeps = 0
        self._gradient_calls = 0
        self._value_calls = 0
        self._adjoint_sweeps = 0
        self._gradient_cache_hits = 0

    def invalidate_cache(self):
        self._cache_complete = False
        self._cache_control = None

    def release_cache(self):
        self.invalidate_cache()
        self._trajectory = None

    def cache_statistics(self):
        return dict(forward_trajectories_started=self._forward_sweeps_started,
            completed_forward_sweeps=self._forward_sweeps,
            gradient_calls=self._gradient_calls, value_only_calls=self._value_calls,
            completed_adjoint_sweeps=self._adjoint_sweeps,
            gradient_cache_hits=self._gradient_cache_hits,
            complete_cache=self._cache_complete,
            trajectory_buffer_bytes=0 if self._trajectory is None else
                self._trajectory.numel()*self._trajectory.element_size())

    def _forward_cache(self, u):
        # Clear the old key before touching the only buffer. A partial overwrite
        # must never masquerade as the previously completed trajectory.
        self.invalidate_cache()
        self._forward_sweeps_started += 1
        if self._trajectory is None:
            self._trajectory = torch.empty((self.m+1, 2, self.n),
                dtype=torch.float64, device=self.x0.device)
        x = self.x0.clone()
        self._trajectory[0].copy_(x)
        for n in range(self.m):
            if n % 100 == 0:
                self.check_limit()
            x = self.step(x, u[n])
            self._trajectory[n+1].copy_(x)
        self.check_limit()
        # Clone, never alias a line-search candidate that the caller can mutate.
        self._cache_control = u.detach().clone()
        self._cache_complete = True
        self._forward_sweeps += 1
        return x

    @torch.no_grad()
    def objective(self, u, gradient=True):
        if gradient:
            self._gradient_calls += 1
        else:
            self._value_calls += 1
        try:
            self.check_limit()
            if u.shape != (self.m, self.config["modes"]) or u.dtype != torch.float64 or u.device != self.x0.device:
                raise ValueError('Expected a float64 control of the configured mode count on the model device')
            reuse = (gradient and self._cache_complete and
                self._cache_control is not None and torch.equal(u, self._cache_control))
            if reuse:
                x = self._trajectory[self.m]
                self._gradient_cache_hits += 1
            else:
                x = self._forward_cache(u)
            penalty, penalty_gradient = self.control_penalty(u)
            value = -compute_length(x, self.epsilon) + penalty
            if not gradient:
                return value
            p = -terminal_length_gradient(x, self.epsilon)
            grad = penalty_gradient
            # Preserve the parent's block boundaries and reverse n order. Only
            # its repeated forward construction of states is replaced by reads.
            indices = [0] + list(range(self.checkpoint, self.m, self.checkpoint)) + [self.m]
            for c in range(len(indices) - 2, -1, -1):
                self.check_limit()
                start, end = indices[c], indices[c + 1]
                for n in range(end - 1, start - 1, -1):
                    if (end - 1 - n) % 64 == 0:
                        self.check_limit()
                    xm = (self._trajectory[n] + self._trajectory[n + 1]) / 2
                    jac = sum(uk * j for uk, j in zip(u[n], self.jacobian(xm)))
                    previous_p = adjoint_step(p, self.dt, jac)
                    pm = (p + previous_p) / 2
                    for k, v in enumerate(self.basis(xm)):
                        grad[n, k] += self.dt * torch.sum(pm * v)
                    p = previous_p
            self.check_limit()
            self._adjoint_sweeps += 1
            return value, grad
        except BaseException:
            self.invalidate_cache()
            raise
