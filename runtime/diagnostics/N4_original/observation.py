"""Passive measurements around unchanged production calls; no solver replacements."""
import time
import numpy as np
import torch


def matrix_stats(a, det):
    absolute_det = torch.abs(det)
    norm = torch.maximum(torch.abs(a[0, 0])+torch.abs(a[0, 1]),
                         torch.abs(a[1, 0])+torch.abs(a[1, 1]))
    inverse_norm = torch.maximum(torch.abs(a[1, 1])+torch.abs(a[0, 1]),
                                 torch.abs(a[1, 0])+torch.abs(a[0, 0]))/absolute_det
    return torch.min(absolute_det), torch.max(norm*inverse_norm)


class Observer:
    """Read original graph outputs only after each original call returns.

    The forward matrix is the last matrix actually checked by Newton, before
    its final accepted correction. A zero-update step has no matrix sample.
    This is explicitly not an accepted-midpoint invertibility certificate.
    The base forward-tangent audit below checks accepted midpoint matrices.
    """
    def __init__(self, model):
        self.model = model
        self.kernels = model.kernels
        self.original_step = self.kernels.step
        self.original_reverse = self.kernels.reverse
        self.kernels.step = self.step
        self.kernels.reverse = self.reverse
        self.reset()

    def reset(self):
        self.forward_count = self.reverse_count = self.forward_attempts = self.reverse_attempts = 0
        self.forward_rows = torch.full((self.model.m, 5), float('nan'),
                                       dtype=torch.float64, device=self.model.x0.device)
        self.reverse_rows = torch.full((self.model.m, 4), float('nan'),
                                       dtype=torch.float64, device=self.model.x0.device)
        self.newton_checks = np.full(self.model.m, -1, dtype=np.int16)
        self.failure = None

    @torch.no_grad()
    def step(self, x, u):
        n = self.forward_count
        self.forward_attempts += 1
        try:
            result = self.original_step(x, u)
        except BaseException as exc:
            self.failure = dict(stage='forward', interval=n, error=repr(exc),
                                last_newton_checks=self.kernels.last_newton_checks)
            raise
        self.newton_checks[n] = self.kernels.last_newton_checks
        residual = torch.max(torch.abs(self.kernels.residual_output[1]))
        limit = self.kernels.tol*(1+torch.max(torch.abs(x)))
        missing = torch.full((), float('nan'), device=x.device, dtype=x.dtype)
        det, cond = matrix_stats(*self.kernels.matrix_output[:2]) if self.kernels.last_newton_checks > 1 else (missing, missing)
        if self.model.config['polar']:
            excess = torch.clamp(torch.max(torch.sqrt(torch.sum(result*result, dim=0)))-.5, min=0)
        else:
            excess = torch.clamp(torch.maximum(-torch.min(result), torch.max(result)-1), min=0)
        self.forward_rows[n] = torch.stack((residual, limit, det, cond, excess))
        self.forward_count += 1
        return result

    @torch.no_grad()
    def reverse(self, x, xnext, u, p, row):
        n = self.model.m-1-self.reverse_count
        self.reverse_attempts += 1
        try:
            result = self.original_reverse(x, xnext, u, p, row)
        except BaseException as exc:
            self.failure = dict(stage='adjoint', interval=n, error=repr(exc))
            raise
        previous, _ = result
        _, a, determinant, _ = self.kernels.reverse_matrix_output
        midpoint_adjoint = (previous+p)/2
        residual = torch.stack((a[0, 0]*midpoint_adjoint[0]+a[0, 1]*midpoint_adjoint[1]-p[0],
                                a[1, 0]*midpoint_adjoint[0]+a[1, 1]*midpoint_adjoint[1]-p[1]))
        absolute = torch.max(torch.abs(residual))
        normalized = absolute/torch.clamp(torch.max(torch.abs(p)), min=1)
        det, cond = matrix_stats(a, determinant)
        self.reverse_rows[n] = torch.stack((absolute, normalized, det, cond))
        self.reverse_count += 1
        return result

    def payload(self):
        return dict(forward_diagnostics=self.forward_rows.cpu().numpy(),
                    adjoint_diagnostics=self.reverse_rows.cpu().numpy(),
                    newton_checks=self.newton_checks.copy())

    def summary(self):
        arrays = self.payload()
        f = arrays['forward_diagnostics'][:self.forward_count]
        a = arrays['adjoint_diagnostics'][self.model.m-self.reverse_count:]
        sample = f[:, 2] if len(f) else np.array([])
        sample = sample[np.isfinite(sample)]
        cond = f[:, 3] if len(f) else np.array([])
        cond = cond[np.isfinite(cond)]
        return dict(forward_completed_intervals=self.forward_count,
                    adjoint_completed_intervals=self.reverse_count,
                    forward_attempts=self.forward_attempts, adjoint_attempts=self.reverse_attempts,
                    failure=self.failure,
                    max_newton_checks=int(max(self.newton_checks[:self.forward_count])) if self.forward_count else None,
                    maximum_forward_residual=float(np.max(f[:, 0])) if len(f) else None,
                    maximum_forward_residual_over_limit=float(np.max(f[:, 0]/f[:, 1])) if len(f) else None,
                    original_residual_criterion_satisfied=bool(len(f) and np.all(f[:, 0] <= f[:, 1])),
                    minimum_last_evaluated_Newton_abs_det=float(min(sample)) if len(sample) else None,
                    maximum_last_evaluated_Newton_cond_inf=float(max(cond)) if len(cond) else None,
                    matrix_sample_scope='Last actually evaluated Newton matrix, absent when no update required',
                    maximum_domain_excess=float(np.max(f[:, 4])) if len(f) else None,
                    maximum_adjoint_absolute_residual=float(np.max(a[:, 0])) if len(a) else None,
                    maximum_adjoint_normalized_residual=float(np.max(a[:, 1])) if len(a) else None,
                    minimum_adjoint_abs_det=float(np.min(a[:, 2])) if len(a) else None,
                    maximum_adjoint_cond_inf=float(np.max(a[:, 3])) if len(a) else None)


@torch.no_grad()
def forward_tangents(model, u, directions, adjoint_slopes):
    """Three forward tangent recurrences along the already computed base path.

    No reverse-adjoint state or gradient enters the recurrence. The terminal
    derivative formula and basis/Jacobian functions are shared with production,
    so this is independent recursion agreement, not an independent code proof.
    """
    from utils.ODE_solver import terminal_length_gradient
    started = time.perf_counter()
    trajectory = model._trajectory
    z = torch.zeros((3, 2, model.n), dtype=torch.float64, device=u.device)
    trace = torch.empty((model.m, 8), dtype=torch.float64, device=u.device)
    for n in range(model.m):
        model.check_limit()
        midpoint = (trajectory[n]+trajectory[n+1])/2
        basis = model.basis(midpoint)
        jac = sum(uk*j for uk, j in zip(u[n], model.jacobian(midpoint)))
        a = -model.dt/2*jac
        a[0, 0] += 1
        a[1, 1] += 1
        determinant = a[0, 0]*a[1, 1]-a[0, 1]*a[1, 0]
        det, cond = matrix_stats(a, determinant)
        if bool(torch.any(torch.abs(determinant) < 1e-14)):
            raise RuntimeError('Accepted midpoint tangent matrix hits original determinant guard')
        force = sum(directions[:, n, k, None, None]*basis[k][None] for k in range(model.config['modes']))
        action = torch.stack((jac[0, 0]*z[:, 0]+jac[0, 1]*z[:, 1],
                              jac[1, 0]*z[:, 0]+jac[1, 1]*z[:, 1]), dim=1)
        rhs = z+model.dt/2*action+model.dt*force
        new = torch.stack(((a[1, 1]*rhs[:, 0]-a[0, 1]*rhs[:, 1])/determinant,
                           (-a[1, 0]*rhs[:, 0]+a[0, 0]*rhs[:, 1])/determinant), dim=1)
        res = torch.stack((a[0, 0]*new[:, 0]+a[0, 1]*new[:, 1]-rhs[:, 0],
                           a[1, 0]*new[:, 0]+a[1, 1]*new[:, 1]-rhs[:, 1]), dim=1)
        relative = torch.amax(torch.abs(res), dim=(1, 2))/torch.clamp(torch.amax(torch.abs(rhs), dim=(1, 2)), min=1)
        maxima = torch.amax(torch.abs(new), dim=(1, 2))
        trace[n] = torch.cat((det[None], cond[None], relative, maxima))
        z = new
        if n % 100 == 0 and not bool(torch.isfinite(z).all()):
            raise RuntimeError('Nonfinite forward tangent')
    if not bool(torch.isfinite(z).all()):
        raise RuntimeError('Nonfinite terminal tangent')
    terminal_terms = -terminal_length_gradient(trajectory[-1], model.epsilon)[None]*z
    penalty_terms = model.dt*(u@model.control_matrix)[None]*directions
    terminal = torch.sum(terminal_terms, dim=(1, 2))
    penalty = torch.sum(penalty_terms, dim=(1, 2))
    sums = torch.sum(torch.abs(terminal_terms), dim=(1, 2))+torch.sum(torch.abs(penalty_terms), dim=(1, 2))
    values = terminal+penalty
    rows = []
    for i in range(3):
        value, analytic = float(values[i]), float(adjoint_slopes[i])
        floor = 64*np.finfo(float).eps*(float(sums[i])+abs(analytic))
        tolerance = max(1e-8*max(1., abs(value), abs(analytic)), floor)
        rows.append(dict(direction=i, tangent_slope=value, adjoint_slope=analytic,
                         terminal_contribution=float(terminal[i]), penalty_contribution=float(penalty[i]),
                         absolute_summands=float(sums[i]), absolute_error=abs(value-analytic),
                         relative_error=abs(value-analytic)/max(1., abs(value), abs(analytic)),
                         cancellation_floor=floor, fixed_absolute_tolerance=tolerance,
                         diagnostic_pass=abs(value-analytic) <= tolerance))
    torch.cuda.synchronize()
    return dict(rows=rows, seconds=time.perf_counter()-started,
                accepted_midpoint_min_abs_det=float(torch.min(trace[:, 0])),
                accepted_midpoint_max_cond_inf=float(torch.max(trace[:, 1])),
                full_gradient_accuracy_claimed=False), dict(final_tangents=z.cpu().numpy(),
                    tangent_trace=trace.cpu().numpy(), tangent_terminal_terms=terminal.cpu().numpy(),
                    tangent_penalty_terms=penalty.cpu().numpy(), tangent_absolute_summands=sums.cpu().numpy())
