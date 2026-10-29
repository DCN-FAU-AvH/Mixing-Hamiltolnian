"""Original tangent recurrence with accepted DD-midpoint coefficients.

Only coefficient/terminal-derivative evaluation precision changes. Matrix
formulas, Q terms, reductions, residuals and acceptance thresholds are retained.
"""
import time
import numpy as np
import torch
from dd_model import matrix_stats

class Observer:
    def __init__(self,model):self.model=model
    def reset(self):self.model.reset_observations()
    @property
    def forward_count(self):return self.model.forward_count
    @property
    def reverse_count(self):return self.model.reverse_count
    @property
    def newton_checks(self):return self.model.newton_checks
    def payload(self):
        m=self.model
        return dict(forward_diagnostics=m.forward_rows.cpu().numpy(),adjoint_diagnostics=m.reverse_rows.cpu().numpy(),newton_checks=m.newton_checks.copy())
    def summary(self):
        m=self.model;a=self.payload();f=a['forward_diagnostics'][:m.forward_count];r=a['adjoint_diagnostics'][m.m-m.reverse_count:]
        return dict(forward_completed_intervals=m.forward_count,adjoint_completed_intervals=m.reverse_count,
            failure=m.failure,original_residual_criterion_satisfied=bool(len(f) and np.all(f[:,0]<=f[:,1])),
            maximum_forward_residual=float(np.max(f[:,0])) if len(f) else None,
            maximum_domain_excess=float(np.max(f[:,4])) if len(f) else None,
            maximum_adjoint_normalized_residual=float(np.max(r[:,1])) if len(r) else None,
            precision_scope='DD residual and carried state; FP64 matrix observations from DD-evaluated coefficients')

@torch.no_grad()
def forward_tangents(model, u, directions, adjoint_slopes):
    """Three forward tangent recurrences along the already computed base path.

    No reverse-adjoint state or gradient enters the recurrence. The terminal
    derivative formula and basis/Jacobian functions are shared with production,
    so this is independent recursion agreement, not an independent code proof.
    """
    started = time.perf_counter()
    trajectory = model._trajectory
    z = torch.zeros((3, 2, model.n), dtype=torch.float64, device=u.device)
    trace = torch.empty((model.m, 8), dtype=torch.float64, device=u.device)
    for n in range(model.m):
        model.check_limit()
        basis, jac = model.accepted_basis_jacobian(n)
        a = -model.dt/2*jac
        a[0, 0] += 1
        a[1, 1] += 1
        determinant = a[0, 0]*a[1, 1]-a[0, 1]*a[1, 0]
        det, cond = matrix_stats(a, determinant)
        if bool(torch.any(torch.abs(determinant) < 1e-14)):
            raise RuntimeError('Accepted midpoint tangent matrix hits original determinant guard')
        force = sum(directions[:, n, k, None, None]*basis[k][None] for k in range(2))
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
    terminal_terms = -model.terminal_gradient[None]*z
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
