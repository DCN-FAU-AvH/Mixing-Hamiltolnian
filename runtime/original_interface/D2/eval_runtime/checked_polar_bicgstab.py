"""Review-gated, exact rho/denominator polar CN repair; no equation/tolerance/cap change.

The first attempt is a mechanically observed original recurrence. Only a finite
failed true residual after exact rho or denominator zero permits restarting current x,
with the remaining attempted-iteration budget. Ordinary successes add no snapshots.
"""
import ast
from copy import deepcopy
import hashlib
import inspect
import json
import math
import textwrap
import time
import torch

REPAIR_REVIEW_READY = True
ORIGINAL_FUNCTION_AST_SHA256 = '8bc1b78f56b8489ea826960a8493c6a537216224b0f965094a34c86714152096'


def _started(progress, iteration):
    progress['iterations_started'] = iteration
    progress['iteration_in_progress'] = True


def _finished(progress, reason):
    progress['reason'] = reason
    progress['iterations_completed'] = progress['iterations_started']
    progress['iteration_in_progress'] = False
    if reason != 'zero_rhs':
        progress['iteration_branch_counts'][reason] = progress['iteration_branch_counts'].get(reason, 0) + 1


def original_attempt(matvec, b, x0, tol, maxiter, progress):
    device = b.device
    dtype = b.dtype
    nrm_b = torch.linalg.norm(b)
    if nrm_b == 0:
        _finished(progress, 'zero_rhs')
        return torch.zeros_like(b), 0, 0.0

    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    r_hat = r.clone()

    rho_old = torch.tensor(1.0, device=device, dtype=dtype)
    alpha = torch.tensor(1.0, device=device, dtype=dtype)
    omega = torch.tensor(1.0, device=device, dtype=dtype)

    v = torch.zeros_like(b)
    p = torch.zeros_like(b)

    for it in range(1, maxiter + 1):
        _started(progress, it)
        rho_new = torch.dot(r_hat, r)
        if rho_new == 0:
            _finished(progress, 'rho_new_exact_zero')
            break
        beta = (rho_new / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = matvec(p)
        denom = torch.dot(r_hat, v)
        if denom == 0:
            _finished(progress, 'denom_exact_zero')
            break
        alpha = rho_new / denom
        s = r - alpha * v
        # Early convergence
        if torch.linalg.norm(s) / nrm_b < tol:
            x = x + alpha * p
            rel = (torch.linalg.norm(b - matvec(x)) / nrm_b).item()
            _finished(progress, 'early_s_convergence')
            return x, it, rel
        t = matvec(s)
        t_dot_t = torch.dot(t, t)
        if t_dot_t == 0:
            _finished(progress, 't_dot_t_exact_zero')
            break
        omega = torch.dot(t, s) / t_dot_t
        x = x + alpha * p + omega * s
        r = s - omega * t
        rel = (torch.linalg.norm(r) / nrm_b).item()
        if rel < tol:
            _finished(progress, 'recursive_r_convergence')
            return x, it, rel
        if omega == 0:
            _finished(progress, 'omega_exact_zero')
            break
        rho_old = rho_new
        _finished(progress, 'continue')

    rel = (torch.linalg.norm(b - matvec(x)) / nrm_b).item()
    return x, maxiter, rel

class PolarTransportSolveError(RuntimeError):
    def __init__(self, message, diagnostics, finite_fields=None):
        self.diagnostics = deepcopy(diagnostics)
        self.finite_fields = finite_fields or {}
        super().__init__(message)


def _ast_fingerprint(node):
    # Python 3.12 added an empty type_params field to non-generic functions.
    # Normalize only that absent/empty representation, never code semantics.
    def canonical(value):
        if isinstance(value, ast.AST):
            return [type(value).__name__, [[key, canonical(child)] for key, child in ast.iter_fields(value)
                    if not (key == 'type_params' and child == [])]]
        if isinstance(value, list):return [canonical(child) for child in value]
        return value
    return hashlib.sha256(json.dumps(canonical(node),separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def _bind_original(original_bicgstab):
    source = ast.parse(textwrap.dedent(inspect.getsource(original_bicgstab)))
    node = next(n for n in source.body if isinstance(n, ast.FunctionDef))
    digest = _ast_fingerprint(node)
    if digest != ORIGINAL_FUNCTION_AST_SHA256:
        raise ValueError('Unreviewed original BiCGSTAB callable; source identity mismatch')


def checked_bicgstab(original_bicgstab, observer=None, failure_observer=None):
    """Compatible factory and (x, original_marker, original_reported) return.

    The marker is always the last attempt's original marker, not accumulated
    work. Every attempt's actual starts, completed rounds, branch counts,
    original marker, action starts/completions and true guard are recorded.
    Existing scalar success/failure and finite failure-array observers remain.
    No callback or tensor cloning occurs inside an ordinary iteration. Only
    calls that restart retain endpoint arrays in last_restart_fields, aligned
    with last_restart_records, for the existing outer observer to archive.
    """
    if not REPAIR_REVIEW_READY:
        raise RuntimeError('CN repair source and return review gate is closed')
    _bind_original(original_bicgstab)

    def solve(matvec, b, x0=None, tol=1e-10, maxiter=200):
        started = time.perf_counter()
        info = dict(requested_tolerance=None, requested_cap=maxiter,
                    recurrence_matvec_calls=0, recurrence_matvec_completed=0,
                    verification_matvec_calls=0, verification_matvec_completed=0,
                    returned_iteration_marker=None, returned_iteration_marker_scope='LAST_ATTEMPT_ORIGINAL_MARKER',
                    actual_iterations_known=True, actual_iterations_started=0, actual_iterations_completed=0,
                    attempts=[], restarts=0, restart_policy='FAILED_TRUE_GUARD_AND_EXACT_RHO_OR_DENOM_ZERO_ONLY',
                    retained_restart_endpoint_count=0, original_x0_was_none=x0 is None,
                    wall_seconds_scope='SOLVE_THROUGH_ENDPOINT_SNAPSHOTS_BEFORE_OBSERVERS',
                    completed=False, bounded_search_completed=False, last_completed_guard_attempt=None,
                    residual_record_scope='LAST_COMPLETED_GUARD_ONLY', failed_fields_scope='ORIGINAL_INPUTS_ONLY',
                    reported_relative_residual=None, actual_relative_residual=None,
                    actual_absolute_residual=None, rhs_is_exactly_zero=None,
                    rhs_scale=None, rhs_scaled_L2_norm=None, actual_rhs_L2_norm=None,
                    rhs_norm_overflow=False, residual_is_exactly_zero=None,
                    residual_scale=None, residual_scaled_L2_norm=None,
                    phase='INPUT_VALIDATION', status='STARTED')
        fields = {'b': b, 'x0': x0}
        active = None
        solve.last_diagnostics = deepcopy(info)
        solve.last_failed_fields = {}
        solve.last_restart_fields = []
        solve.last_restart_records = []
        restart_inputs = {}

        def update_progress():
            if active is not None:
                info['actual_iterations_started'] = active['iteration_offset'] + active['iterations_started']
                info['actual_iterations_completed'] = active['completed_iteration_offset'] + active['iterations_completed']
                active['recurrence_matvec_calls'] = info['recurrence_matvec_calls'] - active['recurrence_action_offset']
                active['recurrence_matvec_completed'] = info['recurrence_matvec_completed'] - active['recurrence_action_offset']
                active['verification_matvec_calls'] = info['verification_matvec_calls'] - active['guard_action_offset']
                active['verification_matvec_completed'] = info['verification_matvec_completed'] - active['guard_action_offset']

        def fail(message, cause=None):
            update_progress()
            info.update(status='FAILED_TRUE_RESIDUAL_GUARD', failure_reason=message, wall_seconds=time.perf_counter()-started)
            if cause is not None:
                info['original_exception'] = type(cause).__name__ + ': ' + str(cause)
            finite = {}
            for name, value in fields.items():
                if isinstance(value, torch.Tensor) and value.device.type != 'meta':
                    try:
                        if bool(torch.isfinite(value).all()):
                            finite[name] = value.detach().clone()
                    except Exception:
                        pass
            info['saved_finite_field_names'] = sorted(finite)
            info['wall_seconds'] = time.perf_counter()-started
            observation_errors = []
            if failure_observer is not None:
                try:
                    failure_observer(deepcopy(info), finite)
                except Exception as exc:
                    observation_errors.append('failure_observer: ' + repr(exc))
            if observer is not None:
                try:
                    observer(deepcopy(info))
                except Exception as exc:
                    observation_errors.append('observer: ' + repr(exc))
            if observation_errors:
                info['observation_errors'] = observation_errors
            solve.last_diagnostics = deepcopy(info)
            solve.last_failed_fields = finite
            error = PolarTransportSolveError(message, info, finite)
            if cause is not None:
                raise error from cause
            raise error

        def retain_endpoint(role, attempt_x0):
            """Rare-call endpoint evidence; no recurrence state or replay."""
            try:
                if not restart_inputs:
                    restart_inputs['b'] = b.detach().clone()
                    restart_inputs['x0'] = (x0.detach().clone() if x0 is not None else torch.zeros_like(b))
                saved = dict(restart_inputs,
                    attempt_x0=attempt_x0.detach().clone() if attempt_x0 is not None else torch.zeros_like(b),
                    x=fields['x'].detach().clone(), Ax=fields['Ax'].detach().clone(), residual=fields['residual'].detach().clone())
                active['retained_endpoint_role'] = role
                active['retained_endpoint_index'] = len(solve.last_restart_fields)
                solve.last_restart_fields.append(saved)
                solve.last_restart_records.append(deepcopy(active))
                info['retained_restart_endpoint_count'] = len(solve.last_restart_fields)
            except Exception as exc:
                info['phase'] = 'RESTART_EVIDENCE'
                fail('Restart endpoint evidence preparation raised', exc)

        try:
            requested_tol = float(tol)
        except (TypeError, ValueError, OverflowError) as exc:
            fail('Invalid original tolerance', exc)
        info['requested_tolerance'] = requested_tol if math.isfinite(requested_tol) else None
        if not math.isfinite(requested_tol) or requested_tol <= 0 or type(maxiter) is not int or maxiter < 0:
            fail('Invalid original tolerance/cap')
        if (not isinstance(b, torch.Tensor) or b.dtype != torch.float64 or b.ndim != 1
                or b.numel() == 0 or b.device.type == 'meta' or not bool(torch.isfinite(b).all())):
            fail('Expected nonempty finite original float64 RHS')
        if x0 is not None and (not isinstance(x0, torch.Tensor) or x0.shape != b.shape
                or x0.dtype != b.dtype or x0.device != b.device or not bool(torch.isfinite(x0).all())):
            fail('Nonfinite or incompatible original initial iterate')
        rhs_scale = float(b.abs().max())
        rhs_scaled_norm = float(torch.linalg.vector_norm(b/rhs_scale)) if rhs_scale else 0.
        rhs_norm = rhs_scale*rhs_scaled_norm
        info.update(rhs_is_exactly_zero=rhs_scale == 0., rhs_scale=rhs_scale,
                    rhs_scaled_L2_norm=rhs_scaled_norm,
                    actual_rhs_L2_norm=rhs_norm if math.isfinite(rhs_norm) else None,
                    rhs_norm_overflow=not math.isfinite(rhs_norm))

        def counted(x):
            info['recurrence_matvec_calls'] += 1
            result = matvec(x)
            info['recurrence_matvec_completed'] += 1
            return result

        current_x = x0
        while True:
            offset = info['actual_iterations_started']
            remaining = maxiter-offset
            active = dict(attempt=len(info['attempts'])+1, iteration_offset=offset,
                          completed_iteration_offset=info['actual_iterations_completed'], remaining_budget=remaining,
                          iterations_started=0, iterations_completed=0, iteration_in_progress=False,
                          reason='budget_exhausted', iteration_branch_counts={}, completed=False, guard_evaluated=False,
                          recurrence_action_offset=info['recurrence_matvec_calls'], guard_action_offset=info['verification_matvec_calls'],
                          restart_authorized=False, restart_performed=False)
            info['attempts'].append(active)
            info['phase'] = 'ORIGINAL_SOLVER'
            try:
                x, iters, reported = original_attempt(counted, b, current_x, tol, remaining, active)
            except Exception as exc:
                # The interrupted attempt did not return current Krylov x; only
                # original inputs or previous completed endpoint fields survive.
                info['failed_fields_scope'] = 'ORIGINAL_INPUTS_OR_PREVIOUS_COMPLETED_ATTEMPT_ONLY'
                fail('Original polar BiCGSTAB attempt raised before returning', exc)
            update_progress()
            if active['reason'] == 'continue':
                active['reason'] = 'budget_exhausted'
            fields.pop('Ax', None)
            fields.pop('residual', None)
            fields['x'] = x
            info['failed_fields_scope'] = 'CURRENT_ATTEMPT_RETURN_OR_GUARD_FIELDS'
            info['returned_iteration_marker'] = int(iters)
            info['reported_relative_residual'] = float(reported) if math.isfinite(float(reported)) else None
            active.update(original_return_marker=int(iters), original_reported_residual=info['reported_relative_residual'])
            info['phase'] = 'RETURN_VALIDATION'
            if (not isinstance(x, torch.Tensor) or x.shape != b.shape or x.dtype != b.dtype
                    or x.device != b.device or not bool(torch.isfinite(x).all())):
                fail('Nonfinite or incompatible original BiCGSTAB solution')
            info['phase'] = 'ACTUAL_RESIDUAL'
            info['verification_matvec_calls'] += 1
            try:
                Ax = matvec(x)
                info['verification_matvec_completed'] += 1
            except Exception as exc:
                fail('Verification matvec raised', exc)
            fields['Ax'] = Ax
            if (not isinstance(Ax, torch.Tensor) or Ax.shape != b.shape or Ax.dtype != b.dtype
                    or Ax.device != b.device or not bool(torch.isfinite(Ax).all())):
                fail('Nonfinite or incompatible actual operator value')
            residual = b-Ax
            fields['residual'] = residual
            if not bool(torch.isfinite(residual).all()):
                fail('Nonfinite actual equation residual')
            residual_scale = float(residual.abs().max())
            residual_scaled_norm = float(torch.linalg.vector_norm(residual/residual_scale)) if residual_scale else 0.
            absolute = residual_scale*residual_scaled_norm
            residual_zero = bool(torch.count_nonzero(residual) == 0)
            info.update(actual_absolute_residual=absolute if math.isfinite(absolute) else None,
                        residual_is_exactly_zero=residual_zero, residual_scale=residual_scale,
                        residual_scaled_L2_norm=residual_scaled_norm)
            if rhs_scale:
                relative = float(torch.linalg.vector_norm(residual/rhs_scale)/rhs_scaled_norm)
                info['actual_relative_residual'] = relative if math.isfinite(relative) else None
                okay = math.isfinite(relative) and relative <= requested_tol
            else:
                okay = residual_zero
            update_progress()
            info['last_completed_guard_attempt'] = active['attempt']
            active.update(completed=True, guard_evaluated=True, passed_true_residual=okay,
                          actual_relative_residual=info['actual_relative_residual'],
                          actual_absolute_residual=info['actual_absolute_residual'],
                          rhs_is_exactly_zero=info['rhs_is_exactly_zero'],
                          residual_is_exactly_zero=residual_zero,
                          global_iterations_started=info['actual_iterations_started'],
                          global_iterations_completed=info['actual_iterations_completed'])
            if okay:
                if info['restarts']:
                    retain_endpoint('FINAL_STRICT_PASS_AFTER_RESTART', current_x)
                info.update(status='SOLVED_TRUE_RESIDUAL', phase='COMPLETED', completed=True, bounded_search_completed=True,
                            wall_seconds=time.perf_counter()-started,
                            result_kind='ORIGINAL_STRICT_PASS' if len(info['attempts'])==1 else 'EXACT_BREAKDOWN_RESTART_STRICT_PASS')
                solve.last_diagnostics = deepcopy(info)
                if observer is not None:
                    observer(deepcopy(info))
                return x, iters, reported
            if active['reason'] not in ('denom_exact_zero', 'rho_new_exact_zero') or info['actual_iterations_started'] >= maxiter:
                if info['restarts']:
                    retain_endpoint('FINAL_FAILED_GUARD_AFTER_RESTART', current_x)
                info['bounded_search_completed'] = True
                info['bounded_failure_reason'] = 'SHARED_BUDGET_EXHAUSTED' if info['actual_iterations_started'] >= maxiter else 'NO_AUTHORIZED_RESTART'
                fail('Original polar CN solve did not meet its requested actual residual criterion')
            active['restart_authorized'] = True
            retain_endpoint('FAILED_GUARD_BEFORE_AUTHORIZED_RESTART', current_x)
            active['restart_performed'] = True
            solve.last_restart_records[-1]['restart_performed'] = True
            info['restarts'] += 1
            # Next original attempt clones this same x, recomputes b-A*x,
            # sets r_hat=r and resets rho_old/alpha/omega=1 and p=v=0.
            current_x = x

    solve.last_diagnostics = None
    solve.last_failed_fields = {}
    solve.last_restart_fields = []
    solve.last_restart_records = []
    return solve
