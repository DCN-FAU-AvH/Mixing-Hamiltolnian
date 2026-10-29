"""In-memory version of the reviewed matched-interface PR+ optimizer."""
import json
import time
import torch
from model_core import RunLimit
from utils.validated_midpoint import project, projected_residual

def prplus_direction(gradient, dt, previous_gradient=None, previous_direction=None,
                     restart_reason=None, descent_fraction=.01):
    """Unnormalized PR+ direction in the discrete L2 inner product.

    Only the trial step length normalizes this direction. Keeping the raw
    direction in the recurrence avoids mixing normalized and unnormalized PR
    vectors. The exact coordinate gradient is never clipped or overwritten.
    """
    gh = gradient / dt
    beta = 0.
    reason = restart_reason
    if reason is None and (previous_gradient is None or previous_direction is None):
        reason = "initial_or_resumed_direction"
    direction = -gh
    if reason is None:
        old_gh = previous_gradient / dt
        denominator = dt * torch.sum(old_gh * old_gh)
        if float(denominator) > 0 and torch.isfinite(denominator):
            beta = max(0., float(dt * torch.sum(gh * (gh - old_gh)) / denominator))
            direction = -gh + beta * previous_direction
            slope = dt * torch.sum(gh * direction)
            bound = -descent_fraction * dt * torch.sum(gh * gh)
            if not torch.isfinite(direction).all() or not torch.isfinite(slope) or slope > bound:
                direction, beta, reason = -gh, 0., "insufficient_descent"
        else:
            reason = "invalid_previous_gradient"
    return direction, dict(beta_prplus=beta, direction_restart=reason,
                           direction_L2_norm=float(torch.sqrt(dt * torch.sum(direction * direction))),
                           directional_derivative=float(torch.sum(gradient * direction)))


def normalized_trial_step(direction, dt, component_cap=None):
    eta = min(1e8, 1. / max(float(torch.sqrt(dt * torch.sum(direction * direction))), 1e-12))
    if component_cap is not None:
        maximum = float(torch.max(torch.abs(direction)))
        if maximum > 0:
            eta = min(eta, component_cap / maximum)
    return eta


def restarted_armijo(u, gradient, value, direction, objective, radius, dt,
                      initial_eta, c1, allow_gradient_restart, component_cap=None):
    """Projected actual-displacement Armijo for the explicitly selected new mode.

    A PR direction can fail after projection even when its unconstrained slope
    is negative. Restart once with the L2 gradient and a fresh normalized trial.
    Every accepted trial must produce an actual floating-point objective decrease.
    No step or objective stagnation is reported as stationarity.
    """
    eta = initial_eta
    p = direction
    gradient_direction = -gradient / dt
    used_gradient = bool(torch.equal(p, gradient_direction))
    stats = dict(backtracks=0, trial_objective_calls=0, line_search_restart=None)
    for attempt in range(2 if allow_gradient_restart and not used_gradient else 1):
        for _ in range(60):
            candidate = project(u + eta * p, radius, dt)
            displacement = candidate - u
            slope = torch.sum(gradient * displacement)
            if float(slope) >= 0 and allow_gradient_restart and not used_gradient:
                stats['line_search_restart'] = 'non_descent_after_projection'
                break
            if float(slope) < 0:
                try:
                    trial_value = objective(candidate, gradient=False)
                    stats['trial_objective_calls'] += 1
                except (RunLimit, InterruptedError, TimeoutError):
                    raise
                except RuntimeError:
                    trial_value = torch.tensor(float('inf'),device=u.device)
                if (torch.isfinite(trial_value) and trial_value < value
                        and trial_value <= value + c1 * slope):
                    stats.update(actual_displacement_slope=float(slope),
                                 actual_step_L2_norm=float(torch.sqrt(dt*torch.sum(displacement*displacement))),
                                 accepted_objective=float(trial_value), accepted_eta=eta)
                    return candidate, trial_value, eta, p, stats
            eta *= .5
            stats['backtracks'] += 1
        if allow_gradient_restart and not used_gradient:
            stats['line_search_restart'] = stats['line_search_restart'] or 'PR_backtracking_exhausted'
            p, used_gradient = gradient_direction, True
            eta = normalized_trial_step(p,dt,component_cap)
        else:
            break
    return None, None, eta, p, stats


@torch.no_grad()
def optimize(model, initial_u):
    """Run the reviewed matched PR+ policy and return its last committed state.

The conditional phase-60 restart discards only PR direction history in memory.
Already available objective, gradient, control and trajectory are retained.
The caller owns the absolute deadline, GPU setup and any final reporting.
"""
    radius, tolerance = model.radius, 1e-6
    component_cap, armijo_c = .5, 1e-8
    change_tolerance, change_patience, maxiter = 1e-6, 3, 1000
    u = project(initial_u, radius, model.dt)
    iteration, stability_count = 0, 0
    relative_change = None
    previous_gradient = previous_direction = None
    direction_restart = None
    eta = None
    restart_performed = False
    history = []
    started = time.monotonic()
    record = dict(status="INITIALIZING", iteration=0, objective=None,
                  projected_residual=None, stationarity_met=None, converged=False,
                  objective_change_relative=None, objective_stability_count=0,
                  initial_evaluation_complete=False, history=history,
                  conditional_iteration60_restart=False,
                  policy=dict(optimizer="raw_L2_PRplus_with_descent_safeguard",
                              step_policy="reset", trial_component_cap=component_cap,
                              armijo_constant=armijo_c,
                              projected_residual_tolerance=tolerance,
                              objective_change_tolerance=change_tolerance,
                              objective_change_patience=change_patience,
                              max_iterations=maxiter,
                              phase60_restart="PR history only, in memory; held J/g/trajectory retained"))
    try:
        j, grad = model.objective(u)
        record["initial_evaluation_complete"] = True
        while True:
            residual = projected_residual(u, grad, radius, model.dt)
            row = dict(iteration=iteration, objective=float(j),
                       projected_residual=residual,
                       elapsed_seconds=time.monotonic() - started,
                       previous_accepted_step=eta,
                       objective_stability_count=stability_count,
                       objective_change_relative=relative_change)
            history.append(row)
            record.update(row, status="RUNNING", stationarity_met=residual <= tolerance)
            # The former phase boundary checked these stops before resuming.
            if residual <= tolerance:
                record.update(status="CONVERGED", converged=True)
                print(json.dumps(row), flush=True)
                break
            if stability_count >= change_patience:
                record["status"] = "OBJECTIVE_STABILIZED"
                print(json.dumps(row), flush=True)
                break
            if iteration >= maxiter:
                record["status"] = "ITERATION_LIMIT_UNCONVERGED"
                print(json.dumps(row), flush=True)
                break
            model.check_limit()
            if iteration == 60 and not restart_performed:
                previous_gradient = previous_direction = None
                direction_restart = "resume_without_PR_history"
                restart_performed = True
                record["conditional_iteration60_restart"] = True
                row["in_memory_phase60_restart"] = True
            direction, direction_info = prplus_direction(
                grad, model.dt, previous_gradient, previous_direction, direction_restart)
            trial_eta = normalized_trial_step(direction, model.dt, component_cap)
            row.update(search_direction=direction_info, next_initial_trial_step=trial_eta)
            print(json.dumps(row), flush=True)
            candidate, candidate_j, trial_eta, direction, line_info = restarted_armijo(
                u, grad, j, direction, model.objective, radius, model.dt,
                trial_eta, armijo_c, allow_gradient_restart=True,
                component_cap=component_cap)
            row["line_search"] = line_info
            if candidate is None:
                stability_count, relative_change = 0, None
                record.update(status="LINE_SEARCH_FAILED_UNCONVERGED",
                              objective_stability_count=0, objective_change_relative=None)
                break
            # Same accepted-trajectory cache and original actual-displacement
            # Armijo recheck; a control is committed only after complete J/g.
            candidate_j, candidate_g = model.objective(candidate)
            committed_slope = torch.sum(grad * (candidate-u))
            if not (torch.isfinite(candidate_j) and candidate_j < j
                    and candidate_j <= j + armijo_c * committed_slope):
                stability_count, relative_change = 0, None
                record.update(status="LINE_SEARCH_FAILED_UNCONVERGED",
                              objective_stability_count=0, objective_change_relative=None,
                              message="Accepted trial failed the recomputed objective/gradient Armijo check")
                break
            strict_nonzero = bool(torch.isfinite(candidate_j) and candidate_j < j and torch.any(candidate != u))
            relative_change = float((j-candidate_j)/(1+torch.abs(candidate_j))) if strict_nonzero else None
            stability_count = (stability_count+1
                if strict_nonzero and relative_change <= change_tolerance else 0)
            previous_gradient, previous_direction = grad.clone(), direction.clone()
            direction_restart = None
            u, j, grad = candidate, candidate_j, candidate_g
            eta = trial_eta
            iteration += 1
    except (RunLimit, InterruptedError, TimeoutError) as exc:
        record.update(status="TIME_OR_SIGNAL_LIMIT_UNCONVERGED",
                      converged=False, message=str(exc))
    finally:
        record.update(iteration=iteration, elapsed_seconds=time.monotonic()-started)
    return u, record
