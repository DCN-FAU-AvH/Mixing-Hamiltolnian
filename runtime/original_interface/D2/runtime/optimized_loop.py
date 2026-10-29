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
def optimize_cartesian(model, initial_u):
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


def polar_legacy_finite_scalar(value, label):
    """Surface evaluator failures; never turn nonfinite data into a legacy stop."""
    number = float(value)
    if not (float('-inf') < number < float('inf')):
        raise RuntimeError(f'Nonfinite {label} in legacy Polar policy')
    return number


def polar_legacy_cap(direction):
    """Original whole-vector scaling, retained inside the PR recurrence."""
    maximum = polar_legacy_finite_scalar(torch.max(torch.abs(direction)), 'direction maximum')
    if maximum > .5:
        direction = .5 * (direction / maximum)
    return direction


def polar_legacy_dot(left, right):
    # Preserve the original separate component reductions and their final sum.
    return (torch.sum(left[:, 0] * right[:, 0])
            + torch.sum(left[:, 1] * right[:, 1]))


def polar_legacy_prplus(new_gradient, old_gradient, used_direction):
    """Coordinate-gradient PR+ using the previously capped search direction."""
    denominator = (torch.sum(old_gradient[:, 0] ** 2)
                   + torch.sum(old_gradient[:, 1] ** 2))
    numerator = polar_legacy_dot(new_gradient, new_gradient - old_gradient)
    beta = max(0., polar_legacy_finite_scalar(numerator / (denominator + 1e-20), 'PR beta'))
    direction = torch.stack((-new_gradient[:, 0] + beta * used_direction[:, 0],
                             -new_gradient[:, 1] + beta * used_direction[:, 1]), dim=1)
    return polar_legacy_cap(direction), beta


def polar_legacy_direction(gradient, stored_direction, outer_iteration, stored_beta=0.):
    """Original restart at calls 11, 21, ... or a nonnegative g dot d."""
    direction = stored_direction
    periodic = outer_iteration > 1 and (outer_iteration - 1) % 10 == 0
    slope = polar_legacy_finite_scalar(polar_legacy_dot(gradient, direction), 'directional derivative')
    reason = None
    beta = stored_beta
    if slope >= 0. or periodic:
        direction = polar_legacy_cap(-gradient)
        reason = 'legacy_periodic_outer_restart' if periodic else 'legacy_non_descent'
        slope = polar_legacy_finite_scalar(polar_legacy_dot(gradient, direction), 'restarted slope')
        beta = 0.
    return direction, slope, dict(beta_prplus=beta, direction_restart=reason,
                                  periodic_outer_restart=periodic,
                                  directional_derivative=slope,
                                  gradient_convention='coordinate',
                                  recurrence_direction='whole-vector capped')


def polar_projected_armijo(u, gradient, value, direction, objective, check_limit,
                            radius, dt, initial_eta, c1=1e-4, stop_eta=1e-10):
    """Strict feasible Armijo, with at most one fresh-10 gradient retry.

    A value-only trial is provisional. Its complete finite J/g must pass the
    same actual-displacement test before this function returns a candidate.
    Runtime errors propagate; the caller invalidates any uncommitted cache.
    """
    gradient_direction = polar_legacy_cap(-gradient)
    initial_is_gradient = bool(torch.equal(direction, gradient_direction))
    retry_allowed = not (initial_is_gradient and initial_eta == 10.)
    stats = dict(backtracks=0, trial_objective_calls=0, complete_Jg_calls=0,
                 initial_eta=initial_eta, armijo_constant=c1,
                 tested_after_projection=True, fallback=False,
                 armijo_accepted=False, committed=False,
                 line_search_restart=None, fresh_gradient_retry_allowed=retry_allowed,
                 attempts=[])
    eta, used_direction = initial_eta, direction
    for attempt in range(2 if retry_allowed else 1):
        is_gradient = initial_is_gradient if attempt == 0 else True
        if attempt == 1:
            used_direction, eta = gradient_direction, 10.
            stats['line_search_restart'] = 'fresh_eta10_capped_coordinate_gradient'
        attempt_info = dict(attempt=attempt, initial_eta=eta,
                            direction_kind='capped_coordinate_gradient' if is_gradient else 'capped_coordinate_PRplus',
                            backtracks=0, trial_objective_calls=0, complete_Jg_calls=0,
                            accepted=False)
        stats['attempts'].append(attempt_info)
        while True:
            check_limit()
            trial = project(u + eta * used_direction, radius, dt)
            displacement = trial - u
            sigma = polar_legacy_dot(gradient, displacement)
            sigma_finite = bool(torch.isfinite(sigma))
            changed = not torch.equal(trial, u)
            if not changed:
                rejection = 'zero_projected_displacement'
            elif not sigma_finite:
                rejection = 'nonfinite_projected_slope'
            elif not bool(sigma < 0):
                rejection = 'non_descent_after_projection'
            else:
                trial_value = objective(trial, gradient=False)
                stats['trial_objective_calls'] += 1
                attempt_info['trial_objective_calls'] += 1
                check_limit()
                value_ok = bool(torch.isfinite(trial_value) and trial_value < value
                                and trial_value <= value + c1 * sigma)
                if value_ok:
                    candidate_value, candidate_gradient = objective(trial)
                    stats['complete_Jg_calls'] += 1
                    attempt_info['complete_Jg_calls'] += 1
                    check_limit()
                    gradient_finite = bool(torch.isfinite(candidate_gradient).all())
                    complete_ok = bool(torch.isfinite(candidate_value) and candidate_value < value
                                       and candidate_value <= value + c1 * sigma)
                    if gradient_finite and complete_ok:
                        check_limit()
                        stats.update(armijo_accepted=True, accepted_eta=eta,
                                     returned_eta=eta, accepted_objective=float(candidate_value),
                                     actual_displacement_slope=float(sigma),
                                     actual_step_L2_norm=float(torch.sqrt(dt*torch.sum(displacement*displacement))),
                                     control_changed=True, candidate_gradient_finite=True,
                                     complete_Jg_Armijo_rechecked=True,
                                     accepted_direction_kind=attempt_info['direction_kind'])
                        attempt_info.update(accepted=True, accepted_eta=eta)
                        return trial, candidate_value, candidate_gradient, eta, used_direction, stats
                    rejection = ('nonfinite_complete_gradient' if not gradient_finite
                                 else 'complete_Jg_Armijo_recheck_failed')
                else:
                    rejection = 'projected_trial_Armijo_failed'
            attempt_info.update(last_tested_eta=eta, last_rejection=rejection,
                                last_projected_slope=float(sigma) if sigma_finite else None)
            if eta < stop_eta:
                attempt_info['exhausted_below_eta_threshold'] = True
                break
            eta *= .5
            stats['backtracks'] += 1
            attempt_info['backtracks'] += 1
    stats.update(accepted_eta=None, returned_eta=None, last_trial_eta=eta,
                 failure_reason=stats['attempts'][-1]['last_rejection'])
    return None, None, None, eta, used_direction, stats


@torch.no_grad()
def optimize_polar_safeguarded(model, initial_u):
    """Capped coordinate PR+ with feasible descent and stationarity-only success.

    The old recurrence, regular step memory and periodic restart are retained.
    Rejected trials cannot overwrite the held committed u/J/g/PR/eta state.
    Objective changes are diagnostics and never terminate this optimizer.
    """
    radius, residual_tolerance, maxiter = model.radius, 1e-6, 1000
    u = project(initial_u, radius, model.dt)
    outer_iterations = outer_attempts = accepted_trials = accepted_updates = 0
    accepted_eta = relative_change = last_result = None
    periodic_restart_count = fresh_gradient_restart_count = 0
    history = []
    started = time.monotonic()
    record = dict(status='INITIALIZING', iteration=0, outer_iterations=0,
                  outer_attempts=0, accepted_trials=0, accepted_updates=0,
                  fallback_count=0, line_search_failures=0,
                  iteration_semantics='completed committed outer updates; failed attempts are counted separately',
                  objective=None, projected_residual=None, stationarity_met=False,
                  converged=False, objective_change_relative=None, objective_stability_count=0,
                  initial_evaluation_complete=False, history=history,
                  conditional_iteration60_restart=False, periodic_PR_restart_count=0,
                  successful_fresh_gradient_restarts=0,
                  returned_eta=None, previous_accepted_step=None,
                  policy=dict(optimizer='safeguarded_coordinate_PRplus_with_direction_cap',
                              recurrence_source='code/Mixing-Hamiltolnian/utils/FONC_polar.py',
                              step_policy='accepted_eta_memory_with_one_fresh10_gradient_retry',
                              coordinate_direction_component_cap=.5,
                              maximum_unprojected_trial_component=5.,
                              initial_eta=10., eta_growth_factor=2., eta_cap=10.,
                              eta_backtrack_factor=.5, unsuccessful_eta_threshold=1e-10,
                              fresh_gradient_retry_eta=10., maximum_gradient_retries=1,
                              retry_even_if_initial_gradient='yes when initial eta<10; no duplicate at eta10',
                              armijo_constant=1e-4, armijo_strict_decrease_required=True,
                              acceptance='project first; finite g dot actual displacement<0; strict descent and Armijo; full finite J/g recheck before commit',
                              recurrence='coordinate PR+ with actually used capped direction and denominator +1e-20',
                              restart='nonnegative raw slope or outer calls 11,21,...; cap -g; one fresh10 gradient retry on projected search failure',
                              failure_fallback='none; return last committed controls with UNCONVERGED status',
                              objective_change_role='diagnostic only; no change-based stopping',
                              projected_residual_tolerance=residual_tolerance,
                              projected_residual_role='finite residual at or below tolerance is the only success stop',
                              stationarity_scope='discrete constrained first-order condition, not global optimality',
                              max_iterations=maxiter, phase60_restart='disabled'))
    try:
        j, grad = model.objective(u)
        polar_legacy_finite_scalar(j, 'initial objective')
        if not bool(torch.isfinite(grad).all()):
            raise RuntimeError('Nonfinite initial gradient in safeguarded Polar policy')
        direction, direction_beta = polar_legacy_cap(-grad), 0.
        record['initial_evaluation_complete'] = True
        while True:
            residual = projected_residual(u, grad, radius, model.dt)
            residual_finite = float('-inf') < residual < float('inf')
            stationarity_met = residual_finite and residual <= residual_tolerance
            row = dict(iteration=outer_iterations, outer_iterations=outer_iterations,
                       outer_attempts=outer_attempts, accepted_trials=accepted_trials,
                       accepted_updates=accepted_updates, fallback_count=0, objective=float(j),
                       projected_residual=residual, projected_residual_finite=residual_finite,
                       elapsed_seconds=time.monotonic()-started,
                       previous_accepted_step=accepted_eta, returned_eta=accepted_eta,
                       objective_change_relative=relative_change,
                       objective_change_defined=relative_change is not None,
                       objective_stability_count=0, previous_outer_result=last_result,
                       periodic_PR_restart_before_direction=False)
            history.append(row)
            record.update(row, status='RUNNING', stationarity_met=stationarity_met, converged=False)
            if stationarity_met:
                record.update(status='CONVERGED', converged=True)
                print(json.dumps(row), flush=True)
                break
            if not residual_finite:
                model.invalidate_cache()
                record['status'] = 'NONFINITE_PROJECTED_RESIDUAL_UNCONVERGED'
                print(json.dumps(row), flush=True)
                break
            if outer_iterations >= maxiter:
                record['status'] = 'ITERATION_LIMIT_UNCONVERGED'
                print(json.dumps(row), flush=True)
                break
            model.check_limit()
            used_direction, slope, direction_info = polar_legacy_direction(
                grad, direction, outer_iterations + 1, direction_beta)
            periodic = direction_info['periodic_outer_restart']
            row['periodic_PR_restart_before_direction'] = periodic
            initial_eta = 10. if accepted_eta is None else min(2. * accepted_eta, 10.)
            outer_attempts += 1
            row.update(search_direction=direction_info, next_initial_trial_step=initial_eta,
                       next_outer_iteration=outer_iterations + 1, outer_attempts=outer_attempts)
            candidate, candidate_j, candidate_g, trial_eta, actual_direction, line_info = polar_projected_armijo(
                u, grad, j, used_direction, model.objective, model.check_limit,
                radius, model.dt, initial_eta)
            row['line_search'] = line_info
            model.check_limit()
            if candidate is None:
                model.invalidate_cache()
                record.update(status='LINE_SEARCH_FAILED_UNCONVERGED', line_search_failures=1,
                              last_trial_eta=trial_eta, failure_reason=line_info['failure_reason'])
                print(json.dumps(row), flush=True)
                break
            # Complete J/g, finite gradient and projected Armijo have passed.
            # Build the next PR state before atomically committing any fields.
            next_direction, next_beta = polar_legacy_prplus(candidate_g, grad, actual_direction)
            change = abs(float(candidate_j)-float(j)) / (1.+abs(float(candidate_j)))
            model.check_limit()
            u, j, grad = candidate, candidate_j, candidate_g
            direction, direction_beta = next_direction, next_beta
            accepted_eta, relative_change = trial_eta, change
            outer_iterations += 1
            accepted_trials += 1
            accepted_updates += 1
            periodic_restart_count += int(periodic)
            fresh_gradient_restart_count += int(line_info['line_search_restart'] is not None)
            record['periodic_PR_restart_count'] = periodic_restart_count
            record['successful_fresh_gradient_restarts'] = fresh_gradient_restart_count
            line_info['committed'] = True
            last_result = 'PROJECTED_ARMIJO_COMMITTED'
            print(json.dumps(row), flush=True)
    except (RunLimit, InterruptedError, TimeoutError) as exc:
        model.invalidate_cache()
        record.update(status='TIME_OR_SIGNAL_LIMIT_UNCONVERGED',
                      converged=False, stationarity_met=False, message=str(exc))
    except BaseException:
        model.invalidate_cache()
        raise
    finally:
        record.update(iteration=outer_iterations, outer_iterations=outer_iterations,
                      outer_attempts=outer_attempts, accepted_trials=accepted_trials,
                      accepted_updates=accepted_updates, fallback_count=0,
                      returned_eta=accepted_eta, previous_accepted_step=accepted_eta,
                      elapsed_seconds=time.monotonic()-started)
    return u, record


def optimize(model, initial_u):
    """Use the safeguarded coordinate policy only for Polar D1/D2."""
    if model.config['polar']:
        return optimize_polar_safeguarded(model, initial_u)
    return optimize_cartesian(model, initial_u)
