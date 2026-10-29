"""Isolated original-length optimizer; no dynamics or objective is defined here.

Model protocol: dt, radius, objective(u, gradient=True)->(J, coordinate_g),
objective(u, gradient=False)->J; optional check_limit() and invalidate_cache().
All controls/derivatives are floating-point torch tensors on the caller's device.
"""
from dataclasses import asdict, dataclass
import copy
import math
import struct
import time
import torch

ARMIJO_C1 = 1e-4
RESIDUAL_TOLERANCE = 1e-6


@dataclass(frozen=True)
class OptimizerConfig:
    mode: str = "manuscript_pr"  # or manuscript_pg, legacy_equivalent
    max_updates: int = 20
    time_budget_seconds: float = 300.0
    initial_origin: str = "provided_initial_control"
    step_policy: str = "l2_step_memory"  # also l2_step_memory_all, normalized_reset; ignored by legacy
    initial_trial_l2: float = 0.1
    trial_component_bound: float = 0.5
    step_growth: float = 2.0
    max_backtracks: int = 60
    maximum_eta: float = 1e8

    def validate(self):
        if self.mode not in {"manuscript_pr", "manuscript_pg", "legacy_equivalent"}:
            raise ValueError("Unknown optimizer mode")
        if self.step_policy not in {"l2_step_memory", "l2_step_memory_all", "normalized_reset"}:
            raise ValueError("Unknown step policy")
        if not isinstance(self.max_updates, int) or self.max_updates < 0:
            raise ValueError("max_updates must be a nonnegative integer")
        if not isinstance(self.max_backtracks, int) or self.max_backtracks < 0:
            raise ValueError("max_backtracks must be a nonnegative integer")
        for name in ("time_budget_seconds", "initial_trial_l2", "trial_component_bound", "step_growth", "maximum_eta"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be positive and finite")
        if self.mode == "legacy_equivalent" and self.max_backtracks < 40:
            raise ValueError("Legacy reference needs >=40 backtracks to retain its eta threshold")


class _BudgetLimit(Exception):
    pass


class _CallbackFailure(Exception):
    pass


class _ResumeRejected(Exception):
    pass


def _same_tensor_bits(left, right):
    return (isinstance(left,torch.Tensor) and isinstance(right,torch.Tensor)
            and left.shape==right.shape and left.dtype==right.dtype and left.device==right.device
            and torch.equal(left.detach().contiguous().reshape(-1).view(torch.uint8),
                            right.detach().contiguous().reshape(-1).view(torch.uint8)))


def _same_scalar_bits(left, right):
    return struct.pack('!d',float(left)) == struct.pack('!d',float(right))


def l2_norm(x, dt):
    return float(torch.sqrt(dt * torch.sum(x * x)))


def project(x, radius, dt):
    n = l2_norm(x, dt)
    return x * (radius / n) if n > radius else x


def projected_residual(u, coordinate_gradient, radius, dt):
    return l2_norm(u - project(u - coordinate_gradient / dt, radius, dt), dt) / max(1.0, l2_norm(u, dt))


def _dot(x, y, legacy=False):
    if legacy:
        return torch.sum(x[:, 0] * y[:, 0]) + torch.sum(x[:, 1] * y[:, 1])
    return torch.sum(x * y)


def _cap(x):
    largest = _finite_scalar(torch.max(torch.abs(x)), "direction maximum")
    return .5 * (x / largest) if largest > .5 else x


def _finite_scalar(value, label):
    result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite " + label)
    return result


def _checked_gradient(g, u):
    if not isinstance(g, torch.Tensor) or g.shape != u.shape or g.dtype != u.dtype or g.device != u.device:
        raise ValueError("Objective must return coordinate gradient matching control tensor")
    if not bool(torch.isfinite(g).all()):
        raise FloatingPointError("Nonfinite coordinate gradient")


def _next_direction(new_g, old_g, actually_used, dt, config):
    """Store raw L2 direction in manuscript modes; cap-memory only in legacy."""
    if config.mode == "legacy_equivalent":
        denominator = torch.sum(old_g[:, 0] ** 2) + torch.sum(old_g[:, 1] ** 2)
        beta = max(0., _finite_scalar(_dot(new_g, new_g-old_g, True) / (denominator+1e-20), "PR beta"))
        direction = torch.stack((-new_g[:, 0]+beta*actually_used[:, 0], -new_g[:, 1]+beta*actually_used[:, 1]), dim=1)
        return _cap(direction), beta, None
    G, old_G = new_g / dt, old_g / dt
    beta = 0.
    # PG is a selected mode, not a restart event: retain its accepted-step memory.
    reason = None
    if config.mode == "manuscript_pr":
        denominator = dt * torch.sum(old_G * old_G)
        if float(denominator) > 0 and bool(torch.isfinite(denominator)):
            beta = max(0., _finite_scalar(dt * torch.sum(G*(G-old_G)) / denominator, "PR beta"))
        else:
            reason = "invalid_previous_gradient"
    direction = -G + beta * actually_used
    if not bool(torch.isfinite(direction).all()):
        direction, beta, reason = -G, 0., "nonfinite_PR_direction"
    if float(_dot(new_g, direction)) >= 0:
        direction, beta, reason = -G, 0., "non_descent_raw_direction"
    return direction, beta, reason


def _trial_eta(direction, dt, config, previous_step_l2=None, restarted=False):
    target = config.initial_trial_l2
    remember = config.step_policy == "l2_step_memory_all" or (config.step_policy == "l2_step_memory" and not restarted)
    if remember and previous_step_l2 is not None:
        target = min(target, config.step_growth * previous_step_l2)
    n, largest = l2_norm(direction, dt), float(torch.max(torch.abs(direction)))
    if n == 0 or largest == 0:
        return 0.
    return min(config.maximum_eta, target/n, config.trial_component_bound/largest)


@torch.no_grad()
def optimize(model, u0, config=None, callback=None, *, initial_state=None, initial_history=None):
    """Return (control, history, state), retaining the last committed state.

    callback(control, history, state) receives independent snapshots at the
    initial evaluation, every commit, and stop. It must not call model.objective
    or alter the model. Tensor state can be serialized with torch.save. Starting
    from a supplied terminal control deliberately discards unavailable PR state.
    Budgets are checked around model calls; model.check_limit may check within.
    Unexpected evaluator errors are recorded and returned, never accepted.
    Full-state resume requires initial_state['control'] plus the saved g/d and
    scalar state, and the complete initial_history. It recomputes J/g and checks
    exact bits before continuing. max_updates is additional updates this call.
    """
    config = OptimizerConfig() if config is None else (OptimizerConfig(**config) if isinstance(config, dict) else config)
    config.validate()
    dt, radius = float(model.dt), float(model.radius)
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Model dt and radius must be positive and finite")
    if not isinstance(u0, torch.Tensor) or not torch.is_floating_point(u0) or not bool(torch.isfinite(u0).all()):
        raise ValueError("u0 must be a finite floating-point tensor")
    if config.mode == "legacy_equivalent" and (u0.ndim != 2 or u0.shape[1] != 2):
        raise ValueError("Legacy equivalent mode requires (steps,2) controls")
    legacy = config.mode == "legacy_equivalent"
    start = time.monotonic()
    resuming = initial_state is not None
    if not resuming and initial_history is not None:
        raise ValueError('initial_history requires initial_state')
    u = u0.detach().clone() if resuming else project(u0.detach().clone(), radius, dt).clone()
    j = g = direction = None
    beta, direction_restart = 0., "initial_without_PR_history"
    accepted_eta = previous_step_l2 = None
    updates = resume_start_updates = 0
    prior_elapsed = 0.
    resume_verified = False
    resume_validation = None
    history = []
    counts = dict(value_calls=0, gradient_calls=0, backtracks=0, gradient_retries=0,
                  resume_validation_gradient_calls=0)
    status, error, current_attempt = "INITIALIZING", None, None

    def check_limit():
        if time.monotonic()-start >= config.time_budget_seconds:
            raise _BudgetLimit("Optimizer time budget reached")
        fn = getattr(model, "check_limit", None)
        if fn is not None:
            fn()

    def evaluate(x, gradient, resume_validation_call=False):
        check_limit()
        counts["gradient_calls" if gradient else "value_calls"] += 1
        if resume_validation_call:
            counts['resume_validation_gradient_calls'] += 1
        result = model.objective(x, gradient=gradient)
        check_limit()
        return result

    def state_snapshot(event):
        return dict(status=status, event=event, mode=config.mode, config=asdict(config),
                    accepted_updates=updates, updates_this_call=updates-resume_start_updates,
                    resume_start_updates=resume_start_updates, objective=None if j is None else float(j),
                    projected_residual=None if g is None else projected_residual(u,g,radius,dt),
                    stationarity_met=status=="CONVERGED", converged=status=="CONVERGED",
                    elapsed_seconds=prior_elapsed+time.monotonic()-start,
                    invocation_elapsed_seconds=time.monotonic()-start, initial_origin=config.initial_origin,
                    resumed_with_PR_history=resume_verified,
                    initial_restart="restored_full_PR_state" if resume_verified else ("resume_rejected_or_unverified" if resuming else "provided_control_without_PR_history"),
                    resume_validation=copy.deepcopy(resume_validation), resume_schema_version=1,
                    control=u.clone(),
                    coordinate_gradient=None if g is None else g.clone(),
                    stored_direction=None if direction is None else direction.clone(),
                    stored_direction_convention="capped_coordinate" if legacy else "raw_L2",
                    beta_prplus=beta, next_direction_restart=direction_restart,
                    accepted_eta=accepted_eta, previous_actual_step_l2=previous_step_l2,
                    armijo_constant=ARMIJO_C1, residual_tolerance=RESIDUAL_TOLERANCE,
                    dt=dt, radius=radius, counts=copy.deepcopy(counts),
                    error=error, last_attempt=copy.deepcopy(current_attempt))

    def notify(event):
        if callback is not None:
            try:
                callback(u.clone(), copy.deepcopy(history), state_snapshot(event))
            except Exception as exc:
                raise _CallbackFailure(type(exc).__name__ + ": " + str(exc)) from exc

    def invalidate():
        fn = getattr(model, "invalidate_cache", None)
        if fn is not None:
            fn()

    try:
        if resuming:
            resume_validation=dict(status='VALIDATING',control_bits_equal=False,objective_bits_equal=False,gradient_bits_equal=False)
            if not isinstance(initial_state,dict) or initial_history is None:
                raise _ResumeRejected('Full initial_state dictionary and initial_history are required')
            required={'control','objective','coordinate_gradient','stored_direction','beta_prplus',
                      'next_direction_restart','accepted_eta','previous_actual_step_l2','counts',
                      'accepted_updates','config','dt','radius','armijo_constant','residual_tolerance',
                      'stored_direction_convention','elapsed_seconds'}
            missing=required-set(initial_state)
            if missing:
                raise _ResumeRejected('Incomplete checkpoint: '+','.join(sorted(missing)))
            checkpoint_u=initial_state['control']
            if not isinstance(checkpoint_u,torch.Tensor) or checkpoint_u.shape!=u0.shape or checkpoint_u.dtype!=u0.dtype or checkpoint_u.device!=u0.device or not bool(torch.isfinite(checkpoint_u).all()):
                raise _ResumeRejected('Checkpoint control must match current tensor shape/dtype/device and be finite')
            # Restore valid payload before further gates, so a rejected resume
            # returns the old checkpoint, never an uncommitted recomputed state.
            u=checkpoint_u.detach().clone()
            try:
                _checked_gradient(initial_state['coordinate_gradient'],u)
                _checked_gradient(initial_state['stored_direction'],u)
                j=_finite_scalar(initial_state['objective'],'checkpoint objective')
            except (ValueError,TypeError,FloatingPointError) as exc:
                raise _ResumeRejected(str(exc)) from exc
            g=initial_state['coordinate_gradient'].clone()
            direction=initial_state['stored_direction'].clone()
            saved_updates=initial_state['accepted_updates']
            if not isinstance(saved_updates,int) or isinstance(saved_updates,bool) or saved_updates<0:
                raise _ResumeRejected('Invalid checkpoint accepted_updates')
            updates=resume_start_updates=saved_updates
            saved_beta=initial_state['beta_prplus']
            if not isinstance(saved_beta,(int,float)) or isinstance(saved_beta,bool) or not math.isfinite(saved_beta) or saved_beta<0:
                raise _ResumeRejected('Invalid checkpoint PR beta')
            saved_restart=initial_state['next_direction_restart']
            if saved_restart is not None and not isinstance(saved_restart,str):
                raise _ResumeRejected('Invalid checkpoint restart marker')
            for name in ('accepted_eta','previous_actual_step_l2'):
                value=initial_state[name]
                if updates>0 and (not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<=0):
                    raise _ResumeRejected('Invalid checkpoint '+name)
                if updates==0 and value is not None:
                    raise _ResumeRejected('Initial checkpoint must have no '+name)
            beta,direction_restart=saved_beta,saved_restart
            accepted_eta=initial_state['accepted_eta']
            previous_step_l2=initial_state['previous_actual_step_l2']
            old_counts=initial_state['counts']
            if not isinstance(old_counts,dict) or not {'value_calls','gradient_calls','backtracks','gradient_retries'}<=set(old_counts) or any(not isinstance(v,int) or isinstance(v,bool) or v<0 for v in old_counts.values()):
                raise _ResumeRejected('Invalid checkpoint call counts')
            counts=copy.deepcopy(old_counts)
            counts.setdefault('resume_validation_gradient_calls',0)
            saved_elapsed=initial_state['elapsed_seconds']
            if not isinstance(saved_elapsed,(int,float)) or isinstance(saved_elapsed,bool) or not math.isfinite(saved_elapsed) or saved_elapsed<0:
                raise _ResumeRejected('Invalid checkpoint elapsed time')
            prior_elapsed=saved_elapsed
            if not isinstance(initial_history,list) or len(initial_history)!=updates+1 or any(not isinstance(row,dict) or row.get('iteration')!=i for i,row in enumerate(initial_history)):
                raise _ResumeRejected('Complete sequential checkpoint history is required')
            history=copy.deepcopy(initial_history)
            if not _same_scalar_bits(history[-1].get('objective',float('nan')),j):
                raise _ResumeRejected('Checkpoint history objective does not match saved objective')
            current_attempt=copy.deepcopy(initial_state.get('last_attempt'))
            allowed_changes={'max_updates','time_budget_seconds','initial_origin'}
            old_config=initial_state['config']
            new_config=asdict(config)
            if not isinstance(old_config,dict) or set(old_config)!=set(new_config) or any(old_config[k]!=new_config[k] for k in new_config if k not in allowed_changes):
                raise _ResumeRejected('Resume changes optimizer configuration beyond allowed budgets/origin')
            for name,value in [('dt',dt),('radius',radius),('armijo_constant',ARMIJO_C1),('residual_tolerance',RESIDUAL_TOLERANCE)]:
                if not _same_scalar_bits(initial_state[name],value):
                    raise _ResumeRejected('Resume changes '+name)
            convention='capped_coordinate' if legacy else 'raw_L2'
            if initial_state['stored_direction_convention']!=convention:
                raise _ResumeRejected('Resume direction convention mismatch')
            resume_validation['control_bits_equal']=_same_tensor_bits(u0,u)
            if not resume_validation['control_bits_equal']:
                raise _ResumeRejected('u0 differs bitwise from checkpoint control')
            # project() may round a boundary vector a few ulps outside its ball.
            # Accept that existing numerical feasibility without reprojecting it.
            if l2_norm(u,dt)>radius*(1+8*torch.finfo(u.dtype).eps):
                raise _ResumeRejected('Checkpoint control is outside the original ball; no reprojection allowed on exact resume')
            checked_j,checked_g=evaluate(u,True,resume_validation_call=True)
            _finite_scalar(checked_j,'resume verification objective')
            _checked_gradient(checked_g,u)
            resume_validation.update(recomputed_objective=float(checked_j),
                                     objective_bits_equal=_same_scalar_bits(j,checked_j),
                                     gradient_bits_equal=_same_tensor_bits(g,checked_g))
            if not resume_validation['objective_bits_equal'] or not resume_validation['gradient_bits_equal']:
                raise _ResumeRejected('Recomputed original J/g is not bitwise identical to checkpoint')
            resume_validation['status']='VERIFIED'
            resume_verified=True
            status='RUNNING'
            notify('resume_verified')
        else:
            initial_j, initial_g = evaluate(u, True)
            _finite_scalar(initial_j, "initial objective")
            _checked_gradient(initial_g, u)
            j, g = initial_j, initial_g.clone()
            direction = _cap(-g) if legacy else -g/dt
            status = "RUNNING"
            history.append(dict(iteration=0, objective=float(j), projected_residual=projected_residual(u,g,radius,dt), elapsed_seconds=time.monotonic()-start))
            notify("initial")
        while True:
            residual = projected_residual(u,g,radius,dt)
            if not math.isfinite(residual):
                status = "NONFINITE_RESIDUAL_UNCONVERGED"
                break
            if residual <= RESIDUAL_TOLERANCE:
                status = "CONVERGED"
                break
            if updates-resume_start_updates >= config.max_updates:
                status = "UPDATE_LIMIT_UNCONVERGED"
                break
            check_limit()
            used_direction = direction
            restart = direction_restart
            used_beta = beta
            if legacy:
                periodic = updates > 0 and updates % 10 == 0
                if _finite_scalar(_dot(g,used_direction,True), "directional derivative") >= 0 or periodic:
                    used_direction, used_beta = _cap(-g), 0.
                    restart = "legacy_periodic" if periodic else "legacy_non_descent"
                    _finite_scalar(_dot(g,used_direction,True), "restarted directional derivative")
                eta0 = 10. if accepted_eta is None else min(2*accepted_eta,10.)
                gradient_direction = _cap(-g)
            else:
                gradient_direction = -g/dt
                eta0 = _trial_eta(used_direction,dt,config,previous_step_l2,restarted=restart is not None)
            initially_gradient = bool(torch.equal(used_direction,gradient_direction))
            retry_allowed = not (initially_gradient and (not legacy or eta0==10.))
            current_attempt = dict(iteration=updates, direction_restart=restart, beta_prplus=used_beta,
                                   direction_l2=l2_norm(used_direction,dt), raw_direction_maxabs=float(torch.max(abs(used_direction))),
                                   initial_eta=eta0, attempts=[], accepted=False)
            accepted = None
            for attempt in range(2 if retry_allowed else 1):
                if attempt:
                    used_direction = gradient_direction
                    eta0 = 10. if legacy else _trial_eta(used_direction,dt,config,previous_step_l2,restarted=True)
                    counts['gradient_retries'] += 1
                eta = eta0
                attempt_log = dict(kind="gradient" if initially_gradient or attempt else "PR", initial_eta=eta, trials=[])
                current_attempt['attempts'].append(attempt_log)
                for backtrack in range(config.max_backtracks+1):
                    check_limit()
                    v = project(u+eta*used_direction,radius,dt)
                    s = v-u
                    sigma = float(_dot(g,s,legacy))
                    changed = not torch.equal(v,u)
                    trial_log = dict(eta=eta, slope=sigma, changed=changed)
                    attempt_log['trials'].append(trial_log)
                    if not changed:
                        rejection = "zero_projected_displacement"
                    elif not math.isfinite(sigma):
                        rejection = "nonfinite_projected_slope"
                    elif sigma >= 0:
                        rejection = "non_descent_after_projection"
                    else:
                        value = evaluate(v,False)
                        trial_log['objective'] = float(value)
                        if math.isfinite(float(value)) and float(value)<float(j) and float(value)<=float(j)+ARMIJO_C1*sigma:
                            full_j, full_g = evaluate(v,True)
                            gradient_ok = isinstance(full_g,torch.Tensor) and full_g.shape==u.shape and full_g.dtype==u.dtype and full_g.device==u.device and bool(torch.isfinite(full_g).all())
                            trial_log['complete_objective'] = float(full_j)
                            if gradient_ok and math.isfinite(float(full_j)) and float(full_j)<float(j) and float(full_j)<=float(j)+ARMIJO_C1*sigma:
                                # Build all next fields before committing any field.
                                next_d,next_beta,next_restart = _next_direction(full_g,g,used_direction,dt,config)
                                check_limit()
                                accepted = (v.clone(),full_j,full_g.clone(),next_d.clone(),next_beta,next_restart,eta,l2_norm(s,dt),sigma)
                                trial_log['accepted'] = True
                                break
                            rejection = "complete_Jg_recheck_failed"
                        else:
                            rejection = "projected_Armijo_failed"
                    trial_log['rejection'] = rejection
                    # Manuscript optional PR immediately restarts after a bad projected direction.
                    if not legacy and not (initially_gradient or attempt) and rejection in {"zero_projected_displacement","non_descent_after_projection","nonfinite_projected_slope"}:
                        break
                    if (legacy and eta<1e-10) or backtrack==config.max_backtracks:
                        break
                    eta *= .5
                    counts['backtracks'] += 1
                if accepted is not None:
                    break
            if accepted is None:
                status = "LINE_SEARCH_FAILED_UNCONVERGED"
                invalidate()
                break
            old_j = float(j)
            u,j,g,direction,beta,direction_restart,accepted_eta,previous_step_l2,sigma = accepted
            updates += 1
            current_attempt.update(accepted=True, accepted_eta=accepted_eta, actual_step_l2=previous_step_l2,
                                   actual_displacement_slope=sigma, accepted_objective=float(j))
            history.append(dict(iteration=updates, objective=float(j), projected_residual=projected_residual(u,g,radius,dt),
                                objective_decrease=old_j-float(j), elapsed_seconds=prior_elapsed+time.monotonic()-start,
                                line_search=copy.deepcopy(current_attempt)))
            notify("commit")
    except Exception as exc:
        invalidate()
        budget_error = isinstance(exc,(_BudgetLimit,InterruptedError,TimeoutError)) or type(exc).__name__=="RunLimit"
        status = "RESUME_REJECTED_UNCONVERGED" if isinstance(exc,_ResumeRejected) else ("CALLBACK_FAILED_UNCONVERGED" if isinstance(exc,_CallbackFailure) else ("TIME_OR_SIGNAL_LIMIT_UNCONVERGED" if budget_error else "EVALUATION_FAILED_UNCONVERGED"))
        if isinstance(exc,_ResumeRejected):
            resume_validation.update(status='REJECTED',reason=str(exc))
        elif resuming and not resume_verified:
            resume_validation.update(status='FAILED',reason=str(exc))
        error = dict(type=type(exc).__name__,message=str(exc))
    if status not in {"CALLBACK_FAILED_UNCONVERGED","RESUME_REJECTED_UNCONVERGED"} and (not resuming or resume_verified):
        try:
            notify("stop")
        except _CallbackFailure as exc:
            status = "CALLBACK_FAILED_UNCONVERGED"
            error = dict(type=type(exc).__name__,message=str(exc))
    return u.clone(), history, state_snapshot("stop")
