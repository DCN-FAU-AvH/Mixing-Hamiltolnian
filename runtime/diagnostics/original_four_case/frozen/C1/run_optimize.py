"""Optimize fixed original Cellular C1/C2 interface data on an allocated A100.

This entry never evaluates a mix-norm or submits work. --check-source performs
only local source/configuration checks, without importing Torch or a model.
"""
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import math
import os
import signal
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
EXPECTED_MANIFEST_SHA256 = 'e0a06b14e8ba47ea4c837742abb057aa53944e9814fba9dda73a330527481729'
EXPECTED_OPTIMIZER_SHA256 = '5a315de27b0e3d2a5008c409523018c92f998cff56f242f7729ce4b32677f518'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources():
    path = HERE/'SOURCE_MANIFEST.json'
    if sha(path) != EXPECTED_MANIFEST_SHA256:
        raise ValueError('Frozen Cartesian source manifest changed')
    manifest = json.loads(path.read_text())
    for name, entry in manifest['files'].items():
        source = (HERE/name).resolve()
        if Path(name).is_absolute() or not source.is_relative_to(HERE):
            raise ValueError('Source path escapes the frozen package: '+name)
        if not source.is_file() or sha(source) != entry['sha256']:
            raise ValueError('Frozen source changed: '+name)
    if sha(HERE/'interface_optimizer.py') != EXPECTED_OPTIMIZER_SHA256:
        raise ValueError('Unexpected optimizer revision')
    return dict(status='PASS', checked_files=len(manifest['files']),
                manifest_sha256=sha(path), files=manifest['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('C1','C2'), required=True)
    parser.add_argument('--out', type=Path, help='Fresh output directory; required unless --check-source')
    parser.add_argument('--updates', type=int, default=100, help='Additional accepted-update budget')
    parser.add_argument('--budget', type=float, default=80000., help='Resource ceiling including model setup/JIT and optimization; 100 updates remain the default scientific budget')
    parser.add_argument('--trial-l2', type=float, default=.1)
    parser.add_argument('--trial-component-bound', type=float, default=.5)
    parser.add_argument('--resume-dir', type=Path, help='Own completed summary.json/latest.npz with full PR state')
    parser.add_argument('--check-source', action='store_true')
    args = parser.parse_args()
    if args.updates < 0 or not all(math.isfinite(x) and x > 0 for x in
            (args.budget, args.trial_l2, args.trial_component_bound)):
        parser.error('Updates must be nonnegative; budget and trial bounds must be positive finite numbers')
    if args.out is None and not args.check_source:
        parser.error('--out is required for an optimization run')
    integrity = verify_sources()
    if args.check_source:
        print(json.dumps(dict(status='PASS_SOURCE_ONLY', case=args.case,
            source_integrity=integrity, numerical_execution=False)))
        return 0

    # Only the local verified source closure is eligible for numerical imports.
    sys.path.insert(0, str(HERE/'runtime'))
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    from interface_optimizer import OptimizerConfig, optimize
    from model_adapter import DIMENSIONS, Q, build_model, case_config

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model = None
    record = dict(status='STARTING', software_completed=False, case=args.case,
        origin='initial', policy='manuscript_pr', backend='cartesian_fused',
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), torch_version=torch.__version__,
        cuda_version=torch.version.cuda, source_integrity=integrity,
        source_manifest_sha256=integrity['manifest_sha256'],
        optimizer_sha256=EXPECTED_OPTIMIZER_SHA256, driver_sha256=sha(__file__),
        original_dimensions=DIMENSIONS, parameters=case_config(args.case),
        control_penalty_Q=Q, control_penalty_lambda=4e-5, dtype='float64',
        objective='-sum sqrt(|X[i+1]-X[i]|^2+(epsilon/(markers-1))^2) + dt/2 sum u^T Q u',
        original_initial_control=('u1=u2=1' if args.case=='C1' else
            'u1=cos(pi*n/(2M)), u2=sin(pi*n/(2M)), n=0,...,M-1'),
        rate_computed=False, rate_in_optimization=False, old_results_overwritten=False,
        numerical_qualification='New optimizer path; A100 returned-run validation pending',
        backend_evidence=dict(job=1830410,
            scope='C1 fresh and old final fixed controls: full 100000-marker/1000-step graph/fused comparisons; not a C2 or new-path certificate'),
        timing_scope='driver wall includes setup, JIT, checkpoint I/O and optimizer; optimizer_seconds starts after model setup')

    def safe(value):
        if isinstance(value, torch.Tensor):
            return None
        if isinstance(value, dict):
            return {k:safe(v) for k,v in value.items() if not isinstance(v,torch.Tensor)}
        if isinstance(value, (tuple,list)):
            return [safe(v) for v in value]
        if isinstance(value, np.generic):
            return safe(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            return {'nonfinite_float':repr(value)}
        return value

    def save():
        record['elapsed_seconds'] = time.perf_counter()-started
        if model is not None:
            record['cache_statistics'] = model.cache_statistics()
        if torch.cuda.is_available():
            free,total = torch.cuda.mem_get_info()
            record['memory'] = dict(free_bytes=free,total_bytes=total,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())
        temporary = out/'summary.json.tmp'
        temporary.write_text(json.dumps(safe(record),indent=2,allow_nan=False)+'\n')
        temporary.replace(out/'summary.json')

    def checkpoint(u, history, state):
        record.update(optimization=safe(state),status=state['status'],history=history)
        # A failed first J/g has no valid restart state. Preserve diagnostics,
        # without manufacturing an objective or replacing a valid checkpoint.
        if state['objective'] is None or not isinstance(state.get('coordinate_gradient'),torch.Tensor):
            save()
            return
        arrays = dict(control=u.cpu().numpy(),objective=np.array(state['objective'],dtype=np.float64))
        for key in ('coordinate_gradient','stored_direction'):
            if isinstance(state.get(key),torch.Tensor):
                arrays[key] = state[key].cpu().numpy()
        temporary = out/'latest.npz.tmp'
        with temporary.open('wb') as stream:
            np.savez(stream,**arrays)
        temporary.replace(out/'latest.npz')
        if state['event']=='stop' or state['accepted_updates']%20==0:
            with (out/f"checkpoint_{state['accepted_updates']:06d}_{state['event']}.npz").open('wb') as stream:
                np.savez(stream,**arrays)
        save()
        print(json.dumps(dict(event=state['event'],status=state['status'],
            iteration=state['accepted_updates'],J=state['objective'],
            projected_residual=state['projected_residual'],seconds=state['elapsed_seconds'],
            value_calls=state['counts']['value_calls'],gradient_calls=state['counts']['gradient_calls'])),flush=True)

    previous_handlers = {}
    try:
        save()
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
            raise RuntimeError('This four-case comparison requires an allocated NVIDIA A100 GPU')
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        record['gpu'] = dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()))
        os.environ['TRITON_CACHE_DIR'] = str(out/'triton_cache')
        deadline = time.monotonic()+args.budget

        def interrupt(_signum, _frame):
            if model is None:
                raise InterruptedError('Signal during model setup')
            model.interrupted = True

        for sig in (signal.SIGTERM,signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig,interrupt)
        module_names = ('interface_optimizer','model_adapter','model_core','cached_marker',
            'graph_cached_marker','graph_marker','fused_marker','triton_pointwise',
            'utils','utils.ODE_solver','utils.tools','utils.tools_polar','utils.validated_midpoint')
        actual_imports = {}
        for name in module_names:
            module = importlib.import_module(name)
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(HERE):
                raise ValueError('Numerical import escaped frozen source closure: '+name)
            actual_imports[name] = str(path.relative_to(HERE))
        record['imported_sources'] = actual_imports
        setup_start = time.perf_counter()
        model = build_model(args.case,deadline)
        torch.cuda.synchronize()
        record['setup_seconds'] = time.perf_counter()-setup_start
        initial_state = initial_history = None
        if args.resume_dir is not None:
            directory = args.resume_dir.resolve()
            prior = json.loads((directory/'summary.json').read_text())
            if (prior.get('case') != args.case or prior.get('source_manifest_sha256') != integrity['manifest_sha256']
                    or prior.get('optimizer_sha256') != EXPECTED_OPTIMIZER_SHA256):
                raise ValueError('Resume case/model/optimizer source mismatch')
            if prior.get('status') not in ('CONVERGED','UPDATE_LIMIT_UNCONVERGED',
                    'TIME_OR_SIGNAL_LIMIT_UNCONVERGED','LINE_SEARCH_FAILED_UNCONVERGED'):
                raise ValueError('Resume requires a completed terminal checkpoint directory')
            initial_state = prior['optimization']
            initial_history = prior['history']
            with np.load(directory/'latest.npz',allow_pickle=False) as archive:
                if np.array(archive['objective'],dtype=np.float64).tobytes() != np.array(initial_state['objective'],dtype=np.float64).tobytes():
                    raise ValueError('Checkpoint objective bits disagree with saved metadata')
                for key in ('control','coordinate_gradient','stored_direction'):
                    initial_state[key] = torch.from_numpy(archive[key].copy()).cuda()
            u0 = initial_state['control'].clone()
            restored = initial_state['config'].copy()
            restored.update(max_updates=args.updates,time_budget_seconds=args.budget,initial_origin='full_state_resume')
            conf = OptimizerConfig(**restored)
            record.update(origin='full_state_resume',resume_source=str(directory),
                resume_input_sha256={name:sha(directory/name) for name in ('latest.npz','summary.json')},
                resume_note='Saved configuration restored; CLI trial bounds do not override a resumed PR state')
        else:
            u0 = model.initial_control()
            conf = OptimizerConfig(mode='manuscript_pr',max_updates=args.updates,
                time_budget_seconds=args.budget,initial_origin=args.case+'_initial',
                step_policy='l2_step_memory_all',initial_trial_l2=args.trial_l2,
                trial_component_bound=args.trial_component_bound,step_growth=2.)
        record['initial_control_sha256'] = hashlib.sha256(np.ascontiguousarray(u0.cpu().numpy()).tobytes()).hexdigest()
        record.update(optimizer_config=conf.__dict__,status='OPTIMIZING')
        save()
        torch.cuda.synchronize()
        optimizer_start = time.perf_counter()
        control,history,state = optimize(model,u0,conf,checkpoint,
            initial_state=initial_state,initial_history=initial_history)
        torch.cuda.synchronize()
        record['optimizer_seconds'] = time.perf_counter()-optimizer_start
        record.update(optimization=safe(state),history=history,status=state['status'],
            stationarity_met=state['stationarity_met'])
        record['software_completed'] = (state['status'] in ('CONVERGED','UPDATE_LIMIT_UNCONVERGED','TIME_OR_SIGNAL_LIMIT_UNCONVERGED')
            and state['objective'] is not None and isinstance(state.get('coordinate_gradient'),torch.Tensor)
            and (out/'latest.npz').is_file())
        if initial_state is not None and not state.get('resumed_with_PR_history',False):
            record['software_completed'] = False
        record['final_control_sha256'] = hashlib.sha256(np.ascontiguousarray(control.cpu().numpy()).tobytes()).hexdigest()
        record['source_integrity_after_run'] = verify_sources()
        if not record['software_completed']:
            raise RuntimeError('Optimization ended with '+state['status'])
        return 0
    except BaseException as exc:
        record.update(driver_error=repr(exc),traceback=traceback.format_exc(),software_completed=False)
        if record['status'] in ('STARTING','OPTIMIZING'):
            record['status'] = 'FAILED'
        raise
    finally:
        for sig,handler in previous_handlers.items():
            signal.signal(sig,handler)
        save()


if __name__ == '__main__':
    raise SystemExit(main())
