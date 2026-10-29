"""Revised accelerated interface, one fresh run and one final scalar report.

No baseline changes, recovery/checkpoint files, material replay, refinement,
finite-difference checks or repeated scalar reference calculations.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
from reporting import write_summary, fit_windows, plot_saved_fits
from scalar_report import final_scalar_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=['C1', 'C2', 'D1', 'D2'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    wrapper_start = time.perf_counter()
    record = {'case': args.case, 'algorithm': 'REVISED_OPTIMIZED_INTERFACE',
              'status': 'STARTING', 'completed': False,
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'source': 'main-chat revised C1 fused interface adapted to four cases',
              'hard_limit_seconds': 86400, 'optimizer_budget_seconds': 82800,
              'final_report_reserve_seconds': 3600,
              'final_rate_window_selection': 'PENDING_USER_DECISION',
              'recovery_checkpoints': False, 'extra_material_replay': False,
              'extra_validation_computation': False,
              'phase60_restart': 'Once, if 60 accepted updates reached without stopping; discard PR direction only, preserve cached J/g and stability count in memory.',
              'removed_phase_boundary_recomputation': 'Old driver reloaded J/g from checkpoint; this entry retains the already computed same committed J/g and trajectory.'}
    write_summary(out, record)
    try:
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(0):
            raise RuntimeError('This run requires an allocated NVIDIA A100 GPU')
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        record['gpu'] = torch.cuda.get_device_name(0)
        contract = json.loads((Path(__file__).resolve().parent / 'shared_control_cost.json').read_text())
        group = contract['C1_C2' if args.case.startswith('C') else 'D1_D2']
        Q = group['Q']
        config = dict(polar=args.case.startswith('D'), modes=2, T=group['T'],
                      steps=group['control_intervals'], markers=100000,
                      initial='constant' if args.case.endswith('1') else 'oscillatory')
        record.update(parameters=config, control_penalty_Q=Q,
                      control_penalty_lambda=contract['lambda'],
                      common_Q_source_receipt='shared_control_cost.json',
                      regularization=contract['functional'],
                      regularization_gradient=contract['coordinate_gradient'],
                      dtype='float64', radius=10.0, epsilon=1e-8,
                      midpoint_tolerance=2e-16, midpoint_max_iterations=30,
                      initial_control_formula=('ones' if args.case.endswith('1') else 'cos(pi*t/2), sin(pi*t/2), t at left endpoints'))
        # Set before importing Triton so its first cache lookup belongs to this run.
        cache = out / 'triton_cache'
        cache.mkdir(exist_ok=False)
        os.environ['TRITON_CACHE_DIR'] = str(cache)
        from optimized_loop import optimize
        if config['polar']:
            from polar_backend import PolarCachedMarkerModel
            model_type = PolarCachedMarkerModel
            record['backend'] = 'Polar CUDA Graph plus full trajectory cache'
        else:
            from fused_marker import FusedCachedMarkerModel
            model_type = FusedCachedMarkerModel
            record['backend'] = 'Triton FP64 fused CUDA Graph plus full trajectory cache'
        torch.cuda.synchronize()
        invocation_start = time.perf_counter()
        deadline = time.monotonic() + record['optimizer_budget_seconds']
        model = model_type(config, device='cuda', checkpoint=64, epsilon=1e-8,
                           midpoint_tol=2e-16, control_matrix=Q, deadline=deadline, radius=10.0)
        initial_u = model.initial_control()
        torch.cuda.synchronize()
        record['optimizer_setup_seconds'] = time.perf_counter() - invocation_start
        record['status'] = 'OPTIMIZING'
        write_summary(out, record)
        previous_handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

        def interrupt(_signal, _frame):
            model.interrupted = True

        for sig in previous_handlers:
            signal.signal(sig, interrupt)
        torch.cuda.synchronize()
        optimizer_start = time.perf_counter()
        try:
            u, optimization = optimize(model, initial_u)
        finally:
            torch.cuda.synchronize()
            record['optimizer_wall_seconds'] = time.perf_counter() - optimizer_start
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
        record.update(optimization=optimization, optimizer_status=optimization['status'],
                      status=optimization['status'],
                      numerical_stationarity_claimed=bool(optimization.get('stationarity_met', False)))
        write_summary(out, record)
        # Release the only marker cache and graph pools before the scalar history.
        cleanup_start = time.perf_counter()
        model.invalidate_cache()
        model._trajectory = None
        del model, initial_u
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        record['optimizer_cleanup_seconds'] = time.perf_counter() - cleanup_start
        record['optimizer_invocation_seconds_including_setup_cleanup'] = time.perf_counter() - invocation_start
        t, norms, scalar_timing = final_scalar_report(args.case, u)
        record.update(scalar_timing)
        record['effective_computation_seconds'] = (record['optimizer_wall_seconds'] +
            scalar_timing['final_forward_seconds'] + scalar_timing['final_norm_seconds'])
        record['effective_time_scope'] = ('Three disjoint necessary intervals: revised interface optimizer; final shared500x500 transport loop; final shared norm sweep. Excludes setup/JIT, matrix assembly, cleanup, save/fit/plot. Actual setup-inclusive invocation and wrapper time are also reported.')
        record['required_compute_with_optimizer_setup_cleanup_seconds'] = (
            record['optimizer_invocation_seconds_including_setup_cleanup'] +
            scalar_timing['final_forward_seconds'] + scalar_timing['final_norm_seconds'])
        report_start = time.perf_counter()
        control = u.detach().cpu().numpy()
        history = optimization.get('history', [])
        np.savez(out / 'data.npz', u1=control[:, 0], u2=control[:, 1], t=t,
                 mix_norm=norms, J_history=np.asarray([row['objective'] for row in history]))
        record['decay_rates'] = fit_windows(args.case, t, norms)
        record['reporting_completed'] = False
        write_summary(out, record)
        plot_saved_fits(out, t, norms, record['decay_rates'])
        record.update(completed=True, reporting_completed=True,
                      save_fit_plot_seconds=time.perf_counter() - report_start)
        print('Run Complete.', flush=True)
    except BaseException as exc:
        record.update(status='ERROR_OR_INTERRUPTED', error=repr(exc), completed=False)
        raise
    finally:
        record['total_wrapper_seconds'] = time.perf_counter() - wrapper_start
        write_summary(out, record)


if __name__ == '__main__':
    main()
