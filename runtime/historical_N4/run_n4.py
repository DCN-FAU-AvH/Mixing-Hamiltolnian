"""One gated fresh N4 experiment followed by final numerical and display reports."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import traceback
import numpy as np
import torch
from reporting import write_summary, fit_windows, plot_saved_fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    wrapper_start = time.perf_counter()
    record = {'case':'C_N4', 'status':'STARTING', 'completed':False,
              'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
              'algorithm':'Retained C1 raw-L2 PR+ with identical search/stops, extended to four modes',
              'hard_limit_seconds':86400, 'optimizer_budget_seconds':82800,
              'optimizer_timing_scope':'Invocation includes its own setup/JIT/cleanup; excludes preceding validation, scalar report, display and fits.',
              'timing_caveat':'Small validation runs precede optimization in the same process and can warm CUDA/JIT infrastructure; this is not an identical cold-start timing comparison.',
              'extra_optimizer_runs':0, 'baseline_changed':False}
    write_summary(out, record)
    try:
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(0):
            raise RuntimeError('An allocated A100 GPU is required')
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        record['gpu'] = torch.cuda.get_device_name(0)
        root = Path(__file__).resolve().parent
        freeze = json.loads((root/'source_freeze.json').read_text())
        for filename, expected in freeze['files'].items():
            actual = hashlib.sha256((root/filename).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError('Frozen source changed: '+filename)
        record['source_freeze_sha256'] = hashlib.sha256((root/'source_freeze.json').read_bytes()).hexdigest()
        os.environ['TRITON_CACHE_DIR'] = str(out/'triton_cache')
        from validate_n4 import validate
        start = time.perf_counter()
        validation = validate(out)
        record['validation_seconds'] = time.perf_counter()-start
        record['validation_status'] = validation['status']
        if validation['status'] != 'PASSED':
            raise RuntimeError('N4 correctness gates failed; optimizer not started')
        gc.collect()
        torch.cuda.empty_cache()
        from fused_n4_marker import FusedN4CachedMarkerModel
        from optimized_loop import optimize
        config = {'polar':False, 'modes':4, 'T':1., 'steps':1000,
                  'markers':100000, 'initial':'constant'}
        n4_contract = json.loads((root/'n4_control_cost.json').read_text())
        Q = n4_contract['Q']
        record['control_cost_contract'] = n4_contract
        record.update(parameters=config, control_penalty_Q=Q,
                      control_penalty_lambda=4e-5,
                      regularization='0.5*dt*sum_n u_n^T Q u_n, Q=lambda*(I4/4)',
                      initial_control_formula='(1,1,0,0) at every interval',
                      radius=10., epsilon=1e-8, midpoint_tolerance=2e-16,
                      midpoint_max_iterations=30, dtype='float64')
        torch.cuda.synchronize()
        invocation_start = time.perf_counter()
        # Reserve final reporting time inside the hard24h allocation including gates.
        deadline = min(time.monotonic()+82800, time.monotonic()+max(0.,82800-(time.perf_counter()-wrapper_start)))
        model = FusedN4CachedMarkerModel(config, device='cuda', checkpoint=64,
                 epsilon=1e-8, midpoint_tol=2e-16, control_matrix=Q,
                 deadline=deadline, radius=10.)
        initial_u = model.initial_control()
        torch.cuda.synchronize()
        record['optimizer_setup_seconds'] = time.perf_counter()-invocation_start
        record['status'] = 'OPTIMIZING'
        write_summary(out, record)
        handlers = {s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
        def interrupt(_signal, _frame):
            model.interrupted = True
        for s in handlers:
            signal.signal(s,interrupt)
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            control, optimization = optimize(model, initial_u)
        finally:
            torch.cuda.synchronize()
            record['optimizer_wall_seconds'] = time.perf_counter()-start
            for s,handler in handlers.items():
                signal.signal(s,handler)
        record.update(optimization=optimization, optimizer_status=optimization['status'],
                      status=optimization['status'],
                      numerical_stationarity_claimed=bool(optimization.get('stationarity_met',False)))
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.invalidate_cache()
        model._trajectory = None
        del model, initial_u
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        record['optimizer_cleanup_seconds'] = time.perf_counter()-start
        record['optimizer_invocation_seconds_including_setup_cleanup'] = time.perf_counter()-invocation_start
        write_summary(out,record)
        raw_control = control.cpu().numpy()
        # Save returned control once before final diagnostics, not an optimization checkpoint.
        np.save(out/'controls.npy',raw_control)
        from n4_scalar import final_scalar_n4
        t, norms, scalar_timing = final_scalar_n4(control)
        record.update(scalar_timing)
        start = time.perf_counter()
        np.savez(out/'data.npz', controls=raw_control,
                 **{f'u{k+1}':raw_control[:,k] for k in range(4)},
                 t=t, mix_norm=norms,
                 J_history=np.asarray([r['objective'] for r in optimization['history']]))
        record['initial_mixnorm'] = float(norms[0])
        record['terminal_mixnorm'] = float(norms[-1])
        record['decay_rates'] = fit_windows('C_N4',t,norms)
        record['control_L2_norm'] = float(np.sqrt(.001*np.sum(raw_control**2)))
        record['control_ratio'] = record['control_L2_norm']/10.
        plot_saved_fits(out,t,norms,record['decay_rates'])
        record['norm_save_fit_plot_seconds'] = time.perf_counter()-start
        write_summary(out,record)
        gc.collect()
        torch.cuda.empty_cache()
        from n4_display import evaluate_display
        from n4_plot import render_paper_panels
        start = time.perf_counter()
        display_out=out/'display'
        display_deadline=time.monotonic()+max(0.,86280-(time.perf_counter()-wrapper_start))
        record['display'] = evaluate_display(control,display_out,deadline=display_deadline)
        record['display_postprocess_seconds'] = time.perf_counter()-start
        start=time.perf_counter()
        record['paper_panels']=render_paper_panels(display_out,raw_control,t,norms,record['decay_rates'])
        record['paper_panel_render_seconds']=time.perf_counter()-start
        record.update(completed=True,reporting_completed=True)
        print('N4 Run Complete.',flush=True)
    except BaseException as exc:
        record.update(status='ERROR_OR_INTERRUPTED', error=repr(exc), traceback=traceback.format_exc(), completed=False)
        raise
    finally:
        record['total_wrapper_seconds'] = time.perf_counter()-wrapper_start
        write_summary(out,record)


if __name__ == '__main__':
    main()
