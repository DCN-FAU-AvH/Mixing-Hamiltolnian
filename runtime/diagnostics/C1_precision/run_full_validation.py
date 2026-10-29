"""Isolated DD precision candidate, fixed original134 controls/tests. Never optimize/PDE/submit.

Each process handles one pinned case, at both its initial and final controls.
--selfcheck is a no-GPU source/input/protocol check. Numerical use requires A100.
"""
from pathlib import Path
import argparse
import importlib
import json
import math
import os
import signal
import sys
import time
import traceback
import numpy as np

CANDIDATE = Path(__file__).resolve().parent
sys.path.insert(0, str(CANDIDATE/'frozen_stage'))
from common import HERE, PINS, arrsha, difference_metrics, selfcheck, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('C1',))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--budget', type=float, default=20000., help='Resource ceiling only; never changes numerical settings')
    parser.add_argument('--selfcheck', action='store_true')
    parser.add_argument('--expected-source-manifest')
    args = parser.parse_args()
    binding, protocol, checked = selfcheck()
    if args.selfcheck:
        print(json.dumps(checked, indent=2))
        return 0
    if args.case is None or args.out is None:
        parser.error('--case and --out required for numerical observations')
    if not math.isfinite(args.budget) or args.budget <= 0 or args.budget > 86400:
        parser.error('--budget must be positive and at most the authorized 24 hours')
    if not os.environ.get('SLURM_JOB_ID','').isdigit():raise RuntimeError('Numeric Slurm job required')
    source_pin=CANDIDATE/'FULL_SOURCE_MANIFEST.json'
    if not args.expected_source_manifest or sha(source_pin)!=args.expected_source_manifest:raise RuntimeError('Externally pinned candidate source manifest required')
    source_files=json.loads(source_pin.read_text())['files']
    for path,digest in source_files.items():
        if sha(CANDIDATE/path)!=digest:raise RuntimeError('Candidate source/input changed:'+path)
    out = args.out.resolve()
    if out.is_relative_to(CANDIDATE):raise RuntimeError('Output must be outside source')
    out.mkdir(parents=True, exist_ok=False)
    entry = binding['cases'][args.case]
    frozen = HERE/entry['frozen_root']
    started = time.perf_counter()
    deadline = time.monotonic()+args.budget
    model = None
    record = dict(candidate_source_manifest_sha256=args.expected_source_manifest,schema=1, status='STARTING', completed_tests=False, case=args.case,
                  production_job_id=entry['job_id'], slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  protocol_sha256=PINS['protocol.json'], bindings_sha256=PINS['bindings.json'],
                  source_manifest_sha256=entry['source_manifest_sha256'],
                  wrapper_sha256={p.name: sha(p) for p in CANDIDATE.glob('*.py')},
                  fixed_protocol=protocol, entry=entry, source_check=checked,
                  optimization_executed=False, PDE_executed=False, projection_in_perturbations=False,
                  numerical_accuracy_certified=False, budget_seconds=args.budget, points={})
    for point in protocol['points']:
        record['points'][point] = dict(status='NOT_STARTED', base=None, tangent=None,
            rows=[dict(direction=i, h=h, plus=dict(status='NOT_RUN'), minus=dict(status='NOT_RUN'),
                       status='NOT_RUN', metrics=None)
                  for i in range(3) for h in protocol['h']])

    def save():
        record['elapsed_seconds'] = time.perf_counter()-started
        if model is not None:
            record['cache_statistics'] = model.cache_statistics()
        write_json(out/'summary.json', record)

    def archive(name, arrays):
        path = out/(name+'.npz')
        if path.exists():
            raise RuntimeError('Refusing to overwrite an observation array')
        with path.open('wb') as stream:
            np.savez(stream, **arrays)
        return dict(file=path.name, sha256=sha(path),
                    arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=arrsha(v))
                            for k, v in arrays.items()})

    try:
        save()
        os.environ['TRITON_CACHE_DIR'] = str(out/'triton_cache')
        import torch
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
            raise RuntimeError('Allocated NVIDIA A100 required; no CPU or other-GPU fallback')
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        record['environment'] = dict(python=sys.version, numpy=np.__version__, torch=torch.__version__,
            cuda=torch.version.cuda, GPU=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
            dtype='float64', cwd=str(Path.cwd()), hostname=os.uname().nodename)
        local_modules = ['model_core', 'cached_marker', 'graph_cached_marker', 'graph_marker', 'utils',
            'utils.ODE_solver', 'utils.tools', 'utils.tools_polar', 'utils.validated_midpoint']
        if any(name in sys.modules for name in local_modules):
            raise RuntimeError('Production module names already imported; refuse ambiguous module provenance')
        sys.path.insert(0, str(frozen/'runtime'))
        sys.path.insert(0, str(frozen))
        if args.case.startswith('C'):
            from dd_model import DDModel
            selected = DDModel
            local_modules += ['fused_marker', 'triton_pointwise']
        else:
            selected = importlib.import_module('perf_pruned_polar_marker').PrunedPolarCachedMarkerModel
            local_modules += ['perf_pruned_polar_marker', 'perf_pruned_polar_pointwise']
        contract = json.loads((frozen/'runtime/shared_control_cost.json').read_text())
        Q = contract['C1_C2' if args.case.startswith('C') else 'D1_D2']['Q']
        config = dict(polar=args.case.startswith('D'), modes=2, T=entry['T'], steps=entry['steps'],
                      markers=100000, initial='constant' if args.case.endswith('1') else 'oscillatory')
        setup_start = time.perf_counter()
        model = selected(config, device='cuda', checkpoint=64, epsilon=1e-8, midpoint_tol=2e-16,
                         control_matrix=Q, deadline=deadline, radius=10.)
        torch.cuda.synchronize()
        record['setup_seconds'] = time.perf_counter()-setup_start
        pin = json.loads((CANDIDATE/'full_inputs/manifest.json').read_text())
        initial_path=CANDIDATE/'full_inputs/actual_x0.npz'
        if sha(initial_path)!=pin['actual_initial_sha256']:raise RuntimeError('Actual initial archive changed')
        with np.load(initial_path,allow_pickle=False) as z: actual_x0=z['actual_x0']
        if arrsha(model.x0.cpu().numpy())!=arrsha(actual_x0):raise RuntimeError('Initial marker bits differ from1849817')
        record['precision_candidate']=dict(label='DD carried state/delta/reduced polynomial; original guard',full_input_manifest_sha256=sha(CANDIDATE/'full_inputs/manifest.json'),actual_x0_values_sha256=arrsha(actual_x0),original_failed_gradient_job='1848962',original_evidence_retained=True,gradient_formula_changed=False,coefficient_evaluation_precision_changed=True,terminal_chord_subtraction='DD before FP64 rounding')
        record['Q'] = Q
        record['model_configuration'] = dict(config=config, dt=model.dt, epsilon=model.epsilon,
            midpoint_tol=model.midpoint_tol, max_newton_checks=model.kernels.maxiter,
            radius=model.radius, backend=model.backend)
        if (model.dt != .001 or model.midpoint_tol != 2e-16 or model.epsilon != 1e-8
                or model.kernels.maxiter != 30 or model.n != 100000 or model.m != entry['steps']):
            raise RuntimeError('Production model settings differ from pinned contract')
        origins = {}
        for name in local_modules:
            module = importlib.import_module(name)
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(frozen):
                raise RuntimeError('Production import escaped pinned source closure: '+name)
            rel = str(path.relative_to(frozen))
            if rel not in entry['source_files'] or sha(path) != entry['source_files'][rel]['sha256']:
                raise RuntimeError('Imported module is not pinned: '+name)
            origins[name] = dict(file=rel, sha256=sha(path))
        record['imported_production_modules'] = origins
        from dd_observation import Observer, forward_tangents
        observer = Observer(model)
        direction_array = np.load(HERE/entry['directions']['file'], allow_pickle=False)
        directions = torch.from_numpy(direction_array).cuda()

        def interrupted(signum, frame):
            record['signal_received'] = signum
            model.interrupted = True
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupted)

        def evaluate(u, name, gradient):
            # Invalidation forces a full fresh trajectory even for a repeated base.
            # It does not change any numerical solver/arithmetic settings.
            model.invalidate_cache()
            observer.reset()
            tick = time.perf_counter()
            result = dict(status='RUNNING', gradient=gradient)
            arrays = dict(control=u.cpu().numpy())
            try:
                torch.cuda.synchronize()
                if gradient:
                    value, grad = model.objective(u, gradient=True)
                else:
                    value = model.objective(u, gradient=False)
                    grad = None
                torch.cuda.synchronize()
                if not bool(torch.isfinite(value)) or (grad is not None and not bool(torch.isfinite(grad).all())):
                    raise RuntimeError('Nonfinite objective or gradient returned')
                arrays['J'] = value.cpu().numpy()
                if grad is not None:
                    arrays['coordinate_gradient'] = grad.cpu().numpy()
                    arrays['time_L2_gradient'] = (grad/model.dt).cpu().numpy()
                    arrays['endpoint'] = model._trajectory[-1].cpu().numpy()
                arrays['endpoint'] = model._trajectory[-1].cpu().numpy()
                arrays['endpoint_low'] = model._trajectory_low[-1].cpu().numpy()
                arrays['selected_marker_indices'] = model.selected_indices
                arrays['selected_trajectory_high'] = model._trajectory[:,:,model.selection].cpu().numpy()
                arrays['selected_trajectory_low'] = model._trajectory_low[:,:,model.selection].cpu().numpy()
                arrays['selected_midpoints_high_low'] = model.selected_midpoints.cpu().numpy()
                arrays['selected_signed_residuals'] = model.selected_residuals.cpu().numpy()
                arrays['rounded_endpoint_length_difference'] = model.rounded_endpoint_length_difference.cpu().numpy()
                result.update(status='EVALUATED', J=float(value),
                              endpoint_values_sha256=arrsha(model._trajectory[-1].cpu().numpy()))
            except BaseException as exc:
                result.update(status='SOLVE_FAILED', error=repr(exc), traceback=traceback.format_exc())
                if model._trajectory is not None:
                    q=model.forward_count
                    arrays.update(completed_trajectory_high=model._trajectory[:q+1,:,model.selection].cpu().numpy(),completed_trajectory_low=model._trajectory_low[:q+1,:,model.selection].cpu().numpy(),completed_midpoints_high_low=model.selected_midpoints[:q].cpu().numpy(),completed_signed_residuals=model.selected_residuals[:q].cpu().numpy(),selected_marker_indices=model.selected_indices)
                    result['failure_array_scope']='Accepted prefix only; no fabricated trailing trajectory'
                grad = value = None
            result['seconds_with_observations'] = time.perf_counter()-tick
            result['diagnostics'] = observer.summary()
            arrays.update(observer.payload())
            result['artifact'] = archive(name, arrays)
            if result['status'] == 'EVALUATED':
                if observer.forward_count != model.m or (gradient and observer.reverse_count != model.m):
                    result.update(status='INCOMPLETE_SOLVE_REJECTED', error='Incomplete forward/adjoint traversal')
                if not result['diagnostics']['original_residual_criterion_satisfied']:
                    result.update(status='RESIDUAL_REJECTED', error='Reported forward residual failed original solver threshold')
            return result, value, grad

        record['status'] = 'OBSERVING_FIXED_CONTROLS'
        save()
        for point in protocol['points']:
            p = record['points'][point]
            point_tick = time.perf_counter()
            try:
                model.check_limit()
                with np.load(HERE/entry['points'][point]['file'], allow_pickle=False) as z:
                    saved = {key: z[key].copy() for key in z.files}
                u = torch.from_numpy(saved['control']).cuda()
                p['control_values_sha256'] = arrsha(saved['control'])
                p['control_L2'] = float(torch.sqrt(model.dt*torch.sum(u*u)))
                if point == 'initial':
                    actual_initial = model.initial_control()
                    p['initial_formula_bitwise_reproduced'] = bool(torch.equal(actual_initial.view(torch.int64), u.view(torch.int64)))
                    if not p['initial_formula_bitwise_reproduced']:
                        raise RuntimeError('Pinned initial control differs from original production initial_control()')
                p['status'] = 'BASE_RUNNING'
                base, value, gradient = evaluate(u, point+'_base', True)
                p['base'] = base
                save()
                if base['status'] != 'EVALUATED':
                    raise RuntimeError('Base objective/gradient evaluation rejected')
                actual_j = value.cpu().numpy()
                actual_g = gradient.cpu().numpy()
                p['base_reproduction'] = dict(
                    J_bitwise=arrsha(actual_j) == arrsha(saved['objective']),
                    coordinate_gradient_bitwise=arrsha(actual_g) == arrsha(saved['coordinate_gradient']),
                    J_absolute_difference=abs(float(actual_j)-float(saved['objective'])),
                    gradient_max_absolute_difference=float(np.max(np.abs(actual_g-saved['coordinate_gradient']))))
                # A declared arithmetic repair intentionally computes a new base.
                # Old J/gradient differences above are retained, not relabelled reproduced.
                p['candidate_base_evaluated_at_original_control'] = True
                slopes = torch.sum(gradient[None]*directions, dim=(1, 2))
                paired = model.dt*torch.sum((gradient/model.dt)[None]*directions, dim=(1, 2))
                p['analytic_slopes'] = slopes.cpu().numpy().tolist()
                p['L2_pairings'] = paired.cpu().numpy().tolist()
                p['pairing_absolute_differences'] = torch.abs(slopes-paired).cpu().numpy().tolist()
                p['base_control_and_directions'] = archive(point+'_pairing', dict(
                    control=saved['control'], directions=direction_array,
                    coordinate_gradient=actual_g, analytic_slopes=slopes.cpu().numpy(), L2_pairings=paired.cpu().numpy()))
                try:
                    tangent, tangent_arrays = forward_tangents(model, u, directions, slopes)
                    tangent['status'] = 'EVALUATED'
                    tangent['artifact'] = archive(point+'_tangents', tangent_arrays)
                    p['tangent'] = tangent
                except BaseException as exc:
                    p['tangent'] = dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
                base_branches = observer.newton_checks.copy()
                base_j = float(value)
                for row_index, row in enumerate(p['rows']):
                    i, h = row['direction'], row['h']
                    for sign, factor in [('plus', 1), ('minus', -1)]:
                        try:
                            model.check_limit()
                        except BaseException as exc:
                            row[sign] = dict(status='NOT_RUN_RESOURCE_LIMIT', error=repr(exc))
                            continue
                        # Test the unconstrained J itself. Never project or clip.
                        perturbed = u+(factor*h)*directions[i]
                        label = point+'_d%02d_h%02d_%s' % (i, row_index % len(protocol['h']), sign)
                        observed, _, _ = evaluate(perturbed, label, False)
                        observed['actual_delta_L2'] = float(torch.sqrt(model.dt*torch.sum((perturbed-u)**2)))
                        observed['actual_delta_maxabs'] = float(torch.max(torch.abs(perturbed-u)))
                        observed['control_equals_base'] = bool(torch.equal(perturbed, u))
                        observed['actual_control_values_sha256'] = arrsha(perturbed.cpu().numpy())
                        observed['branch_changes_vs_base'] = int(np.count_nonzero(observer.newton_checks != base_branches))
                        observed['branch_comparison_scope'] = 'Newton residual-check counts, not a uniqueness proof for solution branches'
                        row[sign] = observed
                        save()
                    if row['plus']['status'] == row['minus']['status'] == 'EVALUATED':
                        row['metrics'] = difference_metrics(base_j, row['plus']['J'], row['minus']['J'], float(slopes[i]), h)
                        row['status'] = 'EVALUATED'
                    else:
                        row['status'] = 'PAIR_INCOMPLETE_OR_REJECTED'
                    save()
                p['status'] = 'TESTS_COMPLETED' if all(r['status'] == 'EVALUATED' for r in p['rows']) else 'TESTS_PARTIAL_OR_FAILED'
            except BaseException as exc:
                p.update(status='BASE_OR_POINT_FAILED', error=repr(exc), traceback=traceback.format_exc())
                for row in p['rows']:
                    if row['status'] == 'NOT_RUN':
                        row['status'] = 'NOT_RUN_BASE_OR_POINT_FAILED'
                        for sign in ('plus', 'minus'):
                            row[sign] = dict(status='NOT_RUN_BASE_OR_POINT_FAILED', error=repr(exc))
                model.invalidate_cache()
            p['seconds'] = time.perf_counter()-point_tick
            save()
        _, _, record['source_check_after_run'] = selfcheck()
        record['wrapper_sha256_after_run'] = {p.name: sha(p) for p in CANDIDATE.glob('*.py')}
        if record['wrapper_sha256_after_run'] != record['wrapper_sha256']:
            raise RuntimeError('Observation/checker source changed during execution')
        record['completed_tests'] = all(p['status'] == 'TESTS_COMPLETED' and p['tangent'] is not None and
            p['tangent']['status'] == 'EVALUATED' for p in record['points'].values())
        record['status'] = 'COMPLETED_TESTS_NOT_CERTIFIED' if record['completed_tests'] else 'PARTIAL_OR_FAILED_TESTS'
        record['memory'] = dict(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        save()
    except BaseException as exc:
        record.update(status='ENTRY_FAILED', error=repr(exc), traceback=traceback.format_exc())
        save()
    finally:
        record['output_files'] = {str(p.relative_to(out)): sha(p) for p in out.glob('*.npz')}
        save()
    print(json.dumps(dict(status=record['status'], case=args.case, completed_tests=record['completed_tests'],
                          numerical_accuracy_certified=False, output=str(out))))
    return 0 if record['completed_tests'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
