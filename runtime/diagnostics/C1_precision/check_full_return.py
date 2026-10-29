"""Candidate arithmetic-repair checker adapted transparently from original checker.

Completion, file/arithmetic integrity, and limited directional evidence are
reported separately. A completed test can fail every validation criterion.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import sys
CANDIDATE=Path(__file__).resolve().parent
sys.path.insert(0,str(CANDIDATE/'frozen_stage'))
from common import HERE, PINS, arrsha, difference_metrics, selfcheck, sha, write_json


def independent_terminal(arrays,dt=.001,epsilon=1e-8):
    """CPU fsum of four exact binary components, then unchanged edge formula."""
    hi,lo=arrays['endpoint'],arrays['endpoint_low'];n=hi.shape[1]
    chord=np.empty((2,n-1),dtype=np.float64)
    for j in range(2):
        chord[j]=np.fromiter((math.fsum((hi[j,i+1],-hi[j,i],lo[j,i+1],-lo[j,i])) for i in range(n-1)),dtype=np.float64,count=n-1)
    distance=np.sqrt(np.sum(chord**2,axis=0)+(epsilon/(n-1))**2)
    tangents=chord/distance[None]
    terminal=np.zeros((2,n),dtype=np.float64)
    terminal[:,0]=-tangents[:,0];terminal[:,-1]=tangents[:,-1]
    terminal[:,1:-1]=tangents[:,:-1]-tangents[:,1:]
    Q=np.array([[1e-5,0.],[0.,1e-5]])
    u=arrays['control'];penalty=.5*dt*np.sum(u*(u@Q));length=np.sum(distance)
    return -length+penalty,terminal,length,penalty,tangents


def quadratic_windows(rows, order_interval=(1.8, 2.2)):
    """Return every eligible 3-scale window; no best scale is selected."""
    intervals = []
    for left, right in zip(rows, rows[1:]):
        item = dict(h_left=left['h'], h_right=right['h'], eligible=False)
        if left.get('metrics') is not None and right.get('metrics') is not None:
            lm, rm = left['metrics'], right['metrics']
            good = True
            for sign in ('plus', 'minus'):
                a, b = lm['Taylor_'+sign+'_abs'], rm['Taylor_'+sign+'_abs']
                above = a > lm['Taylor_cancellation_floor'] and b > rm['Taylor_cancellation_floor']
                order = math.log(a/b)/math.log(left['h']/right['h']) if a > 0 and b > 0 else None
                item[sign+'_order'] = order
                item[sign+'_above_floor'] = above
                good = good and above and order is not None and order_interval[0] <= order <= order_interval[1]
            item['eligible'] = bool(good)
        intervals.append(item)
    windows = []
    for i in range(len(intervals)-1):
        if intervals[i]['eligible'] and intervals[i+1]['eligible']:
            windows.append(dict(indices=[i, i+1, i+2], h=[rows[k]['h'] for k in (i, i+1, i+2)]))
    return intervals, windows


def validate_output_path(output, result_dir):
    path = Path(output).resolve()
    if path.is_relative_to(Path(result_dir).resolve()) or path.is_relative_to(HERE.resolve()):
        raise ValueError('Audit output must be outside both returned evidence and the frozen candidate package')
    if path.exists():
        raise ValueError('Refuse to overwrite prior independent audit')
    return path


def audit(result_dir, *, expected_job, expected_case, expected_manifest):
    binding, protocol, checked = selfcheck()
    result_dir = Path(result_dir).resolve()
    record = json.loads((result_dir/'summary.json').read_text())
    source_pin=CANDIDATE/'FULL_SOURCE_MANIFEST.json'
    if sha(source_pin)!=expected_manifest or record.get('candidate_source_manifest_sha256')!=expected_manifest:raise ValueError('External candidate source binding mismatch')
    for path,digest in json.loads(source_pin.read_text())['files'].items():
        if sha(CANDIDATE/path)!=digest:raise ValueError('Candidate source/input changed:'+path)
    if record.get('case') != expected_case:
        raise ValueError('Unexpected diagnostic case: expected '+str(expected_case)+', received '+str(record.get('case')))
    if not expected_job or str(record.get('slurm_job_id')) != str(expected_job):
        raise ValueError('Unexpected diagnostic SLURM job: expected '+str(expected_job)+', received '+str(record.get('slurm_job_id')))
    failures = []
    qualifications = []
    checks = 0

    def require(condition, message):
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(message)
        return bool(condition)

    def load(artifact):
        path = result_dir/artifact['file']
        if not path.resolve().is_relative_to(result_dir) or not require(sha(path) == artifact['sha256'], 'Output file hash: '+str(path)):
            raise ValueError('Output artifact integrity failed')
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k].copy() for k in data.files}
        require(set(arrays) == set(artifact['arrays']), 'Artifact keys differ: '+path.name)
        for key, value in arrays.items():
            pin = artifact['arrays'][key]
            require(list(value.shape) == pin['shape'] and str(value.dtype) == pin['dtype'] and arrsha(value) == pin['sha256'],
                    'Artifact array metadata/value pin: '+path.name+'/'+key)
        return arrays

    full_pin=json.loads((CANDIDATE/'full_inputs/manifest.json').read_text())
    require(sha(CANDIDATE/'full_inputs/manifest.json')==record['precision_candidate']['full_input_manifest_sha256'],'Full input manifest identity')
    old_path=CANDIDATE/'full_inputs/old_gradient_summary.json'
    require(sha(old_path)==full_pin['old_gradient_summary_sha256'],'Old failed gradient summary identity')
    old=json.loads(old_path.read_text())
    require(old['slurm_job_id']=='1848962','Original failed record job')
    require(record['precision_candidate']['gradient_formula_changed'] is False,'Gradient formula changed')
    require(set(record['wrapper_sha256'])=={p.name for p in CANDIDATE.glob('*.py')},'Exact candidate source set')
    actual_outputs={p.name:sha(p) for p in result_dir.glob('*.npz')}
    require(record.get('output_files')==actual_outputs,'Exact output inventory and archive hashes')
    with np.load(CANDIDATE/'full_inputs/actual_x0.npz',allow_pickle=False) as init:actual_x0=init['actual_x0']
    require(sha(CANDIDATE/'full_inputs/actual_x0.npz')==full_pin['actual_initial_sha256'],'Actual initial archive identity')
    require(record['precision_candidate']['actual_x0_values_sha256']==arrsha(actual_x0),'Actual initial value identity')
    case = record['case']
    entry = binding['cases'][case]
    m, dt = entry['steps'], entry['dt']
    require(record['production_job_id'] == entry['job_id'], 'Wrong source optimization job')
    require(record['protocol_sha256'] == PINS['protocol.json'] and record['bindings_sha256'] == PINS['bindings.json'], 'Protocol/binding identity')
    require(record['fixed_protocol'] == protocol and record['entry'] == entry, 'Record protocol or source binding changed')
    require(record['source_manifest_sha256'] == entry['source_manifest_sha256'], 'Native source identity')
    require(record['optimization_executed'] is False and record['PDE_executed'] is False and record['projection_in_perturbations'] is False, 'Scope markers changed')
    for name, digest in record['wrapper_sha256'].items():
        require(sha(CANDIDATE/name) == digest, 'Wrapper changed since recorded execution: '+name)
    if 'wrapper_sha256_after_run' in record:
        require(record['wrapper_sha256_after_run'] == record['wrapper_sha256'], 'Wrapper changed during execution')
    require(set(record.get('imported_production_modules',{}))=={'model_core','cached_marker','graph_cached_marker','graph_marker','utils','utils.ODE_solver','utils.tools','utils.tools_polar','utils.validated_midpoint','fused_marker','triton_pointwise'},'Exact imported original module set')
    if 'imported_production_modules' in record:
        for name, origin in record['imported_production_modules'].items():
            require(origin['file'] in entry['source_files'] and origin['sha256'] == entry['source_files'][origin['file']]['sha256'],
                    'Imported production module identity differs: '+name)
        require('A100' in record['environment']['GPU'] and record['environment']['dtype'] == 'float64', 'Required device/precision not recorded')
        configuration = record['model_configuration']
        require(configuration['dt'] == .001 and configuration['epsilon'] == 1e-8 and configuration['midpoint_tol'] == 2e-16
                and configuration['max_newton_checks'] == 30 and configuration['config']['steps'] == m
                and configuration['config']['markers'] == 100000, 'Production model settings differ')
    require(set(record['points']) == set(protocol['points']), 'Initial/final point coverage')
    directions = np.load(HERE/entry['directions']['file'], allow_pickle=False)
    assessments = {}

    def solve_quality(observed, arrays, gradient):
        diagnostics = observed['diagnostics']
        if observed['status']=='EVALUATED':
            layout=require(all(k in arrays and arrays[k].shape==(2,100000) and arrays[k].dtype==np.float64 and np.isfinite(arrays[k]).all() for k in ['endpoint','endpoint_low']),'DD endpoint layout/dtype/finite')
            if not layout:return False
            selected=np.asarray(full_pin['selected_marker_indices'],dtype=np.int64)
            require(np.array_equal(arrays['selected_marker_indices'],selected),'Fixed selected indices')
            trace_layout=True
            for key,shape in [('selected_trajectory_high',(1001,2,len(selected))),('selected_trajectory_low',(1001,2,len(selected))),('selected_midpoints_high_low',(1000,4,len(selected))),('selected_signed_residuals',(1000,2,len(selected)))]:
                trace_layout=require(key in arrays and arrays[key].shape==shape and arrays[key].dtype==np.float64 and np.isfinite(arrays[key]).all(),'Selected trace layout/finite:'+key) and trace_layout
            if not trace_layout:return False
            require(np.array_equal(arrays['selected_trajectory_high'][-1],arrays['endpoint'][:,selected]) and np.array_equal(arrays['selected_trajectory_low'][-1],arrays['endpoint_low'][:,selected]),'Selected endpoint identity')
            require(np.array_equal(arrays['selected_trajectory_high'][0].view(np.uint64),actual_x0[:,selected].view(np.uint64)) and np.all(arrays['selected_trajectory_low'][0]==0),'Selected actual initial-state bits/zero low')
            if not require(arrays['control'].shape==(m,2) and arrays['control'].dtype==np.float64 and np.isfinite(arrays['control']).all(),'Control layout/finite'):return False
            if not require(arrays['J'].shape==() and arrays['J'].dtype==np.float64 and np.isfinite(arrays['J']),'Objective layout/dtype/finite'):return False
            recomputed_j,_,length,penalty,_=independent_terminal(arrays)
            arithmetic_floor=64*np.finfo(float).eps*max(1.,abs(length),abs(penalty),abs(recomputed_j))
            require(abs(float(arrays['J'])-recomputed_j)<=arithmetic_floor,'Independent DD-chord terminal/full-Q objective reconstruction')
            if gradient:
                gkeys=['coordinate_gradient','time_L2_gradient']
                if not require(all(k in arrays and arrays[k].shape==(m,2) and arrays[k].dtype==np.float64 and np.isfinite(arrays[k]).all() for k in gkeys),'Coordinate/timeL2 gradient layout/dtype/finite'):return False
                expected_l2=arrays['coordinate_gradient']/dt
                require(np.all(abs(arrays['time_L2_gradient']-expected_l2)<=8*np.finfo(float).eps*np.maximum(1.,abs(expected_l2))),'TimeL2 gradient scaling arithmetic')
        f, a, counts = arrays['forward_diagnostics'], arrays['adjoint_diagnostics'], arrays['newton_checks']
        shape_ok = require(f.shape == (m, 5) and a.shape == (m, 4) and counts.shape == (m,), 'Diagnostic shapes')
        if observed['status'] != 'EVALUATED' or not shape_ok:
            return False
        require(diagnostics['forward_completed_intervals'] == m, 'Forward traversal incomplete')
        require(diagnostics['adjoint_completed_intervals'] == (m if gradient else 0), 'Adjoint traversal count')
        require(np.isfinite(f[:, [0, 1, 4]]).all() and (f[:, 1] > 0).all(), 'Nonfinite residual/domain diagnostic')
        require(np.all((counts >= 1) & (counts <= 30)), 'Newton count beyond unchanged production limit')
        measured = counts > 1
        require(np.isfinite(f[measured, 2:4]).all() and np.isnan(f[~measured, 2:4]).all(), 'Newton matrix observation mask')
        require((f[measured, 2] >= 1e-14).all() and (f[measured, 3] >= 1-16*np.finfo(float).eps).all(), 'Observed production matrix guard/conditioning')
        forward_ok = bool(np.all(f[:, 0] <= f[:, 1]))
        domain_ok = bool(np.max(f[:, 4]) <= protocol['assessment']['containment_tolerance'])
        if gradient:
            require(np.isfinite(a).all(), 'Nonfinite adjoint diagnostics')
            require((a[:, 2] >= 1e-14).all() and (a[:, 3] >= 1-16*np.finfo(float).eps).all(), 'Adjoint determinant/condition diagnostic')
            adjoint_ok = bool(np.max(a[:, 1]) <= protocol['assessment']['adjoint_normalized_residual_threshold'])
        else:
            require(np.isnan(a).all(), 'Unexpected adjoint data in value-only evaluation')
            adjoint_ok = True
        return forward_ok and domain_ok and adjoint_ok

    for point in protocol['points']:
        p = record['points'][point]
        with np.load(HERE/entry['points'][point]['file'], allow_pickle=False) as archive:
            saved = {k: archive[k].copy() for k in archive.files}
        expected_rows = [(i, h) for i in range(3) for h in protocol['h']]
        require([(r['direction'], r['h']) for r in p['rows']] == expected_rows, 'Full h/direction grid: '+point)
        assessment = dict(status=p['status'], base_control_fixed_and_evaluated=False, tangent_pass=False,
                          all_solve_quality=False, directions=[])
        assessments[point] = assessment
        if p.get('base') is None:
            qualifications.append(point+': no usable base evaluation; all directional evidence pending')
            continue
        base_arrays = load(p['base']['artifact'])
        require(arrsha(base_arrays['control']) == arrsha(saved['control']), 'Base control differs from pinned production: '+point)
        if p['base']['status'] != 'EVALUATED' or 'J' not in base_arrays:
            qualifications.append(point+': production base solve failed')
            continue
        require(base_arrays['J'].shape==() and np.isfinite(base_arrays['J']), 'Candidate base J malformed')
        require(base_arrays['coordinate_gradient'].shape==(m,2) and np.isfinite(base_arrays['coordinate_gradient']).all(), 'Candidate base gradient malformed')
        reproduced = arrsha(base_arrays['control']) == arrsha(saved['control']) and p.get('candidate_base_evaluated_at_original_control') is True
        assessment['base_control_fixed_and_evaluated'] = reproduced
        assessment['old_production_J_bitwise_equal'] = arrsha(base_arrays['J']) == arrsha(saved['objective'])
        assessment['old_production_gradient_bitwise_equal'] = arrsha(base_arrays['coordinate_gradient']) == arrsha(saved['coordinate_gradient'])
        quality = [solve_quality(p['base'], base_arrays, True)]
        if not reproduced or 'base_control_and_directions' not in p:
            qualifications.append(point+': strict base reproduction gate did not permit tests')
            continue
        pair = load(p['base_control_and_directions'])
        pair_ok=require(pair['coordinate_gradient'].shape==(m,2) and pair['coordinate_gradient'].dtype==np.float64 and np.isfinite(pair['coordinate_gradient']).all(),'Pairing gradient layout/finite')
        pair_ok=require(pair['directions'].shape==(3,m,2) and pair['directions'].dtype==np.float64 and np.isfinite(pair['directions']).all(),'Direction layout/finite') and pair_ok
        pair_ok=require(all(pair[k].shape==(3,) and pair[k].dtype==np.float64 and np.isfinite(pair[k]).all() for k in ['analytic_slopes','L2_pairings']),'Pairing slope layout/finite') and pair_ok
        if not pair_ok:continue
        require(arrsha(pair['directions']) == arrsha(directions), 'Actual directions differ from predeclared arrays')
        require(arrsha(pair['control']) == arrsha(saved['control']) and arrsha(pair['coordinate_gradient']) == arrsha(base_arrays['coordinate_gradient']), 'Pairing uses different control/gradient')
        analytic = np.sum(pair['coordinate_gradient'][None]*directions, axis=(1, 2))
        absolute_sum = np.sum(np.abs(pair['coordinate_gradient'][None]*directions), axis=(1, 2))
        pairing_floor = 64*np.finfo(float).eps*np.maximum(1., absolute_sum)
        require(np.all(np.abs(pair['analytic_slopes']-analytic) <= pairing_floor), 'Coordinate-gradient slope arithmetic (possible extra/missing dt)')
        require(np.all(np.abs(pair['L2_pairings']-analytic) <= pairing_floor), 'Time-L2 derivative pairing')
        require(p['analytic_slopes'] == pair['analytic_slopes'].tolist(), 'Reported analytic slopes differ from saved arrays')
        tangent = p.get('tangent')
        if tangent is not None and tangent['status'] == 'EVALUATED':
            ta = load(tangent['artifact'])
            tr = ta['tangent_trace']
            tangent_ok=require(tr.shape == (m, 8) and np.isfinite(tr).all(), 'Tangent trace incomplete/nonfinite')
            tangent_ok=require(ta['final_tangents'].shape == (3, 2, entry['markers']) and np.isfinite(ta['final_tangents']).all(), 'Tangent endpoint malformed/nonfinite') and tangent_ok
            tangent_ok=require(ta['final_tangents'].dtype==np.float64 and tr.dtype==np.float64,'Tangent field dtype') and tangent_ok
            tangent_ok=require(all(ta[k].shape==(3,) and ta[k].dtype==np.float64 and np.isfinite(ta[k]).all() for k in ['tangent_terminal_terms','tangent_penalty_terms','tangent_absolute_summands']),'Tangent scalar layout/finite') and tangent_ok
            if not tangent_ok:continue
            _,terminal,_,_,units=independent_terminal(base_arrays)
            terms=-terminal[None]*ta['final_tangents']
            penalty_terms=dt*(base_arrays['control']@np.array([[1e-5,0.],[0.,1e-5]]))[None]*directions
            terminal_sum=np.sum(terms,axis=(1,2));penalty_sum=np.sum(penalty_terms,axis=(1,2))
            absolute_sums=np.sum(abs(terms),axis=(1,2))+np.sum(abs(penalty_terms),axis=(1,2))
            # Unit-vector subtraction can cancel before its product with z.
            # This reconstruction-only bound includes that formation error.
            # The ORIGINAL scientific tolerance below still uses absolute_summands.
            formation_scale=np.sum(abs(units)[None]*(abs(ta['final_tangents'][:,:,:-1])+abs(ta['final_tangents'][:,:,1:])),axis=(1,2))+np.sum(abs(penalty_terms),axis=(1,2))
            audit_floor=128*np.finfo(float).eps*np.maximum(1.,formation_scale)
            require(np.all(abs(ta['tangent_terminal_terms']-terminal_sum)<=audit_floor),'Independent tangent terminal contraction')
            require(np.all(abs(ta['tangent_penalty_terms']-penalty_sum)<=audit_floor),'Independent tangent full-Q penalty contraction')
            require(np.all(abs(ta['tangent_absolute_summands']-absolute_sums)<=audit_floor),'Independent tangent absolute-summand scale')
            tangent_guard = bool(np.isfinite(tr).all() and np.min(tr[:, 0]) >= 1e-14 and np.min(tr[:, 1]) >= 1-16*np.finfo(float).eps
                                 and np.max(tr[:, 2:5]) <= protocol['assessment']['tangent_normalized_residual_threshold'])
            tvalues = ta['tangent_terminal_terms']+ta['tangent_penalty_terms']
            absolute = np.abs(tvalues-pair['analytic_slopes'])
            floor = 64*np.finfo(float).eps*(ta['tangent_absolute_summands']+np.abs(pair['analytic_slopes']))
            tolerance = np.maximum(1e-8*np.maximum(1., np.maximum(np.abs(tvalues), np.abs(pair['analytic_slopes']))), floor)
            require(len(tangent['rows']) == 3, 'Missing tangent rows')
            for i in range(3):
                row = tangent['rows'][i]
                require(row['tangent_slope'] == float(tvalues[i]) and row['adjoint_slope'] == float(pair['analytic_slopes'][i]), 'Tangent/adjoint saved slope mismatch')
                require(row['diagnostic_pass'] == bool(absolute[i] <= tolerance[i]), 'Tangent pass flag mismatch')
            assessment['tangent_pass'] = bool(tangent_guard and np.all(absolute <= tolerance))
            assessment['accepted_midpoint_min_abs_det'] = float(np.min(tr[:, 0]))
            assessment['accepted_midpoint_max_cond_inf'] = float(np.max(tr[:, 1]))
            assessment['tangent_max_normalized_residual'] = float(np.max(tr[:, 2:5]))
        else:
            qualifications.append(point+': independent forward-tangent diagnostic missing/failed')
        base_j = float(base_arrays['J'])
        for row in p['rows']:
            i, h = row['direction'], row['h']
            for sign, factor in [('plus', 1), ('minus', -1)]:
                observed = row[sign]
                if 'artifact' not in observed:
                    quality.append(False)
                    continue
                arrays = load(observed['artifact'])
                expected = saved['control']+(factor*h)*directions[i]
                require(arrsha(arrays['control']) == arrsha(expected), 'Actual perturbation differs (projection/clipping or wrong h/direction): '+point+'/'+str(i)+'/'+str(h)+'/'+sign)
                require(observed['actual_control_values_sha256'] == arrsha(arrays['control']), 'Recorded perturbation value hash')
                oldrow=next(r for r in old['points'][point]['rows'] if r['direction']==i and r['h']==h)
                require(arrsha(arrays['control'])==oldrow[sign]['artifact']['arrays']['control']['sha256'],'Exact control identity against1848962')
                quality.append(solve_quality(observed, arrays, False))
                if observed['status'] == 'EVALUATED':
                    require(arrays['J'].shape == () and np.isfinite(arrays['J']), 'Malformed objective scalar')
                    require(observed['J'] == float(arrays['J']), 'Reported objective differs from raw scalar')
            both = row['plus']['status'] == row['minus']['status'] == 'EVALUATED'
            if both:
                expected_metrics = difference_metrics(base_j, row['plus']['J'], row['minus']['J'], p['analytic_slopes'][i], h)
                require(row['metrics'] == expected_metrics, 'FD/Taylor metric differs from raw objective arithmetic')
            else:
                require(row.get('metrics') is None, 'Failed/incomplete solve was given derivative evidence')
        for i in range(3):
            rows = [r for r in p['rows'] if r['direction'] == i]
            intervals, windows = quadratic_windows(rows)
            centered = [r['h'] for r in rows if r.get('metrics') is not None
                        and r['metrics']['centered_scaled_error'] <= protocol['assessment']['centered_relative_threshold']]
            overlap = [w for w in windows if any(h in centered for h in w['h'])]
            assessment['directions'].append(dict(direction=i, name=protocol['direction_names'][i],
                all_scale_rows=[dict(h=r['h'], status=r['status'], metrics=r.get('metrics')) for r in rows],
                consecutive_order_intervals=intervals, all_quadratic_windows=windows,
                centered_scaled_threshold_passing_h=centered,
                quadratic_windows_with_centered_support=overlap,
                evidence_at_predeclared_scales=bool(overlap), best_h_selected=False))
        assessment['all_solve_quality'] = bool(all(quality) and len(quality) == 67)
        assessment['finite_direction_evidence_pass'] = bool(assessment['base_control_fixed_and_evaluated'] and assessment['tangent_pass']
            and assessment['all_solve_quality'] and all(d['evidence_at_predeclared_scales'] for d in assessment['directions']))
    completed = all(record['points'][p]['status'] == 'TESTS_COMPLETED' and (record['points'][p].get('tangent') or {}).get('status') == 'EVALUATED'
                    for p in protocol['points'])
    numerical = bool(completed and not failures and all(assessments[p].get('finite_direction_evidence_pass', False) for p in protocol['points']))
    return dict(schema=1, precision_candidate='DD forward + stable terminal chord arithmetic',old_gradient_job_retained='1848962',source_job=entry['job_id'], diagnostic_job=str(expected_job), case=case,
                integrity_pass=not failures, integrity_checks=checks, integrity_failures=failures,
                completed_tests=completed, directional_evidence_pass=numerical,
                full_gradient_accuracy_proved=False, convergence_proved=False,
                qualifications=qualifications, points=assessments,
                scope='Fixed-discretization, three predeclared directions and scales at initial/final production controls only',
                statement='COMPLETED_TESTS is separate from finite-direction evidence; all failed/saturated scales retained')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', required=True, type=Path)
    parser.add_argument('--expected-job', required=True, help='Actual diagnostic SLURM job ID, supplied independently of the return')
    parser.add_argument('--expected-case', required=True, choices=('C1',))
    parser.add_argument('--expected-source-manifest', required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = validate_output_path(args.out, args.result_dir) if args.out else None
    try:
        result = audit(args.result_dir, expected_job=args.expected_job, expected_case=args.expected_case, expected_manifest=args.expected_source_manifest)
    except Exception as exc:
        # Malformed evidence fails closed and still produces an audit record.
        result=dict(integrity_pass=False,completed_tests=False,directional_evidence_pass=False,
                    full_gradient_accuracy_proved=False,status='EVIDENCE_OR_CHECKER_EXCEPTION',error=repr(exc),
                    diagnostic_job=args.expected_job,case=args.expected_case)
    if args.out:
        write_json(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'points'}, indent=2))
    return 0 if result['integrity_pass'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
