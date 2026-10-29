"""Independent no-GPU audit of raw fixed-gradient return arrays.

Completion, file/arithmetic integrity, and limited directional evidence are
reported separately. A completed test can fail every validation criterion.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from common import HERE, PINS, arrsha, difference_metrics, selfcheck, sha, write_json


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


def audit(result_dir, *, expected_job, expected_case):
    binding, protocol, checked = selfcheck()
    result_dir = Path(result_dir).resolve()
    record = json.loads((result_dir/'summary.json').read_text())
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

    case = record['case']
    entry = binding['cases'][case]
    m, dt = entry['steps'], entry['dt']
    require(record['production_job_id'] == entry['job_id'], 'Wrong source optimization job')
    require(record['protocol_sha256'] == PINS['protocol.json'] and record['bindings_sha256'] == PINS['bindings.json'], 'Protocol/binding identity')
    require(record['fixed_protocol'] == protocol and record['entry'] == entry, 'Record protocol or source binding changed')
    require(record['source_manifest_sha256'] == entry['source_manifest_sha256'], 'Native source identity')
    require(record['optimization_executed'] is False and record['PDE_executed'] is False and record['projection_in_perturbations'] is False, 'Scope markers changed')
    for name, digest in record['wrapper_sha256'].items():
        require(sha(HERE/name) == digest, 'Wrapper changed since recorded execution: '+name)
    if 'wrapper_sha256_after_run' in record:
        require(record['wrapper_sha256_after_run'] == record['wrapper_sha256'], 'Wrapper changed during execution')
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
        assessment = dict(status=p['status'], base_reproduced=False, tangent_pass=False,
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
        require(arrsha(base_arrays['J']) == arrsha(saved['objective']), 'Base J differs from saved production bits: '+point)
        require(arrsha(base_arrays['coordinate_gradient']) == arrsha(saved['coordinate_gradient']), 'Base coordinate gradient differs from production bits: '+point)
        reproduced = arrsha(base_arrays['J']) == arrsha(saved['objective']) and arrsha(base_arrays['coordinate_gradient']) == arrsha(saved['coordinate_gradient'])
        assessment['base_reproduced'] = reproduced
        quality = [solve_quality(p['base'], base_arrays, True)]
        if not reproduced or 'base_control_and_directions' not in p:
            qualifications.append(point+': strict base reproduction gate did not permit tests')
            continue
        pair = load(p['base_control_and_directions'])
        require(arrsha(pair['directions']) == arrsha(directions), 'Actual directions differ from predeclared arrays')
        require(arrsha(pair['control']) == arrsha(saved['control']) and arrsha(pair['coordinate_gradient']) == arrsha(saved['coordinate_gradient']), 'Pairing uses different control/gradient')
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
            require(tr.shape == (m, 8) and np.isfinite(tr).all(), 'Tangent trace incomplete/nonfinite')
            require(ta['final_tangents'].shape == (3, 2, entry['markers']) and np.isfinite(ta['final_tangents']).all(), 'Tangent endpoint malformed/nonfinite')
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
        assessment['finite_direction_evidence_pass'] = bool(assessment['base_reproduced'] and assessment['tangent_pass']
            and assessment['all_solve_quality'] and all(d['evidence_at_predeclared_scales'] for d in assessment['directions']))
    completed = all(record['points'][p]['status'] == 'TESTS_COMPLETED' and (record['points'][p].get('tangent') or {}).get('status') == 'EVALUATED'
                    for p in protocol['points'])
    numerical = bool(completed and not failures and all(assessments[p].get('finite_direction_evidence_pass', False) for p in protocol['points']))
    return dict(schema=1, source_job=entry['job_id'], diagnostic_job=str(expected_job), case=case,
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
    parser.add_argument('--expected-case', required=True, choices=('C1', 'C2', 'D1', 'D2'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = validate_output_path(args.out, args.result_dir) if args.out else None
    result = audit(args.result_dir, expected_job=args.expected_job, expected_case=args.expected_case)
    if args.out:
        write_json(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'points'}, indent=2))
    return 0 if result['integrity_pass'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
