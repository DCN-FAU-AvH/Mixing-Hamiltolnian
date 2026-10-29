"""Bounded no-GPU checker fixtures; no production numerical experiment."""
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
from common import HERE, PINS, difference_metrics, selfcheck, sha, write_json
from verify_gradient_return import audit, quadratic_windows, validate_output_path


def main():
    binding, protocol, source = selfcheck()
    tests = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        tests.append(dict(name=name, passed=True))

    def quadratic_rows(slope_used):
        return [dict(h=h, metrics=difference_metrics(2., 2.+3*h+2*h*h,
            2.-3*h+2*h*h, slope_used, h)) for h in protocol['h']]

    check('exact scalar quadratic exposes above-floor order-two windows', bool(quadratic_windows(quadratic_rows(3.))[1]))
    check('extra dt in slope is rejected by Taylor-order requirement', not quadratic_windows(quadratic_rows(.003))[1])
    check('missing dt in slope is rejected by Taylor-order requirement', not quadratic_windows(quadratic_rows(3000.))[1])
    floor_rows = [dict(h=h, metrics=difference_metrics(2., 2., 2., 0., h)) for h in protocol['h']]
    check('flat roundoff-dominated zeros never count as quadratic evidence', not quadratic_windows(floor_rows)[1])
    check('missing FD pairs cannot yield a quadratic window', not quadratic_windows([dict(h=h, metrics=None) for h in protocol['h']])[1])
    error = difference_metrics(1., 1.001, .999, .001, .001)
    check('scaled and strict relative diagnostics are kept distinct for small slopes', error['centered_scaled_error'] != error['centered_strict_relative_error'])
    with tempfile.TemporaryDirectory(prefix='gradient_protocol_software_') as temporary:
        copied = Path(temporary)/'candidate'
        shutil.copytree(HERE, copied, ignore=shutil.ignore_patterns('__pycache__'))
        file = copied/'frozen/C1/runtime/model_core.py'
        file.write_bytes(file.read_bytes()+b'\n# malformed-source-fixture\n')
        rejected = False
        try:
            selfcheck(copied)
        except ValueError:
            rejected = True
        check('modified frozen production source is rejected without adaptation', rejected)
    with tempfile.TemporaryDirectory(prefix='gradient_partial_return_') as temporary:
        result = Path(temporary)
        case = 'C1'; entry = binding['cases'][case]
        record = dict(case=case, slurm_job_id='987654321', production_job_id=entry['job_id'], source_manifest_sha256=entry['source_manifest_sha256'],
            protocol_sha256=PINS['protocol.json'], bindings_sha256=PINS['bindings.json'], fixed_protocol=protocol, entry=entry,
            wrapper_sha256={p.name: sha(p) for p in HERE.glob('*.py')}, optimization_executed=False, PDE_executed=False,
            projection_in_perturbations=False, points={})
        for point in protocol['points']:
            record['points'][point] = dict(status='BASE_OR_POINT_FAILED', base=None, tangent=None,
                rows=[dict(direction=i, h=h, status='NOT_RUN_BASE_OR_POINT_FAILED', metrics=None,
                           plus=dict(status='NOT_RUN'), minus=dict(status='NOT_RUN')) for i in range(3) for h in protocol['h']])
        write_json(result/'summary.json', record)
        assessed = audit(result, expected_job='987654321', expected_case='C1')
        check('partial failed endpoints remain unvalidated and do not crash assessor', assessed['integrity_pass'] and
              not assessed['completed_tests'] and not assessed['directional_evidence_pass'])
        for job, expected_case, name in [('987654322', 'C1', 'wrong diagnostic SLURM job is rejected'),
                                         ('987654321', 'D1', 'wrong diagnostic case is rejected')]:
            rejected = False
            try:
                audit(result, expected_job=job, expected_case=expected_case)
            except ValueError:
                rejected = True
            check(name, rejected)
        for output, name in [(result/'audit.json', 'writing into returned evidence is rejected'),
                             (HERE/'frozen/C1/audit.json', 'writing into frozen candidate package is rejected')]:
            rejected = False
            try:
                validate_output_path(output, result)
            except ValueError:
                rejected = True
            check(name, rejected)
    output = dict(status='PASS_SOFTWARE_ONLY', tests=tests, source_check=source,
                  production_numerical_validation_executed=False, torch_imported=False)
    print(json.dumps(output, indent=2))
    return output


if __name__ == '__main__':
    main()
