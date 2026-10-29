"""No-GPU integrity and arithmetic helpers for the fixed gradient protocol."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
PINS = {'bindings.json': '920c8b6d738e34c8b41c853ba9a2dc97c587d9480fe27b9c70f5f4bed38f94fb',
        'protocol.json': 'cc221f391ec84bc267d585d9615d8271dddf511d220a9e06661607c855663107'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrsha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def safe_path(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError('Path escapes pinned package: ' + str(relative))
    return path


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_float': repr(value)}
    return value


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def selfcheck(root=HERE):
    """No Torch import, kernels, optimization, GPU allocation, or scheduler call."""
    root = Path(root).resolve()
    for name, digest in PINS.items():
        if sha(root/name) != digest:
            raise ValueError('Fixed predeclared protocol/binding changed: ' + name)
    binding = json.loads((root/'bindings.json').read_text())
    protocol = json.loads((root/'protocol.json').read_text())
    if protocol['h'] != [10.**(-k) for k in range(2, 13)]:
        raise ValueError('Perturbation grid changed')
    report = {}
    for case, entry in binding['cases'].items():
        frozen = safe_path(root, entry['frozen_root'])
        for rel, pin in entry['source_files'].items():
            if sha(safe_path(frozen, rel)) != pin['sha256']:
                raise ValueError('Frozen source changed: ' + case + '/' + rel)
        native_name = 'SOURCE_MANIFEST.json' if case.startswith('C') else 'source_manifest.json'
        if sha(frozen/native_name) != entry['source_manifest_sha256']:
            raise ValueError('Native production source manifest changed')
        native = json.loads((frozen/native_name).read_text())
        native_files = native['files'] if case.startswith('C') else native
        for rel, pin in native_files.items():
            actual = rel if case.startswith('C') or rel.startswith('inputs/') else 'runtime/' + rel
            if sha(safe_path(frozen, actual)) != pin['sha256']:
                raise ValueError('Native manifest closure mismatch: ' + actual)
        summary_pin = entry['source_summary']
        if sha(safe_path(root, summary_pin['file'])) != summary_pin['sha256']:
            raise ValueError('Source optimization summary changed')
        summary = json.loads(safe_path(root, summary_pin['file']).read_text())
        if (str(summary['slurm_job_id']) != entry['job_id'] or summary['case'] != case
                or summary['source_manifest_sha256'] != entry['source_manifest_sha256']
                or summary['backend'] != entry['backend']
                or summary['optimization']['accepted_updates'] != 100
                or summary['status'] != 'UPDATE_LIMIT_UNCONVERGED'
                or summary['stationarity_met'] is not False):
            raise ValueError('Wrong production source endpoint: ' + case)
        for point, pin in entry['points'].items():
            path = safe_path(root, pin['file'])
            if sha(path) != pin['sha256']:
                raise ValueError('Checkpoint file changed')
            with np.load(path, allow_pickle=False) as data:
                if set(data.files) != set(pin['arrays']):
                    raise ValueError('Malformed checkpoint keys')
                for key, item in pin['arrays'].items():
                    array = data[key]
                    if (list(array.shape) != item['shape'] or str(array.dtype) != item['dtype']
                            or arrsha(array) != item['sha256'] or not np.isfinite(array).all()):
                        raise ValueError('Malformed or changed checkpoint array: ' + key)
                if data['control'].shape != (entry['steps'], 2) or data['control'].dtype != np.float64:
                    raise ValueError('Malformed control dimensions or precision')
                if np.sqrt(entry['dt'] * np.sum(data['control']**2)) > 10*(1+8*np.finfo(float).eps):
                    raise ValueError('Pinned base control outside original ball')
                if point == 'final' and arrsha(data['control']) != summary['final_control_sha256']:
                    raise ValueError('Final control value pin does not match production summary')
                if float(data['objective']) != pin['objective']:
                    raise ValueError('Checkpoint objective changed')
        d_pin = entry['directions']
        d_path = safe_path(root, d_pin['file'])
        d = np.load(d_path, allow_pickle=False)
        if sha(d_path) != d_pin['sha256'] or arrsha(d) != d_pin['values_sha256']:
            raise ValueError('Predeclared directions changed')
        if d.dtype != np.float64 or d.shape != (3, entry['steps'], 2) or not np.isfinite(d).all():
            raise ValueError('Malformed direction arrays')
        norms = np.sqrt(entry['dt']*np.sum(d*d, axis=(1, 2)))
        gram = entry['dt']*(d.reshape(3, -1) @ d.reshape(3, -1).T)
        if max(abs(norms-1)) > 8*np.finfo(float).eps or np.linalg.matrix_rank(gram) != 3:
            raise ValueError('Directions lack unit L2 norm or linear independence')
        report[case] = dict(job=entry['job_id'], source_files=len(entry['source_files']),
                            direction_norms=norms.tolist(), direction_Gram=gram.tolist())
    return binding, protocol, dict(status='PASS_SOURCE_INPUT_PROTOCOL_ONLY', cases=report,
                                  numerical_validation_executed=False, gpu_imported=False)


def difference_metrics(base, plus, minus, slope, h):
    central = (plus-minus)/(2*h)
    positive = plus-base-h*slope
    negative = minus-base+h*slope
    floor = 64*np.finfo(float).eps*max(1., abs(base), abs(plus), abs(minus))
    strict_denominator = max(abs(central), abs(slope))
    return dict(h=h, Jbase=base, Jplus=plus, Jminus=minus, analytic_slope=slope,
                centered_difference=central, centered_absolute_error=abs(central-slope),
                centered_scaled_error=abs(central-slope)/max(1., abs(slope)),
                centered_scaled_error_note='max(1,abs(slope)) normalization is not a conventional relative error for small slopes',
                centered_strict_relative_error=abs(central-slope)/strict_denominator if strict_denominator > 0 else None,
                centered_strict_relative_denominator=strict_denominator,
                Taylor_plus_signed=positive, Taylor_minus_signed=negative,
                Taylor_plus_abs=abs(positive), Taylor_minus_abs=abs(negative),
                Taylor_plus_over_h2=positive/h**2, Taylor_minus_over_h2=negative/h**2,
                Taylor_cancellation_floor=floor, centered_cancellation_floor=floor/h)
