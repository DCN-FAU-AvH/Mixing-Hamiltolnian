#!/usr/bin/env python3
"""Run one qualified interface preset, then verify its complete mixing-rate curve.

Requires an already allocated CUDA GPU and the portable candidate folder.
No scheduler submission, parameter search, partial fit or reference recomputation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PRESETS = HERE / 'qualified_presets.json'
REQUIRED_SOURCES = {
    'interface_optimizer.py', 'run_optimize.py', 'run_rate.py', 'fast_polar_norm.py',
    'perf_pruned_polar_marker.py', 'perf_pruned_polar_pointwise.py',
    'source_manifest.json', 'eval_runtime/SOURCE_MANIFEST.json',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be an explicit positive finite number')
    return float(value)


def package_file(name):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError('Package paths must be relative strings')
    path = (HERE/name).resolve()
    if not path.is_relative_to(HERE) or not path.is_file():
        raise ValueError('Missing or nonportable package file: ' + name)
    return path


def check_sources(expected):
    if not isinstance(expected, dict) or not REQUIRED_SOURCES <= set(expected):
        raise ValueError('Preset source_sha256 must bind all required optimizer/evaluator files')
    if {'run_interface.py', 'qualified_presets.json'} & set(expected):
        raise ValueError('Entry/preset files must be excluded from source_sha256 to avoid a hash cycle')
    actual = {name: sha(package_file(name)) for name in expected}
    if actual != expected:
        raise ValueError('Qualified package source hash mismatch: ' + ', '.join(name for name in expected if actual[name] != expected[name]))
    return actual


def verified_full_rate(summary):
    """Inspect existing full-curve guards only; never solve a norm or refit."""
    fit = summary.get('rate_full_primary', {})
    if not (summary.get('status') == 'COMPLETE_VERIFIED' and summary.get('completed') is True
            and summary.get('verified') is True and summary.get('cn_calls_completed') == 5000
            and summary.get('norm_calls_returned') == 5001 and summary.get('norm_frames_recorded') == 5001
            and summary.get('norm_failure_count') == 0 and summary.get('norm_failure_frames') == []
            and summary.get('fit_interval') == [0.0, 5.0] and summary.get('partial_fits_prohibited') is True
            and fit.get('verified') is True and fit.get('qualification') == 'VERIFIED_FULL_CURVE'
            and fit.get('first_frame') == 0 and fit.get('last_frame') == 5000
            and fit.get('points') == 5001 and fit.get('interval') == [0.0, 5.0]):
        raise ValueError('A complete verified original 5001-point [0,5] curve is required')
    rate = fit.get('rate')
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate):
        raise ValueError('Complete-curve rate must be finite')
    return float(rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('D1', 'D2'), required=True)
    parser.add_argument('--out', type=Path, required=True, help='New result directory; existing directories are refused')
    parser.add_argument('--budget', type=float, default=3300.,
                        help='Optimization wall budget in seconds (default: 3300); rate budget comes from the preset')
    parser.add_argument('--updates', type=int, help='Explicit diagnostic override; disables preset certification, even if unchanged')
    args = parser.parse_args()
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error('--budget must be positive and finite')
    if args.updates is not None and args.updates < 0:
        parser.error('--updates must be nonnegative')
    out = args.out.resolve()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error('Cannot create a fresh output directory: ' + str(exc))
    started = time.monotonic()
    record = dict(status='STARTING', case=args.case, certified=False, rate_threshold_met=False,
                  stationarity_met=False, preset_update_budget_completed=False,
                  source=str(Path(__file__).resolve()), entry_sha256=sha(__file__),
                  preset_path=str(PRESETS), actual_cli=vars(args).copy(),
                  explicit_updates_override=args.updates is not None,
                  preset_configuration_status='NONCERTIFIED_PRESET' if args.updates is not None else 'PENDING',
                  slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), commands={}, children={})
    record['actual_cli']['out'] = str(out)
    child = None
    interrupted = None

    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        temporary = out/'summary.json.tmp'
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
        temporary.replace(out/'summary.json')

    def stop(signum, _frame):
        nonlocal interrupted
        interrupted = signum
        record['signal'] = signum
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass

    def launch(stage, command):
        nonlocal child
        if interrupted is not None:
            raise InterruptedError('Interrupted before '+stage)
        record['status'] = stage.upper()+'_RUNNING'
        record['commands'][stage] = command
        save()
        print(stage+': running; output in '+str(out/(stage+'.log')), flush=True)
        with (out/(stage+'.log')).open('w') as log:
            child = subprocess.Popen(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
            if interrupted is not None:
                child.send_signal(interrupted)
            returncode = child.wait()
        child = None
        record['children'][stage] = dict(returncode=returncode, log=stage+'.log')
        save()
        if interrupted is not None:
            raise InterruptedError('Interrupted during '+stage)
        if returncode != 0:
            raise RuntimeError(stage+' exited with code '+str(returncode)+'; saved outputs are retained')

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    save()
    try:
        preset_bytes = PRESETS.read_bytes()
        document = json.loads(preset_bytes)
        record['presets_sha256'] = hashlib.sha256(preset_bytes).hexdigest()
        if document.get('schema_version') != 1:
            raise ValueError('Unsupported qualified preset schema')
        preset = document['cases'][args.case]
        record['selected_preset'] = preset
        if preset.get('status') != 'QUALIFIED_RATE':
            raise ValueError(args.case+' has no QUALIFIED_RATE preset; refusing an untested configuration')
        record['source_sha256'] = check_sources(document['source_sha256'])
        ratio = positive(document['required_rate_ratio'], 'required_rate_ratio')
        rate_budget = positive(document['rate_budget_seconds'], 'rate_budget_seconds')
        if preset.get('backend') != 'support_pruned':
            raise ValueError('Qualified entry requires the support_pruned backend')
        if preset.get('policy') not in {'manuscript_pr','manuscript_pg','legacy_equivalent'}:
            raise ValueError('Unknown preset policy')
        if preset.get('step_policy') not in {'normalized_reset','l2_step_memory','l2_step_memory_all','bb1_pg'}:
            raise ValueError('Unknown preset step policy')
        updates = preset['updates']
        if not isinstance(updates, int) or isinstance(updates, bool) or updates <= 0:
            raise ValueError('Qualified preset updates must be an explicit positive integer')
        if args.updates is not None:
            updates = args.updates
        trial = positive(preset['trial_l2'], 'trial_l2')
        component = positive(preset['trial_component_bound'], 'trial_component_bound')

        reference = preset['fresh_sobolev_reference']
        if reference.get('verified') is not True:
            raise ValueError('Fresh Sobolev reference must be explicitly verified')
        reference_path = package_file(reference['summary_path'])
        if sha(reference_path) != reference['summary_sha256']:
            raise ValueError('Fresh Sobolev reference metadata hash mismatch')
        reference_summary = json.loads(reference_path.read_text())
        reference_rate = positive(verified_full_rate(reference_summary), 'fresh Sobolev reference rate')
        if (reference_rate != positive(reference['rate'], 'preset reference rate')
                or reference_summary.get('label') != 'sobolev_'+args.case
                or str(reference_summary.get('slurm_job_id')) != str(reference['source_job'])):
            raise ValueError('Fresh Sobolev reference case/rate/job does not match the preset')
        threshold = ratio*reference_rate
        if not math.isfinite(threshold):
            raise ValueError('Rate threshold is not finite')
        record.update(fresh_sobolev_reference=reference, required_rate_ratio=ratio,
                      required_rate=threshold, actual_updates=updates,
                      optimization_budget_seconds=args.budget, rate_budget_seconds=rate_budget)
        if args.updates is None:
            record['preset_configuration_status'] = 'QUALIFIED_PRESET'

        optimize_command = [sys.executable, str(HERE/'run_optimize.py'), '--case', args.case,
            '--origin', 'initial', '--backend', 'support_pruned', '--policy', preset['policy'],
            '--step-policy', preset['step_policy'], '--updates', str(updates), '--budget', str(args.budget),
            '--trial-l2', str(trial), '--trial-component-bound', str(component), '--out', str(out/'optimization')]
        launch('optimization', optimize_command)
        optimization_path = out/'optimization/summary.json'
        optimization = json.loads(optimization_path.read_text())
        control = out/'optimization/latest.npz'
        record['optimization'] = dict(status=optimization.get('status'),
            software_completed=optimization.get('software_completed'),
            accepted_updates=optimization.get('optimization',{}).get('accepted_updates'),
            objective=optimization.get('optimization',{}).get('objective'),
            summary_sha256=sha(optimization_path))
        record['stationarity_met'] = optimization.get('stationarity_met') is True
        record['preset_update_budget_completed'] = (
            record['optimization']['accepted_updates'] == preset['updates']
            or (optimization.get('status') == 'CONVERGED' and record['stationarity_met']))
        if not record['preset_update_budget_completed']:
            record['preset_configuration_status'] = 'NONCERTIFIED_PRESET'
        if (optimization.get('software_completed') is not True or not control.is_file()
                or optimization.get('case') != args.case or optimization.get('origin') != 'initial'
                or optimization.get('backend') != 'support_pruned'
                or optimization.get('source_manifest_sha256') != record['source_sha256']['source_manifest.json']
                or optimization.get('optimizer_sha256') != record['source_sha256']['interface_optimizer.py']):
            raise RuntimeError('No completed, source-bound optimization endpoint is available')
        control_hash = sha(control)
        record['endpoint_file_sha256'] = control_hash
        rate_command = [sys.executable, str(HERE/'run_rate.py'), '--control', str(control),
            '--control-key', 'control', '--out', str(out/'rate'), '--label', args.case+'_preset_endpoint',
            '--device', '0', '--budget', str(rate_budget)]
        launch('rate', rate_command)
        rate_path = out/'rate/summary.json'
        rate_summary = json.loads(rate_path.read_text())
        rate = verified_full_rate(rate_summary)
        if (rate_summary.get('control_file_sha256') != control_hash or sha(control) != control_hash
                or rate_summary.get('control_values_sha256') != optimization.get('final_control_sha256')
                or rate_summary.get('evaluation_source_manifest_sha256') != record['source_sha256']['eval_runtime/SOURCE_MANIFEST.json']
                or rate_summary.get('wrapper_sha256') != record['source_sha256']['run_rate.py']
                or rate_summary.get('fast_norm_sha256') != record['source_sha256']['fast_polar_norm.py']):
            raise RuntimeError('Rate result is not bound to the exact endpoint and qualified evaluator')
        check_sources(document['source_sha256'])
        if sha(reference_path) != reference['summary_sha256']:
            raise RuntimeError('Reference metadata changed during execution')
        record.update(rate_verified=True, rate=rate, ratio_to_fresh_sobolev=rate/reference_rate,
                      rate_threshold_met=rate>=threshold, rate_summary_sha256=sha(rate_path))
        preset_completed = args.updates is None and record['preset_update_budget_completed']
        record['certified'] = record['rate_threshold_met'] and preset_completed
        record['status'] = ('CERTIFIED_RATE' if record['certified'] else
                            ('COMPLETE_NONCERTIFIED_PRESET' if not preset_completed else 'RATE_BELOW_REQUIRED_THRESHOLD'))
    except BaseException as exc:
        record.update(status='INTERRUPTED' if interrupted is not None else 'FAILED', certified=False,
                      error=repr(exc), traceback=traceback.format_exc())
        print(str(exc), file=sys.stderr, flush=True)
    finally:
        save()
    print(json.dumps({key:record.get(key) for key in ('status','certified','rate','required_rate','stationarity_met')}), flush=True)
    return 0 if record['certified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
