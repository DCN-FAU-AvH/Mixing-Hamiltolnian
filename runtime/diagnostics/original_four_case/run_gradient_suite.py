"""One sequential, predeclared set of fixed-production gradient diagnostics."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ORDER = ('D1', 'D2', 'C1', 'C2')
GLOBAL_BUDGET = 80000.0
CASE_BUDGET = 20000.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = HERE/'results/gradient'
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    record = dict(status='STARTING', slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  order=list(ORDER), global_budget_seconds=GLOBAL_BUDGET,
                  case_budget_seconds=CASE_BUDGET, runs=[],
                  no_optimizer=True, no_transport=True, no_retries=True)
    def save():
        record['elapsed_seconds'] = time.perf_counter()-start
        temp = out/'suite_summary.json.tmp'
        temp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        temp.replace(out/'suite_summary.json')
    try:
        if not record['slurm_job_id']:
            raise RuntimeError('Slurm allocation required')
        manifest = json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
        record['source_manifest_sha256'] = sha(HERE/'SOURCE_MANIFEST.json')
        for relative, pin in manifest['files'].items():
            expected = pin if isinstance(pin,str) else pin['sha256']
            if sha(HERE/relative) != expected:
                raise RuntimeError('Frozen source mismatch: '+relative)
        record['status'] = 'RUNNING_FIXED_TESTS'
        save()
        for case in ORDER:
            remaining = GLOBAL_BUDGET-(time.perf_counter()-start)
            if remaining <= 120:
                record['runs'].append(dict(case=case,status='NOT_STARTED_RESOURCE_LIMIT'))
                save()
                continue
            budget = min(CASE_BUDGET,remaining-120)
            command = [sys.executable,str(HERE/'run_gradient_validation.py'),
                       '--case',case,'--out',str(out/case),'--budget',str(budget)]
            item = dict(case=case,command=command,budget_seconds=budget,status='RUNNING')
            record['runs'].append(item)
            save()
            tick = time.perf_counter()
            with (out/(case+'.log')).open('w') as stream:
                try:
                    result = subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,
                                            timeout=budget+90)
                    item.update(exit_code=result.returncode,status='PROCESS_FINISHED')
                except subprocess.TimeoutExpired:
                    item.update(exit_code=None,status='PROCESS_TIMEOUT_PARTIAL_RETAINED')
            item['process_wall_seconds'] = time.perf_counter()-tick
            summary = out/case/'summary.json'
            if summary.exists():
                child = json.loads(summary.read_text())
                item.update(summary_sha256=sha(summary),child_status=child.get('status'),
                            completed_tests=child.get('completed_tests',False))
            save()
        record['status'] = ('ALL_TESTS_EXECUTED_NOT_NUMERICALLY_CERTIFIED'
                            if len(record['runs']) == 4 and all(r.get('completed_tests')
                               and r.get('exit_code') == 0 for r in record['runs'])
                            else 'PARTIAL_OR_FAILED_TESTS_RETAINED')
    except BaseException as exc:
        record.update(status='SUITE_ERROR',error=repr(exc),traceback=traceback.format_exc())
    finally:
        save()
    print(json.dumps({k:record[k] for k in ('status','slurm_job_id','elapsed_seconds')}))
    return 0 if record['status']=='ALL_TESTS_EXECUTED_NOT_NUMERICALLY_CERTIFIED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
