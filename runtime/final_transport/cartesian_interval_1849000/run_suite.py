#!/usr/bin/env python3
"""Sequential fixed four-case launch; writes results beside the candidate, never inside it."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from interval_common import HERE,source_closure,qualification,write_json

CASES=('C1','C2','N2','N4')
SAVE_GRACE=30.
FINAL_RESERVE=1.

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--expected-job',required=True);p.add_argument('--budget-seconds',type=float,default=80000.);args=p.parse_args()
    out=Path(args.out).resolve()
    if out==HERE or out.is_relative_to(HERE): p.error('Use stage/results outside stage/candidate')
    if out.exists() and any(out.iterdir()): p.error('Suite output must be absent or empty')
    if not args.expected_job.isdigit() or os.environ.get('SLURM_JOB_ID')!=args.expected_job: p.error('Explicit Slurm identity required')
    if not math.isfinite(args.budget_seconds) or not 0<args.budget_seconds<=80000: p.error('Budget must be finite and lie in (0,80000] seconds')
    expected=source_closure();qualification();out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();deadline=start+args.budget_seconds;rows=[];suite_errors=[]
    def persist():
        write_json(out/'suite_summary.json',{'expected_job':args.expected_job,'cases':rows,'wall_seconds':time.monotonic()-start,'global_budget_seconds':args.budget_seconds,'per_case_soft_allowance_cap_seconds':20000.,'termination_save_grace_cap_seconds':SAVE_GRACE,'final_bookkeeping_reserve_seconds':FINAL_RESERVE,'source_closure':expected,'suite_errors':suite_errors,'scope':'Four fixed IF interval controls; no optimizer or sweep; no SobC'})
    try:
        for case in CASES:
            remaining=deadline-time.monotonic()
            if remaining<=SAVE_GRACE+FINAL_RESERVE:
                rows.append({'case':case,'status':'NOT_RUN_BUDGET_EXHAUSTED','remaining_global_seconds':max(0.,remaining)})
                persist();continue
            soft=min(20000.,remaining-SAVE_GRACE-FINAL_RESERVE)
            cmd=[sys.executable,str(HERE/'run_interval_control.py'),'--case',case,'--expected-job-id',args.expected_job,'--out',str(out/case),'--budget-seconds',str(soft)]
            row={'case':case,'status':'FAILED_OR_INCOMPLETE','soft_allowance_seconds':soft,'termination':None,'hard_kill_required':False}
            rows.append(row);child_start=time.monotonic()
            with (out/(case+'.stdout.log')).open('w') as log:
                try:
                    process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                    soft_deadline=min(child_start+soft,deadline-SAVE_GRACE-FINAL_RESERVE)
                    try:
                        code=process.wait(timeout=max(0.,soft_deadline-time.monotonic()))
                        row.update({'exit_code':code,'status':'RUN_COMPLETED' if code==0 else 'FAILED_OR_INCOMPLETE'})
                    except subprocess.TimeoutExpired:
                        row.update({'reason':'outer soft wall-time guard; partial child evidence preserved','termination':'SIGTERM'})
                        process.terminate()
                        grace=max(0.,min(SAVE_GRACE,deadline-time.monotonic()-FINAL_RESERVE))
                        row['termination_save_grace_seconds']=grace
                        try:
                            row['exit_code']=process.wait(timeout=grace)
                        except subprocess.TimeoutExpired:
                            row['hard_kill_required']=True;process.kill()
                            # Even reaping never requests a wait beyond the global deadline.
                            try: row['exit_code']=process.wait(timeout=max(0.,deadline-time.monotonic()))
                            except subprocess.TimeoutExpired: row['reap_incomplete_at_deadline']=True
                except Exception as exc:
                    row['launcher_error']=repr(exc)
            row['wall_seconds']=time.monotonic()-child_start
            persist()
        if source_closure()!=expected: raise RuntimeError('Frozen suite source changed')
    except BaseException as exc:
        suite_errors.append({'type':type(exc).__name__,'message':str(exc)})
    finally:
        recorded={r['case'] for r in rows}
        for case in CASES:
            if case not in recorded: rows.append({'case':case,'status':'NOT_RUN_SUITE_INTERRUPTED'})
        persist()
    return 0 if not suite_errors and len(rows)==4 and all(r['status']=='RUN_COMPLETED' for r in rows) else 2
if __name__=='__main__': raise SystemExit(main())
