#!/usr/bin/env python3
"""Run every predeclared Cartesian case and variant once within one wall budget.
Current C/Sob baseline reuse is checked; N2/N4 strict500 must complete and check.
Failed cases are preserved; other independent cases continue. No automatic retry.
"""
import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from refinement_common import HERE,source_closure,write_json,sha
CASES=('C1','C2','SobC1','SobC2','N2','N4')

def utc(): return datetime.now(timezone.utc).isoformat()

def build_plan():
    plan=[]
    for case in CASES:
        plan.append({'case':case,'variant':'base500','grid':500,'time_factor':1,'mode':'reuse-baseline' if case not in ('N2','N4') else 'run','baseline':True})
    for name,grid,factor in [('grid750',750,1),('grid1000',1000,1),('dt_half',500,2)]:
        for case in CASES: plan.append({'case':case,'variant':name,'grid':grid,'time_factor':factor,'mode':'run','baseline':False})
    return plan

def invoke(command,*,cwd,timeout,log_path):
    """One child with a hard outer timeout and preserved stdout/stderr log."""
    # Child owns its internal remaining-budget gate. The outer timeout only
    # catches a stuck process; TERM allows the child to save partial evidence.
    with Path(log_path).open('w') as log:
        process=subprocess.Popen(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=process.wait(timeout=max(.001,timeout))
            return {'exit_code':code,'timed_out':False}
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try: code=process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);code=process.wait()
            return {'exit_code':code,'timed_out':True}
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise

def execute_plan(out,*,budget=80000.,plan_only=False,runner=invoke,monotonic=time.monotonic):
    out=Path(out).resolve()
    if out==HERE or out.is_relative_to(HERE): raise ValueError('Suite output must be outside candidate')
    if not math.isfinite(budget) or not 0<budget<=80000: raise ValueError('Suite total budget must be in (0,80000] seconds')
    if out.exists() and any(out.iterdir()): raise ValueError('New empty suite output required; implicit resume/retry forbidden')
    out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir();start=monotonic();began=utc();source=source_closure();plan=build_plan()
    record={'schema':'cartesian_refinement_suite_v1','status':'PLAN_ONLY' if plan_only else 'RUNNING','source_closure':source,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'started_utc':began,'total_budget_seconds':budget,'complete_predeclared_plan':plan,'runs':[],'baseline_pass':{case:False for case in CASES},'failures':[],'no_optimizer_no_tolerance_override_no_retry':True,'production_sweeps_planned':20}
    write_json(out/'suite_plan.json',{'plan':plan,'source_closure':source,'total_budget_seconds':budget,'historical_baseline_policy':'N2/N4 real strict500, every baseline independently checked before refinement','case_failure_policy':'Preserve failed output; skip only dependent refinements; continue independent cases; do not rerun'})
    def persist():
        record['elapsed_seconds']=monotonic()-start;record['updated_utc']=utc();write_json(out/'suite_summary.json',record)
    persist()
    if plan_only: return record
    try:
        for index,item in enumerate(plan):
            row={**item,'sequence_index':index,'source_pin_manifest_sha256':source['pin_manifest_sha256'],'slurm_job_id':record['slurm_job_id'],'started_utc':utc(),'status':'STARTED'}
            record['runs'].append(row);remaining=budget-(monotonic()-start)
            if not item['baseline'] and not record['baseline_pass'][item['case']]: row['status']='SKIPPED_BASELINE_NOT_QUALIFIED';persist();continue
            if remaining<=0: row['status']='SKIPPED_BUDGET_EXHAUSTED';persist();continue
            run_out=out/item['case']/item['variant'];row['output']=str(run_out);child_budget=min(80000.,remaining);row['child_budget_seconds']=child_budget
            command=[sys.executable,str(HERE/'run_refinement.py'),'--case',item['case'],'--grid',str(item['grid']),'--time-factor',str(item['time_factor']),'--mode',item['mode'],'--budget-seconds',repr(child_budget),'--out',str(run_out)]
            if not item['baseline']: command+=['--baseline',str(out/item['case']/'base500')]
            if record['slurm_job_id']: command+=['--expected-job-id',record['slurm_job_id']]
            row['command']=command;before=monotonic();log_path=out/'logs'/f'{index:02d}_{item["case"]}_{item["variant"]}.log'
            try:
                response=runner(command,cwd=str(HERE),timeout=child_budget,log_path=log_path);row['run_process']=response
                row['run_process_wall_seconds']=monotonic()-before;row['run_completed_utc']=utc()
                if response['exit_code']!=0 or response.get('timed_out'): row['status']='FAILED_RUN';persist();continue
                remaining=budget-(monotonic()-start)
                if remaining<=0: row['status']='UNVERIFIED_BUDGET_EXHAUSTED';persist();continue
                check_cmd=[sys.executable,str(HERE/'check_refinement.py'),str(run_out),'--out',str(out/'logs'/f'{index:02d}_check.json')]
                row['check_command']=check_cmd;check_start=monotonic();result=runner(check_cmd,cwd=str(HERE),timeout=min(80000.,remaining),log_path=out/'logs'/f'{index:02d}_check.log');row['check_process']=result;row['check_process_wall_seconds']=monotonic()-check_start
                if result['exit_code']!=0 or result.get('timed_out'): row['status']='FAILED_CHECK';persist();continue
                # An exit code alone is not a successful checker certificate.
                certificate=json.loads((out/'logs'/f'{index:02d}_check.json').read_text())
                if certificate['status']!='PASS': raise RuntimeError('Checker did not produce a PASS report')
                summary=json.loads((run_out/'summary.json').read_text())
                row['artifact_status']=summary['status'];row['summary_sha256']=sha(run_out/'summary.json');row['curve_sha256']=sha(run_out/'curve.npz');row['status']='COMPLETE_CHECKED'
                if item['baseline']: record['baseline_pass'][item['case']]=True
            except Exception as exc:
                row['status']='FAILED_PROCESS_OR_CHECK';row['failure']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
            finally:
                row['completed_utc']=utc();row['total_step_wall_seconds']=monotonic()-before;persist()
        if source_closure()!=source: raise RuntimeError('Suite source closure changed')
        record['status']='COMPLETE_CHECKED' if len(record['runs'])==len(plan) and all(row['status']=='COMPLETE_CHECKED' for row in record['runs']) else 'FAILED_OR_INCOMPLETE'
    except BaseException as exc:
        record['status']='FAILED_OR_INCOMPLETE';record['failures'].append({'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
    finally: record['completed_utc']=utc();persist()
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--budget-seconds',type=float,default=80000);p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    if not args.plan_only:
        if not os.environ.get('SLURM_JOB_ID','').isdigit(): p.error('Production suite requires a Slurm GPU job; no local/login-node execution')
        import torch
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(0): p.error('Production suite requires a CUDA A100')
    record=execute_plan(args.out,budget=args.budget_seconds,plan_only=args.plan_only)
    print(json.dumps({'status':record['status'],'out':str(Path(args.out).resolve()),'planned':len(record['complete_predeclared_plan']),'recorded':len(record['runs'])}),flush=True)
    return 0 if record['status'] in ('COMPLETE_CHECKED','PLAN_ONLY') else 2

if __name__=='__main__': raise SystemExit(main())
