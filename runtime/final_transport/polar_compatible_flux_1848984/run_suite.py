#!/usr/bin/env python3
"""Bounded independent fixed-control suite. No retry, resume or optimization."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,math,os,signal,subprocess,sys,time,traceback,tempfile

HERE=Path(__file__).resolve().parent
CASES=('interface_D1','interface_D2','sobolev_D1','sobolev_D2')
SAVE_RESERVE=60.
SUITE_RESERVE=30.

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def bounded_process(command,allocation,logpath):
    """Driver stops60s early; final20s allow15s SIGTERM and5s reap after SIGKILL."""
    start=time.monotonic();result=dict(command=command,allocation_seconds=allocation,started_utc=utc())
    with logpath.open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        result['pid']=process.pid
        try:
            code=process.wait(timeout=max(1.,allocation-20.))
            result.update(returncode=code,timed_out=False)
        except subprocess.TimeoutExpired:
            result['timed_out']=True
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:process.wait(timeout=min(15.,max(.01,allocation-(time.monotonic()-start)-5.)))
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:process.wait(timeout=max(.01,allocation-(time.monotonic()-start)))
                except subprocess.TimeoutExpired:result['reap_timeout_after_sigkill']=True
                result['killed_after_save_grace']=True
            result['returncode']=process.returncode
    result.update(ended_utc=utc(),elapsed_seconds=time.monotonic()-start,log_file=logpath.name)
    return result

def verify_stage():
    manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
    for name,item in manifest['files'].items():
        path=(HERE/name).resolve()
        if not path.is_relative_to(HERE) or sha(path)!=item['sha256']:
            raise RuntimeError('Frozen suite source/input mismatch: '+name)
    pins=json.loads((HERE/'INPUTS.json').read_text())
    if tuple(pins)!=CASES:raise RuntimeError('Unexpected fixed case inventory/order')
    for case,pin in pins.items():
        path=(HERE/pin['control_file']).resolve()
        if not path.is_relative_to(HERE) or sha(path)!=pin['control_file_sha256']:
            raise RuntimeError('Frozen control pin mismatch: '+case)
    return pins

def run(args,process_runner=bounded_process):
    args.out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=started+args.global_budget
    result=dict(status='STARTING',started_utc=utc(),slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        suite_sha256=sha(__file__),candidate_manifest_sha256=sha(HERE/'SOURCE_MANIFEST.json'),
        resources='one allocated A100; wall request24h; software total<=80000s',
        budgets=dict(global_seconds=args.global_budget,case_seconds=args.case_budget,
                     known_seconds=args.known_budget,per_driver_save_reserve=SAVE_RESERVE,suite_save_reserve=SUITE_RESERVE),
        no_optimization=True,no_retries=True,no_resume=True,known_solution_steps=200,
        maximum_production_CN_steps=20000,maximum_production_norms=20004,cases=[],production_eligible=False)
    def persist():
        result.update(elapsed_seconds=time.monotonic()-started,updated_utc=utc())
        write(args.out/'suite_summary.json',result)
    def available():return max(0.,deadline-time.monotonic()-SUITE_RESERVE)
    persist()
    try:
        if not result['slurm_job_id']:raise RuntimeError('Allocated Slurm job required')
        pins=verify_stage()
        result['status']='RUNNING_KNOWN_SOLUTION';persist()
        allocation=min(args.known_budget,available())
        if allocation<=SAVE_RESERVE+15:raise RuntimeError('Insufficient known-solution budget')
        command=[sys.executable,str(HERE/'run_known_solution.py'),'--budget',str(allocation-SAVE_RESERVE),
                 '--out',str(args.out/'known_solution')]
        result['known_solution']=process_runner(command,allocation,args.out/'known_solution.log');persist()
        if result['known_solution']['returncode']!=0 or result['known_solution']['timed_out']:
            result['status']='FAILED_KNOWN_SOLUTION_NO_PRODUCTION';return result
        # Return code alone is never sufficient for production eligibility.
        allocation=min(120.,available())
        if allocation<=15:raise RuntimeError('Insufficient independent checker budget')
        certificate=args.out/'known_solution_independent.json'
        # Real scheduler results may be nested inside this stage. The strict
        # observer must still write outside both snapshot and observed run.
        # Evaluate externally, then retain the exact certificate bytes for
        # collection. A failing/invalid certificate is retained as well.
        with tempfile.TemporaryDirectory(prefix='polar-known-audit-',dir='/tmp') as audit_temp:
            external_certificate=Path(audit_temp).resolve()/'known_solution_independent.json'
            if external_certificate.is_relative_to(HERE) or external_certificate.is_relative_to((args.out/'known_solution').resolve()):
                raise RuntimeError('Independent audit temporary directory is not external')
            command=[sys.executable,str(HERE/'verify_known_solution.py'),'--snapshot',str(HERE),
                     '--run',str(args.out/'known_solution'),'--expected-job',str(result['slurm_job_id']),'--out',str(external_certificate)]
            result['known_solution_checker']=process_runner(command,allocation,args.out/'known_solution_checker.log')
            result['known_solution_checker_source_sha256']=sha(HERE/'verify_known_solution.py')
            result['known_solution_certificate_external_sha256']=sha(external_certificate) if external_certificate.is_file() else None
            if external_certificate.is_file():
                if certificate.exists():raise RuntimeError('Collected certificate already exists')
                certificate.write_bytes(external_certificate.read_bytes())
            result['known_solution_certificate_sha256']=sha(certificate) if certificate.is_file() else None
            result['known_solution_certificate_copy_verified']=(external_certificate.is_file() and
                result['known_solution_certificate_sha256']==result['known_solution_certificate_external_sha256'])
        try:cert=json.loads(certificate.read_text()) if certificate.is_file() else {}
        except (ValueError,OSError) as exc:
            cert={};result['known_solution_certificate_parse_error']=repr(exc)
        result['production_eligible']=(result['known_solution_checker']['returncode']==0 and
            not result['known_solution_checker']['timed_out'] and result['known_solution_certificate_copy_verified'] and
            cert.get('status')=='PASS_KNOWN_SOLUTION_RETURN')
        persist()
        if not result['production_eligible']:
            result['status']='FAILED_KNOWN_SOLUTION_AUDIT_NO_PRODUCTION';return result
        result['status']='RUNNING_INDEPENDENT_CASES';persist()
        for case in CASES:
            allocation=min(args.case_budget,available())
            if allocation<=SAVE_RESERVE+15:
                result['cases'].append(dict(case=case,status='NOT_STARTED_GLOBAL_BUDGET',returncode=None));persist();continue
            command=[sys.executable,str(HERE/'run_compatible_rate.py'),'--control',str(HERE/pins[case]['control_file']),
                     '--label',case,'--grid','500','--time-factor','1','--budget',str(allocation-SAVE_RESERVE),'--out',str(args.out/case)]
            entry=dict(case=case,status='RUNNING',command=command,allocated_seconds=allocation)
            result['cases'].append(entry);persist()
            try:
                entry.update(process_runner(command,allocation,args.out/(case+'.log')))
            except BaseException as exc:
                entry.update(returncode=None,timed_out=False,exception=repr(exc))
            entry['status']='PROCESS_COMPLETED' if entry['returncode']==0 and not entry['timed_out'] else 'CASE_FAILED_RETAINED_NO_RETRY'
            persist()
            # A failed independent control cannot block the remaining cases.
        result['status']='COMPLETE_ALL_FOUR' if all(x.get('status')=='PROCESS_COMPLETED' for x in result['cases']) else 'COMPLETE_SUITE_WITH_FAILED_OR_UNSTARTED_CASES'
    except BaseException as exc:
        result.update(status='FAILED_SUITE_CONTROL',error=repr(exc),traceback=traceback.format_exc())
    finally:
        result['ended_utc']=utc();persist()
        write(args.out/'SUITE_RETURN_INVENTORY.json',dict(slurm_job_id=result['slurm_job_id'],
            suite_sha256=result['suite_sha256'],files={str(p.relative_to(args.out)):sha(p)
            for p in sorted(args.out.rglob('*')) if p.is_file() and p.name!='SUITE_RETURN_INVENTORY.json'}))
    return result

def validate_budgets(args):
    for name,limit in [('global_budget',80000.),('case_budget',20000.),('known_budget',3600.)]:
        value=getattr(args,name)
        if not math.isfinite(value) or value<=SAVE_RESERVE+15 or value>limit:
            raise ValueError(name+' must be finite, greater than75s, and no more than'+str(limit)+'s')
    if args.global_budget<args.known_budget+SUITE_RESERVE+120:
        raise ValueError('Global budget must reserve known-solution validation and suite saving')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--case-budget',type=float,default=20000.);p.add_argument('--global-budget',type=float,default=80000.)
    p.add_argument('--known-budget',type=float,default=1800.)
    args=p.parse_args()
    try:validate_budgets(args)
    except ValueError as e:p.error(str(e))
    result=run(args)
    return 0 if result['status']=='COMPLETE_ALL_FOUR' else 2

if __name__=='__main__':raise SystemExit(main())
