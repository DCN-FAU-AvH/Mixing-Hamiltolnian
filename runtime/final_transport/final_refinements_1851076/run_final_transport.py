#!/usr/bin/env python3
"""Bounded fixed matrix. Run only inside one allocated A100; no retries/optimization."""
from pathlib import Path
import argparse,json,os,shutil,signal,subprocess,sys,tempfile,time
from transport_guard import HERE,sha,source_closure,qualification

def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def bounded(command,allowance,logpath):
    start=time.monotonic();row={'command':command,'allowance_seconds':allowance,'timed_out':False}
    with logpath.open('w') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:row['returncode']=proc.wait(timeout=max(.01,allowance-20))
        except subprocess.TimeoutExpired:
            row['timed_out']=True
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:row['returncode']=proc.wait(timeout=min(15,max(.01,allowance-(time.monotonic()-start)-5)))
            except subprocess.TimeoutExpired:
                row['hard_kill_required']=True
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:row['returncode']=proc.wait(timeout=max(.01,allowance-(time.monotonic()-start)))
                except subprocess.TimeoutExpired:row['reap_incomplete']=True
        except BaseException:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(timeout=min(15,max(.01,allowance-(time.monotonic()-start)-5)))
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:proc.wait(timeout=max(.01,allowance-(time.monotonic()-start)))
                except subprocess.TimeoutExpired:pass
            raise
    row['elapsed_seconds']=time.monotonic()-start
    return row

def execute(args,runner=bounded):
    expected=source_closure();qualification()
    job=os.environ.get('SLURM_JOB_ID','')
    if not job.isdigit():raise RuntimeError('Allocated Slurm identity required')
    args.out=args.out.resolve()
    if args.out==HERE or args.out.is_relative_to(HERE):raise ValueError('Results must be outside immutable candidate')
    args.out.mkdir(parents=True,exist_ok=False)
    matrix=json.loads((HERE/'RUN_MATRIX.json').read_text())
    cases=[r for r in matrix['cases'] if args.family=='all' or r['family']==args.family]
    start=time.monotonic();deadline=start+args.budget
    result={'status':'STARTED','expected_job':job,'family':args.family,'source_closure':expected,'matrix_sha256':sha(HERE/'RUN_MATRIX.json'),
      'budget_seconds':args.budget,'case_allocation_cap_seconds':20000,'case_child_soft_cap_seconds':19940,'cases':[],'errors':[],
      'science_status':'FIXED_CONTROL_DISCRETIZATION_OBSERVATIONS_ONLY','no_optimization':True,'no_retries':True,
      'sampling':'original macro times; temporal refinement halves each original solver step with the same physical coefficient',
      'expected_cases':[r['id'] for r in cases]}
    def persist():
        result['wall_seconds']=time.monotonic()-start;write(args.out/'suite_summary.json',result)
    def allocation(cap):return min(cap,max(0,deadline-time.monotonic()-30))
    def run(command,folder,cap):
        amount=allocation(cap)
        if amount<=90:return {'status':'NOT_RUN_BUDGET_EXHAUSTED'}
        # Numerical child stops60s before allowance; launcher has20s termination/reap reserve.
        command+=['--budget' if folder=='known_solution' else '--budget-seconds',str(amount-60)]
        row=runner(command,amount,args.out/(folder+'.stdout.log'))
        row['status']='PROCESS_COMPLETED' if row.get('returncode')==0 and not row.get('timed_out') else 'FAILED_OR_INCOMPLETE'
        return row
    try:
        polar_ok=True
        if any(r['family']=='polar' for r in cases):
            result['known_solution']=run([sys.executable,str(HERE/'polar/run_known_solution.py'),'--out',str(args.out/'known_solution')],'known_solution',1800)
            polar_ok=result['known_solution']['status']=='PROCESS_COMPLETED';persist()
            if polar_ok:
                with tempfile.TemporaryDirectory(prefix='final-transport-known-') as tmp:
                    certificate=Path(tmp)/'known_solution_independent.json'
                    amount=allocation(120)
                    if amount<=30:polar_ok=False;result['known_checker']={'status':'NOT_RUN_BUDGET_EXHAUSTED'}
                    else:
                        cmd=[sys.executable,str(HERE/'polar/verify_known_solution.py'),'--snapshot',str(HERE/'polar'),'--run',str(args.out/'known_solution'),'--expected-job',job,'--out',str(certificate)]
                        result['known_checker']=runner(cmd,amount,args.out/'known_solution_checker.stdout.log')
                        if certificate.exists():shutil.copy2(certificate,args.out/'known_solution_independent.json')
                        polar_ok=result['known_checker'].get('returncode')==0 and not result['known_checker'].get('timed_out') and certificate.exists() and json.loads(certificate.read_text()).get('status')=='PASS_KNOWN_SOLUTION_RETURN'
            result['known_solution_guard_passed']=polar_ok;persist()
        for row in cases:
            record={**row,'status':'NOT_RUN'};result['cases'].append(record)
            if row['family']=='polar' and not polar_ok:
                record['status']='NOT_RUN_KNOWN_SOLUTION_GUARD_FAILED';persist();continue
            amount=allocation(20000)
            if amount<=90:record['status']='NOT_RUN_BUDGET_EXHAUSTED';persist();continue
            out=args.out/row['id']
            if row['family']=='polar':
                command=[sys.executable,str(HERE/'polar/run_compatible_rate.py'),'--control',str(HERE/row['control']),'--label',row['case'],'--grid',str(row['grid']),'--time-factor',str(row['time_factor']),'--out',str(out),'--budget',str(amount-60)]
            else:
                command=[sys.executable,str(HERE/'cartesian/run_interval_control.py'),'--case',row['case'],'--grid',str(row['grid']),'--time-factor',str(row['time_factor']),'--expected-job-id',job,'--out',str(out),'--budget-seconds',str(amount-60)]
            try:
                process=runner(command,amount,args.out/(row['id']+'.stdout.log'));record['process']=process
                record['status']='FAILED_OR_INCOMPLETE'
                sp=out/'summary.json'
                if sp.exists():
                    summary=json.loads(sp.read_text());record['summary_sha256']=sha(sp);record['child_status']=summary.get('status')
                    if process.get('returncode')==0 and not process.get('timed_out') and summary.get('status')=='COMPLETE_VERIFIED':record['status']='COMPLETED_REQUIRES_INDEPENDENT_RETURN_AUDIT'
            except (InterruptedError,KeyboardInterrupt):raise
            except Exception as exc:record.update(status='LAUNCH_OR_READ_FAILURE',error=repr(exc))
            persist()
        if source_closure()!=expected:raise RuntimeError('Candidate changed during suite')
    except BaseException as exc:result['errors'].append({'type':type(exc).__name__,'message':str(exc)})
    finally:
        present={r['id'] for r in result['cases']}
        result['cases'] += [{**r,'status':'NOT_RUN_SUITE_INTERRUPTED'} for r in cases if r['id'] not in present]
        result['status']='RECORDING_COMPLETE_REQUIRES_RETURN_AUDIT' if not result['errors'] and all(r['status']=='COMPLETED_REQUIRES_INDEPENDENT_RETURN_AUDIT' for r in result['cases']) else 'PARTIAL_OR_FAILED_RETAINED'
        persist()
        write(args.out/'RETURN_INVENTORY.json',{'job_id':job,'source_manifest_sha256':expected['manifest_sha256'],'files':{str(p.relative_to(args.out)):sha(p) for p in sorted(args.out.rglob('*')) if p.is_file() and p!=args.out/'RETURN_INVENTORY.json'}})
    return 0 if result['status']=='RECORDING_COMPLETE_REQUIRES_RETURN_AUDIT' else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--family',choices=('all','polar','cartesian'),default='all');p.add_argument('--out',type=Path,required=True);p.add_argument('--budget',type=float,choices=(80000.,),default=80000.)
    def stop(signum,frame):raise InterruptedError('Received signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    return execute(p.parse_args())
if __name__=='__main__':raise SystemExit(main())
