#!/usr/bin/env python3
"""Scheduler and baseline-binding mocks only; no numerical model execution."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import run_suite as suite
import check_refinement as checker
from refinement_common import HERE,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args();out=Path(args.out).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    checks=[]
    def check(name,passed): checks.append({'check':name,'pass':bool(passed)})
    real_closure=suite.source_closure;fake_source={'pin_manifest_sha256':'scheduler_mock','files':{}};suite.source_closure=lambda:fake_source
    try:
        with tempfile.TemporaryDirectory(prefix='cartesian_suite_mock_',dir=out.parent) as tmp:
            tmp=Path(tmp);ticks=[0.];calls=[]
            def mock(command,*,cwd,timeout,log_path):
                calls.append({'command':command,'timeout':timeout});ticks[0]+=.01;Path(log_path).write_text('Mock process; no numerical solve.\n')
                if Path(command[1]).name=='run_refinement.py':
                    case=command[command.index('--case')+1];target=Path(command[command.index('--out')+1]);target.mkdir(parents=True);(target/'curve.npz').write_bytes(b'mock curve');(target/'summary.json').write_text(json.dumps({'status':'MOCK_ONLY'}))
                    if case=='N2' and target.name=='base500': return {'exit_code':2,'timed_out':False}
                    return {'exit_code':0,'timed_out':False}
                Path(command[command.index('--out')+1]).write_text(json.dumps({'status':'PASS'}));return {'exit_code':0,'timed_out':False}
            report=suite.execute_plan(tmp/'mixed',budget=10,runner=mock,monotonic=lambda:ticks[0])
            check('complete24 row plan preserved',len(report['complete_predeclared_plan'])==24 and len(report['runs'])==24)
            check('only failed baseline dependents skipped',sum(r['status']=='SKIPPED_BASELINE_NOT_QUALIFIED' for r in report['runs'])==3 and all(r['case']=='N2' for r in report['runs'] if r['status']=='SKIPPED_BASELINE_NOT_QUALIFIED'))
            check('historical baseline actual run',all(r['mode']=='run' for r in report['runs'] if r['baseline'] and r['case'] in ('N2','N4')))
            check('current baseline reused once',all(r['mode']=='reuse-baseline' for r in report['runs'] if r['baseline'] and r['case'] not in ('N2','N4')))
            check('independent N4 continues after N2 failure',all(r['status']=='COMPLETE_CHECKED' for r in report['runs'] if r['case']=='N4'))
            actual=[c for c in calls if Path(c['command'][1]).name=='run_refinement.py'];destinations=[c['command'][c['command'].index('--out')+1] for c in actual]
            check('no retries',len(destinations)==len(set(destinations))==21)
            budgets=[float(c['command'][c['command'].index('--budget-seconds')+1]) for c in actual]
            check('remaining total budget passed each time',all(0<b<=10 for b in budgets) and all(a>=b for a,b in zip(budgets,budgets[1:])))
            check('all checker invocations have bounded remaining time',all(0<c['timeout']<=10 for c in calls))
            check('failed suite never complete',report['status']=='FAILED_OR_INCOMPLETE')
            ticks[0]=0
            def expire(command,**kwargs): ticks[0]=20;return {'exit_code':2,'timed_out':True}
            expired=suite.execute_plan(tmp/'expired',budget=1,runner=expire,monotonic=lambda:ticks[0])
            check('budget exhaustion does not launch further work',len([r for r in expired['runs'] if 'command' in r])==1 and expired['status']=='FAILED_OR_INCOMPLETE')
            try: suite.execute_plan(tmp/'mixed',budget=1,runner=mock)
            except ValueError: rejected=True
            else: rejected=False
            check('nonempty suite cannot resume or overwrite',rejected)
            # Exercise baseline reopening before any transport-check code. A
            # deliberate missing transport log terminates later checks; only
            # binding-check assertions below belong to this isolated fixture.
            source=HERE.parent/'evidence/cartesian_baseline_reuse_C1'
            baseline=tmp/'binding/base500';shutil.copytree(source,baseline)
            baseline_summary=json.loads((baseline/'summary.json').read_text());ref=tmp/'binding/grid750';shutil.copytree(baseline,ref)
            summary=json.loads((ref/'summary.json').read_text());summary.update({'status':'COMPLETE_VERIFIED','grid':750,'baseline':{'relative_path':'../base500','path':'/deliberately/unavailable/cluster/path','summary_sha256':sha(baseline/'summary.json'),'curve_sha256':sha(baseline/'curve.npz'),'status':baseline_summary['status']}})
            (ref/'summary.json').write_text(json.dumps(summary))
            actual_source=checker.source_closure;checker.source_closure=lambda:baseline_summary['source_closure']
            try:
                result=checker.check_result(ref,verify_snapshots=False)
                binding={r['check']:r['pass'] for r in result['checks']}
                check('relocated baseline uses relative path and reopens hashes',binding.get('baseline summary and curve hashes') is True)
                check('baseline identity fields reopened',binding.get('baseline case control source identity') is True)
                summary['baseline']['curve_sha256']='0'*64;(ref/'summary.json').write_text(json.dumps(summary));bad=checker.check_result(ref,verify_snapshots=False)
                check('changed baseline curve binding fails',any(r['check']=='baseline summary and curve hashes' and not r['pass'] for r in bad['checks']))
                summary['baseline']['curve_sha256']=sha(baseline/'curve.npz');baseline_summary['case']='C2';(baseline/'summary.json').write_text(json.dumps(baseline_summary));summary['baseline']['summary_sha256']=sha(baseline/'summary.json');(ref/'summary.json').write_text(json.dumps(summary));bad=checker.check_result(ref,verify_snapshots=False)
                check('wrong-case baseline fails despite matching file digest',any(r['check']=='baseline case control source identity' and not r['pass'] for r in bad['checks']))
            finally: checker.source_closure=actual_source
    finally: suite.source_closure=real_closure
    # Prior numerical CPU qualification remains valid for unchanged numerical
    # modules; only orchestration/producer binding metadata/checker changed.
    previous=json.loads((HERE/'CPU_QUALIFICATION.json').read_text())
    changed=[name for name,pin in previous['source_hashes'].items() if sha(HERE/name)!=pin]
    check('prior numerical implementation unchanged',set(changed)<={'run_refinement.py','check_refinement.py'})
    failed=[r['check'] for r in checks if not r['pass']]
    result={'status':'PASS' if not failed else 'FAIL','scope':'Scheduler subprocess mocks and baseline cross-artifact binding only; no old numerical re-sweeps. Prior numerical CPU fixtures remain archived with original source hashes.','checks':checks,'failed_checks':failed,'previous_report_sha256':sha(HERE/'CPU_QUALIFICATION.json'),'changed_existing_files':changed,'source_hashes':{name:sha(HERE/name) for name in ['run_suite.py','test_suite.py','run_refinement.py','check_refinement.py']}}
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'checks':len(checks),'failed_checks':failed,'out':str(out)}));return 0 if not failed else 2

if __name__=='__main__': raise SystemExit(main())
