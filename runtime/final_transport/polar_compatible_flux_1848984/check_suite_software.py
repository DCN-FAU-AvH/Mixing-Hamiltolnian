#!/usr/bin/env python3
"""Mocked scheduling/timeout and output-preservation tests, no child scientific run."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
import json,os,subprocess,tempfile
import run_suite as suite
from return_inventory import validate_output,verify

HERE=Path(__file__).resolve().parent

def main():
    checks=[]
    def check(name,ok):checks.append(dict(name=name,passed=bool(ok)))
    pins=json.loads((HERE/'INPUTS.json').read_text())
    for kind in ('case_failure','case_timeout','known_failure','known_checker_failure','all_pass'):
        with tempfile.TemporaryDirectory(prefix='polar-suite-mock-') as td:
            args=SimpleNamespace(out=Path(td)/'output',global_budget=80000.,case_budget=20000.,known_budget=1800.)
            calls=[]
            def fake(command,allocation,log):
                calls.append((command,allocation));code=0;timeout=False
                if 'run_known_solution.py' in command[1] and kind=='known_failure':code=2
                if 'verify_known_solution.py' in command[1]:
                    cert=Path(command[command.index('--out')+1]);cert.write_text(json.dumps(dict(status='FAIL_KNOWN_SOLUTION_RETURN' if kind=='known_checker_failure' else 'PASS_KNOWN_SOLUTION_RETURN')))
                    if kind=='known_checker_failure':code=2
                if 'run_compatible_rate.py' in command[1] and command[command.index('--label')+1]=='sobolev_D1':
                    if kind=='case_failure':code=2
                    if kind=='case_timeout':code=-15;timeout=True
                return dict(returncode=code,timed_out=timeout,command=command,allocation_seconds=allocation,elapsed_seconds=0.)
            with patch.object(suite,'verify_stage',return_value=pins),patch.dict(os.environ,{'SLURM_JOB_ID':'STATIC_MOCK_ONLY'}):
                result=suite.run(args,process_runner=fake)
            names=[c[0][c[0].index('--label')+1] for c in calls if '--label' in c[0]]
            if kind in ('case_failure','case_timeout','all_pass'):
                check(kind+' all four independent cases attempted',names==list(suite.CASES))
                check(kind+' eligibility requires certificate',result['production_eligible'] and result.get('known_solution_certificate_sha256') is not None)
            else:check(kind+' no production eligible',not names and not result['production_eligible'])
            check(kind+' aggregate status',result['status']==('COMPLETE_ALL_FOUR' if kind=='all_pass' else
                'COMPLETE_SUITE_WITH_FAILED_OR_UNSTARTED_CASES' if kind in ('case_failure','case_timeout') else
                'FAILED_KNOWN_SOLUTION_NO_PRODUCTION' if kind=='known_failure' else 'FAILED_KNOWN_SOLUTION_AUDIT_NO_PRODUCTION'))
            check(kind+' state and inventory preserved',(args.out/'suite_summary.json').is_file() and (args.out/'SUITE_RETURN_INVENTORY.json').is_file())
            check(kind+' allocations bounded',all(0<a<=20000 for _,a in calls))
            if kind!='known_failure':
                check(kind+' exact external certificate retained',result.get('known_solution_certificate_copy_verified') and
                      result['known_solution_certificate_sha256']==result['known_solution_certificate_external_sha256'])
    # Actual scheduler layout: frozen_stage/results/polar. Execute the real
    # output-path guard in the mock checker, not merely a fabricated code0.
    # This fixture performs no scientific computation or verification claim.
    for failed_certificate in (False,True):
        with tempfile.TemporaryDirectory(prefix='polar-nested-stage-') as td:
            stage=(Path(td)/'frozen_stage').resolve();stage.mkdir()
            (stage/'SOURCE_MANIFEST.json').write_text('{"files":{}}')
            (stage/'verify_known_solution.py').write_bytes((HERE/'verify_known_solution.py').read_bytes())
            args=SimpleNamespace(out=stage/'results'/'polar',global_budget=80000.,case_budget=20000.,known_budget=1800.)
            calls=[];path_guards=[]
            def nested_fake(command,allocation,log):
                calls.append(command);code=0
                if 'verify_known_solution.py' in command[1]:
                    requested=Path(command[command.index('--out')+1])
                    target=validate_output(stage,args.out/'known_solution',requested)
                    path_guards.append(not target.is_relative_to(stage))
                    payload=dict(status='FAIL_KNOWN_SOLUTION_RETURN' if failed_certificate else 'PASS_KNOWN_SOLUTION_RETURN',static_path_fixture_only=True)
                    target.write_text(json.dumps(payload)+'\n');code=2 if failed_certificate else 0
                return dict(returncode=code,timed_out=False,command=command,allocation_seconds=allocation)
            with patch.object(suite,'HERE',stage),patch.object(suite,'verify_stage',return_value=pins),patch.dict(os.environ,{'SLURM_JOB_ID':'STATIC_NESTED_PATH_ONLY'}):
                result=suite.run(args,process_runner=nested_fake)
            produced=[c for c in calls if 'run_compatible_rate.py' in c[1]]
            label='failed' if failed_certificate else 'passed'
            check('nested '+label+' real strict path guard executes externally',path_guards==[True])
            check('nested '+label+' certificate copied unchanged into results',result.get('known_solution_certificate_copy_verified') and (args.out/'known_solution_independent.json').is_file())
            check('nested '+label+' gate behavior',len(produced)==(0 if failed_certificate else 4) and result['production_eligible']==(not failed_certificate))
            try:validate_output(stage,args.out/'known_solution',stage/'forbidden.json');rejected=False
            except ValueError:rejected=True
            check('nested '+label+' frozen-source write still forbidden',rejected)
    for field,value in [('global_budget',80001.),('case_budget',20001.),('case_budget',float('nan')),('known_budget',0.)]:
        a=SimpleNamespace(global_budget=80000.,case_budget=20000.,known_budget=1800.);setattr(a,field,value)
        try:suite.validate_budgets(a);caught=False
        except ValueError:caught=True
        check('invalid budget rejected '+field+str(value),caught)
    with tempfile.TemporaryDirectory(prefix='polar-path-guard-') as td:
        td=Path(td);stage=td/'stage';run=td/'run';stage.mkdir();run.mkdir();existing=td/'exists.json';existing.write_text('{}')
        for name,path in [('snapshot',stage/'audit.json'),('returned run',run/'audit.json'),('overwrite',existing)]:
            try:validate_output(stage,run,path);caught=False
            except ValueError:caught=True
            check('output rejected '+name,caught)
        check('sibling certificate allowed',validate_output(stage,run,td/'audit.json')==(td/'audit.json').resolve())
        summary=run/'summary.json';summary.write_text('{}')
        receipt=dict(slurm_job_id='TEST',wrapper_sha256='HASH',files={'summary.json':suite.sha(summary)})
        (run/'RETURN_INVENTORY.json').write_text(json.dumps(receipt))
        check('exact inventory accepted',verify(run,'TEST','HASH')==1)
        (run/'unexpected.npz').write_text('extra')
        try:verify(run,'TEST','HASH');caught=False
        except ValueError:caught=True
        check('extra return field rejected',caught)
        fake_process=MagicMock();fake_process.pid=12345
        fake_process.wait.side_effect=[subprocess.TimeoutExpired(['mock'],85),subprocess.TimeoutExpired(['mock'],15),-9]
        fake_process.returncode=-9
        with patch.object(suite.subprocess,'Popen',return_value=fake_process),patch.object(suite.os,'killpg') as kill:
            r=suite.bounded_process(['mock-only'],100.,td/'timeout.log')
        check('timeout terminates then kills within bound',r['timed_out'] and r['killed_after_save_grace'] and kill.call_count==2)
    report=dict(status='PASS_MOCKED_SOFTWARE_ONLY' if all(c['passed'] for c in checks) else 'FAIL',checks=checks,scientific_processes=0)
    (HERE/'SUITE_SOFTWARE_CHECKS.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],checks=len(checks)),indent=2))
    return 0 if report['status']=='PASS_MOCKED_SOFTWARE_ONLY' else 1
if __name__=='__main__':raise SystemExit(main())
