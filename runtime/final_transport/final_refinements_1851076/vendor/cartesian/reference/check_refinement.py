#!/usr/bin/env python3
"""Independent completeness, binding and residual checker. Never fits partial data."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from refinement_common import HERE,SNAPSHOTS,sha,source_closure,load_input,adapter_reconstruction,validate_curve

def check_result(folder,verify_snapshots=True):
    folder=Path(folder);errors=[];checks=[]
    def check(name,passed):
        checks.append({'check':name,'pass':bool(passed)})
        if not passed: errors.append(name)
    try:
        s=json.loads((folder/'summary.json').read_text());entry,control,old_t,old_norm=load_input(s['case'])
        check('finished status',s['status'] in ('COMPLETE_VERIFIED','BASELINE_REUSED_SOURCE_QUALIFIED'))
        check('no failures',not s['failures'] and not any(s['diagnostic_failure_counts'].values()))
        check('source closure',s['source_closure']==source_closure())
        orchestration=json.loads((HERE/'SCHEDULER_QUALIFICATION.json').read_text())
        check('orchestration qualification',orchestration['status']=='PASS' and all(sha(HERE/name)==pin for name,pin in orchestration['source_hashes'].items()) and s.get('orchestration_qualification_sha256')==sha(HERE/'SCHEDULER_QUALIFICATION.json'))
        check('control identity',s['control_array_sha256']==entry['control_array_sha256'])
        check('legal independent variant',s['grid'] in (500,750,1000) and s['time_factor'] in (1,2) and (s['time_factor']==1 or s['grid']==500))
        check('fixed physical schedule',s['steps']==1000 and s['T']==1 and s['snapshot_indices']==list(SNAPSHOTS))
        check('unaltered residual gates',s['solver_tolerances']=={'projection':1e-12,'transport':1e-12,'norm':1e-8})
        for name,record in s['outputs'].items(): check('output hash '+name,sha(folder/name)==record['sha256'] and (folder/name).stat().st_size==record['bytes'])
        with np.load(folder/'bound_control.npz') as z: check('saved control values',np.array_equal(z['control'],control))
        with np.load(folder/'historical_reference_curve.npz') as z: check('historical curve retained',np.array_equal(z['t'],old_t) and np.array_equal(z['mix_norm'],old_norm))
        with np.load(folder/'curve.npz') as z:
            arrays={k:z[k].copy() for k in z.files};t=arrays['t'];v=arrays['mix_norm']
        validate_curve(t,v)
        check('full curve count',s['verified_norm_samples']==1001 and s['completed_macrosteps']==1000 and all(a.shape==(1001,) and np.isfinite(a).all() for a in arrays.values()))
        # Independent least-squares, distinct from the producer's centered formula.
        fit=np.linalg.lstsq(np.column_stack([np.ones(1001),t]),np.log(v),rcond=None)[0]
        check('full-window unfiltered rate',s['full_fit']['samples']==1001 and s['full_fit']['window']==[0.,1.] and s['full_fit']['discarded_samples']==0 and abs(s['rate_full_window']+fit[1])<1e-12)
        if s['status']=='BASELINE_REUSED_SOURCE_QUALIFIED':
            check('reuse only strict500',entry['baseline_kind']=='existing_strict_DCT' and s['grid']==500 and s['time_factor']==1)
            check('reused full curve exact',np.array_equal(t,old_t) and np.array_equal(v,old_norm))
            check('adapter inverse transform',adapter_reconstruction()['status']=='PASS')
            cpu=json.loads((HERE/'CPU_QUALIFICATION.json').read_text())
            check('paired CPU fixture',cpu['status']=='PASS' and not cpu['failed_checks'] and sha(HERE/'CPU_QUALIFICATION.json')==s['cpu_fixture_report_sha256'])
            check('paired CPU fixture source freshness',all(sha(HERE/name)==pin for name,pin in cpu['source_hashes'].items() if name not in ('run_refinement.py','check_refinement.py')))
        else:
            if (s['grid'],s['time_factor'])!=(500,1):
                binding=s['baseline']
                # Relative binding survives retrieval of the intact suite result tree.
                baseline=(folder/binding['relative_path']).resolve() if binding.get('relative_path') else Path(binding['path']).resolve()
                if baseline==folder.resolve(): raise ValueError('Refinement cannot bind itself as baseline')
                base=json.loads((baseline/'summary.json').read_text())
                check('baseline summary and curve hashes',sha(baseline/'summary.json')==binding['summary_sha256'] and sha(baseline/'curve.npz')==binding['curve_sha256'])
                check('baseline case control source identity',base['case']==s['case'] and base['grid']==500 and base['time_factor']==1 and base['control_array_sha256']==s['control_array_sha256'] and base['source_closure']==s['source_closure'] and base['status']==binding['status'])
                check('bound baseline independently verifies',check_result(baseline,verify_snapshots=verify_snapshots)['status']=='PASS')
            logs={}
            for kind,tol,count in [('projection',1e-12,1000),('transport',1e-12,None),('norm',1e-8,1001)]:
                rows=[json.loads(line) for line in (folder/(kind+'_diagnostics.jsonl')).read_text().splitlines()]
                logs[kind]=rows
                check(kind+' diagnostic count',len(rows)==s['diagnostic_counts'][kind] and (count is None or len(rows)==count))
                check(kind+' all strict true residuals',all(row['status']=='PASS' and row['tolerance']==tol and math.isfinite(row['relative_true_residual']) and row['relative_true_residual']<=tol and math.isfinite(row['absolute_residual']) for row in rows))
            check('all original projections', [r['step'] for r in logs['projection']]==list(range(1000)))
            check('all macro norms',[r['frame'] for r in logs['norm']]==list(range(1001)))
            check('norm DCT and gradient agreement',all(r['cpu_dct']['status']=='PASS' and r['cpu_dct']['relative_true_residual']<=1e-8 and r['cpu_vs_original_gradient_relative_difference']<=1e-12 for r in logs['norm']))
            grouped={i:[] for i in range(1000)}
            for r in logs['transport']: grouped[r['step']].append(r)
            schedule_ok=True
            for i,rs in grouped.items():
                if not rs: schedule_ok=False;continue
                ns=rs[0]['substeps'];factor=s['time_factor']
                schedule_ok &= len(rs)==ns*factor
                schedule_ok &= [(r['substep'],r['half_substep']) for r in rs]==[(j,k) for j in range(ns) for k in range(factor)]
                schedule_ok &= all(r['time_factor']==factor and r['original_dt_sub']==(t[i+1]-t[i])/ns and r['dt_sub']==r['original_dt_sub']/factor and r['macro_velocity_control_indices']==[i,min(i+1,999)] and r['projection_reused_for_all_macro_substeps'] for r in rs)
            check('CN split preserves original macro control and schedule',schedule_ok)
            check('all GMRES calls counted',sum(r['gmres_calls'] for r in logs['transport'])==s['total_gmres_calls'] and all(r['gmres_calls']>=1 and r['linear_operator_calls']>=1 for r in logs['transport']))
            if s['grid']==500 and s['time_factor']==1 and entry['baseline_kind']=='existing_strict_DCT': check('existing strict replay agrees',s['old_curve_comparison']['within_predeclared_arithmetic_bounds'])
            if s['grid']==500 and s['time_factor']==1 and entry['baseline_kind'].startswith('historical'): check('historical strict baseline separately labeled',s['baseline_role']=='NEW_STRICT_BASELINE' and s['old_FV_theta_available'] is False and s['historical_comparison_is_acceptance_truth'] is False)
            if verify_snapshots:
                N=s['grid'];h=1./N
                for k in SNAPSHOTS:
                    with np.load(folder/f'frame_{k:05d}.npz') as z: a={name:z[name].copy() for name in z.files}
                    th,et=a['theta'],a['eta'];rhs=a['dimensionless_rhs'];pad=np.pad(et,((1,1),(1,1)),mode='edge')
                    stencil=pad[1:-1,2:]+pad[1:-1,:-2]+pad[2:,1:-1]+pad[:-2,1:-1]-4.*et
                    residual=np.linalg.norm(stencil-rhs)/(np.linalg.norm(rhs) or 1.)
                    gx=np.zeros_like(et);gy=np.zeros_like(et)
                    gx[1:-1]=(et[2:]-et[:-2])/(2*h);gx[0]=(et[1]-et[0])/h;gx[-1]=(et[-1]-et[-2])/h
                    gy[:,1:-1]=(et[:,2:]-et[:,:-2])/(2*h);gy[:,0]=(et[:,1]-et[:,0])/h;gy[:,-1]=(et[:,-1]-et[:,-2])/h
                    norm=np.sqrt(np.sum(gx*gx+gy*gy)*h*h)
                    check('frame '+str(k)+' fields',all(a[name].shape==(N,N) and np.isfinite(a[name]).all() for name in ('theta','eta','meanfree_rhs','dimensionless_rhs','original_stencil')))
                    check('frame '+str(k)+' norm stencil',residual<=1e-8 and np.array_equal(stencil,a['original_stencil']) and abs(norm/v[k]-1)<1e-12 and abs(float(a['t'])-t[k])<1e-15)
                    check('frame '+str(k)+' RHS definition',np.array_equal(rhs,h*h*a['meanfree_rhs']) and np.max(np.abs(a['meanfree_rhs']-(th-th.mean())))<1e-13)
                    if k==0:
                        nodes=np.linspace(0,1,N+1);Y=np.broadcast_to(nodes[:,None],(N+1,N+1));Yc=.25*(Y[:-1,:-1]+Y[1:,:-1]+Y[:-1,1:]+Y[1:,1:]);initial=np.tanh((Yc-.5)/.01)
                        check('analytic initial theta sampled on new grid',np.max(np.abs(initial-th))<1e-12)
        return {'status':'PASS' if not errors else 'FAIL','errors':errors,'checks':checks,'folder':str(folder)}
    except Exception as exc:
        return {'status':'FAIL','errors':errors+[repr(exc)],'checks':checks,'folder':str(folder)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder');p.add_argument('--out');args=p.parse_args()
    report=check_result(args.folder)
    text=json.dumps(report,indent=2)+'\n'
    if args.out: Path(args.out).write_text(text)
    print(text);raise SystemExit(0 if report['status']=='PASS' else 2)
