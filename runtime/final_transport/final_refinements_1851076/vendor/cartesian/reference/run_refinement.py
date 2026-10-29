#!/usr/bin/env python3
"""Frozen-control Cartesian FV/norm grid or CN-substep sensitivity; no optimizer.
Use --mode reuse-baseline for qualified current C/Sob strict500 curve reuse.
Historical N2/N4 require one --grid 500 --time-factor 1 strict new baseline.
Every grid750/1000 or factor2 run requires its qualified --baseline directory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import time
import traceback
import numpy as np
from refinement_common import *


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('C1','C2','SobC1','SobC2','N2','N4'),required=True)
    p.add_argument('--grid',type=int,choices=(500,750,1000),default=500)
    p.add_argument('--time-factor',type=int,choices=(1,2),default=1)
    p.add_argument('--mode',choices=('run','reuse-baseline'),default='run')
    p.add_argument('--baseline')
    p.add_argument('--expected-job-id')
    p.add_argument('--out',required=True)
    p.add_argument('--budget-seconds',type=float,default=80000.)
    args=p.parse_args()
    if args.time_factor==2 and args.grid!=500: p.error('Space and time sweeps are separate; factor2 is only grid500')
    if args.mode=='reuse-baseline' and (args.grid,args.time_factor)!=(500,1): p.error('Only grid500/factor1 baseline may be reused')
    out=Path(args.out).resolve()
    if out==HERE or out.is_relative_to(HERE): p.error('Results must be outside immutable candidate source')
    if out.exists() and any(out.iterdir()): p.error('Output must be absent or empty')
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();strict=None;expected=None
    meta={'schema':'cartesian_refinement_v1','status':'STARTED','case':args.case,'grid':args.grid,'time_factor':args.time_factor,'mode':args.mode,'steps':1000,'T':1.,'snapshot_indices':list(SNAPSHOTS),'failures':[],'rate_full_window':None,'baseline_bounds':BASELINE_BOUNDS,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'control_time_map':'original adjacent State._v_center_cell(n), State._v_center_cell(n+1); unchanged 1001 nodal times','initial_scalar':'analytic tanh((Yc-.5)/.01), original 4-node cell-center arithmetic','solver_tolerances':{'projection':1e-12,'transport':1e-12,'norm':1e-8},'science_status':'FINITE_DISCRETIZATION_SENSITIVITY_ONLY','no_optimizer_or_adjoint':True}
    rows={k:[] for k in ('t','mix_norm','mass','energy','theta_min','theta_max')}
    counters={k:0 for k in ('projection','transport','norm')};failures=dict(counters);maximum={k:0. for k in counters}
    def save_curve(): save_npz(out/'curve.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in rows.items()})
    def limit():
        if time.perf_counter()-start>args.budget_seconds: raise TimeoutError('Wall-time budget reached')
    def log(kind,row):
        counters[kind]+=1
        if row['status']!='PASS': failures[kind]+=1
        residual=row.get('relative_true_residual',float('inf'))
        maximum[kind]=max(maximum[kind],residual) if math.isfinite(residual) else float('inf')
        with (out/(kind+'_diagnostics.jsonl')).open('a') as f: f.write(json.dumps(safe(row),allow_nan=False)+'\n');f.flush()
    def stop(signum,frame): raise InterruptedError('Received signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        if not math.isfinite(args.budget_seconds) or args.budget_seconds<=0: raise ValueError('Invalid budget')
        expected=source_closure();meta['source_closure']=expected
        orchestration=json.loads((HERE/'SCHEDULER_QUALIFICATION.json').read_text())
        if orchestration['status']!='PASS' or any(sha(HERE/name)!=pin for name,pin in orchestration['source_hashes'].items()): raise RuntimeError('Orchestration qualification missing or stale')
        meta['orchestration_qualification_sha256']=sha(HERE/'SCHEDULER_QUALIFICATION.json')
        meta['expected_slurm_job_id']=args.expected_job_id
        if args.expected_job_id and os.environ.get('SLURM_JOB_ID')!=args.expected_job_id: raise RuntimeError('Slurm job identity differs from suite binding')
        meta['adapter_reconstruction']=adapter_reconstruction()
        entry,control,old_t,old_norm=load_input(args.case)
        meta['input']=entry;meta['control_array_sha256']=entry['control_array_sha256']
        save_npz(out/'bound_control.npz',control=control)
        save_npz(out/'historical_reference_curve.npz',t=old_t,mix_norm=old_norm)
        if args.mode=='reuse-baseline':
            if entry['baseline_kind']!='existing_strict_DCT': raise ValueError('Historical CG curve is not a strict baseline')
            cpu=json.loads((HERE/'CPU_QUALIFICATION.json').read_text())
            if cpu['status']!='PASS' or cpu['failed_checks']: raise RuntimeError('Small independent CPU adapter qualification missing')
            if any(sha(HERE/name)!=pin for name,pin in cpu['source_hashes'].items() if name not in ('run_refinement.py','check_refinement.py')): raise RuntimeError('CPU fixture source hash is stale')
            reference=json.loads((HERE/entry['summary']).read_text())
            if reference['status']!='COMPLETE_VERIFIED' or reference['verified_norm_samples']!=1001 or reference['completed_macrosteps']!=1000 or any(reference['diagnostic_failure_counts'].values()): raise RuntimeError('Original strict reference incomplete')
            for name,pin in reference['source_closure'].items():
                if name in ('checked_cartesian_transport.py','fast_cartesian_norm.py') or name.startswith('original_runtime/'):
                    if sha(HERE/name)!=pin: raise RuntimeError('Original evaluator source differs: '+name)
            shutil.copy2(HERE/entry['curve'],out/'curve.npz')
            for k in rows:
                with np.load(out/'curve.npz') as z: rows[k]=z[k].tolist()
            meta.update({'status':'BASELINE_REUSED_SOURCE_QUALIFIED','baseline_role':'existing_strict500_reused','original_evaluation_source':entry['source_directory'],'original_diagnostic_counts':reference['diagnostic_counts'],'full_fit':ols(old_t,old_norm),'rate_full_window':ols(old_t,old_norm)['rate'],'qualification_basis':'Pinned unchanged original runtime/norm/strict transport; inverse transform recovers exact original advance; nonconstant 2/4-mode paired CPU and dense CN tests; full prior strict1001 source/control-bound curve. No new grid500 production solve.','cpu_fixture_report_sha256':sha(HERE/'CPU_QUALIFICATION.json'),'snapshot_artifacts':'Existing six strict FV snapshots remain at original source_directory; no new theta claimed for reuse.'})
        else:
            from check_refinement import check_result
            if (args.grid,args.time_factor)!=(500,1):
                if not args.baseline: raise ValueError('Refinement requires a source-bound qualified baseline')
                baseline=Path(args.baseline).resolve();report=check_result(baseline,verify_snapshots=True)
                if report['status']!='PASS': raise RuntimeError('Baseline independent check failed: '+json.dumps(report))
                base=json.loads((baseline/'summary.json').read_text())
                if base['case']!=args.case or base['grid']!=500 or base['time_factor']!=1 or base['control_array_sha256']!=entry['control_array_sha256'] or base['source_closure']!=expected: raise RuntimeError('Baseline case/control/source/grid identity failed')
                meta['baseline']={'path':str(baseline),'relative_path':os.path.relpath(baseline,out),'summary_sha256':sha(baseline/'summary.json'),'curve_sha256':sha(baseline/'curve.npz'),'status':base['status']}
            import torch
            import scipy
            import torch.nn.functional as F
            from refinement_transport import RefinementCartesianTransport
            from checked_cartesian_transport import original_norm_guard
            from fast_cartesian_norm import FastCartesianNorm
            job_id=os.environ.get('SLURM_JOB_ID','')
            if not job_id.isdigit(): raise RuntimeError('Production requires a Slurm job identity; login/local execution is forbidden')
            if not torch.cuda.is_available(): raise RuntimeError('Production requires CUDA A100; no heavy local fallback')
            device=torch.device('cuda:0');gpu=torch.cuda.get_device_name(device)
            if 'A100' not in gpu: raise RuntimeError('Production requires A100')
            torch.set_default_dtype(torch.float64)
            torch.cuda.synchronize();free,total=torch.cuda.mem_get_info(device)
            # 41 GMRES Krylov vectors plus states, fields and scratch, conservative 200 FP64 grids.
            estimate=200*args.grid*args.grid*8+512*1024**2
            disk_need=6*args.grid*args.grid*8*4+256*1024**2
            meta['memory_guard']={'estimated_gpu_bytes':estimate,'available_gpu_bytes':free,'gpu_total_bytes':total,'estimated_output_bytes':disk_need,'streaming_theta':True,'full_trajectory_allocated':False}
            if estimate>0.7*free: raise MemoryError('Conservative GPU working-set exceeds 70% of currently available memory')
            if shutil.disk_usage(out).free<2*disk_need: raise OSError('Insufficient free output storage with 2x reserve')
            meta['hardware']={'gpu':gpu,'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'cuda':torch.version.cuda}
            strict=RefinementCartesianTransport(control,N=args.grid,time_factor=args.time_factor,device=device,logger=log,check_limit=limit)
            h=1./args.grid;normsolver=FastCartesianNorm(args.grid,h=h,residual_tol=1e-8,workers=1)
            theta=strict.theta0;norm_seconds=0.;meta['status']='RUNNING';write_json(out/'summary.json',meta)
            for k in range(1001):
                limit()
                if k: theta=strict.advance(theta,k-1)
                started=time.perf_counter();theta_cpu=theta.detach().cpu().numpy();rhs=(theta-theta.mean()).detach().cpu().numpy()
                eta,cpu_norm,diag=normsolver.solve(theta_cpu,meanfree_rhs=rhs)
                et=torch.from_numpy(eta).to(device=device,dtype=torch.float64);et=et-et.mean()
                value,guard=original_norm_guard(theta,et,h,1e-8)
                discrepancy=abs(cpu_norm-value)/(abs(value) if value else 1.)
                if diag['status']!='PASS' or not math.isfinite(discrepancy) or discrepancy>1e-12: guard['status']='FAIL'
                guard.update({'frame':k,'time':float(strict.times[k]),'cpu_dct':diag,'cpu_vs_original_gradient_relative_difference':discrepancy})
                log('norm',guard)
                if guard['status']!='PASS' or value<=0:
                    save_npz(out/f'failed_norm_{k:05d}.npz',theta=theta_cpu,eta=et.cpu().numpy(),meanfree_rhs=rhs)
                    raise RuntimeError('Strict norm failed; no filtered curve fitting allowed')
                values={'t':float(strict.times[k]),'mix_norm':value,'mass':float(theta.sum()*h*h),'energy':float(.5*(theta**2).sum()*h*h),'theta_min':float(theta.min()),'theta_max':float(theta.max())}
                for name,v in values.items(): rows[name].append(v)
                if k in SNAPSHOTS:
                    padded=F.pad(et[None,None],(1,1,1,1),mode='replicate')[0,0]
                    stencil=padded[1:-1,2:]+padded[1:-1,:-2]+padded[2:,1:-1]+padded[:-2,1:-1]-4.*et
                    save_npz(out/f'frame_{k:05d}.npz',theta=theta_cpu,eta=et.cpu().numpy(),meanfree_rhs=rhs,dimensionless_rhs=h*h*rhs,original_stencil=stencil.cpu().numpy(),**{name:np.asarray(v) for name,v in values.items()})
                norm_seconds+=time.perf_counter()-started
                if k%100==0:
                    save_curve();write_json(out/'progress.json',{'verified_norm_samples':len(rows['t']),'completed_macrosteps':strict.completed_steps,'counts':counters,'seconds':time.perf_counter()-start});print(json.dumps({'case':args.case,'grid':args.grid,'factor':args.time_factor,'frame':k,'norm':value}),flush=True)
            save_curve()
            if strict.completed_steps!=1000 or counters['projection']!=1000 or counters['norm']!=1001 or any(failures.values()) or counters['transport']!=strict.cn_count: raise RuntimeError('Incomplete solver counts')
            fit=ols(np.asarray(rows['t']),np.asarray(rows['mix_norm']))
            comparison=baseline_comparison(np.asarray(rows['t']),np.asarray(rows['mix_norm']),old_t,old_norm)
            if (args.grid,args.time_factor)==(500,1):
                if entry['baseline_kind']=='existing_strict_DCT' and not comparison['within_predeclared_arithmetic_bounds']: raise RuntimeError('Existing strict baseline replay differs; never silently replace it')
                role='NEW_STRICT_BASELINE' if entry['baseline_kind'].startswith('historical') else 'EXISTING_BASELINE_REPLAY_MATCHED'
            else: role='REFINEMENT'
            meta.update({'status':'COMPLETE_VERIFIED','baseline_role':role,'old_curve_comparison':comparison,'historical_comparison_is_acceptance_truth':False if entry['baseline_kind'].startswith('historical') else True,'old_FV_theta_available':entry.get('old_FV_theta_available',True),'historical_limit':'No historical FV theta available; old characteristic display is not FV evidence. Strict N500 is a separate same-control baseline, not retroactive validation of old CG.' if entry['baseline_kind'].startswith('historical') else None,'full_fit':fit,'rate_full_window':fit['rate'],'norm_and_output_seconds':norm_seconds,'forward_seconds':strict.forward_seconds,'total_gmres_calls':strict.total_gmres_calls,'mass_max_absolute_drift':float(np.max(np.abs(np.asarray(rows['mass'])-rows['mass'][0]))),'energy_max_relative_drift':float(np.max(np.abs(np.asarray(rows['energy'])-rows['energy'][0]))/abs(rows['energy'][0]))})
        if source_closure()!=expected: raise RuntimeError('Source/input closure changed during run')
    except BaseException as exc:
        meta['status']='FAILED_OR_INCOMPLETE';meta['rate_full_window']=None;meta.pop('full_fit',None)
        meta['failures'].append({'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        if strict is not None and strict.failed_state is not None: save_npz(out/'failed_transport_state.npz',**{k:v.cpu().numpy() for k,v in strict.failed_state.items()})
    finally:
        save_curve()
        meta.update({'verified_norm_samples':len(rows['t']),'completed_macrosteps':strict.completed_steps if strict else (1000 if meta['status']=='BASELINE_REUSED_SOURCE_QUALIFIED' else 0),'diagnostic_counts':counters,'diagnostic_failure_counts':failures,'maximum_relative_true_residual':maximum,'wall_seconds':time.perf_counter()-start})
        meta['outputs']={f.name:{'sha256':sha(f),'bytes':f.stat().st_size} for f in sorted(out.iterdir()) if f.is_file() and f.name!='summary.json' and not f.name.endswith('.tmp')}
        write_json(out/'summary.json',meta)
    print(json.dumps({'status':meta['status'],'out':str(out),'rate':meta['rate_full_window']}),flush=True)
    return 0 if meta['status'] in ('COMPLETE_VERIFIED','BASELINE_REUSED_SOURCE_QUALIFIED') else 2

if __name__=='__main__': raise SystemExit(main())
