#!/usr/bin/env python3
"""Read-only source/count/guard/saved-equation audit; no evolution or new criterion."""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
from scipy.sparse import coo_matrix

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sparse(p):
    z=npz(p);return coo_matrix((z['values'],z['indices']),shape=tuple(z['shape'])).tocsr()
def relative(lhs,rhs):return float(np.linalg.norm(lhs-rhs))/(float(np.linalg.norm(rhs)) or 1.)

def verify(candidate,run,job):
    checks=[];variants=[]
    def check(name,ok):
        checks.append({'name':name,'passed':bool(ok)})
        if not ok:raise AssertionError(name)
    result={'status':'FAIL_OR_PARTIAL','checks':checks,'cases':variants,'scope':'Actual source, identity, log completeness and original residual gates plus saved-equation reconstruction; no grid-convergence or gradient-pass claim'}
    try:
        manifest=read(candidate/'SOURCE_MANIFEST.json')
        for name,item in manifest['files'].items():check('source '+name,sha(candidate/name)==item['sha256'])
        summary=read(run/'suite_summary.json');check('job/manifest',summary['expected_job']==job and summary['source_closure']['manifest_sha256']==sha(candidate/'SOURCE_MANIFEST.json'))
        inventory=read(run/'RETURN_INVENTORY.json');check('inventory job/source',inventory['job_id']==job and inventory['source_manifest_sha256']==sha(candidate/'SOURCE_MANIFEST.json'))
        for name,pin in inventory['files'].items():check('returned '+name,sha(run/name)==pin)
        actual={str(p.relative_to(run)) for p in run.rglob('*') if p.is_file() and p!=run/'RETURN_INVENTORY.json'}
        check('returned complete file set',actual==set(inventory['files']))
        declared=[r for r in read(candidate/'RUN_MATRIX.json')['cases'] if summary['family']=='all' or r['family']==summary['family']]
        check('exact declared inventory',[r['id'] for r in summary['cases']]==[r['id'] for r in declared])
        for spec,receipt in zip(declared,summary['cases']):
            row={'id':spec['id'],'status':'FAIL_OR_PARTIAL'};variants.append(row)
            try:
                folder=run/spec['id'];s=read(folder/'summary.json')
                check(spec['id']+' completed',receipt['status']=='COMPLETED_REQUIRES_INDEPENDENT_RETURN_AUDIT' and s['status']=='COMPLETE_VERIFIED')
                check(spec['id']+' summary bound',sha(folder/'summary.json')==receipt['summary_sha256'] and str(s['slurm_job_id'])==job)
                if spec['family']=='polar':
                    n=spec['grid'];tf=spec['time_factor'];M=5000
                    check(spec['id']+' exact numerical specification',s['dimensions']['Nr']==n and s['dimensions']['Nphi']==n and s['dimensions']['T']==5 and s['dimensions']['steps']==M and s['refinement']['time_factor']==tf and s['transport']['tolerance']==1e-10 and s['transport']['maxiter']==300 and s['norm']['eps']==1e-8 and s['norm']['residual_tolerance']==1e-8)
                    control=npz(folder/'grid_and_controls.npz')['control'];pin=npz(candidate/spec['control'])['control'] if spec['control'].endswith('.npz') else np.load(candidate/spec['control'])
                    check(spec['id']+' control bitwise',np.array_equal(control,pin) and control.dtype==pin.dtype)
                    norm=rows(folder/'norm_solves.jsonl');cn=rows(folder/'transport_solves.jsonl');curve=npz(folder/'complete_history.npz')
                    check(spec['id']+' complete frame/solve inventory',len(norm)==M+1 and len(cn)==M*tf and s['cn_calls_completed']==M*tf and s['norm_calls_returned']==M+1)
                    check(spec['id']+' original norm gates',all(r['frame']==i and r['passed'] and r['original_gpu']['true_relative_weighted']<=1e-8 and r['original_gpu']['quadratic']>=0 and math.isfinite(r['mix_norm']) and r['mix_norm']>0 for i,r in enumerate(norm)))
                    factor=.0005/tf
                    check(spec['id']+' original CN gates and substep identity',all(r['step']==i//tf and r['substep']==i%tf and r['factor']==factor and r['completed'] and r['mass_balance_passed'] and r['diagnostics']['requested_tolerance']==1e-10 and r['diagnostics']['requested_cap']==300 and r['diagnostics']['actual_iterations_started']<=300 and 0<=r['diagnostics']['actual_relative_residual']<=1e-10 for i,r in enumerate(cn)))
                    check(spec['id']+' curve exact log identity',np.array_equal(curve['mix_norm'],np.array([r['mix_norm'] for r in norm])) and curve['time'][0]==0 and curve['time'][-1]==5)
                    a1,a2=sparse(folder/'actual_A1.npz'),sparse(folder/'actual_A2.npz')
                    expected_files={f'cn_equation_{frame:05d}_{sub:02d}.npz' for frame in (1000,2000,3000,4000,5000) for sub in range(tf)}
                    check(spec['id']+' exactly5or10 saved CN equations',{p.name for p in folder.glob('cn_equation_*.npz')}==expected_files)
                    max_r=0.
                    for frame in (1000,2000,3000,4000,5000):
                        prior=None
                        for sub in range(tf):
                            z=npz(folder/f'cn_equation_{frame:05d}_{sub:02d}.npz');index=(frame-1)*tf+sub;log=cn[index]
                            check(spec['id']+f' equation metadata {frame}/{sub}',int(z['macro_frame'])==frame-1 and int(z['substep'])==sub and int(z['time_factor'])==tf and float(z['factor'])==factor and float(z['time_start'])==log['time_start'] and float(z['time_end'])==log['time_end'] and np.array_equal(z['control'],control[frame-1]))
                            old=z['theta_old'].ravel();new=z['theta_next'].ravel();u=z['control'];rhs=old-factor*(u[0]*(a1@old)+u[1]*(a2@old));lhs=new+factor*(u[0]*(a1@new)+u[1]*(a2@new));r=relative(lhs,rhs);max_r=max(max_r,r)
                            check(spec['id']+f' independent CN residual {frame}/{sub}',np.isfinite(old).all() and np.isfinite(new).all() and r<=1e-10)
                            check(spec['id']+f' saved RHS arithmetic {frame}/{sub}',relative(z['rhs'].ravel(),rhs)<=64*np.finfo(float).eps)
                            if prior is not None:check(spec['id']+f' two substeps link {frame}',np.array_equal(prior,z['theta_old']))
                            prior=z['theta_next']
                        check(spec['id']+f' final substep to macro snapshot {frame}',np.array_equal(prior,npz(folder/f'snapshot_{frame:05d}.npz')['theta']))
                    row['maximum_saved_CN_relative_residual']=max_r
                else:
                    n=spec['grid'];tf=spec['time_factor'];entry=read(candidate/'cartesian/INPUTS.json')[spec['case']]
                    check(spec['id']+' exact specification',s['grid']==n and s['time_factor']==tf and s['steps']==1000 and s['T']==1 and s['solver_tolerances']=={'projection':1e-12,'transport':1e-12,'norm':1e-8} and s['source_closure']['manifest_sha256']==sha(candidate/'SOURCE_MANIFEST.json'))
                    control=npz(folder/'bound_control.npz')['control'];pin=npz(candidate/'cartesian'/entry['control'])['control'];check(spec['id']+' exact control',np.array_equal(control,pin))
                    logs={k:rows(folder/(k+'_diagnostics.jsonl')) for k in ('projection','transport','norm')};curve=npz(folder/'curve.npz')
                    check(spec['id']+' complete counters',len(logs['projection'])==1000 and len(logs['norm'])==1001 and s['verified_norm_samples']==1001 and s['completed_macrosteps']==1000 and all(s['diagnostic_counts'][k]==len(v) for k,v in logs.items()) and not any(s['diagnostic_failure_counts'].values()))
                    for kind,tol in [('projection',1e-12),('transport',1e-12),('norm',1e-8)]:check(spec['id']+' original '+kind+' gate',all(r['status']=='PASS' and r['finite'] and r['tolerance']==tol and math.isfinite(r['relative_true_residual']) and 0<=r['relative_true_residual']<=tol for r in logs[kind]))
                    check(spec['id']+' interval row and split',all(r['macro_velocity_control_indices']==[r['step'],r['step']] and r['time_factor']==tf and r['dt_sub']==r['original_dt_sub']/tf and r['half_substep'] in range(tf) for r in logs['transport']))
                    check(spec['id']+' complete exact norm curve',curve['t'].shape==curve['mix_norm'].shape==(1001,) and curve['t'][0]==0 and curve['t'][-1]==1 and np.array_equal(curve['mix_norm'],np.array([r['norm'] for r in logs['norm']])))
                    for frame in (0,200,400,600,800,1000):
                        z=npz(folder/f'frame_{frame:05d}.npz');u=z['eta'];p=np.pad(u,1,mode='edge');lhs=p[1:-1,2:]+p[1:-1,:-2]+p[2:,1:-1]+p[:-2,1:-1]-4*u;rhs=z['dimensionless_rhs'];check(spec['id']+f' literal saved norm {frame}',relative(lhs,rhs)<=1e-8)
                row['status']='PASS_ORIGINAL_DISCRETE_GUARDS'
            except Exception as exc:row['error']=repr(exc)
        result['status']='PASS_ORIGINAL_DISCRETE_GUARDS' if all(r['status']=='PASS_ORIGINAL_DISCRETE_GUARDS' for r in variants) and len(variants)==len(declared) else 'FAIL_OR_PARTIAL'
    except Exception as exc:result['error']=repr(exc)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--job',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    for parent in (a.candidate.resolve(),a.run.resolve()):
        if a.out.resolve().is_relative_to(parent):p.error('Audit output must be outside candidate and observed run')
    result=verify(a.candidate.resolve(),a.run.resolve(),a.job);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['status']);return 0 if result['status']=='PASS_ORIGINAL_DISCRETE_GUARDS' else 2
if __name__=='__main__':raise SystemExit(main())
