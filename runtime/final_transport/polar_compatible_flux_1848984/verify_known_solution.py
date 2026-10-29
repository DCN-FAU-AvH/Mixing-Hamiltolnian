#!/usr/bin/env python3
"""Independent NumPy audit of saved known-solution fields/guards; no solve."""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--expected-job',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    from return_inventory import validate_output
    try:a.out=validate_output(a.snapshot,a.run,a.out)
    except ValueError as exc:p.error(str(exc))
    checks=[];result=dict(status='RUNNING',checks=checks,no_solves=True,
        snapshot=str(a.snapshot.resolve()),observed_run=str(a.run.resolve()),expected_job=str(a.expected_job),
        known_control=[1.,0.],known_initial_scalar='r*cos(phi)')
    def check(name,ok):
        checks.append(dict(name=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    try:
        mf=json.loads((a.snapshot/'SOURCE_MANIFEST.json').read_text())
        for name,e in mf['files'].items():check('stage '+name,sha(a.snapshot/name)==e['sha256'])
        s=json.loads((a.run/'summary.json').read_text())
        from return_inventory import verify as verify_inventory
        result['returned_files_verified']=verify_inventory(a.run,a.expected_job,sha(a.snapshot/'run_known_solution.py'))
        check('job/source',str(s['slurm_job_id'])==str(a.expected_job) and s['source_sha256']==sha(a.snapshot/'run_known_solution.py') and s['candidate_manifest_sha256']==sha(a.snapshot/'SOURCE_MANIFEST.json'))
        check('completed all diagnostic configurations',s['status']=='PASS_BOUNDED_KNOWN_SOLUTION' and len(s['cases'])==3 and s['known_control']==[1.,0.])
        result['cases']=[]
        for k,(nr,nphi,dt,steps) in enumerate(((32,64,.002,50),(64,128,.002,50),(64,128,.001,100))):
            rows=[json.loads(x) for x in (a.run/f'cn_{k}.jsonl').read_text().splitlines() if x.strip()]
            check(f'case{k} exact work',len(rows)==steps)
            total=0.
            for j,row in enumerate(rows):
                d=row['diagnostics']
                check(f'case{k} step{j} finite absolute residual',isinstance(d.get('actual_absolute_residual'),(int,float)) and math.isfinite(d['actual_absolute_residual']) and d['actual_absolute_residual']>=0)
                total+=d['actual_absolute_residual']
                check(f'case{k} step{j} original strict guard',row['step']==j and row['time']==(j+1)*dt and d['completed'] and d['status']=='SOLVED_TRUE_RESIDUAL' and d['requested_tolerance']==1e-10 and d['requested_cap']==300 and d['actual_iterations_started']<=300 and (d['actual_relative_residual'] is not None and 0<=d['actual_relative_residual']<=1e-10))
            z=read(a.run/f'fields_{k}.npz');r=z['R'];phi=z['Phi'];area=z['Area'];psi=z['psi']
            check(f'case{k} shapes/time',r.shape==(nr,nphi) and int(z['steps'])==steps and float(z['dt'])==dt)
            dr=.5/nr;dp=2*np.pi/nphi;rc=r[:,0]
            rf=np.linspace(0,.5,nr+1);rc_expected=(rf[:-1]+rf[1:])/2
            pf=np.linspace(0,2*np.pi,nphi+1);pc=(pf[:-1]+pf[1:])/2
            check(f'case{k} independent original grid',phi.shape==(nr,nphi) and area.shape==(nr,nphi) and
                np.allclose(r,rc_expected[:,None],atol=2e-15,rtol=0) and
                np.allclose(phi,pc[None,:],atol=2e-15,rtol=0) and
                np.allclose(area,r*dr*dp,atol=0,rtol=64*np.finfo(float).eps) and np.all(area>0))
            psi_expected=.5*2.59807*(np.tanh(rf)**2-np.tanh(.5)**2)
            check(f'case{k} independent radial potential',psi.shape==(nr+1,nphi) and
                np.allclose(psi,psi_expected[:,None],atol=64*np.finfo(float).eps,rtol=0) and
                np.array_equal(psi,np.broadcast_to(psi[:,0,None],psi.shape)) and not np.any(psi[-1]))
            g=2.59807*np.tanh(r)/(r*np.cosh(r)**2)
            exact=r*np.cos(phi-g*dt*steps)
            gbar=(psi[1:,0]-psi[:-1,0])/(rc*dr)
            phase=2*steps*np.arctan(.5*dt*gbar*np.sin(dp)/dp)
            discrete=r*np.cos(phi-phase[:,None])
            initial=r*np.cos(phi)
            check(f'case{k} stored analytical fields',np.max(np.abs(z['exact']-exact))<=2e-15 and np.max(np.abs(z['discrete']-discrete))<=2e-15 and np.max(np.abs(z['initial']-initial))<=2e-15 and np.isfinite(z['theta']).all())
            err=float(np.linalg.norm(z['theta']-discrete))
            arithmetic=2048*np.finfo(float).eps*steps*max(1,float(np.linalg.norm(initial)))
            check(f'case{k} finite accumulated residual/envelope',math.isfinite(total) and total>=0 and math.isfinite(arithmetic) and arithmetic>=0 and math.isfinite(total+arithmetic))
            check(f'case{k} propagated diagnostic envelope',math.isfinite(err) and err<=total+arithmetic)
            result['cases'].append(dict(grid=[nr,nphi],exact_discrete_error=err,residual_sum=total,arithmetic_envelope=arithmetic,
                continuum_weighted_L2_error=float(np.sqrt(np.sum(area*(z['theta']-exact)**2)))))
        result['status']='PASS_KNOWN_SOLUTION_RETURN'
    except BaseException as exc:result.update(status='FAIL_KNOWN_SOLUTION_RETURN',error=repr(exc))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['status'])
    return 0 if result['status']=='PASS_KNOWN_SOLUTION_RETURN' else 2

if __name__=='__main__':raise SystemExit(main())
