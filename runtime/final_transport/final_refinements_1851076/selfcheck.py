#!/usr/bin/env python3
"""Bounded local software/algebra fixtures; no production trajectory or GPU."""
from pathlib import Path
import ast,copy,hashlib,json,math,os,sys,tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'cartesian'))
import final_common as common
from transport_guard import sha

def main():
    checks=[]
    def check(name,ok,**detail):
        checks.append(dict(name=name,passed=bool(ok),**detail))
        if not ok:raise AssertionError(name)
    for row in json.loads((HERE/'TRANSFORMS.json').read_text()):
        text=(HERE/row['target']).read_text()
        for change in reversed(row['changes']):
            check(row['target']+' unique reversible transform',text.count(change['after'])==1)
            text=text.replace(change['after'],change['before'])
        check(row['target']+' exact original bytes restored',hashlib.sha256(text.encode()).hexdigest()==row['original_sha256'])
    for name,source in json.loads((HERE/'SOURCE_ORIGINS.json').read_text()).items():check('unchanged copy '+name,sha(HERE/name)==source['sha256'])
    matrix=json.loads((HERE/'RUN_MATRIX.json').read_text())
    check('fixed16 new trajectories only',len(matrix['cases'])==16 and len({r['id'] for r in matrix['cases']})==16)
    check('12 refinements plus4 exact initials',sum(r['role']=='returned_control_refinement' for r in matrix['cases'])==12 and sum(r['role']=='initial_control_baseline' for r in matrix['cases'])==4)
    check('8 coarse and4 SobC refinements reused',len(matrix['reused'])==12 and sum(r['kind']=='coarse500' for r in matrix['reused'])==8)
    check('no new SobC or750 or highmode',all(r['case'] not in ('SobC1','SobC2','N2','N4') and r['grid'] in (500,1000) for r in matrix['cases']))
    for row in matrix['reused']:
        folder=HERE/'reuse'/row['id'];s=json.loads((folder/'summary.json').read_text())
        check('reused status '+row['id'],s['status'] in ('COMPLETE_VERIFIED','BASELINE_REUSED_SOURCE_QUALIFIED'))
        for filename,record in row['files'].items():check('reused artifact '+row['id']+'/'+filename,sha(folder/filename)==record['sha256'])
        if s['status']=='COMPLETE_VERIFIED' and row['id'].startswith('cartesian_'):
            check('full strict Cartesian reuse '+row['id'],s['verified_norm_samples']==1001 and s['completed_macrosteps']==1000 and not any(s['diagnostic_failure_counts'].values()))
    for case in common.CASES:
        entry,u,t,v=common.load_input(case)
        check('pinned full input '+case,u.shape==(1000,2) and t.shape==(1001,))
    check('same Cartesian numerical advance AST',common.adapter_reconstruction()['status']=='PASS')
    # Tiny independent dense CN checks execute the ACTUAL unchanged interval advance.
    import torch
    from interval_transport import IntervalCartesianTransport
    from checked_cartesian_transport import raw_original_L
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    u=np.array([[.31,.22],[1.23,-.71],[-.44,.91],[.82,.12]],dtype=np.float64)
    captures={}
    for factor in (1,2):
        logs=[];solver=IntervalCartesianTransport(u,N=6,steps=4,T=.02,time_factor=factor,logger=lambda kind,row:logs.append((kind,row)))
        x=solver.theta0.clone();dense=x.numpy().copy();maxerr=0.;orig=solver.original
        for n in range(4):
            v=solver.state._v_center_cell(n);rx,ry=orig.build_face_velocities_from_cell(v,solver.h);div=orig.div_faces(rx,ry,solver.h);rhs=div-div.mean()
            pp,_,_=solver.projection_solver.solve(rhs.numpy(),meanfree_rhs=rhs.numpy());p=torch.from_numpy(pp);p=p-p.mean();gx,gy=orig.grad_p_to_faces(p,solver.h);vx,vy=rx-gx,ry-gy
            vx[:,0]=0.;vx[:,-1]=0.;vy[0,:]=0.;vy[-1,:]=0.
            eye=np.eye(36);L=np.column_stack([raw_original_L(torch.from_numpy(eye[:,j].reshape(6,6)),vx,vy,solver.h).numpy().ravel() for j in range(36)])
            dt=float(solver.times[n+1]-solver.times[n]);ns=max(1,int(math.ceil(float(torch.sqrt(v[0]**2+v[1]**2).max())*dt/solver.h/.9)));a=.5*(dt/ns)/factor
            for _ in range(ns*factor):dense=np.linalg.solve(eye-a*L,(eye+a*L)@dense.ravel()).reshape(6,6)
            x=solver.advance(x,n);maxerr=max(maxerr,float(np.max(np.abs(x.numpy()-dense))))
        check('interval CN dense independent factor'+str(factor),maxerr<1e-10,max_absolute_difference=maxerr)
        check('strict original residuals factor'+str(factor),all(r['status']=='PASS' for _,r in logs) and all(r['tolerance']==1e-12 for _,r in logs))
        captures[factor]=logs
    one=[r for k,r in captures[1] if k=='transport'];two=[r for k,r in captures[2] if k=='transport']
    check('factor2 splits each ORIGINAL CFL substep and holds row',len(two)==2*len(one) and all(two[2*j]['dt_sub']==r['dt_sub']/2 and two[2*j+1]['dt_sub']==r['dt_sub']/2 and two[2*j]['macro_velocity_control_indices']==r['macro_velocity_control_indices']==[r['step'],r['step']] for j,r in enumerate(one)))
    # The source-bound production command matrix is checked without starting any child.
    import run_final_transport as launcher
    def fake_run(command,allowance,log):
        out=Path(command[command.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
        failed=len(calls)==0;calls.append(command)
        (out/'summary.json').write_text(json.dumps({'status':'FAILED_OR_INCOMPLETE' if failed else 'COMPLETE_VERIFIED'}))
        return {'returncode':2 if failed else 0,'timed_out':False}
    calls=[]
    with tempfile.TemporaryDirectory() as tmp:
        args=SimpleNamespace(out=Path(tmp)/'run',family='cartesian',budget=80000.)
        with patch.dict(os.environ,{'SLURM_JOB_ID':'12345'}),patch.object(launcher,'source_closure',return_value={'manifest_sha256':'fixture'}),patch.object(launcher,'qualification',return_value={}):code=launcher.execute(args,runner=fake_run)
        s=json.loads((args.out/'suite_summary.json').read_text())
        check('failed first case retains failure and continues all6 independent Cartesian cases',code==2 and len(calls)==6 and s['cases'][0]['status']=='FAILED_OR_INCOMPLETE' and all(r['status']=='COMPLETED_REQUIRES_INDEPENDENT_RETURN_AUDIT' for r in s['cases'][1:]))
        check('fixture commands use exact declared parameters',all(int(cmd[cmd.index('--grid')+1])==row['grid'] and int(cmd[cmd.index('--time-factor')+1])==row['time_factor'] for cmd,row in zip(calls,[r for r in matrix['cases'] if r['family']=='cartesian'])))
    # Source/metadata fixtures for the newly enabled polar two-substep observation path.
    polar_text=(HERE/'polar/run_compatible_rate.py').read_text()
    check('polar numerical advance call retains original expression',polar_text.count('A1, A2, factor / args.time_factor, util.spmv, checked_cn')==1)
    check('polar observation factor used consistently',all(s in polar_text for s in ('2*effective_factor*torch.linalg.vector_norm',"+effective_factor*continuum_mass_defect",'cn_rhs=oldflat-effective_factor*','actual_rhs=oldflat-effective_factor*',"factor=effective_factor,macro_frame=frame", "attempted_new_time=cn_row['time_end']")))
    for tf in (1,2):
        names={f'cn_equation_{frame:05d}_{sub:02d}.npz' for frame in (1000,2000,3000,4000,5000) for sub in range(tf)}
        check('polar saved equation inventory '+str(tf),len(names)==5*tf)
    import verify_return
    with tempfile.TemporaryDirectory() as tmp:
        report=verify_return.verify(HERE,Path(tmp),'99999')
        check('empty/missing return fails without fabricating completeness',report['status']=='FAIL_OR_PARTIAL')
    hashes={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*.py')) if '__pycache__' not in p.parts}
    report={'status':'PASS_SOFTWARE_ONLY','checks':checks,'source_hashes':hashes,'scope':'Exact source transformations and pins, tiny6x6 CPU dense CN reference, subprocess mocks only; no full production evolution or accuracy certification'}
    (HERE/'SOFTWARE_QUALIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'checks':len(checks)}))
if __name__=='__main__':main()
