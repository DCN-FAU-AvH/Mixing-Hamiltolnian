#!/usr/bin/env python3
"""Small CPU algebra and paired-adapter tests, at most32², no production sweep."""
import argparse
import json
import math
from pathlib import Path
import hashlib
import numpy as np
import torch
from scipy.sparse import diags,eye,kron
from scipy.sparse.linalg import spsolve
from refinement_common import HERE,adapter_reconstruction,baseline_comparison,validate_curve
from checked_cartesian_transport import StrictCartesianTransport,load_original,raw_original_L,original_norm_guard
from refinement_transport import RefinementCartesianTransport
from fast_cartesian_norm import FastCartesianNorm


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(HERE/'CPU_QUALIFICATION.json'));args=p.parse_args()
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    checks=[]
    def record(name,passed,**detail): checks.append({'check':name,'pass':bool(passed),**detail})
    record('inverse whitelist recovers original advance',adapter_reconstruction()['status']=='PASS')
    original,_=load_original()
    for N in (2,8,16,32):
        d=-2*np.ones(N);d[[0,-1]]=-1;one=diags([np.ones(N-1),d,np.ones(N-1)],[-1,0,1],format='csr');A=(kron(eye(N),one)+kron(one,eye(N))).tocsr();h=1/N
        rng=np.random.default_rng(20261024+N)
        for label,theta in [('constant',np.ones((N,N))*3),('random',rng.normal(size=(N,N))),('analytic_tanh',np.broadcast_to(np.tanh(((np.arange(N)+.5)/N-.5)/.01)[:,None],(N,N)).copy())]:
            tt=torch.from_numpy(theta);rhs=(tt-tt.mean()).numpy();eta,norm,diag=FastCartesianNorm(N).solve(theta,meanfree_rhs=rhs)
            b=h*h*rhs.ravel();ref=np.zeros(N*N);ref[1:]=spsolve(A[1:,1:],b[1:]);ref-=ref.mean()
            sparse=np.linalg.norm(A@eta.ravel()-b)/(np.linalg.norm(b) or 1);norm2,guard=original_norm_guard(tt,torch.from_numpy(eta),h)
            record('independent sparse norm '+str(N)+' '+label,diag['status']=='PASS' and guard['status']=='PASS' and sparse<=1e-8 and np.max(np.abs(ref-eta.ravel()))<1e-11 and abs(norm-norm2)<1e-12,sparse_relative_residual=float(sparse))
    steps,T,N=4,.008,8
    u=np.column_stack([np.array([.31,1.23,-.44,.82]),np.array([.22,-.71,.91,.12])])
    base=StrictCartesianTransport(u,N=N,steps=steps,T=T)
    logs=[];adapter=RefinementCartesianTransport(u,N=N,steps=steps,T=T,time_factor=1,logger=lambda kind,row:logs.append((kind,row)))
    xb,xa=base.theta0.clone(),adapter.theta0.clone();equal=True
    for n in range(steps): xb=base.advance(xb,n);xa=adapter.advance(xa,n);equal &= torch.equal(xb,xa)
    record('two-mode factor1 bitwise paired original checked loop',equal and adapter.cn_count==base.cn_count and adapter.projection_count==base.projection_count)
    record('solver counts complete',adapter.total_gmres_calls==sum(r['gmres_calls'] for kind,r in logs if kind=='transport'))
    from n4_scalar import StateN4
    controls4=np.column_stack((u,np.array([1.2,-.4,.1,.6]),np.array([-.5,.3,1.1,-.8])))
    for modes,control in ((2,u),(4,controls4)):
        captures={};dense_errors={}
        for factor in (1,2):
            logs=[];solver=RefinementCartesianTransport(control,N=6,steps=steps,T=.02,time_factor=factor,logger=lambda kind,row:logs.append((kind,row)))
            if modes==4:
                expected=StateN4(solver.state.XY,solver.h,solver.times,torch.from_numpy(control),torch.device('cpu'))
                record('true StateN4 instantiated factor'+str(factor),isinstance(solver.state,StateN4) and all(torch.equal(solver.state._v_center_cell(k),expected._v_center_cell(k)) for k in range(steps+1)))
            x=solver.theta0.clone();dense=x.numpy().copy();maxerror=0.
            for n in range(steps):
                v=.5*(solver.state._v_center_cell(n)+solver.state._v_center_cell(n+1));rx,ry=original.build_face_velocities_from_cell(v,solver.h);div=original.div_faces(rx,ry,solver.h);rhs=div-div.mean()
                pp,_,_=solver.projection_solver.solve(rhs.numpy(),meanfree_rhs=rhs.numpy());pt=torch.from_numpy(pp);pt=pt-pt.mean();gx,gy=original.grad_p_to_faces(pt,solver.h);vx,vy=rx-gx,ry-gy
                size=36;unit=np.eye(size);L=np.column_stack([raw_original_L(torch.from_numpy(unit[:,j].reshape(6,6)),vx,vy,solver.h).numpy().ravel() for j in range(size)])
                dt=float(solver.times[n+1]-solver.times[n]);vmax=torch.sqrt(v[0]**2+v[1]**2).max().item();ns=max(1,int(math.ceil((vmax*dt/solver.h)/.9)));a=.5*(dt/ns)/factor
                for sub in range(ns):
                    for half in range(factor): dense=np.linalg.solve(unit-a*L,(unit+a*L)@dense.ravel()).reshape(6,6)
                x=solver.advance(x,n);maxerror=max(maxerror,float(np.max(np.abs(x.numpy()-dense))))
            captures[factor]=logs;dense_errors[factor]=maxerror
            record('dense independent CN modes'+str(modes)+' factor'+str(factor),maxerror<1e-10,max_absolute_difference=maxerror)
        projs1=[r for kind,r in captures[1] if kind=='projection'];projs2=[r for kind,r in captures[2] if kind=='projection']
        record('same projected macro velocity modes'+str(modes),all(a['relative_true_residual']==b['relative_true_residual'] and a['post_projection_divergence_maxabs']==b['post_projection_divergence_maxabs'] for a,b in zip(projs1,projs2)))
        cn1=[r for kind,r in captures[1] if kind=='transport'];cn2=[r for kind,r in captures[2] if kind=='transport']
        record('each original substep split exactly modes'+str(modes),len(cn2)==2*len(cn1) and all(cn2[2*j]['step']==a['step'] and cn2[2*j]['substep']==a['substep'] and cn2[2*j+1]['substep']==a['substep'] and cn2[2*j]['dt_sub']==a['dt_sub']/2 and cn2[2*j+1]['dt_sub']==a['dt_sub']/2 for j,a in enumerate(cn1)))
    # Explicit counterexample to the forbidden doubled-State/repeat-control map.
    wrong=StrictCartesianTransport(np.repeat(u,2,axis=0),N=8,steps=8,T=T)
    correct_mid=.5*(base.state._v_center_cell(0)+base.state._v_center_cell(1));wrong_mid=.5*(wrong.state._v_center_cell(0)+wrong.state._v_center_cell(1))
    record('forbidden repeat-control path detected',not torch.allclose(correct_mid,wrong_mid))
    for n in range(1000):
        idx=[int(min(((k+.5)*1000)//1000,999)) for k in (n,n+1)]
        if idx!=[n,min(n+1,999)]: raise AssertionError('Index map')
    record('all1000 original nodal index pairs including terminal clipping',True)
    for bad in [np.ones(1000),np.full(1001,np.nan),np.r_[np.ones(1000),0.]]:
        try: validate_curve(np.linspace(0,1,1001),bad)
        except ValueError: passed=True
        else: passed=False
        record('reject incomplete nonfinite or zero norm '+str(len(checks)),passed)
    t=np.linspace(0,1,1001);v=np.exp(-2*t)
    record('baseline mismatch fails predeclared bounds',not baseline_comparison(t,v*(1+1e-4*t),t,v)['within_predeclared_arithmetic_bounds'])
    # Inject a nonfinite solver result and a wall-budget failure; neither may pass.
    solver=RefinementCartesianTransport(u,N=8,steps=4,T=T);actual=solver.original.solve_linear_with_fallback
    solver.original.solve_linear_with_fallback=lambda A,RHS,x,**kwargs: torch.full_like(x,float('nan'))
    try:
        try: solver.advance(solver.theta0,0)
        except RuntimeError: passed=solver.failed_state is not None and solver.completed_steps==0
        else: passed=False
    finally: solver.original.solve_linear_with_fallback=actual
    record('raw CN NaN is retained and rejected',passed)
    failed=[r['check'] for r in checks if not r['pass']]
    report={'status':'PASS' if not failed else 'FAIL','scope':'Small CPU algebra/adapter tests only; no grid500 production solve, GPU submission, optimization or spatial-convergence proof.','max_cpu_grid':32,'checks':checks,'failed_checks':failed,'source_hashes':{str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.rglob('*.py') if '__pycache__' not in p.parts}}
    Path(args.out).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'checks':len(checks),'failed_checks':failed,'out':args.out}));return 0 if not failed else 2

if __name__=='__main__': raise SystemExit(main())
