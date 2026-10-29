#!/usr/bin/env python3
"""Small CPU qualification only: no production evolution or large norm sweep."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve
import torch

from fast_cartesian_norm import FastCartesianNorm, original_stencil_numpy, original_gradient_norm_numpy
from checked_cartesian_transport import load_original, StrictCartesianTransport, original_norm_guard, raw_original_L, true_residual


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    original,_=load_original()
    cases=[]
    failures=[]
    rng=np.random.default_rng(20261024)
    for N in (2,8,16,32):
        solver=FastCartesianNorm(N)
        h=1.0/N
        i=np.arange(N)+0.5
        # Independent sparse matrix with all Neumann corner/edge degrees.
        d=-2*np.ones(N); d[[0,-1]]=-1
        one=diags([np.ones(N-1),d,np.ones(N-1)],[-1,0,1],format='csr')
        A=kron(eye(N),one)+kron(one,eye(N))
        samples={'zero':np.zeros((N,N)), 'constant':np.ones((N,N))*3,
                 'random':rng.normal(size=(N,N)),
                 'highest_mode':np.cos(np.pi*(N-1)*i[:,None]/N)*np.cos(np.pi*(N-1)*i[None,:]/N),
                 'smooth_mode':np.cos(np.pi*i[:,None]/N)*np.ones((1,N)),
                 'mean_offset':rng.normal(size=(N,N))+1e4}
        for name,theta in samples.items():
            eta,value,diag=solver.solve(theta)
            b=(h*h)*(theta-theta.mean()).ravel()
            # Pin one node to zero then restore original mean-zero gauge.
            reference=np.zeros(N*N)
            reference[1:]=spsolve(A.tocsr()[1:,1:],b[1:])
            reference-=reference.mean()
            refnorm=original_gradient_norm_numpy(reference.reshape(N,N),h)
            poterr=float(np.max(np.abs(eta.ravel()-reference)))
            mres=np.linalg.norm(A@eta.ravel()-b)/(np.linalg.norm(b) or 1)
            norm,valueguard=original_norm_guard(torch.from_numpy(theta),torch.from_numpy(eta),h)
            normdiff=abs(norm-value)
            ok=diag['status']=='PASS' and valueguard['status']=='PASS' and mres<=1e-8 and poterr<=1e-10 and abs(value-refnorm)<=1e-10 and normdiff<=1e-13
            row={'N':N,'fixture':name,'pass':bool(ok),'sparse_residual':float(mres),'potential_maxabs_vs_sparse_gauge':poterr,
                 'norm_abs_vs_sparse':float(abs(value-refnorm)),'norm_abs_numpy_vs_original_torch_gradient':normdiff,
                 'numpy_diagnostic':diag,'torch_diagnostic':valueguard}
            if name in ('smooth_mode','highest_mode'):
                k=1 if name=='smooth_mode' else N-1
                l=0 if name=='smooth_mode' else N-1
                lam=-4*np.sin(np.pi*k/(2*N))**2-4*np.sin(np.pi*l/(2*N))**2
                expected=(h*h)*theta/lam; expected-=expected.mean()
                row['analytic_potential_maxabs']=float(np.max(np.abs(expected-eta)))
                row['pass'] &= row['analytic_potential_maxabs']<=1e-12
            cases.append(row)
            if not row['pass']: failures.append({'N':N,'fixture':name})
    for N in (8,16,32):
        h=1/N; i=np.arange(N)+0.5
        rhs=np.cos(np.pi*i[:,None]/N)*np.ones((1,N))+0.3*np.cos(3*np.pi*i[None,:]/N)*np.ones((N,1))
        rhs_t=torch.from_numpy(rhs); rhs_t=rhs_t-rhs_t.mean()
        eta,_,diag=FastCartesianNorm(N,residual_tol=1e-12).solve(rhs_t.numpy(),meanfree_rhs=rhs_t.numpy())
        legacy=original.cg_poisson_neumann(rhs_t,h)
        original_diag=true_residual(original.laplace_neumann(legacy,h),rhs_t,1e-12)
        diff=float(np.max(np.abs(eta-legacy.numpy())))
        ok=diag['status']=='PASS' and original_diag['status']=='PASS' and diff<1e-12
        cases.append({'fixture':'poisson_original_cg_well_conditioned_rhs','N':N,'pass':ok,
                      'potential_maxabs_vs_original':diff,'original_true_residual':original_diag,'dct':diag})
        if not ok: failures.append({'fixture':'poisson_original_cg_well_conditioned_rhs','N':N})
    for init in ('C1','C2'):
        N,steps,T=8,4,0.004
        t=np.linspace(0,T,steps+1)
        # Nonconstant C2-like control checks original adjacent-index averaging.
        u=np.ones((steps,2)) if init=='C1' else np.column_stack((np.cos(np.pi*t[:-1]/2),np.sin(np.pi*t[:-1]/2)))
        logs=[]
        strict=StrictCartesianTransport(u,N=N,steps=steps,T=T,logger=lambda kind,row:logs.append({'kind':kind,**row}))
        # An independently assembled dense CN solve checks the unmasked
        # original advection operator. Old-CG trajectory equivalence is NOT
        # claimed: the old near-zero-RHS projection failures remain archived.
        x=strict.theta0.clone(); reference=x.numpy().copy(); maxabs=0.; error=None
        try:
            for n in range(steps):
                vmid=0.5*(strict.state._v_center_cell(n)+strict.state._v_center_cell(n+1))
                rawx,rawy=original.build_face_velocities_from_cell(vmid,strict.h)
                div=original.div_faces(rawx,rawy,strict.h); rhs=div-div.mean()
                pp,_,_=strict.projection_solver.solve(rhs.numpy(),meanfree_rhs=rhs.numpy())
                p=torch.from_numpy(pp); p=p-p.mean()
                gx,gy=original.grad_p_to_faces(p,strict.h); vx,vy=rawx-gx,rawy-gy
                L=np.column_stack([raw_original_L(torch.from_numpy(np.eye(N*N)[:,j].reshape(N,N)),vx,vy,strict.h).numpy().ravel() for j in range(N*N)])
                dt=float((strict.times[n+1]-strict.times[n]).item())
                vmax=torch.sqrt(vmid[0]**2+vmid[1]**2).max().item()
                import math
                ns=max(1,int(math.ceil(vmax*dt/strict.h/0.9)))
                a=.5*dt/ns; I=np.eye(N*N)
                for _ in range(ns): reference=np.linalg.solve(I-a*L,(I+a*L)@reference.ravel()).reshape(N,N)
                x=strict.advance(x,n)
                maxabs=max(maxabs,float(np.max(np.abs(x.numpy()-reference))))
        except Exception as exc:
            error=repr(exc)
        ok=error is None and maxabs<1e-10 and strict.completed_steps==steps
        cases.append({'fixture':'transport_'+init,'N':N,'steps':steps,'T':T,'pass':bool(ok),
                      'theta_maxabs_vs_independent_dense_CN':maxabs,
                      'error':error,'logs':logs})
        if not ok: failures.append({'fixture':'transport_'+init,'error':error})
    for name,theta in [('nan',np.full((8,8),np.nan)),('wrong_shape',np.zeros((8,7))),('wrong_dtype',np.zeros((8,8),np.float32))]:
        try: FastCartesianNorm(8).solve(theta)
        except ValueError: ok=True
        else: ok=False
        cases.append({'fixture':'reject_'+name,'pass':ok})
        if not ok: failures.append({'fixture':'reject_'+name})
    here=Path(__file__).resolve().parent
    report={'status':'PASS' if not failures else 'FAIL','scope':'CPU grids at most 32x32; no production run qualification',
            'test_count':len(cases),'failures':failures,'cases':cases,
            'sources':{name:hashlib.sha256((here/name).read_bytes()).hexdigest() for name in ['fast_cartesian_norm.py','checked_cartesian_transport.py','test_cartesian_evaluation.py']}}
    path=here/'CPU_QUALIFICATION.json'
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'test_count':len(cases),'failures':failures,'report':str(path)}))
    return 0 if not failures else 1


if __name__=='__main__': raise SystemExit(main())
