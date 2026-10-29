#!/usr/bin/env python3
"""Predeclared bounded GPU transport diagnostic, not a mixing benchmark.

theta0=r*cos(phi) is regular at the origin. For the centered basis,
theta_exact=r*cos(phi-g(r)*t). Three fixed configurations use 200 CN steps total.
No optimizer, mix-norm, fit, changed solve tolerance or adaptive rerun.
"""
from pathlib import Path
import argparse,hashlib,json,os,time,traceback,signal,math
import numpy as np
import torch
import run_compatible_rate as production
from compatible_polar_flux import compatible_face_velocities_torch,vertex_streamfunction

CONFIGURATIONS=((32,64,.002,50),(64,128,.002,50),(64,128,.001,100))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--budget',type=float,default=1740.)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    result=dict(status='STARTING',configurations=list(CONFIGURATIONS),cases=[],new_optimizer_calls=0,
                new_norm_calls=0,new_gradient_calls=0,new_adjoint_calls=0,
                source_sha256=production.sha(__file__),candidate_manifest_sha256=production.sha(production.HERE/'SOURCE_MANIFEST.json'),
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),budget_seconds=args.budget,
                known_control=[1.,0.],known_initial_scalar='r*cos(phi)',
                runtime_manifest_sha256=production.sha(production.RUNTIME/'SOURCE_MANIFEST.json'))
    started=time.perf_counter()
    interrupted={'signal':None};theta=None;index=None;last_completed_step=0;dt=None
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda signum,_frame:interrupted.update(signal=signum))
    production.write_json(args.out/'summary.json',result)
    def check_budget():
        if interrupted['signal'] is not None or time.perf_counter()-started>=args.budget:
            raise RuntimeError('Known-solution resource/signal limit')
    try:
        if not math.isfinite(args.budget) or not 0<args.budget<=3600:
            raise ValueError('Known-solution budget must be finite and in(0,3600]')
        if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
            raise RuntimeError('Allocated CUDA GPU required')
        if 'A100' not in torch.cuda.get_device_name():raise RuntimeError('Allocated A100 required')
        torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
        mf=json.loads((production.HERE/'SOURCE_MANIFEST.json').read_text())
        for name,entry in mf['files'].items():
            if production.sha(production.HERE/name)!=entry['sha256']:raise RuntimeError('Source pin mismatch '+name)
        geom,ops,util,cn,_=production.load_runtime()
        for index,(nr,np_,dt,steps) in enumerate(CONFIGURATIONS):
            check_budget();last_completed_step=0
            horizon=dt*steps
            grid,_,_,_=geom.initialize_polar(.5,nr,np_,horizon,steps,steps,'cuda','init1')
            vr,vp,_=compatible_face_velocities_torch(grid,1)
            a=ops.get_advection_matrix_sparse(grid,vr,vp)
            A=util.scipy_sparse_to_torch_coo(a,device='cuda',dtype=torch.float64).coalesce()
            # The zero second operator avoids any basis2 component without
            # changing the production advance/checked-CN expressions.
            Z=torch.sparse_coo_tensor(torch.empty((2,0),device='cuda',dtype=torch.int64),
                                     torch.empty(0,device='cuda'),A.shape).coalesce()
            r=grid['R'];phi=grid['Phi'];theta=r*torch.cos(phi)
            initial=theta.cpu().numpy();residual_sum=0.;rows=[]
            production.save_npz(args.out/f'initial_{index}.npz',theta=initial,R=r.cpu().numpy(),
                                Phi=phi.cpu().numpy(),Area=grid['Area'].cpu().numpy(),dt=dt,steps=steps)
            for step in range(steps):
                check_budget()
                theta=production.advance(theta,1.,0.,A,Z,dt/2,util.spmv,cn)
                info=cn.last_diagnostics
                if not info.get('completed') or info['status']!='SOLVED_TRUE_RESIDUAL':
                    raise RuntimeError('Known-solution checked-CN guard failed')
                residual_sum+=float(info['actual_absolute_residual'])
                last_completed_step=step+1
                row=dict(step=step,time=(step+1)*dt,diagnostics=info)
                production.append_json(args.out/f'cn_{index}.jsonl',row);rows.append(row)
            host=theta.cpu().numpy();rr=r.cpu().numpy();pp=phi.cpu().numpy();area=grid['Area'].cpu().numpy()
            g=2.59807*np.tanh(rr)/(rr*np.cosh(rr)**2)
            exact=rr*np.cos(pp-g*horizon)
            psi,_=vertex_streamfunction(grid,1);rc=rr[:,0];dr=float(grid['dr']);dp=float(grid['dphi'])
            gbar=(psi[1:,0]-psi[:-1,0])/(rc*dr)
            eigenfrequency=gbar*np.sin(dp)/dp
            phase=2*steps*np.arctan(dt*eigenfrequency/2)
            discrete=rr*np.cos(pp-phase[:,None])
            semidiscrete=rr*np.cos(pp-(eigenfrequency*horizon)[:,None])
            error=float(np.linalg.norm(host-discrete))
            # For this one radial basis each angular block is real skew-
            # symmetric. Its CN propagator is orthogonal and resolvent norm<=1.
            # Accumulated Euclidean true residuals therefore bound solve error.
            # The following floating-point allowance is a diagnostic envelope,
            # not an interval-certified bound for all rounding operations.
            arithmetic=2048*np.finfo(float).eps*steps*max(1,float(np.linalg.norm(initial)))
            envelope=residual_sum+arithmetic
            item=dict(grid=[nr,np_],dt=dt,steps=steps,horizon=horizon,
                exact_discrete_error_l2=error,accumulated_true_residuals=residual_sum,arithmetic_envelope=arithmetic,
                passed=bool(np.isfinite(error) and np.isfinite(envelope) and residual_sum>=0 and error<=envelope),
                continuum_weighted_L2_error=float(np.sqrt(np.sum(area*(host-exact)**2))),
                time_only_discrete_weighted_L2_error=float(np.sqrt(np.sum(area*(discrete-semidiscrete)**2))),
                mass_initial=float(np.sum(initial*area)),mass_final=float(np.sum(host*area)),
                L2_squared_initial=float(np.sum(initial*initial*area)),L2_squared_final=float(np.sum(host*host*area)))
            production.save_npz(args.out/f'fields_{index}.npz',theta=host,exact=exact,discrete=discrete,
                                semidiscrete=semidiscrete,initial=initial,R=rr,Phi=pp,Area=area,
                                psi=psi,dt=dt,steps=steps)
            result['cases'].append(item)
            if not item['passed']:raise RuntimeError('Analytic discrete rotation exceeds propagated solver/arithmetic envelope')
        result['status']='PASS_BOUNDED_KNOWN_SOLUTION'
        result['spatial_error_ratio']=result['cases'][0]['continuum_weighted_L2_error']/result['cases'][1]['continuum_weighted_L2_error']
        result['time_only_error_ratio']=result['cases'][1]['time_only_discrete_weighted_L2_error']/result['cases'][2]['time_only_discrete_weighted_L2_error']
    except BaseException as exc:
        result.update(status='FAILED_KNOWN_SOLUTION',error=repr(exc),traceback=traceback.format_exc())
        if theta is not None:
            fields=getattr(exc,'finite_fields',{})
            retained={k:v.detach().cpu().numpy() for k,v in fields.items() if isinstance(v,torch.Tensor)}
            production.save_npz(args.out/'failed_state.npz',theta=theta.detach().cpu().numpy(),
                                case_index=index,last_completed_step=last_completed_step,
                                time=last_completed_step*dt,**retained)
    finally:
        result['elapsed_seconds']=time.perf_counter()-started
        result['signal']=interrupted['signal']
        production.write_json(args.out/'summary.json',result)
        production.write_json(args.out/'RETURN_INVENTORY.json',dict(slurm_job_id=result['slurm_job_id'],
            wrapper_sha256=result['source_sha256'],files={str(p.relative_to(args.out)):production.sha(p)
            for p in sorted(args.out.rglob('*')) if p.is_file() and p.name!='RETURN_INVENTORY.json'}))
    return 0 if result['status']=='PASS_BOUNDED_KNOWN_SOLUTION' else 2


if __name__=='__main__':raise SystemExit(main())
