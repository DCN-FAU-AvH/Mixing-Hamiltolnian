"""Separate fixed-control A100 audit of the frozen Cartesian model backends.

No optimizer, transport, mix-norm, fitted rate or control update is executed.
Graph/fused J, coordinate g and all 1001 marker states must match bitwise.
Two prescribed central differences/Taylor remainders are diagnostics only.
"""
from pathlib import Path
import argparse
import importlib
import json
import math
import os
import signal
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_optimize import verify_sources, sha, EXPECTED_OPTIMIZER_SHA256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=('C1','C2'),required=True)
    parser.add_argument('--points',choices=('initial','final','both'),default='initial')
    parser.add_argument('--optimization-dir',type=Path,help='Completed new 100-update optimization output for final/both')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--budget',type=float,default=80000.)
    parser.add_argument('--check-source',action='store_true')
    args=parser.parse_args()
    if args.points in ('final','both') and args.optimization_dir is None:
        parser.error('--optimization-dir is required for the new final endpoint')
    if not math.isfinite(args.budget) or args.budget<=0:
        parser.error('--budget must be positive and finite')
    integrity=verify_sources()
    if args.check_source:
        print(json.dumps(dict(status='PASS_SOURCE_ONLY',source_integrity=integrity,numerical_execution=False)))
        return 0
    sys.path.insert(0,str(HERE/'runtime'))
    import numpy as np
    import torch
    from model_adapter import case_config, Q, DIMENSIONS
    from graph_cached_marker import GraphCachedMarkerModel
    from fused_marker import FusedCachedMarkerModel

    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();models=[];handlers={}
    record=dict(status='STARTING',completed=False,case=args.case,points={},
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),torch_version=torch.__version__,
        cuda_version=torch.version.cuda,source_integrity=integrity,
        source_manifest_sha256=integrity['manifest_sha256'],probe_sha256=sha(__file__),
        driver_sha256=sha(HERE/'run_optimize.py'),dimensions=DIMENSIONS,Q=Q,
        protocol=dict(backend_acceptance='Finite J/g/1001-state trajectory; exact shape/dtype and every payload bit',
            diagnostic_h=[1e-5,1e-6],direction='[cos(2*pi*n/M), sin(2*pi*n/M)] normalized in dt-weighted L2',
            direction_independent_of_gradient=True,projection_in_FD=False,
            FD_absolute_tolerance='max(1e-4*max(1,|central FD|,|g dot v|),64*FP64eps*max(1,|Jplus|,|Jminus|)/h)',
            FD_tolerance_fixed_before_execution=True,FD_diagnostic_only=True,
            Taylor_outputs='J(u+hv)-J(u)-h*g dot v; J(u-hv)-J(u)+h*g dot v',
            FD_scope='Unconstrained derivative of the same discrete J; no projection or committed update',
            no_optimizer_or_rate=True,new_final='100 accepted updates, or actual stationarity reached earlier'))

    def safe(value):
        if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return [safe(v) for v in value]
        if isinstance(value,np.generic):return safe(value.item())
        if isinstance(value,float) and not math.isfinite(value):return {'nonfinite_float':repr(value)}
        return value

    def save():
        record['elapsed_seconds']=time.perf_counter()-start
        temp=out/'summary.json.tmp';temp.write_text(json.dumps(safe(record),indent=2,allow_nan=False)+'\n')
        temp.replace(out/'summary.json')

    def compare(left,right):
        same_meta=left.shape==right.shape and left.dtype==right.dtype
        finite=bool(torch.isfinite(left).all()) and bool(torch.isfinite(right).all())
        bits_equal=same_meta and bool(torch.equal(left.contiguous().view(torch.int64),right.contiguous().view(torch.int64)))
        return dict(shape=list(left.shape),dtype=str(left.dtype),same_shape_dtype=same_meta,
            finite=finite,bitwise_equal=bits_equal,
            max_absolute_difference=float(torch.max(torch.abs(left-right))) if same_meta and finite else None)

    try:
        save()
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
            raise RuntimeError('Allocated NVIDIA A100 required')
        torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
        record['gpu']=dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()))
        os.environ['TRITON_CACHE_DIR']=str(out/'triton_cache')
        deadline=time.monotonic()+args.budget
        # Verify import origins before constructing either numerical model.
        imports={}
        for name in ('model_adapter','model_core','cached_marker','graph_cached_marker','graph_marker',
                     'fused_marker','triton_pointwise','utils','utils.ODE_solver','utils.tools',
                     'utils.tools_polar','utils.validated_midpoint'):
            path=Path(importlib.import_module(name).__file__).resolve()
            if not path.is_relative_to(HERE):raise ValueError('Imported source escaped frozen closure: '+name)
            imports[name]=str(path.relative_to(HERE))
        record['imported_sources']=imports

        def interrupt(_signum,_frame):
            for model in models:model.interrupted=True
            raise InterruptedError('Probe signal received')
        for sig in (signal.SIGINT,signal.SIGTERM):handlers[sig]=signal.signal(sig,interrupt)
        kwargs=dict(device='cuda',checkpoint=64,epsilon=1e-8,midpoint_tol=2e-16,
            control_matrix=Q,deadline=deadline,radius=10.)
        setup={}
        for name,cls in (('graph',GraphCachedMarkerModel),('fused',FusedCachedMarkerModel)):
            tick=time.perf_counter();model=cls(case_config(args.case),**kwargs);models.append(model)
            torch.cuda.synchronize();setup[name]=time.perf_counter()-tick
        graph,fused=models;record['setup_seconds']=setup
        controls={}
        if args.points in ('initial','both'):
            controls['initial']=graph.initial_control()
        endpoint_meta=None
        if args.points in ('final','both'):
            directory=args.optimization_dir.resolve()
            prior=json.loads((directory/'summary.json').read_text())
            state=prior['optimization']
            if (prior.get('case')!=args.case or prior.get('source_manifest_sha256')!=integrity['manifest_sha256']
                    or prior.get('optimizer_sha256')!=EXPECTED_OPTIMIZER_SHA256 or not prior.get('software_completed')
                    or not (state.get('accepted_updates')==100 or
                            (prior.get('status')=='CONVERGED' and prior.get('stationarity_met') is True))):
                raise ValueError('Final probe requires the completed same-source new primary endpoint')
            with np.load(directory/'latest.npz',allow_pickle=False) as archive:
                raw=archive['control'].copy();saved_g=archive['coordinate_gradient'].copy();saved_j=archive['objective'].copy()
            if raw.shape!=(1000,2) or raw.dtype!=np.float64 or not np.isfinite(raw).all():
                raise ValueError('Invalid final control shape/dtype/values')
            control_hash=__import__('hashlib').sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            if control_hash!=prior.get('final_control_sha256'):
                raise ValueError('Final control value hash mismatch')
            if np.asarray(saved_j,dtype=np.float64).tobytes()!=np.asarray(state['objective'],dtype=np.float64).tobytes():
                raise ValueError('Final objective array/summary bits differ')
            if float(np.sqrt(.001*np.sum(raw*raw)))>10*(1+8*np.finfo(np.float64).eps):
                raise ValueError('Final control is outside the original radius')
            controls['final']=torch.from_numpy(raw).cuda()
            endpoint_meta=dict(optimizer_job=prior.get('slurm_job_id'),accepted_updates=state['accepted_updates'],
                status=prior['status'],stationarity_met=prior.get('stationarity_met'),
                input_files_sha256={name:sha(directory/name) for name in ('latest.npz','summary.json')},
                control_values_sha256=control_hash)
        record['status']='EVALUATING';save()
        for name,u in controls.items():
            point=dict(source='original initial control' if name=='initial' else endpoint_meta,
                source_manifest_sha256=integrity['manifest_sha256'],backend_results={},FD=[])
            record['points'][name]=point
            point['control_values_sha256']=__import__('hashlib').sha256(np.ascontiguousarray(u.cpu().numpy()).tobytes()).hexdigest()
            point['control_L2']=float(torch.sqrt(.001*torch.sum(u*u)))
            values={}
            for backend,model in (('graph',graph),('fused',fused)):
                model.invalidate_cache();torch.cuda.synchronize();tick=time.perf_counter()
                j,g=model.objective(u,gradient=True);torch.cuda.synchronize()
                values[backend]=(j,g)
                point['backend_results'][backend]=dict(J=float(j),Jg_seconds=time.perf_counter()-tick,
                    coordinate_gradient_maxabs=float(torch.max(torch.abs(g))),cache=model.cache_statistics())
            gj,gg=values['graph'];fj,fg=values['fused']
            point['comparison']=dict(J=compare(gj,fj),gradient=compare(gg,fg),
                full_trajectory=compare(graph._trajectory,fused._trajectory))
            point['backend_equivalent']=all(r['finite'] and r['bitwise_equal'] for r in point['comparison'].values())
            if name=='final':
                point['saved_endpoint_comparison']=dict(
                    J=compare(fj,torch.as_tensor(saved_j,device='cuda')),
                    gradient=compare(fg,torch.as_tensor(saved_g,device='cuda')))
                point['saved_endpoint_reproduced']=all(r['finite'] and r['bitwise_equal'] for r in point['saved_endpoint_comparison'].values())
            phase=torch.arange(1000,dtype=torch.float64,device='cuda')*(2*torch.pi/1000)
            direction=torch.stack((torch.cos(phase),torch.sin(phase)),dim=1)
            direction=direction/torch.sqrt(.001*torch.sum(direction*direction))
            slope=float(torch.sum(fg*direction))
            point['direction_L2']=float(torch.sqrt(.001*torch.sum(direction*direction)))
            point['directional_derivative']=slope
            payload=dict(control=u.cpu().numpy(),graph_J=gj.cpu().numpy(),fused_J=fj.cpu().numpy(),
                graph_gradient=gg.cpu().numpy(),fused_gradient=fg.cpu().numpy(),
                direction=direction.cpu().numpy(),graph_endpoint=graph._trajectory[-1].cpu().numpy(),
                fused_endpoint=fused._trajectory[-1].cpu().numpy())
            with (out/(name+'.npz')).open('wb') as stream:np.savez(stream,**payload)
            point['arrays_sha256']=sha(out/(name+'.npz'));save()
            if not point['backend_equivalent'] or (name=='final' and not point['saved_endpoint_reproduced']):
                raise RuntimeError('Fixed-control backend/endpoint bitwise gate failed: '+name)
            base=float(fj)
            for h in (1e-5,1e-6):
                model.check_limit();plus=float(fused.objective(u+h*direction,gradient=False))
                minus=float(fused.objective(u-h*direction,gradient=False))
                central=(plus-minus)/(2*h)
                scale=max(1.,abs(central),abs(slope))
                cancellation=64*np.finfo(np.float64).eps*max(1.,abs(plus),abs(minus))/h
                tolerance=max(1e-4*scale,cancellation)
                error=abs(central-slope)
                point['FD'].append(dict(h=h,Jplus=plus,Jminus=minus,central_difference=central,
                    coordinate_gradient_pairing=slope,absolute_error=error,relative_error=error/scale,
                    fixed_absolute_tolerance=tolerance,cancellation_floor=cancellation,
                    diagnostic_pass=all(math.isfinite(x) for x in (plus,minus,central,slope)) and error<=tolerance,
                    positive_Taylor_remainder=plus-base-h*slope,negative_Taylor_remainder=minus-base+h*slope,
                    positive_Taylor_remainder_over_h2=(plus-base-h*slope)/(h*h),
                    negative_Taylor_remainder_over_h2=(minus-base+h*slope)/(h*h)))
                save()
            point['FD_diagnostics_pass']=all(row['diagnostic_pass'] for row in point['FD'])
        record['source_integrity_after_run']=verify_sources()
        record['backend_equivalence_verified']=True
        record['FD_diagnostics_pass']=all(p['FD_diagnostics_pass'] for p in record['points'].values())
        record.update(completed=True,status='COMPLETE_BACKEND_EQUIVALENCE_AND_FD_DIAGNOSTICS',
            interpretation='Exact backend checks passed at these inputs only; two h values are diagnostic and do not prove all-direction gradient accuracy or convergence')
        save();return 0
    except BaseException as exc:
        record.update(status='FAILED_OR_INCOMPLETE',completed=False,error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)
        save()


if __name__=='__main__':
    raise SystemExit(main())
