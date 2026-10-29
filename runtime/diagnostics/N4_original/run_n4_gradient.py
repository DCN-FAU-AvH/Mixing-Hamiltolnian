"""Fixed historical N4 initial/final gradient diagnostics; no optimizer/PDE."""
from pathlib import Path
import argparse, importlib, json, os, signal, sys, time, traceback
import numpy as np
from support import sha, arrsha, write_json, difference_metrics

HERE = Path(__file__).resolve().parent


def selfcheck():
    binding = json.loads((HERE/'bindings.json').read_text())
    protocol = json.loads((HERE/'protocol.json').read_text())
    for name, digest in binding['files'].items():
        path = (HERE/name).resolve()
        if not path.is_relative_to(HERE) or sha(path) != digest:
            raise ValueError('Bound input/source mismatch: '+name)
    parent = json.loads((HERE/'parent_marker_bindings.json').read_text())
    if binding['config'] != parent['cases']['N4']:
        raise ValueError('Original configuration mismatch')
    for name, item in parent['files'].items():
        if name.startswith('closures/N4/'):
            path = HERE/'frozen'/name.removeprefix('closures/N4/')
        elif name.startswith('inputs/N4/'):
            path = HERE/'inputs'/name.removeprefix('inputs/N4/')
        else:
            continue
        if sha(path) != item['sha256']:
            raise ValueError('Original marker package source identity: '+name)
    d = np.load(HERE/'inputs/directions.npy', allow_pickle=False)
    if d.shape != (3,1000,4) or arrsha(d) != binding['directions_values_sha256']:
        raise ValueError('Direction identity')
    if np.max(np.abs(np.sqrt(.001*np.sum(d*d,axis=(1,2)))-1)) > 8*np.finfo(float).eps:
        raise ValueError('Direction normalization')
    if protocol['h'] != [10.**(-k) for k in range(2,13)]:
        raise ValueError('Step grid changed')
    for point,pin in binding['controls'].items():
        u = np.load(HERE/pin['file'],allow_pickle=False)
        if u.dtype != np.float64 or u.shape != (1000,4) or arrsha(u) != pin['values_sha256']:
            raise ValueError('Control identity: '+point)
    return binding, protocol


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--budget',type=float,default=80000.)
    p.add_argument('--selfcheck',action='store_true')
    a = p.parse_args()
    binding, protocol = selfcheck()
    if a.selfcheck:
        print(json.dumps({'status':'SOURCE_INPUT_ONLY_PASS','case':'N4','source_job':'1837158'}))
        return 0
    if a.out is None or not 0<a.budget<=82800:
        p.error('Require fresh --out and positive --budget <=82800')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); deadline=time.monotonic()+a.budget
    record=dict(status='STARTING',case='N4',source_job='1837158',
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),bindings_sha256=sha(HERE/'bindings.json'),
        protocol_sha256=sha(HERE/'protocol.json'),protocol=protocol,
        wrapper_sha256={q.name:sha(q) for q in HERE.glob('*.py')},
        optimization_executed=False,PDE_executed=False,projection_in_perturbations=False,
        old_gradient_archive_available=False,points={})
    def save():
        record['elapsed_seconds']=time.perf_counter()-start
        write_json(out/'summary.json',record)
    def archive(name,arrays):
        path=out/(name+'.npz')
        if path.exists():raise ValueError('No overwrite: '+str(path))
        np.savez(path,**arrays)
        return {'file':path.name,'sha256':sha(path),'arrays':{k:{'shape':list(v.shape),'dtype':str(v.dtype),'sha256':arrsha(v)} for k,v in arrays.items()}}
    model=None
    try:
        save()
        os.environ['TRITON_CACHE_DIR']=str(out/'triton_cache')
        import torch
        if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
            raise RuntimeError('Allocated A100 required')
        torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.set_grad_enabled(False)
        frozen=HERE/'frozen';sys.path.insert(0,str(frozen))
        from fused_n4_marker import FusedN4CachedMarkerModel
        from observation import Observer,forward_tangents
        model=FusedN4CachedMarkerModel(dict(polar=False,modes=4,T=1.,steps=1000,markers=100000,initial='constant'),
            device='cuda',checkpoint=64,epsilon=1e-8,midpoint_tol=2e-16,
            control_matrix=binding['config']['Q'],deadline=deadline,radius=10.)
        if model.kernels.maxiter!=30 or model.dt!=.001 or model.n!=100000:
            raise RuntimeError('Model configuration changed')
        for sig in (signal.SIGTERM,signal.SIGINT):
            signal.signal(sig,lambda _s,_f:setattr(model,'interrupted',True))
        record['environment']={'GPU':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,'dtype':'float64','host':os.uname().nodename}
        record['imported_modules']={}
        for name in ['model_core','cached_marker','graph_cached_marker','graph_marker','fused_n4_marker','n4_basis','n4_triton_pointwise','utils.ODE_solver']:
            q=Path(importlib.import_module(name).__file__).resolve()
            if not q.is_relative_to(frozen) or sha(q)!=binding['files'][str(q.relative_to(HERE))]:
                raise RuntimeError('Import escaped frozen closure: '+name)
            record['imported_modules'][name]={'file':str(q.relative_to(HERE)),'sha256':sha(q)}
        observer=Observer(model)
        direction_array=np.load(HERE/'inputs/directions.npy',allow_pickle=False)
        directions=torch.from_numpy(direction_array).cuda()
        torch.cuda.synchronize();record['setup_seconds']=time.perf_counter()-start

        def evaluate(u,name,gradient):
            model.invalidate_cache();observer.reset();tick=time.perf_counter()
            obs={'status':'RUNNING','gradient':gradient};arrays={'control':u.cpu().numpy()}
            value=grad=None
            try:
                model.check_limit();torch.cuda.synchronize()
                if gradient:value,grad=model.objective(u,gradient=True)
                else:value=model.objective(u,gradient=False)
                torch.cuda.synchronize()
                if not bool(torch.isfinite(value)) or (grad is not None and not bool(torch.isfinite(grad).all())):
                    raise RuntimeError('Nonfinite result')
                arrays.update(J=value.cpu().numpy(),endpoint=model._trajectory[-1].cpu().numpy())
                if grad is not None:arrays.update(coordinate_gradient=grad.cpu().numpy(),time_L2_gradient=(grad/model.dt).cpu().numpy())
                obs.update(status='EVALUATED',J=float(value))
            except BaseException as exc:
                obs.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            obs['seconds']=time.perf_counter()-tick;obs['diagnostics']=observer.summary()
            arrays.update(observer.payload());obs['artifact']=archive(name,arrays)
            if obs['status']=='EVALUATED' and (observer.forward_count!=1000 or observer.reverse_count!=(1000 if gradient else 0) or not obs['diagnostics']['original_residual_criterion_satisfied']):
                obs['status']='REJECTED_SOLVE_QUALITY'
            return obs,value,grad

        for point in protocol['points']:
            pr={'status':'STARTING','rows':[]};record['points'][point]=pr;save()
            try:
                u=torch.from_numpy(np.load(HERE/binding['controls'][point]['file'],allow_pickle=False)).cuda()
                if point=='initial' and not torch.equal(u.view(torch.int64),model.initial_control().view(torch.int64)):
                    raise RuntimeError('Initial formula does not reproduce saved control')
                base,j,g=evaluate(u,point+'_base',True);pr['base']=base;save()
                if base['status']!='EVALUATED':raise RuntimeError('Base failed')
                pr['base_J_bitwise_reproduced']=arrsha(np.asarray(float(j)))==arrsha(np.asarray(binding['expected_J'][point]))
                if not pr['base_J_bitwise_reproduced']:
                    raise RuntimeError('Historical objective exact reproduction failed; do not substitute tolerance')
                slopes=torch.sum(g[None]*directions,dim=(1,2));paired=model.dt*torch.sum((g/model.dt)[None]*directions,dim=(1,2))
                pr['pairing']=archive(point+'_pairing',{'control':u.cpu().numpy(),'directions':direction_array,'coordinate_gradient':g.cpu().numpy(),'analytic_slopes':slopes.cpu().numpy(),'L2_pairings':paired.cpu().numpy()})
                base_counts=observer.newton_checks.copy()
                try:
                    tr,ta=forward_tangents(model,u,directions,slopes);tr['status']='EVALUATED';tr['artifact']=archive(point+'_tangents',ta);pr['tangent']=tr
                except BaseException as exc:pr['tangent']={'status':'FAILED','error':repr(exc),'traceback':traceback.format_exc()}
                for di in range(3):
                    for hi,h in enumerate(protocol['h']):
                        row={'direction':di,'h':h,'metrics':None};pr['rows'].append(row)
                        for sign,factor in [('plus',1),('minus',-1)]:
                            proposal=u+(factor*h)*directions[di]
                            obs,_,_=evaluate(proposal,f'{point}_d{di}_h{hi}_{sign}',False)
                            obs['branch_changes_vs_base']=int(np.count_nonzero(observer.newton_checks!=base_counts))
                            row[sign]=obs;save()
                        if row['plus']['status']==row['minus']['status']=='EVALUATED':
                            row['metrics']=difference_metrics(float(j),row['plus']['J'],row['minus']['J'],float(slopes[di]),h)
                        save()
                pr['status']='ALL_PLANNED_OBSERVATIONS_ATTEMPTED'
            except BaseException as exc:
                pr.update(status='POINT_FAILED',error=repr(exc),traceback=traceback.format_exc())
            save()
        selfcheck();record['status']='OBSERVATIONS_FINISHED_CHECKER_REQUIRED'
    except BaseException as exc:
        record.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    finally:
        if model is not None:record['cache_statistics']=model.cache_statistics()
        record['output_files']={str(q.relative_to(out)):sha(q) for q in sorted(out.rglob('*.npz'))}
        save()
    return 0 if record['status']=='OBSERVATIONS_FINISHED_CHECKER_REQUIRED' else 1


if __name__=='__main__':sys.exit(main())
