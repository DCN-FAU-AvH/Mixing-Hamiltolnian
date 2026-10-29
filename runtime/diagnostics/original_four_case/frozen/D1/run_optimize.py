"""Fixed-original-model interface optimization on one allocated CUDA GPU."""
from pathlib import Path
import sys, os, json, time, signal, argparse, traceback, hashlib, math
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'runtime'))
from interface_optimizer import optimize, OptimizerConfig

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['D1','D2'],default='D2')
    parser.add_argument('--origin',choices=['initial','archived'],default='initial')
    parser.add_argument('--backend',choices=['original','support_pruned'],default='original')
    parser.add_argument('--resume-dir',type=Path,help='Completed checkpoint directory containing latest.npz and summary.json; restores its optimizer settings and full PR state')
    parser.add_argument('--policy',choices=['manuscript_pr','manuscript_pg','legacy_equivalent'],default='manuscript_pr')
    parser.add_argument('--step-policy',choices=['l2_step_memory','l2_step_memory_all','normalized_reset'],default='l2_step_memory')
    parser.add_argument('--updates',type=int,default=100)
    parser.add_argument('--budget',type=float,default=3600.)
    parser.add_argument('--trial-l2',type=float,default=.1)
    parser.add_argument('--trial-component-bound',type=float,default=.5)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();model=None
    record=dict(status='STARTING',case=args.case,origin=args.origin,policy=args.policy,backend=args.backend,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),torch_version=torch.__version__,cuda_version=torch.version.cuda,
        original_dimensions=dict(markers=100000,steps=5000,T=5.,epsilon=1e-8,midpoint_tol=2e-16,radius=10.),
        objective='Original regularized polyline length and unchanged shared Q penalty',
        source_manifest_sha256=hashlib.sha256((HERE/'source_manifest.json').read_bytes()).hexdigest(),
        optimizer_sha256=hashlib.sha256((HERE/'interface_optimizer.py').read_bytes()).hexdigest(),
        rate_computed=False,rate_in_optimization=False,old_results_overwritten=False)
    def safe(x):
        if isinstance(x,torch.Tensor):return None
        if isinstance(x,dict):return {k:safe(v) for k,v in x.items() if not isinstance(v,torch.Tensor)}
        if isinstance(x,(tuple,list)):return [safe(v) for v in x]
        if isinstance(x,np.generic):return safe(x.item())
        if isinstance(x,float) and not math.isfinite(x):return {'nonfinite_float':repr(x)}
        return x
    def write_json(path,value):
        tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(safe(value),indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def save():
        record['elapsed_seconds']=time.perf_counter()-started
        if model is not None:record['cache_statistics']=model.cache_statistics()
        if torch.cuda.is_available():
            free,total=torch.cuda.mem_get_info()
            record['memory']=dict(free_bytes=free,total_bytes=total,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        write_json(out/'summary.json',record)
    def checkpoint(u,history,state):
        record['optimization']=safe(state);record['status']=state['status'];record['history']=history
        arrays=dict(control=u.cpu().numpy(),objective=np.array(state['objective'],dtype=np.float64))
        for k in ('coordinate_gradient','stored_direction'):
            if isinstance(state.get(k),torch.Tensor):arrays[k]=state[k].cpu().numpy()
        temporary=out/'latest.npz.tmp'
        with temporary.open('wb') as f:np.savez(f,**arrays)
        temporary.replace(out/'latest.npz')
        if state['event']=='stop' or state['accepted_updates']%20==0:
            path=out/f"checkpoint_{state['accepted_updates']:06d}_{state['event']}.npz"
            with path.open('wb') as f:np.savez(f,**arrays)
        save()
        print(json.dumps(dict(event=state['event'],status=state['status'],iteration=state['accepted_updates'],
            J=state['objective'],projected_residual=state['projected_residual'],seconds=state['elapsed_seconds'],
            value_calls=state['counts']['value_calls'],gradient_calls=state['counts']['gradient_calls'])),flush=True)
    save()
    try:
        manifest=json.loads((HERE/'source_manifest.json').read_text())
        mismatches=[]
        for name,entry in manifest.items():
            path=HERE/name if name.startswith('inputs/') else HERE/'runtime'/name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:mismatches.append(name)
        record['source_integrity']=dict(checked_files=len(manifest),mismatches=mismatches)
        if mismatches:raise RuntimeError('Frozen source/inputs hash mismatch: '+repr(mismatches))
        if not torch.cuda.is_available():raise RuntimeError('Allocated CUDA GPU required')
        torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
        record['gpu']=dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()))
        os.environ['TRITON_CACHE_DIR']=str(out.resolve()/'triton_cache')
        if args.backend=='support_pruned':
            expected_backend={
                'perf_pruned_polar_marker.py':'21d0a44c4ce82baaa656ce0d7dcf2142dac8b1bf3155a84226c665c0574d79c8',
                'perf_pruned_polar_pointwise.py':'e5083f6c9e595aaa800000cbbb011c12d442bca69fa414069162bf850ef58b34'}
            actual_backend={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in expected_backend}
            if actual_backend!=expected_backend:raise RuntimeError('Qualified support-pruned backend hash mismatch')
            record['backend_integrity']=dict(sha256=actual_backend,qualification_job=1848494,
                qualification_scope='Original D2 archived control: full trajectory, J/g, endpoint and two-step-size FD; exact output bits')
            from perf_pruned_polar_marker import PrunedPolarCachedMarkerModel as SelectedMarkerModel
        else:
            from fused_polar_marker import FusedPolarCachedMarkerModel as SelectedMarkerModel
        contract=json.loads((HERE/'runtime/shared_control_cost.json').read_text())
        config=dict(polar=True,modes=2,T=5.,steps=5000,markers=100000,initial='constant' if args.case=='D1' else 'oscillatory')
        ts=time.perf_counter()
        model=SelectedMarkerModel(config,device='cuda',checkpoint=64,epsilon=1e-8,midpoint_tol=2e-16,
             control_matrix=contract['D1_D2']['Q'],deadline=time.monotonic()+args.budget,radius=10.)
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda _s,_f:setattr(model,'interrupted',True))
        torch.cuda.synchronize();record['setup_seconds']=time.perf_counter()-ts
        initial_state=initial_history=None
        if args.resume_dir is not None:
            directory=args.resume_dir.resolve()
            prior=json.loads((directory/'summary.json').read_text())
            if prior.get('case')!=args.case:raise ValueError('Resume case does not match requested case')
            if prior.get('source_manifest_sha256')!=record['source_manifest_sha256']:raise ValueError('Resume original model/input manifest differs')
            if prior.get('status') not in ('CONVERGED','UPDATE_LIMIT_UNCONVERGED','TIME_OR_SIGNAL_LIMIT_UNCONVERGED','LINE_SEARCH_FAILED_UNCONVERGED'):
                raise ValueError('Resume requires a completed checkpoint directory with terminal status')
            initial_state=prior['optimization'];initial_history=prior['history']
            with np.load(directory/'latest.npz',allow_pickle=False) as z:
                if float(z['objective'])!=float(initial_state['objective']):raise ValueError('Checkpoint array/metadata objective mismatch')
                for key in ('control','coordinate_gradient','stored_direction'):
                    initial_state[key]=torch.from_numpy(z[key].copy()).cuda()
            u0=initial_state['control'].clone()
            restored=initial_state['config'].copy()
            restored.update(max_updates=args.updates,time_budget_seconds=args.budget,initial_origin='full_state_resume')
            conf=OptimizerConfig(**restored)
            record.update(origin='full_state_resume',policy=conf.mode,resume_source=str(directory),
                resume_input_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in ('latest.npz','summary.json')})
        elif args.origin=='initial':u0=model.initial_control()
        else:
            path=HERE/'inputs'/f'{args.case}_archived.npz'
            with np.load(path,allow_pickle=False) as z:u0=torch.from_numpy(z['control'].copy()).cuda()
            record['initial_archive_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        if initial_state is None:
            conf=OptimizerConfig(mode=args.policy,max_updates=args.updates,time_budget_seconds=args.budget,
                initial_origin=f'{args.case}_{args.origin}',step_policy=args.step_policy,
                initial_trial_l2=args.trial_l2,trial_component_bound=args.trial_component_bound,step_growth=2.)
        record['optimizer_config']=conf.__dict__;record['status']='OPTIMIZING';save()
        torch.cuda.synchronize();ts=time.perf_counter()
        control,history,state=optimize(model,u0,conf,checkpoint,
            initial_state=initial_state,initial_history=initial_history)
        torch.cuda.synchronize();record['optimizer_seconds']=time.perf_counter()-ts
        record['optimization']=safe(state);record['history']=history;record['status']=state['status']
        record['software_completed']=state['status'] in ('CONVERGED','UPDATE_LIMIT_UNCONVERGED','TIME_OR_SIGNAL_LIMIT_UNCONVERGED')
        if initial_state is not None and not state.get('resumed_with_PR_history',False):record['software_completed']=False
        record['stationarity_met']=state['stationarity_met']
        record['final_control_sha256']=hashlib.sha256(np.ascontiguousarray(control.cpu().numpy()).tobytes()).hexdigest()
        if not record['software_completed']:raise RuntimeError('Optimization ended with '+state['status'])
    except BaseException as exc:
        record['driver_error']=repr(exc);record['traceback']=traceback.format_exc()
        if record['status'] in ('STARTING','OPTIMIZING'):record['status']='FAILED'
        raise
    finally:save()

if __name__=='__main__':main()
