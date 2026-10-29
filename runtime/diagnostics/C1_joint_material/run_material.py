"""Two declared C1 DD material refinements. Streaming, no optimizer/adjoint/PDE.

Only N400000 with repeat1 or repeat2. Whole T=1, unchanged frozen final control.
Prepare only until the parent accepts actual full134 diagnostic evidence.
"""
from pathlib import Path
import argparse,hashlib,json,math,os,signal,time,traceback
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def constants(dt):
    return [0.,1.,2.,.5,math.pi,-math.pi,2*math.pi,-2*math.pi,math.pi**2,-math.pi**2,4*math.pi**2,-4*math.pi**2,dt,-dt/2]
def check_sources(expected):
    p=HERE/'SOURCE_MANIFEST.json'
    if sha(p)!=expected:raise RuntimeError('External source-manifest identity mismatch')
    manifest=json.loads(p.read_text())
    for name,digest in manifest['files'].items():
        if sha(HERE/name)!=digest:raise RuntimeError('Pinned source/input changed:'+name)
    b=json.loads((HERE/'bindings.json').read_text())
    u=np.load(HERE/'inputs/control.npy',allow_pickle=False)
    if u.shape!=(1000,2) or u.dtype!=np.float64 or not np.isfinite(u).all() or arrsha(u)!=b['control_values_sha256']:raise RuntimeError('Control binding failed')
    return manifest,b,u

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repeat',type=int,choices=[1,2],required=True);ap.add_argument('--out',type=Path);ap.add_argument('--expected-source-manifest',required=True);ap.add_argument('--budget',type=float,default=20000);ap.add_argument('--selfcheck',action='store_true');a=ap.parse_args()
    manifest,b,control=check_sources(a.expected_source_manifest)
    expanded=np.ascontiguousarray(np.repeat(control,a.repeat,axis=0))
    assert np.array_equal(expanded.reshape(1000,a.repeat,2),np.repeat(control[:,None,:],a.repeat,axis=1))
    if a.selfcheck:
        print(json.dumps(dict(status='SOURCE_INPUT_REPEAT_ONLY_PASS',GPU_executed=False,markers=400000,repeat=a.repeat,steps=len(expanded))));return 0
    if not a.out or not 0<a.budget<=86400 or not os.environ.get('SLURM_JOB_ID','').isdigit():raise RuntimeError('Fresh output,24h budget ceiling and numeric Slurm job required')
    out=a.out.resolve()
    if out.is_relative_to(HERE):raise RuntimeError('Output must be outside source')
    out.mkdir(parents=True,exist_ok=False);started=time.monotonic();rows=[];snapshots=[];state=None;completed=0;interrupted=False;last_attempt=None
    n=400000;m=len(expanded);dt=1./m;eps=1e-8
    rec=dict(status='STARTING',job_id=os.environ['SLURM_JOB_ID'],source_manifest_sha256=a.expected_source_manifest,bindings_sha256=sha(HERE/'bindings.json'),
        case='C1',markers=n,repeat=a.repeat,steps=m,T=1.,dt=dt,epsilon=eps,epsilon_per_chord=eps/(n-1),midpoint_tol=2e-16,max_newton_checks=30,Q=b['fixed']['Q'],
        control_values_sha256=arrsha(control),expanded_control_values_sha256=arrsha(expanded),DD_baseline_job='1851082',
        snapshots=snapshots,optimization_executed=False,PDE_executed=False,adjoint_executed=False,full_trajectory_allocated=False,
        no_redistribution=True,no_clipping=True,scientific_scope='Fixed-control resolution sensitivity only; no convergence certification')
    def persist():
        rec.update(seconds=time.monotonic()-started,completed_steps=completed,completed_samples=len(rows))
        if rows:
            np.savez(out/'length_series_partial.npz',**{key:np.array([r[key] for r in rows]) for key in rows[0]})
        write(out/'summary.json',rec)
    def stop(_s,_f):
        nonlocal interrupted
        interrupted=True
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,stop)
    def limit():
        if interrupted or time.monotonic()-started>a.budget:raise RuntimeError('Resource or signal stop')
    try:
        persist();os.environ['TRITON_CACHE_DIR']=str(out/'triton_cache')
        import torch,triton
        from dd_triton import evaluate_kernel,commit_kernel,chords_kernel
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():raise RuntimeError('Allocated A100 required')
        torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.set_grad_enabled(False)
        rec['environment']=dict(torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,GPU=torch.cuda.get_device_name())
        U=torch.from_numpy(expanded).cuda();Q=torch.tensor(b['fixed']['Q'],device='cuda');penalty=.5*dt*torch.sum(U*(U@Q))
        original_u=torch.from_numpy(control).cuda();original_penalty=.5*.001*torch.sum(original_u*(original_u@Q))
        if abs(float(penalty-original_penalty))>64*np.finfo(float).eps*max(1.,abs(float(original_penalty))):raise RuntimeError('Full Q repeat penalty invariance failed')
        rec.update(control_penalty=float(penalty),original_control_penalty=float(original_penalty))
        np.save(out/'effective_control.npy',expanded)
        state=torch.zeros((4,n),device='cuda');state[0]=torch.linspace(0,1,n,dtype=torch.float64,device='cuda');state[1]=.5
        rec['actual_initial_values_sha256']=arrsha(state[:2].cpu().numpy())
        if rec['actual_initial_values_sha256']!=b['expected400k_initial_values_sha256']:raise RuntimeError('Actual400k initial geometry differs from archived grid')
        delta=torch.zeros_like(state);next_delta=torch.empty_like(state);next_state=torch.empty_like(state);mid=torch.empty_like(state)
        residual=torch.empty((2,n),device='cuda');bj=torch.empty((8,n),device='cuda');det=torch.empty(n,device='cuda');chord=torch.empty((2,n-1),device='cuda')
        C=torch.tensor(constants(dt),device='cuda');grid=(triton.cdiv(n,128),);options=dict(N=n,PER_MARKER=False,BLOCK=128,num_warps=4,enable_fp_fusion=False)
        snap_indices=set(range(0,m+1,m//5))
        def observe(index,checks=0,rmax=0.,rbound=0.,mindet=1.):
            if not bool(torch.isfinite(state).all()):raise RuntimeError('Nonfinite material state')
            chords_kernel[grid](state,chord,N=n,BLOCK=128,num_warps=4,enable_fp_fusion=False)
            squares=torch.sum(chord**2,dim=0);ordinary=torch.sqrt(squares);length=torch.sum(torch.sqrt(squares+(eps/(n-1))**2))
            excess=torch.clamp(torch.maximum(-torch.min(state[:2]),torch.max(state[:2])-1),min=0)
            row=dict(index=index,time=index*dt,original_control_index=-1 if index==0 else (index-1)//a.repeat,
                regularized_length=float(length),ordinary_length=float(torch.sum(ordinary)),maximum_chord=float(torch.max(ordinary)),minimum_chord=float(torch.min(ordinary)),
                domain_excess=float(excess),newton_checks=checks,residual_absolute=rmax,residual_bound=rbound,minimum_evaluated_abs_det=mindet)
            if not all(math.isfinite(v) for v in row.values()):raise RuntimeError('Nonfinite material scalar')
            rows.append(row)
            if index in snap_indices:
                path=out/('material_%05d.npz'%index);hi=state[:2].cpu().numpy();lo=state[2:].cpu().numpy()
                np.savez(path,coordinates_high=hi,coordinates_low=lo,time=np.float64(index*dt),index=np.int64(index))
                snapshots.append(dict(file=path.name,index=index,time=index*dt,sha256=sha(path),high_values_sha256=arrsha(hi),low_values_sha256=arrsha(lo)))
            if index%100==0:persist()
        observe(0);rec['status']='RUNNING';persist();tick=time.monotonic()
        for step in range(m):
            limit();delta.zero_();threshold=2e-16*(1+torch.max(torch.abs(state[:2])));minimum=float('inf')
            last_attempt=dict(interval_zero_based=step,residual_check=0)
            for k in range(30):
                last_attempt['residual_check']=k+1
                r=None
                evaluate_kernel[grid](state,delta,U[step],C,next_delta,residual,mid,bj,det,**options)
                if not bool(torch.isfinite(residual).all()):raise RuntimeError('Nonfinite residual')
                r=torch.max(torch.abs(residual));minimum=min(minimum,float(torch.min(torch.abs(det))))
                if bool(r<=threshold):break
                if bool(torch.any(torch.abs(det)<1e-14)):raise RuntimeError('Original determinant guard')
                delta.copy_(next_delta)
            else:raise RuntimeError('Original30check limit')
            commit_kernel[grid](state,delta,next_state,N=n,BLOCK=128,num_warps=4,enable_fp_fusion=False)
            state.copy_(next_state);completed=step+1
            observe(completed,k+1,float(r),float(threshold),minimum)
        torch.cuda.synchronize();rec.update(stream_seconds=time.monotonic()-tick,final_regularized_length=rows[-1]['regularized_length'],final_ordinary_length=rows[-1]['ordinary_length'],objective=-rows[-1]['regularized_length']+float(penalty),peak_memory_bytes=torch.cuda.max_memory_allocated())
        if len(rows)!=m+1 or len(snapshots)!=6:raise RuntimeError('Incomplete full-time coverage')
        rec['source_after_matches']=all(sha(HERE/p)==d for p,d in manifest['files'].items())
        if not rec['source_after_matches']:raise RuntimeError('Source changed during run')
        rec['status']='COMPLETED_FIXED_REFINEMENT';persist();(out/'length_series_partial.npz').replace(out/'length_series.npz')
    except BaseException as exc:
        rec.update(status='FAILED_RETAINED',error=repr(exc),traceback=traceback.format_exc())
        if last_attempt is not None:
            rec['last_attempt']=last_attempt
            for key,value in [('residual_abs',locals().get('r')),('residual_bound',locals().get('threshold'))]:
                if value is not None:
                    try:
                        number=float(value);rec['last_attempt'][key]=number if math.isfinite(number) else repr(number)
                    except BaseException as read_error:rec['last_attempt'][key+'_read_error']=repr(read_error)
        if state is not None:
            try:np.savez(out/'last_completed_material.npz',coordinates_high=state[:2].cpu().numpy(),coordinates_low=state[2:].cpu().numpy(),index=np.int64(completed))
            except BaseException as copy_error:rec['failure_snapshot_error']=repr(copy_error)
        persist()
    finally:
        rec['output_files']={p.name:sha(p) for p in out.iterdir() if p.suffix in ['.npz','.npy']};rec['seconds']=time.monotonic()-started;write(out/'summary.json',rec)
    return 0 if rec['status']=='COMPLETED_FIXED_REFINEMENT' else 2
if __name__=='__main__':raise SystemExit(main())
