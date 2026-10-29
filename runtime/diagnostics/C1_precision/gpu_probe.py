"""A100-only six-track DD probe. No optimizer/PDE/full-gradient claims.

Run both archived-count and original-global-threshold-selected-track modes.
All output tracks (including failures) are retained. Outputs are never reused.
"""
from pathlib import Path
import argparse,hashlib,json,math,os,sys,time,traceback
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def constants():
    return [0.,1.,2.,.5,math.pi,-math.pi,2*math.pi,-2*math.pi,
            math.pi**2,-math.pi**2,4*math.pi**2,-4*math.pi**2,.001,-.0005]
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--budget',type=float,default=3600);ap.add_argument('--expected-source-manifest',required=True);a=ap.parse_args()
    if not 0<a.budget<=86400:raise ValueError('budget outside authorized24h')
    if not os.environ.get('SLURM_JOB_ID','').isdigit():raise RuntimeError('Numeric Slurm job identity required')
    a.out=a.out.resolve()
    if a.out.is_relative_to(HERE):raise ValueError('Outputs must be outside candidate source')
    source_manifest=HERE/'PROBE_SOURCE_MANIFEST.json'
    if sha(source_manifest)!=a.expected_source_manifest:raise ValueError('Trusted source-manifest hash mismatch')
    source_pins=json.loads(source_manifest.read_text())
    for name,digest in source_pins['files'].items():
        if sha(HERE/name)!=digest:raise ValueError('Pinned probe source/input changed: '+name)
    a.out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    source={name:sha(HERE/name) for name in ['gpu_probe.py','dd_triton.py','check_probe.py']};meta=json.loads((HERE/'probe_inputs/manifest.json').read_text())
    if sha(HERE/'probe_inputs/tracks.npz')!=meta['tracks_sha256']:raise ValueError('input hash mismatch')
    rec=dict(status='STARTING',job_id=os.environ.get('SLURM_JOB_ID'),run_id='c1_dd_probe_20261026a',source_sha256=source,
        input_manifest_sha256=sha(HERE/'probe_inputs/manifest.json'),input_tracks_sha256=meta['tracks_sha256'],
        source_manifest_sha256=a.expected_source_manifest,
        optimization_executed=False,PDE_executed=False,full_gradient_accuracy_claimed=False,modes={})
    def save():rec['seconds']=time.monotonic()-start;write(a.out/'summary.json',rec)
    def check_time():
        if time.monotonic()-start>a.budget:raise TimeoutError('probe resource budget')
    try:
        save();os.environ['TRITON_CACHE_DIR']=str(a.out/'triton_cache')
        import torch,triton
        from dd_triton import evaluate_kernel,commit_kernel
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():raise RuntimeError('A100 required')
        torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
        rec['environment']=dict(python=sys.version,torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,GPU=torch.cuda.get_device_name(),hostname=os.uname().nodename)
        z=np.load(HERE/'probe_inputs/tracks.npz',allow_pickle=False)
        x0=z['x0'];counts=z['newton_checks'];limits=z['residual_limits'];n=x0.shape[1]
        U=torch.from_numpy(z['controls']).cuda();C=torch.tensor(constants(),device='cuda')
        opt=dict(N=n,PER_MARKER=True,BLOCK=32,num_warps=4,enable_fp_fusion=False)
        for mode in ['saved_counts','original_guard']:
            tick=time.monotonic();rec['modes'][mode]=dict(status='RUNNING');save()
            X=torch.zeros((4,n),device='cuda');X[:2]=torch.from_numpy(x0).cuda()
            D=torch.zeros_like(X);NEXT=torch.empty_like(X);MID=torch.empty_like(X);Y=torch.empty_like(X)
            RES=torch.empty((2,n),device='cuda');BJ=torch.empty((8,n),device='cuda');DET=torch.empty(n,device='cuda')
            states=torch.full((1001,4,n),float('nan'),device='cuda');states[0]=X
            mids=torch.full((1000,4,n),float('nan'),device='cuda');residuals=torch.full((1000,2,n),float('nan'),device='cuda')
            actual=np.full((1000,n),-1,dtype=np.int16);completed=0
            try:
                for step in range(1000):
                    check_time();D.zero_();done=torch.zeros(n,dtype=torch.bool,device='cuda')
                    required=torch.from_numpy(counts[step]).cuda();threshold=torch.from_numpy(limits[step]).cuda()
                    for k in range(30):
                        evaluate_kernel[(1,)](X,D,U[step],C,NEXT,RES,MID,BJ,DET,**opt)
                        if not bool(torch.isfinite(RES).all()):raise RuntimeError('nonfinite residual')
                        accepted=(k+1>=required) if mode=='saved_counts' else (torch.amax(torch.abs(RES),dim=0)<=threshold)
                        newly=accepted&~done
                        actual[step,newly.cpu().numpy()]=k+1
                        done|=accepted
                        if bool(done.all()):break
                        if bool(torch.any((torch.abs(DET)<1e-14)&~done)):raise RuntimeError('original determinant guard')
                        D.copy_(torch.where(done[None],D,NEXT))
                    else:raise RuntimeError('original30check limit')
                    if mode=='saved_counts' and not bool(torch.all(torch.amax(torch.abs(RES),dim=0)<=threshold)):
                        raise RuntimeError('same-count DD failed original residual criterion')
                    mids[step]=MID;residuals[step]=RES
                    commit_kernel[(1,)](X,D,Y,N=n,BLOCK=32,num_warps=4,enable_fp_fusion=False)
                    X.copy_(Y);states[step+1]=X;completed=step+1
                torch.cuda.synchronize();rec['modes'][mode]['status']='COMPLETE_SELECTED_TRACKS'
            except BaseException as exc:
                rec['modes'][mode].update(status='FAILED_RETAINED',error=repr(exc),traceback=traceback.format_exc())
            finally:
                path=a.out/(mode+'.npz');np.savez(path,states_high_low=states.cpu().numpy(),midpoints_high_low=mids.cpu().numpy(),signed_residuals=residuals.cpu().numpy(),newton_checks=actual,controls=z['controls'],x0=x0,residual_limits=limits)
                rec['modes'][mode].update(completed_steps=completed,seconds=time.monotonic()-tick,artifact=path.name,sha256=sha(path));save()
        rec['status']='COMPLETE_SELECTED_PROBE' if all(v['status']=='COMPLETE_SELECTED_TRACKS' for v in rec['modes'].values()) else 'PROBE_FAILED_RETAINED'
        rec['source_after']={name:sha(HERE/name) for name in source}
        if rec['source_after']!=source:raise RuntimeError('source changed during probe')
    except BaseException as exc:rec.update(status='ENTRY_FAILED_RETAINED',error=repr(exc),traceback=traceback.format_exc())
    finally:save()
    return 0 if rec['status']=='COMPLETE_SELECTED_PROBE' else 2

if __name__=='__main__':raise SystemExit(main())
