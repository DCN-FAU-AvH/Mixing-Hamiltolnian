#!/usr/bin/env python3
"""A100 fixed-control C1/C2 full-horizon evaluation, with original-operator gates.

Same N=500, T=1, 1000 steps, original control interpolation/CFL subdivision,
Neumann operators and gradient norm. DCT replaces BOTH Poisson iterative
solves, explicitly; original CN GMRES remains. No optimization runs here.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import zipfile

import numpy as np
import scipy
import torch

from fast_cartesian_norm import FastCartesianNorm
from checked_cartesian_transport import StrictCartesianTransport, original_norm_guard, load_original

HERE=Path(__file__).resolve().parent
N,STEPS,T=500,1000,1.0
H=1.0/N
SNAPSHOTS=(0,200,400,600,800,1000)
NORM_TOL=1e-8
ARCHIVES={
 'C1':'ARCHIVED_MACHINE_PATH',
 'C2':'ARCHIVED_MACHINE_PATH',
}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def safe(v):
    if isinstance(v,dict): return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)): return [safe(x) for x in v]
    if isinstance(v,np.generic): return safe(v.item())
    if isinstance(v,float) and not math.isfinite(v): return {'nonfinite_float':repr(v)}
    return v


def write_json(path,data):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n'); tmp.replace(path)


def save_npz(path,**arrays):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as stream: np.savez(stream,**arrays)
    tmp.replace(path)


def append_json(path,data):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(safe(data),allow_nan=False)+'\n'); stream.flush()


def source_closure():
    _,original=load_original()
    paths=[HERE/'run_cartesian_rate.py',HERE/'fast_cartesian_norm.py',HERE/'checked_cartesian_transport.py',
           HERE/'REFERENCE_INPUTS.json',HERE/'original_runtime/SOURCE_MANIFEST.json']
    paths += [HERE/'original_runtime'/name for name in original['files']]
    meta=json.loads((HERE/'REFERENCE_INPUTS.json').read_text())
    for entry in meta.values():
        for item in entry['provenance'].values():
            path=(HERE/item['file']).resolve()
            if not path.is_relative_to(HERE) or sha(path)!=item['sha256']:
                raise RuntimeError('Reference provenance source mismatch')
            paths.append(path)
    return {str(path.relative_to(HERE)):sha(path) for path in sorted(set(paths))}


def load_explicit_control(path,key,expected_sha):
    path=Path(path).resolve()
    before=path.stat()
    digest=sha(path)
    if expected_sha and digest!=expected_sha: raise ValueError('Control input SHA256 differs from requested binding')
    if path.suffix=='.npy': control=np.load(path,allow_pickle=False)
    else:
        with np.load(path,allow_pickle=False) as archive:
            if key not in archive.files: raise ValueError('Explicit requested control key missing: '+key)
            control=archive[key].copy()
    after=path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
        raise RuntimeError('Control file changed while being read')
    return control,{'kind':'explicit_control','path':str(path),'sha256':digest,'key':key,'bytes':after.st_size}


def load_archived_control(case):
    """Read only two ZIP members; stream hash the immutable archive, not theta."""
    metadata=json.loads((HERE/'REFERENCE_INPUTS.json').read_text())[case]
    path=Path(ARCHIVES[case])
    if str(path)!=metadata['archive_path']: raise RuntimeError('Fixed reference archive mapping mismatch')
    before=path.stat(); started=time.perf_counter()
    digest=sha(path)
    members={}; arrays=[]
    with zipfile.ZipFile(path) as archive:
        for key in ('u1','u2'):
            name=key+'.npy'; info=archive.getinfo(name)
            # Bound the member size before reading; no theta/adjoint is read.
            if info.file_size>1024*1024: raise RuntimeError('Unexpectedly large control member')
            payload=archive.read(name)  # ZIP CRC is checked by zipfile.
            a=np.load(io.BytesIO(payload),allow_pickle=False)
            if a.shape!=(STEPS,) or a.dtype not in (np.float32,np.float64) or not np.isfinite(a).all():
                raise ValueError('Invalid archived original control member '+name)
            arrays.append(a.astype(np.float64,copy=False))
            members[name]={'crc32':info.CRC,'bytes':info.file_size,'compressed_bytes':info.compress_size,
                           'payload_sha256':hashlib.sha256(payload).hexdigest(),'original_dtype':str(a.dtype),
                           'cast_to_original_State_float64':True}
    after=path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
        raise RuntimeError('Reference archive changed while being read')
    return np.column_stack(arrays),{'kind':'fixed_archived_sobolev_control','case':case,'archive':str(path),
         'archive_sha256':digest,'archive_bytes':after.st_size,'archive_mtime_ns':after.st_mtime_ns,
         'archive_inode':after.st_ino,'members':members,'old_provenance':metadata,
         'extraction_and_hash_seconds':time.perf_counter()-started,
         'theta_or_adjoint_members_read':False,'old_optimizer_rerun':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=('C1','C2'),required=True)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--control-path')
    inputs.add_argument('--archived-sobolev',choices=('C1','C2'))
    parser.add_argument('--control-key',default='control')
    parser.add_argument('--control-sha256')
    parser.add_argument('--out',required=True)
    parser.add_argument('--budget-seconds',type=float,default=80000)
    parser.add_argument('--save-all-theta',action='store_true')
    args=parser.parse_args()
    out=Path(args.out).resolve()
    if out.exists() and any(out.iterdir()): parser.error('Output must be absent or empty; old records are never overwritten')
    out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    metadata={'schema':'strict_cartesian_fullcurve_v1','status':'STARTED','case':args.case,
              'fixed_parameters':{'N':N,'h':H,'T':T,'steps':STEPS,'samples':STEPS+1,'norm_eps':None,
                'initial_scalar':'tanh((Yc-0.5)/0.01)','fit_window':[0,T],'projection_true_tolerance':1e-12,
                'CN_true_tolerance':1e-12,'norm_true_tolerance':NORM_TOL,'original_norm_tolerance':1e-6},
              'projection_solver_change':'uniform DCT same discrete Neumann operator, mean removal and gauge; original CG failures retained',
              'norm_solver_change':'DCT same Neumann potential and original central/one-sided gradient norm',
              'old_snapshot_equivalence_claimed':False,'numerical_stationarity_claimed':False,
              'A100_required':True,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
              'failures':[],'rate_full_window':None}
    norms=[]; times=[]; masses=[]; energies=[]; mins=[]; maxs=[]
    counters={'projection':0,'transport':0,'norm':0}
    failures={'projection':0,'transport':0,'norm':0}
    maxima={'projection':0.0,'transport':0.0,'norm':0.0}
    strict=None; alltheta=None; expected_sources=None
    def check_limit():
        if time.perf_counter()-started>args.budget_seconds: raise TimeoutError('Evaluation wall budget reached')
    def signal_stop(signum,frame): raise InterruptedError('Received signal '+str(signum))
    signal.signal(signal.SIGTERM,signal_stop); signal.signal(signal.SIGINT,signal_stop)
    def log(kind,row):
        counters[kind]+=1
        if row['status']!='PASS': failures[kind]+=1
        residual=row.get('relative_true_residual',float('nan'))
        maxima[kind]=max(maxima[kind],residual) if math.isfinite(residual) else float('inf')
        append_json(out/(kind+'_diagnostics.jsonl'),row)
    def save_curve():
        save_npz(out/'curve.npz',t=np.asarray(times),mix_norm=np.asarray(norms),mass=np.asarray(masses),
                 energy=np.asarray(energies),theta_min=np.asarray(mins),theta_max=np.asarray(maxs))
    try:
        if not math.isfinite(args.budget_seconds) or args.budget_seconds<=0: raise ValueError('Invalid wall budget')
        expected_sources=source_closure(); metadata['source_closure']=expected_sources
        if args.archived_sobolev:
            if args.archived_sobolev!=args.case: raise ValueError('Archived control case mismatch')
            control,provenance=load_archived_control(args.case)
        else: control,provenance=load_explicit_control(args.control_path,args.control_key,args.control_sha256)
        if control.dtype!=np.float64 or control.shape!=(STEPS,2) or not np.isfinite(control).all():
            raise ValueError('Control must be finite float64 shape (1000,2)')
        control=np.ascontiguousarray(control)
        save_npz(out/'bound_control.npz',control=control)
        metadata['control']={**provenance,'array_sha256':hashlib.sha256(control.tobytes()).hexdigest(),
             'bound_control_file_sha256':sha(out/'bound_control.npz'),'l2':float(np.sqrt(.001*np.sum(control**2))),
             'max_abs':float(np.max(np.abs(control))),'interface_radius':10.0,
             'same_control_budget_as_sobolev_claimed':False}
        if not torch.cuda.is_available(): raise RuntimeError('Production evaluation requires CUDA A100')
        device=torch.device('cuda:0'); gpu=torch.cuda.get_device_name(device)
        metadata['hardware']={'gpu':gpu,'torch':torch.__version__,'cuda':torch.version.cuda,
                              'numpy':np.__version__,'scipy':scipy.__version__}
        if 'A100' not in gpu: raise RuntimeError('This production evaluation requires an A100 GPU')
        torch.set_default_dtype(torch.float64)
        strict=StrictCartesianTransport(control,device=device,logger=log,check_limit=check_limit)
        normsolver=FastCartesianNorm(N=N,h=H,residual_tol=NORM_TOL,workers=1)
        metadata['status']='RUNNING'; write_json(out/'summary.json',metadata)
        if args.save_all_theta:
            alltheta=np.lib.format.open_memmap(out/'theta_full.npy',mode='w+',dtype=np.float64,shape=(STEPS+1,N,N))
        theta=strict.theta0
        norm_seconds=0.0
        for k in range(STEPS+1):
            check_limit()
            if k: theta=strict.advance(theta,k-1)
            normstarted=time.perf_counter()
            theta_cpu=theta.detach().cpu().numpy()
            # Preserve original Torch reduction in RHS subtraction.
            rhs_cpu=(theta-torch.mean(theta)).detach().cpu().numpy()
            eta,cpu_norm,cpu_diag=normsolver.solve(theta_cpu,meanfree_rhs=rhs_cpu)
            eta_gpu=torch.from_numpy(eta).to(device=device,dtype=torch.float64)
            eta_gpu=eta_gpu-torch.mean(eta_gpu)  # original final Torch gauge
            value,gpu_diag=original_norm_guard(theta,eta_gpu,H,NORM_TOL)
            eta=eta_gpu.detach().cpu().numpy()  # save the actually guarded potential
            discrepancy=abs(cpu_norm-value)/(abs(value) if value else 1.0)
            if cpu_diag['status']!='PASS' or discrepancy>1e-12 or not np.isfinite(discrepancy): gpu_diag['status']='FAIL'
            gpu_diag.update({'frame':k,'time':float(strict.times[k].item()),'cpu_dct':cpu_diag,
                             'cpu_vs_original_gradient_relative_difference':discrepancy})
            log('norm',gpu_diag)
            if gpu_diag['status']!='PASS':
                save_npz(out/('failed_norm_frame_%05d.npz'%k),theta=theta_cpu,eta=eta,time=np.asarray(float(strict.times[k].item())))
                raise RuntimeError('Original norm true residual or gradient agreement failed at frame '+str(k))
            if value<=0: raise RuntimeError('Nonpositive norm cannot enter an unfiltered full-window logarithmic fit')
            times.append(float(strict.times[k].item())); norms.append(value)
            masses.append(float((torch.sum(theta)*(H**2)).item()))
            energies.append(float((0.5*torch.sum(theta**2)*(H**2)).item()))
            mins.append(float(theta.min().item())); maxs.append(float(theta.max().item()))
            if k in SNAPSHOTS:
                save_npz(out/('frame_%05d.npz'%k),theta=theta_cpu,eta=eta,time=np.asarray(times[-1]),mix_norm=np.asarray(value),mass=np.asarray(masses[-1]),energy=np.asarray(energies[-1]))
            if alltheta is not None: alltheta[k]=theta_cpu
            norm_seconds+=time.perf_counter()-normstarted
            if k%100==0:
                save_curve(); write_json(out/'progress.json',{'completed_macrosteps':strict.completed_steps,'verified_norm_samples':len(norms),'counters':counters,'seconds':time.perf_counter()-started})
                print(json.dumps({'frame':k,'samples':STEPS+1,'norm':value,'seconds':time.perf_counter()-started}),flush=True)
        if len(norms)!=STEPS+1 or strict.completed_steps!=STEPS or counters['projection']!=STEPS or counters['norm']!=STEPS+1 or any(failures.values()):
            raise RuntimeError('Full curve/counter qualification failed')
        if not np.array_equal(np.asarray(times),strict.times.cpu().numpy()): raise RuntimeError('Time-grid mismatch')
        tt=np.asarray(times); yy=np.log(np.asarray(norms)); tc=tt-tt.mean()
        slope=float(np.dot(tc,yy-yy.mean())/np.dot(tc,tc)); intercept=float(yy.mean()-slope*tt.mean())
        residual=yy-(intercept+slope*tt); total=float(np.sum((yy-yy.mean())**2))
        if not math.isfinite(slope): raise RuntimeError('Nonfinite full OLS rate')
        if source_closure()!=expected_sources: raise RuntimeError('Runtime source closure changed during evaluation')
        metadata.update({'status':'COMPLETE_VERIFIED','rate_full_window':-slope,'full_fit':{'samples':STEPS+1,'window':[0,T],'slope':slope,'intercept':intercept,'r_squared':1-float(np.sum(residual**2))/total if total>0 else None,'discarded_samples':0},
                         'final_forward_seconds':strict.forward_seconds,'norm_and_output_seconds':norm_seconds,
                         'mass_max_absolute_drift':float(np.max(np.abs(np.asarray(masses)-masses[0]))),
                         'energy_max_relative_drift':float(np.max(np.abs(np.asarray(energies)-energies[0]))/abs(energies[0])),
                         'theta_snapshots':list(SNAPSHOTS),'theta_snapshot_definition':'Original Eulerian finite-volume theta; not the separate backward-characteristic display scalar',
                         'full_theta_requested':args.save_all_theta})
    except BaseException as exc:
        metadata['status']='FAILED_OR_INCOMPLETE'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        metadata['rate_full_window']=None
        if strict is not None and strict.failed_state is not None:
            save_npz(out/'failed_transport_state.npz',**{k:v.detach().cpu().numpy() for k,v in strict.failed_state.items()})
    finally:
        save_curve()
        if alltheta is not None: alltheta.flush()
        metadata.update({'completed_macrosteps':strict.completed_steps if strict else 0,'verified_norm_samples':len(norms),
                         'full_theta_verified_frame_count':len(norms) if alltheta is not None else None,
                         'diagnostic_counts':counters,'diagnostic_failure_counts':failures,
                         'maximum_relative_true_residual':maxima,'total_wall_seconds':time.perf_counter()-started})
        metadata['outputs']={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file() and p.name not in ('summary.json','theta_full.npy') and not p.name.endswith('.tmp')}
        write_json(out/'summary.json',metadata)
    print(json.dumps(safe({'status':metadata['status'],'rate':metadata['rate_full_window'],'out':str(out)})),flush=True)
    return 0 if metadata['status']=='COMPLETE_VERIFIED' else 2


if __name__=='__main__': raise SystemExit(main())
