"""Only two full100k-marker base forward trajectories under the original gate.

This establishes actual global stopping/counts and costs, not a gradient pass.
No optimization, adjoint, signed test window or PDE. Root freezes/submits.
"""
from pathlib import Path
import argparse,json,os,sys,time,traceback
import numpy as np
from gpu_probe import sha,write

HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--expected-source-manifest',required=True);ap.add_argument('--budget',type=float,default=20000);a=ap.parse_args()
    if not 0<a.budget<=86400:raise ValueError('24h resource ceiling')
    if not os.environ.get('SLURM_JOB_ID','').isdigit():raise RuntimeError('Numeric Slurm identity required')
    a.out=a.out.resolve()
    if a.out.is_relative_to(HERE):raise ValueError('Output must be outside source')
    mf=HERE/'FULL_BASE_SOURCE_MANIFEST.json'
    if sha(mf)!=a.expected_source_manifest:raise RuntimeError('Trusted source manifest changed')
    pins=json.loads(mf.read_text())
    for p,d in pins['files'].items():
        if sha(HERE/p)!=d:raise RuntimeError('Pinned source/input changed:'+p)
    a.out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    rec=dict(status='STARTING',run_id='c1_dd_fullbase_20261026a',job_id=os.environ['SLURM_JOB_ID'],source_manifest_sha256=a.expected_source_manifest,
        midpoint_tol=2e-16,max_newton_checks=30,original_global_stopping=True,optimization_executed=False,PDE_executed=False,gradient_executed=False,
        full_gradient_accuracy_claimed=False,points={})
    def save():rec['seconds']=time.monotonic()-start;write(a.out/'summary.json',rec)
    try:
        save();os.environ['TRITON_CACHE_DIR']=str(a.out/'triton_cache')
        sys.path.insert(0,str(HERE/'frozen_stage'))
        from common import selfcheck,arrsha
        binding,protocol,rec['source_check']=selfcheck()
        frozen=HERE/'frozen_stage'/binding['cases']['C1']['frozen_root'];sys.path.insert(0,str(frozen/'runtime'))
        import torch,triton
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():raise RuntimeError('A100 required')
        torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
        from dd_model import DDModel
        rec['environment']=dict(python=sys.version,torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,GPU=torch.cuda.get_device_name())
        model=DDModel(dict(polar=False,modes=2,T=1.,steps=1000,markers=100000,initial='constant'),device='cuda',checkpoint=64,epsilon=1e-8,midpoint_tol=2e-16,control_matrix=[[1e-5,0.],[0.,1e-5]],deadline=start+a.budget,radius=10.)
        fp=json.loads((HERE/'full_inputs/manifest.json').read_text())
        with np.load(HERE/'full_inputs/actual_x0.npz',allow_pickle=False) as z:x0=z['actual_x0']
        if arrsha(model.x0.cpu().numpy())!=arrsha(x0):raise RuntimeError('Actual initial-state binary identity failed')
        rec['actual_x0_values_sha256']=arrsha(x0);np.savez(a.out/'actual_x0.npz',actual_x0=x0)
        for point in ['initial','final']:
            item=dict(status='RUNNING');rec['points'][point]=item;save();tick=time.monotonic()
            with np.load(HERE/'frozen_stage'/binding['cases']['C1']['points'][point]['file'],allow_pickle=False) as z:control=z['control']
            u=torch.from_numpy(control).cuda();arrays=dict(control=control)
            model.reset_observations()
            try:
                model.check_limit();torch.cuda.synchronize();value=model.objective(u,gradient=False);torch.cuda.synchronize()
                if not bool(torch.isfinite(value)):raise RuntimeError('Nonfinite objective value')
                arrays.update(J=value.cpu().numpy(),endpoint_high=model.state[:2].cpu().numpy(),endpoint_low=model.state[2:].cpu().numpy(),
                    selected_trajectory_high=model._trajectory[:,:,model.selection].cpu().numpy(),selected_trajectory_low=model._trajectory_low[:,:,model.selection].cpu().numpy(),
                    selected_marker_indices=model.selected_indices,selected_midpoints_high_low=model.selected_midpoints.cpu().numpy(),selected_signed_residuals=model.selected_residuals.cpu().numpy(),
                    rounded_endpoint_length_difference=model.rounded_endpoint_length_difference.cpu().numpy())
                item.update(status='EVALUATED',J=float(value),completed_steps=model.forward_count)
            except BaseException as exc:
                item.update(status='FAILED_RETAINED',error=repr(exc),traceback=traceback.format_exc(),completed_steps=model.forward_count)
                if model._trajectory is not None:
                    q=model.forward_count
                    arrays.update(completed_trajectory_high=model._trajectory[:q+1,:,model.selection].cpu().numpy(),
                        completed_trajectory_low=model._trajectory_low[:q+1,:,model.selection].cpu().numpy(),
                        completed_midpoints_high_low=model.selected_midpoints[:q].cpu().numpy(),
                        completed_signed_residuals=model.selected_residuals[:q].cpu().numpy(),selected_marker_indices=model.selected_indices)
            finally:
                arrays.update(newton_checks=model.newton_checks,forward_diagnostics=model.forward_rows.cpu().numpy())
                path=a.out/(point+'.npz');np.savez(path,**arrays);item.update(seconds=time.monotonic()-tick,artifact=path.name,sha256=sha(path));save()
        rec['source_after_matches']=all(sha(HERE/p)==d for p,d in pins['files'].items())
        rec['peak_memory_bytes']=torch.cuda.max_memory_allocated()
        rec['status']='COMPLETE_TWO_GLOBAL_BASES' if all(x['status']=='EVALUATED' for x in rec['points'].values()) and rec['source_after_matches'] else 'BASES_PARTIAL_OR_FAILED'
    except BaseException as exc:rec.update(status='ENTRY_FAILED_RETAINED',error=repr(exc),traceback=traceback.format_exc())
    finally:save()
    return 0 if rec['status']=='COMPLETE_TWO_GLOBAL_BASES' else 2
if __name__=='__main__':raise SystemExit(main())
