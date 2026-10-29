"""Read-only full100k-base integrity/diagnostics; no gradient-pass verdict."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import mpmath as mp
from check_probe import independent_residual_check,exact
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--result-dir',type=Path,required=True);ap.add_argument('--expected-job',required=True);ap.add_argument('--expected-source-manifest',required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.result_dir.resolve()):raise ValueError('Fresh independent output required')
    mp.mp.dps=90;s=json.loads((a.result_dir/'summary.json').read_text());mf=HERE/'FULL_BASE_SOURCE_MANIFEST.json';pins=json.loads(mf.read_text());checks=[];points={}
    def ck(n,v):checks.append(dict(name=n,passed=bool(v)))
    ck('external job',s['job_id']==a.expected_job and a.expected_job.isdigit())
    ck('external source manifest',sha(mf)==a.expected_source_manifest==s['source_manifest_sha256'])
    ck('all pinned files',all(sha(HERE/k)==d for k,d in pins['files'].items()))
    ck('runtime source unchanged',s.get('source_after_matches') is True)
    ck('exact points',set(s['points'])=={'initial','final'})
    ck('scope and gate',s['gradient_executed'] is False and s['optimization_executed'] is False and s['PDE_executed'] is False and s['original_global_stopping'] is True and s['midpoint_tol']==2e-16 and s['max_newton_checks']==30)
    fp=json.loads((HERE/'full_inputs/manifest.json').read_text());refs=json.loads((HERE/'probe_inputs/manifest.json').read_text())['rows'];selected=np.array(fp['selected_marker_indices'],dtype=np.int64)
    with np.load(HERE/'full_inputs/actual_x0.npz',allow_pickle=False) as z:x0=z['actual_x0']
    for point in ['initial','final']:
        item=s['points'].get(point,{});path=a.result_dir/item.get('artifact','missing');ck(point+' hash',path.exists() and sha(path)==item.get('sha256'))
        if not path.exists():continue
        with np.load(path,allow_pickle=False) as z:
            ck(point+' completed',item['status']=='EVALUATED' and item['completed_steps']==1000)
            if item['status']!='EVALUATED':points[point]={'status':item['status']};continue
            with np.load(HERE/'frozen_stage/inputs/C1'/(point+'.npz'),allow_pickle=False) as b:ck(point+' original control bits',np.array_equal(z['control'].view(np.uint64),b['control'].view(np.uint64)))
            f=z['forward_diagnostics'];c=z['newton_checks'];hi=z['selected_trajectory_high'];lo=z['selected_trajectory_low'];mid=z['selected_midpoints_high_low'];rs=z['selected_signed_residuals']
            ck(point+' arrays',hi.shape==(1001,2,len(selected)) and lo.shape==hi.shape and mid.shape==(1000,4,len(selected)) and rs.shape==(1000,2,len(selected)) and f.shape==(1000,5) and c.shape==(1000,) and c.dtype==np.int16 and all(t.dtype==np.float64 and np.isfinite(t).all() for t in [hi,lo,mid,rs]))
            ck(point+' fixed selected indices',np.array_equal(z['selected_marker_indices'],selected))
            ck(point+' initial identity',np.array_equal(hi[0].view(np.uint64),x0[:,selected].view(np.uint64)) and np.all(lo[0]==0))
            ck(point+' endpoint identity',np.array_equal(hi[-1],z['endpoint_high'][:,selected]) and np.array_equal(lo[-1],z['endpoint_low'][:,selected]))
            ck(point+' original global gate',np.all(f[:,0]<=f[:,1]) and np.all(f[:,1]==4e-16) and np.all((c>=1)&(c<=30)))
            ck(point+' selected residual below global max',np.all(np.max(abs(rs),axis=(1,2))<=f[:,0]))
            six=[int(np.where(selected==k)[0][0]) for k in [49998,49999,50000,49945,35910,84535]]
            states=np.concatenate((hi[:,:,six],lo[:,:,six]),axis=1)
            alg=independent_residual_check(states,mid[:,:,six],rs[:,:,six],np.repeat(z['control'][:,None,:],6,axis=1));ck(point+' bounded80 saved-algebra',alg['passed'])
            marker=49998 if point=='initial' else 49945;i=int(np.where(selected==marker)[0][0]);r=next(r for r in refs if r['point']==point and r['sign']=='base')
            err=max(abs(exact(hi[-1,j,i])+exact(lo[-1,j,i])-mp.mpf(r['tight80_endpoint'][j])) for j in range(2))
            points[point]=dict(status=item['status'],seconds=item['seconds'],global_newton_count_histogram={str(k):int(np.count_nonzero(c==k)) for k in np.unique(c)},
                maximum_forward_residual=float(np.max(f[:,0])),maximum_domain_excess=float(np.max(f[:,4])),selected_marker=marker,selected_endpoint_error_vs_tight80=mp.nstr(err,30),
                rounded_endpoint_length_difference=float(z['rounded_endpoint_length_difference']),bounded_saved_algebra=alg,
                full134_walltime_linear_extrapolation_seconds=134*item['seconds'],cost_note='Rough linear base-forward extrapolation; compile/cache/adjoint costs differ')
    out=dict(status='TWO_GLOBAL_BASES_INTEGRITY_PASS' if all(c['passed'] for c in checks) else 'BASE_INTEGRITY_FAIL',checks=checks,points=points,
        full_gradient_accuracy_claimed=False,original_scientific_criteria_changed=False,scope='Two full-curve forward base solves only; endpoint reference error reported without a gradient-pass inference')
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(out['status']);return 0 if all(c['passed'] for c in checks) else 2
if __name__=='__main__':raise SystemExit(main())
