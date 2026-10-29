"""Read-only complete two-run material audit; resolution sensitivity, no pass claim."""
from pathlib import Path
import argparse,json,math
import numpy as np
from run_material import HERE,sha,arrsha,check_sources
def chord_length(hi,lo,epsilon):
    n=hi.shape[1];d=np.empty((2,n-1),dtype=np.float64)
    for j in range(2):d[j]=np.fromiter((math.fsum((hi[j,i+1],-hi[j,i],lo[j,i+1],-lo[j,i])) for i in range(n-1)),dtype=np.float64,count=n-1)
    return float(np.sum(np.sqrt(np.sum(d*d,axis=0)+(epsilon/(n-1))**2)))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result-dir',type=Path,required=True);p.add_argument('--expected-job',required=True);p.add_argument('--expected-source-manifest',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.result_dir.resolve()) or a.out.resolve().is_relative_to(HERE):raise ValueError('Fresh external audit output required')
    checks=[];variants={};failure=None
    def ck(name,test):checks.append(dict(name=name,passed=bool(test)));return bool(test)
    try:
        _,b,u=check_sources(a.expected_source_manifest);suite=json.loads((a.result_dir/'suite_summary.json').read_text())
        ck('suite job/source',suite['job_id']==a.expected_job and a.expected_job.isdigit() and suite['source_manifest_sha256']==a.expected_source_manifest)
        ck('exact two-run plan',[(r['markers'],r['repeat']) for r in suite['variants']]==[(400000,1),(400000,2)])
        ck('complete suite status/returncodes',suite['status']=='TWO_VARIANTS_COMPLETED_NOT_CERTIFIED' and all(v.get('status')=='PROCESS_COMPLETED' and v.get('returncode')==0 for v in suite['variants']))
        baseline_summary=json.loads((HERE/'inputs/dd_100k_r1_summary.json').read_text());bp=baseline_summary['points']['final']
        ck('reused baseline summary binding',sha(HERE/'inputs/dd_100k_r1_summary.json')==b['dd_baseline_summary_sha256'] and baseline_summary['job_id']==b['DD_baseline_job']=='1851082' and baseline_summary['source_manifest_sha256']==b['DD_baseline_source_manifest_sha256'])
        ck('reused baseline completed/global solver',baseline_summary['status']=='COMPLETE_TWO_GLOBAL_BASES' and baseline_summary['source_after_matches'] is True and baseline_summary['original_global_stopping'] is True and baseline_summary['midpoint_tol']==2e-16 and baseline_summary['max_newton_checks']==30 and bp['status']=='EVALUATED' and bp['completed_steps']==1000)
        ck('reused baseline actual artifact SHA',sha(HERE/'inputs/dd_100k_r1_baseline.npz')==b['dd_baseline_archive_sha256']==bp['sha256'])
        with np.load(HERE/'inputs/dd_100k_r1_baseline.npz',allow_pickle=False) as z:
            ck('DD baseline control',arrsha(z['control'])==arrsha(u))
            if not ck('DD baseline endpoint layout/finite',all(z[k].shape==(2,100000) and z[k].dtype==np.float64 and np.isfinite(z[k]).all() for k in ['endpoint_high','endpoint_low'])):raise ValueError('Malformed reused DD baseline endpoint')
            base=chord_length(z['endpoint_high'],z['endpoint_low'],1e-8)
        for repeat in [1,2]:
            r=a.result_dir/('C1_N400000_repeat%d'%repeat);s=json.loads((r/'summary.json').read_text());m=1000*repeat;n=400000;dt=1./m
            ck(str(repeat)+' source/job',s['job_id']==a.expected_job and s['source_manifest_sha256']==a.expected_source_manifest and s['source_after_matches'] is True)
            ck(str(repeat)+' complete status',s['status']=='COMPLETED_FIXED_REFINEMENT' and s['completed_steps']==m and s['completed_samples']==m+1)
            ck(str(repeat)+' exact settings',s['markers']==n and s['repeat']==repeat and s['steps']==m and s['dt']==dt and s['T']==1 and s['epsilon']==1e-8 and s['epsilon_per_chord']==1e-8/(n-1) and s['midpoint_tol']==2e-16 and s['max_newton_checks']==30 and s['Q']==b['fixed']['Q'])
            ck(str(repeat)+' scope',s['optimization_executed'] is False and s['PDE_executed'] is False and s['adjoint_executed'] is False and s['no_redistribution'] is True and s['no_clipping'] is True)
            files={p.name:sha(p) for p in r.iterdir() if p.suffix in ['.npz','.npy']};ck(str(repeat)+' output inventory',files==s['output_files'])
            effective=np.load(r/'effective_control.npy',allow_pickle=False);expected=np.repeat(u,repeat,axis=0)
            ck(str(repeat)+' original repeated control',effective.dtype==np.float64 and arrsha(effective)==arrsha(expected)==s['expanded_control_values_sha256'])
            Q=np.array(b['fixed']['Q']);penalty=.5*dt*np.sum(effective*(effective@Q));oldpen=.5*.001*np.sum(u*(u@Q));floor=64*np.finfo(float).eps*max(1.,abs(penalty))
            ck(str(repeat)+' fullQ repeat invariance',abs(penalty-oldpen)<=floor and abs(s['control_penalty']-penalty)<=floor)
            with np.load(r/'length_series.npz',allow_pickle=False) as z:series={k:z[k].copy() for k in z.files}
            series_ok=ck(str(repeat)+' whole-time layout',all(v.shape==(m+1,) and np.isfinite(v).all() for v in series.values()) and np.array_equal(series['index'],np.arange(m+1)) and np.array_equal(series['time'],np.arange(m+1)*dt))
            if not series_ok:continue
            ck(str(repeat)+' finite nonnegative physical time',np.isfinite(series['time']).all() and np.all((series['time']>=0)&(series['time']<=1)) and np.all(np.diff(series['time'])>0) and series['time'][0]==0 and series['time'][-1]==1)
            ck(str(repeat)+' control interval mapping',np.array_equal(series['original_control_index'],np.r_[-1,np.arange(m)//repeat]))
            ck(str(repeat)+' original residual and iteration gates',np.all(series['residual_absolute'][1:]<=series['residual_bound'][1:]) and np.all(series['residual_bound'][1:]>0) and np.all((series['newton_checks'][1:]>=1)&(series['newton_checks'][1:]<=30)))
            ck(str(repeat)+' finite nonnegative residuals/bounds',np.isfinite(series['residual_absolute']).all() and np.isfinite(series['residual_bound']).all() and np.all(series['residual_absolute']>=0) and np.all(series['residual_bound']>=0) and series['residual_absolute'][0]==series['residual_bound'][0]==0)
            ck(str(repeat)+' integer counts/startup and nonnegative diagnostics',series['newton_checks'].dtype.kind in 'iu' and series['newton_checks'][0]==0 and np.all(series['domain_excess']>=0) and np.all(series['minimum_chord']>=0) and np.all(series['maximum_chord']>=series['minimum_chord']) and np.all(series['minimum_evaluated_abs_det']>=0))
            ck(str(repeat)+' finite length/containment',np.all(series['regularized_length']>0) and np.max(series['domain_excess'])<=1e-12)
            ck(str(repeat)+' six shared times',[q['index'] for q in s['snapshots']]==list(range(0,m+1,m//5)))
            for item in s['snapshots']:
                path=r/item['file'];ck(str(repeat)+' snapshot hash '+str(item['index']),sha(path)==item['sha256'])
                with np.load(path,allow_pickle=False) as z:hi=z['coordinates_high'];lo=z['coordinates_low'];index=int(z['index']);time=float(z['time'])
                if not ck(str(repeat)+' snapshot layout '+str(index),hi.shape==(2,n) and lo.shape==hi.shape and hi.dtype==lo.dtype==np.float64 and np.isfinite(hi).all() and np.isfinite(lo).all()):continue
                ck(str(repeat)+' snapshot metadata '+str(index),index==item['index'] and time==index*dt and arrsha(hi)==item['high_values_sha256'] and arrsha(lo)==item['low_values_sha256'])
                if index==0:ck(str(repeat)+' actual grid identity',arrsha(hi)==b['expected400k_initial_values_sha256']==s['actual_initial_values_sha256'] and np.all(lo==0))
                length=chord_length(hi,lo,1e-8);plain=chord_length(hi,lo,0.)
                sfloor=64*np.finfo(float).eps*max(1.,length)
                ck(str(repeat)+' independent snapshot length '+str(index),abs(length-series['regularized_length'][index])<=sfloor and abs(plain-series['ordinary_length'][index])<=sfloor)
            terminal=float(series['regularized_length'][-1]);ck(str(repeat)+' terminal/J',terminal==s['final_regularized_length'] and abs(s['objective']-(-terminal+penalty))<=64*np.finfo(float).eps*max(1.,abs(s['objective'])))
            variants[str(repeat)]=dict(terminal_length=terminal,series=series['regularized_length'].tolist(),maximum_domain_excess=float(np.max(series['domain_excess'])),seconds=s['seconds'])
        comparison=dict(DD100k_r1_terminal_reused=base,DD400k_r1=variants['1']['terminal_length'],DD400k_r2=variants['2']['terminal_length'],
            spatial_relative_change=(variants['1']['terminal_length']-base)/base,
            fine_grid_time_relative_change=(variants['2']['terminal_length']-variants['1']['terminal_length'])/variants['1']['terminal_length'],
            joint_relative_change=(variants['2']['terminal_length']-base)/base,
            common_time_fine_grid_max_absolute_change=float(np.max(abs(np.array(variants['2']['series'])[::2]-np.array(variants['1']['series'])))),
            three_level_comparison_scope='Common terminal only; no returned DD100k full-time length series',historical_FP64_layers_promoted_to_DD=False)
    except Exception as exc:failure=repr(exc);comparison=None;ck('complete parsing/reconstruction',False)
    valid=all(x['passed'] for x in checks)
    result=dict(status='INTEGRITY_AND_SOLVE_GATES_PASS' if valid else 'NOT_PASSED',checks=checks,comparison_validated=valid,comparison=comparison if valid else None,unvalidated_observations=None if valid else comparison,fatal_error=failure,
        resolution_converged_claimed=False,optimization_executed=False,scope='Two declared DD refinements and one reused DD terminal baseline; sensitivity only')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['status']);return 0 if all(x['passed'] for x in checks) else 2
if __name__=='__main__':raise SystemExit(main())
