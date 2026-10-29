"""Read-only returned-run audit against an explicit frozen stage; never solves a PDE.

Every logged macro norm/CN guard is checked. Saved eta/theta at six common times
are independently observed with CPU COO and literal polar stencil operations.
This does not claim an offline independent norm recalculation of all5001 fields.
"""
from pathlib import Path
import argparse,hashlib,json,math,traceback
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rawsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if isinstance(v,np.generic):return safe(v.item())
    if isinstance(v,float) and not math.isfinite(v):return {'nonfinite':repr(v)}
    return v
def read_jsonl(p):
    if not p.is_file():return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
def close(a,b,atol=1e-12,rtol=1e-10):return math.isfinite(float(a)) and abs(float(a)-float(b))<=atol+rtol*abs(float(b))
def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def weighted_norm(a,area):return float(np.sqrt(np.sum(area*a*a)))
def coo_apply(indices,values,x,size):
    # Independently accumulate the exported COO entries by destination row.
    # This uses no Torch, SciPy sparse matvec, production operator or norm solver.
    return np.bincount(indices[0],weights=values*x[indices[1]],minlength=size)
def literal_apply(eta,rc,rf,dr,dphi,eps=1e-8):
    # Independent direct neighbor differences using saved original cell geometry.
    y=eps*eta.copy()
    alpha=(rf[1:-1]/rc[:-1])/(dr*dr)
    beta=(rf[1:-1]/rc[1:])/(dr*dr)
    y[:-1]+=alpha[:,None]*(eta[:-1]-eta[1:])
    y[1:]+=beta[:,None]*(eta[1:]-eta[:-1])
    y+=((1./rc**2)/(dphi*dphi))[:,None]*(2*eta-np.roll(eta,1,axis=1)-np.roll(eta,-1,axis=1))
    return y

def verify(args):
    root=args.snapshot.resolve();run=args.run.resolve();checks=[];snapshots=[]
    report={'status':'AUDIT_RUNNING','run':str(run),'frozen_snapshot':str(root),'expected_job':str(args.expected_job),
      'case':args.case,'grid':args.grid,'time_factor':args.time_factor,'checks':checks,'snapshots':snapshots,
      'scope':'All reported scalar guards and full-window fit; independent saved-field observation at up to six common times only.',
      'PDE_solves':0,'norm_solves':0,'all5001_fields_independently_recalculated':False}
    def check(name,passed,detail=None):
        item={'check':name,'passed':bool(passed)}
        if detail is not None:item['detail']=detail
        checks.append(item)
        if not passed:raise AssertionError(name)
    try:
        mf=json.loads((root/'SOURCE_MANIFEST.json').read_text());mapping=mf['files']
        for name,item in mapping.items():
            p=(root/name).resolve();expected=item if isinstance(item,str) else item['sha256']
            check('frozen file '+name,p.is_relative_to(root) and p.is_file() and sha(p)==expected)
        report['source_manifest_sha256']=sha(root/'SOURCE_MANIFEST.json')
        pins=json.loads((root/'INPUTS.json').read_text())[args.case]
        check('pinned input SHA',sha(root/pins['control_file'])==pins['control_file_sha256'])
        control=np.load(root/pins['control_file'],allow_pickle=False)
        check('pinned control array',control.shape==(5000,2) and control.dtype==np.float64 and rawsha(control)==pins['control_values_sha256'])
        s=json.loads((run/'summary.json').read_text());complete=s.get('status')=='COMPLETE_VERIFIED'
        from return_inventory import verify as verify_inventory
        report['returned_files_verified']=verify_inventory(run,args.expected_job,sha(root/'run_compatible_rate.py'))
        report['returned_status']=s.get('status');report['scientifically_complete']=complete
        check('Slurm job binding',str(s.get('slurm_job_id'))==str(args.expected_job))
        check('driver source binding',s.get('wrapper_sha256')==sha(root/'run_compatible_rate.py'))
        check('FastPolarNorm source binding',s.get('fast_norm_sha256')==sha(root/'fast_polar_norm.py'))
        check('flux adapter source pin',s.get('flux_adapter_sha256')==sha(root/'compatible_polar_flux.py') and s.get('flux_quadrature_order')==32)
        check('candidate and transform receipt pins',s.get('candidate_manifest_sha256')==sha(root/'SOURCE_MANIFEST.json') and s.get('transform_manifest_sha256')==sha(root/'TRANSFORM_MANIFEST.json'))
        check('compatible spatial policy',s.get('advection_policy')=='Compatible shared-vertex streamfunction fluxes; original central assembly and CN unchanged')
        check('runtime source binding',s.get('evaluation_source_manifest_sha256')==sha(root/'eval_runtime/SOURCE_MANIFEST.json'))
        check('returned runtime receipt matches stage',sha(run/'evaluation_source_manifest.json')==sha(root/'eval_runtime/SOURCE_MANIFEST.json'))
        check('original runtime receipt',s.get('original_source_manifest_sha256')==sha(root/'eval_runtime/original_source_manifest.json'))
        check('control file and values bound',s.get('control_values_sha256')==pins['control_values_sha256'] and s.get('control_file_sha256')==pins['control_file_sha256'])
        d=s['dimensions'];f=s['refinement'];n=args.grid;tf=args.time_factor
        check('original dimensions',all(d.get(k)==v for k,v in dict(Nr=n,Nphi=n,R=.5,T=5.,steps=5000,dt=.001,dtype='float64').items()))
        check('time factor and macro sampling',f.get('time_factor')==tf and f.get('original_macro_steps')==5000 and f.get('actual_cn_steps')==5000*tf and f.get('same_control_each_half_step') is True and f.get('macro_sampling_unchanged') is True)
        check('CN cap/tolerance unchanged',s['transport']['tolerance']==1e-10 and s['transport']['maxiter']==300)
        check('norm epsilon/tolerance unchanged',s['norm']['eps']==1e-8 and s['norm']['residual_tolerance']==1e-8)
        check('no optimization gradient or adjoint',all(s.get(k)==0 for k in ('new_optimizer_calls','new_gradient_calls','new_adjoint_calls')))
        g=arrays(run/'grid_and_controls.npz');area=g['Area'];rc=g['R'][:,0];rf=g['r_faces'];dr=float(g['dr']);dp=float(g['dphi']);times=g['time']
        check('saved exact control',np.array_equal(g['control'],control) and rawsha(g['control'])==pins['control_values_sha256'])
        check('saved macro times',times.shape==(5001,) and times[0]==0. and times[-1]==5. and np.all(np.diff(times)>0) and np.allclose(times,np.linspace(0,5,5001),atol=2e-15,rtol=0))
        check('original grid geometry',g['R'].shape==(n,n) and g['Phi'].shape==(n,n) and area.shape==(n,n) and rf.shape==(n+1,) and close(dr,.5/n,atol=0,rtol=0) and close(dp,2*np.pi/n,atol=0,rtol=0))
        phi_faces=np.linspace(0,2*np.pi,n+1);phi=(phi_faces[:-1]+phi_faces[1:])/2
        check('cell centres and area',np.allclose(rf,np.linspace(0,.5,n+1),atol=3e-16,rtol=0) and np.allclose(rc,(rf[:-1]+rf[1:])/2,atol=0,rtol=0) and np.allclose(g['R'],rc[:,None],atol=0,rtol=0) and np.allclose(g['Phi'],phi[None,:],atol=2e-15,rtol=0) and np.array_equal(area,g['R']*dr*dp))
        # CPU matrix assembly from exported COO only: no imported production solver.
        mat=arrays(run/'actual_norm_operator.npz')
        check('saved norm operator shape',tuple(mat['shape'])==(n*n,n*n) and mat['indices'].shape[0]==2 and np.isfinite(mat['values']).all() and np.issubdtype(mat['indices'].dtype,np.integer) and np.all(mat['indices']>=0) and np.all(mat['indices']<n*n))
        for name in ('A1','A2'):
            a=arrays(run/f'actual_{name}.npz');check(name+' saved original equation matrix',tuple(a['shape'])==(n*n,n*n) and a['indices'].shape[0]==2 and np.isfinite(a['values']).all())
        from verify_flux import verify_saved_fluxes
        flux_result=verify_saved_fluxes(run,g)
        report['flux_independent_review']=flux_result
        check('independent saved flux algebra and continuous potentials',flux_result['passed'])
        norms=read_jsonl(run/'norm_solves.jsonl');cn=read_jsonl(run/'transport_solves.jsonl')
        check('norm row prefix',all(r['frame']==i and close(r['time'],times[i],atol=1e-15,rtol=0) for i,r in enumerate(norms)))
        check('norm row count',s.get('norm_frames_recorded')==len(norms) and s.get('norm_calls_attempted')==len(norms))
        check('no continuation after norm failure',all(r.get('passed') for r in norms[:-1]))
        for i,r in enumerate(norms):
            if not r.get('passed'):continue
            fast=r['fast_solver'];ext=r['original_gpu']
            check(f'norm guard {i}',fast.get('passed') is True and ext.get('passed') is True and fast['residual_tolerance']==1e-8 and ext['residual_tolerance']==1e-8 and fast['eps']==1e-8 and fast['grid']==[n,n] and fast['mean_free_zero_mode'] is True and fast['angular_symbol']=='4 sin(pi*k/Nphi)^2/dphi^2' and 0<=ext['true_relative_weighted']<=1e-8 and 0<=fast['weighted_true_relative_sparse']<=1e-8 and 0<=fast['weighted_true_relative_literal']<=1e-8 and math.isfinite(r['mix_norm']) and r['mix_norm']>0)
        completed_cn=0
        check('no continuation after CN failure',all(r.get('completed') for r in cn[:-1]))
        for i,r in enumerate(cn):
            check(f'CN index/time {i}',r['step']==i//tf and r['substep']==i%tf and r['time_factor']==tf and close(r['time_start'],times[i//tf]+(i%tf)*.001/tf,atol=1e-15,rtol=0))
            if not r.get('completed'):continue
            info=r['diagnostics'];completed_cn+=1
            check(f'CN true guard/cap {i}',info.get('completed') is True and info['status']=='SOLVED_TRUE_RESIDUAL' and info['requested_tolerance']==1e-10 and info['requested_cap']==300 and info['actual_iterations_started']<=300 and info['actual_iterations_completed']<=info['actual_iterations_started'] and (info['rhs_is_exactly_zero'] and info['residual_is_exactly_zero'] or info['actual_relative_residual'] is not None and 0<=info['actual_relative_residual']<=1e-10) and info['actual_absolute_residual'] is not None and math.isfinite(info['actual_absolute_residual']) and info['actual_absolute_residual']>=0)
        for i,r in enumerate(cn):
            if not r.get('completed'):continue
            check(f'CN mass/constant observations {i}',r.get('mass_balance_passed') is True and
                all(math.isfinite(r[k]) for k in ('mass_before','mass_after','mass_change','mass_balance_arithmetic_and_solve_bound','constant_CN_equation_residual_l2','constant_operator_max_abs')) and
                close(r['mass_after']-r['mass_before'],r['mass_change'],atol=0,rtol=0) and
                abs(r['mass_change'])<=r['mass_balance_arithmetic_and_solve_bound'] and
                r['constant_CN_equation_residual_l2']>=0 and r['constant_operator_max_abs']>=0)
            if i+1<len(norms):
                check(f'CN mass matches adjacent macro states {i}',close(r['mass_before'],norms[i]['scalar_mass']) and close(r['mass_after'],norms[i+1]['scalar_mass']))
        check('CN attempt and complete counts',s.get('cn_calls_attempted')==len(cn) and s.get('cn_calls_completed')==completed_cn)
        check('actual partial-state time/count',s.get('last_state_completed_substeps')==completed_cn and close(s.get('last_state_time'),completed_cn*.001/tf,atol=2e-15,rtol=0))
        if not complete:
            check('partial or failed return has no fit',not s.get('verified',False) and 'rate_full_primary' not in s and not (run/'complete_history.npz').exists())
            check('failure reason preserved','exception' in s)
            if (run/'last_transport_state.npz').is_file():
                state=arrays(run/'last_transport_state.npz')
                check('last saved state true time',int(state['completed_substeps'])==completed_cn and int(state['time_factor'])==tf and close(float(state['time']),s['last_state_time'],atol=0,rtol=0) and int(state['frame'])==completed_cn//tf)
            if cn and cn[-1].get('mass_balance_passed') is False:
                failed=cn[-1];step=failed['step'];sub=failed['substep']
                z=arrays(run/f'cn_failure_{step:05d}_{sub:02d}.npz')
                required={'theta_old','theta_next','actual_cn_rhs','control','factor','attempted_new_time','cn_solve_returned'}
                check('mass observer failure preserves actual CN fields',required.issubset(z) and bool(z['cn_solve_returned']) and
                    np.array_equal(z['control'],control[step]) and float(z['factor'])==.0005 and
                    close(float(z['attempted_new_time']),times[step+1],atol=0,rtol=0) and
                    np.isfinite(z['theta_old']).all() and np.isfinite(z['theta_next']).all())
                a1=arrays(run/'actual_A1.npz');a2=arrays(run/'actual_A2.npz');old=z['theta_old'].ravel();new=z['theta_next'].ravel()
                def failed_adv(v):return control[step,0]*coo_apply(a1['indices'],a1['values'],v,n*n)+control[step,1]*coo_apply(a2['indices'],a2['values'],v,n*n)
                rhs=old-.0005*failed_adv(old);res=rhs-new-.0005*failed_adv(new)
                rel=float(np.linalg.norm(res)/np.linalg.norm(rhs))
                check('mass observer failure retained solved CN equation',np.isfinite(rel) and rel<=1e-10 and
                    np.max(np.abs(rhs-z['actual_cn_rhs'].ravel()))<=1e-12*(1+np.max(np.abs(rhs))))
                report['failed_mass_observer_CN_relative_residual']=rel
        else:
            check('complete5001 macro history',s.get('completed') is True and s.get('verified') is True and len(norms)==5001 and all(r['passed'] for r in norms) and not s.get('norm_failure_frames') and s['norm_calls_returned']==5001 and completed_cn==5000*tf and len(cn)==5000*tf)
        series=arrays(run/('complete_history.npz' if complete else 'curve_partial.npz'))
        check('history exactly reproduces logs',np.array_equal(series['frame'],np.arange(len(norms))) and np.array_equal(series['time'],np.asarray([r['time'] for r in norms])) and np.array_equal(series['passed'],np.asarray([r['passed'] for r in norms])) and np.allclose(series['mix_norm'],[r['mix_norm'] if isinstance(r['mix_norm'],(int,float)) else np.nan for r in norms],atol=0,rtol=0,equal_nan=True))
        if complete:
            t=series['time'];y=np.log(series['mix_norm']);tc=t-t.mean();yc=y-y.mean();slope=float(np.dot(tc,yc)/np.dot(tc,tc));intercept=float(y.mean()-slope*t.mean());r2=float(1-np.dot(y-(intercept+slope*t),y-(intercept+slope*t))/np.dot(yc,yc));fit=s['rate_full_primary']
            check('independent full5001 OLS',fit['points']==5001 and fit['first_frame']==0 and fit['last_frame']==5000 and fit['interval']==[0.,5.] and fit['verified'] is True and close(fit['rate'],-slope) and close(fit['R_squared'],r2) and close(fit['intercept'],intercept))
            report['independent_full_fit']={'rate':-slope,'R_squared':r2,'intercept':intercept,'points':5001}
        for frame in (0,1000,2000,3000,4000,5000):
            path=run/f'snapshot_{frame:05d}.npz'
            if not path.is_file():
                check('snapshot present '+str(frame),not complete and frame>=len(norms));continue
            z=arrays(path);theta=z['theta'];eta=z.get('eta')
            check('snapshot time '+str(frame),int(z['frame'])==frame and close(float(z['time']),times[frame],atol=0,rtol=0))
            if not bool(z['passed']):
                check('failed snapshot not certified '+str(frame),not complete);continue
            check('snapshot finite fields '+str(frame),theta.shape==(n,n) and eta is not None and eta.shape==(n,n) and theta.dtype==np.float64 and eta.dtype==np.float64 and np.isfinite(theta).all() and np.isfinite(eta).all())
            rhs=theta-float(np.sum(theta*area)/np.sum(area));den=weighted_norm(rhs,area)
            rcoo=rhs-coo_apply(mat['indices'],mat['values'],eta.ravel(),n*n).reshape((n,n));rlit=rhs-literal_apply(eta,rc,rf,dr,dp)
            acoo=weighted_norm(rcoo,area);alit=weighted_norm(rlit,area)
            relcoo=acoo/den if den else (0. if acoo==0 else float('inf'))
            rellit=alit/den if den else (0. if alit==0 else float('inf'))
            quadratic=float(np.sum(area*eta*rhs));value=np.sqrt(quadratic) if quadratic>=0 else float('nan')
            item={'frame':frame,'time':float(z['time']),'cpu_coo_relative_residual':relcoo,'literal_relative_residual':rellit,'cpu_coo_absolute_residual':acoo,'literal_absolute_residual':alit,'rhs_weighted_norm':den,'quadratic':quadratic,'independent_norm':float(value),'eta_weighted_mean':float(np.sum(eta*area)/np.sum(area))};snapshots.append(item)
            check('snapshot original weighted residual '+str(frame),0<=relcoo<=1e-8 and 0<=rellit<=1e-8 and quadratic>=0)
            check('snapshot norm equals full curve '+str(frame),close(value,float(z['mix_norm'])) and close(value,norms[frame]['mix_norm']))
            check('snapshot original RHS retained '+str(frame),'original_rhs' in z and np.max(np.abs(rhs-z['original_rhs']))<=1e-12)
            check('snapshot mean-free gauge '+str(frame),abs(item['eta_weighted_mean'])<=1e-12*(1+float(np.max(np.abs(eta)))))
            row=norms[frame]
            check('snapshot scalar observations '+str(frame),close(row['scalar_mass'],np.sum(theta*area)) and close(row['scalar_L2_squared'],np.sum(theta*theta*area)) and row['scalar_min']==float(theta.min()) and row['scalar_max']==float(theta.max()))
            if frame==0:check('analytic resampled initial scalar',np.allclose(theta,np.tanh(g['R']*np.sin(g['Phi'])/.01),atol=2e-13,rtol=0))
        if complete:
            a1=arrays(run/'actual_A1.npz');a2=arrays(run/'actual_A2.npz')
            report['saved_cn_equations']=[]
            for frame in (1000,2000,3000,4000,5000):
                z=arrays(run/f'cn_equation_{frame:05d}.npz');old=z['theta_old'].ravel();new=z['theta_next'].ravel()
                check('saved CN control/time '+str(frame),np.array_equal(z['control'],control[frame-1]) and float(z['factor'])==.0005 and close(float(z['time_start']),times[frame-1],atol=0,rtol=0) and close(float(z['time_end']),times[frame],atol=0,rtol=0))
                def adv(v):return control[frame-1,0]*coo_apply(a1['indices'],a1['values'],v,n*n)+control[frame-1,1]*coo_apply(a2['indices'],a2['values'],v,n*n)
                rhs=old-.0005*adv(old);res=rhs-new-.0005*adv(new)
                relative=float(np.linalg.norm(res)/np.linalg.norm(rhs));snap=arrays(run/f'snapshot_{frame:05d}.npz')
                check('independent saved CN equation '+str(frame),np.isfinite(relative) and relative<=1e-10 and np.array_equal(new.reshape((n,n)),snap['theta']))
                check('saved CN RHS '+str(frame),np.max(np.abs(rhs-z['rhs'].ravel()))<=1e-12*(1+np.max(np.abs(rhs))))
                report['saved_cn_equations'].append(dict(frame=frame,independent_relative_residual=relative))
            base=arrays(root/pins['baseline_curve'])
            check('unchanged baseline curve pin',sha(root/pins['baseline_curve'])==pins['baseline_curve_sha256'] and sha(root/pins['baseline_summary'])==pins['base_summary_sha256'])
            check('same full physical time grid as retained baseline',np.array_equal(base['time'],series['time']))
            report['fixed_control_comparison']=dict(original_terminal_norm=float(base['mix_norm'][-1]),candidate_terminal_norm=float(series['mix_norm'][-1]),
                terminal_relative_change=float((series['mix_norm'][-1]-base['mix_norm'][-1])/base['mix_norm'][-1]),
                maximum_curve_relative_change=float(np.max(np.abs(series['mix_norm']-base['mix_norm'])/base['mix_norm'])),
                scope='Same frozen control; change in face flux only. Not optimizer quality or continuum certification.')
        report['status']='PASS_COMPLETE_RETURN' if complete else 'PASS_FAILURE_EVIDENCE_ONLY'
        report['valid_refinement_result']=complete
    except BaseException as exc:
        report.update(status='FAIL_RETURN_AUDIT',valid_refinement_result=False,error=repr(exc),traceback=traceback.format_exc())
    report['checks_passed']=sum(c['passed'] for c in checks);report['checks_total']=len(checks)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(safe(report),indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'checks_passed':report['checks_passed'],'checks_total':len(checks),'valid_refinement_result':report['valid_refinement_result']}))
    return 0 if report['status']=='PASS_COMPLETE_RETURN' else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--expected-job',required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--case',choices=['interface_D1','interface_D2','sobolev_D1','sobolev_D2'],required=True)
    p.add_argument('--grid',type=int,choices=[500],required=True);p.add_argument('--time-factor',type=int,choices=[1],required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    from return_inventory import validate_output
    try:args.out=validate_output(args.snapshot,args.run,args.out)
    except ValueError as exc:p.error(str(exc))
    return verify(args)

if __name__=='__main__':raise SystemExit(main())
