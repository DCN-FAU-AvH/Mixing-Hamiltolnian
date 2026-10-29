"""Array-based audit of N4 fixed-control observations, separate from pass verdict."""
from pathlib import Path
import argparse, importlib.util, json, sys
import numpy as np
from support import sha, arrsha, write_json, difference_metrics, quadratic_windows


def finite_array(z,key,shape,dtype=np.float64):
    value=z.get(key)
    return isinstance(value,np.ndarray) and value.shape==shape and value.dtype==dtype and np.isfinite(value).all()


def complete_solve_quality(flags, pair_count):
    """One base and both signs of every predeclared pair are mandatory."""
    return len(flags)==1+2*pair_count and all(flags)


def reconstruct_tangent(endpoint, tangents, control, directions, Q, dt, epsilon):
    """Independent terminal/penalty arithmetic on saved arrays, no time solve.

    Long-double accumulation is a diagnostic reconstruction, not a changed
    scientific pass threshold. The original tangent tolerance is used below.
    """
    ld=np.longdouble
    edge=np.diff(endpoint.astype(ld),axis=1)
    length=np.sqrt(np.sum(edge*edge,axis=0)+(ld(epsilon)/ld(endpoint.shape[1]-1))**2)
    unit=edge/length
    dlength=np.concatenate((-unit[:,:1],unit[:,:-1]-unit[:,1:],unit[:,-1:]),axis=1)
    terminal_terms=-dlength[None]*tangents.astype(ld)
    penalty_terms=ld(dt)*(control.astype(ld)@Q.astype(ld))[None]*directions.astype(ld)
    # Include cancellation in forming each interior terminal derivative. This
    # bounds arithmetic comparison only; it is not the scientific tangent gate.
    z=tangents.astype(ld)
    formation_absolute=np.sum(abs(unit)[None]*(abs(z[:,:,:-1])+abs(z[:,:,1:])),axis=(1,2))+np.sum(abs(penalty_terms),axis=(1,2))
    return (np.sum(terminal_terms,axis=(1,2)),np.sum(penalty_terms,axis=(1,2)),
            np.sum(abs(terminal_terms),axis=(1,2))+np.sum(abs(penalty_terms),axis=(1,2)),formation_absolute)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--manifest-sha',required=True);p.add_argument('--expected-job',required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    run=a.run.resolve();snapshot=a.snapshot.resolve();out=a.out.resolve()
    if out.exists() or out.is_relative_to(run) or out.is_relative_to(snapshot):raise ValueError('Fresh external audit path required')
    errors=[];checks=0
    def require(test,label):
        nonlocal checks
        checks+=1
        if not bool(test):errors.append(label)
        return bool(test)
    manifest=json.loads((snapshot/'MANIFEST.json').read_text())
    require(sha(snapshot/'MANIFEST.json')==a.manifest_sha,'Expected frozen manifest')
    for name,digest in manifest['files'].items():require(sha(snapshot/name)==digest,'Frozen source/input: '+name)
    binding=json.loads((snapshot/'bindings.json').read_text());protocol=json.loads((snapshot/'protocol.json').read_text())
    rec=json.loads((run/'summary.json').read_text())
    require(str(rec['slurm_job_id'])==a.expected_job,'Expected job')
    require(rec['case']=='N4' and rec['source_job']=='1837158','Fixed historical N4 identity')
    require(rec['bindings_sha256']==sha(snapshot/'bindings.json') and rec['protocol_sha256']==sha(snapshot/'protocol.json'),'Binding/protocol hashes')
    require(rec['protocol']==protocol,'Protocol content')
    require(rec['optimization_executed'] is False and rec['PDE_executed'] is False and rec['projection_in_perturbations'] is False,'Scope')
    require(rec.get('old_gradient_archive_available') is False,'No invented historical gradient archive')
    require(rec.get('status') in {'FAILED','OBSERVATIONS_FINISHED_CHECKER_REQUIRED'},'Terminal process status recorded')
    require(set(rec.get('wrapper_sha256',{}))=={q.name for q in snapshot.glob('*.py')},'Complete actual wrapper set')
    for name,digest in rec['wrapper_sha256'].items():require(sha(snapshot/name)==digest,'Actual wrapper: '+name)
    expected_imports={'model_core','cached_marker','graph_cached_marker','graph_marker','fused_n4_marker','n4_basis','n4_triton_pointwise','utils.ODE_solver'}
    execution_observed=rec.get('status')=='OBSERVATIONS_FINISHED_CHECKER_REQUIRED' or any('base' in v for v in rec.get('points',{}).values())
    if execution_observed:
        require(set(rec.get('imported_modules',{}))==expected_imports,'Complete imported module set')
        environment=rec.get('environment',{})
        require('A100' in environment.get('GPU','') and environment.get('dtype')=='float64','Allocated A100 FP64 execution metadata')
    for item in rec.get('imported_modules',{}).values():require(sha(snapshot/item['file'])==item['sha256'],'Actual imported module')
    require(set(rec.get('output_files',{}))=={str(q.relative_to(run)) for q in run.rglob('*.npz')},'Complete output inventory')
    for name,digest in rec.get('output_files',{}).items():require(sha(run/name)==digest,'Output inventory: '+name)
    def load(artifact):
        path=(run/artifact['file']).resolve()
        if not path.is_relative_to(run):raise ValueError('Output escape')
        require(sha(path)==artifact['sha256'],'Artifact file '+path.name)
        with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        require(set(arrays)==set(artifact['arrays']),'Artifact keys '+path.name)
        for key,v in arrays.items():
            pin=artifact['arrays'][key]
            require(arrsha(v)==pin['sha256'] and list(v.shape)==pin['shape'] and str(v.dtype)==pin['dtype'],'Raw array '+path.name+'/'+key)
        return arrays
    def quality(obs,z,gradient):
        if obs['status']!='EVALUATED':return False
        required={'forward_diagnostics','adjoint_diagnostics','newton_checks','J','endpoint','control'}
        if not require(required<=set(z),'Required evaluated arrays'):return False
        f=z['forward_diagnostics'];b=z['adjoint_diagnostics'];n=z['newton_checks']
        if not require(f.shape==(1000,5) and b.shape==(1000,4) and n.shape==(1000,) and f.dtype==np.float64 and b.dtype==np.float64 and n.dtype==np.int16,'Diagnostic shapes/dtypes'):return False
        if not require(finite_array(z,'J',()) and finite_array(z,'control',(1000,4)) and finite_array(z,'endpoint',(2,100000)),'Finite scalar/control/endpoint arrays'):return False
        measured=n>1
        okay=np.isfinite(f[:,[0,1,4]]).all() and np.all(f[:,0]<=f[:,1]) and np.all(f[:,1]>0) and np.all((n>=1)&(n<=30)) and np.max(f[:,4])<=1e-12
        okay=okay and np.isfinite(f[measured,2:4]).all() and np.isnan(f[~measured,2:4]).all() and np.all(f[measured,2]>=1e-14) and np.all(f[measured,3]>=1-16*np.finfo(float).eps)
        if gradient:okay=okay and np.isfinite(b).all() and np.max(b[:,1])<=1e-12 and np.min(b[:,2])>=1e-14 and np.min(b[:,3])>=1-16*np.finfo(float).eps
        else:require(np.isnan(b).all(),'No adjoint during value-only solve')
        require(obs['diagnostics']['forward_completed_intervals']==1000 and obs['diagnostics']['adjoint_completed_intervals']==(1000 if gradient else 0),'Traversal counts')
        return bool(okay)
    directions=np.load(snapshot/'inputs/directions.npy',allow_pickle=False)
    require(directions.shape==(3,1000,4) and directions.dtype==np.float64 and np.isfinite(directions).all(),'Bound direction shape/dtype/finite')
    assessments={}
    for point in ['initial','final']:
        item=rec.get('points',{}).get(point,{})
        result={'status':item.get('status'),'directional_checks':[],'gradient_archive_reproduction_claimed':False};assessments[point]=result
        if 'base' not in item:
            result['incomplete']='No base';continue
        base=load(item['base']['artifact'])
        u=np.load(snapshot/binding['controls'][point]['file'],allow_pickle=False)
        if not require(finite_array(base,'control',(1000,4)),'Base control shape/dtype/finite '+point):
            result['incomplete']='Invalid base control';continue
        require(arrsha(base['control'])==arrsha(u),'Base control '+point)
        if item['base']['status']!='EVALUATED':result['incomplete']='Base failed';continue
        if not require(finite_array(base,'J',()) and finite_array(base,'endpoint',(2,100000)),'Base scalar/endpoint shape/dtype/finite '+point):
            result['incomplete']='Invalid base value/endpoint';continue
        require(arrsha(base['J'])==arrsha(np.asarray(binding['expected_J'][point])),'Original objective reproduction '+point)
        solve_ok=[quality(item['base'],base,True)]
        if 'pairing' not in item:result['incomplete']='No pairing';continue
        pair=load(item['pairing'])
        if not require(finite_array(base,'coordinate_gradient',(1000,4)) and finite_array(base,'time_L2_gradient',(1000,4)),'Full coordinate/L2 gradients'):
            result['incomplete']='Invalid gradient arrays';continue
        g=base['coordinate_gradient']
        pair_ok=all(finite_array(pair,key,shape) for key,shape in [('control',(1000,4)),('coordinate_gradient',(1000,4)),('directions',(3,1000,4)),('analytic_slopes',(3,)),('L2_pairings',(3,))])
        if not require(pair_ok,'Complete finite pairing arrays'):
            result['incomplete']='Invalid pairing arrays';continue
        require(arrsha(pair['control'])==arrsha(u),'Pairing control')
        require(arrsha(pair['coordinate_gradient'])==arrsha(g) and arrsha(pair['directions'])==arrsha(directions),'Pairing inputs')
        require(arrsha(base['time_L2_gradient'])==arrsha(g/.001),'L2 gradient scale')
        slopes=np.sum(g[None]*directions,axis=(1,2));floor=64*np.finfo(float).eps*np.maximum(1,np.sum(np.abs(g[None]*directions),axis=(1,2)))
        require(np.all(np.abs(pair['analytic_slopes']-slopes)<=floor) and np.all(np.abs(pair['L2_pairings']-slopes)<=floor),'Coordinate/L2 pairing arithmetic')
        tangent_ok=False
        tr=item.get('tangent',{})
        if tr.get('status')=='EVALUATED':
            ta=load(tr['artifact'])
            ta_ok=all(finite_array(ta,key,shape) for key,shape in [('tangent_trace',(1000,8)),('final_tangents',(3,2,100000)),('tangent_terminal_terms',(3,)),('tangent_penalty_terms',(3,)),('tangent_absolute_summands',(3,))])
            if require(ta_ok,'Complete finite tangent arrays'):
                trace=ta['tangent_trace']
                terminal,penalty,absolute,formation_absolute=reconstruct_tangent(base['endpoint'],ta['final_tangents'],u,directions,np.asarray(binding['config']['Q']),.001,1e-8)
                arithmetic_floor=64*np.finfo(float).eps*np.maximum(1,formation_absolute)
                require(np.all(abs(terminal-ta['tangent_terminal_terms'])<=arithmetic_floor),'Recomputed tangent terminal contraction')
                require(np.all(abs(penalty-ta['tangent_penalty_terms'])<=arithmetic_floor),'Recomputed tangent penalty contraction')
                require(np.all(abs(absolute-ta['tangent_absolute_summands'])<=arithmetic_floor),'Recomputed tangent absolute summands')
                result['independent_tangent_contractions']={'terminal':[float(x) for x in terminal],'penalty':[float(x) for x in penalty],'absolute_summands':[float(x) for x in absolute],'arithmetic_comparison_floor':[float(x) for x in arithmetic_floor],'arithmetic_floor_scope':'Saved-array integrity only, includes interior derivative formation cancellation; original scientific tangent gate unchanged'}
                tangent=ta['tangent_terminal_terms']+ta['tangent_penalty_terms']
                tol=np.maximum(1e-8*np.maximum(1,np.maximum(np.abs(tangent),np.abs(pair['analytic_slopes']))),64*np.finfo(float).eps*(ta['tangent_absolute_summands']+np.abs(pair['analytic_slopes'])))
                tangent_ok=bool(np.min(trace[:,0])>=1e-14 and np.min(trace[:,1])>=1-16*np.finfo(float).eps and np.max(trace[:,2:5])<=1e-12 and np.all(np.abs(tangent-pair['analytic_slopes'])<=tol))
                if require(len(tr.get('rows',[]))==3,'Three tangent verdict rows'):
                    for di,old in enumerate(tr['rows']):
                        require(old['tangent_slope']==float(tangent[di]) and old['adjoint_slope']==float(pair['analytic_slopes'][di]),'Tangent/adjoint saved slope mismatch')
                        require(old['diagnostic_pass']==bool(abs(tangent[di]-pair['analytic_slopes'][di])<=tol[di]),'Tangent flag')
        result['tangent_pass']=tangent_ok
        rows=item.get('rows',[])
        require([(r['direction'],r['h']) for r in rows]==[(di,h) for di in range(3) for h in protocol['h']],'Complete predeclared direction/step grid '+point)
        rebuilt=[[] for _ in range(3)]
        for row in rows:
            di,h=row['direction'],row['h'];raw={};valid=True
            for sign,factor in [('plus',1),('minus',-1)]:
                if sign not in row or 'artifact' not in row[sign]:solve_ok.append(False);valid=False;continue
                obs=row[sign];z=load(obs['artifact']);expected=u+(factor*h)*directions[di]
                if not require(finite_array(z,'control',(1000,4)),'Signed control shape/dtype/finite'):
                    solve_ok.append(False);valid=False;continue
                require(arrsha(z['control'])==arrsha(expected),'Actual signed perturbation '+point+'/'+str(di)+'/'+str(h)+'/'+sign)
                ok=quality(obs,z,False);solve_ok.append(ok);valid=valid and ok
                if obs['status']=='EVALUATED' and finite_array(z,'J',()):
                    require(float(z['J'])==obs['J'],'Reported J equals raw J');raw[sign]=float(z['J'])
            metric=None
            if len(raw)==2:
                metric=difference_metrics(float(base['J']),raw['plus'],raw['minus'],float(pair['analytic_slopes'][di]),h)
                require(metric==row['metrics'],'Stored arithmetic metrics')
            else:
                require(row.get('metrics') is None,'Failed/incomplete solve has no derivative metrics')
            rebuilt[di].append({'h':h,'metrics':metric if valid else None})
        result['all_solve_quality']=bool(complete_solve_quality(solve_ok,3*len(protocol['h'])))
        for di,rr in enumerate(rebuilt):
            intervals,windows=quadratic_windows(rr)
            qualified=[w for w in windows if any(rr[k]['metrics']['centered_scaled_error']<=1e-4 for k in w['indices'])]
            result['directional_checks'].append({'direction':di,'rows':rr,'intervals':intervals,'all_quadratic_windows':windows,'qualifying_windows':qualified,'passed':bool(item.get('status')=='ALL_PLANNED_OBSERVATIONS_ATTEMPTED' and len(rr)==11 and qualified and result['all_solve_quality'] and tangent_ok)})
    directional=rec.get('status')=='OBSERVATIONS_FINISHED_CHECKER_REQUIRED' and all(len(v['directional_checks'])==3 and all(q['passed'] for q in v['directional_checks']) for v in assessments.values())
    report={'source_job':'1837158','job':a.expected_job,'checks':checks,'errors':errors,'record_integrity_pass':not errors,'all_predeclared_directional_checks_pass':bool(directional and not errors),'assessments':assessments,'scope':'Finite-direction numerical evidence only. No stationarity, continuous accuracy, or full-gradient proof.'}
    out.parent.mkdir(parents=True,exist_ok=True);write_json(out,report)
    print(json.dumps({'checks':checks,'errors':errors,'directional_pass':report['all_predeclared_directional_checks_pass']}))
    return 0 if not errors else 1


if __name__=='__main__':sys.exit(main())
