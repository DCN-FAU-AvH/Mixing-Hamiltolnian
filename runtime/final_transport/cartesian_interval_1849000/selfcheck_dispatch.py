#!/usr/bin/env python3
"""No-GPU software checks only: exact AST delta, raw control mapping and mock CN dispatch."""
import argparse
import ast
import copy
import json
import math
from pathlib import Path
import tempfile
import time
import os
import sys
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from interval_common import HERE,REFERENCE,CASES,adapter_reconstruction,load_input,sha

class Tensor(np.ndarray):
    def to(self,*a,**kw): return self
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
    def clone(self): return self.copy()
    def abs(self): return np.abs(self)
    def dim(self): return self.ndim

def ten(x): return np.asarray(x,dtype=np.float64).view(Tensor)

def method(path,cls,name,namespace=None):
    tree=ast.parse(path.read_text());owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    node=copy.deepcopy(next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name==name))
    node.decorator_list=[];node.returns=None
    for a in node.args.args+node.args.kwonlyargs: a.annotation=None
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]));env={} if namespace is None else namespace
    exec(compile(module,str(path),'exec'),env)
    return env[name]

def run_checks():
    checks=[]
    def check(name,value):
        if not value: raise AssertionError(name)
        checks.append({'check':name,'pass':True})
    check('advance AST differs by exactly the one declared velocity expression',adapter_reconstruction()['status']=='PASS')
    origins=json.loads((HERE/'SOURCE_ORIGINS.json').read_text())
    check('all copied reference and control files match recorded source pins',all(sha(HERE/n)==r['sha256'] for n,r in origins.items()))
    state_path=REFERENCE/'original_runtime/shared_cartesian/FONC_mixnorm.py'
    n2=method(state_path,'State','_v_center_cell');n2c=method(state_path,'State','_n2c')
    n4=method(REFERENCE/'n4_scalar.py','StateN4','_v_center_cell')
    basis=[ten(np.arange(18).reshape(2,3,3)*(k+1)+k*k) for k in range(4)]
    for case in CASES:
        entry,u,t,v=load_input(case)
        state=SimpleNamespace(u1=u[:,0],u2=u[:,1],time=t,b1_n=basis[0],b2_n=basis[1],basis4=basis,control4=u,_n2c=n2c)
        fn=n4 if u.shape[1]==4 else n2
        for n in range(1000):
            nodal=u[n,0]*basis[0]+u[n,1]*basis[1]
            if u.shape[1]==4: nodal=nodal+u[n,2]*basis[2]+u[n,3]*basis[3]
            if not np.array_equal(fn(state,n),n2c(nodal)): raise AssertionError(case+' raw interval '+str(n))
        check(case+' actual State method returns raw row n for all 1000 intervals including 999',True)
        tree=ast.parse((HERE/'marker_reference'/ (case+'_cached_marker.py')).read_text())
        fn_ast=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_forward_cache')
        expected=ast.dump(ast.parse('self.step(x,u[n])',mode='eval').body)
        check(case+' frozen IF marker advances with self.step(x,u[n])',any(isinstance(n,ast.Call) and ast.dump(n)==expected for n in ast.walk(fn_ast)))
    freeze=json.loads((REFERENCE/'historical_provenance/N4_source_freeze.json').read_text())
    check('N4 marker inheritance sources match historical freeze',all(sha(HERE/'marker_reference'/('N4_'+name))==freeze['files'][name] for name in ('cached_marker.py','graph_cached_marker.py','fused_n4_marker.py')))
    n2freeze=json.loads((REFERENCE/'historical_provenance/N2_source_freeze.json').read_text())
    check('N2 marker cache matches historical source freeze',sha(HERE/'marker_reference/N2_cached_marker.py')==n2freeze['runtime_sources']['cached_marker.py'])
    # N4 inherits _forward_cache unchanged from its two pinned ancestors.
    for filename,cls,base in [('N4_fused_n4_marker.py','FusedN4CachedMarkerModel','GraphCachedMarkerModel'),('N4_graph_cached_marker.py','GraphCachedMarkerModel','CachedMarkerModel')]:
        tree=ast.parse((HERE/'marker_reference'/filename).read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
        check('N4 cache inheritance '+cls,any(isinstance(n,ast.Name) and n.id==base for n in node.bases) and not any(isinstance(n,ast.FunctionDef) and n.name=='_forward_cache' for n in node.body))
    # Execute the actual advance body with tiny fake tensors/operators. This tests
    # dispatch/scheduling only; it is not a PDE residual or accuracy qualification.
    torch=SimpleNamespace(float64=np.float64,isfinite=np.isfinite,from_numpy=ten,sqrt=np.sqrt,nan_to_num=np.nan_to_num)
    diagnostics=[];seen=[];state_calls=[];face_inputs=[]
    def residual(lhs,rhs,tol):
        return {'status':'PASS','tolerance':tol,'relative_true_residual':0.,'absolute_residual':0.}
    def operator(x,vx,vy,h):
        seen.append((vx.copy(),vy.copy()));return ten(np.zeros_like(x))
    advance=method(HERE/'interval_transport.py','IntervalCartesianTransport','advance',{'torch':torch,'math':math,'time':time,'raw_original_L':operator,'true_residual':residual})
    indices=method(HERE/'interval_transport.py','IntervalCartesianTransport','control_indices')
    records=[]
    for n in (0,417,999):
        for speed in (0.05,5.0):
            diagnostics.clear();seen.clear();state_calls.clear();face_inputs.clear()
            velocity=ten(np.stack([np.full((3,3),speed),np.zeros((3,3))]))
            def get_v(index):
                state_calls.append(index)
                if index!=n: raise AssertionError('Adjacent/substep index requested')
                return velocity
            def face(v,h):
                face_inputs.append(v.copy());return v[0].copy(),v[1].copy()
            original=SimpleNamespace(_nz=lambda x:x,_finite=lambda *a:None,build_face_velocities_from_cell=face,div_faces=lambda *a:ten(np.zeros((3,3))),laplace_neumann=lambda *a:ten(np.zeros((3,3))),grad_p_to_faces=lambda *a:(ten(np.zeros((3,3))),ten(np.zeros((3,3)))),L_operator_faces=operator)
            solver=SimpleNamespace(solve=lambda *a,**k:(np.zeros((3,3)),0.,{'status':'PASS'}))
            obj=SimpleNamespace(check_limit=lambda:None,original=original,times=ten(np.linspace(0,1,1001)),state=SimpleNamespace(_v_center_cell=get_v),h=1/500,projection_backend='dct',projection_solver=solver,device='mock',projection_count=0,cn_count=0,time_factor=1,completed_steps=0,forward_seconds=0.,logger=lambda kind,row:diagnostics.append((kind,row)))
            obj.control_indices=lambda i:indices(obj,i);obj.steps=1000
            def solve(A,rhs,x,dt): A(x);return x.copy(),1
            obj.solve_counted=solve
            advance(obj,ten(np.ones((3,3))),n)
            dt=float(obj.times[n+1]-obj.times[n]);count=max(1,int(math.ceil(speed*dt/obj.h/.9)))
            rows=[r for kind,r in diagnostics if kind=='transport'];vx=velocity[0].copy();vx[:,0]=0;vx[:,-1]=0
            vy=velocity[1].copy();vy[0,:]=0;vy[-1,:]=0
            check('mock interval '+str(n)+' speed '+str(speed)+' exact coefficient and CFL schedule',state_calls==[n] and len(face_inputs)==1 and np.array_equal(face_inputs[0],velocity) and len(rows)==count and len(seen)==4*count and all(np.array_equal(a,vx) and np.array_equal(b,vy) for a,b in seen) and all(r['macro_velocity_control_indices']==[n,n] and r['dt_sub']==dt/count and r['substeps']==count for r in rows) and obj.completed_steps==n+1)
            records.append({'interval':n,'mock_speed':speed,'substeps':count,'coefficient_calls':list(state_calls),'all_CN_sides_and_guards_checked':len(seen)})
    try: indices(SimpleNamespace(steps=1000),1000)
    except IndexError: check('logging index rejects out-of-range final nodal point',True)
    else: check('logging index rejects out-of-range final nodal point',False)
    # Confirm numerical frame loop is AST-identical to the reviewed runner.
    def frame_loop(path):
        return next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='k' and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range' and n.iter.args and isinstance(n.iter.args[0],ast.Constant) and n.iter.args[0].value==1001)
    check('full 1001-frame PDE norm/output loop unchanged',ast.dump(frame_loop(HERE/'run_interval_control.py'))==ast.dump(frame_loop(REFERENCE/'run_refinement.py')))
    from check_interval_control import check_result
    # Minimal incomplete/misbound fixture must never pass; no synthetic PDE claimed.
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'summary.json').write_text(json.dumps({'case':'C1','status':'FAILED_OR_INCOMPLETE','slurm_job_id':'1','expected_slurm_job_id':'1'}))
        report=check_result(folder,'2','C2')
        check('return checker rejects failed/incomplete and wrong job/case',report['status']=='FAIL' and 'finished status' in report['errors'] and 'expected job and case' in report['errors'])
    # Exercise the actual outer launcher with fake processes and a fake monotonic
    # clock: no child execution and no real wait. The first failure must not skip
    # later cases, and timeout/termination time must remain inside the global budget.
    import run_suite
    def suite_fixture(budget,behavior):
        clock=[0.];calls=[];events=[]
        class Process:
            def __init__(self,command,**kw):
                calls.append(command);self.number=len(calls);self.waits=0
                if behavior=='interrupted_spawn': raise KeyboardInterrupt('mocked pre-launch interruption')
                target=Path(command[command.index('--out')+1])
                if target.is_relative_to(HERE): raise AssertionError('Nested output under frozen source')
            def wait(self,timeout):
                self.waits+=1;events.append(('wait',timeout));assert timeout>=0
                if behavior=='failure_then_success': return 2 if self.number==1 else 0
                if self.waits==1 or (behavior=='kill' and self.waits==2):
                    clock[0]+=timeout
                    raise run_suite.subprocess.TimeoutExpired('mock child',timeout)
                return -9 if behavior=='kill' else 0
            def terminate(self): events.append(('SIGTERM',clock[0]))
            def kill(self): events.append(('SIGKILL',clock[0]))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sys,'argv',['run_suite','--out',tmp,'--expected-job','987654','--budget-seconds',str(budget)]),patch.dict(os.environ,{'SLURM_JOB_ID':'987654'}),patch.object(run_suite,'source_closure',return_value={'mock':'software only'}),patch.object(run_suite,'qualification',return_value={}),patch.object(run_suite.subprocess,'Popen',side_effect=Process),patch.object(run_suite.time,'monotonic',side_effect=lambda:clock[0]):
                code=run_suite.main()
            summary=json.loads((Path(tmp)/'suite_summary.json').read_text())
            assert all(Path(c[c.index('--out')+1]).parent==Path(tmp).resolve() for c in calls)
        return code,summary,calls,events,clock[0]
    code,summary,calls,events,elapsed=suite_fixture(80000,'failure_then_success')
    check('suite sibling output paths and point-local child failure',code==2 and [c[c.index('--case')+1] for c in calls]==list(CASES) and [r['status'] for r in summary['cases']]==['FAILED_OR_INCOMPLETE']+['RUN_COMPLETED']*3)
    code,summary,calls,events,elapsed=suite_fixture(80000,'interrupted_spawn')
    check('unconditional final summary records all cases after launcher interruption',code==2 and len(calls)==1 and [r['case'] for r in summary['cases']]==list(CASES) and all(r['status']=='NOT_RUN_SUITE_INTERRUPTED' for r in summary['cases'][1:]) and summary['suite_errors'][0]['type']=='KeyboardInterrupt')
    code,summary,calls,events,elapsed=suite_fixture(30,'term')
    check('budget-exhausted suite persists all four never-run statuses',code==2 and not calls and [r['case'] for r in summary['cases']]==list(CASES) and all(r['status']=='NOT_RUN_BUDGET_EXHAUSTED' for r in summary['cases']))
    code,summary,calls,events,elapsed=suite_fixture(33,'term')
    check('soft timeout sends SIGTERM and preserves failed partial status',code==2 and events==[('wait',2.),('SIGTERM',2.),('wait',30.)] and summary['cases'][0]['status']=='FAILED_OR_INCOMPLETE' and not summary['cases'][0]['hard_kill_required'] and len(summary['cases'])==4 and elapsed<=33)
    code,summary,calls,events,elapsed=suite_fixture(33,'kill')
    check('expired save grace hard-kills within global deadline and persists skipped cases',code==2 and events==[('wait',2.),('SIGTERM',2.),('wait',30.),('SIGKILL',32.),('wait',1.)] and summary['cases'][0]['hard_kill_required'] and len(summary['cases'])==4 and all(r['status']=='NOT_RUN_BUDGET_EXHAUSTED' for r in summary['cases'][1:]) and elapsed<=33)
    return {'status':'PASS' ,'scope':'SOFTWARE_ONLY_NO_PDE_OR_GPU_SOLVE','checks':checks,'mock_schedule_records':records,'source_hashes':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*.py')) if '__pycache__' not in p.parts}}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out');args=p.parse_args();report=run_checks();text=json.dumps(report,indent=2)+'\n'
    if args.out: Path(args.out).write_text(text)
    print(text)
