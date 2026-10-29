"""Small GPU correctness gates for the new four-mode extension, before optimization."""
import gc
import json
import time
import traceback
import torch


def independent_basis(x):
    result = []
    for k in range(1, 5):
        a = k*torch.pi
        sx, sy = torch.sin(a*x[0]), torch.sin(a*x[1])
        cx, cy = torch.cos(a*x[0]), torch.cos(a*x[1])
        result.append(torch.stack((-a*sx*cy, a*cx*sy)))
    return result


def independent_jacobian(x):
    result = []
    for k in range(1, 5):
        a = k*torch.pi
        cc = torch.cos(a*x[0])*torch.cos(a*x[1])
        ss = torch.sin(a*x[0])*torch.sin(a*x[1])
        result.append(torch.stack((torch.stack((-a*a*cc,a*a*ss)),
                                   torch.stack((-a*a*ss,a*a*cc)))))
    return result


@torch.no_grad()
def validate(out):
    report = {'status':'RUNNING', 'scope':'Small actual GPU extension checks, not production convergence or accuracy certification.', 'checks':[]}
    started = time.monotonic()
    def deadline():
        if time.monotonic()-started > 600:
            raise RuntimeError('N4 validation budget exceeded')
    def compare(name, actual, expected, atol=5e-12, rtol=5e-11):
        deadline()
        difference = float(torch.max(torch.abs(actual-expected)))
        passed = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()
                      and torch.allclose(actual,expected,atol=atol,rtol=rtol))
        report['checks'].append({'name':name,'passed':passed,'max_abs_difference':difference,'atol':atol,'rtol':rtol})
        if not passed:
            raise AssertionError(f'{name}: difference {difference}')
    try:
        from fused_n4_marker import FusedN4CudaGraphs, FusedN4CachedMarkerModel
        from fused_marker import FusedCachedMarkerModel
        from cached_marker import CachedMarkerModel
        from utils.validated_midpoint import midpoint_step, adjoint_step
        device = 'cuda'
        s = torch.linspace(.07,.91,65,device=device,dtype=torch.float64)
        x = torch.stack((s,.47+.21*torch.sin(7*s))).contiguous()
        dt=.005
        graph = FusedN4CudaGraphs(x,dt,tol=2e-16,check_limit=deadline)
        control_rows = [torch.tensor(a,device=device,dtype=torch.float64) for a in
                        ([0.,0.,.15,0.],[0.,0.,0.,-.12],[.41,.2,.13,-.09])]
        p = torch.stack((torch.sin(s),torch.cos(3*s)))
        for i,un in enumerate(control_rows):
            y = graph.step(x,un)
            eager = midpoint_step(x,dt,un,independent_basis,independent_jacobian,tol=2e-16)
            compare(f'mode_case{i}_midpoint',y,eager)
            initial = torch.tensor([.02,-.03,.04,-.05],device=device,dtype=torch.float64)
            previous, gradient = graph.reverse(x,y,un,p,initial)
            mid = (x+y)/2
            jac = sum(a*b for a,b in zip(un,independent_jacobian(mid)))
            reference_p = adjoint_step(p,dt,jac)
            pm = (p+reference_p)/2
            reference_g = initial.clone()
            for k,b in enumerate(independent_basis(mid)):
                reference_g[k] += dt*torch.sum(pm*b)
            compare(f'mode_case{i}_adjoint',previous,reference_p)
            compare(f'mode_case{i}_four_gradient_columns',gradient,reference_g)
        zero = torch.zeros(4,device=device,dtype=torch.float64)
        compare('zero_control_identity',graph.step(x,zero),x,atol=0.,rtol=0.)
        reverse = FusedN4CudaGraphs(x,-dt,tol=2e-16,check_limit=deadline)
        y = x.clone()
        for un in control_rows:
            y = graph.step(y,un)
        from n4_display import _backtrack
        departure = _backtrack(graph,y,torch.stack(control_rows),len(control_rows),deadline)
        compare('production_characteristic_reverse_order_and_sign',departure,x,atol=2e-12,rtol=0.)
        for un in reversed(control_rows):
            y = reverse.step(y,un)
        compare('time_reversed_three_interval_characteristic',y,x,atol=2e-12,rtol=0.)
        del graph, reverse
        gc.collect()
        config={'polar':False,'modes':4,'T':.04,'steps':8,'markers':65,'initial':'constant'}
        Q=torch.eye(4,device=device,dtype=torch.float64)*1e-5
        options=dict(device=device,control_matrix=Q,epsilon=1e-8,midpoint_tol=2e-16)
        fused=FusedN4CachedMarkerModel(config,**options)
        eager=CachedMarkerModel(config,**options)
        control=torch.tensor([.53,.28,.09,-.06],device=device,dtype=torch.float64).repeat(8,1)
        control[:,2] += torch.linspace(0,.1,8,device=device)
        control[:,3] -= torch.linspace(0,.08,8,device=device)
        value,grad=fused.objective(control)
        ref_value,ref_grad=eager.objective(control)
        compare('full_objective_fused_eager',value,ref_value)
        compare('full_four_column_gradient_fused_eager',grad,ref_grad)
        # The common penalty is an analytically known Gram matrix: M=I4/4.
        penalty,pgrad=fused.control_penalty(control)
        compare('Q_penalty',penalty,.5*fused.dt*1e-5*torch.sum(control*control))
        compare('Q_coordinate_gradient',pgrad,fused.dt*1e-5*control)
        for mode in ('all',2,3):
            direction=torch.zeros_like(control)
            if mode=='all':
                direction.copy_(torch.sin(torch.arange(32,device=device,dtype=torch.float64).reshape(8,4)+.4))
            else:
                direction[:,mode]=torch.cos(torch.arange(8,device=device,dtype=torch.float64)+.3)
            direction /= torch.linalg.vector_norm(direction)
            exact=float(torch.sum(grad*direction))
            errors=[]
            for h in (1e-5,1e-6):
                plus=float(fused.objective(control+h*direction,gradient=False))
                minus=float(fused.objective(control-h*direction,gradient=False))
                fd=(plus-minus)/(2*h)
                normalized=abs(fd-exact)/max(1e-4,abs(exact),abs(fd))
                errors.append({'h':h,'finite_difference':fd,'normalized_error':normalized})
            passed=min(e['normalized_error'] for e in errors)<3e-5
            report['checks'].append({'name':f'coordinate_gradient_FD_{mode}','analytic':exact,'samples':errors,'passed':passed})
            if not passed:
                raise AssertionError(f'Directional FD failed: {mode}')
        trial=control.clone();trial[0,3]+=.001
        fused.objective(trial,gradient=False)
        before=fused.cache_statistics()
        cv,cg=fused.objective(trial)
        after=fused.cache_statistics()
        assert after['completed_forward_sweeps']==before['completed_forward_sweeps']
        assert after['gradient_cache_hits']==before['gradient_cache_hits']+1
        rv,rg=eager.objective(trial)
        compare('accepted_trajectory_cache_value',cv,rv)
        compare('accepted_trajectory_cache_gradient',cg,rg)
        config2=dict(config,modes=2)
        two=FusedCachedMarkerModel(config2,device=device,control_matrix=Q[:2,:2],epsilon=1e-8,midpoint_tol=2e-16)
        embedded=control.clone();embedded[:,2:]=0
        v4,g4=fused.objective(embedded)
        v2,g2=two.objective(embedded[:,:2].contiguous())
        compare('N2_embedding_objective',v4,v2)
        compare('N2_embedding_first_two_gradients',g4[:,:2],g2)
        del fused,eager,two
        gc.collect();torch.cuda.empty_cache()
        from n4_scalar import StateN4
        from shared_cartesian.FONC_mixnorm import State
        nodes=torch.linspace(0,1,9,device=device,dtype=torch.float64)
        Y,X=torch.meshgrid(nodes,nodes,indexing='ij');XY=torch.stack((X,Y))
        times=torch.linspace(0,.004,5,device=device,dtype=torch.float64)
        u4=torch.tensor([.1,.05,0.,0.],device=device,dtype=torch.float64).repeat(4,1)
        base=State(XY,1./8,times,u4[:,0],u4[:,1],device,'example1')
        extended=StateN4(XY,1./8,times,u4,device)
        compare('N4_scalar_N2_embedding',extended.solve(),base.solve(),atol=2e-12,rtol=2e-11)
        active=u4.clone();active[:,2]=.03;active[:,3]=-.02
        extended=StateN4(XY,1./8,times,active,device)
        b=independent_basis(XY)
        expected=State._n2c(sum(a*v for a,v in zip(active[0],b)))
        compare('N4_scalar_velocity_includes_modes3_and4',extended._v_center_cell(0),expected)
        from n4_display import validate_display
        report['display_checks']=validate_display()
        assert report['display_checks']['tests_passed'] and report['display_checks']['status']=='PASSED'
        torch.cuda.synchronize()
        report.update(status='PASSED',seconds=time.monotonic()-started)
    except BaseException as exc:
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started)
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'validation_status':report['status'],'checks':len(report['checks'])}),flush=True)
    return report
