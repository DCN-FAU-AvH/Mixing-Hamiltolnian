"""Fixed N4 control: original-R interface, full length, characteristic density.

All output is display postprocessing.  The ordinary length and six polylines
come from the SAME forward pass.  No optimizer, adjoint traversal, objective,
finite-volume transport, mix norm, or fit is evaluated here.
"""
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

STEPS = 1000
DT = .001
MARKERS = 200000
GRID = 500
INDICES = (0, 200, 400, 600, 800, 1000)
TOL = 2e-16
DOMAIN_TOL = 1e-8
ORIGINAL_R_SHA256 = 'aa2e80e15af810fde95f2521544a3dfb680d3d0356c2a6d5e119096465c89d46'


def reparameterize_interface(XY, num_points, epsilon=1e-12):
    """
    Redistributes an open polyline to `num_points` equally spaced arc-length samples.

    This keeps the point count fixed while preventing very long chords from forming
    when the interface stretches strongly.
    """
    if XY.shape[1] < 2:
        return XY.repeat(1, num_points)

    diffs = XY[:, 1:] - XY[:, :-1]
    seg_lengths = torch.sqrt(torch.sum(diffs**2, dim=0))

    keep = torch.ones(XY.shape[1], dtype=torch.bool, device=XY.device)
    keep[1:] = seg_lengths > epsilon
    compact_XY = XY[:, keep]

    if compact_XY.shape[1] < 2:
        return compact_XY.repeat(1, num_points)

    compact_diffs = compact_XY[:, 1:] - compact_XY[:, :-1]
    compact_lengths = torch.sqrt(torch.sum(compact_diffs**2, dim=0))
    total_length = torch.sum(compact_lengths)

    if total_length <= epsilon:
        return compact_XY[:, :1].repeat(1, num_points)

    cumulative = torch.zeros(compact_XY.shape[1], device=XY.device, dtype=XY.dtype)
    cumulative[1:] = torch.cumsum(compact_lengths, dim=0)
    targets = torch.linspace(0.0, 1.0, num_points, device=XY.device, dtype=XY.dtype) * total_length

    seg_idx = torch.searchsorted(cumulative[1:], targets, right=False)
    seg_idx = torch.clamp(seg_idx, max=compact_lengths.shape[0] - 1)
    left_s = cumulative[seg_idx]
    right_s = cumulative[seg_idx + 1]

    left_pts = compact_XY[:, seg_idx]
    right_pts = compact_XY[:, seg_idx + 1]

    alpha = (targets - left_s) / (right_s - left_s + epsilon)
    reparam_XY = left_pts + (right_pts - left_pts) * alpha.unsqueeze(0)

    reparam_XY[:, 0] = compact_XY[:, 0]
    reparam_XY[:, -1] = compact_XY[:, -1]
    return reparam_XY


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _limit(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('N4 display wall-time limit reached')


def _bounds(x, context):
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError('Nonfinite N4 display coordinates: ' + context)
    low = x.amin(dim=1).cpu().tolist()
    high = x.amax(dim=1).cpu().tolist()
    excess = max(0., -low[0], -low[1], high[0]-1., high[1]-1.)
    if excess > DOMAIN_TOL:
        raise ValueError('N4 display left physical domain: ' + context)
    return {'minimum':low, 'maximum':high, 'maximum_domain_excess':excess}


def _backtrack(kernels, output_points, controls, k, check_limit):
    """Production order; this helper may be exercised by the N4 CUDA gate."""
    departure = output_points.clone()
    for n in range(k-1, -1, -1):
        check_limit()
        departure = kernels.step(departure, -controls[n])
    check_limit()
    return departure


@torch.no_grad()
def validate_display(device='cuda'):
    """Small software-only fixtures; actual N4 graph checks belong to its gate.

    No production trajectory or grid is evaluated.  The zero-velocity fixture
    uses an explicit identity step and therefore does not certify a CUDA kernel.
    """
    device=torch.device(device)
    results={}
    source=torch.tensor([[0.,.1,.4,1.],[.5,.5,.5,.5]],dtype=torch.float64,device=device)
    remesh=reparameterize_interface(source,5)
    expected=torch.linspace(0.,1.,5,dtype=torch.float64,device=device)
    error=float(torch.max(torch.abs(remesh[0]-expected)).item())
    results['straight_line_monotone']=bool(torch.all(torch.diff(remesh[0])>=0)) and error<2e-12
    results['straight_line_max_error']=error
    results['endpoints_preserved']=bool(torch.equal(remesh[:,[0,-1]],source[:,[0,-1]]))
    repeated=source[:,[0,0,1,2,3]]
    remesh_repeated=reparameterize_interface(repeated,5)
    results['duplicate_adjacent_vertex']=bool(torch.equal(remesh_repeated,remesh))
    single=torch.tensor([[.3],[.4]],dtype=torch.float64,device=device)
    results['single_point_repeat']=bool(torch.equal(reparameterize_interface(single,5),single.repeat(1,5)))
    calls=[]

    class IdentityStep:
        def step(self,x,u):
            if not bool(torch.all(u==0)):
                raise AssertionError('Identity-step fixture must have zero velocity')
            calls.append(len(calls))
            return x.clone()

    zeros=torch.zeros((3,4),dtype=torch.float64,device=device)
    points=torch.tensor([[.1,.3,.7,.9],[.1,.49,.51,.9]],dtype=torch.float64,device=device)
    departure=_backtrack(IdentityStep(),points,zeros,3,lambda:None)
    results['zero_velocity_departure_identity']=bool(torch.equal(departure,points)) and len(calls)==3
    expected_density=torch.tanh((points[1]-.5)/.01)
    results['zero_velocity_initial_density']=bool(torch.equal(torch.tanh((departure[1]-.5)/.01),expected_density))
    passed=all(value for value in results.values() if isinstance(value,bool))
    return {'status':'PASSED' if passed else 'FAILED','tests_passed':passed,
            'scope':'small original-R and production backtrack software fixtures; not actual CUDA graph equivalence',
            'checks':results,'maximum_fixture_points':5,'production_solver_calls':0}


@torch.no_grad()
def _material(controls, deadline):
    from fused_n4_marker import FusedN4CudaGraphs
    started = time.monotonic()
    check = lambda: _limit(deadline)
    xx = torch.linspace(0.,1.,MARKERS,dtype=torch.float64,device=controls.device)
    x = torch.stack((xx, torch.full_like(xx,.5))).contiguous()
    setup_started = time.monotonic()
    kernels = FusedN4CudaGraphs(x,DT,tol=TOL,maxiter=30,check_limit=check)
    torch.cuda.synchronize(controls.device)
    setup_seconds = time.monotonic()-setup_started
    lengths = np.empty(STEPS+1,dtype=np.float64)
    frames, metadata = [], []
    max_excess = 0.
    max_endpoint_shift = 0.
    newton_checks = 0
    reduction_seconds = 0.

    def record(n):
        nonlocal reduction_seconds
        tick = time.monotonic()
        delta = x[:,1:]-x[:,:-1]
        gaps = torch.sqrt(torch.sum(delta*delta,dim=0))
        length = float(gaps.sum().item())
        if not np.isfinite(length) or length<=0:
            raise FloatingPointError('N4 display ordinary length is not positive and finite')
        lengths[n] = length
        if n in INDICES:
            coordinates = x.cpu().numpy().copy()
            frames.append(coordinates)
            metadata.append({'step':n,'time':n*DT,'ordinary_length':length,
                'maximum_adjacent_chord':float(gaps.max().item()),
                'coordinates_sha256':hashlib.sha256(coordinates.tobytes()).hexdigest()})
        reduction_seconds += time.monotonic()-tick

    record(0)
    forward_started = time.monotonic()
    try:
        for n in range(STEPS):
            check()
            raw = kernels.step(x,controls[n])
            newton_checks += kernels.last_newton_checks
            raw_bounds = _bounds(raw,'raw step '+str(n+1))
            x = reparameterize_interface(raw,MARKERS)
            current_bounds = _bounds(x,'redistributed step '+str(n+1))
            endpoint_shift = float(torch.max(torch.abs(x[:,[0,-1]]-raw[:,[0,-1]])).item())
            if endpoint_shift>1e-12:
                raise ValueError('N4 original-R endpoint shift exceeds 1e-12')
            max_endpoint_shift=max(max_endpoint_shift,endpoint_shift)
            max_excess=max(max_excess,raw_bounds['maximum_domain_excess'],current_bounds['maximum_domain_excess'])
            record(n+1)
        torch.cuda.synchronize(controls.device)
        check()
        summary={'status':'COMPLETED','completed':True,'markers':MARKERS,'steps':STEPS,
            'dt':DT,'length_count':len(lengths),'frames':metadata,
            'backend':'FusedN4CudaGraphs','midpoint_tolerance':TOL,'midpoint_maxiter':30,
            'newton_checks':newton_checks,'original_r_sha256':ORIGINAL_R_SHA256,
            'maximum_domain_excess':max_excess,'maximum_endpoint_shift':max_endpoint_shift,
            'length_definition':'ordinary open-polyline length after each original-R redistribution; no smoothing and no closing edge',
            'same_pass_lengths_and_six_snapshots':True,'optimization_geometry_replaced':False,
            'constructor_dummy_reverse_capture':True,'adjoint_sweeps':0,'objective_calls':0,
            'geometric_convergence_claimed':False,
            'timers':{'setup_seconds':setup_seconds,
                      'forward_remesh_lengths_snapshot_seconds':time.monotonic()-forward_started,
                      'length_and_snapshot_subset_seconds':reduction_seconds,
                      'total_seconds_before_cleanup':time.monotonic()-started}}
        return np.stack(frames),lengths,summary
    finally:
        del kernels
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def _density(controls, deadline):
    from fused_n4_marker import FusedN4CudaGraphs
    started = time.monotonic()
    check = lambda: _limit(deadline)
    faces=torch.linspace(0.,1.,GRID+1,dtype=torch.float64,device=controls.device)
    centers=.5*(faces[:-1]+faces[1:])
    yy,xx=torch.meshgrid(centers,centers,indexing='ij')
    points=torch.stack((xx,yy)).reshape(2,-1).contiguous()
    setup_started=time.monotonic()
    kernels=FusedN4CudaGraphs(points,DT,tol=TOL,maxiter=30,check_limit=check)
    torch.cuda.synchronize(controls.device)
    setup_seconds=time.monotonic()-setup_started
    frames,metadata=[],[]
    try:
        for k in INDICES:
            tick=time.monotonic()
            check()
            departure=_backtrack(kernels,points,controls,k,check)
            bounds=_bounds(departure,'density departure step '+str(k))
            values=torch.tanh((departure[1]-.5)/.01).reshape(GRID,GRID)
            low,high=float(values.min()),float(values.max())
            if not bool(torch.isfinite(values).all()) or low < -1. or high > 1.:
                raise FloatingPointError('N4 characteristic density violates direct tanh bounds')
            frames.append(values.cpu().numpy().copy())
            metadata.append({'step':k,'time':k*DT,'backward_steps':k,
                'density_minimum':low,'density_maximum':high,'departure_bounds':bounds,
                'seconds':time.monotonic()-tick})
            print('N4_DENSITY_FRAME',k,flush=True)
        check()
        summary={'status':'COMPLETED','completed':True,'grid':[GRID,GRID],
            'density_axis_order':['y','x'],'dt':DT,'frames':metadata,
            'backward_step_count':sum(INDICES),'method':'direct tanh((departure_y-.5)/.01), implicit-midpoint reverse order with -u[n]',
            'control_convention':'u[n] constant on [n*dt,(n+1)*dt), same as displayed interface',
            'no_scalar_interpolation_or_clipping':True,'remeshing':False,
            'space_time_convergence_claimed':False,'constructor_dummy_reverse_capture':True,
            'adjoint_sweeps':0,'objective_calls':0,'finite_volume_calls':0,'norm_calls':0,
            'timers':{'setup_seconds':setup_seconds,'total_seconds_before_cleanup':time.monotonic()-started}}
        return np.stack(frames),faces.cpu().numpy().copy(),summary
    finally:
        del kernels
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_display(controls, out, deadline=float('inf')):
    """Save N4 display arrays and return small metadata; controls are read-only.

    The caller owns the 24-hour Slurm limit and must leave report time after
    optimization.  This function uses the supplied absolute monotonic deadline.
    """
    if not isinstance(controls,torch.Tensor) or controls.device.type!='cuda':
        raise ValueError('N4 display requires existing CUDA controls')
    if controls.dtype!=torch.float64 or tuple(controls.shape)!=(STEPS,4):
        raise ValueError('N4 display requires unchanged float64 controls [1000,4]')
    if not bool(torch.isfinite(controls).all()):
        raise FloatingPointError('Nonfinite N4 control')
    controls_before=hashlib.sha256(controls.cpu().numpy().tobytes()).hexdigest()
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ['case_snapshots.npz','length_series.npz','display_summary.json']):
        raise FileExistsError('Refusing to overwrite an existing N4 display result')
    started=time.monotonic()
    report={'status':'STARTED','completed':False,'control_sha256_raw':controls_before,
            'control_shape':[STEPS,4],'steps':STEPS,'dt':DT,'grid':[GRID,GRID],
            'markers':MARKERS,'snapshot_indices':list(INDICES),
            'optimizer_calls':0,'norm_calls':0,'fits':0,
            'timing_scope':'figure postprocessing, excluded from optimizer time'}
    _write(out/'display_summary.json',report)
    try:
        _limit(deadline)
        interface,lengths,material=_material(controls,deadline)
        report['material']=material
        np.savez_compressed(out/'length_series.npz',t=np.arange(STEPS+1)*DT,length=lengths)
        _write(out/'display_summary.json',report)
        density,edges,density_metadata=_density(controls,deadline)
        report['density']=density_metadata
        np.savez_compressed(out/'case_snapshots.npz',interface=interface,density=density,
            times=np.asarray(INDICES)*DT,indices=np.asarray(INDICES,dtype=np.int64),
            x_edges=edges,y_edges=edges)
        if hashlib.sha256(controls.cpu().numpy().tobytes()).hexdigest()!=controls_before:
            raise RuntimeError('Display changed saved controls')
        report.update(status='COMPLETED',completed=True,controls_unchanged=True,
            files={n:hashlib.sha256((out/n).read_bytes()).hexdigest()
                   for n in ['length_series.npz','case_snapshots.npz']})
    except Exception:
        report.update(status='ERROR',traceback=traceback.format_exc())
        raise
    finally:
        torch.cuda.synchronize(controls.device)
        report['display_invocation_seconds']=time.monotonic()-started
        _write(out/'display_summary.json',report)
    return report
