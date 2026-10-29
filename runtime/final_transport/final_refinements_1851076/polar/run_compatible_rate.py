#!/usr/bin/env python3
"""Original fixed-control GPU transport, CPU FastPolarNorm, strict full-curve audit.

Fixed-control grid/time refinement only. No optimizer, control selection, flux repair or partial fit.
Imports frozen evaluation tools by unique file-module names, never marker utils.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import os
import signal
import sys
import time
import traceback

import numpy as np
import scipy
import scipy.sparse as sparse
from scipy.stats import linregress
import torch

from fast_polar_norm import FastPolarNorm
from compatible_polar_flux import compatible_face_velocities_torch, vertex_streamfunction, face_averages_from_vertices

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'eval_runtime'
M, NR, NPHI, T, R = 5000, 500, 500, 5.0, 0.5
SNAPSHOTS = (0, 1000, 2000, 3000, 4000, 5000)
CN_TOL, CN_MAXITER, NORM_EPS, NORM_TOL = 1e-10, 300, 1e-8, 1e-8
FROZEN = {
    'utils/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'utils/operators_polar.py': 'c7a7de8e483b099bc39cf40bc3225c8ac336f36556efe8da80f4d88ef4d4e3f1',
    'utils/util.py': '3dbb4098ad0f9a2115d7e33e41d97a56e203ce508e05dac46c80e459e4fac07f',
    'utils/tools_polar.py': 'cc760e26bc3cf66612be8e228119f88b2a802023e39810ae5f42acdfb246775d',
    'checked_polar_bicgstab.py': 'c11859947f1049d624e0d22387c64330b063b04c4bd9dce92f8a8ef8603fd5aa',
    'ima_mix_norm_polar.py': '490afdce596852e206d15d99328b5bdc836923cdb3ef590259b3bf97b0db6d93',
}


class BudgetStop(Exception):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_float': repr(value)}
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(safe(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(safe(value), allow_nan=False) + '\n')
        stream.flush()


def save_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def load_control(path, key='control'):
    path = Path(path).resolve()
    if path.suffix.lower() == '.npy':
        control = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive.files:
                raise ValueError('Control archive has no explicitly requested key: ' + key)
            control = archive[key].copy()
    if control.dtype != np.float64 or control.shape != (M, 2) or not np.isfinite(control).all():
        raise ValueError('Control must be finite float64 with exact shape (5000,2)')
    return np.ascontiguousarray(control)


def load_runtime():
    manifest_path = RUNTIME / 'SOURCE_MANIFEST.json'
    manifest = json.loads(manifest_path.read_text())
    for name, entry in manifest['files'].items():
        path = (RUNTIME / name).resolve()
        if not path.is_relative_to(RUNTIME.resolve()) or sha(path) != entry['sha256']:
            raise RuntimeError('Evaluation runtime manifest mismatch: ' + name)
    for name, digest in FROZEN.items():
        if sha(RUNTIME / name) != digest:
            raise RuntimeError('Original frozen source mismatch: ' + name)
    modules = []
    for label, name in (('geom', 'utils/tools_polar.py'), ('ops', 'utils/operators_polar.py'),
                        ('util', 'utils/util.py'), ('cn', 'checked_polar_bicgstab.py')):
        module_name = '_interface_rate_frozen_' + label
        if module_name in sys.modules:
            raise RuntimeError('Frozen rate runtime has already been imported: ' + module_name)
        spec = importlib.util.spec_from_file_location(module_name, RUNTIME / name)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        if Path(module.__file__).resolve() != (RUNTIME / name).resolve():
            raise RuntimeError('Unexpected evaluation dependency path: ' + name)
        modules.append(module)
    geom, ops, util, cn = modules
    return geom, ops, util, cn.checked_bicgstab(util.bicgstab), manifest


def advance(theta, c1, c2, A1, A2, factor, spmv, checked_cn):
    # Same expressions and operation order as frozen run_ima_unified.advance.
    th_old = theta.reshape(-1)
    rhs = th_old - factor * (c1 * spmv(A1, th_old) + c2 * spmv(A2, th_old))
    def matvec(x):
        return x + factor * (c1 * spmv(A1, x) + c2 * spmv(A2, x))
    x, _iters, _rel = checked_cn(matvec, rhs, x0=th_old, tol=1e-10, maxiter=300)
    return x.reshape(theta.shape)


def measure_cuda(fn):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    begin.record()
    result = fn()
    end.record()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start, begin.elapsed_time(end) / 1000.0


def observe_original(theta, eta_host, grid, matrix):
    """Observe the returned eta with original GPU grid/RHS/operator; do not repair it."""
    if eta_host.shape != (NR, NPHI) or eta_host.dtype != np.float64:
        raise ValueError('FastPolarNorm eta has unexpected shape/dtype')
    eta = torch.as_tensor(np.ascontiguousarray(eta_host), device=theta.device, dtype=torch.float64)
    area = grid['Area'].reshape(-1)
    f = theta.reshape(-1).clone()
    f = f - torch.sum(f * area) / torch.sum(area)
    e = eta.reshape(-1)
    residual = f - torch.sparse.mm(matrix, e.reshape(-1, 1)).reshape(-1)
    rhs_norm = float(torch.sqrt(torch.sum(f * f * area)))
    absolute = float(torch.sqrt(torch.sum(residual * residual * area)))
    relative = absolute / rhs_norm if rhs_norm else (0.0 if absolute == 0.0 else float('inf'))
    quadratic_tensor = torch.sum(e * f * area)
    quadratic = float(quadratic_tensor)
    fields_finite = all(bool(torch.isfinite(x).all()) for x in (theta, eta, f, residual, quadratic_tensor))
    value = float(torch.sqrt(quadratic_tensor)) if fields_finite and quadratic >= 0.0 else float('nan')
    passed = fields_finite and quadratic >= 0.0 and math.isfinite(relative) and relative <= NORM_TOL
    diagnostics = dict(passed=passed, all_fields_finite=fields_finite,
        true_relative_weighted=relative, true_absolute_weighted=absolute,
        rhs_weighted_norm=rhs_norm, quadratic=quadratic,
        theta_weighted_mean=float(torch.sum(theta.reshape(-1) * area) / torch.sum(area)),
        eta_weighted_mean=float(torch.sum(e * area) / torch.sum(area)),
        residual_tolerance=NORM_TOL, eta_repaired_by_observer=False,
        scope='Original frozen GPU grid/operator and independently reconstructed original RHS; no clamp')
    return value, diagnostics, eta, f.reshape(theta.shape)


def full_fit(times, values, verified):
    if len(times) != M + 1 or len(values) != M + 1:
        raise ValueError('Partial fits are prohibited')
    if not np.isfinite(times).all() or times[0] != 0.0 or times[-1] != T or not np.all(np.diff(times) > 0):
        raise ValueError('Full fit requires the complete increasing [0,5] time grid')
    if not np.isfinite(values).all() or not np.all(values > 0.0):
        return None
    fit = linregress(times, np.log(values))
    return dict(first_frame=0, last_frame=M, points=M + 1, interval=[0.0, T],
        rate=-float(fit.slope), slope=float(fit.slope), intercept=float(fit.intercept),
        R_squared=float(fit.rvalue ** 2), verified=bool(verified),
        qualification='VERIFIED_FULL_CURVE' if verified else 'DIAGNOSTIC_UNVERIFIED_FULL_CURVE',
        curve='Original GPU area inner product of FastPolarNorm returned eta and original mean-free RHS')


@torch.no_grad()
def main():
    global NR, NPHI
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True, help='NPZ with explicit control key, or float64 NPY')
    parser.add_argument('--control-key', default='control')
    parser.add_argument('--out', type=Path, required=True, help='New output directory; existing directories are refused')
    parser.add_argument('--label', default='fixed_control')
    parser.add_argument('--grid', type=int, choices=(500,1000), default=500)
    parser.add_argument('--time-factor', type=int, choices=(1,2), default=1)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--budget', type=float, default=80000.0)
    args = parser.parse_args()
    from supplement_guard import require_case
    require_case('polar', args.label, args.grid, args.time_factor, args.control)
    NR = NPHI = args.grid
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error('--budget must be positive and finite')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    interrupted = {'signal': None}
    def stop(signum, _frame):
        interrupted['signal'] = signum
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    def check():
        if interrupted['signal'] is not None or time.perf_counter() - started >= args.budget:
            raise BudgetStop('Signal or wall-time budget reached')

    record = dict(status='STARTING', completed=False, verified=False, label=args.label,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), control_path=str(args.control.resolve()),
        control_key=args.control_key, wrapper_sha256=sha(__file__), fast_norm_sha256=sha(HERE / 'fast_polar_norm.py'),
        torch_version=torch.__version__, numpy_version=np.__version__, scipy_version=scipy.__version__,
        cuda_version=torch.version.cuda, budget_seconds=args.budget,
        dimensions=dict(Nr=NR, Nphi=NPHI, R=R, T=T, steps=M, dt=T/M, dtype='float64'),
        refinement=dict(time_factor=args.time_factor, original_macro_steps=M, actual_cn_steps=M*args.time_factor, same_control_each_half_step=True, macro_sampling_unchanged=True),
        new_optimizer_calls=0, new_gradient_calls=0, new_adjoint_calls=0,
        initial_scalar='tanh(R*sin(Phi)/0.01)', controls='u[k] without interpolation or rescaling',
        advection_policy='Compatible shared-vertex streamfunction fluxes; original central assembly and CN unchanged',
        flux_adapter_sha256=sha(HERE/'compatible_polar_flux.py'), flux_quadrature_order=32,
        candidate_manifest_sha256=sha(HERE/'SOURCE_MANIFEST.json'), transform_manifest_sha256=sha(HERE/'TRANSFORM_MANIFEST.json'),
        transport=dict(tolerance=CN_TOL, maxiter=CN_MAXITER, x0='theta_old', equation='Original frozen CN'),
        norm=dict(eps=NORM_EPS, residual_tolerance=NORM_TOL, solver='CPU FastPolarNorm',
                  primary_value='Original GPU area inner product; returned eta is not altered',
                  every_frame_requires='FastPolarNorm.passed AND original GPU true residual guard'),
        predeclared_snapshots=list(SNAPSHOTS), fit_interval=[0.0, T], partial_fits_prohibited=True,
        cn_calls_attempted=0, cn_calls_completed=0, norm_calls_attempted=0, norm_calls_returned=0,
        norm_failure_frames=[], last_state_frame=None, last_state_time=None, last_state_completed_substeps=0, failed_norm_policy='Retain diagnostics/fields and stop; no valid rate',
        failed_transport_policy='Retain failure/restart fields and stop; no partial fit')
    history = []
    theta = eta_host = theta_host = None
    frame = None
    def history_arrays():
        return dict(frame=np.asarray([r['frame'] for r in history], dtype=np.int64),
            time=np.asarray([r['time'] for r in history], dtype=np.float64),
            mix_norm=np.asarray([r.get('mix_norm', np.nan) for r in history], dtype=np.float64),
            fast_mix_norm=np.asarray([r.get('fast_mix_norm', np.nan) for r in history], dtype=np.float64),
            passed=np.asarray([r.get('passed', False) for r in history], dtype=bool),
            original_gpu_weighted_residual=np.asarray([r.get('original_gpu', {}).get('true_relative_weighted', np.nan) for r in history]),
            norm_cpu_seconds=np.asarray([r.get('norm_cpu_seconds', np.nan) for r in history]),
            theta_transfer_seconds=np.asarray([r.get('theta_transfer_seconds', np.nan) for r in history]))
    def checkpoint():
        record.update(elapsed_seconds=time.perf_counter() - started, norm_frames_recorded=len(history),
                      norm_failure_count=len(record['norm_failure_frames']), signal=interrupted['signal'])
        if torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            record['gpu_memory'] = dict(free_bytes=free, total_bytes=total,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        write_json(out / 'summary.json', record)
        save_npz(out / 'curve_partial.npz', **history_arrays())
    def host_fields(fields):
        return {name: value.detach().cpu().numpy() for name, value in fields.items() if isinstance(value, torch.Tensor)}

    checkpoint()
    try:
        check()
        if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
            raise RuntimeError('An allocated CUDA GPU is required; no CPU transport fallback')
        torch.cuda.set_device(args.device)
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        props = torch.cuda.get_device_properties(args.device)
        if 'A100' not in props.name:
            raise RuntimeError('Allocated A100 required')
        record['gpu'] = dict(name=props.name, capability=list(torch.cuda.get_device_capability(args.device)), total_memory=props.total_memory)
        geom, ops, util, checked_cn, manifest = load_runtime()
        record['evaluation_source_manifest_sha256'] = sha(RUNTIME / 'SOURCE_MANIFEST.json')
        record['original_source_manifest_sha256'] = sha(RUNTIME / 'original_source_manifest.json')
        write_json(out / 'evaluation_source_manifest.json', manifest)
        record['control_file_sha256'] = sha(args.control)
        declared=json.loads((HERE/'INPUTS.json').read_text())
        if args.label not in declared:
            raise ValueError('Only predeclared returned/initial controls are permitted')
        pins=declared[args.label]
        if sha(args.control)!=pins['control_file_sha256']:
            raise ValueError('Selected control file hash mismatch')
        source_manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
        for name,item in source_manifest['files'].items():
            target=(HERE/name).resolve()
            if not target.is_relative_to(HERE.resolve()) or sha(target)!=item['sha256']:
                raise RuntimeError('Candidate source/input manifest mismatch: '+name)
        controls = load_control(args.control, args.control_key)
        if hashlib.sha256(controls.tobytes()).hexdigest()!=pins['control_values_sha256']:
            raise ValueError('Selected control value hash mismatch')
        record['control_values_sha256'] = hashlib.sha256(controls.tobytes(order='C')).hexdigest()
        control_gpu = torch.as_tensor(controls, device='cuda', dtype=torch.float64)
        setup_start = time.perf_counter()
        grid, times_gpu, _, _ = geom.initialize_polar(R, NR, NPHI, T, M, M, 'cuda', 'init1')
        times = times_gpu.cpu().numpy()
        save_npz(out / 'grid_and_controls.npz', control=controls, time=times,
                 **{name: grid[name].cpu().numpy() for name in ('R', 'Phi', 'Area', 'r_faces')},
                 dr=grid['dr'], dphi=grid['dphi'])
        bv1, bp1, trace1 = compatible_face_velocities_torch(grid,1)
        bv2, bp2, trace2 = compatible_face_velocities_torch(grid,2)
        sparse_A1=ops.get_advection_matrix_sparse(grid,bv1,bp1).tocsc()
        sparse_A2=ops.get_advection_matrix_sparse(grid,bv2,bp2).tocsc()
        A1 = util.scipy_sparse_to_torch_coo(sparse_A1, device='cuda', dtype=torch.float64).coalesce()
        A2 = util.scipy_sparse_to_torch_coo(sparse_A2, device='cuda', dtype=torch.float64).coalesce()
        for basis in (1,2):
            psi,trace=vertex_streamfunction(grid,basis)
            vr,vp,fr,fp=face_averages_from_vertices(grid,psi)
            save_npz(out/f'vertex_flux_basis{basis}.npz',psi=psi,vr=vr,vphi=vp,radial_flux=fr,angular_flux=fp)
        record['flux_trace_diagnostics']=[trace1,trace2]
        area_flat=grid['Area'].reshape(-1)
        one=torch.ones(NR*NPHI,device='cuda',dtype=torch.float64)
        A1one,A2one=util.spmv(A1,one),util.spmv(A2,one)
        mass_columns=[np.asarray(a.T@area_flat.cpu().numpy()).ravel() for a in (sparse_A1,sparse_A2)]
        mass_column_norms=[float(np.linalg.norm(a)) for a in mass_columns]
        area_l2=float(torch.linalg.vector_norm(area_flat))
        record['flux_algebra']={}
        for name,a,ao in [('A1',sparse_A1,A1one),('A2',sparse_A2,A2one)]:
            rowscale=np.asarray(abs(a).sum(axis=1)).ravel()
            arith=float(np.max(np.abs(ao.cpu().numpy())/(np.finfo(float).eps*np.maximum(1,rowscale))))
            weighted=sparse.diags(area_flat.cpu().numpy())@a
            skew=weighted+weighted.T
            stats=dict(max_abs_A_one=float(torch.max(torch.abs(ao))),roundoff_units=arith,
                max_abs_mass_column=float(np.max(np.abs(a.T@area_flat.cpu().numpy()))),
                max_abs_weighted_skew=float(np.max(np.abs(skew.data))) if skew.nnz else 0.)
            record['flux_algebra'][name]=stats
            if arith>64:raise RuntimeError('Compatible flux constant gate failed: '+name)
        original_sparse = -ops.get_laplacian_matrix_sparse(grid) + NORM_EPS * sparse.eye(NR*NPHI, format='csc')
        original_matrix = util.scipy_sparse_to_torch_coo(original_sparse, device='cuda', dtype=torch.float64).coalesce()
        for name, matrix in (('A1', A1), ('A2', A2), ('norm_operator', original_matrix)):
            matrix = matrix.coalesce()
            save_npz(out / ('actual_' + name + '.npz'), indices=matrix.indices().cpu().numpy(),
                     values=matrix.values().cpu().numpy(), shape=np.asarray(matrix.shape))
        solver = FastPolarNorm(NR, NPHI, R=R, eps=NORM_EPS, residual_tolerance=NORM_TOL)
        difference = solver.original_matrix - original_sparse
        area_host = grid['Area'].cpu().numpy()
        record['fast_original_grid_comparison'] = dict(matrix_max_abs_difference=float(np.max(np.abs(difference.data))) if difference.nnz else 0.0,
            area_max_abs_difference=float(np.max(np.abs(solver.area - area_host))),
            qualification='Diagnostic only; every returned eta is additionally tested against the original GPU matrix/RHS')
        theta = torch.tanh((grid['R'] * torch.sin(grid['Phi'])) / .01)
        factor = .5 * (times_gpu[1] - times_gpu[0]).item()
        effective_factor = factor / args.time_factor
        torch.cuda.synchronize()
        record.update(status='RUNNING', setup_seconds=time.perf_counter() - setup_start, last_state_frame=0, last_state_time=0.)
        checkpoint()

        for frame in range(M + 1):
            check()
            record['norm_calls_attempted'] += 1
            row = dict(frame=frame, time=float(times[frame]), passed=False, mix_norm=float('nan'), fast_mix_norm=float('nan'))
            eta_host = None
            start = time.perf_counter()
            theta_host = theta.detach().cpu().numpy()
            row['theta_transfer_seconds'] = time.perf_counter() - start
            row['scalar_mass'] = float(np.sum(theta_host*area_host))
            row['scalar_L2_squared'] = float(np.sum(theta_host*theta_host*area_host))
            row['scalar_min'] = float(np.min(theta_host))
            row['scalar_max'] = float(np.max(theta_host))
            original_rhs = None
            solve_start = time.perf_counter()
            try:
                eta_host, fast_value, fast_diag = solver.solve(theta_host)
                row['norm_cpu_seconds'] = time.perf_counter() - solve_start
                record['norm_calls_returned'] += 1
                row.update(fast_mix_norm=float(fast_value), fast_solver=fast_diag)
                (value, external, _eta_gpu, original_rhs), host_seconds, cuda_seconds = measure_cuda(
                    lambda: observe_original(theta, eta_host, grid, original_matrix))
                row.update(mix_norm=value, original_gpu=external, original_check_host_seconds=host_seconds,
                    original_check_cuda_event_seconds=cuda_seconds,
                    passed=bool(fast_diag.get('passed', False)) and external['passed'],
                    fast_vs_original_gpu_norm_relative_difference=abs(float(fast_value)-value)/max(abs(value),1e-300))
            except Exception as exc:
                row.setdefault('norm_cpu_seconds', time.perf_counter() - solve_start)
                row.update(norm_exception=repr(exc), norm_traceback=traceback.format_exc(), passed=False)
            history.append(row)
            fields = dict(theta=theta_host, frame=frame, time=float(times[frame]),
                          mix_norm=row['mix_norm'], fast_mix_norm=row['fast_mix_norm'], passed=row['passed'])
            if eta_host is not None:
                fields['eta'] = eta_host
            if original_rhs is not None:
                fields['original_rhs'] = original_rhs.detach().cpu().numpy() if (not row['passed'] or frame in SNAPSHOTS) else None
                if fields['original_rhs'] is None:
                    del fields['original_rhs']
            if not row['passed']:
                record['norm_failure_frames'].append(frame)
                row['failure_fields'] = 'norm_failure_%05d.npz' % frame
                save_npz(out / row['failure_fields'], **fields)
            if frame in SNAPSHOTS:
                save_npz(out / ('snapshot_%05d.npz' % frame), **fields)
            append_json(out / 'norm_solves.jsonl', row)
            if frame % 100 == 0 or not row['passed']:
                checkpoint()
                print(json.dumps(safe(dict(label=args.label, frame=frame, mix_norm=row['mix_norm'],
                    passed=row['passed'], failures=len(record['norm_failure_frames'])))), flush=True)
            if not row['passed']:
                raise RuntimeError('Strict original norm residual guard failed; compatible-flux evaluation stops without fitting')
            if frame == M:
                continue
            check()
            for substep in range(args.time_factor):
                record['cn_calls_attempted'] += 1
                cn_row = dict(step=frame, substep=substep, time_factor=args.time_factor, factor=effective_factor, time_start=float(times[frame])+substep*(T/M/args.time_factor), time_end=float(times[frame])+(substep+1)*(T/M/args.time_factor), completed=False)
                cn_started = time.perf_counter()
                next_theta = None
                try:
                    next_theta, host_seconds, cuda_seconds = measure_cuda(lambda: advance(theta,
                        control_gpu[frame,0], control_gpu[frame,1], A1, A2, factor / args.time_factor, util.spmv, checked_cn))
                    info = checked_cn.last_diagnostics
                    if not info.get('completed', False) or info.get('status') != 'SOLVED_TRUE_RESIDUAL':
                        raise RuntimeError('Checked CN returned without a strict completed guard')
                    mass_before=float(torch.sum(theta.reshape(-1)*area_flat))
                    mass_after=float(torch.sum(next_theta.reshape(-1)*area_flat))
                    constant_operator=control_gpu[frame,0]*A1one+control_gpu[frame,1]*A2one
                    constant_residual=float(2*effective_factor*torch.linalg.vector_norm(constant_operator))
                    continuum_mass_defect=(abs(float(controls[frame,0]))*mass_column_norms[0]
                                          +abs(float(controls[frame,1]))*mass_column_norms[1])
                    theta_sum_norm=float(torch.linalg.vector_norm((theta+next_theta).reshape(-1)))
                    mass_roundoff=128*np.finfo(float).eps*float(torch.sum(area_flat*(torch.abs(theta.reshape(-1))+torch.abs(next_theta.reshape(-1)))))
                    mass_bound=area_l2*info['actual_absolute_residual']+effective_factor*continuum_mass_defect*theta_sum_norm+mass_roundoff
                    cn_row.update(completed=True, cn_host_seconds=host_seconds, cn_cuda_event_seconds=cuda_seconds, diagnostics=info,
                        mass_before=mass_before,mass_after=mass_after,mass_change=mass_after-mass_before,
                        mass_balance_arithmetic_and_solve_bound=mass_bound,
                        mass_balance_passed=abs(mass_after-mass_before)<=mass_bound,
                        constant_CN_equation_residual_l2=constant_residual,
                        constant_operator_max_abs=float(torch.max(torch.abs(constant_operator))),
                        constant_check_scope='Algebraic CN equation at theta=1, no extra transported constant solve')
                    if not cn_row['mass_balance_passed']:
                        raise RuntimeError('Observed mass increment exceeds residual/roundoff balance')
                    if frame+1 in SNAPSHOTS:
                        oldflat=theta.reshape(-1)
                        cn_rhs=oldflat-effective_factor*(control_gpu[frame,0]*util.spmv(A1,oldflat)+control_gpu[frame,1]*util.spmv(A2,oldflat))
                        save_npz(out/f'cn_equation_{frame+1:05d}_{substep:02d}.npz',theta_old=theta.cpu().numpy(),
                            theta_next=next_theta.cpu().numpy(),rhs=cn_rhs.cpu().numpy().reshape(theta.shape),
                            control=controls[frame],factor=effective_factor,macro_frame=frame,substep=substep,time_factor=args.time_factor,time_start=cn_row['time_start'],time_end=cn_row['time_end'])
                    theta = next_theta
                    record['cn_calls_completed'] += 1
                    record['last_state_frame'] = frame + 1 if substep + 1 == args.time_factor else frame
                    record['last_completed_substep'] = substep
                    record['last_state_time'] = float(times[frame]) + (substep+1)*(T/M/args.time_factor)
                    record['last_state_completed_substeps'] = record['cn_calls_completed']
                except BaseException as exc:
                    cn_row.update(completed=False, exception=repr(exc), elapsed_seconds=time.perf_counter()-cn_started,
                                  diagnostics=getattr(exc, 'diagnostics', getattr(checked_cn, 'last_diagnostics', None)))
                    append_json(out / 'transport_solves.jsonl', cn_row)
                    failed = getattr(exc, 'finite_fields', {}) or getattr(checked_cn, 'last_failed_fields', {})
                    failure_fields=host_fields(failed)
                    if next_theta is not None:
                        oldflat=theta.reshape(-1)
                        actual_rhs=oldflat-effective_factor*(control_gpu[frame,0]*util.spmv(A1,oldflat)+control_gpu[frame,1]*util.spmv(A2,oldflat))
                        failure_fields.update(theta_next=next_theta.detach().cpu().numpy(),
                            actual_cn_rhs=actual_rhs.detach().cpu().numpy().reshape(theta.shape),
                            control=controls[frame],factor=effective_factor,
                            attempted_new_time=cn_row['time_end'],cn_solve_returned=True)
                    else:
                        failure_fields['cn_solve_returned']=False
                    save_npz(out / ('cn_failure_%05d_%02d.npz' % (frame, substep)), theta_old=theta.detach().cpu().numpy(), old_time=record['last_state_time'], macro_frame=frame, failed_substep=substep, time_factor=args.time_factor, **failure_fields)
                    raise
                finally:
                    for index, saved in enumerate(getattr(checked_cn, 'last_restart_fields', [])):
                        save_npz(out / ('cn_restart_%05d_%02d_%02d.npz' % (frame,substep,index)), **host_fields(saved))
                append_json(out / 'transport_solves.jsonl', cn_row)
        if len(history) != M + 1 or record['cn_calls_completed'] != M * args.time_factor:
            raise RuntimeError('Incomplete trajectory; partial fits prohibited')
        arrays = history_arrays()
        verified = not record['norm_failure_frames'] and record['norm_calls_returned'] == M + 1 and bool(arrays['passed'].all())
        fitted = full_fit(arrays['time'], arrays['mix_norm'], verified) if verified else None
        if fitted is None:
            verified = False
            record['fit_status'] = 'NO_FIT_NONFINITE_OR_NONPOSITIVE_COMPLETE_CURVE'
        else:
            record['fit_status'] = 'FULL_INTERVAL_ONLY'
            record['rate_full_primary'] = fitted
        save_npz(out / 'complete_history.npz', **arrays)
        record.update(completed=True, verified=verified, status='COMPLETE_VERIFIED' if verified else 'COMPLETE_UNVERIFIED')
    except BaseException as exc:
        record.update(status='RESOURCE_STOP_UNVERIFIED' if isinstance(exc, BudgetStop) else 'FAILED_UNVERIFIED',
            verified=False, exception=repr(exc), traceback=traceback.format_exc())
        if theta is not None:
            save_npz(out / 'last_transport_state.npz', theta=theta.detach().cpu().numpy(),
                     frame=record['last_state_frame'], time=record['last_state_time'], completed_substeps=record['last_state_completed_substeps'], time_factor=args.time_factor)
    finally:
        checkpoint()
        write_json(out/'RETURN_INVENTORY.json',dict(slurm_job_id=record['slurm_job_id'],
            wrapper_sha256=record['wrapper_sha256'],files={str(p.relative_to(out)):sha(p)
            for p in sorted(out.rglob('*')) if p.is_file() and p.name!='RETURN_INVENTORY.json'}))
    return 0 if record['status'] == 'COMPLETE_VERIFIED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
