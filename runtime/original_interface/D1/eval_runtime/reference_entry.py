#!/usr/bin/env python3
"""Fixed controls, unchanged IMA display norm, checked original CN; no optimizer.

One new output directory per invocation. Cached suffixes are read, never evolved.
All residual checks observe returned IMA outputs and never alter its solve.
"""
import argparse
import datetime
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
M, NR, NPHI, T = 5000, 500, 500, 5.0
SNAPSHOTS = (0, 1000, 2000, 3000, 4000, 5000)
FROZEN = {
    'ima_mix_norm_polar.py': '490afdce596852e206d15d99328b5bdc836923cdb3ef590259b3bf97b0db6d93',
    'utils/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'utils/operators_polar.py': 'c7a7de8e483b099bc39cf40bc3225c8ac336f36556efe8da80f4d88ef4d4e3f1',
    'utils/util.py': '3dbb4098ad0f9a2115d7e33e41d97a56e203ce508e05dac46c80e459e4fac07f',
    'utils/tools_polar.py': 'cc760e26bc3cf66612be8e228119f88b2a802023e39810ae5f42acdfb246775d',
    'checked_polar_bicgstab.py': 'c11859947f1049d624e0d22387c64330b063b04c4bd9dce92f8a8ef8603fd5aa',
}


class BudgetStop(BaseException):
    """End the entire invocation after preserving available outputs."""


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe(x):
    if isinstance(x, float) and not math.isfinite(x):
        return {'nonfinite': repr(x)}
    if isinstance(x, dict):
        return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [safe(v) for v in x]
    return x


def write_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(safe(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def append_json(path, value):
    with path.open('a') as f:
        f.write(json.dumps(safe(value), ensure_ascii=False, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())


def save_npz(np, path, **arrays):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def bits_equal(np, a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes(order='C') == b.tobytes(order='C')


def local_path(name):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError('Stage paths must be relative strings')
    p = (ROOT / name).resolve()
    if not p.is_relative_to(ROOT) or p == ROOT or not p.is_file():
        raise ValueError('Missing/outside-stage input: ' + name)
    return p


def verify_stage():
    manifest = json.loads((ROOT / 'source_manifest.json').read_text())
    hashes = manifest['sha256']
    if not isinstance(hashes, dict):
        raise ValueError('source_manifest.sha256 must be an object')
    for name, digest in hashes.items():
        if not re.fullmatch('[0-9a-f]{64}', digest) or sha(local_path(name)) != digest:
            raise RuntimeError('Source/input SHA mismatch: ' + name)
    required = set(FROZEN) | {'run_ima_unified.py', 'case_bindings.json'}
    required |= {str(p.relative_to(ROOT)) for p in ROOT.rglob('*.py')}
    bindings = json.loads((ROOT / 'case_bindings.json').read_text())
    cases = bindings['cases']
    if not isinstance(cases, list) or not cases or len({c['id'] for c in cases}) != len(cases):
        raise ValueError('A nonempty list of distinct prebound cases is required')
    for c in cases:
        if not re.fullmatch('[A-Za-z0-9_-]+', c['id']):
            raise ValueError('Unsafe case id')
        if c['mode'] not in ('stream_cn', 'cached_suffix', 'archived_theta'):
            raise ValueError('Unknown mode')
        for k in ('control_file', 'grid_file', 'reference_operator_file'):
            local_path(c[k]); required.add(c[k])
        advection_files = c.get('advection_operator_files')
        if advection_files is not None:
            if set(advection_files) != {'A1', 'A2'}:
                raise ValueError('Advection binding requires both A1 and A2')
            for name in advection_files.values():
                local_path(name); required.add(name)
        if c['mode'] == 'cached_suffix' and advection_files is None:
            raise ValueError('Cached Sobolev prefix requires original saved A1/A2 bindings')
        if c.get('reference_history_file'):
            local_path(c['reference_history_file']); required.add(c['reference_history_file'])
        anchors = c['anchors']
        frames = [a['frame'] for a in anchors]
        if (any(type(k) is not int or k < 0 or k > M for k in frames)
                or len(frames) != len(set(frames)) or not set(SNAPSHOTS).issubset(frames)):
            raise ValueError('Anchors must include each predeclared snapshot, with unique integer indices')
        for a in anchors:
            local_path(a['file']); required.add(a['file'])
        cache = c.get('external_cache')
        archive = c.get('external_archive')
        if c['mode'] == 'cached_suffix':
            if not cache or not Path(cache['remote_path']).is_absolute():
                raise ValueError('Cached suffix requires an absolute compute-node path')
            if (type(cache['start_index']) is not int or not 0 <= cache['start_index'] <= M
                    or cache['end_index'] != M or cache.get('key', 'theta_suffix') != 'theta_suffix'
                    or not re.fullmatch('[0-9a-f]{64}', cache['sha256'])):
                raise ValueError('Invalid cache bounds/key/SHA')
        elif cache is not None:
            raise ValueError('Only cached_suffix may consume an external cache')
        if c['mode'] == 'archived_theta':
            if (not archive or not Path(archive['remote_path']).is_absolute()
                    or archive.get('key', 'theta') != 'theta'
                    or type(archive['size_bytes']) is not int or archive['size_bytes'] <= 0
                    or c.get('role') != 'manuscript_old_control_norm_reevaluation'
                    or c.get('reference_history_kind') != 'ORIGINAL_CG_800_HISTORY'
                    or c.get('historical_transport_accuracy') != 'NOT_RECERTIFIED_NO_NEW_CN'
                    or advection_files is not None):
                raise ValueError('Invalid manuscript archived-theta identity/role binding')
            inventory = archive['zip_inventory']
            if (not isinstance(inventory, list) or not inventory
                    or len({r['name'] for r in inventory}) != len(inventory)):
                raise ValueError('ZIP inventory must list unique historical members')
            for row in inventory:
                if (set(row) != {'name', 'size', 'compressed_size', 'crc32'}
                        or type(row['size']) is not int or type(row['compressed_size']) is not int
                        or row['size'] < 0 or row['compressed_size'] < 0
                        or not re.fullmatch('[0-9a-f]{8}', row['crc32'])):
                    raise ValueError('Invalid historical ZIP member inventory row')
            small = archive['small_member_sha256']
            if (set(small) != {'u1.npy', 'u2.npy', 'R.npy', 'Phi.npy', 't.npy', 'mix_norm.npy'}
                    or any(not re.fullmatch('[0-9a-f]{64}', v) for v in small.values())
                    or not (set(small) | {'theta.npy'}).issubset({r['name'] for r in inventory})):
                raise ValueError('Archived small-member SHA bindings are incomplete')
            if any('sha256' in key for key in archive if key != 'small_member_sha256'):
                raise ValueError('No historical whole-file SHA is available for this archive')
            members = c['archive_member_files']
            if set(members) != set(small):
                raise ValueError('All original small NPY members must be frozen locally')
            for member, name in members.items():
                required.add(name)
                if sha(local_path(name)) != small[member]:
                    raise ValueError('Local original NPY member differs from archived binding: ' + member)
        elif archive is not None:
            raise ValueError('Only archived_theta may consume an external archive')
    if not required.issubset(hashes):
        raise RuntimeError('Unbound source/input files: ' + repr(sorted(required - hashes.keys())))
    for name, digest in FROZEN.items():
        if hashes[name] != digest:
            raise RuntimeError('Protected original source identity mismatch: ' + name)
    return bindings, sha(ROOT / 'source_manifest.json')


class CachedSuffix:
    """Hash the same open archive, then stream its C-order NPY frames without an 8 GB allocation."""
    def __init__(self, np, binding, check):
        self.np, self.binding = np, binding
        self.file = Path(binding['remote_path']).open('rb')
        self.zip = self.member = None
        try:
            self.stat = os.fstat(self.file.fileno())
            h = hashlib.sha256()
            for block in iter(lambda: self.file.read(1024 * 1024), b''):
                check(); h.update(block)
            if h.hexdigest() != binding['sha256']:
                raise RuntimeError('External cache full-file SHA mismatch')
            self.file.seek(0)
            self.zip = zipfile.ZipFile(self.file)
            self.member = self.zip.open(binding.get('key', 'theta_suffix') + '.npy')
            version = np.lib.format.read_magic(self.member)
            if version == (1, 0):
                shape, order, dtype = np.lib.format.read_array_header_1_0(self.member)
            elif version == (2, 0):
                shape, order, dtype = np.lib.format.read_array_header_2_0(self.member)
            else:
                raise ValueError('Unsupported NPY header version')
            self.count = M - binding['start_index'] + 1
            if shape != (self.count, NR, NPHI) or order or dtype != np.dtype('float64'):
                raise ValueError('Cache theta_suffix shape/dtype/order mismatch')
            self.read_count = 0
        except BaseException:
            self.close(); raise

    def next(self):
        if self.read_count >= self.count:
            raise RuntimeError('Read past cached suffix')
        raw = self.member.read(NR * NPHI * 8)
        if len(raw) != NR * NPHI * 8:
            raise RuntimeError('Truncated cached field')
        self.read_count += 1
        return self.np.frombuffer(raw, dtype=self.np.float64).reshape(NR, NPHI).copy()

    def finish(self):
        if self.read_count != self.count or self.member.read(1):
            raise RuntimeError('Incomplete/extra cached suffix data')
        now = os.fstat(self.file.fileno())
        if (now.st_size, now.st_mtime_ns, now.st_ino) != (self.stat.st_size, self.stat.st_mtime_ns, self.stat.st_ino):
            raise RuntimeError('External cache changed while reading')

    def close(self):
        for obj in (self.member, self.zip, self.file):
            if obj is not None:
                obj.close()


class ArchivedTheta(CachedSuffix):
    """Read historical full theta; whole-file SHA is a new observation, not an old binding."""
    def __init__(self, np, binding, check):
        self.np, self.binding = np, binding
        self.file = Path(binding['remote_path']).open('rb')
        self.zip = self.member = None
        self.identity = dict(whole_file_sha256_scope='OBSERVED_ONLY_AT_THIS_RUN_NOT_HISTORICAL_SHA',
            bound_mtime=binding.get('mtime_observed'), zip_inventory_verified=False,
            small_member_sha256_verified=False, theta_member='theta.npy',
            theta_crc_validated_to_eof=False, fstat_unchanged_after_stream=False, frames_read=0)
        try:
            self.stat = os.fstat(self.file.fileno())
            if self.stat.st_size != binding['size_bytes']:
                raise RuntimeError('Historical archive file size mismatch')
            h = hashlib.sha256()
            for block in iter(lambda: self.file.read(1024 * 1024), b''):
                check(); h.update(block)
            self.identity.update(whole_file_sha256_observed=h.hexdigest(),
                                 observed_size_bytes=self.stat.st_size, observed_mtime_ns=self.stat.st_mtime_ns,
                                 fstat_before=dict(size=self.stat.st_size, mtime_ns=self.stat.st_mtime_ns,
                                                   inode=self.stat.st_ino, device=self.stat.st_dev))
            self.file.seek(0)
            self.zip = zipfile.ZipFile(self.file)
            inventory = [dict(name=z.filename, size=z.file_size, compressed_size=z.compress_size,
                              crc32='%08x' % z.CRC) for z in self.zip.infolist()]
            self.identity['observed_zip_inventory'] = inventory
            if inventory != binding['zip_inventory']:
                raise RuntimeError('Historical archive ZIP inventory mismatch')
            self.identity['zip_inventory_verified'] = True
            self.small_arrays = {}
            observed = {}
            for member, expected in binding['small_member_sha256'].items():
                check()
                raw = self.zip.read(member)  # Reading each member to EOF also checks its ZIP CRC.
                observed[member] = hashlib.sha256(raw).hexdigest()
                if observed[member] != expected:
                    raise RuntimeError('Historical archive small NPY SHA mismatch: ' + member)
                self.small_arrays[member] = np.load(io.BytesIO(raw), allow_pickle=False)
            self.identity.update(small_member_sha256_observed=observed, small_member_sha256_verified=True)
            self.member = self.zip.open('theta.npy')
            version = np.lib.format.read_magic(self.member)
            if version == (1, 0):
                shape, order, dtype = np.lib.format.read_array_header_1_0(self.member)
            elif version == (2, 0):
                shape, order, dtype = np.lib.format.read_array_header_2_0(self.member)
            else:
                raise ValueError('Unsupported archived theta NPY header version')
            self.count, self.read_count = M + 1, 0
            if shape != (self.count, NR, NPHI) or order or dtype != np.dtype('float64'):
                raise ValueError('Historical theta shape/dtype/order mismatch')
            self.identity.update(theta_shape=list(shape), theta_dtype=dtype.str)
        except BaseException as exc:
            exc.archive_identity = self.identity
            self.close(); raise

    def next(self):
        frame = super().next()
        self.identity['frames_read'] = self.read_count
        return frame

    def finish(self):
        super().finish()  # EOF checks theta ZIP CRC; fstat proves unchanged size/mtime/inode.
        after = os.fstat(self.file.fileno())
        self.identity.update(theta_crc_validated_to_eof=True, fstat_unchanged_after_stream=True,
                             frames_read=self.read_count,
                             fstat_after=dict(size=after.st_size, mtime_ns=after.st_mtime_ns,
                                              inode=after.st_ino, device=after.st_dev))


def load_runtime():
    if not re.fullmatch(r'\d+', os.environ.get('SLURM_JOB_ID', '')):
        raise RuntimeError('Production requires a single allocated Slurm job')
    result = subprocess.run(['scontrol', 'show', 'job', os.environ['SLURM_JOB_ID'], '-o'],
                            check=True, text=True, capture_output=True, timeout=20)
    limit = re.search(r'\bTimeLimit=(\S+)', result.stdout)
    if not limit or limit.group(1) not in ('1-00:00:00', '24:00:00'):
        raise RuntimeError('Slurm must enforce the declared 24-hour limit')
    import numpy as np
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or 'A100' not in torch.cuda.get_device_name(0)):
        raise RuntimeError('Exactly one visible A100 CUDA device required; no CPU fallback')
    torch.set_grad_enabled(False)
    sys.path.insert(0, str(ROOT))
    import utils.tools_polar as geom
    import utils.operators_polar as ops
    import utils.util as util
    import checked_polar_bicgstab as cn
    for module, name in ((geom, 'utils/tools_polar.py'), (ops, 'utils/operators_polar.py'),
                         (util, 'utils/util.py'), (cn, 'checked_polar_bicgstab.py')):
        if Path(module.__file__).resolve() != ROOT / name or sha(module.__file__) != FROZEN[name]:
            raise RuntimeError('Unexpected resolved dependency: ' + name)
    spec = importlib.util.spec_from_file_location('frozen_ima_display_norm', ROOT / 'ima_mix_norm_polar.py')
    ima = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ima)
    return np, torch, geom, ops, util, cn.checked_bicgstab(util.bicgstab), ima.MixNormPolar, result.stdout


def advance(theta, c1, c2, A1, A2, factor, spmv, checked_cn):
    # Original run_fixed_control advance expressions; observer changes are outside this function.
    th_old = theta.reshape(-1)
    rhs = th_old - factor * (c1 * spmv(A1, th_old) + c2 * spmv(A2, th_old))
    def matvec(x):
        return x + factor * (c1 * spmv(A1, x) + c2 * spmv(A2, x))
    x, _iters, _rel = checked_cn(matvec, rhs, x0=th_old, tol=1e-10, maxiter=300)
    return x.reshape(theta.shape)


def measure(torch, fn):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); started = time.perf_counter(); begin.record()
    value = fn()
    end.record(); torch.cuda.synchronize()
    return value, time.perf_counter() - started, begin.elapsed_time(end) / 1000.0


def observe(torch, theta, eta, norm, grid, A):
    # External reconstruction, never a captured pre-gauge field or solver stopping residual.
    f = theta.reshape(-1).clone()
    area = grid['Area'].reshape(-1)
    total_area = torch.sum(area)
    f = f - torch.sum(f * area) / total_area
    e = eta.reshape(-1)
    r = f - torch.sparse.mm(A, e.reshape(-1, 1)).reshape(-1)
    def ratio(a, b):
        av, bv = float(a), float(b)
        return av / bv if bv != 0.0 else (0.0 if av == 0.0 else float('inf'))
    euclidean = ratio(torch.linalg.vector_norm(r), torch.linalg.vector_norm(f))
    weighted = ratio(torch.sqrt(torch.sum(r * r * area)), torch.sqrt(torch.sum(f * f * area)))
    finite = all(bool(torch.isfinite(x).all()) for x in (theta, eta, f, r, norm))
    row = dict(output_true_relative_Euclidean=euclidean, output_true_relative_weighted=weighted,
               post_gauge_weighted_mean=float(torch.sum(e * area) / total_area),
               theta_weighted_mean=float(torch.sum(theta.reshape(-1) * area) / total_area),
               quadratic_from_returned_eta=float(torch.sum(e * f * area)), all_fields_finite=finite,
               external_observation_pass=finite and math.isfinite(weighted) and weighted <= 1e-8,
               residual_scope='GPU post-gauge true residual using externally reconstructed original RHS')
    return row, f.reshape(theta.shape)


def run_case(binding, out, runtime, check, manifest_sha):
    np, torch, geom, ops, util, checked_cn, IMA, _ = runtime
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    record = dict(id=binding['id'], binding=binding, status='STARTING', completed=False,
                  source_manifest_sha256=manifest_sha, norm_call={'tol': 1e-8, 'maxiter': 20000},
                  transport_call={'tol': 1e-10, 'maxiter': 300, 'x0': 'theta_old', 'control': 'u[k]'},
                  cn_calls_attempted=0, cn_calls_completed=0, cached_suffix_new_cn_calls=0, cached_frames_read=0,
                  norm_calls_attempted=0, norm_calls_returned=0, external_observation_failures=0,
                  internal_norm_iterations=None, internal_norm_stop_reason=None,
                  norm_internal_diagnostics='Unavailable from unchanged IMA return; not estimated',
                  optimizer_calls=0, gradient_calls=0, verified=False, anchors_passed=[], rates=None)
    archived = binding['mode'] == 'archived_theta'
    if archived:
        record.update(role=binding['role'], historical_transport_accuracy=binding['historical_transport_accuracy'],
                      reference_history_kind=binding['reference_history_kind'], archived_frames_read=0)
    history, cn_rows = [], []
    theta = eta = rhs = None
    state_frame = 0
    cache = None
    def host(x):
        return x.detach().cpu().numpy().copy()
    def save_summary():
        record['case_host_seconds_through_summary_preparation'] = time.perf_counter() - started
        write_json(out / 'summary.json', record)
    def history_arrays():
        keys = ('time', 'mix_norm', 'norm_host_seconds', 'norm_cuda_event_seconds',
                'diagnostic_host_seconds', 'diagnostic_cuda_event_seconds',
                'output_true_relative_Euclidean', 'output_true_relative_weighted')
        result = {key: np.asarray([r.get(key, float('nan')) for r in history], dtype=np.float64) for key in keys}
        result['frame'] = np.asarray([r['frame'] for r in history], dtype=np.int64)
        result['external_observation_pass'] = np.asarray([r.get('external_observation_pass', False) for r in history], dtype=np.bool_)
        result['cn_step'] = np.asarray([r['step'] for r in cn_rows], dtype=np.int64)
        for key in ('cn_host_seconds', 'cn_cuda_event_seconds'):
            result[key] = np.asarray([r.get(key, float('nan')) for r in cn_rows], dtype=np.float64)
        return result
    def checkpoint():
        save_npz(np, out / 'partial_history.npz', **history_arrays())
        if theta is not None:
            save_npz(np, out / 'last_state.npz', theta=host(theta), frame=state_frame,
                     completed_norm_frames=len(history))
        save_summary()
    def compare_field(label, actual, reference, frame):
        if not bits_equal(np, actual, reference):
            save_npz(np, out / (label + '_mismatch_%05d.npz' % frame), actual_theta=actual,
                     reference_theta=reference, frame=frame)
            raise RuntimeError(label + ' theta differs bitwise at frame ' + str(frame))
    save_summary()
    try:
        check()
        u_host = np.load(local_path(binding['control_file']), allow_pickle=False)
        if u_host.shape != (M, 2) or u_host.dtype != np.float64 or not np.isfinite(u_host).all():
            raise ValueError('Control must be finite float64 (5000,2)')
        with np.load(local_path(binding['grid_file']), allow_pickle=False) as z:
            reference_grid = {k: z[k] for k in ('R', 'Phi', 'Area', 'r_faces', 'dr', 'dphi', 'time')}
        grid, times, _, _ = geom.initialize_polar(.5, NR, NPHI, T, M, M, 'cuda', 'init1')
        actual_grid = {k: host(grid[k]) for k in ('R', 'Phi', 'Area', 'r_faces')}
        actual_grid.update(dr=np.asarray(grid['dr']), dphi=np.asarray(grid['dphi']), time=host(times))
        save_npz(np, out / 'grid_and_controls.npz', **actual_grid, control=u_host)
        for key, arr in actual_grid.items():
            if not bits_equal(np, arr, reference_grid[key]):
                save_npz(np, out / 'grid_mismatch.npz', **{'actual_' + k: v for k, v in actual_grid.items()},
                         **{'reference_' + k: v for k, v in reference_grid.items()})
                raise RuntimeError('Generated grid/time differs bitwise: ' + key)
        u = torch.as_tensor(u_host, device='cuda', dtype=torch.float64)
        if archived:
            A1 = A2 = None
            record['advection_operator_policy'] = 'NOT_USED_ARCHIVED_THETA_ZERO_CN'
        else:
            b1, b2 = geom.b1doswell_polar(grid), geom.b_5circles_polar(grid, R_max=.5)
            A1 = util.scipy_sparse_to_torch_coo(ops.get_advection_matrix_sparse(grid, b1[0], b1[1]).tocsc(), device='cuda', dtype=torch.float64)
            A2 = util.scipy_sparse_to_torch_coo(ops.get_advection_matrix_sparse(grid, b2[0], b2[1]).tocsc(), device='cuda', dtype=torch.float64)
            for name, matrix in (('A1', A1), ('A2', A2)):
                matrix = matrix.coalesce()
                actual = dict(indices=host(matrix.indices()), values=host(matrix.values()), shape=np.asarray(matrix.shape))
                save_npz(np, out / ('actual_' + name + '.npz'), **actual)
                if binding.get('advection_operator_files'):
                    with np.load(local_path(binding['advection_operator_files'][name]), allow_pickle=False) as z:
                        for key, arr in actual.items():
                            if not bits_equal(np, arr, z[key]):
                                save_npz(np, out / (name + '_mismatch.npz'), **{'reference_' + n: z[n] for n in z.files})
                                raise RuntimeError('Assembled transport operator differs bitwise: ' + name + '/' + key)
            record['advection_operator_policy'] = ('ASSEMBLED_BITWISE_MATCH_SAVED_A1_A2' if binding.get('advection_operator_files')
                                                     else 'UNCHANGED_INTERFACE_ASSEMBLY_WITH_BOUND_THETA_ANCHORS')
        theta = torch.tanh((grid['R'] * torch.sin(grid['Phi'])) / .01)
        factor = .5 * (times[1] - times[0]).item()
        A = IMA(theta, grid)._get_neg_laplacian_reg(device=theta.device, dtype=theta.dtype).coalesce()
        actual_op = dict(indices=host(A.indices()), values=host(A.values()), shape=np.asarray(A.shape))
        save_npz(np, out / 'actual_operator.npz', **actual_op)
        with np.load(local_path(binding['reference_operator_file']), allow_pickle=False) as z:
            for key, arr in actual_op.items():
                if not bits_equal(np, arr, z[key]):
                    save_npz(np, out / 'operator_mismatch.npz', **{'reference_' + k: z[k] for k in z.files})
                    raise RuntimeError('Actual IMA operator differs bitwise: ' + key)
        record['actual_operator_matches_reference'] = True
        anchors = {a['frame']: a for a in binding['anchors']}
        ref_history = None
        if binding.get('reference_history_file'):
            with np.load(local_path(binding['reference_history_file']), allow_pickle=False) as z:
                ref_history = z['mix_norm'].copy()
                if ref_history.shape != (M + 1,) or not bits_equal(np, z['time'], actual_grid['time']):
                    raise ValueError('Reference history must use the full bound time grid')
        join = M + 1
        if binding['mode'] == 'cached_suffix':
            cache_started = time.perf_counter()
            cache = CachedSuffix(np, binding['external_cache'], check)
            record['cache_hash_and_open_host_seconds'] = time.perf_counter() - cache_started
            record['external_cache_full_sha_verified'] = True
            join = binding['external_cache']['start_index']
        elif archived:
            archive_started = time.perf_counter()
            cache = ArchivedTheta(np, binding['external_archive'], check)
            record['archive_identity'] = cache.identity
            record['archive_hash_and_identity_host_seconds'] = time.perf_counter() - archive_started
            small = cache.small_arrays
            pairs = [('u1.npy', u_host[:, 0]), ('u2.npy', u_host[:, 1]), ('R.npy', actual_grid['R']),
                     ('Phi.npy', actual_grid['Phi']), ('t.npy', actual_grid['time'])]
            if ref_history is not None:
                pairs.append(('mix_norm.npy', ref_history))
            for member, actual in pairs:
                if not bits_equal(np, small[member], actual):
                    save_npz(np, out / ('archive_small_mismatch_' + member + '.npz'),
                             actual_stage_array=actual, reference_archive_array=small[member])
                    raise RuntimeError('Archived small array differs from stage binding: ' + member)
            record['archive_small_arrays_match_stage'] = True
            join = 0
        torch.cuda.synchronize()
        record.update(status='RUNNING', setup_host_seconds=time.perf_counter() - started,
                      expected_cn_calls=M if cache is None else join, expected_norm_calls=M + 1)
        save_summary()
        for k in range(M + 1):
            check()
            if cache is not None and k >= join:
                cached = cache.next()
                record['cached_frames_read'] += 1
                if archived:
                    record['archived_frames_read'] += 1
                if k == join:
                    label = 'archive_initial' if archived else 'cache_join'
                    compare_field(label, host(theta), cached, k)
                    record[label + '_bitwise_equal'] = True
                    save_npz(np, out / (label + '.npz'), theta=cached, frame=k, time=float(times[k]))
                theta = torch.as_tensor(cached, device='cuda', dtype=torch.float64)
            state_frame = k
            anchor_norm = None
            if k in anchors:
                with np.load(local_path(anchors[k]['file']), allow_pickle=False) as z:
                    if int(z['frame']) != k or float(z['time']) != float(times[k]):
                        save_npz(np, out / ('anchor_metadata_mismatch_%05d.npz' % k),
                                 actual_theta=host(theta), reference_theta=z['theta'], actual_frame=k,
                                 reference_frame=z['frame'], actual_time=float(times[k]), reference_time=z['time'])
                        raise RuntimeError('Anchor frame/time metadata mismatch')
                    compare_field('anchor', host(theta), z['theta'], k)
                    if 'corrected_mix_norm' in z:
                        anchor_norm = float(z['corrected_mix_norm'])
                    if 'reference_mix_norm' in z:
                        anchor_norm = float(z['reference_mix_norm'])
                record['anchors_passed'].append(k)
            record['norm_calls_attempted'] += 1
            solver = IMA(theta, grid)
            (eta, value), norm_host, norm_cuda = measure(torch, lambda: solver.solve(tol=1e-8, maxiter=20000))
            record['norm_calls_returned'] += 1
            row = dict(frame=k, time=float(times[k]), mix_norm=float(value),
                       norm_host_seconds=norm_host, norm_cuda_event_seconds=norm_cuda,
                       original_solver_returned=True, internal_iterations=None, internal_stop_reason=None)
            history.append(row)
            # Preserve the original return before any external diagnostic can raise.
            save_npz(np, out / 'last_return.npz', theta=host(theta), eta=host(eta), mix_norm=float(value), frame=k, time=float(times[k]))
            append_json(out / 'norm_returns.jsonl', row)
            try:
                (diagnostic, rhs), diag_host, diag_cuda = measure(torch, lambda: observe(torch, theta, eta, value, grid, A))
                row.update(diagnostic, diagnostic_host_seconds=diag_host, diagnostic_cuda_event_seconds=diag_cuda)
            except Exception:
                row.update(external_observation_pass=False, diagnostic_exception=traceback.format_exc())
                # Raw theta/eta/norm were atomically retained before this observer.
                save_npz(np, out / ('diagnostic_error_%05d.npz' % k), theta=host(theta), eta=host(eta), mix_norm=float(value), frame=k)
                record['external_observation_failures'] += 1
                append_json(out / 'norm_solves.jsonl', row)
                raise
            if anchor_norm is not None:
                if archived:
                    row['anchor_reference_mix_norm'] = anchor_norm
                    row['minus_anchor_reference_norm'] = row['mix_norm'] - anchor_norm
                else:
                    row['anchor_corrected_mix_norm'] = anchor_norm
                    row['minus_anchor_corrected_norm'] = row['mix_norm'] - anchor_norm
            if ref_history is not None:
                row['reference_history_norm'] = float(ref_history[k])
                row['minus_reference_history_norm'] = row['mix_norm'] - float(ref_history[k])
            failed = not row['external_observation_pass']
            if failed:
                record['external_observation_failures'] += 1
            if k in SNAPSHOTS or failed:
                arrays = dict(theta=host(theta), eta=host(eta), rhs_reconstructed=host(rhs),
                              mix_norm=float(value), frame=k, time=float(times[k]))
                if k in SNAPSHOTS:
                    save_npz(np, out / ('frame_%05d.npz' % k), **arrays)
                if failed:
                    save_npz(np, out / ('norm_observation_failure_%05d.npz' % k), **arrays)
            append_json(out / 'norm_solves.jsonl', row)
            if k % 100 == 0 or k == M:
                checkpoint()
                print(json.dumps(safe(dict(case=binding['id'], frame=k, norm=row['mix_norm'],
                                           observation_failures=record['external_observation_failures']))), flush=True)
            if k < M and k < join:
                check()
                record['cn_calls_attempted'] += 1
                record['cached_suffix_new_cn_calls'] += int(cache is not None and k >= join)
                cn_row = dict(step=k, source='missing_prefix' if cache is not None else 'full_stream')
                cn_rows.append(cn_row)
                try:
                    theta, cn_host, cn_cuda = measure(torch, lambda: advance(theta, u[k, 0], u[k, 1], A1, A2, factor, util.spmv, checked_cn))
                    state_frame = k + 1
                    record['cn_calls_completed'] += 1
                    cn_row.update(completed=True, cn_host_seconds=cn_host, cn_cuda_event_seconds=cn_cuda,
                                  diagnostics=checked_cn.last_diagnostics)
                except BaseException as exc:
                    cn_row.update(completed=False, exception=repr(exc), diagnostics=getattr(exc, 'diagnostics', None))
                    append_json(out / 'transport_solves.jsonl', cn_row)
                    fields = getattr(exc, 'finite_fields', {}) or getattr(checked_cn, 'last_failed_fields', {})
                    arrays = {n: host(v) for n, v in fields.items() if isinstance(v, torch.Tensor)}
                    if arrays:
                        save_npz(np, out / ('cn_failure_%05d.npz' % k), **arrays)
                    for j, fields in enumerate(checked_cn.last_restart_fields):
                        save_npz(np, out / ('cn_restart_%05d_%02d.npz' % (k, j)),
                                 **{n: host(v) for n, v in fields.items() if isinstance(v, torch.Tensor)})
                    raise
                append_json(out / 'transport_solves.jsonl', cn_row)
                for j, fields in enumerate(checked_cn.last_restart_fields):
                    save_npz(np, out / ('cn_restart_%05d_%02d.npz' % (k, j)), **{n: host(v) for n, v in fields.items() if isinstance(v, torch.Tensor)})
        if cache is not None:
            cache.finish()
            record['archived_trajectory_consumed_completely' if archived else 'external_cache_consumed_completely'] = True
        if (len(history) != M + 1 or record['cn_calls_completed'] != record['expected_cn_calls']
                or set(record['anchors_passed']) != set(anchors)):
            raise RuntimeError('Incomplete bound trajectory; partial fits prohibited')
        arrays = history_arrays()
        save_npz(np, out / 'complete_history.npz', **arrays)
        record['verified'] = record['external_observation_failures'] == 0
        if np.isfinite(arrays['mix_norm']).all() and (arrays['mix_norm'] > 0).all():
            from scipy.stats import linregress
            record['rates'] = {}
            for name, first in (('full_primary', 0), ('latter_half', M // 2), ('after_first_20_percent', M // 5)):
                fit = linregress(arrays['time'][first:], np.log(arrays['mix_norm'][first:]))
                record['rates'][name] = dict(first_frame=first, last_frame=M, points=M + 1 - first,
                    interval=[float(arrays['time'][first]), T], rate=-float(fit.slope), slope=float(fit.slope),
                    intercept=float(fit.intercept), R_squared=float(fit.rvalue ** 2),
                    external_observations_verified=record['verified'], curve='unchanged IMA returned norm, all 5001 frames')
        else:
            record['fit_status'] = 'NO_FIT_NONFINITE_OR_NONPOSITIVE_COMPLETE_CURVE'
            record['verified'] = False
        record.update(completed=True, status='COMPLETE_VERIFIED' if record['verified'] else 'COMPLETE_UNVERIFIED')
    except BaseException as exc:
        record.update(status='RESOURCE_STOP' if isinstance(exc, BudgetStop) else 'FAILED',
                      verified=False, exception=repr(exc), traceback=traceback.format_exc())
        if hasattr(exc, 'archive_identity'):
            record['archive_identity'] = exc.archive_identity
        if isinstance(exc, BudgetStop):
            raise
    finally:
        if cache is not None:
            cache.close()
        checkpoint()
    return record


def io_selfcheck(directory):
    """Optional caller-invoked 8x8 CPU I/O check. No transport, norm, or linear solve."""
    import numpy as np
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    a = np.arange(64, dtype=np.float64).reshape(8, 8)
    save_npz(np, directory / 'field.npz', theta=a)
    with np.load(directory / 'field.npz', allow_pickle=False) as z:
        if not bits_equal(np, a, z['theta']):
            raise RuntimeError('Atomic I/O roundtrip mismatch')
    return {'status': 'IO_ONLY_PASS', 'shape': [8, 8]}


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/ima_unified')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    bindings, manifest_sha = verify_stage()
    if args.validate_only:
        print(json.dumps(dict(status='SOURCE_AND_BINDING_SHA_PASS_NO_NUMERICAL_EXECUTION',
                              source_manifest_sha256=manifest_sha, cases=[c['id'] for c in bindings['cases']],
                              external_cache_note='Remote cache existence/content checked only in allocated production')))
        return 0
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    deadline = started + 23 * 3600
    def stop(signum, frame):
        raise BudgetStop('Signal/deadline ' + str(signum))
    def check():
        if time.perf_counter() >= deadline:
            raise BudgetStop('23-hour outer wall-time limit')
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.setitimer(signal.ITIMER_REAL, max(.001, deadline - time.perf_counter()))
    summary = dict(status='STARTING', source_manifest_sha256=manifest_sha, case_order=[c['id'] for c in bindings['cases']],
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), hostname=socket.gethostname(),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), soft_hours=23, required_slurm_hours=24, cases=[],
        timing_scope='Host perf_counter and CUDA-event intervals are distinct observations; CUDA events are elapsed device-stream intervals, not sums of kernel runtimes. Diagnostics, I/O, assembly and cache hashing are outside norm-call timers. Host entry clock begins in main; launcher owns interpreter startup/exit.',
        no_optimizer=True, no_implicit_continuation=True)
    write_json(out / 'summary.json', summary)
    try:
        check()
        runtime = load_runtime()
        summary.update(torch_version=runtime[1].__version__, cuda_version=runtime[1].version.cuda,
                       gpu=runtime[1].cuda.get_device_name(0), slurm_job_record=runtime[-1])
        for c in bindings['cases']:
            check()
            result = run_case(c, out / c['id'], runtime, check, manifest_sha)
            summary['cases'].append(dict(id=c['id'], status=result['status'], verified=result['verified']))
            summary['status'] = 'RUNNING'
            write_json(out / 'summary.json', summary)
            runtime[1].cuda.synchronize()
        summary['status'] = 'ALL_CASES_VERIFIED' if all(c['verified'] for c in summary['cases']) else 'COMPLETED_WITH_UNVERIFIED_OR_FAILED_CASES'
    except BaseException as exc:
        summary.update(status='RESOURCE_STOP' if isinstance(exc, BudgetStop) else 'FAILED',
                       exception=repr(exc), traceback=traceback.format_exc())
    finally:
        # Stop signals after the computation boundary so atomic evidence/manifest can finish.
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        summary['case_status_from_saved_summaries'] = {
            c['id']: json.loads((out / c['id'] / 'summary.json').read_text())['status']
            for c in bindings['cases'] if (out / c['id'] / 'summary.json').is_file()}
        summary['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        summary['entry_host_seconds_before_final_inventory'] = time.perf_counter() - started
        write_json(out / 'summary.json', summary)
        inventory_started = time.perf_counter()
        hashes = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*'))
                  if p.is_file() and p.name != 'output_manifest.json' and not p.name.endswith('.tmp')}
        write_json(out / 'output_manifest.json', dict(source_manifest_sha256=manifest_sha, sha256=hashes,
                   inventory_hashing_host_seconds=time.perf_counter() - inventory_started,
                   entry_host_seconds_through_inventory_preparation=time.perf_counter() - started,
                   excluded_tail='Final manifest write and interpreter exit; use external launcher clock'))
    return 0 if summary['status'] == 'ALL_CASES_VERIFIED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
