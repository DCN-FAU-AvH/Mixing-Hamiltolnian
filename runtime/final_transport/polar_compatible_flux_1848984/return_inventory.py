"""Exact returned-file inventory validation, without changing returned files."""
from pathlib import Path
import hashlib,json

def validate_output(snapshot,run,out):
    target=Path(out).resolve();snapshot=Path(snapshot).resolve();run=Path(run).resolve()
    if target.is_relative_to(snapshot) or target.is_relative_to(run):
        raise ValueError('Audit output must be outside the frozen snapshot and observed run')
    if target.exists() or Path(out).is_symlink():
        raise ValueError('Audit output already exists; overwriting is forbidden')
    return target

def verify(run,expected_job,expected_wrapper):
    run=Path(run).resolve();receipt=json.loads((run/'RETURN_INVENTORY.json').read_text())
    if str(receipt.get('slurm_job_id'))!=str(expected_job) or receipt.get('wrapper_sha256')!=expected_wrapper:
        raise ValueError('Return inventory job/wrapper identity mismatch')
    actual={str(p.relative_to(run)) for p in run.rglob('*') if p.is_file() and p.name!='RETURN_INVENTORY.json'}
    if actual!=set(receipt['files']):raise ValueError('Returned file inventory is not exact')
    for name,digest in receipt['files'].items():
        p=(run/name).resolve()
        if not p.is_relative_to(run) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('Returned file hash mismatch: '+name)
    return len(actual)
