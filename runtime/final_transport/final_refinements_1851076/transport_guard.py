"""Source/declared-matrix guard. No solver, fallback, parameter fitting or repair."""
from pathlib import Path
import hashlib,json,os
HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_closure():
    manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
    expected=manifest['files']
    actual={str(p.relative_to(HERE)) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=HERE/'SOURCE_MANIFEST.json'}
    if actual!=set(expected):raise RuntimeError('Candidate file-set changed')
    for name,row in expected.items():
        path=(HERE/name).resolve()
        if not path.is_relative_to(HERE) or sha(path)!=row['sha256']:raise RuntimeError('Candidate source/input hash mismatch: '+name)
    return {'manifest_sha256':sha(HERE/'SOURCE_MANIFEST.json'),'files':expected}

def qualification():
    q=json.loads((HERE/'SOFTWARE_QUALIFICATION.json').read_text())
    if q['status']!='PASS_SOFTWARE_ONLY':raise RuntimeError('Software gate did not pass')
    actual={str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*.py') if '__pycache__' not in p.parts}
    if actual!=q['source_hashes']:raise RuntimeError('Software gate is stale')
    return q

def require_case(family,case,grid,time_factor,control=None):
    source_closure();qualification()
    rows=json.loads((HERE/'RUN_MATRIX.json').read_text())['cases']
    matches=[r for r in rows if (r['family'],r['case'],r['grid'],r['time_factor'])==(family,case,grid,time_factor)]
    if len(matches)!=1:raise ValueError('Case/grid/time combination is outside predeclared minimal matrix')
    row=matches[0]
    if control is not None and Path(control).resolve()!=(HERE/row['control']).resolve():raise ValueError('Wrong control path for predeclared case')
    return row
