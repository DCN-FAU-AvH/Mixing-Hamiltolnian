"""Fixed four-case interval-control experiment; no PDE computation here."""
import ast
import copy
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
REFERENCE=HERE/'reference'
# Reject a cached source from another case/stage before importing frozen helpers.
def verify_module_origins():
    for name in ('refinement_common','refinement_transport','checked_cartesian_transport','fast_cartesian_norm','n4_scalar'):
        module=sys.modules.get(name)
        if module is not None and Path(module.__file__).resolve()!=REFERENCE/(name+'.py'):
            raise RuntimeError('Foreign cached module: '+name)
verify_module_origins()
sys.path.insert(1,str(REFERENCE))
from refinement_common import SNAPSHOTS, safe, write_json, save_npz, sha, validate_curve, ols
verify_module_origins()
CASES=('C1','C2','N2','N4')
CONTROL_TIME_MAP='u[n] throughout original macro interval n; same coefficient in all CFL/CN substeps'

def source_closure():
    pins=json.loads((HERE/'SOURCE_PINS.json').read_text())['files']
    for name,pin in pins.items():
        p=(HERE/name).resolve()
        if not p.is_relative_to(HERE) or sha(p)!=pin: raise RuntimeError('Pinned source/input changed: '+name)
    actual={str(p.relative_to(HERE)) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=HERE/'SOURCE_PINS.json'}
    if actual!=set(pins): raise RuntimeError('Source/input closure file-set changed')
    return {'pin_manifest_sha256':sha(HERE/'SOURCE_PINS.json'),'files':pins}

def qualification():
    q=json.loads((HERE/'SOFTWARE_QUALIFICATION.json').read_text())
    if q['status']!='PASS' or any(sha(HERE/n)!=h for n,h in q['source_hashes'].items()):
        raise RuntimeError('Software qualification missing or stale')
    return q

def load_input(case):
    if case not in CASES: raise ValueError('Only fixed IF C1/C2/N2/N4 are eligible')
    entry=json.loads((HERE/'INPUTS.json').read_text())[case]
    with np.load(HERE/entry['control'],allow_pickle=False) as z: a=np.ascontiguousarray(z['control'])
    if a.shape!=(1000,entry['modes']) or a.dtype!=np.float64 or not np.isfinite(a).all(): raise ValueError('Invalid raw control')
    if hashlib.sha256(a.tobytes()).hexdigest()!=entry['control_array_sha256']: raise ValueError('Raw control identity failed')
    with np.load(HERE/entry['curve'],allow_pickle=False) as z: t,v=z['t'].copy(),z['mix_norm'].copy()
    validate_curve(t,v)
    audit=json.loads((HERE/'old_baseline_audit.json').read_text())
    row=next(r for r in audit['variants'] if r['name']==case+'/base500')
    if audit['status']!='VERIFIED_COMPLETE_SUITE' or audit['expected_job']!='1848681' or not row['certified'] or row['errors'] or row['summary_sha256']!=sha(HERE/entry['summary']): raise ValueError('Old strict baseline certificate mismatch')
    summary=json.loads((HERE/entry['summary']).read_text())
    for name in ('curve.npz','bound_control.npz'):
        if sha(HERE/'baselines'/case/name)!=summary['outputs'][name]['sha256']: raise ValueError('Old strict baseline file mismatch')
    if summary['control_array_sha256']!=entry['control_array_sha256']: raise ValueError('Old baseline control mismatch')
    return entry,a,t,v

def advance_ast(path):
    tree=ast.parse(path.read_text())
    return next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='advance')

def adapter_reconstruction():
    old=advance_ast(REFERENCE/'refinement_transport.py');new=advance_ast(HERE/'interval_transport.py')
    old_expr=ast.parse('0.5*(self.state._v_center_cell(n)+self.state._v_center_cell(n+1))',mode='eval').body
    new_expr=ast.parse('self.state._v_center_cell(n)',mode='eval').body
    rows=[n for n in ast.walk(new) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='vmid' for t in n.targets)]
    matches=[n for n in rows if ast.dump(n.value)==ast.dump(new_expr)]
    if len(matches)!=1: raise RuntimeError('Dispatch replacement missing/ambiguous')
    matches[0].value=old_expr
    if ast.dump(new)!=ast.dump(old): raise RuntimeError('Unlisted change to frozen advance')
    return {'status':'PASS','change':'Only vmid adjacent-average expression becomes State._v_center_cell(n); logging indices [n,n]', 'reference_advance_ast_sha256':hashlib.sha256(ast.dump(old).encode()).hexdigest()}

def baseline_comparison(t,v,old_t,old_v):
    validate_curve(t,v);validate_curve(old_t,old_v)
    if not np.allclose(t,old_t,atol=1e-15,rtol=0): raise ValueError('Original macro times differ')
    return {'role':'OLD_ADJACENT_AVERAGE_CONVENTION_ONLY','is_accuracy_target':False,'norm_max_absolute_difference':float(np.max(np.abs(v-old_v))),'norm_max_relative_difference':float(np.max(np.abs(v-old_v)/old_v)),'endpoint_difference':float(v[-1]-old_v[-1]),'rate_difference':ols(t,v)['rate']-ols(old_t,old_v)['rate'],'old_rate':ols(old_t,old_v)['rate'],'old_final_norm':float(old_v[-1])}
