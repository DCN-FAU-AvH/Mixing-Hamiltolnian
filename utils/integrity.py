"""Read-only release checks. No Torch/SciPy import and no numerical integration."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify_files():
    manifest=json.loads((ROOT/'reproducibility/source_data_identity.json').read_text())
    for rel,row in manifest['files'].items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or sha(p)!=row['sha256']:raise ValueError('File identity mismatch: '+rel)
    return len(manifest['files'])
def validate():
    import numpy as np
    from utils.saved import load_index,curve,fit
    n=verify_files();m=load_index();errors=[];fits=[]
    for row in m['curves']:
        t,v=curve(row);f=fit(t,v);rate_error=abs(f['rate']-row['fit']['rate']);endpoint_error=abs(f['terminal_norm']-row['terminal_norm'])
        if rate_error>2e-12 or endpoint_error>1e-15:errors.append(row['id'])
        fits.append({'id':row['id'],'samples':len(t),'rate_difference_from_archived_fit':rate_error,'terminal_difference':endpoint_error})
    arrays=0
    manifest=json.loads((ROOT/'reproducibility/source_data_identity.json').read_text())
    for row in manifest['array_members']:
        p=ROOT/row['path'];obj=np.load(p,allow_pickle=False)
        a=obj[row['key']] if row['key'] is not None else obj
        if list(a.shape)!=row['shape'] or str(a.dtype)!=row['dtype'] or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()!=row['values_sha256']:raise ValueError('Array identity mismatch: '+row['path'])
        if hasattr(obj,'close'):obj.close()
        arrays+=1
    pyfiles=list(ROOT.rglob('*.py'))
    for p in pyfiles:ast.parse(p.read_text(),filename=str(p.relative_to(ROOT)))
    expected={'original_four_case':{'C1':{'initial':0,'final':1},'C2':{'initial':3,'final':3},'D1':{'initial':3,'final':3},'D2':{'initial':3,'final':3}},'C1_DD':{'initial':1,'final':3},'N4_original':{'initial':1,'final':0}}
    for key,count in expected.items():
        if m['diagnostics'][key]['direction_pass_counts']!=count:raise ValueError('Diagnostic failure scope changed: '+key)
    if errors:raise ValueError('Saved fit checks failed: '+','.join(errors))
    return {'status':'PASS_SAVED_DATA_AND_PACKAGE_IDENTITY','files_verified':n,'array_members_verified':arrays,'python_files_parsed':len(pyfiles),'complete_final_curves':len(fits),'fit_checks':fits,'gradient_protocol_failures_retained':True,'numerical_execution':False,'GPU_execution_tested':False,'scope':'File/array identities, syntax, complete saved time axes and fit reconstruction; not independent PDE solves or GPU runtime certification.'}
