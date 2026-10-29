"""Source binding, predeclared gates and artifact helpers; no PDE computation."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
STEPS=1000
T=1.0
SNAPSHOTS=(0,200,400,600,800,1000)
# Arithmetic compatibility only, not an empirical grid-error acceptance threshold.
BASELINE_BOUNDS={'norm_relative':1e-8,'norm_absolute':1e-11,'rate_absolute':1e-7,'time_absolute':1e-15}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def safe(x):
    if isinstance(x,dict): return {str(k):safe(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [safe(v) for v in x]
    if isinstance(x,np.generic): return safe(x.item())
    if isinstance(x,float) and not math.isfinite(x): return {'nonfinite_float':repr(x)}
    return x

def write_json(path,data):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n');tmp.replace(path)

def save_npz(path,**arrays):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f: np.savez(f,**arrays)
    tmp.replace(path)

def source_closure():
    pins=json.loads((HERE/'SOURCE_PINS.json').read_text())['files']
    for name,pin in pins.items():
        p=(HERE/name).resolve()
        if not p.is_relative_to(HERE) or sha(p)!=pin: raise RuntimeError('Pinned source/input changed: '+name)
    actual={str(p.relative_to(HERE)) for p in HERE.rglob('*.py') if '__pycache__' not in p.parts}
    if actual!={k for k in pins if k.endswith('.py')}: raise RuntimeError('Python closure file-set changed')
    return {'pin_manifest_sha256':sha(HERE/'SOURCE_PINS.json'),'files':pins}

def load_input(case):
    entry=json.loads((HERE/'INPUTS.json').read_text())[case]
    with np.load(HERE/entry['control'],allow_pickle=False) as z: a=np.ascontiguousarray(z['control'])
    if a.shape!=(STEPS,entry['modes']) or a.dtype!=np.float64 or not np.isfinite(a).all(): raise ValueError('Invalid control')
    if hashlib.sha256(a.tobytes()).hexdigest()!=entry['control_array_sha256']: raise ValueError('Control array identity failed')
    with np.load(HERE/entry['curve'],allow_pickle=False) as z: t,norm=z['t'].copy(),z['mix_norm'].copy()
    validate_curve(t,norm)
    return entry,a,t,norm

def validate_curve(t,norm):
    if t.shape!=(1001,) or norm.shape!=(1001,) or not np.isfinite(t).all() or not np.isfinite(norm).all() or (norm<=0).any():
        raise ValueError('Only a complete, finite, positive 1001-sample curve can be fitted')
    if not np.allclose(t,np.linspace(0,1,1001),atol=1e-15,rtol=0): raise ValueError('Original macro times differ')

def ols(t,norm):
    validate_curve(t,norm)
    y=np.log(norm);tc=t-t.mean();s=float(np.dot(tc,y-y.mean())/np.dot(tc,tc));a=float(y.mean()-s*t.mean())
    residual=y-(a+s*t);total=float(np.sum((y-y.mean())**2))
    return {'rate':-s,'slope':s,'intercept':a,'r_squared':1-float(np.sum(residual**2))/total if total else None,'samples':1001,'window':[0.,1.],'discarded_samples':0}

def baseline_comparison(t,norm,old_t,old_norm):
    validate_curve(t,norm);validate_curve(old_t,old_norm)
    err=np.abs(norm-old_norm);reldiff=err/np.abs(old_norm)
    rate_diff=abs(ols(t,norm)['rate']-ols(old_t,old_norm)['rate'])
    passed=bool(np.allclose(t,old_t,atol=BASELINE_BOUNDS['time_absolute'],rtol=0) and np.all(err<=BASELINE_BOUNDS['norm_absolute']+BASELINE_BOUNDS['norm_relative']*np.abs(old_norm)) and rate_diff<=BASELINE_BOUNDS['rate_absolute'])
    return {'within_predeclared_arithmetic_bounds':passed,'bounds':BASELINE_BOUNDS,'norm_max_absolute_difference':float(err.max()),'norm_max_relative_difference':float(reldiff.max()),'endpoint_difference':float(norm[-1]-old_norm[-1]),'rate_difference':float(ols(t,norm)['rate']-ols(old_t,old_norm)['rate']),'old_rate':ols(old_t,old_norm)['rate'],'old_final_norm':float(old_norm[-1])}

def adapter_reconstruction():
    transform=json.loads((HERE/'ADAPTER_TRANSFORMS.json').read_text())
    original=(HERE/transform['original_file']).read_text();new=(HERE/'refinement_transport.py').read_text()
    marker=transform['original_method_start'];old_method=original[original.index(marker):];method=new[new.index(marker):]
    for row in reversed(transform['changes']):
        if method.count(row['replacement'])!=1: raise RuntimeError('Whitelisted adapter transform missing/ambiguous')
        method=method.replace(row['replacement'],row['original'])
    if method!=old_method: raise RuntimeError('Adapter has unlisted original-advance change')
    return {'status':'PASS','reconstructed_original_advance_sha256':hashlib.sha256(method.encode()).hexdigest(),'changes':transform['changes']}
