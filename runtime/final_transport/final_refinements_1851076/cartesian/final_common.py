"""New bindings only; all Cartesian evolution and terminal norm files are frozen."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from transport_guard import source_closure,qualification,require_case
VENDOR=ROOT/'vendor/cartesian'
sys.path.insert(0,str(VENDOR))
import interval_common as original_common
REFERENCE=VENDOR/'reference'
from refinement_common import SNAPSHOTS,safe,write_json,save_npz,sha,validate_curve,ols
CASES=('C1','C2','initial_C1','initial_C2')
CONTROL_TIME_MAP='Exact pinned IF raw row u[n] throughout original macro interval n and all CFL/CN substeps; no adjacent averaging'
verify_module_origins=original_common.verify_module_origins
adapter_reconstruction=original_common.adapter_reconstruction

def load_input(case):
    if case not in CASES:raise ValueError('Unlisted fixed control')
    entry=json.loads((HERE/'INPUTS.json').read_text())[case]
    with np.load(HERE/entry['control'],allow_pickle=False) as z:u=np.ascontiguousarray(z['control'])
    if u.shape!=(1000,2) or u.dtype!=np.float64 or not np.isfinite(u).all():raise ValueError('Control shape/precision/finite check failed')
    if hashlib.sha256(u.tobytes()).hexdigest()!=entry['control_array_sha256']:raise ValueError('Exact original control identity failed')
    with np.load(HERE/entry['curve'],allow_pickle=False) as z:t,v=z['t'].copy(),z['mix_norm'].copy()
    validate_curve(t,v)
    return entry,u,t,v

def baseline_comparison(t,v,old_t,old_v):
    validate_curve(t,v);validate_curve(old_t,old_v)
    if not np.allclose(t,old_t,atol=1e-15,rtol=0):raise ValueError('Original macro times differ')
    return {'role':'CORRECTED_RETURNED_CONTROL_COARSE_REFERENCE','is_accuracy_target':False,
      'interpretation':'Same control: grid/time sensitivity. Initial control: initial-vs-returned comparison, not discretization error.',
      'norm_max_absolute_difference':float(np.max(np.abs(v-old_v))),
      'norm_max_relative_difference':float(np.max(np.abs(v-old_v)/old_v)),
      'endpoint_difference':float(v[-1]-old_v[-1]),'rate_difference':ols(t,v)['rate']-ols(old_t,old_v)['rate'],
      'reference_rate':ols(old_t,old_v)['rate'],'reference_final_norm':float(old_v[-1])}
