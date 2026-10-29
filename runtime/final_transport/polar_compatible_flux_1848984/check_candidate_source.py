#!/usr/bin/env python3
"""Source/input pins and independent static-observer positive/negative tests."""
from pathlib import Path
import ast,hashlib,json,py_compile,tempfile
import numpy as np
import check_static as chk
import compatible_polar_flux as candidate
import verify_flux

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    checks=[]
    def check(name,ok):checks.append(dict(name=name,passed=bool(ok)))
    receipt=json.loads((ROOT/'TRANSFORM_MANIFEST.json').read_text())
    parent=Path(receipt['parent_driver'])
    def funcs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
    a,b=funcs(parent),funcs(ROOT/'run_compatible_rate.py')
    check('parent source pin',sha(parent)==receipt['parent_sha256'])
    check('candidate source pin',sha(ROOT/'run_compatible_rate.py')==receipt['candidate_driver_sha256'])
    driver=(ROOT/'run_compatible_rate.py').read_text()
    check('fresh next state reset inside each CN attempt',driver.count('next_theta = None')==1 and
          driver.index('next_theta = None')<driver.index('next_theta, host_seconds, cuda_seconds = measure_cuda'))
    check('postsolve observer failure preserves actual equation',all(text in driver for text in
          ('actual_cn_rhs=actual_rhs.detach().cpu().numpy()',"failure_fields.update(theta_next=next_theta",'control=controls[frame],factor=factor','cn_solve_returned=True')))
    for name in ('advance','observe_original','full_fit','load_runtime','load_control','measure_cuda'):
        check('original core unchanged '+name,a[name]==b[name])
    for p in ROOT.glob('*.py'):py_compile.compile(str(p),doraise=True)
    check('Python syntax compiles',True)
    pins=json.loads((ROOT/'INPUTS.json').read_text())
    for case,p in pins.items():
        u=np.load(ROOT/p['control_file'],allow_pickle=False)
        with np.load(ROOT/p['baseline_curve'],allow_pickle=False) as z:
            check('frozen input/curve '+case,u.shape==(5000,2) and u.dtype==np.float64 and
                  sha(ROOT/p['control_file'])==p['control_file_sha256'] and
                  hashlib.sha256(u.tobytes()).hexdigest()==p['control_values_sha256'] and
                  sha(ROOT/p['baseline_curve'])==p['baseline_curve_sha256'] and z['time'].shape==(5001,))
    ns=chk.load_original();g=chk.make_grid(8,13)
    with tempfile.TemporaryDirectory(prefix='polar-static-observer-') as td:
        td=Path(td)
        for basis in (1,2):
            psi,_=candidate.vertex_streamfunction(g,basis)
            vr,vp,fr,fp=candidate.face_averages_from_vertices(g,psi)
            mat=chk.assemble(ns,g,vr,vp)
            np.savez(td/f'vertex_flux_basis{basis}.npz',psi=psi,vr=vr,vphi=vp,radial_flux=fr,angular_flux=fp)
            np.savez(td/f'actual_A{basis}.npz',indices=np.array([mat.rows,mat.cols]),values=mat.data,shape=mat.shape)
        good=verify_flux.verify_saved_fluxes(td,{k:np.asarray(v) for k,v in g.items()})
        check('independent observer accepts literal positive data',good['passed'])
        z=verify_flux.archive(td/'actual_A2.npz');z['values'][0]+=.1;np.savez(td/'actual_A2.npz',**z)
        bad=verify_flux.verify_saved_fluxes(td,{k:np.asarray(v) for k,v in g.items()})
        check('independent observer rejects corrupted matrix',not bad['passed'])
    report=dict(status='PASS_SOURCE_AND_STATIC_ONLY' if all(c['passed'] for c in checks) else 'FAIL_SOURCE_CHECK',
        checks=checks,good_flux_report=good,negative_flux_report=bad,scientific_solves=0,
        candidate_sha256=sha(ROOT/'compatible_polar_flux.py'),driver_sha256=sha(ROOT/'run_compatible_rate.py'))
    (ROOT/'CANDIDATE_SOURCE_CHECKS.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],checks=len(checks)),indent=2))
    return 0 if report['status']=='PASS_SOURCE_AND_STATIC_ONLY' else 1
if __name__=='__main__':raise SystemExit(main())
