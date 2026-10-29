"""Package six fixed track inputs/reference strings; no new numerical solve."""
from pathlib import Path
import json
import numpy as np
from cpu_screen import inputs,sha,HERE,P

def main():
    dest=HERE/'probe_inputs'
    dest.mkdir(exist_ok=False)
    bindings,items=inputs();rows=[]
    for item in items:
        name='dominant_reference_fixed_80.json' if item['point']=='initial' else 'even_reference_fixed_80.json'
        path=P/'independent_math'/name;j=json.loads(path.read_text())
        row=next(r for r in j['rows'] if r['point']==item['point'] and r['marker']==item['marker'] and r['sign']==item['sign'] and (item['sign']=='base' or r['direction']==item['direction'] and r['h']==item['h']))
        rows.append({**{k:item[k] for k in ['point','direction','h','sign','marker','evaluation']},'tight80_endpoint':item['reference'],'fixed80_endpoint':row['endpoint'],'fixed80_source_sha256':sha(path)})
    arrays=dict(x0=np.stack([r['x0'] for r in items],axis=1),
        controls=np.stack([r['control'] for r in items],axis=1),
        newton_checks=np.stack([r['counts'] for r in items],axis=1),
        residual_limits=np.stack([r['residual_limits'] for r in items],axis=1))
    np.savez(dest/'tracks.npz',**arrays)
    meta=dict(schema=1,scope='Six predeclared selected marker tracks; not full-gradient acceptance',
        production_job_id='1848962',supplement_job_id='1849817',bindings=bindings,rows=rows,
        tracks_sha256=sha(dest/'tracks.npz'),fixed80_implementation_tolerance='1e-20',
        tolerance_scope='GPU DD vs same-count80 endpoint implementation screen only; original scientific criteria untouched',
        original_guard_scope='Per-selected-track stopping against archived full-curve residual limit; not full-curve simultaneous stopping',
        dt=.001,tol=2e-16,max_newton_checks=30)
    (dest/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(dict(manifest_sha256=sha(dest/'manifest.json'),tracks_sha256=sha(dest/'tracks.npz'))))

if __name__=='__main__':main()
