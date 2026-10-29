"""Read-only independent arithmetic of six-track output vs archived80 strings.

No output overwrites or full-gradient acceptance. Run locally after collecting.
"""
from pathlib import Path
import argparse,json,hashlib,math
import numpy as np
import mpmath as mp

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def exact(x):a,b=float(x).as_integer_ratio();return mp.mpf(a)/b

def independent_residual_check(states,mids,residuals,controls):
    """80-digit algebra on saved states only: no trajectory evolution/Newton."""
    pi=exact(math.pi);p2=exact(2*math.pi);dt=exact(.001)
    def pair(x,k):
        z=k*x;n=int(mp.floor(z));d=z-n
        if d>mp.mpf('.5') or (d==mp.mpf('.5') and n%2):n+=1
        d=z-n;parity=(-1 if n%2 else 1)
        return parity*mp.sin(pi*d),parity*mp.sin(pi*(mp.mpf('.5')-abs(d)))
    worst_mid=mp.mpf(0);worst_res=mp.mpf(0)
    with mp.workdps(80):
        for n in range(1000):
            for k in range(6):
                x=[exact(states[n,j,k])+exact(states[n,j+2,k]) for j in range(2)]
                y=[exact(states[n+1,j,k])+exact(states[n+1,j+2,k]) for j in range(2)]
                m=[exact(mids[n,j,k])+exact(mids[n,j+2,k]) for j in range(2)]
                worst_mid=max(worst_mid,*[abs(m[j]-(x[j]+y[j])/2) for j in range(2)])
                sx,cx=pair(m[0],1);sy,cy=pair(m[1],1)
                sx2,cx2=pair(m[0],2);sy2,cy2=pair(m[1],2)
                u,v=map(exact,controls[n,k]);velocity=[u*(-pi*sx*cy)+v*(-p2*sx2*cy2),u*(pi*cx*sy)+v*(p2*cx2*sy2)]
                worst_res=max(worst_res,*[abs(y[j]-x[j]-dt*velocity[j]-exact(residuals[n,j,k])) for j in range(2)])
    return dict(maximum_midpoint_identity_error=mp.nstr(worst_mid,30),maximum_residual_reconstruction_error=mp.nstr(worst_res,30),
                agreement_tolerance='1e-27',passed=worst_mid<mp.mpf('1e-27') and worst_res<mp.mpf('1e-27'),
                scope='Saved-array algebra,6000step-marker pairs; no state evolution; does not change original residual acceptance')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('result',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--expected-job',required=True);ap.add_argument('--expected-manifest',required=True);a=ap.parse_args()
    if a.out.exists():raise RuntimeError('refuse overwrite')
    mp.mp.dps=90;meta=json.loads((HERE/'probe_inputs/manifest.json').read_text());s=json.loads((a.result/'summary.json').read_text());checks=[];rows=[];saved_algebra={}
    def ck(name,value):checks.append(dict(name=name,passed=bool(value)))
    ck('expected job',s['job_id']==a.expected_job);ck('trusted input manifest',sha(HERE/'probe_inputs/manifest.json')==a.expected_manifest==s['input_manifest_sha256'])
    ck('input data three-way identity',sha(HERE/'probe_inputs/tracks.npz')==meta['tracks_sha256']==s['input_tracks_sha256'])
    ck('exact source set',set(s['source_sha256'])=={'gpu_probe.py','dd_triton.py','check_probe.py'})
    ck('source unchanged',s.get('source_after')==s['source_sha256']);ck('current source identities',all(sha(HERE/k)==v for k,v in s['source_sha256'].items()))
    ck('all modes completed',s['status']=='COMPLETE_SELECTED_PROBE')
    with np.load(HERE/'probe_inputs/tracks.npz',allow_pickle=False) as p:
        for mode in ['saved_counts','original_guard']:
            e=s['modes'].get(mode,{});path=a.result/e.get('artifact','missing');ck(mode+' artifact hash',path.exists() and sha(path)==e.get('sha256'))
            if not path.exists():continue
            with np.load(path,allow_pickle=False) as z:
                ck(mode+' inputs exact',all(np.array_equal(z[k],p[k]) for k in ['controls','x0','residual_limits']))
                st=z['states_high_low'];rs=z['signed_residuals'];mid=z['midpoints_high_low'];counts=z['newton_checks']
                ck(mode+' exact array layout',st.shape==(1001,4,6) and rs.shape==(1000,2,6) and mid.shape==(1000,4,6) and counts.shape==(1000,6) and all(v.dtype==np.float64 for v in [st,rs,mid]) and counts.dtype==np.int16)
                ck(mode+' complete and finite',e['completed_steps']==1000 and all(np.isfinite(v).all() for v in [st,rs,mid]))
                ck(mode+' original residual gate',np.all(np.max(abs(rs),axis=1)<=p['residual_limits']))
                ck(mode+' iterations1to30',np.all((counts>=1)&(counts<=30)))
                ck(mode+' exact initial state',np.array_equal(st[0,:2],p['x0']) and np.all(st[0,2:]==0))
                if mode=='saved_counts':ck('saved counts exact',np.array_equal(counts,p['newton_checks']))
                if e['completed_steps']==1000 and all(np.isfinite(v).all() for v in [st,rs,mid]):
                    saved_algebra[mode]=independent_residual_check(st,mid,rs,z['controls'])
                    ck(mode+' independent80 saved-array residual/midpoint',saved_algebra[mode]['passed'])
                for i,r in enumerate(meta['rows']):
                    end=[exact(st[-1,j,i])+exact(st[-1,j+2,i]) for j in range(2)]
                    errors={key:max(abs(v-mp.mpf(t)) for v,t in zip(end,r[key+'_endpoint'])) for key in ['fixed80','tight80']}
                    if mode=='saved_counts':ck(r['evaluation']+' DD implementation reference',errors['fixed80']<=mp.mpf(meta['fixed80_implementation_tolerance']))
                    rows.append(dict(mode=mode,**{k:r[k] for k in ['evaluation','marker','point','sign']},endpoint=[mp.nstr(v,50) for v in end],maximum_error_fixed80=mp.nstr(errors['fixed80'],30),maximum_error_tight80=mp.nstr(errors['tight80'],30),endpoint_round_to_FP64_error=mp.nstr(max(abs(exact(float(v))-v) for v in end),30)))
    out=dict(status='SELECTED_IMPLEMENTATION_SCREEN_PASS' if all(c['passed'] for c in checks) else 'SELECTED_SCREEN_FAIL',checks=checks,rows=rows,saved_array_algebra=saved_algebra,
        full_gradient_accuracy_claimed=False,scientific_taylor_criteria_unchanged=True,scope='Six tracks only; original_guard selected-track stopping differs from full-curve stop')
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(out['status']);return 0 if all(c['passed'] for c in checks) else 2
if __name__=='__main__':raise SystemExit(main())
