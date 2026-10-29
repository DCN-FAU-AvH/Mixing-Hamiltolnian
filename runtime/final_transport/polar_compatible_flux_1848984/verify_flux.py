"""Independent saved compatible-flux observer; NumPy only, no solve/evolution.

Uses q=rho^2 radial quadrature for the potentials and direct conservative face
incidence for the matrices. It does not import the candidate adapter/assembler.
"""
from pathlib import Path
import numpy as np


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def maxabs(x):
    return float(np.max(np.abs(x))) if np.size(x) else 0.


def potentials(rf, dp, nphi, basis):
    phi=np.arange(nphi)*dp
    x=rf[:,None]*np.cos(phi);y=rf[:,None]*np.sin(phi)
    vmax=2.59807;radius=float(rf[-1])
    if basis==1:
        p=.5*vmax*(np.tanh(np.hypot(x,y))**2-np.tanh(radius)**2)
    else:
        a=radius/(1+np.sqrt(2.));b=radius-2*a;d=a+b
        p=np.zeros_like(x)
        nodes,weights=np.polynomial.legendre.leggauss(48)
        for cx,cy,cutoff in ((0,0,b),(d,0,a),(0,d,a),(-d,0,a),(0,-d,a)):
            q=(x-cx)**2+(y-cy)**2;mask=q<cutoff**2
            lo=q[mask];hi=cutoff**2;half=(hi-lo)/2;mid=(hi+lo)/2
            total=np.zeros_like(lo)
            for z,w in zip(nodes,weights):
                s2=mid+half*z;s=np.sqrt(s2)
                ratio=np.ones_like(s);np.divide(np.tanh(s),s,out=ratio,where=s>0)
                total+=w*.5*vmax*ratio/np.cosh(s)**2*(1-s2/cutoff**2)**3
            p[mask]-=half*total
    p[0]=p[0,0];p[-1]=0
    return p


def incidence(psi,area):
    nr,nphi=area.shape
    cells=np.arange(nr*nphi).reshape(nr,nphi)
    fr=psi-np.roll(psi,-1,axis=1)
    fp=psi[1:]-psi[:-1]
    left=cells[:-1].ravel();right=cells[1:].ravel();flux=fr[1:-1].ravel()
    angular_left=cells.ravel();angular_right=np.roll(cells,-1,axis=1).ravel()
    angular_flux=np.roll(fp,-1,axis=1).ravel()
    rows=np.concatenate([left,right,angular_left,angular_right])
    cols=np.concatenate([right,left,angular_right,angular_left])
    values=np.concatenate([flux/(2*area[:-1].ravel()),-flux/(2*area[1:].ravel()),
                           angular_flux/(2*area.ravel()),-angular_flux/(2*np.roll(area,-1,axis=1).ravel())])
    return rows,cols,values,fr,fp


def verify_saved_fluxes(run,grid):
    run=Path(run);area=grid['Area'];nr,nphi=area.shape;eps=np.finfo(float).eps
    result=dict(passed=True,bases=[],scope='Shared vertex/face identities, independent smooth potential quadrature, conservative-incidence matrix and algebra; no transport')
    for basis in (1,2):
        z=archive(run/f'vertex_flux_basis{basis}.npz');a=archive(run/f'actual_A{basis}.npz')
        psi=z['psi'];expected=potentials(grid['r_faces'],float(grid['dphi']),nphi,basis)
        rows,cols,values,fr,fp=incidence(psi,area)
        key=rows*(nr*nphi)+cols;actual_key=a['indices'][0]*(nr*nphi)+a['indices'][1]
        order=np.argsort(key);actual_order=np.argsort(actual_key)
        same_indices=np.array_equal(key[order],actual_key[actual_order])
        matrix_error=(maxabs((values[order]-a['values'][actual_order]) /
                            (eps*np.maximum(1,np.abs(values[order])))) if same_indices else float('inf'))
        aw=area.ravel();r=a['indices'][0];c=a['indices'][1];v=a['values']
        aone=np.bincount(r,weights=v,minlength=nr*nphi)
        mass=np.bincount(c,weights=v*aw[r],minlength=nr*nphi)
        row_scale=np.bincount(r,weights=np.abs(v),minlength=nr*nphi)
        reverse=np.searchsorted(actual_key[actual_order],c*(nr*nphi)+r)
        reverse_index=actual_order[reverse]
        skew=aw[r]*v+aw[c]*v[reverse_index]
        details=dict(basis=basis,vertex_quad_max_difference=maxabs(psi-expected),
            matrix_roundoff_units=matrix_error,A_one_max=maxabs(aone),mass_column_max=maxabs(mass),
            weighted_skew_max=maxabs(skew),A_one_roundoff_units=maxabs(aone/(eps*np.maximum(1,row_scale))),
            radial_flux_identity_error=maxabs(fr-z['radial_flux']),angular_flux_identity_error=maxabs(fp-z['angular_flux']),
            integrated_divergence=maxabs(fr[1:]-fr[:-1]+np.roll(fp,-1,axis=1)-fp))
        details['passed']=bool(same_indices and matrix_error<=64 and details['A_one_roundoff_units']<=64 and
            details['vertex_quad_max_difference']<=64*eps and maxabs(mass)<=64*eps and maxabs(skew)<=64*eps and
            np.array_equal(fr,z['radial_flux']) and np.array_equal(fp,z['angular_flux']) and
            not np.any(fr[0]) and not np.any(fr[-1]))
        result['bases'].append(details);result['passed'] &= details['passed']
    return result
