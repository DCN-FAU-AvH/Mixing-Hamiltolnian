"""Stream the frozen original Cartesian State.solve, adding true-residual gates.

Nodal controls, two consecutive control-index averages, cell/face averages,
per-step face projection, cfl=.9 subdivision and original GMRES call are
retained. The projection's same discrete Poisson solve now uses stable DCT,
explicitly replacing original CG. No cached basis projection or timestep change.
The original finite-only success rule is strengthened, never relaxed.
"""
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from fast_cartesian_norm import FastCartesianNorm

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'original_runtime'
PINS = {
    'shared_cartesian/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'shared_cartesian/tools.py': '55259e7a4d0903708b776a55c1699e651cce34ef910afebe9fef9266e509bed3',
    'shared_cartesian/mix_norm.py': '6dbae3013c588dfd1e298b7069ee5cd426282ed083f72882fa79ea6ff987e235',
    'shared_cartesian/FONC_mixnorm.py': 'c91e23daad34043f9d69ba01a791b871c48a749e894f5032b58a750e89c5af2c',
    'scalar_report.py': 'ad0410140ca9242945c3871d8d0da3595779d4a6145b6aec453b92e54d81d7bb',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_original():
    manifest = json.loads((RUNTIME/'SOURCE_MANIFEST.json').read_text())
    if set(manifest['files']) != set(PINS):
        raise RuntimeError('Original manifest file-set changed')
    for name, pin in PINS.items():
        if sha(RUNTIME/name) != pin or manifest['files'][name]['sha256'] != pin:
            raise RuntimeError('Original runtime hash mismatch: '+name)
    expected = { 'shared_cartesian': RUNTIME/'shared_cartesian/__init__.py',
                 'shared_cartesian.tools': RUNTIME/'shared_cartesian/tools.py',
                 'shared_cartesian.mix_norm': RUNTIME/'shared_cartesian/mix_norm.py',
                 'shared_cartesian.FONC_mixnorm': RUNTIME/'shared_cartesian/FONC_mixnorm.py'}
    for name, path in expected.items():
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != path.resolve():
            raise RuntimeError('Conflicting import already loaded: '+name)
    sys.path.insert(0, str(RUNTIME))
    try:
        original = importlib.import_module('shared_cartesian.FONC_mixnorm')
    finally:
        sys.path.pop(0)
    for name, path in expected.items():
        if name not in sys.modules or Path(sys.modules[name].__file__).resolve() != path.resolve():
            raise RuntimeError('Original dependency closure mismatch: '+name)
    return original, manifest


def raw_original_L(phi, vx, vy, h):
    """Original flux arithmetic WITHOUT its final nan_to_num masking."""
    H, W = phi.shape
    fx = torch.zeros((H, W+1), device=phi.device, dtype=phi.dtype)
    fy = torch.zeros((H+1, W), device=phi.device, dtype=phi.dtype)
    fx[:, 1:-1] = vx[:, 1:-1]*(0.5*(phi[:, :-1]+phi[:, 1:]))
    fy[1:-1, :] = vy[1:-1, :]*(0.5*(phi[:-1, :]+phi[1:, :]))
    dx = (fx[:, 1:]-fx[:, :-1])/h
    dy = (fy[1:, :]-fy[:-1, :])/h
    return -(dx+dy)


def true_residual(lhs, rhs, tol):
    finite = bool(torch.isfinite(lhs).all() and torch.isfinite(rhs).all())
    absolute = float(torch.linalg.vector_norm(lhs-rhs).item())
    bnorm = float(torch.linalg.vector_norm(rhs).item())
    relative = absolute/(bnorm if bnorm > 0 else 1.0)
    return {'status': 'PASS' if finite and math.isfinite(relative) and relative <= tol else 'FAIL',
            'finite': finite, 'absolute_residual': absolute, 'rhs_l2': bnorm,
            'relative_true_residual': relative, 'tolerance': tol}


@torch.no_grad()
def original_norm_guard(theta, eta, h, tol=1e-8):
    """Original Torch norm stencil and gradient, independent of DCT/NumPy."""
    N = theta.shape[0]
    f = theta-torch.mean(theta)
    b = (h**2)*f.flatten()
    u = eta.view(N, N)
    p = F.pad(u[None, None], (1,1,1,1), mode='replicate')[0,0]
    Au = p[1:-1,2:]+p[1:-1,:-2]+p[2:,1:-1]+p[:-2,1:-1]-4.0*u
    diag = true_residual(Au.flatten(), b, tol)
    ux, uy = torch.zeros_like(u), torch.zeros_like(u)
    ux[1:-1,:]=(u[2:,:]-u[:-2,:])/(2*h)
    uy[:,1:-1]=(u[:,2:]-u[:,:-2])/(2*h)
    ux[0,:]=(u[1,:]-u[0,:])/h
    ux[-1,:]=(u[-1,:]-u[-2,:])/h
    uy[:,0]=(u[:,1]-u[:,0])/h
    uy[:,-1]=(u[:,-1]-u[:,-2])/h
    value = float(torch.sqrt(torch.sum(ux**2+uy**2)*(h**2)).item())
    diag.update({'norm':value, 'potential_mean':float(u.mean().item()),
                 'weighted_absolute_residual':h*diag['absolute_residual']})
    if not math.isfinite(value):
        diag['status']='FAIL'
    return value, diag


class StrictCartesianTransport:
    def __init__(self, control, *, N=500, steps=1000, T=1.0, device='cpu', logger=None, check_limit=None, projection_backend='dct'):
        self.original, self.manifest = load_original()
        self.N, self.steps, self.T = int(N), int(steps), float(T)
        self.h=1.0/self.N
        self.device=torch.device(device)
        self.logger = logger or (lambda kind, row: None)
        self.check_limit = check_limit or (lambda: None)
        if projection_backend not in ('dct','original_cg'):
            raise ValueError('Unknown projection backend')
        self.projection_backend=projection_backend
        self.projection_solver=FastCartesianNorm(self.N,h=self.h,residual_tol=1e-12)
        u=torch.as_tensor(control,device=self.device,dtype=torch.float64)
        if u.shape != (self.steps,2) or not bool(torch.isfinite(u).all()):
            raise ValueError('Control must be finite with shape (steps,2)')
        self.times=torch.linspace(0,self.T,self.steps+1,device=self.device,dtype=torch.float64)
        coordinates=torch.linspace(0,1,self.N+1,device=self.device,dtype=torch.float64)
        Y,X=torch.meshgrid(coordinates,coordinates,indexing='ij')
        XY=torch.stack((X,Y),dim=0)
        self.state=self.original.State(XY,self.h,self.times,u[:,0],u[:,1],self.device,'example1')
        Yc=0.25*(Y[:-1,:-1]+Y[1:,:-1]+Y[:-1,1:]+Y[1:,1:])
        self.theta0=torch.tanh((Yc-0.5)/0.01).to(torch.float64)
        self.cn_count=0
        self.projection_count=0
        self.completed_steps=0
        self.forward_seconds=0.0
        self.failed_state=None

    @torch.no_grad()
    def advance(self, x, n):
        self.check_limit()
        started=time.perf_counter()
        orig=self.original
        dt=float((self.times[n+1]-self.times[n]).item())
        vmid=0.5*(self.state._v_center_cell(n)+self.state._v_center_cell(n+1))
        if not bool(torch.isfinite(vmid).all()):
            raise RuntimeError('Nonfinite velocity before original masking')
        vmid=orig._nz(vmid.to(torch.float64)); orig._finite(vmid,'v_mid(fwd)')
        rawx,rawy=orig.build_face_velocities_from_cell(vmid,self.h)
        div=orig.div_faces(rawx,rawy,self.h)
        # Original CG already removes rhs mean and potential mean. Keep both.
        # Stable DCT changes the solver, not the discrete Poisson/face operator.
        rhs=div-div.mean()
        if self.projection_backend=='original_cg':
            p=orig.cg_poisson_neumann(div,self.h)
            dct_diag=None
        else:
            rhs_numpy=rhs.cpu().numpy()
            potential,_,dct_diag=self.projection_solver.solve(rhs_numpy,meanfree_rhs=rhs_numpy)
            p=torch.from_numpy(potential).to(device=self.device,dtype=torch.float64)
            p=p-p.mean()
        proj=true_residual(orig.laplace_neumann(p,self.h),rhs,1e-12)
        gx,gy=orig.grad_p_to_faces(p,self.h)
        vx,vy=rawx-gx,rawy-gy
        vx[:,0]=0.0; vx[:,-1]=0.0; vy[0,:]=0.0; vy[-1,:]=0.0
        proj.update({'step':n,'solver':self.projection_backend,'original_cg_cap':500,
                     'original_rhs_mean_removed':True,'divergence_mean_before_projection':float(div.mean().item()),
                     'rhs_mean_after_original_subtraction':float(rhs.mean().item()),'dct_diagnostic':dct_diag,
                     'post_projection_divergence_maxabs':float(orig.div_faces(vx,vy,self.h).abs().max().item())})
        self.projection_count+=1
        self.logger('projection',proj)
        if proj['status']!='PASS':
            self.failed_state={'projection_p':p,'projection_rhs':rhs,'vx':vx,'vy':vy}
            raise RuntimeError('Projection original-operator true residual failed at macro step '+str(n))
        spd=torch.sqrt(vmid[0]**2+vmid[1]**2)
        vmax=torch.nan_to_num(spd,nan=0.0,posinf=0.0,neginf=0.0).max().item()
        nsub=max(1,int(math.ceil((vmax*dt/self.h)/0.9)))
        dt_sub=dt/nsub
        x=x.clone()
        for sub in range(nsub):
            self.check_limit()
            substarted=time.perf_counter()
            Lx=orig.L_operator_faces(x,vx,vy,self.h)
            RHS=orig._nz(x+0.5*dt_sub*Lx); orig._finite(RHS,'RHS(fwd)')
            def A_op(z):
                return orig._nz(orig.L_operator_faces(z,vx,vy,self.h))
            def A_lin(z):
                return orig._nz(z-0.5*dt_sub*A_op(z))
            newx=orig.solve_linear_with_fallback(A_lin,RHS,x,kind='fwd',dt_sub=dt_sub)
            # Guard BOTH unmasked sides of the original CN equation.
            raw_rhs=x+0.5*dt_sub*raw_original_L(x,vx,vy,self.h)
            raw_lhs=newx-0.5*dt_sub*raw_original_L(newx,vx,vy,self.h)
            diag=true_residual(raw_lhs,raw_rhs,1e-12)
            diag.update({'step':n,'substep':sub,'substeps':nsub,'dt_sub':dt_sub,
                         'solver':'original_gmres_with_original_fallback',
                         'max_iter':2000,'restart':40,'iterations_reported_by_original':None,
                         'seconds':time.perf_counter()-substarted})
            self.cn_count+=1
            self.logger('transport',diag)
            if diag['status']!='PASS':
                self.failed_state={'theta_old':x,'theta_attempt':newx,'raw_rhs':raw_rhs,'raw_lhs':raw_lhs,'vx':vx,'vy':vy}
                raise RuntimeError('Original CN true residual failed at macro/substep '+str((n,sub)))
            x=newx
        self.completed_steps=n+1
        self.forward_seconds+=time.perf_counter()-started
        return x
