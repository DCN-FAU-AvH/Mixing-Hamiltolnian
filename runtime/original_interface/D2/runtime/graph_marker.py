"""Local C1 CUDA-graph kernel prototype; no optimizer integration.

Only fixed-shape arithmetic is captured. Newton finite/convergence/singularity
decisions stay on the host, in the original order. All returned tensors own
their storage; graph outputs must not overwrite a caller's previous state/p.
"""
import torch
from utils.tools import get_b1_b2, get_grad_b1_b2


def residual_body(x,y,u,dt,tol):
    mid=(x+y)/2
    velocity=sum(uk*b for uk,b in zip(u,get_b1_b2(mid)))
    res=y-x-dt*velocity
    finite=torch.isfinite(res).all()
    converged=torch.max(torch.abs(res))<=tol*(1+torch.max(torch.abs(x)))
    return mid,res,finite,converged


def forward_matrix(mid,u,dt):
    a=-dt/2*sum(uk*g for uk,g in zip(u,get_grad_b1_b2(mid)))
    a[0,0]+=1;a[1,1]+=1
    det=a[0,0]*a[1,1]-a[0,1]*a[1,0]
    singular=torch.any(torch.abs(det)<1e-14)
    return a,det,singular


def solve_after_check(a,b,det):
    return torch.stack(((a[1,1]*b[0]-a[0,1]*b[1])/det,
                        (-a[1,0]*b[0]+a[0,0]*b[1])/det))


def reverse_matrix(x,xnext,u,dt):
    xm=(x+xnext)/2
    jac=sum(uk*j for uk,j in zip(u,get_grad_b1_b2(xm)))
    a=-dt/2*jac.transpose(0,1)
    a[0,0]+=1;a[1,1]+=1
    det=a[0,0]*a[1,1]-a[0,1]*a[1,0]
    singular=torch.any(torch.abs(det)<1e-14)
    return xm,a,det,singular


def reverse_update(xm,a,det,p,gradient_row,dt):
    mid=solve_after_check(a,p,det)
    previous_p=2*mid-p
    pm=(p+previous_p)/2
    updated=gradient_row.clone()
    for k,v in enumerate(get_b1_b2(xm)):
        updated[k]+=dt*torch.sum(pm*v)
    return previous_p,updated


def singular_check(flag):
    if bool(flag):raise RuntimeError('Singular midpoint Jacobian; reduce the time step.')


class SplitC1Arithmetic:
    """Eager form of the same split arithmetic, also usable in CPU fixtures."""
    def __init__(self,dt,tol=2e-16,maxiter=30,check_limit=None):
        self.dt,self.tol,self.maxiter=dt,tol,maxiter
        self.check_limit=check_limit or (lambda:None)
        self.last_newton_checks=0

    @torch.no_grad()
    def step(self,x,u):
        y=x.clone();self.last_newton_checks=0
        for _ in range(self.maxiter):
            self.check_limit();self.last_newton_checks+=1
            mid,res,finite,converged=residual_body(x,y,u,self.dt,self.tol)
            if not bool(finite):raise RuntimeError('Nonfinite midpoint residual.')
            if bool(converged):return y
            a,det,singular=forward_matrix(mid,u,self.dt)
            singular_check(singular)
            y=y-solve_after_check(a,res,det)
        raise RuntimeError('Midpoint Newton iteration failed; reduce the time step.')

    @torch.no_grad()
    def reverse(self,x,xnext,u,p,gradient_row):
        self.check_limit()
        xm,a,det,singular=reverse_matrix(x,xnext,u,self.dt)
        singular_check(singular)
        result=reverse_update(xm,a,det,p,gradient_row,self.dt)
        self.check_limit()
        return result


class C1CudaGraphs(SplitC1Arithmetic):
    """Three forward and two reverse graphs, with fixed long-lived buffers.

    Construction/capture must be isolated from other CUDA work in this process.
    This object is single-owner, single-stream, non-reentrant. Shape, dt and tol
    are fixed until reconstruction. CPU use is explicitly rejected.
    """
    @torch.no_grad()
    def __init__(self,x0,dt,tol=2e-16,maxiter=30,check_limit=None):
        if not torch.cuda.is_available() or x0.device.type!='cuda':
            raise RuntimeError('C1CudaGraphs requires a CUDA tensor and available CUDA')
        if x0.dtype!=torch.float64 or x0.ndim!=2 or x0.shape[0]!=2:
            raise ValueError('Expected C1 state shape (2,N), float64')
        super().__init__(dt,tol,maxiter,check_limit)
        self.shape=tuple(x0.shape);self.device=x0.device
        self.x=x0.detach().clone();self.y=x0.detach().clone();self.xnext=x0.detach().clone()
        self.u=torch.zeros(2,dtype=torch.float64,device=self.device)
        self.p=torch.zeros_like(self.x);self.gradient_row=torch.zeros_like(self.u)
        # Each capture is replayed once before any dependent graph is warmed.
        # All warmups use zero controls, so placeholder matrices are nonsingular.
        self.residual_graph,self.residual_output=self._capture(
            lambda:residual_body(self.x,self.y,self.u,self.dt,self.tol))
        self.matrix_graph,self.matrix_output=self._capture(
            lambda:forward_matrix(self.residual_output[0],self.u,self.dt))
        def update():
            a,det,_=self.matrix_output
            self.y.copy_(self.y-solve_after_check(a,self.residual_output[1],det))
            return self.y
        self.update_graph,self.update_output=self._capture(update)
        self.reverse_matrix_graph,self.reverse_matrix_output=self._capture(
            lambda:reverse_matrix(self.x,self.xnext,self.u,self.dt))
        self.reverse_update_graph,self.reverse_update_output=self._capture(
            lambda:reverse_update(*self.reverse_matrix_output[:3],self.p,self.gradient_row,self.dt))
        torch.cuda.synchronize(self.device)

    def _capture(self,fn):
        self.check_limit()
        current=torch.cuda.current_stream(self.device)
        warm=torch.cuda.Stream(device=self.device);warm.wait_stream(current)
        with torch.cuda.stream(warm):
            for _ in range(3):temporary=fn()
        current.wait_stream(warm)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):output=fn()
        graph.replay()
        # Keep output references alive; separate graph-private pools avoid
        # cross-graph pool reuse invalidating an input/output's fixed pointer.
        del temporary
        return graph,output

    def _check(self,x,u):
        if tuple(x.shape)!=self.shape or x.dtype!=torch.float64 or x.device!=self.device:
            raise ValueError('Captured C1 state shape/dtype/device changed')
        if tuple(u.shape)!=(2,) or u.dtype!=torch.float64 or u.device!=self.device:
            raise ValueError('Captured C1 interval control shape/dtype/device changed')

    @torch.no_grad()
    def step(self,x,u):
        self._check(x,u);self.check_limit()
        self.x.copy_(x);self.y.copy_(x);self.u.copy_(u)
        self.last_newton_checks=0
        for _ in range(self.maxiter):
            self.check_limit();self.last_newton_checks+=1
            self.residual_graph.replay()
            if not bool(self.residual_output[2]):raise RuntimeError('Nonfinite midpoint residual.')
            if bool(self.residual_output[3]):
                result=self.y.clone();self.check_limit();return result
            # No matrix or update work is replayed for an already converged y.
            self.matrix_graph.replay();singular_check(self.matrix_output[2])
            self.check_limit();self.update_graph.replay()
        raise RuntimeError('Midpoint Newton iteration failed; reduce the time step.')

    @torch.no_grad()
    def reverse(self,x,xnext,u,p,gradient_row):
        self._check(x,u);self._check(xnext,u)
        if tuple(p.shape)!=self.shape or p.dtype!=torch.float64 or p.device!=self.device:
            raise ValueError('Captured adjoint shape/dtype/device changed')
        if tuple(gradient_row.shape)!=(2,) or gradient_row.dtype!=torch.float64 or gradient_row.device!=self.device:
            raise ValueError('Captured coordinate-gradient row changed')
        self.check_limit()
        self.x.copy_(x);self.xnext.copy_(xnext);self.u.copy_(u)
        self.p.copy_(p);self.gradient_row.copy_(gradient_row)
        self.reverse_matrix_graph.replay();singular_check(self.reverse_matrix_output[3])
        self.check_limit();self.reverse_update_graph.replay()
        previous_p,updated=self.reverse_update_output
        # A later replay cannot overwrite old p before pm is formed, nor a
        # gradient row/state the caller has retained in a trajectory archive.
        result=previous_p.clone(),updated.clone()
        self.check_limit()
        return result
