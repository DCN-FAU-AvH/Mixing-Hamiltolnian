"""Evaluation-only graph-backed variant of the reviewed C1 trajectory cache."""
import torch
from cached_marker import CachedMarkerModel, compute_length, terminal_length_gradient
from graph_marker import C1CudaGraphs, SplitC1Arithmetic


class GraphCachedMarkerModel(CachedMarkerModel):
    def __init__(self,*args,backend='cuda_graph',**kwargs):
        super().__init__(*args,**kwargs)
        if backend=='cuda_graph':
            self.kernels=C1CudaGraphs(self.x0,self.dt,self.midpoint_tol,check_limit=self.check_limit)
        elif backend=='eager_split':
            self.kernels=SplitC1Arithmetic(self.dt,self.midpoint_tol,check_limit=self.check_limit)
        else:raise ValueError('Unknown C1 arithmetic backend')
        self.backend=backend

    def step(self,x,un):
        return self.kernels.step(x,un)

    @torch.no_grad()
    def objective(self,u,gradient=True):
        # Same cache state transitions and penalty/terminal expressions as the
        # reviewed cached_marker.py; only each reverse n uses the split kernel.
        if gradient:self._gradient_calls+=1
        else:self._value_calls+=1
        try:
            self.check_limit()
            if u.shape!=(self.m,self.config["modes"]) or u.dtype!=torch.float64 or u.device!=self.x0.device:
                raise ValueError('Expected a float64 control of the configured mode count on the model device')
            reuse=(gradient and self._cache_complete and self._cache_control is not None
                   and torch.equal(u,self._cache_control))
            if reuse:
                x=self._trajectory[self.m];self._gradient_cache_hits+=1
            else:x=self._forward_cache(u)
            penalty,penalty_gradient=self.control_penalty(u)
            value=-compute_length(x,self.epsilon)+penalty
            if not gradient:return value
            p=-terminal_length_gradient(x,self.epsilon)
            grad=penalty_gradient
            indices=[0]+list(range(self.checkpoint,self.m,self.checkpoint))+[self.m]
            for c in range(len(indices)-2,-1,-1):
                self.check_limit();start,end=indices[c],indices[c+1]
                for n in range(end-1,start-1,-1):
                    if (end-1-n)%64==0:self.check_limit()
                    p,row=self.kernels.reverse(self._trajectory[n],self._trajectory[n+1],u[n],p,grad[n])
                    grad[n].copy_(row)
            self.check_limit();self._adjoint_sweeps+=1
            return value,grad
        except BaseException:
            self.invalidate_cache();raise
