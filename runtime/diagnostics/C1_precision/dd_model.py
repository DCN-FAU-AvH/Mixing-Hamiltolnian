"""Diagnostic-only DD forward adapter; unchanged midpoint derivative formulas.

Accepted basis/Jacobian values are evaluated at the high/low midpoint then
rounded to FP64. Reverse and tangent formulas, Q, dt and epsilon are unchanged.
This is a testable mixed-precision candidate, not an asserted gradient repair.
Terminal edge subtraction precedes rounding, so endpoint lows are not dropped.
"""
import time,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import triton
from model_core import MarkerModel
from dd_triton import evaluate_kernel,commit_kernel,chords_kernel
from gpu_probe import constants


def matrix_stats(a,det):
    absolute=torch.abs(det)
    norm=torch.maximum(torch.abs(a[0,0])+torch.abs(a[0,1]),torch.abs(a[1,0])+torch.abs(a[1,1]))
    inv=torch.maximum(torch.abs(a[1,1])+torch.abs(a[0,1]),torch.abs(a[1,0])+torch.abs(a[0,0]))/absolute
    return torch.min(absolute),torch.max(norm*inv)


def matrix(jac,dt):
    a=-dt/2*jac;a[0,0]+=1;a[1,1]+=1
    det=a[0,0]*a[1,1]-a[0,1]*a[1,0]
    return a,det


def solve(a,det,b):
    return torch.stack(((a[1,1]*b[...,0,:]-a[0,1]*b[...,1,:])/det,
                       (-a[1,0]*b[...,0,:]+a[0,0]*b[...,1,:])/det),dim=-2)


class DDModel(MarkerModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.config['polar'] or self.n!=100000 or self.m!=1000 or self.dt!=.001 or self.midpoint_tol!=2e-16 or self.epsilon!=1e-8:
            raise ValueError('C1 fixed discretization required')
        self.backend='diagnostic_dd_delta_reduced_poly41'
        self.kernels=SimpleNamespace(maxiter=30)
        self.C=torch.tensor(constants(),dtype=torch.float64,device=self.device)
        self.options=dict(N=self.n,PER_MARKER=False,BLOCK=128,num_warps=4,enable_fp_fusion=False)
        self.grid=(triton.cdiv(self.n,128),)
        self.state=torch.empty((4,self.n),device=self.device,dtype=torch.float64)
        self.delta=torch.empty_like(self.state);self.next_delta=torch.empty_like(self.state);self.next_state=torch.empty_like(self.state)
        self.midpoint=torch.empty_like(self.state);self.residual=torch.empty((2,self.n),device=self.device,dtype=torch.float64)
        self.bj=torch.empty((8,self.n),device=self.device,dtype=torch.float64);self.det=torch.empty(self.n,device=self.device,dtype=torch.float64)
        self.chords=torch.empty((2,self.n-1),device=self.device,dtype=torch.float64)
        self._trajectory=None;self._trajectory_low=None;self._midpoints=None;self._coefficients=None
        self._counts=dict(forward_started=0,forward_completed=0,adjoints_completed=0,gradient_calls=0,value_calls=0)
        manifest=json.loads((Path(__file__).resolve().parent/'full_inputs/manifest.json').read_text())
        self.selected_indices=np.array(manifest['selected_marker_indices'],dtype=np.int64)
        self.selection=torch.from_numpy(self.selected_indices).to(self.device)
        self.invalidate_cache();self.reset_observations()

    def invalidate_cache(self):self._cache_complete=False
    def cache_statistics(self):return dict(self._counts,complete_cache=self._cache_complete)
    def reset_observations(self):
        self.forward_count=self.reverse_count=0
        self.forward_rows=torch.full((self.m,5),float('nan'),device=self.device,dtype=torch.float64)
        self.reverse_rows=torch.full((self.m,4),float('nan'),device=self.device,dtype=torch.float64)
        self.newton_checks=np.full(self.m,-1,dtype=np.int16);self.failure=None
        if hasattr(self,'selection'):
            self.selected_midpoints=torch.full((self.m,4,len(self.selected_indices)),float('nan'),device=self.device,dtype=torch.float64)
            self.selected_residuals=torch.full((self.m,2,len(self.selected_indices)),float('nan'),device=self.device,dtype=torch.float64)

    def accepted_basis_jacobian(self,n):
        b=self._coefficients[n]
        return b[:4].view(2,2,self.n),b[4:].view(2,2,self.n)

    def terminal(self):
        chords_kernel[self.grid](self.state,self.chords,N=self.n,BLOCK=128,num_warps=4,enable_fp_fusion=False)
        dist=torch.sqrt(torch.sum(self.chords**2,dim=0)+(self.epsilon/(self.n-1))**2)
        tangent=self.chords/dist[None]
        g=torch.zeros((2,self.n),device=self.device,dtype=torch.float64)
        g[:,0]=-tangent[:,0];g[:,-1]=tangent[:,-1];g[:,1:-1]=tangent[:,:-1]-tangent[:,1:]
        return torch.sum(dist),g

    @torch.no_grad()
    def objective(self,u,gradient=True):
        self.check_limit();self.invalidate_cache();self.reset_observations()
        if u.shape!=(1000,2) or u.dtype!=torch.float64 or u.device!=self.x0.device:raise ValueError('fixed C1 control required')
        self._counts['gradient_calls' if gradient else 'value_calls']+=1;self._counts['forward_started']+=1
        if self._trajectory is None:
            self._trajectory=torch.empty((self.m+1,2,self.n),device=self.device,dtype=torch.float64)
            self._trajectory_low=torch.empty_like(self._trajectory)
        if gradient and self._coefficients is None:
            self._coefficients=torch.empty((self.m,8,self.n),device=self.device,dtype=torch.float64)
            self._midpoints=torch.empty((self.m,4,self.n),device=self.device,dtype=torch.float64)
        self.state[:2]=self.x0;self.state[2:]=0
        self._trajectory[0]=self.state[:2];self._trajectory_low[0]=self.state[2:]
        try:
            for n in range(self.m):
                self.check_limit();self.delta.zero_()
                # Exactly the original global FP64 threshold expression.
                # state highs are nearest FP64 coordinate values, used only for scaling.
                limit=self.midpoint_tol*(1+torch.max(torch.abs(self.state[:2])))
                last_stats=None
                for k in range(30):
                    evaluate_kernel[self.grid](self.state,self.delta,u[n],self.C,self.next_delta,self.residual,self.midpoint,self.bj,self.det,**self.options)
                    if not bool(torch.isfinite(self.residual).all()):raise RuntimeError('Nonfinite DD midpoint residual')
                    r=torch.max(torch.abs(self.residual))
                    if bool(r<=limit):break
                    if bool(torch.any(torch.abs(self.det)<1e-14)):raise RuntimeError('Original Newton determinant guard')
                    a,d=matrix(self.bj[4:].view(2,2,self.n),self.dt)
                    last_stats=matrix_stats(a,d)
                    self.delta.copy_(self.next_delta)
                else:raise RuntimeError('Original30 Newton residual checks exhausted')
                commit_kernel[self.grid](self.state,self.delta,self.next_state,N=self.n,BLOCK=128,num_warps=4,enable_fp_fusion=False)
                self.state.copy_(self.next_state)
                self._trajectory[n+1]=self.state[:2];self._trajectory_low[n+1]=self.state[2:]
                if gradient:self._coefficients[n]=self.bj;self._midpoints[n]=self.midpoint
                self.selected_midpoints[n]=self.midpoint[:,self.selection]
                self.selected_residuals[n]=self.residual[:,self.selection]
                missing=torch.full((),float('nan'),device=self.device,dtype=torch.float64)
                det,cond=last_stats if last_stats is not None else (missing,missing)
                excess=torch.clamp(torch.maximum(-torch.min(self.state[:2]),torch.max(self.state[:2])-1),min=0)
                self.forward_rows[n]=torch.stack((r,limit,det,cond,excess));self.newton_checks[n]=k+1;self.forward_count+=1
            self._cache_complete=True;self._counts['forward_completed']+=1
            length,terminal_gradient=self.terminal();self.terminal_gradient=terminal_gradient
            penalty,grad=self.control_penalty(u);value=-length+penalty
            self.rounded_endpoint_length=torch.sum(torch.sqrt(torch.sum((self.state[:2,1:]-self.state[:2,:-1])**2,dim=0)+(self.epsilon/(self.n-1))**2))
            self.rounded_endpoint_length_difference=self.rounded_endpoint_length-length
            if not gradient:return value
            p=-terminal_gradient
            for n in range(self.m-1,-1,-1):
                if n%64==0:self.check_limit()
                basis,jac=self.accepted_basis_jacobian(n)
                a,det=matrix(jac.transpose(0,1),self.dt)
                if bool(torch.any(torch.abs(det)<1e-14)):raise RuntimeError('Original adjoint determinant guard')
                pm=solve(a,det,p);previous=2*pm-p
                # Retain original midpoint-adjoint reconstruction in gradient sum.
                pm=(previous+p)/2
                for k in range(2):grad[n,k]+=self.dt*torch.sum(pm*basis[k])
                residual=torch.stack((a[0,0]*pm[0]+a[0,1]*pm[1]-p[0],a[1,0]*pm[0]+a[1,1]*pm[1]-p[1]))
                absolute=torch.max(torch.abs(residual));normalized=absolute/torch.clamp(torch.max(torch.abs(p)),min=1)
                mindet,maxcond=matrix_stats(a,det);self.reverse_rows[n]=torch.stack((absolute,normalized,mindet,maxcond))
                p=previous;self.reverse_count+=1
            self._counts['adjoints_completed']+=1;return value,grad
        except BaseException as exc:
            self.failure=dict(stage='forward' if self.forward_count<self.m else 'adjoint',interval=self.forward_count if self.forward_count<self.m else self.m-1-self.reverse_count,error=repr(exc))
            self.invalidate_cache();raise
