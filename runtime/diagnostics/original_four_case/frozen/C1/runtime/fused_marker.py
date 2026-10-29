"""Experimental C1 FP64 Triton pointwise blocks inside the reviewed CUDA graphs.

No optimizer policy is supplied or changed. CUDA compilation/equality/performance
must be measured: a successful import is not a numerical validation. The three
forward/two reverse host boundaries and Torch reductions remain unchanged.
"""
import torch
from graph_marker import C1CudaGraphs, SplitC1Arithmetic
from graph_cached_marker import GraphCachedMarkerModel


def original_constants(dt):
    """Host Python arithmetic is intentional: exactly the original constants."""
    return [0.,1.,2.,.5,torch.pi,-torch.pi,2*torch.pi,-2*torch.pi,
            torch.pi**2,-torch.pi**2,4*torch.pi**2,-4*torch.pi**2,dt,-dt/2]


class FusedC1CudaGraphs(C1CudaGraphs):
    """Single-owner fixed buffers; all JIT/warmup/capture occurs in __init__."""
    @torch.no_grad()
    def __init__(self,x0,dt,tol=2e-16,maxiter=30,check_limit=None):
        if not torch.cuda.is_available() or x0.device.type!='cuda':
            raise RuntimeError('FusedC1CudaGraphs requires CUDA; no CPU fallback')
        if x0.dtype!=torch.float64 or x0.ndim!=2 or x0.shape[0]!=2 or not x0.is_contiguous():
            raise ValueError('Expected contiguous C1 state shape (2,N), float64')
        # Lazy import means CPU guard/import checks do not require Triton.
        from triton_pointwise import (residual_kernel,forward_matrix_kernel,
            update_kernel,reverse_matrix_kernel,reverse_update_kernel)
        import triton
        SplitC1Arithmetic.__init__(self,dt,tol,maxiter,check_limit)
        self.check_limit()
        self.shape=tuple(x0.shape);self.device=x0.device;self.n=x0.shape[1]
        self.x=x0.detach().clone();self.y=x0.detach().clone();self.xnext=x0.detach().clone()
        self.u=torch.zeros(2,dtype=torch.float64,device=self.device)
        self.p=torch.zeros_like(self.x);self.gradient_row=torch.zeros_like(self.u)
        self.constants=torch.tensor(original_constants(dt),dtype=torch.float64,device=self.device)
        self.mid=torch.empty_like(self.x);self.res=torch.empty_like(self.x)
        self.trig=torch.empty((8,self.n),dtype=torch.float64,device=self.device)
        self.a=torch.empty((2,2,self.n),dtype=torch.float64,device=self.device)
        self.det=torch.empty(self.n,dtype=torch.float64,device=self.device)
        self.reverse_mid=torch.empty_like(self.x)
        self.reverse_trig=torch.empty_like(self.trig)
        self.reverse_a=torch.empty_like(self.a);self.reverse_det=torch.empty_like(self.det)
        self.previous_p=torch.empty_like(self.p)
        self.products=torch.empty((2,2,self.n),dtype=torch.float64,device=self.device)
        self.block=128
        grid=(triton.cdiv(self.n,self.block),)
        options=dict(N=self.n,BLOCK=self.block,num_warps=4,enable_fp_fusion=False)
        self.compilation_policy=dict(enable_fp_fusion=False,pointwise_rounding='libdevice *_rn',
            constants='host Python float64 buffer',block_size=self.block,num_warps=4,
            reductions='unchanged Torch shapes and operations',
            constructor_contains_all_five_kernel_first_launches=True)

        def residual():
            residual_kernel[grid](self.x,self.y,self.u,self.constants,self.mid,self.res,self.trig,**options)
            finite=torch.isfinite(self.res).all()
            converged=torch.max(torch.abs(self.res))<=self.tol*(1+torch.max(torch.abs(self.x)))
            return self.mid,self.res,finite,converged
        self.residual_graph,self.residual_output=self._capture(residual)

        def matrix():
            forward_matrix_kernel[grid](self.trig,self.u,self.constants,self.a,self.det,**options)
            singular=torch.any(torch.abs(self.det)<1e-14)
            return self.a,self.det,singular
        self.matrix_graph,self.matrix_output=self._capture(matrix)

        def update():
            update_kernel[grid](self.y,self.a,self.det,self.res,**options)
            return self.y
        self.update_graph,self.update_output=self._capture(update)

        def reverse_matrix():
            reverse_matrix_kernel[grid](self.x,self.xnext,self.u,self.constants,
                self.reverse_mid,self.reverse_trig,self.reverse_a,self.reverse_det,**options)
            singular=torch.any(torch.abs(self.reverse_det)<1e-14)
            return self.reverse_mid,self.reverse_a,self.reverse_det,singular
        self.reverse_matrix_graph,self.reverse_matrix_output=self._capture(reverse_matrix)

        def reverse_update():
            reverse_update_kernel[grid](self.p,self.reverse_a,self.reverse_det,
                self.reverse_trig,self.constants,self.previous_p,self.products,**options)
            updated=self.gradient_row.clone()
            for k in range(2):
                updated[k]+=self.dt*torch.sum(self.products[k])
            return self.previous_p,updated
        self.reverse_update_graph,self.reverse_update_output=self._capture(reverse_update)
        torch.cuda.synchronize(self.device)
        self.check_limit()


class FusedCachedMarkerModel(GraphCachedMarkerModel):
    """Same full objective, cache semantics and reverse loop, fused local blocks."""
    def __init__(self,*args,**kwargs):
        if 'backend' in kwargs:
            raise ValueError('FusedCachedMarkerModel has one explicit CUDA backend')
        super().__init__(*args,backend='eager_split',**kwargs)
        self.kernels=FusedC1CudaGraphs(self.x0,self.dt,self.midpoint_tol,check_limit=self.check_limit)
        self.backend='triton_pointwise_cuda_graph'
