"""Four-mode extension of the retained Cartesian five-graph FP64 backend.

The control has four entries but spatial states and Newton/adjoint matrices
remain two dimensional. Full-trajectory cache and the C optimizer are reused;
this module supplies no optimization policy and performs no remeshing.
"""
import math
import torch
from cached_marker import CachedMarkerModel
from graph_cached_marker import GraphCachedMarkerModel
from graph_marker import C1CudaGraphs, SplitC1Arithmetic, singular_check


def original_constants(dt):
    constants = [0., 1., 2., .5, math.pi, dt, -dt / 2]
    for k in range(1, 5):
        kpi = k * math.pi
        square = kpi * kpi
        constants.extend([float(k), kpi, -kpi, square, -square])
    return constants


class FusedN4CudaGraphs(C1CudaGraphs):
    """Standalone graph scratch; constructor includes dummy reverse capture.

    No full trajectory is allocated here. step() and reverse() return owned
    tensors via the retained C1 graph conventions. This class is single-owner,
    single-stream, non-reentrant; all captured tensor addresses remain fixed.
    """
    @torch.no_grad()
    def __init__(self, x0, dt, tol=2e-16, maxiter=30, check_limit=None):
        if not torch.cuda.is_available() or x0.device.type != 'cuda':
            raise RuntimeError('FusedN4CudaGraphs requires CUDA; no CPU fallback')
        if x0.dtype != torch.float64 or x0.ndim != 2 or x0.shape[0] != 2 or not x0.is_contiguous():
            raise ValueError('Expected contiguous N4 state shape (2,N), float64')
        from n4_triton_pointwise import (residual_kernel, forward_matrix_kernel,
            update_kernel, reverse_matrix_kernel, reverse_update_kernel)
        import triton
        SplitC1Arithmetic.__init__(self, dt, tol, maxiter, check_limit)
        self.check_limit()
        self.shape, self.device, self.n = tuple(x0.shape), x0.device, x0.shape[1]
        self.x = x0.detach().clone()
        self.y = x0.detach().clone()
        self.xnext = x0.detach().clone()
        self.u = torch.zeros(4, dtype=torch.float64, device=self.device)
        self.p = torch.zeros_like(self.x)
        self.gradient_row = torch.zeros_like(self.u)
        self.constants = torch.tensor(original_constants(dt), dtype=torch.float64, device=self.device)
        self.mid = torch.empty_like(self.x)
        self.res = torch.empty_like(self.x)
        self.trig = torch.empty((16, self.n), dtype=torch.float64, device=self.device)
        self.a = torch.empty((2, 2, self.n), dtype=torch.float64, device=self.device)
        self.det = torch.empty(self.n, dtype=torch.float64, device=self.device)
        self.reverse_mid = torch.empty_like(self.x)
        self.reverse_trig = torch.empty_like(self.trig)
        self.reverse_a = torch.empty_like(self.a)
        self.reverse_det = torch.empty_like(self.det)
        self.previous_p = torch.empty_like(self.p)
        self.products = torch.empty((4, 2, self.n), dtype=torch.float64, device=self.device)
        self.block = 128
        grid = (triton.cdiv(self.n, self.block),)
        options = dict(N=self.n, BLOCK=self.block, num_warps=4, enable_fp_fusion=False)
        self.compilation_policy = dict(enable_fp_fusion=False,
            pointwise_rounding='libdevice *_rn', mode_count=4,
            constants='host k*pi then square=(k*pi)*(k*pi), same as n4_basis',
            block_size=self.block, num_warps=4,
            mode_accumulation='sequential k=1,2,3,4, matching Python sum',
            reductions='one unchanged contiguous (2,N) Torch sum per mode',
            graph_boundaries='three forward and two reverse, retained host decisions',
            constructor_contains_all_five_kernel_first_launches=True)

        def residual():
            residual_kernel[grid](self.x, self.y, self.u, self.constants,
                                  self.mid, self.res, self.trig, **options)
            finite = torch.isfinite(self.res).all()
            converged = torch.max(torch.abs(self.res)) <= self.tol * (1 + torch.max(torch.abs(self.x)))
            return self.mid, self.res, finite, converged
        self.residual_graph, self.residual_output = self._capture(residual)

        def matrix():
            forward_matrix_kernel[grid](self.trig, self.u, self.constants, self.a, self.det, **options)
            singular = torch.any(torch.abs(self.det) < 1e-14)
            return self.a, self.det, singular
        self.matrix_graph, self.matrix_output = self._capture(matrix)

        def update():
            update_kernel[grid](self.y, self.a, self.det, self.res, **options)
            return self.y
        self.update_graph, self.update_output = self._capture(update)

        def reverse_matrix():
            reverse_matrix_kernel[grid](self.x, self.xnext, self.u, self.constants,
                self.reverse_mid, self.reverse_trig, self.reverse_a, self.reverse_det, **options)
            singular = torch.any(torch.abs(self.reverse_det) < 1e-14)
            return self.reverse_mid, self.reverse_a, self.reverse_det, singular
        self.reverse_matrix_graph, self.reverse_matrix_output = self._capture(reverse_matrix)

        def reverse_update():
            reverse_update_kernel[grid](self.p, self.reverse_a, self.reverse_det,
                self.reverse_trig, self.constants, self.previous_p, self.products, **options)
            updated = self.gradient_row.clone()
            for k in range(4):
                updated[k] += self.dt * torch.sum(self.products[k])
            return self.previous_p, updated
        self.reverse_update_graph, self.reverse_update_output = self._capture(reverse_update)
        torch.cuda.synchronize(self.device)
        self.check_limit()

    def _check(self, x, u):
        if tuple(x.shape) != self.shape or x.dtype != torch.float64 or x.device != self.device:
            raise ValueError('Captured N4 state shape/dtype/device changed')
        if tuple(u.shape) != (4,) or u.dtype != torch.float64 or u.device != self.device:
            raise ValueError('Captured N4 interval control shape/dtype/device changed')

    @torch.no_grad()
    def reverse(self, x, xnext, u, p, gradient_row):
        self._check(x, u)
        self._check(xnext, u)
        if tuple(p.shape) != self.shape or p.dtype != torch.float64 or p.device != self.device:
            raise ValueError('Captured N4 adjoint shape/dtype/device changed')
        if tuple(gradient_row.shape) != (4,) or gradient_row.dtype != torch.float64 or gradient_row.device != self.device:
            raise ValueError('Captured N4 coordinate-gradient row changed')
        self.check_limit()
        self.x.copy_(x)
        self.xnext.copy_(xnext)
        self.u.copy_(u)
        self.p.copy_(p)
        self.gradient_row.copy_(gradient_row)
        self.reverse_matrix_graph.replay()
        singular_check(self.reverse_matrix_output[3])
        self.check_limit()
        self.reverse_update_graph.replay()
        previous_p, updated = self.reverse_update_output
        result = previous_p.clone(), updated.clone()
        self.check_limit()
        return result


class FusedN4CachedMarkerModel(GraphCachedMarkerModel):
    """Four-column controls/gradient and the original one-trajectory cache."""
    def __init__(self, config, *args, **kwargs):
        if config.get('polar') or config.get('modes') != 4:
            raise ValueError('FusedN4CachedMarkerModel requires Cartesian modes=4')
        if 'backend' in kwargs:
            raise ValueError('FusedN4CachedMarkerModel has one explicit CUDA backend')
        CachedMarkerModel.__init__(self, config, *args, **kwargs)
        if tuple(self.control_matrix.shape) != (4, 4):
            raise ValueError('N4 requires the fixed 4-by-4 control matrix')
        self.kernels = FusedN4CudaGraphs(self.x0, self.dt, self.midpoint_tol,
                                        check_limit=self.check_limit)
        self.backend = 'n4_triton_pointwise_cuda_graph'
