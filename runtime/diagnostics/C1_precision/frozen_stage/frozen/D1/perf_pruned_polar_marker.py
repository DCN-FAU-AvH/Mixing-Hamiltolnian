"""Independent support-zero candidate, adapted from frozen fused_polar_marker.py.

Full trajectory/cache/optimizer/Q/length and host guards are inherited unchanged.
The original (5,N).sum(dim=0) and per-mode (2,N) torch.sum remain Torch calls;
there is no hand-written floating-point center reduction. Support-zero blocks
use signed basis zeros, canonical Jacobian zeros and unused h/hp/g sentinels. No equivalence or speed is presumed
from this source-only preparation, and no numerical check is invoked here.
"""
import torch
from cached_marker import CachedMarkerModel
from graph_cached_marker import GraphCachedMarkerModel
from graph_marker import C1CudaGraphs, SplitC1Arithmetic
from utils.tools_polar import VBAR, _get_5circles_centers


def polar_constants(dt):
    """Python-rounded FP64 scalars, including the original eps**2 expression."""
    eps = 1e-12
    return [0., 1., 2., eps ** 2, VBAR, 3., -2., dt, -dt / 2]


class PrunedPolarCudaGraphs(C1CudaGraphs):
    """Single-owner scratch; all compilation/warmup/capture happens in setup.

    At N=100000 the explicitly allocated marker scratch is 96,000,224 bytes
    (120*N+28 float64 scalars), excluding graph-private Torch intermediates,
    input x0 and the inherited single 8,001,600,000-byte full trajectory.
    PROFILE survives residual->matrix within one Newton step. BASIS/JAC are
    reused serially between forward and reverse; BASIS survives reverse-matrix
    ->reverse-update within one adjoint step. Nothing is copied to the CPU.
    """
    @torch.no_grad()
    def __init__(self, x0, dt, tol=2e-16, maxiter=30, check_limit=None):
        if not torch.cuda.is_available() or x0.device.type != 'cuda':
            raise RuntimeError('FusedPolarCudaGraphs requires CUDA; no CPU fallback')
        if x0.dtype != torch.float64 or x0.ndim != 2 or x0.shape[0] != 2 or not x0.is_contiguous():
            raise ValueError('Expected contiguous Polar state shape (2,N), float64')
        from perf_pruned_polar_pointwise import (pruned_profile_basis_kernel as profile_basis_kernel, residual_kernel,
            pruned_forward_jacobian_kernel as forward_jacobian_kernel, matrix_kernel, update_kernel, reverse_update_kernel)
        import triton
        SplitC1Arithmetic.__init__(self, dt, tol, maxiter, check_limit)
        self.check_limit()
        self.shape, self.device, self.n = tuple(x0.shape), x0.device, x0.shape[1]
        self.x = x0.detach().clone()
        self.y = x0.detach().clone()
        self.xnext = x0.detach().clone()
        self.u = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.p = torch.zeros_like(self.x)
        self.gradient_row = torch.zeros_like(self.u)
        self.constants = torch.tensor(polar_constants(dt), dtype=torch.float64, device=self.device)
        centers = _get_5circles_centers(0.5)
        self.geometry = torch.tensor([[c[axis] for c in centers] for axis in range(3)],
                                     dtype=torch.float64, device=self.device)
        self.mid = torch.empty_like(self.x)
        self.res = torch.empty_like(self.x)
        self.profile = torch.empty((9, 6, self.n), dtype=torch.float64, device=self.device)
        self.basis = torch.empty((2, 6, self.n), dtype=torch.float64, device=self.device)
        self.jacobian = torch.empty((4, 6, self.n), dtype=torch.float64, device=self.device)
        self.a = torch.empty((2, 2, self.n), dtype=torch.float64, device=self.device)
        self.det = torch.empty(self.n, dtype=torch.float64, device=self.device)
        self.reverse_mid = torch.empty_like(self.x)
        self.reverse_a = torch.empty_like(self.a)
        self.reverse_det = torch.empty_like(self.det)
        self.previous_p = torch.empty_like(self.p)
        self.products = torch.empty((2, 2, self.n), dtype=torch.float64, device=self.device)
        self.block = 128
        grid = (triton.cdiv(self.n, self.block),)
        center_grid = (triton.cdiv(self.n, self.block), 6)
        options = dict(N=self.n, BLOCK=self.block, num_warps=4, enable_fp_fusion=False)
        self.compilation_policy = dict(enable_fp_fusion=False,
            pointwise_rounding='FP64 libdevice *_rn; FP64 cosh/tanh',
            constants='original host Python float64 scalars and center order',
            block_size=self.block, num_warps=4,
            reductions='original Torch contiguous (5,N) sum(dim=0) and (2,N) sum',
            graph_boundaries='same three forward and two reverse host decisions',
            profile_cache_shape=[9, 6, self.n], basis_cache_shape=[2, 6, self.n],
            jacobian_terms_shape=[4, 6, self.n],
            explicitly_allocated_scratch_bytes=(120 * self.n + 28) * 8,
            graph_private_pool_bytes='not estimated without execution',
            source_preparation_only=True, bitwise_equivalence_claimed=False,
            constructor_contains_all_kernel_first_launches=True)

        def residual():
            profile_basis_kernel[center_grid](self.x, self.y, self.geometry, self.constants,
                self.mid, self.profile, self.basis, self.jacobian, MAKE_JAC=False, **options)
            # Each view is the original contiguous (5,N), center order 0,+x,+y,-x,-y.
            b2x = self.basis[0, 1:].sum(dim=0)
            b2y = self.basis[1, 1:].sum(dim=0)
            residual_kernel[grid](self.x, self.y, self.u, self.constants,
                self.basis, b2x, b2y, self.res, **options)
            finite = torch.isfinite(self.res).all()
            converged = torch.max(torch.abs(self.res)) <= self.tol * (1 + torch.max(torch.abs(self.x)))
            return self.mid, self.res, finite, converged
        self.residual_graph, self.residual_output = self._capture(residual)

        def matrix():
            forward_jacobian_kernel[center_grid](self.profile, self.geometry, self.constants,
                                               self.jacobian, **options)
            j2xx = self.jacobian[0, 1:].sum(dim=0)
            j2xy = self.jacobian[1, 1:].sum(dim=0)
            j2yx = self.jacobian[2, 1:].sum(dim=0)
            j2yy = self.jacobian[3, 1:].sum(dim=0)
            matrix_kernel[grid](self.jacobian, j2xx, j2xy, j2yx, j2yy,
                self.u, self.constants, self.a, self.det, TRANSPOSE=False, **options)
            singular = torch.any(torch.abs(self.det) < 1e-14)
            return self.a, self.det, singular
        self.matrix_graph, self.matrix_output = self._capture(matrix)

        def update():
            # Reuse the reviewed C FP64 _solve and Newton update verbatim.
            update_kernel[grid](self.y, self.a, self.det, self.res, **options)
            return self.y
        self.update_graph, self.update_output = self._capture(update)

        def reverse_matrix():
            profile_basis_kernel[center_grid](self.x, self.xnext, self.geometry, self.constants,
                self.reverse_mid, self.profile, self.basis, self.jacobian, MAKE_JAC=True, **options)
            j2xx = self.jacobian[0, 1:].sum(dim=0)
            j2xy = self.jacobian[1, 1:].sum(dim=0)
            j2yx = self.jacobian[2, 1:].sum(dim=0)
            j2yy = self.jacobian[3, 1:].sum(dim=0)
            matrix_kernel[grid](self.jacobian, j2xx, j2xy, j2yx, j2yy,
                self.u, self.constants, self.reverse_a, self.reverse_det, TRANSPOSE=True, **options)
            singular = torch.any(torch.abs(self.reverse_det) < 1e-14)
            return self.reverse_mid, self.reverse_a, self.reverse_det, singular
        self.reverse_matrix_graph, self.reverse_matrix_output = self._capture(reverse_matrix)

        def reverse_update():
            b2x = self.basis[0, 1:].sum(dim=0)
            b2y = self.basis[1, 1:].sum(dim=0)
            reverse_update_kernel[grid](self.p, self.reverse_a, self.reverse_det,
                self.basis, b2x, b2y, self.constants, self.previous_p, self.products, **options)
            updated = self.gradient_row.clone()
            for k in range(2):
                updated[k] += self.dt * torch.sum(self.products[k])
            return self.previous_p, updated
        self.reverse_update_graph, self.reverse_update_output = self._capture(reverse_update)
        torch.cuda.synchronize(self.device)
        self.check_limit()


class PrunedPolarCachedMarkerModel(GraphCachedMarkerModel):
    """Fixed-Q Polar model; inherit cache/trajectory/objective/reverse loop intact."""
    def __init__(self, config, *args, **kwargs):
        if 'backend' in kwargs:
            raise ValueError('FusedPolarCachedMarkerModel has one explicit CUDA backend')
        CachedMarkerModel.__init__(self, config, *args, **kwargs)
        self.kernels = PrunedPolarCudaGraphs(self.x0, self.dt, self.midpoint_tol,
                                          check_limit=self.check_limit)
        self.backend = 'polar_support_zero_pruned_candidate_cuda_graph'
