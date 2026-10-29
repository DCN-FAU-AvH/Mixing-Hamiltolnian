"""Four-mode FP64 pointwise kernels; the retained two-mode kernels are unchanged.

Mode sums follow Python's original sequential sum from k=1 through k=4.
All scalar constants are rounded on the Python host exactly as n4_basis.py.
All pointwise add/sub/mul/div operations use libdevice round-to-nearest, and
the caller disables FP fusion. Marker reductions remain original Torch sums.
This source contract alone does not establish numerical GPU equivalence.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as ld
from triton_pointwise import _solve, update_kernel


# C = [0,1,2,.5,pi,dt,-dt/2] followed by four rows
#     [float(k), k*pi, -(k*pi), (k*pi)*(k*pi), -(k*pi)*(k*pi)].
@triton.jit
def _pair(x, C, K: tl.constexpr):
    zero = tl.load(C)
    one = tl.load(C + 1)
    two = tl.load(C + 2)
    half = tl.load(C + 3)
    pi = tl.load(C + 4)
    factor = tl.load(C + 7 + 5 * (K - 1))
    z = ld.mul_rn(factor, x)
    nearest = ld.nearbyint(z)
    delta = ld.sub_rn(z, nearest)
    rem = ld.fmod(nearest, two)
    rem = tl.where(rem < zero, ld.add_rn(rem, two), rem)
    parity = ld.sub_rn(one, ld.mul_rn(two, rem))
    sine = ld.mul_rn(parity, ld.sin(ld.mul_rn(pi, delta)))
    cosine = ld.mul_rn(parity, ld.sin(ld.mul_rn(pi, ld.sub_rn(half, tl.abs(delta)))))
    return sine, cosine


@triton.jit
def _store_mode(T, i, N, mask, sx, cx, sy, cy, K: tl.constexpr):
    offset = 4 * (K - 1) * N + i
    tl.store(T + offset, sx, mask)
    tl.store(T + offset + N, cx, mask)
    tl.store(T + offset + 2 * N, sy, mask)
    tl.store(T + offset + 3 * N, cy, mask)


@triton.jit
def _load_mode(T, i, N, mask, K: tl.constexpr):
    offset = 4 * (K - 1) * N + i
    sx = tl.load(T + offset, mask, 0)
    cx = tl.load(T + offset + N, mask, 0)
    sy = tl.load(T + offset + 2 * N, mask, 0)
    cy = tl.load(T + offset + 3 * N, mask, 0)
    return sx, cx, sy, cy


@triton.jit
def _basis(C, sx, cx, sy, cy, K: tl.constexpr):
    offset = 7 + 5 * (K - 1)
    kpi = tl.load(C + offset + 1)
    negative_kpi = tl.load(C + offset + 2)
    bx = ld.mul_rn(ld.mul_rn(negative_kpi, sx), cy)
    by = ld.mul_rn(ld.mul_rn(kpi, cx), sy)
    return bx, by


@triton.jit
def _weighted_jacobian(TRIG, U, C, i, N, mask):
    zero = tl.load(C)
    j00 = tl.full((i.shape[0],), 0., tl.float64)
    j01 = tl.full((i.shape[0],), 0., tl.float64)
    j10 = tl.full((i.shape[0],), 0., tl.float64)
    j11 = tl.full((i.shape[0],), 0., tl.float64)
    for k in tl.static_range(1, 5):
        sx, cx, sy, cy = _load_mode(TRIG, i, N, mask, k)
        offset = 7 + 5 * (k - 1)
        square = tl.load(C + offset + 3)
        negative_square = tl.load(C + offset + 4)
        uk = tl.load(U + k - 1)
        t00 = ld.mul_rn(uk, ld.mul_rn(ld.mul_rn(negative_square, cx), cy))
        t01 = ld.mul_rn(uk, ld.mul_rn(ld.mul_rn(square, sx), sy))
        t10 = ld.mul_rn(uk, ld.mul_rn(ld.mul_rn(negative_square, sx), sy))
        t11 = ld.mul_rn(uk, ld.mul_rn(ld.mul_rn(square, cx), cy))
        if k == 1:
            j00 = ld.add_rn(t00, zero)
            j01 = ld.add_rn(t01, zero)
            j10 = ld.add_rn(t10, zero)
            j11 = ld.add_rn(t11, zero)
        else:
            j00 = ld.add_rn(j00, t00)
            j01 = ld.add_rn(j01, t01)
            j10 = ld.add_rn(j10, t10)
            j11 = ld.add_rn(j11, t11)
    return j00, j01, j10, j11


@triton.jit
def _matrix(C, j00, j01, j10, j11, TRANSPOSE: tl.constexpr):
    scale = tl.load(C + 6)
    one = tl.load(C + 1)
    a00 = ld.add_rn(ld.mul_rn(scale, j00), one)
    a11 = ld.add_rn(ld.mul_rn(scale, j11), one)
    if TRANSPOSE:
        a01 = ld.mul_rn(scale, j10)
        a10 = ld.mul_rn(scale, j01)
    else:
        a01 = ld.mul_rn(scale, j01)
        a10 = ld.mul_rn(scale, j10)
    det = ld.sub_rn(ld.mul_rn(a00, a11), ld.mul_rn(a01, a10))
    return a00, a01, a10, a11, det


@triton.jit
def residual_kernel(X, Y, U, C, MID, RES, TRIG, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x0 = tl.load(X + i, mask, 0)
    x1 = tl.load(X + N + i, mask, 0)
    y0 = tl.load(Y + i, mask, 0)
    y1 = tl.load(Y + N + i, mask, 0)
    zero = tl.load(C)
    two = tl.load(C + 2)
    dt = tl.load(C + 5)
    m0 = ld.div_rn(ld.add_rn(x0, y0), two)
    m1 = ld.div_rn(ld.add_rn(x1, y1), two)
    v0 = tl.full((BLOCK,), 0., tl.float64)
    v1 = tl.full((BLOCK,), 0., tl.float64)
    for k in tl.static_range(1, 5):
        sx, cx = _pair(m0, C, k)
        sy, cy = _pair(m1, C, k)
        _store_mode(TRIG, i, N, mask, sx, cx, sy, cy, k)
        bx, by = _basis(C, sx, cx, sy, cy, k)
        uk = tl.load(U + k - 1)
        t0 = ld.mul_rn(uk, bx)
        t1 = ld.mul_rn(uk, by)
        if k == 1:
            v0 = ld.add_rn(t0, zero)
            v1 = ld.add_rn(t1, zero)
        else:
            v0 = ld.add_rn(v0, t0)
            v1 = ld.add_rn(v1, t1)
    r0 = ld.sub_rn(ld.sub_rn(y0, x0), ld.mul_rn(dt, v0))
    r1 = ld.sub_rn(ld.sub_rn(y1, x1), ld.mul_rn(dt, v1))
    tl.store(MID + i, m0, mask)
    tl.store(MID + N + i, m1, mask)
    tl.store(RES + i, r0, mask)
    tl.store(RES + N + i, r1, mask)


@triton.jit
def forward_matrix_kernel(TRIG, U, C, A, DET, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    j00, j01, j10, j11 = _weighted_jacobian(TRIG, U, C, i, N, mask)
    a00, a01, a10, a11, det = _matrix(C, j00, j01, j10, j11, False)
    tl.store(A + i, a00, mask)
    tl.store(A + N + i, a01, mask)
    tl.store(A + 2 * N + i, a10, mask)
    tl.store(A + 3 * N + i, a11, mask)
    tl.store(DET + i, det, mask)


@triton.jit
def reverse_matrix_kernel(X, XNEXT, U, C, MID, TRIG, A, DET,
                          N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    two = tl.load(C + 2)
    m0 = ld.div_rn(ld.add_rn(tl.load(X + i, mask, 0), tl.load(XNEXT + i, mask, 0)), two)
    m1 = ld.div_rn(ld.add_rn(tl.load(X + N + i, mask, 0), tl.load(XNEXT + N + i, mask, 0)), two)
    for k in tl.static_range(1, 5):
        sx, cx = _pair(m0, C, k)
        sy, cy = _pair(m1, C, k)
        _store_mode(TRIG, i, N, mask, sx, cx, sy, cy, k)
    # All stores precede loads within this same pointwise program; no marker
    # communicates with a different program, so no inter-program barrier is needed.
    j00, j01, j10, j11 = _weighted_jacobian(TRIG, U, C, i, N, mask)
    a00, a01, a10, a11, det = _matrix(C, j00, j01, j10, j11, True)
    tl.store(MID + i, m0, mask)
    tl.store(MID + N + i, m1, mask)
    tl.store(A + i, a00, mask)
    tl.store(A + N + i, a01, mask)
    tl.store(A + 2 * N + i, a10, mask)
    tl.store(A + 3 * N + i, a11, mask)
    tl.store(DET + i, det, mask)


@triton.jit
def reverse_update_kernel(P, A, DET, TRIG, C, PREVIOUS, PRODUCTS,
                          N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    a00 = tl.load(A + i, mask, 0)
    a01 = tl.load(A + N + i, mask, 0)
    a10 = tl.load(A + 2 * N + i, mask, 0)
    a11 = tl.load(A + 3 * N + i, mask, 0)
    p0 = tl.load(P + i, mask, 0)
    p1 = tl.load(P + N + i, mask, 0)
    z0, z1 = _solve(a00, a01, a10, a11, p0, p1, tl.load(DET + i, mask, 1))
    two = tl.load(C + 2)
    previous0 = ld.sub_rn(ld.mul_rn(two, z0), p0)
    previous1 = ld.sub_rn(ld.mul_rn(two, z1), p1)
    pm0 = ld.div_rn(ld.add_rn(p0, previous0), two)
    pm1 = ld.div_rn(ld.add_rn(p1, previous1), two)
    tl.store(PREVIOUS + i, previous0, mask)
    tl.store(PREVIOUS + N + i, previous1, mask)
    for k in tl.static_range(1, 5):
        sx, cx, sy, cy = _load_mode(TRIG, i, N, mask, k)
        bx, by = _basis(C, sx, cx, sy, cy, k)
        offset = 2 * (k - 1) * N + i
        # Each mode retains a contiguous (2,N) pm*b operand for torch.sum.
        tl.store(PRODUCTS + offset, ld.mul_rn(pm0, bx), mask)
        tl.store(PRODUCTS + offset + N, ld.mul_rn(pm1, by), mask)
