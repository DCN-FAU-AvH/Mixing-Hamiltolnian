"""FP64 Polar pointwise kernels; all center/marker reductions stay in Torch.

No approximate profile, spatial pruning, reduction tree or host decision is
introduced here. Explicit round-to-nearest arithmetic and disabled FP fusion
express the source arithmetic contract, not a claim of GPU bitwise equality.
The cosh/tanh implementation and compiler lowering still need that distinction.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as ld
from triton_pointwise import _solve, _weighted, update_kernel


@triton.jit
def _profile(dx, dy, C):
    one = tl.load(C + 1)
    two = tl.load(C + 2)
    eps_squared = tl.load(C + 3)
    vbar = tl.load(C + 4)
    r2 = ld.add_rn(ld.add_rn(ld.mul_rn(dx, dx), ld.mul_rn(dy, dy)), eps_squared)
    r = ld.sqrt_rn(r2)
    cosh_r = ld.cosh(r)
    sech2 = ld.div_rn(one, ld.mul_rn(cosh_r, cosh_r))
    tanh_r = ld.tanh(r)
    scaled_sech2 = ld.mul_rn(vbar, sech2)
    h = ld.mul_rn(scaled_sech2, tanh_r)
    hp = ld.mul_rn(scaled_sech2,
                   ld.sub_rn(sech2, ld.mul_rn(two, ld.mul_rn(tanh_r, tanh_r))))
    g = ld.div_rn(h, r)
    return r2, r, h, hp, g


@triton.jit
def _cutoff(r, radius, C):
    zero = tl.load(C)
    one = tl.load(C + 1)
    d = ld.div_rn(r, radius)
    raw_base = ld.sub_rn(one, ld.mul_rn(d, d))
    # The comparison keeps NaN in the result, as the original clamp does.
    base = tl.where(raw_base < zero, zero, raw_base)
    w = ld.mul_rn(ld.mul_rn(base, base), base)
    return base, w


@triton.jit
def _jacobian(dx, dy, r2, r, h, hp, g, base, w, radius, C, CENTERED: tl.constexpr):
    q = ld.div_rn(ld.sub_rn(ld.mul_rn(hp, r), h), ld.mul_rn(r, r2))
    j00 = ld.mul_rn(ld.mul_rn(-dx, dy), q)
    j01 = ld.sub_rn(-g, ld.mul_rn(ld.mul_rn(dy, dy), q))
    j10 = ld.add_rn(g, ld.mul_rn(ld.mul_rn(dx, dx), q))
    j11 = ld.mul_rn(ld.mul_rn(dx, dy), q)
    if CENTERED:
        vx = ld.mul_rn(-dy, g)
        vy = ld.mul_rn(dx, g)
        three = tl.load(C + 5)
        minus_two = tl.load(C + 6)
        wp = ld.mul_rn(ld.mul_rn(three, ld.mul_rn(base, base)),
                       ld.div_rn(ld.mul_rn(minus_two, r), ld.mul_rn(radius, radius)))
        dw_dx = ld.div_rn(ld.mul_rn(wp, dx), r)
        dw_dy = ld.div_rn(ld.mul_rn(wp, dy), r)
        j00 = ld.add_rn(ld.mul_rn(j00, w), ld.mul_rn(vx, dw_dx))
        j01 = ld.add_rn(ld.mul_rn(j01, w), ld.mul_rn(vx, dw_dy))
        j10 = ld.add_rn(ld.mul_rn(j10, w), ld.mul_rn(vy, dw_dx))
        j11 = ld.add_rn(ld.mul_rn(j11, w), ld.mul_rn(vy, dw_dy))
    return j00, j01, j10, j11


@triton.jit
def _store_jacobian(JAC, offset, N: tl.constexpr, mask, j00, j01, j10, j11):
    tl.store(JAC + offset, j00, mask)
    tl.store(JAC + 6 * N + offset, j01, mask)
    tl.store(JAC + 12 * N + offset, j10, mask)
    tl.store(JAC + 18 * N + offset, j11, mask)


@triton.jit
def profile_basis_kernel(X, Y, GEOMETRY, C, MID, PROFILE, BASIS, JAC,
                         N: tl.constexpr, BLOCK: tl.constexpr, MAKE_JAC: tl.constexpr):
    """Six independent rows: uncut b1, then five b2 centers in original order.

    PROFILE[9,6,N] holds dx,dy,r2,r,h,hp,g,base,w between forward blocks.
    BASIS[2,6,N] and JAC[4,6,N] keep every (5,N) center operand contiguous.
    In reverse mode Jacobians are formed directly and BASIS is kept for the
    following adjoint block; the forward-only PROFILE need not be written.
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    center = tl.program_id(1)
    mask = i < N
    two = tl.load(C + 2)
    one = tl.load(C + 1)
    m0 = ld.div_rn(ld.add_rn(tl.load(X + i, mask, 0), tl.load(Y + i, mask, 0)), two)
    m1 = ld.div_rn(ld.add_rn(tl.load(X + N + i, mask, 0), tl.load(Y + N + i, mask, 0)), two)
    if center == 0:
        dx, dy = m0, m1
        radius = one
        tl.store(MID + i, m0, mask)
        tl.store(MID + N + i, m1, mask)
    else:
        dx = ld.sub_rn(m0, tl.load(GEOMETRY + center - 1))
        dy = ld.sub_rn(m1, tl.load(GEOMETRY + 5 + center - 1))
        radius = tl.load(GEOMETRY + 10 + center - 1)
    r2, r, h, hp, g = _profile(dx, dy, C)
    if center == 0:
        # Match the vector type of the centered branch at the dynamic merge.
        base = tl.broadcast_to(one, (BLOCK,))
        w = tl.broadcast_to(one, (BLOCK,))
    else:
        base, w = _cutoff(r, radius, C)
    vx = ld.mul_rn(-dy, g)
    vy = ld.mul_rn(dx, g)
    if center == 0:
        b0, b1 = vx, vy
    else:
        b0, b1 = ld.mul_rn(vx, w), ld.mul_rn(vy, w)
    offset = center * N + i
    tl.store(BASIS + offset, b0, mask)
    tl.store(BASIS + 6 * N + offset, b1, mask)
    if MAKE_JAC:
        if center == 0:
            j00, j01, j10, j11 = _jacobian(dx, dy, r2, r, h, hp, g, base, w, radius, C, False)
        else:
            j00, j01, j10, j11 = _jacobian(dx, dy, r2, r, h, hp, g, base, w, radius, C, True)
        _store_jacobian(JAC, offset, N, mask, j00, j01, j10, j11)
    else:
        tl.store(PROFILE + offset, dx, mask)
        tl.store(PROFILE + 6 * N + offset, dy, mask)
        tl.store(PROFILE + 12 * N + offset, r2, mask)
        tl.store(PROFILE + 18 * N + offset, r, mask)
        tl.store(PROFILE + 24 * N + offset, h, mask)
        tl.store(PROFILE + 30 * N + offset, hp, mask)
        tl.store(PROFILE + 36 * N + offset, g, mask)
        tl.store(PROFILE + 42 * N + offset, base, mask)
        tl.store(PROFILE + 48 * N + offset, w, mask)


@triton.jit
def residual_kernel(X, Y, U, C, BASIS, B2X, B2Y, RES,
                    N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    zero = tl.load(C)
    dt = tl.load(C + 7)
    u0, u1 = tl.load(U), tl.load(U + 1)
    v0 = _weighted(tl.load(BASIS + i, mask, 0), tl.load(B2X + i, mask, 0), u0, u1, zero)
    v1 = _weighted(tl.load(BASIS + 6 * N + i, mask, 0), tl.load(B2Y + i, mask, 0), u0, u1, zero)
    r0 = ld.sub_rn(ld.sub_rn(tl.load(Y + i, mask, 0), tl.load(X + i, mask, 0)), ld.mul_rn(dt, v0))
    r1 = ld.sub_rn(ld.sub_rn(tl.load(Y + N + i, mask, 0), tl.load(X + N + i, mask, 0)), ld.mul_rn(dt, v1))
    tl.store(RES + i, r0, mask)
    tl.store(RES + N + i, r1, mask)


@triton.jit
def forward_jacobian_kernel(PROFILE, GEOMETRY, C, JAC,
                            N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    center = tl.program_id(1)
    mask = i < N
    offset = center * N + i
    dx = tl.load(PROFILE + offset, mask, 0)
    dy = tl.load(PROFILE + 6 * N + offset, mask, 0)
    r2 = tl.load(PROFILE + 12 * N + offset, mask, 1)
    r = tl.load(PROFILE + 18 * N + offset, mask, 1)
    h = tl.load(PROFILE + 24 * N + offset, mask, 0)
    hp = tl.load(PROFILE + 30 * N + offset, mask, 0)
    g = tl.load(PROFILE + 36 * N + offset, mask, 0)
    base = tl.load(PROFILE + 42 * N + offset, mask, 0)
    w = tl.load(PROFILE + 48 * N + offset, mask, 0)
    if center == 0:
        j00, j01, j10, j11 = _jacobian(dx, dy, r2, r, h, hp, g, base, w, tl.load(C + 1), C, False)
    else:
        radius = tl.load(GEOMETRY + 10 + center - 1)
        j00, j01, j10, j11 = _jacobian(dx, dy, r2, r, h, hp, g, base, w, radius, C, True)
    _store_jacobian(JAC, offset, N, mask, j00, j01, j10, j11)


@triton.jit
def matrix_kernel(JAC, J2XX, J2XY, J2YX, J2YY, U, C, A, DET,
                  N: tl.constexpr, BLOCK: tl.constexpr, TRANSPOSE: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    zero, one = tl.load(C), tl.load(C + 1)
    u0, u1 = tl.load(U), tl.load(U + 1)
    scale = tl.load(C + 8)
    j00 = _weighted(tl.load(JAC + i, mask, 0), tl.load(J2XX + i, mask, 0), u0, u1, zero)
    j01 = _weighted(tl.load(JAC + 6 * N + i, mask, 0), tl.load(J2XY + i, mask, 0), u0, u1, zero)
    j10 = _weighted(tl.load(JAC + 12 * N + i, mask, 0), tl.load(J2YX + i, mask, 0), u0, u1, zero)
    j11 = _weighted(tl.load(JAC + 18 * N + i, mask, 0), tl.load(J2YY + i, mask, 0), u0, u1, zero)
    a00 = ld.add_rn(ld.mul_rn(scale, j00), one)
    a11 = ld.add_rn(ld.mul_rn(scale, j11), one)
    if TRANSPOSE:
        a01, a10 = ld.mul_rn(scale, j10), ld.mul_rn(scale, j01)
    else:
        a01, a10 = ld.mul_rn(scale, j01), ld.mul_rn(scale, j10)
    det = ld.sub_rn(ld.mul_rn(a00, a11), ld.mul_rn(a01, a10))
    tl.store(A + i, a00, mask)
    tl.store(A + N + i, a01, mask)
    tl.store(A + 2 * N + i, a10, mask)
    tl.store(A + 3 * N + i, a11, mask)
    tl.store(DET + i, det, mask)


@triton.jit
def reverse_update_kernel(P, A, DET, BASIS, B2X, B2Y, C, PREVIOUS, PRODUCTS,
                          N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    a00 = tl.load(A + i, mask, 0)
    a01 = tl.load(A + N + i, mask, 0)
    a10 = tl.load(A + 2 * N + i, mask, 0)
    a11 = tl.load(A + 3 * N + i, mask, 0)
    p0, p1 = tl.load(P + i, mask, 0), tl.load(P + N + i, mask, 0)
    z0, z1 = _solve(a00, a01, a10, a11, p0, p1, tl.load(DET + i, mask, 1))
    two = tl.load(C + 2)
    previous0 = ld.sub_rn(ld.mul_rn(two, z0), p0)
    previous1 = ld.sub_rn(ld.mul_rn(two, z1), p1)
    pm0 = ld.div_rn(ld.add_rn(p0, previous0), two)
    pm1 = ld.div_rn(ld.add_rn(p1, previous1), two)
    tl.store(PREVIOUS + i, previous0, mask)
    tl.store(PREVIOUS + N + i, previous1, mask)
    # Each mode retains its original contiguous (2,N) pm*b operand.
    tl.store(PRODUCTS + i, ld.mul_rn(pm0, tl.load(BASIS + i, mask, 0)), mask)
    tl.store(PRODUCTS + N + i, ld.mul_rn(pm1, tl.load(BASIS + 6 * N + i, mask, 0)), mask)
    tl.store(PRODUCTS + 2 * N + i, ld.mul_rn(pm0, tl.load(B2X + i, mask, 0)), mask)
    tl.store(PRODUCTS + 3 * N + i, ld.mul_rn(pm1, tl.load(B2Y + i, mask, 0)), mask)
