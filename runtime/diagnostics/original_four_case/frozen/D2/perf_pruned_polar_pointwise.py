"""Support-zero candidate; original reduction kernels are imported unchanged.

Only a whole centered block with original rounded base==0 and 0<r<2 is
pruned. Signed basis zeros are retained; Jacobian zeros are canonical +0.
The h/hp/g profile rows become unused zero sentinels on such blocks. This is
not a claim of bitwise identity. Runtime fixtures/full D2 validation required.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as ld
from polar_triton_pointwise import (
    _cutoff, _jacobian, _store_jacobian, residual_kernel, matrix_kernel,
    update_kernel, reverse_update_kernel,
)


@triton.jit
def _radius(dx, dy, C):
    eps_squared = tl.load(C + 3)
    r2 = ld.add_rn(ld.add_rn(ld.mul_rn(dx, dx), ld.mul_rn(dy, dy)), eps_squared)
    r = ld.sqrt_rn(r2)
    return r2, r


@triton.jit
def _profile_at_radius(r, C):
    one = tl.load(C + 1)
    two = tl.load(C + 2)
    vbar = tl.load(C + 4)
    cosh_r = ld.cosh(r)
    sech2 = ld.div_rn(one, ld.mul_rn(cosh_r, cosh_r))
    tanh_r = ld.tanh(r)
    scaled_sech2 = ld.mul_rn(vbar, sech2)
    h = ld.mul_rn(scaled_sech2, tanh_r)
    hp = ld.mul_rn(scaled_sech2,
                   ld.sub_rn(sech2, ld.mul_rn(two, ld.mul_rn(tanh_r, tanh_r))))
    g = ld.div_rn(h, r)
    return h, hp, g


@triton.jit
def _all_support_zero(base, r, mask, C):
    zero, two = tl.load(C), tl.load(C + 2)
    # 0<r<2 rejects both infinities and NaN, without masking a valid-lane error.
    # Inactive tail lanes cannot veto the decision. Integer predicate reduction
    # is new; all existing floating-point center/marker reductions are unchanged.
    eligible = (base == zero) & (r > zero) & (r < two)
    return tl.sum(tl.where(mask & ~eligible, 1, 0), 0) == 0


@triton.jit
def pruned_profile_basis_kernel(X, Y, GEOMETRY, C, MID, PROFILE, BASIS, JAC,
                                N: tl.constexpr, BLOCK: tl.constexpr, MAKE_JAC: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    center = tl.program_id(1)
    mask = i < N
    zero, one, two = tl.load(C), tl.load(C + 1), tl.load(C + 2)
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
    r2, r = _radius(dx, dy, C)
    if center == 0:
        base = tl.broadcast_to(one, (BLOCK,))
        w = tl.broadcast_to(one, (BLOCK,))
        skip = False
    else:
        base, w = _cutoff(r, radius, C)
        skip = _all_support_zero(base, r, mask, C)
    if skip:
        h = tl.broadcast_to(zero, (BLOCK,))
        hp = tl.broadcast_to(zero, (BLOCK,))
        g = tl.broadcast_to(zero, (BLOCK,))
        # Original g>0 here; this keeps exactly the signs of (-dy*g)*+0,
        # (dx*g)*+0, including signed input zeros, without transcendental work.
        b0, b1 = ld.mul_rn(-dy, zero), ld.mul_rn(dx, zero)
    else:
        h, hp, g = _profile_at_radius(r, C)
        vx, vy = ld.mul_rn(-dy, g), ld.mul_rn(dx, g)
        if center == 0:
            b0, b1 = vx, vy
        else:
            b0, b1 = ld.mul_rn(vx, w), ld.mul_rn(vy, w)
    offset = center * N + i
    tl.store(BASIS + offset, b0, mask)
    tl.store(BASIS + 6 * N + offset, b1, mask)
    if MAKE_JAC:
        if skip:
            j00 = tl.broadcast_to(zero, (BLOCK,))
            j01 = tl.broadcast_to(zero, (BLOCK,))
            j10 = tl.broadcast_to(zero, (BLOCK,))
            j11 = tl.broadcast_to(zero, (BLOCK,))
        else:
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
def pruned_forward_jacobian_kernel(PROFILE, GEOMETRY, C, JAC,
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
        skip = False
    else:
        skip = _all_support_zero(base, r, mask, C)
    if skip:
        j00 = tl.broadcast_to(tl.load(C), (BLOCK,))
        j01 = tl.broadcast_to(tl.load(C), (BLOCK,))
        j10 = tl.broadcast_to(tl.load(C), (BLOCK,))
        j11 = tl.broadcast_to(tl.load(C), (BLOCK,))
    else:
        if center == 0:
            j00, j01, j10, j11 = _jacobian(dx, dy, r2, r, h, hp, g, base, w, tl.load(C + 1), C, False)
        else:
            radius = tl.load(GEOMETRY + 10 + center - 1)
            j00, j01, j10, j11 = _jacobian(dx, dy, r2, r, h, hp, g, base, w, radius, C, True)
    _store_jacobian(JAC, offset, N, mask, j00, j01, j10, j11)
