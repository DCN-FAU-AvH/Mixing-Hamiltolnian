"""C1-only FP64 pointwise prototype. No reductions or host decisions here.

Constants are loaded from a torch.float64 buffer populated with the ORIGINAL
Python-rounded constants. Every nontrivial add/sub/mul/div explicitly uses
libdevice round-to-nearest operations. Launches also disable FP fusion. This
expresses the intended arithmetic contract; actual GPU equality is NOT assumed.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as ld


@triton.jit
def _pair(x, C, K: tl.constexpr):
    zero=tl.load(C+0);one=tl.load(C+1);two=tl.load(C+2)
    half=tl.load(C+3);pi=tl.load(C+4)
    factor=one if K == 1 else two
    z=ld.mul_rn(factor,x)
    nearest=ld.nearbyint(z)
    delta=ld.sub_rn(z,nearest)
    # torch.remainder(a,2) is fmod corrected to the positive divisor's sign.
    # libdevice.remainder has IEEE nearest-quotient semantics and is WRONG here.
    rem=ld.fmod(nearest,two)
    rem=tl.where(rem<zero,ld.add_rn(rem,two),rem)
    parity=ld.sub_rn(one,ld.mul_rn(two,rem))
    sine=ld.mul_rn(parity,ld.sin(ld.mul_rn(pi,delta)))
    cosine=ld.mul_rn(parity,ld.sin(ld.mul_rn(pi,ld.sub_rn(half,tl.abs(delta)))))
    return sine,cosine


@triton.jit
def _pairs(x,y,C):
    sx,cx=_pair(x,C,1);sy,cy=_pair(y,C,1)
    sx2,cx2=_pair(x,C,2);sy2,cy2=_pair(y,C,2)
    return sx,cx,sy,cy,sx2,cx2,sy2,cy2


@triton.jit
def _store_pairs(T,i,N,mask,sx,cx,sy,cy,sx2,cx2,sy2,cy2):
    tl.store(T+i,sx,mask);tl.store(T+N+i,cx,mask)
    tl.store(T+2*N+i,sy,mask);tl.store(T+3*N+i,cy,mask)
    tl.store(T+4*N+i,sx2,mask);tl.store(T+5*N+i,cx2,mask)
    tl.store(T+6*N+i,sy2,mask);tl.store(T+7*N+i,cy2,mask)


@triton.jit
def _load_pairs(T,i,N,mask):
    sx=tl.load(T+i,mask,0);cx=tl.load(T+N+i,mask,0)
    sy=tl.load(T+2*N+i,mask,0);cy=tl.load(T+3*N+i,mask,0)
    sx2=tl.load(T+4*N+i,mask,0);cx2=tl.load(T+5*N+i,mask,0)
    sy2=tl.load(T+6*N+i,mask,0);cy2=tl.load(T+7*N+i,mask,0)
    return sx,cx,sy,cy,sx2,cx2,sy2,cy2


@triton.jit
def _basis(C,sx,cx,sy,cy,sx2,cx2,sy2,cy2):
    pi=tl.load(C+4);negpi=tl.load(C+5)
    twopi=tl.load(C+6);negtwopi=tl.load(C+7)
    b00=ld.mul_rn(ld.mul_rn(negpi,sx),cy)
    b01=ld.mul_rn(ld.mul_rn(pi,cx),sy)
    b10=ld.mul_rn(ld.mul_rn(negtwopi,sx2),cy2)
    b11=ld.mul_rn(ld.mul_rn(twopi,cx2),sy2)
    return b00,b01,b10,b11


@triton.jit
def _weighted(first,second,u0,u1,zero):
    # Python sum(generator) first computes 0 + the first tensor.
    return ld.add_rn(ld.add_rn(ld.mul_rn(u0,first),zero),ld.mul_rn(u1,second))


@triton.jit
def _jacobian(C,u0,u1,sx,cx,sy,cy,sx2,cx2,sy2,cy2):
    zero=tl.load(C+0)
    p2=tl.load(C+8);np2=tl.load(C+9)
    fourp2=tl.load(C+10);nfourp2=tl.load(C+11)
    j00=_weighted(ld.mul_rn(ld.mul_rn(np2,cx),cy),ld.mul_rn(ld.mul_rn(nfourp2,cx2),cy2),u0,u1,zero)
    j01=_weighted(ld.mul_rn(ld.mul_rn(p2,sx),sy),ld.mul_rn(ld.mul_rn(fourp2,sx2),sy2),u0,u1,zero)
    j10=_weighted(ld.mul_rn(ld.mul_rn(np2,sx),sy),ld.mul_rn(ld.mul_rn(nfourp2,sx2),sy2),u0,u1,zero)
    j11=_weighted(ld.mul_rn(ld.mul_rn(p2,cx),cy),ld.mul_rn(ld.mul_rn(fourp2,cx2),cy2),u0,u1,zero)
    return j00,j01,j10,j11


@triton.jit
def _matrix(C,j00,j01,j10,j11,TRANSPOSE:tl.constexpr):
    scale=tl.load(C+13);one=tl.load(C+1)
    a00=ld.add_rn(ld.mul_rn(scale,j00),one)
    a11=ld.add_rn(ld.mul_rn(scale,j11),one)
    if TRANSPOSE:
        a01=ld.mul_rn(scale,j10);a10=ld.mul_rn(scale,j01)
    else:
        a01=ld.mul_rn(scale,j01);a10=ld.mul_rn(scale,j10)
    det=ld.sub_rn(ld.mul_rn(a00,a11),ld.mul_rn(a01,a10))
    return a00,a01,a10,a11,det


@triton.jit
def residual_kernel(X,Y,U,C,MID,RES,TRIG,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    x0=tl.load(X+i,mask,0);x1=tl.load(X+N+i,mask,0)
    y0=tl.load(Y+i,mask,0);y1=tl.load(Y+N+i,mask,0)
    two=tl.load(C+2);zero=tl.load(C+0);dt=tl.load(C+12)
    m0=ld.div_rn(ld.add_rn(x0,y0),two);m1=ld.div_rn(ld.add_rn(x1,y1),two)
    sx,cx,sy,cy,sx2,cx2,sy2,cy2=_pairs(m0,m1,C)
    _store_pairs(TRIG,i,N,mask,sx,cx,sy,cy,sx2,cx2,sy2,cy2)
    b00,b01,b10,b11=_basis(C,sx,cx,sy,cy,sx2,cx2,sy2,cy2)
    u0=tl.load(U);u1=tl.load(U+1)
    v0=_weighted(b00,b10,u0,u1,zero);v1=_weighted(b01,b11,u0,u1,zero)
    r0=ld.sub_rn(ld.sub_rn(y0,x0),ld.mul_rn(dt,v0))
    r1=ld.sub_rn(ld.sub_rn(y1,x1),ld.mul_rn(dt,v1))
    tl.store(MID+i,m0,mask);tl.store(MID+N+i,m1,mask)
    tl.store(RES+i,r0,mask);tl.store(RES+N+i,r1,mask)


@triton.jit
def forward_matrix_kernel(TRIG,U,C,A,DET,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    sx,cx,sy,cy,sx2,cx2,sy2,cy2=_load_pairs(TRIG,i,N,mask)
    j00,j01,j10,j11=_jacobian(C,tl.load(U),tl.load(U+1),sx,cx,sy,cy,sx2,cx2,sy2,cy2)
    a00,a01,a10,a11,det=_matrix(C,j00,j01,j10,j11,False)
    tl.store(A+i,a00,mask);tl.store(A+N+i,a01,mask)
    tl.store(A+2*N+i,a10,mask);tl.store(A+3*N+i,a11,mask)
    tl.store(DET+i,det,mask)


@triton.jit
def _solve(a00,a01,a10,a11,b0,b1,det):
    z0=ld.div_rn(ld.sub_rn(ld.mul_rn(a11,b0),ld.mul_rn(a01,b1)),det)
    # Original is (-a10)*b0 + a00*b1, not a00*b1 - a10*b0.
    z1=ld.div_rn(ld.add_rn(ld.mul_rn(-a10,b0),ld.mul_rn(a00,b1)),det)
    return z0,z1


@triton.jit
def update_kernel(Y,A,DET,RES,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    a00=tl.load(A+i,mask,0);a01=tl.load(A+N+i,mask,0)
    a10=tl.load(A+2*N+i,mask,0);a11=tl.load(A+3*N+i,mask,0)
    z0,z1=_solve(a00,a01,a10,a11,tl.load(RES+i,mask,0),tl.load(RES+N+i,mask,0),tl.load(DET+i,mask,1))
    tl.store(Y+i,ld.sub_rn(tl.load(Y+i,mask,0),z0),mask)
    tl.store(Y+N+i,ld.sub_rn(tl.load(Y+N+i,mask,0),z1),mask)


@triton.jit
def reverse_matrix_kernel(X,XNEXT,U,C,MID,TRIG,A,DET,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    two=tl.load(C+2)
    m0=ld.div_rn(ld.add_rn(tl.load(X+i,mask,0),tl.load(XNEXT+i,mask,0)),two)
    m1=ld.div_rn(ld.add_rn(tl.load(X+N+i,mask,0),tl.load(XNEXT+N+i,mask,0)),two)
    sx,cx,sy,cy,sx2,cx2,sy2,cy2=_pairs(m0,m1,C)
    _store_pairs(TRIG,i,N,mask,sx,cx,sy,cy,sx2,cx2,sy2,cy2)
    j00,j01,j10,j11=_jacobian(C,tl.load(U),tl.load(U+1),sx,cx,sy,cy,sx2,cx2,sy2,cy2)
    a00,a01,a10,a11,det=_matrix(C,j00,j01,j10,j11,True)
    tl.store(MID+i,m0,mask);tl.store(MID+N+i,m1,mask)
    tl.store(A+i,a00,mask);tl.store(A+N+i,a01,mask)
    tl.store(A+2*N+i,a10,mask);tl.store(A+3*N+i,a11,mask)
    tl.store(DET+i,det,mask)


@triton.jit
def reverse_update_kernel(P,A,DET,TRIG,C,PREVIOUS,PRODUCTS,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    a00=tl.load(A+i,mask,0);a01=tl.load(A+N+i,mask,0)
    a10=tl.load(A+2*N+i,mask,0);a11=tl.load(A+3*N+i,mask,0)
    p0=tl.load(P+i,mask,0);p1=tl.load(P+N+i,mask,0)
    z0,z1=_solve(a00,a01,a10,a11,p0,p1,tl.load(DET+i,mask,1))
    two=tl.load(C+2)
    previous0=ld.sub_rn(ld.mul_rn(two,z0),p0);previous1=ld.sub_rn(ld.mul_rn(two,z1),p1)
    pm0=ld.div_rn(ld.add_rn(p0,previous0),two);pm1=ld.div_rn(ld.add_rn(p1,previous1),two)
    sx,cx,sy,cy,sx2,cx2,sy2,cy2=_load_pairs(TRIG,i,N,mask)
    b00,b01,b10,b11=_basis(C,sx,cx,sy,cy,sx2,cx2,sy2,cy2)
    tl.store(PREVIOUS+i,previous0,mask);tl.store(PREVIOUS+N+i,previous1,mask)
    # Preserve each original pm*v contiguous (2,N) operand and torch.sum order.
    tl.store(PRODUCTS+i,ld.mul_rn(pm0,b00),mask)
    tl.store(PRODUCTS+N+i,ld.mul_rn(pm1,b01),mask)
    tl.store(PRODUCTS+2*N+i,ld.mul_rn(pm0,b10),mask)
    tl.store(PRODUCTS+3*N+i,ld.mul_rn(pm1,b11),mask)
