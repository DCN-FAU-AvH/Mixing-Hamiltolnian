"""Isolated DD forward candidate, same frozen binary constants/midpoint equation.

Every add/multiply rounds explicitly. Only two-product's error uses FMA.
No fast math; kernels launch enable_fp_fusion=False. Mathematical sine target
is the literal frozen reduced expression, NOT analytic-pi sinpi. The frozen
analytic Jacobian remains the original Newton preconditioner. GPU validation
is mandatory; local syntax checks do not establish CUDA correctness.
State layout: [x_hi, y_hi, x_lo, y_lo] x N. No hidden rounding of carried state.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as ld


@triton.jit
def _sum(a,b):
    s=ld.add_rn(a,b);bb=ld.sub_rn(s,a)
    e=ld.add_rn(ld.sub_rn(a,ld.sub_rn(s,bb)),ld.sub_rn(b,bb))
    return s,e

@triton.jit
def _add(a,b):
    s,e=_sum(a[0],b[0]);t,f=_sum(a[1],b[1])
    e=ld.add_rn(e,t);s,e=_sum(s,e);e=ld.add_rn(e,f)
    return _sum(s,e)

@triton.jit
def _neg(a):return -a[0],-a[1]

@triton.jit
def _sub(a,b):return _add(a,_neg(b))

@triton.jit
def _mul(a,b):
    p=ld.mul_rn(a[0],b[0]);e=ld.fma_rn(a[0],b[0],-p)
    e=ld.add_rn(e,ld.add_rn(ld.mul_rn(a[0],b[1]),ld.mul_rn(a[1],b[0])))
    e=ld.add_rn(e,ld.mul_rn(a[1],b[1]))
    return _sum(p,e)

@triton.jit
def _div(a,b):
    zero=tl.full((),0,tl.float64)
    q1=ld.div_rn(a[0],b[0]);r=_sub(a,_mul(b,(q1,zero)))
    q2=ld.div_rn(r[0],b[0]);r=_sub(r,_mul(b,(q2,zero)))
    q3=ld.div_rn(r[0],b[0])
    return _add(_add((q1,zero),(q2,zero)),(q3,zero))

@triton.jit
def _abs(a):
    neg=(a[0]<0)|((a[0]==0)&(a[1]<0))
    return tl.where(neg,-a[0],a[0]),tl.where(neg,-a[1],a[1])

@triton.jit
def _sin(x):
    term=x;total=x;ms=_neg(_mul(x,x));zero=tl.full((),0,tl.float64)
    # A loop, not an approximation using native FP32 sine. Degree 41.
    for n in range(1,21):
        den=((2*n)*(2*n+1)).to(tl.float64)
        term=_div(_mul(term,ms),(den,zero));total=_add(total,term)
    return total

@triton.jit
def _pair(x,C,K:tl.constexpr):
    zero=tl.load(C);one=tl.load(C+1);two=tl.load(C+2);half=tl.load(C+3)
    z=_mul(x,(one if K==1 else two,zero))
    low=ld.floor(z[0]);d=_sub(z,(low,zero))
    odd=ld.fmod(low,two)!=zero
    greater=(d[0]>half)|((d[0]==half)&(d[1]>zero))
    equal=(d[0]==half)&(d[1]==zero)
    near=ld.add_rn(low,(greater|(equal&odd)).to(tl.float64))
    delta=_sub(z,(near,zero));parity=tl.where(ld.fmod(near,two)==zero,one,-one)
    pi=(tl.load(C+4),zero)
    si=_mul((parity,zero),_sin(_mul(pi,delta)))
    co=_mul((parity,zero),_sin(_mul(pi,_sub((half,zero),_abs(delta)))))
    return si,co

@triton.jit
def _velocity(x,y,u,v,C):
    z=tl.load(C);pi=(tl.load(C+4),z);npi=(tl.load(C+5),z)
    p2=(tl.load(C+6),z);np2=(tl.load(C+7),z)
    sq=(tl.load(C+8),z);nsq=(tl.load(C+9),z)
    sq4=(tl.load(C+10),z);nsq4=(tl.load(C+11),z)
    sx,cx=_pair(x,C,1);sy,cy=_pair(y,C,1)
    sx2,cx2=_pair(x,C,2);sy2,cy2=_pair(y,C,2)
    b00=_mul(_mul(npi,sx),cy);b01=_mul(_mul(pi,cx),sy)
    b10=_mul(_mul(np2,sx2),cy2);b11=_mul(_mul(p2,cx2),sy2)
    vx=_add(_mul(u,b00),_mul(v,b10));vy=_add(_mul(u,b01),_mul(v,b11))
    a=_add(_mul(u,_mul(_mul(nsq,cx),cy)),_mul(v,_mul(_mul(nsq4,cx2),cy2)))
    b=_add(_mul(u,_mul(_mul(sq,sx),sy)),_mul(v,_mul(_mul(sq4,sx2),sy2)))
    return vx,vy,a,b,_neg(b),_neg(a),b00,b01,b10,b11

@triton.jit
def _load(S,i,N,mask):
    return (tl.load(S+i,mask,0),tl.load(S+2*N+i,mask,0)),(tl.load(S+N+i,mask,0),tl.load(S+3*N+i,mask,0))

@triton.jit
def _store(S,i,N,mask,x,y):
    tl.store(S+i,x[0],mask);tl.store(S+N+i,y[0],mask)
    tl.store(S+2*N+i,x[1],mask);tl.store(S+3*N+i,y[1],mask)

@triton.jit
def evaluate_kernel(X,D,U,C,NEXT,RES,MID,BJ,DET,N:tl.constexpr,
                    PER_MARKER:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N;zero=tl.load(C)
    x,y=_load(X,i,N,mask);dx,dy=_load(D,i,N,mask)
    half=(tl.load(C+3),zero);dt=(tl.load(C+12),zero);negdt2=(tl.load(C+13),zero)
    mx=_add(x,_mul(dx,half));my=_add(y,_mul(dy,half))
    if PER_MARKER:
        u=(tl.load(U+2*i,mask,0),zero);v=(tl.load(U+2*i+1,mask,0),zero)
    else:
        u=(tl.load(U),zero);v=(tl.load(U+1),zero)
    vx,vy,a,b,c,d,b00,b01,b10,b11=_velocity(mx,my,u,v,C)
    r1=_sub(dx,_mul(dt,vx));r2=_sub(dy,_mul(dt,vy))
    one=(tl.load(C+1),zero)
    A=_add(one,_mul(negdt2,a));B=_mul(negdt2,b)
    CC=_mul(negdt2,c);Dmat=_add(one,_mul(negdt2,d))
    det=_sub(_mul(A,Dmat),_mul(B,CC))
    q1=_div(_sub(_mul(Dmat,r1),_mul(B,r2)),det)
    q2=_div(_add(_mul(_neg(CC),r1),_mul(A,r2)),det)
    _store(NEXT,i,N,mask,_sub(dx,q1),_sub(dy,q2))
    _store(MID,i,N,mask,mx,my)
    # Residual is rounded only after cancellation is performed in DD.
    tl.store(RES+i,ld.add_rn(r1[0],r1[1]),mask)
    tl.store(RES+N+i,ld.add_rn(r2[0],r2[1]),mask)
    tl.store(DET+i,ld.add_rn(det[0],det[1]),mask)
    tl.store(BJ+i,ld.add_rn(b00[0],b00[1]),mask)
    tl.store(BJ+N+i,ld.add_rn(b01[0],b01[1]),mask)
    tl.store(BJ+2*N+i,ld.add_rn(b10[0],b10[1]),mask)
    tl.store(BJ+3*N+i,ld.add_rn(b11[0],b11[1]),mask)
    tl.store(BJ+4*N+i,ld.add_rn(a[0],a[1]),mask)
    tl.store(BJ+5*N+i,ld.add_rn(b[0],b[1]),mask)
    tl.store(BJ+6*N+i,ld.add_rn(c[0],c[1]),mask)
    tl.store(BJ+7*N+i,ld.add_rn(d[0],d[1]),mask)

@triton.jit
def commit_kernel(X,D,Y,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    x,y=_load(X,i,N,mask);dx,dy=_load(D,i,N,mask)
    _store(Y,i,N,mask,_add(x,dx),_add(y,dy))

@triton.jit
def chords_kernel(X,CHORD,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N-1
    x,y=_load(X,i,N,mask);xx,yy=_load(X,i+1,N,mask)
    dx=_sub(xx,x);dy=_sub(yy,y)
    tl.store(CHORD+i,ld.add_rn(dx[0],dx[1]),mask)
    tl.store(CHORD+(N-1)+i,ld.add_rn(dy[0],dy[1]),mask)
