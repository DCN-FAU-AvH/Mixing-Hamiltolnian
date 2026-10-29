"""Scalar binary64 double-double screen; no production import or state mutation.

Dekker products require finite operands whose split does not overflow. The
screen's coordinates, controls and Jacobians are far below that limit.
The sine is a degree-41 Taylor polynomial on [-pi/2,pi/2], evaluated in DD.
It preserves the frozen binary64 pi rather than replacing it by analytic pi.
"""
import math


def two_sum(a,b):
    s=a+b;bb=s-a
    return s,(a-(s-bb))+(b-bb)


def two_product(a,b):
    p=a*b
    ca=134217729.*a;ah=ca-(ca-a);al=a-ah
    cb=134217729.*b;bh=cb-(cb-b);bl=b-bh
    return p,((ah*bh-p)+ah*bl+al*bh)+al*bl


class DD:
    __slots__=('hi','lo')
    def __init__(self,hi=0.,lo=0.):self.hi,self.lo=two_sum(float(hi),float(lo))
    @staticmethod
    def of(x):return x if isinstance(x,DD) else DD(x)
    def __float__(self):return self.hi+self.lo
    def __neg__(self):return DD(-self.hi,-self.lo)
    def __abs__(self):return -self if self.hi<0 or (self.hi==0 and self.lo<0) else self
    def __add__(self,b):
        b=DD.of(b);s,e=two_sum(self.hi,b.hi);t,f=two_sum(self.lo,b.lo)
        e+=t;s,e=two_sum(s,e);e+=f
        return DD(s,e)
    __radd__=__add__
    def __sub__(self,b):return self+-DD.of(b)
    def __rsub__(self,b):return DD.of(b)+-self
    def __mul__(self,b):
        b=DD.of(b);p,e=two_product(self.hi,b.hi)
        e+=(self.hi*b.lo+self.lo*b.hi)
        e+=self.lo*b.lo
        return DD(p,e)
    __rmul__=__mul__
    def __truediv__(self,b):
        b=DD.of(b);q1=self.hi/b.hi;r=self-b*q1
        q2=r.hi/b.hi;r=r-b*q2;q3=r.hi/b.hi
        return DD(q1)+DD(q2)+DD(q3)
    def __rtruediv__(self,b):return DD.of(b)/self


def sin_dd(x):
    x=DD.of(x);term=x;total=x;minus_square=-(x*x)
    for n in range(1,21):
        term=(term*minus_square)/((2*n)*(2*n+1))
        total=total+term
    return total


def sin_libm_dd(x):
    """Preserve low-angle correction, but retain libm high-value error."""
    x=DD.of(x)
    return DD(math.sin(x.hi))+DD(math.cos(x.hi))*x.lo


def nearest_integer_dd(z):
    low=math.floor(z.hi);d=z-low
    greater=d.hi>.5 or (d.hi==.5 and d.lo>0)
    equal=d.hi==.5 and d.lo==0
    return low+int(greater or (equal and low%2))


def trig(x,k,ctor,sine):
    z=x*k
    near=nearest_integer_dd(z) if isinstance(z,DD) else round(z)
    delta=z-near;parity=1 if near%2==0 else -1
    pi=ctor(math.pi)
    return parity*sine(pi*delta),parity*sine(pi*(ctor(.5)-abs(delta)))


def velocity_jac(x,y,u,v,ctor,sine):
    pi,npi,p2,np2,pisq,p2sq=map(ctor,(math.pi,-math.pi,2*math.pi,-2*math.pi,math.pi**2,4*math.pi**2))
    sx,cx=trig(x,1,ctor,sine);sy,cy=trig(y,1,ctor,sine)
    s2x,c2x=trig(x,2,ctor,sine);s2y,c2y=trig(y,2,ctor,sine)
    vx=u*((npi*sx)*cy)+v*((np2*s2x)*c2y)
    vy=u*((pi*cx)*sy)+v*((p2*c2x)*s2y)
    a=u*((-pisq*cx)*cy)+v*((-p2sq*c2x)*c2y)
    b=u*((pisq*sx)*sy)+v*((p2sq*s2x)*s2y)
    return vx,vy,a,b,-b,-a


def integrate(x0,control,counts,variant,schedule='saved',residual_limits=None):
    ctor=float if variant.startswith('fp64') else DD
    sine=math.sin if ctor is float else (sin_dd if variant=='dd_poly' else sin_libm_dd)
    dt=ctor(.001);half=ctor(.0005)
    x,y=map(ctor,x0);maxres=0.;actual_counts=[]
    for n,(u,v) in enumerate(control):
        u,v=ctor(u),ctor(v);limit=int(counts[n])-1 if schedule=='saved' else 30
        delta=variant!='fp64_original'
        xx,yy=(ctor(0),ctor(0)) if delta else (x,y)
        for it in range(limit):
            mx,my=(x+xx/2,y+yy/2) if delta else ((x+xx)/2,(y+yy)/2)
            vx,vy,a,b,c,d=velocity_jac(mx,my,u,v,ctor,sine)
            r1,r2=(xx-dt*vx,yy-dt*vy) if delta else (xx-x-dt*vx,yy-y-dt*vy)
            residual=max(abs(float(r1)),abs(float(r2)))
            if schedule=='original_guard':
                if residual_limits is None:raise ValueError('original_guard requires archived full-curve limits')
                if residual<=float(residual_limits[n]):break
            A,B,C,D=1-half*a,-half*b,-half*c,1-half*d;det=A*D-B*C
            if abs(float(det))<1e-14:raise ArithmeticError('original determinant guard')
            xx=xx-(D*r1-B*r2)/det;yy=yy-(-C*r1+A*r2)/det
        else:
            if schedule=='original_guard':raise ArithmeticError('original30check limit')
        mx,my=(x+xx/2,y+yy/2) if delta else ((x+xx)/2,(y+yy)/2)
        vx,vy,*_=velocity_jac(mx,my,u,v,ctor,sine)
        r1,r2=(xx-dt*vx,yy-dt*vy) if delta else (xx-x-dt*vx,yy-y-dt*vy)
        maxres=max(maxres,abs(float(r1)),abs(float(r2)))
        x,y=(x+xx,y+yy) if delta else (xx,yy)
        actual_counts.append(it+1 if schedule=='original_guard' else int(counts[n]))
    endpoint=[(v.hi,v.lo) if isinstance(v,DD) else (v,0.) for v in (x,y)]
    return dict(endpoint_high_low=endpoint,maximum_residual=maxres,newton_checks=actual_counts)
