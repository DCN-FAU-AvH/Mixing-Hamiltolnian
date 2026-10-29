"""Residual-controlled midpoint integration and projected-gradient updates."""
import torch

def solve2(a,b):
    det=a[0,0]*a[1,1]-a[0,1]*a[1,0]
    if torch.any(torch.abs(det)<1e-14):
        raise RuntimeError('Singular midpoint Jacobian; reduce the time step.')
    return torch.stack(((a[1,1]*b[0]-a[0,1]*b[1])/det,
                        (-a[1,0]*b[0]+a[0,0]*b[1])/det))

def midpoint_step(x,dt,u,basis,jacobian,tol=2e-14,maxiter=30):
    y=x.clone()
    for _ in range(maxiter):
        mid=(x+y)/2
        velocity=sum(uk*b for uk,b in zip(u,basis(mid)))
        res=y-x-dt*velocity
        if not torch.isfinite(res).all():raise RuntimeError('Nonfinite midpoint residual.')
        if torch.max(torch.abs(res))<=tol*(1+torch.max(torch.abs(x))):return y
        a=-dt/2*sum(uk*g for uk,g in zip(u,jacobian(mid)))
        a[0,0]+=1;a[1,1]+=1
        y=y-solve2(a,res)
    raise RuntimeError('Midpoint Newton iteration failed; reduce the time step.')

def adjoint_step(p,dt,jac):
    a=-dt/2*jac.transpose(0,1)
    a[0,0]+=1;a[1,1]+=1
    mid=solve2(a,p)
    return 2*mid-p

def project(u,radius,dt):
    norm=torch.sqrt(dt*torch.sum(u*u))
    if norm>radius:return u*(radius/norm)
    return u

def projected_residual(u,g,radius,dt):
    """Relative L2 projected-gradient residual, with g the coordinate derivative."""
    d=u-project(u-g/dt,radius,dt)
    return float(torch.sqrt(dt*torch.sum(d*d))/max(1.,float(torch.sqrt(dt*torch.sum(u*u)))))

def projected_step(u,g,j,evaluate,radius,dt,eta=1.,c1=1e-4):
    """Armijo uses the actual feasible displacement; returns u,J,state,eta."""
    for _ in range(60):
        trial=project(u-eta*g/dt,radius,dt)
        displacement=trial-u;slope=torch.sum(g*displacement)
        if torch.max(torch.abs(displacement))==0:
            val,state=evaluate(u);return u,val,state,eta
        if slope<0:
            try:val,state=evaluate(trial)
            except RuntimeError:
                eta*=.5;continue
            if torch.isfinite(val) and val<=j+c1*slope:
                return trial,val,state,eta
        eta*=.5
    raise RuntimeError('Projected Armijo line search failed; no convergence declared.')
