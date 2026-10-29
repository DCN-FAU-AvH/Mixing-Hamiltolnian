"""CPU direct solver for the existing discrete polar (-L + eps I) mix norm.

No transport operator is changed. Angular eigenvalues are those of the
periodic three-point *discrete* stencil. The zero angular mode uses a
rank-one lifted symmetric radial matrix and projects out only its constant
mode. All eps terms remain in every nonconstant mode. A separately assembled
original sparse matrix and a literal stencil check every returned solution.

This module performs no computation on import and has no remote operations.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix, eye


class FastPolarNorm:
    def __init__(self, Nr, Nphi, R=0.5, eps=1e-8,
                 residual_tolerance=1e-8, max_refinements=3):
        if not isinstance(Nr, (int, np.integer)) or Nr < 1:
            raise ValueError("Nr must be a positive integer")
        if not isinstance(Nphi, (int, np.integer)) or Nphi < 3:
            raise ValueError("Nphi must be an integer >= 3")
        if not np.isfinite(R) or R <= 0 or not np.isfinite(eps) or eps <= 0:
            raise ValueError("R and eps must be finite and positive")
        if residual_tolerance != 1e-8:
            raise ValueError("The original true weighted acceptance threshold is 1e-8")
        if not isinstance(max_refinements, int) or max_refinements < 0:
            raise ValueError("max_refinements must be a nonnegative integer")
        start = time.perf_counter()
        self.Nr, self.Nphi, self.R, self.eps = Nr, Nphi, float(R), float(eps)
        self.tolerance, self.max_refinements = residual_tolerance, max_refinements
        self.dr, self.dphi = R/Nr, 2*np.pi/Nphi
        self.rf = np.linspace(0.0, R, Nr+1, dtype=np.float64)
        self.rc = (self.rf[:-1]+self.rf[1:])/2
        self.area = np.broadcast_to((self.rc*self.dr*self.dphi)[:,None], (Nr,Nphi)).copy()
        self.total_area = float(np.sum(self.area))
        self.alpha = np.zeros(Nr)
        self.beta = np.zeros(Nr)
        self.alpha[:-1] = (self.rf[1:-1]/self.rc[:-1])/(self.dr*self.dr)
        self.beta[1:] = (self.rf[1:-1]/self.rc[1:])/(self.dr*self.dr)
        self.geom = (1.0/self.rc**2)/(self.dphi*self.dphi)
        self.sqrt_r = np.sqrt(self.rc)
        self.radial_diag = self.alpha+self.beta+self.eps
        self.radial_off = -self.rf[1:-1]/(self.dr**2*np.sqrt(self.rc[:-1]*self.rc[1:]))
        k = np.arange(Nphi//2+1)
        self.nu = 4*np.sin(np.pi*k/Nphi)**2/self.dphi**2

        # Constant radial mode is nearly singular relative to the coefficients.
        # The lift only acts along sqrt(r); on its orthogonal complement it
        # leaves the original regularized radial operator unchanged in exact math.
        radial0 = np.diag(self.radial_diag)
        if Nr > 1:
            radial0 += np.diag(self.radial_off,1)+np.diag(self.radial_off,-1)
        self.zero_lift = max(1.0, float(np.max(self.alpha+self.beta)))
        radial0 += self.zero_lift*np.outer(self.sqrt_r,self.sqrt_r)/np.dot(self.sqrt_r,self.sqrt_r)
        self.zero_factor = cho_factor(radial0, lower=True, check_finite=True)

        # Batched LDL^T factors for all nonzero angular modes.
        self.factor_diag = self.radial_diag[:,None]+self.nu[None,1:]/self.rc[:,None]**2
        self.factor_lower = np.empty((Nr-1, len(k)-1))
        for i in range(1,Nr):
            self.factor_lower[i-1] = self.radial_off[i-1]/self.factor_diag[i-1]
            self.factor_diag[i] -= self.factor_lower[i-1]*self.radial_off[i-1]
        if not np.isfinite(self.factor_diag).all() or np.any(self.factor_diag <= 0):
            raise ArithmeticError("Nonpositive/nonfinite LDL pivot")
        self.original_matrix = self._assemble_original_matrix()
        self.setup_seconds = time.perf_counter()-start

    def _assemble_original_matrix(self):
        """Literal coefficient/COO construction of frozen get_laplacian_matrix_sparse."""
        nr, nphi = self.Nr, self.Nphi
        rows, cols, data = [], [], []
        def add(r,c,v): rows.extend(r); cols.extend(c); data.extend(v)
        factor_base = 1.0/(self.dr*self.dr)
        for i in range(nr):
            inv_r = 1.0/self.rc[i]
            if i < nr-1:
                coef = (self.rf[i+1]*inv_r)*factor_base
                curr=i*nphi+np.arange(nphi); nxt=(i+1)*nphi+np.arange(nphi)
                add(curr,nxt,np.full(nphi,coef)); add(curr,curr,np.full(nphi,-coef))
            if i > 0:
                coef = (self.rf[i]*inv_r)*factor_base
                curr=i*nphi+np.arange(nphi); prev=(i-1)*nphi+np.arange(nphi)
                add(curr,curr,np.full(nphi,-coef)); add(curr,prev,np.full(nphi,coef))
        factor_phi = 1.0/(self.dphi*self.dphi)
        for i in range(nr):
            geom=(1.0/self.rc[i]**2)*factor_phi
            js=np.arange(nphi); row=i*nphi+js
            add(row,i*nphi+(js+1)%nphi,np.full(nphi,geom))
            add(row,row,np.full(nphi,-2*geom))
            add(row,i*nphi+(js-1)%nphi,np.full(nphi,geom))
        L=coo_matrix((data,(rows,cols)),shape=(nr*nphi,nr*nphi),dtype=np.float64).tocsc()
        return -L+self.eps*eye(nr*nphi,format="csc")

    def _remove_mean(self, x):
        return x-float(np.sum(x*self.area)/self.total_area)

    def _solve_projected(self, rhs):
        transformed = np.fft.rfft(rhs, axis=1, norm="ortho")*self.sqrt_r[:,None]
        out = np.empty_like(transformed)
        b0=transformed[:,0].real
        b0=b0-self.sqrt_r*(np.dot(self.sqrt_r,b0)/np.dot(self.sqrt_r,self.sqrt_r))
        y0=cho_solve(self.zero_factor,b0,check_finite=False)
        y0=y0-self.sqrt_r*(np.dot(self.sqrt_r,y0)/np.dot(self.sqrt_r,self.sqrt_r))
        out[:,0]=y0
        y=transformed[:,1:].copy()
        for i in range(1,self.Nr):
            y[i] -= self.factor_lower[i-1]*y[i-1]
        y /= self.factor_diag
        for i in range(self.Nr-2,-1,-1):
            y[i] -= self.factor_lower[i]*y[i+1]
        out[:,1:]=y
        eta=np.fft.irfft(out/self.sqrt_r[:,None],n=self.Nphi,axis=1,norm="ortho")
        return self._remove_mean(eta)

    def literal_matvec(self, eta):
        """Original stencil, evaluated as neighbor differences for an independent order."""
        y=self.eps*eta.copy()
        y[:-1] += self.alpha[:-1,None]*(eta[:-1]-eta[1:])
        y[1:] += self.beta[1:,None]*(eta[1:]-eta[:-1])
        y += self.geom[:,None]*(2*eta-np.roll(eta,1,axis=1)-np.roll(eta,-1,axis=1))
        return y

    def _residuals(self, eta, f, rhs_norm):
        sparse_res=(self.original_matrix@eta.ravel()).reshape(f.shape)-f
        literal_res=self.literal_matvec(eta)-f
        def norm(x): return float(np.sqrt(np.sum(self.area*x*x)))
        sr,lr=norm(sparse_res),norm(literal_res)
        denom=rhs_norm if rhs_norm else 1.0
        return sparse_res, {"weighted_true_relative_sparse":sr/denom,
                            "weighted_true_relative_literal":lr/denom,
                            "weighted_absolute_sparse":sr,"weighted_absolute_literal":lr}

    def solve(self, theta):
        start=time.perf_counter()
        theta=np.asarray(theta,dtype=np.float64)
        if theta.shape != (self.Nr,self.Nphi) or not np.isfinite(theta).all():
            raise ValueError("theta must be finite with shape (Nr,Nphi)")
        mean_theta=float(np.sum(theta*self.area)/self.total_area)
        f=theta-mean_theta
        rhs_norm=float(np.sqrt(np.sum(self.area*f*f)))
        eta=np.zeros_like(f) if rhs_norm==0 else self._solve_projected(f)
        records=[]
        for iteration in range(self.max_refinements+1):
            residual,stats=self._residuals(eta,f,rhs_norm)
            records.append({"refinement":iteration,**stats})
            if max(stats["weighted_true_relative_sparse"],stats["weighted_true_relative_literal"]) <= self.tolerance:
                break
            if iteration==self.max_refinements:
                break
            eta=self._remove_mean(eta+self._solve_projected(-residual))
        quadratic=float(np.sum(self.area*eta*f))
        finite=bool(np.isfinite(eta).all() and np.isfinite(quadratic))
        passed=finite and quadratic>=0 and max(stats["weighted_true_relative_sparse"],stats["weighted_true_relative_literal"])<=self.tolerance
        value=float(np.sqrt(quadratic)) if finite and quadratic>=0 else float("nan")
        diagnostics={"status":"STRICT_PASS" if passed else "FAILED_TRUE_RESIDUAL_OR_QUADRATIC",
            "passed":passed,"equation":"(-L_original + eps I) eta = theta - weighted_mean(theta)",
            "grid":[self.Nr,self.Nphi],"R":self.R,"eps":self.eps,
            "theta_weighted_mean":mean_theta,"eta_weighted_mean":float(np.sum(eta*self.area)/self.total_area),
            "rhs_weighted_mean":float(np.sum(f*self.area)/self.total_area),
            "input_exactly_constant":bool(np.max(theta)==np.min(theta)),
            "rhs_weighted_norm":rhs_norm,"quadratic":quadratic,
            "residual_tolerance":self.tolerance,"refinement_records":records,
            **stats,"zero_mode_lift":self.zero_lift,"solve_seconds":time.perf_counter()-start,
            "setup_seconds":self.setup_seconds,"all_fields_finite":finite,
            "angular_symbol":"4 sin(pi*k/Nphi)^2/dphi^2","mean_free_zero_mode":True,
            "transport_changed":False}
        return eta,value,diagnostics
