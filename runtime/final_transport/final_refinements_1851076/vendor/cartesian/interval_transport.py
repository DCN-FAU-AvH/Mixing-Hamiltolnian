"""Only the applied macro-interval control differs from the frozen evaluator."""
import math
import time
import torch
from refinement_transport import RefinementCartesianTransport
from checked_cartesian_transport import raw_original_L, true_residual


class IntervalCartesianTransport(RefinementCartesianTransport):
    def control_indices(self, n):
        # Both CN sides and every CFL substep use this one unchanged row.
        if not 0 <= n < self.steps:
            raise IndexError('Original macro interval out of range')
        return [n, n]

    @torch.no_grad()
    def advance(self, x, n):
        self.check_limit()
        started=time.perf_counter()
        orig=self.original
        dt=float((self.times[n+1]-self.times[n]).item())
        vmid=self.state._v_center_cell(n)
        if not bool(torch.isfinite(vmid).all()):
            raise RuntimeError('Nonfinite velocity before original masking')
        vmid=orig._nz(vmid.to(torch.float64)); orig._finite(vmid,'v_mid(fwd)')
        rawx,rawy=orig.build_face_velocities_from_cell(vmid,self.h)
        div=orig.div_faces(rawx,rawy,self.h)
        # Original CG already removes rhs mean and potential mean. Keep both.
        # Stable DCT changes the solver, not the discrete Poisson/face operator.
        rhs=div-div.mean()
        if self.projection_backend=='original_cg':
            p=orig.cg_poisson_neumann(div,self.h)
            dct_diag=None
        else:
            rhs_numpy=rhs.cpu().numpy()
            potential,_,dct_diag=self.projection_solver.solve(rhs_numpy,meanfree_rhs=rhs_numpy)
            p=torch.from_numpy(potential).to(device=self.device,dtype=torch.float64)
            p=p-p.mean()
        proj=true_residual(orig.laplace_neumann(p,self.h),rhs,1e-12)
        gx,gy=orig.grad_p_to_faces(p,self.h)
        vx,vy=rawx-gx,rawy-gy
        vx[:,0]=0.0; vx[:,-1]=0.0; vy[0,:]=0.0; vy[-1,:]=0.0
        proj.update({'step':n,'solver':self.projection_backend,'original_cg_cap':500,
                     'original_rhs_mean_removed':True,'divergence_mean_before_projection':float(div.mean().item()),
                     'rhs_mean_after_original_subtraction':float(rhs.mean().item()),'dct_diagnostic':dct_diag,
                     'post_projection_divergence_maxabs':float(orig.div_faces(vx,vy,self.h).abs().max().item())})
        self.projection_count+=1
        self.logger('projection',proj)
        if proj['status']!='PASS':
            self.failed_state={'projection_p':p,'projection_rhs':rhs,'vx':vx,'vy':vy}
            raise RuntimeError('Projection original-operator true residual failed at macro step '+str(n))
        spd=torch.sqrt(vmid[0]**2+vmid[1]**2)
        vmax=torch.nan_to_num(spd,nan=0.0,posinf=0.0,neginf=0.0).max().item()
        nsub=max(1,int(math.ceil((vmax*dt/self.h)/0.9)))
        original_dt_sub=dt/nsub
        dt_sub=original_dt_sub/self.time_factor
        x=x.clone()
        for micro in range(nsub*self.time_factor):
            sub, half = divmod(micro, self.time_factor)
            self.check_limit()
            substarted=time.perf_counter()
            Lx=orig.L_operator_faces(x,vx,vy,self.h)
            RHS=orig._nz(x+0.5*dt_sub*Lx); orig._finite(RHS,'RHS(fwd)')
            def A_op(z):
                return orig._nz(orig.L_operator_faces(z,vx,vy,self.h))
            operator_calls = 0
            def A_lin(z):
                nonlocal operator_calls
                operator_calls += 1
                return orig._nz(z-0.5*dt_sub*A_op(z))
            newx, solver_calls = self.solve_counted(A_lin, RHS, x, dt_sub)
            # Guard BOTH unmasked sides of the original CN equation.
            raw_rhs=x+0.5*dt_sub*raw_original_L(x,vx,vy,self.h)
            raw_lhs=newx-0.5*dt_sub*raw_original_L(newx,vx,vy,self.h)
            diag=true_residual(raw_lhs,raw_rhs,1e-12)
            diag.update({'step':n,'substep':sub,'substeps':nsub,'dt_sub':dt_sub,
                         'solver':'original_gmres_with_original_fallback',
                         'max_iter':2000,'restart':40,'iterations_reported_by_original':None,
                         'seconds':time.perf_counter()-substarted,
                         'time_factor':self.time_factor,'original_dt_sub':original_dt_sub,
                         'half_substep':half,'macro_velocity_control_indices':self.control_indices(n),
                         'linear_operator_calls':operator_calls,'gmres_calls':solver_calls,
                         'projection_reused_for_all_macro_substeps':True})
            self.cn_count+=1
            self.logger('transport',diag)
            if diag['status']!='PASS':
                self.failed_state={'theta_old':x,'theta_attempt':newx,'raw_rhs':raw_rhs,'raw_lhs':raw_lhs,'vx':vx,'vy':vy}
                raise RuntimeError('Original CN true residual failed at macro/substep '+str((n,sub)))
            x=newx
        self.completed_steps=n+1
        self.forward_seconds+=time.perf_counter()-started
        return x
