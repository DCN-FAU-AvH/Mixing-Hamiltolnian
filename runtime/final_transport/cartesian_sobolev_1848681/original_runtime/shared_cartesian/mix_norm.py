# mix_norm.py
import torch
import torch.nn.functional as F

class MixNorm:
    def __init__(self, theta, h):
        # theta: 2D tensor (N x N grid of scalar values)
        # h: grid spacing
        self.theta = theta
        self.h = h

    def solve(self):
        # Solve for eta and mix-norm
        eta, mix_norm_val = self.solve_poisson_and_mixnorm(self.theta, self.h)
        return eta, mix_norm_val

    def solve_poisson_and_mixnorm(self, f, h):
        """
        Solve Δu = h^2 f on a rectangular grid with zero-Neumann BC
        using a 5-point stencil and a matrix-free Conjugate Gradient.
        For Neumann, the RHS must be mean-free. We project f to zero mean.
        Returns potential u and mix-norm ||∇u||_2.
        """
        N = f.shape[0]
        # Enforce Neumann compatibility (mean-free RHS)
        f = f - torch.mean(f)

        b = (h**2) * f.flatten()

        def A_func(x):
            u = x.view(N, N)
            u_pad = F.pad(u.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode='replicate').squeeze(0).squeeze(0)
            Au = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1] - 4.0 * u)
            return Au.flatten()

        def cg_solver(A, b_vec, tol=1e-6, max_iter=1000):
            x = torch.zeros_like(b_vec)
            r = b_vec - A(x)
            p = r.clone()
            rsold = torch.dot(r, r)
            bnrm = torch.norm(b_vec).item()
            if bnrm == 0.0:
                bnrm = 1.0
            for _ in range(max_iter):
                Ap = A(p)
                denom = torch.dot(p, Ap) + 1e-20
                alpha = rsold / denom
                x = x + alpha * p
                r = r - alpha * Ap
                rsnew = torch.dot(r, r)
                if torch.sqrt(rsnew).item() <= tol * bnrm:
                    break
                p = r + (rsnew / (rsold + 1e-30)) * p
                rsold = rsnew
            return x

        u_flat = cg_solver(A_func, b, tol=1e-6, max_iter=1000)
        u = u_flat.view(N, N)

        # Gauge fix (remove constant nullspace)
        u = u - torch.mean(u)

        # Gradient of u
        ux = torch.zeros_like(u)
        uy = torch.zeros_like(u)
        ux[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2 * h)
        uy[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * h)
        ux[0, :]  = (u[1, :] - u[0, :]) / h
        ux[-1, :] = (u[-1, :] - u[-2, :]) / h
        uy[:, 0]  = (u[:, 1] - u[:, 0]) / h
        uy[:, -1] = (u[:, -1] - u[:, -2]) / h

        mix_norm_val = torch.sqrt(torch.sum(ux**2 + uy**2) * (h**2))
        return u, mix_norm_val