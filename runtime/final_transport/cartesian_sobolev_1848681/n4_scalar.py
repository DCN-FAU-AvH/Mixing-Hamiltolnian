"""Four-mode velocity extension; inherited C finite-volume/norm solvers unchanged."""
import time
import numpy as np
import torch
from shared_cartesian.FONC_mixnorm import State
from shared_cartesian.mix_norm import MixNorm


class StateN4(State):
    def __init__(self, XY, h, times, control, device):
        if control.ndim != 2 or control.shape[1] != 4:
            raise ValueError('StateN4 requires [intervals,4] control')
        super().__init__(XY, h, times, control[:, 0], control[:, 1], device, 'example1')
        self.control4 = control.to(device=device, dtype=torch.float64).contiguous()
        self.basis4 = [self.b1_n, self.b2_n]
        for k in (3, 4):
            a = k * torch.pi
            x, y = self.XY[0], self.XY[1]
            self.basis4.append(torch.stack((-a * torch.sin(a*x) * torch.cos(a*y),
                                            a * torch.cos(a*x) * torch.sin(a*y))))

    def _v_center_cell(self, t_idx):
        count, time_count = self.control4.shape[0], self.time.shape[0]
        index = int(min(((t_idx + 0.5) * count) // (time_count - 1), count - 1))
        un = self.control4[index]
        v = un[0]*self.basis4[0] + un[1]*self.basis4[1]
        v = v + un[2]*self.basis4[2] + un[3]*self.basis4[3]
        return self._n2c(v)


@torch.no_grad()
def final_scalar_n4(control):
    assert control.shape == (1000, 4)
    device = control.device
    torch.cuda.synchronize()
    started = time.perf_counter()
    times = torch.linspace(0, 1, 1001, dtype=torch.float64, device=device)
    coordinates = torch.linspace(0, 1, 501, dtype=torch.float64, device=device)
    Y, X = torch.meshgrid(coordinates, coordinates, indexing='ij')
    solver = StateN4(torch.stack((X, Y)), 1./500, times, control, device)
    theta = solver.solve()
    torch.cuda.synchronize()
    norm_started = time.perf_counter()
    norms = torch.empty(1001, dtype=torch.float64, device=device)
    for k in range(1001):
        if k % 100 == 0:
            print(f'N4 MixNorm Step {k}/1001', flush=True)
        _, norm = MixNorm(theta[k], 1./500).solve()
        norms[k] = norm
    torch.cuda.synchronize()
    norm_seconds = time.perf_counter() - norm_started
    t, values = times.cpu().numpy(), norms.cpu().numpy()
    timing = {'final_forward_seconds': solver.forward_seconds,
              'final_norm_seconds': norm_seconds,
              'scalar_report_wall_seconds': time.perf_counter()-started,
              'scalar_grid': [500, 500], 'norm_sample_count': 1001,
              'scalar_solve_count': 1,
              'all_norms_positive_finite': bool(np.isfinite(values).all() and (values > 0).all()),
              'scalar_time_control': 'Inherited C adjacent-control velocity average',
              'solver_change': 'State subclass adds modes3/4 to velocity; inherited State.solve and MixNorm unchanged.'}
    del theta, solver
    return t, values, timing
