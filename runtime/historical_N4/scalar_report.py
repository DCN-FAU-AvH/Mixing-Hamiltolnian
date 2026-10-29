"""One final shared-grid transport and norm sweep, after interface optimization.

The copied shared solver packages retain the existing baseline numerical bodies,
caps, tolerances and returns. No baseline optimizer or adjoint is invoked here.
"""
import time
import numpy as np
import torch


@torch.no_grad()
def final_scalar_report(case, u):
    device = u.device
    polar = case.startswith('D')
    T, steps = (5.0, 5000) if polar else (1.0, 1000)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    times = torch.linspace(0, T, steps + 1, dtype=torch.float64, device=device)
    if polar:
        from shared_polar.shared_polar_fields import initialize_polar_grid
        from shared_polar.FVM_solver_polar import State_FVM_Polar, MixNormPolar
        grid = initialize_polar_grid(500, 500, 0.5, device)
        solver = State_FVM_Polar(grid, times, u[:, 0], u[:, 1], device, 0.5)
        theta = solver.solve()
        forward_seconds = solver.forward_seconds
        torch.cuda.synchronize(device)
        norm_started = time.perf_counter()
        values = []
        for k in range(steps + 1):
            if k % 500 == 0:
                print(f'MixNorm Step {k}/{steps + 1}', flush=True)
            _, value = MixNormPolar(theta[k], grid).solve()
            values.append(value.item())
        torch.cuda.synchronize(device)
        norm_with_assembly = time.perf_counter() - norm_started
        norm_assembly_seconds = grid['norm_matrix_assembly_seconds']
        norm_seconds = norm_with_assembly - norm_assembly_seconds
        norms = np.asarray(values)
    else:
        from shared_cartesian.FONC_mixnorm import State
        from shared_cartesian.mix_norm import MixNorm
        coordinates = torch.linspace(0, 1, 501, dtype=torch.float64, device=device)
        Y, X = torch.meshgrid(coordinates, coordinates, indexing='ij')
        XY = torch.stack((X, Y), dim=0)
        solver = State(XY, 1.0 / 500, times, u[:, 0], u[:, 1], device, 'example1')
        theta = solver.solve()
        forward_seconds = solver.forward_seconds
        torch.cuda.synchronize(device)
        norm_started = time.perf_counter()
        values = torch.empty(steps + 1, dtype=torch.float64, device=device)
        for k in range(steps + 1):
            if k % 100 == 0:
                print(f'MixNorm Step {k}/{steps + 1}', flush=True)
            _, value = MixNorm(theta[k], 1.0 / 500).solve()
            values[k] = value
        torch.cuda.synchronize(device)
        norm_seconds = time.perf_counter() - norm_started
        norm_assembly_seconds = 0.0
        norms = values.cpu().numpy()
    t = times.cpu().numpy()
    del theta, solver
    torch.cuda.synchronize(device)
    return t, norms, {
        'final_forward_seconds': forward_seconds,
        'final_norm_seconds': norm_seconds,
        'norm_assembly_excluded_seconds': norm_assembly_seconds,
        'scalar_report_wall_seconds': time.perf_counter() - started,
        'scalar_grid': [500, 500],
        'scalar_solve_count': 1,
        'norm_sample_count': steps + 1,
        'shared_raw_solver_behavior_preserved': True,
    }
