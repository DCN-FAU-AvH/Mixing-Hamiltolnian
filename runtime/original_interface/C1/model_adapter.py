"""Fixed Cellular C1/C2 interface model; no new numerical kernels or objective."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = [[1e-5, 0.0], [0.0, 1e-5]]
DIMENSIONS = dict(markers=100000, steps=1000, T=1.0, epsilon=1e-8,
                  midpoint_tol=2e-16, midpoint_max_iterations=30, radius=10.0)


def case_config(case):
    if case not in ('C1', 'C2'):
        raise ValueError('Only the original two-mode Cellular C1/C2 cases are supported')
    return dict(polar=False, modes=2, T=1.0, steps=1000, markers=100000,
                initial='constant' if case == 'C1' else 'oscillatory')


def build_model(case, deadline):
    # The caller verifies the complete local source closure before importing us.
    from fused_marker import FusedCachedMarkerModel
    contract = json.loads((HERE/'runtime/shared_control_cost.json').read_text())
    group = contract['C1_C2']
    if (contract['lambda'] != 4e-5 or group['Q'] != Q or group['T'] != 1.0
            or group['dt'] != 0.001 or group['control_intervals'] != 1000):
        raise ValueError('The fixed Cellular control-cost contract changed')
    return FusedCachedMarkerModel(case_config(case), device='cuda', checkpoint=64,
        epsilon=1e-8, midpoint_tol=2e-16, control_matrix=group['Q'],
        deadline=deadline, radius=10.0)
