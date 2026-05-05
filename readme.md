# Hamiltonian Interface Dynamics for Reduced-Order Optimization of Incompressible Mixing

This repository contains a reference PyTorch implementation of the structure-preserving reduced-order optimal control framework introduced in the paper

> Z. Li and E. Zuazua. *Hamiltonian Interface Dynamics for Reduced-Order Optimization of Incompressible Mixing.*

The optimizer maximizes the length of an advected material interface under an `L^2` penalty on the control coefficients. The forward (interface) and adjoint dynamics are integrated by the implicit midpoint rule on tracked marker points; gradients are assembled by the discrete adjoint of the marker/polyline objective and used in a projected Polak–Ribière conjugate-gradient method with Armijo line search. After the optimizer converges, the optimized controls are re-evaluated on an independent Eulerian finite-volume transport solver, and the resulting `Ḣ^{-1}` mix-norm of the transported scalar is reported alongside the geometric interface length.

The repository reproduces the three numerical sections of the paper:

| Script | Geometry | Basis | Section in paper |
|---|---|---|---|
| `main.py` | unit square | 2 cellular-flow modes (k = 1, 2) | §5.2 |
| `main_polar.py` | unit disk (radius 0.5) | 1 Doswell vortex + 5 multi-vortex Doswell | §5.3 |
| `main_N4.py` | unit square | 4 cellular-flow modes (k = 1,…,4) | §5.5 |

## Installation

Clone the repository and install the requirements (a virtual environment is recommended):

```bash
pip install -r requirements.txt
```

The code runs on either CPU or CUDA — the device is selected automatically. CUDA is recommended for `main.py` and `main_N4.py` (which track `O(10^5)` markers); the polar Doswell case is moderately CPU-friendly.

## Usage

Each script writes its outputs to `results/<timestamp>/` (created automatically) and produces:

- `interface_t*.png` — snapshots of the optimized interface;
- `interface_length.png` — interface length vs. time, with a fitted exponential rate;
- `mixnorm.png` — `Ḣ^{-1}` mix-norm vs. time, with a fitted exponential decay rate;
- `theta_t*.png` — snapshots of the transported scalar (Eulerian validation);
- `u1u2.png` (or `u1u2u3u4.png`) — the optimized control coefficients;
- `cost_convergence.png` — `J_h` vs. iteration;
- `data.npz` — control histories, mix-norm time series, and `J_h` history;
- `0_scenario.txt` — log of run parameters.

### (1) Cellular flow with `N = 2` (unit square)

```bash
python main.py --init 1 --R_u 10.0     # constant initial guess
python main.py --init 2 --R_u 10.0     # cosine/sine initial guess
```

The two basis stream functions are `h_k(x, y) = sin(k π x) sin(k π y)`, `k = 1, 2`. The optimizer parameters used in the paper (`T = 1`, `M_t = 1000`, `N_p = 100,000`, `λ = 4·10^{-5}`, `ε_tol = 10^{-6}`) are set as the defaults of `main.py`. The flag `--init` selects the constant (`u_1 = u_2 = 1`) or oscillatory (`u_1 = cos(πt/2T)`, `u_2 = sin(πt/2T)`) initial guess; `--R_u` is the radius of the `L^2(0,T;ℝ^N)` ball used by the projected gradient.

### (2) Doswell frontogenesis on the unit disk

```bash
python main_polar.py --init 1 --R_u 10.0     # constant initial guess
python main_polar.py --init 2 --R_u 10.0     # cosine/sine initial guess
```

The two basis fields are (i) the standard Doswell frontogenesis vortex `v_Doswell` centered at `x_c = (0.5, 0.5)` and (ii) a five-cell multi-vortex Doswell-type field built from five Doswell vortices supported on five embedded discs with a cubic radial cutoff that enforces no-penetration on each disc boundary. Default parameters: `T = 5`, `M_t = 5000`, `N_p = 100,000`, `γ_k = 10^{-5}`, `ε_tol = 10^{-4}`.

### (3) Cellular flow with `N = 4` (limit case)

```bash
python main_N4.py --R_u 10.0
```

The basis is enlarged to `h_k(x, y) = sin(k π x) sin(k π y)`, `k = 1, …, 4`. This experiment documents the methodological limit of the geometric surrogate (§5.5 of the paper): the optimizer reaches a deeper minimum of the interface-length cost and produces a substantially longer interface than the `N = 2` baseline, but the corresponding `Ḣ^{-1}` decay rate is *lower*, indicating that interface length is an effective but not fully faithful proxy for mixing once the interface becomes geometrically complex.

## Repository layout

```
length-optimize/
├── main.py             # cellular flow, N = 2 (square)
├── main_polar.py       # Doswell frontogenesis, N = 2 (disk)
├── main_N4.py          # cellular flow, N = 4 (square)
├── requirements.txt
├── readme.md
└── utils/
    ├── FONC.py             # cellular: cost, discrete adjoint gradient, projected CG with Armijo
    ├── FONC_polar.py       # Doswell: cost, discrete adjoint gradient, projected CG with Armijo
    ├── FVM_solver.py       # cellular: Eulerian finite-volume transport solver + Ḣ⁻¹ mix-norm
    ├── FVM_solver_polar.py # Doswell: Eulerian polar finite-volume transport solver + Ḣ⁻¹ mix-norm
    ├── ODE_solver.py       # implicit-midpoint forward/adjoint marker integrators (square)
    ├── tools.py            # cellular basis fields, L²-ball projection, norms
    ├── tools_polar.py      # Doswell basis fields, polar utilities
    ├── plot.py             # cellular plotting (interface, length, mix-norm, controls)
    ├── plot_polar.py       # Doswell plotting (polar visualizations)
    ├── colormap.py         # Parula-like colormap
    └── util.py             # logging and timestamped result-folder creation
```

## Citation

If you use this code in your research, please cite

```bibtex
@article{li2026hamiltonian,
  title   = {Hamiltonian Interface Dynamics for Reduced-Order Optimization of Incompressible Mixing},
  author  = {Li, Ziqian and Zuazua, Enrique},
  year    = {2026},
}
```

## License

Released for academic use accompanying the manuscript above.
