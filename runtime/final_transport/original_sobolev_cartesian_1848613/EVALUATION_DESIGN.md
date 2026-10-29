# C1/C2 strict evaluation contract

This is a new evaluation implementation. It retains the original discrete
functional and transport equations and explicitly repairs two Poisson solution
implementations. It does not certify equivalence to old uncertified trajectories.
No manuscript or old result was modified. Original files are copied byte for byte
under `original_runtime/`, with source paths and SHA256 in its manifest.

## Fixed quantities and acceptance

Both cases use the original square domain, 500 by 500 cell grid, h=1/500,
T=1, 1000 time intervals and 1001 samples. Initial scalar is
tanh((Yc-0.5)/0.01), using the original four-node cell average Yc. C1 and C2
differ through their selected controls; their original initial controls are
(1,1) and (cos(pi*t/2),sin(pi*t/2)), respectively. Evaluating a selected
checkpoint must never replace it with an initial control.

The optimizer's original objective, Q=1e-5 I, length regularization, 100000
markers and coefficient L2 radius 10 belong to the separately frozen optimizer;
this driver does not optimize or alter them. For each case the carried-forward
user target is rate_IF >= 0.5 * rate_Sob for its corresponding freshly certified
reference. No numerical C1/C2 target is inferred from rounded manuscript values.
The reference control budget is measured from the extracted original control,
reported beside IF's radius 10, and never silently rescaled.

The sole primary rate is negative OLS slope of log(norm(t)) over every sample
in [0,1], with no transient removal, clipping, smoothing or alternate fit window.
All 1000 macrosteps, every actual CFL substep, all 1000 face projections and all
1001 norms must pass before a rate is certified. A partial or failed run has
`rate_full_window: null` and retains diagnostics and available curve data.

## Cartesian norm, not the polar norm

The original `MixNorm` first forms f=theta-mean(theta), then solves
L0 eta=h² f, where L0 is the dimensionless five-point Laplacian with replicate
ghost values at all walls. It removes mean(eta). There is **no epsilon shift**.
Its scalar output is sqrt(h² sum(Dx eta²+Dy eta²)), with central differences
inside and one-sided differences at each boundary. Replacing this with a
potential energy inner product would change the actual discrete functional.

For a one-dimensional Neumann matrix, the orthogonal modes
cos(pi*k*(i+1/2)/N), k=0,...,N-1, have eigenvalues
-4 sin²(pi*k/(2N)). Tensor products give the sum of two such eigenvalues.
`FastCartesianNorm` uses the orthonormal DCT-II and its inverse, divides by
these **discrete** eigenvalues, and sets only the constant coefficient to zero.
The returned gauge is mean zero. Neither continuum k² nor a polar operator
appears. The original gradient stencil is then evaluated separately in NumPy
and Torch. The production report uses the original Torch gradient result.

The RHS's first mean subtraction is performed by original Torch arithmetic.
No second projection of the RHS hides the residual compatibility defect.
The DCT enforces the constant-potential gauge; any remaining RHS mean is
included in the true residual. Both absolute and relative residuals are logged.
Uniform area weights h² make the weighted and unweighted relative residuals
identical. Norm qualification is 1e-8, stricter than the old CG's 1e-6. The
original finite-difference matrix, not DCT coefficients, determines this gate.

## Transport and explicit projection repair

The frozen source's nodal basis, node-to-cell average, consecutive control-index
midpoint average (including the final clamped index), cell-to-face average,
wall-normal zeros, face fluxes, cfl=0.9 subdivision and CN equations are retained.
Projected bases are not cached and combined; the actual per-step combined
velocity is projected. CN still calls the original GMRES/fallback implementation
with tol=1e-12, max_iter=2000, restart=40. An independent, unmasked original
flux expression checks both CN sides at every substep with tol=1e-12. It does
not infer convergence from finite output or an internal recursive residual.

The old projection CG (tol=1e-12, max_iter=500) has an actual small-grid failure:
at N=8 a C2-like combined field produces a near-zero rhs of norm 1.62e-14,
but the CG potential has true residual about 4.10e6. C1's old relative criterion
also fails, though its absolute residual is only 1.17e-18. These failures are
preserved in `CPU_QUALIFICATION_ORIGINAL_CG_FAILURE.json`; they are not marked
as passes. The original added 1e-30 denominator is present in the copied source.

Following the explicit parent authorization, the new evaluator **uniformly**
uses DCT for the same projection equation Delta_h p=div-mean(div), followed by
the original mean-zero gauge and face-gradient subtraction. It is not an
unannounced conditional fallback. It preserves the original RHS mean removal
and checks the original `laplace_neumann` true residual at 1e-12. This solver
repair can change old computed theta; it does not change the discrete transport
equation, grid, control, projection operator or norm definition. IF and Sob
must both be evaluated through this same new implementation.

## Source and control binding

The runtime verifies the exact five original source files and all imported
`shared_cartesian` paths; it rejects a conflicting already imported package.
It records candidate source hashes at entry and compares them again at successful
completion. New optimizer controls are explicit float64 (1000,2) arrays loaded
from a named archive member or .npy, with file and array SHA256 recorded.

The C Sobolev controls were not previously retrieved locally. Their old returned
summaries and archive extraction receipts are copied into `reference_metadata/`.
`--archived-sobolev C1` / `C2` reads only u1.npy and u2.npy from the fixed known
shared archive, verifies ZIP CRC, records each member payload SHA, and streams
the complete archive SHA. It records size/mtime/inode and rejects a changed
file during extraction. Float32 source controls, if encountered, are converted
exactly to the float64 already used by original State, with dtype declared.
No theta or adjoint member is unpacked. `bound_control.npz` preserves the actual
selected control. Missing archives or members are explicit failures.

## Minimal qualification and paper outputs

`CPU_QUALIFICATION.json` contains small grids no larger than 32²: independent
sparse Neumann matrices and gauge solves; low/high discrete cosine modes;
zero, constant, mean-offset and random inputs; original Torch residual and
gradient evaluation; original CG on numerically well-behaved RHS; and short
C1/C2 transports compared with independently assembled dense CN solves.
Invalid inputs are rejected. This is not a production 500²/A100 certificate.
`DRIVER_IO_QUALIFICATION.json` covers exact control extraction and wrong-hash
rejection using a small synthetic archive, with no numerical model run.

Before paper use, each actual A100 full run must satisfy all guards and its
returned source/control binding must be independently checked. Recompute OLS
from the full returned curve; retain any failed or incomplete job. Comparison
to old curves is informative, not a reason to relax any gate. Old approximate
CG norms (sometimes saved as float32) need not equal the accurate same-functional
values bitwise. Fresh reference reevaluation is labeled as such.

The driver saves the full time/norm/mass/energy/min/max curve, every projection
and CN/norm diagnostic, and theta/eta snapshots at t=0,.2,.4,.6,.8,1. Optional
full theta storage includes an explicit verified-frame count if interrupted.
These are Eulerian finite-volume scalar fields. The manuscript's separate
200000-marker redistribution, backward-characteristic display scalar and
display polyline length require their own display process and are not claimed
to be produced by this evaluator. Optimizer timing is separate; forward time,
norm/output time, extraction time and total evaluation wall time are reported.

## Example production commands (parent submits; this agent submits nothing)

    python run_cartesian_rate.py --case C1 --archived-sobolev C1 --out outputs/sobolev_C1 --budget-seconds 80000
    python run_cartesian_rate.py --case C2 --control-path latest.npz --control-key control --control-sha256 EXPECTED_SHA --out outputs/interface_C2 --budget-seconds 80000

Production requires an A100 and has no grid/time/window override. The default
80000-second evaluation budget fits inside the requested 24-hour allocation.
