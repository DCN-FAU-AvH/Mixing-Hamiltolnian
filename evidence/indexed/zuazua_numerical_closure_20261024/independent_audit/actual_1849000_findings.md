# Independent actual-return review: Cartesian1849000

All four cases completed on A100 in a 993.514 s suite (terminal Slurm receipt: COMPLETED, exit0:0, elapsed16:39). The returned inventory has141 files and matches all77 frozen source/input files. The independent array audit passes90 checks. The unchanged frozen checker reports FAIL for all four cases solely because its old-curve comparison dictionary requires exact floating-point equality; those original reports remain intact.

|Case|Old-average full rate|Corrected-interval full rate|Rate change|Old final norm|Corrected final norm|Largest pointwise relative norm change|
|---|---:|---:|---:|---:|---:|---:|
|C1|2.417876126749|2.421572421036|+0.152874%|0.053473744144|0.053246733807|0.876951%|
|C2|1.843627893189|1.840539465385|-0.167519%|0.047893384543|0.048124482371|0.482526%|
|N2|2.410885118363|2.404059142082|-0.283132%|0.016468025925|0.016484740168|0.995312%|
|N4|2.775758579148|2.781486163207|+0.206343%|0.010320134655|0.010437275818|3.135961%|

Both rates use all1001 original time samples on[0,1], with no discarded values. The four raw controls, 500² grid, T=1, 1000 intervals, initial scalar, norm and solver gates remain unchanged. No new Sobolev computation or optimization occurred.

The exact-equality discrepancy is isolated. In local Python3.10/NumPy1.26.4, the stored old rates differ from the same saved-array centered-OLS recomputation by1,3,2,0 ULP respectively. The stored corrected rates differ by1,1,0,2 ULP. Consequently each `rate_difference` differs by exactly 8.881784197001252e−16 in magnitude. Those small differences themselves are1024 or2048 ULP because subtraction makes their scale much smaller than either rate. Every norm-comparison field is exactly equal. The unchanged frozen helper reproduces precisely these discrepancies; no checker source, threshold or frozen failure status was changed. This diagnoses the reporting equality failure separately from the numerical residual/fit checks.

All4000 original interval coefficients map directly to the corresponding raw row. Independent NumPy reconstruction of the original nodal basis, four-node cell averaging, speed maximum and CFL formula exactly reproduces every logged integer substep count. The smallest distance to a CFL integer boundary exceeds2.65e−4, so this check is not balanced on rounding at a ceiling. Counts change because the applied coefficient changes:

- C1: old-convention reconstructed 4758 → corrected/logged 4760 CN substeps; 6 of1000 intervals change count.
- C2: old-convention reconstructed 3573 → corrected/logged 3572 CN substeps; 1 of1000 intervals change count.
- N2: old-convention reconstructed 5810 → corrected/logged 5813 CN substeps; 9 of1000 intervals change count.
- N4: old-convention reconstructed 8487 → corrected/logged 8504 CN substeps; 97 of1000 intervals change count.

Every runtime projection/CN/norm residual satisfies the unchanged1e−12/1e−12/1e−8 gate, with no failed or missing logs. Each of24 saved frame equations was independently reconstructed with the original Neumann stencil and gradient norm. Full CFL arrays are retained in `actual_1849000_cfl_arrays.npz`; detailed checks and numbers are in `actual_1849000_audit.json`.

These results establish the recorded fixed-grid computation and the small full-window rate impact of the interval-control correction. They do not establish continuum convergence, independent offline validation of every unsaved history equation, or corrected marker spatial resolution. Manuscript, reply, figures and§5.5 remain untouched.
