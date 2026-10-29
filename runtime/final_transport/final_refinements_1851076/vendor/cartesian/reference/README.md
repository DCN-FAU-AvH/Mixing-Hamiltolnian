# Frozen-control Cartesian refinement candidate

Status: prepared and CPU-qualified only. No GPU job has been launched by this candidate author. Production entry requires an A100 and writes into a new directory. There is no optimizer, adjoint, control replacement, tuning, tolerance override, filtered fit, or full theta-history allocation.

## Frozen cases and protocol

- C1/C2: current interface jobs 1848629/1848630, byte-identical control arrays to strict evaluation jobs 1848638/1848639.
- SobC1/SobC2: retained old Sobolev controls extracted and strictly evaluated in jobs 1848613/1848614.
- N2/N4: original historical pair 1836559/1837158. N2 is not the new C1.
- All controls have exactly 1000 original intervals and all curves have exactly 1001 original macro times on [0,1].
- Grid levels 500/750/1000 at unchanged original macro time map and CFL rule. Separate grid500 time-factor2 splits every original CN substep into two. Each half uses the same original projected velocity. State.times/control arrays are never repeated or resampled.
- Initial theta is resampled from the original analytic tanh expression with the original four-node cell-center arithmetic on every grid.
- Original face construction, Neumann equation, fluxes, central/interior and one-sided/boundary gradient norm, and original GMRES/fallback arithmetic remain unchanged. DCT is the already qualified strict evaluator's Poisson algorithm; no polar operator is used.
- Projection/CN relative true residual <=1e-12; norm <=1e-8. The unmasked original CN equation is guarded. Both absolute and relative residuals and all solve counts are retained.

## Qualification and historical limits

Current C/Sob strict500 baselines are reused after exact source/control binding, inverse transformation of the adapted advance body to the original checked advance, and the passing independent CPU algebra/paired fixtures. At factor1 the inserted loop executes once and dt/1 preserves the original float. The paired two-mode trajectory is bitwise equal to the original checked evaluator on the small nonconstant fixture. Production observation arithmetic preserves the original strict evaluator and the independently checked DCT/gradient norm.

Historical source freezes confirm that N2/N4 common Cartesian runtime is byte-identical to the current frozen original runtime. N4 imports the pinned genuine StateN4 class and its original four-mode/time-index mapping. Old historical projection used CG tol1e-12/cap500 and norm CG tol1e-6. No old finite-volume theta arrays are available locally. Characteristic display frames are not FV theta evidence. Historical norm curves cannot certify a new strict baseline. Run a separate strict500 baseline for N2 and N4, retaining the old curve and the entire difference. The new strict baseline validates the equation residual and independently reconstructed snapshot norm, not retrospective accuracy of the historical CG solve.

If an optional current strict500 replay is requested, its all-time norm must agree within atol1e-11+rtol1e-8 and full-window rate within1e-7 (time atol1e-15). These are predeclared arithmetic compatibility limits, not grid-convergence tolerances; mismatch fails. Historical differences are reported without turning the historical CG curve into an acceptance target. Neither small grid differences nor passing residuals prove convergence or PDE accuracy.

## Commands after independent review/staging

Use the cluster Python with NumPy, SciPy and PyTorch. The candidate directory is self-contained. Write results outside it.

```sh
python run_refinement.py --case C1 --mode reuse-baseline --out ../results/C1_base500
python check_refinement.py ../results/C1_base500
python run_refinement.py --case C1 --grid 750 --baseline ../results/C1_base500 --out ../results/C1_grid750
python run_refinement.py --case C1 --grid 1000 --baseline ../results/C1_base500 --out ../results/C1_grid1000
python run_refinement.py --case C1 --grid 500 --time-factor 2 --baseline ../results/C1_base500 --out ../results/C1_dt_half
python check_refinement.py ../results/C1_grid750
```

Repeat the identical variants for C2, SobC1 and SobC2. For N2 and N4 replace the first reuse command with a real strict baseline run, e.g. `python run_refinement.py --case N4 --grid 500 --out ../results/N4_base500`; only its successfully checked output can authorize its refinements. Do not omit cases according to favorable or unfavorable results. The runner checks a source-identical qualified baseline before every refinement. Root owns review, staging and submission.

The independent result checker validates output hashes, source/control binding, full curve and independent full-window OLS, every diagnostic row, every original macro/substep index and half-step duration, GMRES counts, six snapshots, the Neumann stencil, original gradient norm, original analytic initial theta and absence of failures. An incomplete or failed result has no rate.

`test_refinement.py --out /some/new/report.json` runs only small CPU grids (maximum32²). Do not overwrite the frozen CPU_QUALIFICATION.json after staging. SOURCE_PINS.json freezes all source, provenance and input files. Changing source requires a new reviewed freeze and fresh fixtures; a stale CPU report is rejected.

## Output and resource guards

Each new production variant saves curve.npz, original historical_reference_curve.npz, bound_control.npz, six frame files containing theta/eta/meanfree_rhs/dimensionless_rhs/original_stencil, per-projection/CN/norm JSONL, counters, absolute/relative residuals, timings, GPU/software identity and source/control hashes. Mass, energy, range, and drift are on the full original macro time grid. A signal, wall budget, nonfinite value, residual failure, incomplete curve or source mismatch produces FAILED_OR_INCOMPLETE with retained partial evidence and no valid fit.

Only one evolving theta is retained. A conservative 200-grid FP64 working set plus512MiB must fit below70% of current free GPU memory; output disk requires2x estimated storage. The production default budget is80000s. No local CPU fallback or automatic retry with weaker tolerances exists. Reused baseline records refer to the existing six FV snapshots at their frozen original source directory; they do not claim new theta output.

## Complete suite launcher (added after numerical review)

Inside one Slurm A100 allocation: `python run_suite.py --out ../cartesian_results --budget-seconds 80000`.
`--plan-only` writes the full24-row plan without GPU use. The plan includes4 cheap current strict baseline reuse operations,2 historical strict500 solves, and18 refinements. Every child receives the remaining total budget, capped at80000s, and the exact suite Slurm job ID. The launcher and each production evaluator reject non-Slurm/non-A100 execution. All outputs are outside this frozen candidate.

Each baseline must finish and pass the independent artifact checker before its three refinements can start. Failure is retained, dependent runs are explicitly marked skipped, and independent cases continue. Every run/check command, exit code, actual wall time, UTC timestamps, job/source identity and result hashes is recorded. No retry or implicit resume is supported. An outer process timeout sends TERM, allows10s to preserve partial evidence, and then terminates a stuck child. This cleanup grace is recorded in actual wall time; it may extend beyond the nominal remaining budget.

The result checker reopens each refinement's baseline through its stored relative path, checks exact summary/curve hashes and case/control/source identity, and independently checks that baseline. Retrieve the intact suite result tree to preserve relative paths.

Numerical CPU_QUALIFICATION.json is retained from the reviewed original numerical candidate. Its unchanged numerical modules are checked against those original hashes. Changes to run_refinement.py/check_refinement.py are restricted to scheduling, Slurm/source/provenance binding and baseline reopening and are covered separately by SCHEDULER_QUALIFICATION.json; stale orchestration source hashes fail before a run. The added run_suite.py is mock-tested without new numerical sweeps.
