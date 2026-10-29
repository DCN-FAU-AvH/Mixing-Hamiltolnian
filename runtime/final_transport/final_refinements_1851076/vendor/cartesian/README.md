# Fixed IF Cartesian interval-control correction — preparation only

The source audit found different time conventions: the frozen IF marker advances on interval `n` using `u[n]`, while the Cartesian scalar evaluator previously used `0.5*(u[n]+u[min(n+1,999)])`. This candidate applies the original row `u[n]` throughout that interval, including every CFL/CN microstep. It does not change or regenerate controls.

`interval_transport.py` subclasses the byte-identical reviewed evaluator in `reference/`. The `advance` method differs in exactly one expression, shown in `advance_dispatch.diff` and verified by AST inversion. The other override changes diagnostic indices to `[n,n]`. The original velocity basis, face projection, CN equation and fallback, tolerances, norm and 1001-frame output loop remain unchanged. The CFL formula remains `max(1,ceil(vmax*dt/h/0.9))`; its count can change because it now uses the actually applied interval velocity. This is a consequence of the corrected coefficient, not a new parameter.

Only C1, C2, historical N2 and N4 are accepted. All runs are fixed at 500×500 cells, 1000 original macro intervals, T=1 and time_factor=1, with six saved FV/norm fields and the complete unfiltered 1001-sample fit. SobC and optimization are outside this entry. N4 retains the original genuine four-mode State. The reference package contains Sob source/input provenance but the new entry cannot select Sob.

`baselines/` contains the four already verified strict500 curves from returned suite 1848681, with the unchanged raw control arrays. C1/C2 were qualified reuse of their earlier strict500 evaluations; N2/N4 were completed strict500 solves in 1848681. `old_baseline_audit.json` binds these full curves and summary hashes. These are explicitly old-convention comparisons, not accuracy targets; no equality or favorable-rate gate is imposed. `SOURCE_ORIGINS.json` records the exact immutable source paths and hashes, including historical N2/N4 marker sources. Source pins bind the new wrapper and all copied data.

The no-GPU software checks execute the actual State/StateN4 control-mapping methods for all 1000 rows of each raw control, verify the pinned marker interval dispatch and N4 inheritance, invert the one-line AST delta, and exercise the actual advance body with tiny mock operators at first/interior/final intervals with one and multiple CFL substeps. Mocks test routing and scheduling only: they do not establish PDE accuracy or successful production solves. The full frame/norm loop is AST-identical to the reviewed runner. A mocked suite checks that one child failure does not skip later cases and that results are outside the immutable source.

Selfcheck (no torch/scipy/GPU required):

```sh
python3 candidate/selfcheck_dispatch.py
```

After root source review and execution authorization, stage layout must be `stage/candidate/` and sibling `stage/results/`. The minimal sequential launcher accepts no grid, solver, time-factor or fitting knobs:

```sh
python3 stage/candidate/run_suite.py --expected-job "$SLURM_JOB_ID" --out stage/results
```

The suite bounds each case’s soft scientific allowance at 20000 seconds. Up to 30 seconds of SIGTERM/save grace and one second of final bookkeeping are reserved inside the global budget of at most 80000 seconds; the recorded per-case wall time may include that grace. If grace expires the child is killed, with no retry; all four statuses, including never-run cases, are persisted. These are runtime guards, not numerical parameters. Each child demands the expected Slurm identity and CUDA A100; there is no local heavy fallback. Based on prior N2/N4 strict500 timings (~231/~375 seconds), the four-case workload is roughly 15–25 minutes on A100, subject to load and the corrected CFL counts. No execution or submission was performed to prepare this candidate.

Independent returned-data check, using the exact frozen candidate that ran:

```sh
python3 stage/candidate/check_interval_control.py stage/results/C1 --expected-job JOB_ID --expected-case C1 --out external_checks/C1.json
```

Repeat for the other three cases. The checker rejects job/case mismatches, missing/partial/failing solves and changed sources/controls; checks every recorded true residual and CN subdivision, all six saved field stencils, all 1001 curve samples and the unfiltered full fit. It recomputes the old-convention comparison without treating it as acceptance truth. Check reports must be outside both source and returned evidence and cannot overwrite a file. A completed producer run is not an independently checked return. Preserve failed/partial results; never fit partial curves or relax gates.

Before staging, exclude only `__pycache__` directories/`.pyc` caches. Do not rebuild source pins after results are known. The submitted gradient stage 1848962, manuscript and response letter are untouched.
