# Final transport supplement: frozen controls and original gates

This candidate contains 12 missing final-operator refinement trajectories and four exact original IF initial-control coarse trajectories. It never invokes an optimizer, adjoint, gradient, or a trajectory restart. It changes neither controls, physical coefficients, initial scalar, final time, norm definition, tolerances nor iteration caps.

| Family | New returned-control runs | New initial runs | Reuse |
|---|---:|---:|---|
| Polar, compatible shared-vertex flux and FastPolarNorm | IF D1/D2 and Sob D1/D2, each 500² with two CN half-steps per original interval and 1000² with original step | IF initial D1/D2 at500² | All four500² returned controls from1848984 |
| Cartesian, original interval control and DCT norm | IF C1/C2, each500² with each original CFL step halved and1000² with original CFL policy | IF initial C1/C2 at500² | IF coarse1849000; SobC1/C2 coarse and both requested refinements1848681 |

The Sob Cartesian reuse intentionally retains the old expression `0.5*(v(u[n])+v(u[min(n+1,999)]))`, including its arithmetic order. This is its actual physical interval control. No averaged array is substituted into a different velocity expression. `REUSE_QUALIFICATION.json` ties the old original runtime, transport and norm files to the copied numerical source, and checks all six saved Sob curves. It is not evidence that the IF adjacent-average convention was correct.

Initial NPZ files are exact copies from1848962, bound again to `INITIAL_CONTROL_BINDINGS_1848962.json`. The original GPU-saved sin/cos arrays are not regenerated. Initial-control scalar transport to the original final time is a separate comparison from the common scalar at time zero. Saved old objective values are not reinterpreted as corrected transport objectives.

`TRANSFORMS.json` reverses the two changed driver files exactly to their old bytes. The numerical Cartesian advance/norm and polar advance/norm/compatible flux files remain unchanged. Polar factor2 observation fixes use the actual half-step factor in constant-state residuals, mass bounds, recorded RHS and times; five saved macro transitions now retain both substeps as ten distinct equation files. No temporal substep overwrites another.

Original gates: polar CN true relative residual1e-10/cap300, polar norm shift1e-8 and weighted residual1e-8; Cartesian projection and CN1e-12, norm1e-8, original GMRES/fallback caps. A failed solve is retained and that case stops. Independent later cases continue. No cap increase, tolerance relaxation, retry, partial-window fit or silent successful label.

Run only on an allocated A100 from a stage with this directory copied as `candidate`:

```
python candidate/run_final_transport.py --family all --out results/final_transport --budget 80000
```

A `polar` or `cartesian` family may instead be dispatched separately; select each exactly once. The launcher enforces an80000-second global software budget,20000-second maximum child allocation (19940-second solver soft limit), and save/termination reserves; scheduler hard limit is24h. It does not submit or transfer anything. Known-solution polar200-step guard and its independent saved-field checker run before polar production. If that guard fails, polar cases are skipped and Cartesian cases may still run. All results are outside the immutable candidate.

Return audit, with report outside both source and actual run:

```
python candidate/verify_return.py --candidate candidate --run results/final_transport --job JOB_ID --out checks/final_transport.json
```

This checks exact source/input hashes, inventories, original residual gates, complete macro curves, polar saved5/10 CN equations, substep linking and Cartesian saved norm equations. `PASS_ORIGINAL_DISCRETE_GUARDS` is deliberately not a grid-convergence, continuous-accuracy or gradient-pass claim. Differences against a coarse curve remain sensitivity observations, not exact-error estimates.
