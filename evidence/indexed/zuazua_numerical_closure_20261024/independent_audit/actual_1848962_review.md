# Independent actual-return review: gradient job 1848962

**The job completed, but the complete four-case gradient-evidence target did not pass.** D1, D2 and C2 have qualified Taylor windows in all three fixed directions at both initial and final controls. C1 has a qualified window only for the smooth direction at the final control. Its initial control and its two final random directions retain evidence gaps under the unchanged, preregistered criteria.

The saved Slurm accounting receipt reports `COMPLETED`, exit `0:0`, on A100 node tg093, with elapsed time `00:35:28` (2026-10-24 20:39:28–21:14:56 CEST). The suite's measured execution time is 2,124.596 seconds. Its four child cases completed in the prescribed order D1, D2, C1, C2 without retry. The collection receipt confirms all 900 files and no inventory issues. Completion is distinct from directional validation.

## Independent evidence checked

The new saved-array script `actual_1848962_recalculate.py` imports neither the frozen checker nor the experiment code. Its report is `actual_1848962_recalculation.json`; detailed C1 arithmetic is in `actual_1848962_C1_detail.json`.

- All 106 frozen source/input files, plus the manifest itself, match the returned copies. The manifest remains `a325402c2be3fac0540ad92dcdb9cf9145f5074bf7b9a11520b8953853817fe4`. Expected job/case, native production job, imported module hashes, before/after wrapper hashes, settings, A100 precision and child-summary hashes agree.
- All 552 NPZ artifacts were checked, including their exact array inventories, shapes, dtypes and value hashes. Each of the eight base controls, objectives and coordinate gradients reproduces its saved production values bitwise. The fixed direction arrays have unit time-L2 norm and rank-three Gram matrices. Every one of the 528 signed perturbations is exactly the prescribed unprojected `u ± h*d`.
- All **536** base-plus-signed evaluations pass the original recorded solve-quality requirements. No failed, skipped or resource-limited perturbation is hidden. The largest forward-residual/allowed-limit ratio is 0.9996344; the largest recorded domain excess is `3.553e-15`, below `1e-12`; at most four Newton checks are used. The smallest observed last-Newton determinant magnitude is 0.9991544 and the largest corresponding infinity condition number is 1.060941.
- All eight common tangent/adjoint gates pass. Beyond checking the saved tangent diagnostics, this review independently contracted saved endpoint tangents using the edge formula `-sum_j (delta_x_j / regularized_segment_length_j) dot delta_z_j`, then added the frozen Q-penalty derivative. This avoids calling the production terminal-gradient function. It agrees with the recorded contraction within reduction arithmetic: the largest absolute difference is `6.52e-9`, for a C1 initial slope of order `1e6`. The independently reconstructed endpoint objective differs by at most `7.11e-15`.
- All 264 signed-pair objective differences and all **216** original three-scale windows were reconstructed. The resulting windows agree exactly with the root's unchanged frozen checks and preregistered interpretation reports. No scale was selected, inserted, discarded, or bridged.

The time-L2 gradient conversion matches multiplication of the coordinate gradient by the exact reciprocal `1000` bitwise. Direct CPU division by `.001` can differ by one rounding unit; this is recorded separately and is not a failed production derivative criterion.

## Completed versus supported

Directions 0, 1 and 2 are the fixed smooth direction and the two fixed seeded Gaussian directions. Counts below enumerate every qualifying original window, including overlapping windows.

| Case / point | Qualified windows by direction (0, 1, 2) | All three directions supported |
|---|---:|---|
| D1 initial | 2, 1, 2 | Yes |
| D1 final | 3, 3, 3 | Yes |
| D2 initial | 4, 2, 2 | Yes |
| D2 final | 3, 2, 2 | Yes |
| C1 initial | 0, 0, 0 | No |
| C1 final | 1, 0, 0 | No |
| C2 initial | 3, 2, 2 | Yes |
| C2 final | 2, 2, 2 | Yes |

Thus 19 of 24 point/direction combinations, and six of eight complete three-direction points, have the prescribed evidence. All eight points nevertheless completed their entire diagnostic sweep and passed their common base/tangent and all-scale solve-quality gates. The C1 failures arise from the Taylor-window requirements, not an incomplete run or a failed residual guard. The stricter frozen checker and the preregistered window interpretation give the same case-level outcome here.

## The precise C1 gaps

The rule requires two consecutive signed-order intervals in `[1.8,2.2]`, using three original scales, plus centered scaled error at most `1e-4` at one of those same scales. A single accurate centered difference or one quadratic interval is insufficient.

| C1 point / direction | Both-sign quadratic adjacent intervals | Centered-threshold passing scales | Outcome |
|---|---|---|---|
| Initial / 0 | `1e-9 → 1e-10` only | `1e-10` | No three-scale window |
| Initial / 1 | None | `1e-10` | No three-scale window |
| Initial / 2 | None | None | Both conditions unestablished |
| Final / 0 | `1e-9 → 1e-10 → 1e-11` | `1e-10`, `1e-11` | Qualified window |
| Final / 1 | `1e-8 → 1e-9` only | `1e-9`, `1e-10` | No three-scale window |
| Final / 2 | `1e-8 → 1e-9 → 1e-10` | None | Quadratic orders alone insufficient |

For final direction 1, the first signed orders are approximately 1.994 and 1.996, but the next are only 1.676 and 1.675. For final direction 2, the two pairs of orders are approximately `(2.015, 1.980)` and `(1.906, 1.919)`, but the centered scaled errors on those three scales are approximately `5.39e-2`, `3.79e-4`, and `2.81e-4`. Every one exceeds the fixed `1e-4` threshold.

**These C1 failures cannot be assigned to the declared objective-cancellation floor.** Every signed C1 remainder on every tested scale is above that floor; the smallest ratio is about 147. At the final direction-2 candidate window, the remainder divided by `h^2` is of order `1.4e12`–`1.8e12`. This documents strong observed directional curvature while preserving the failed centered-difference requirement. Other C1 directions lose the required order as h decreases even though their remainders also remain above the declared floor.

The saved tangents also document large accumulated sensitivity: maximum absolute components reach about `1.42e7` at the initial C1 endpoint and `5.77e7` along the final C1 tangent trajectories. Modest local midpoint-matrix condition numbers therefore do not establish small overall trajectory or objective error. These observations do not prove that propagation of roundoff, nonlinear branch selection, or any other particular mechanism causes the failed windows. No such cause is assumed, and the failed C1 evidence is not relabeled a pass.

## Scope and stopping point

The defensible conclusion is that the prescribed finite-direction evidence is established for D1, D2 and C2 at the two frozen controls, and for the final smooth C1 direction only. It is **not established for the complete C1 gradient diagnostic**. This does not by itself prove that C1's derivative is mathematically incorrect, but it prevents a claim that all four cases have passed the requested validation.

Recorded forward/adjoint/tangent diagnostics were checked in full against the frozen guards. This is not a fresh recomputation of every underlying trajectory equation, since the full trajectories are not returned. The endpoint objective and edge tangent contraction are independent saved-field arithmetic checks; no forward trajectory or tangent equation was solved again. None of these checks proves a full-coordinate gradient, branch uniqueness, continuous accuracy, stationarity or PDE resolution.

Only new `actual_1848962*` audit files were created. No remote action, new perturbation, scientific test run, parameter change, optimization, manuscript/reply/figure change or section 5.5 change was performed.
