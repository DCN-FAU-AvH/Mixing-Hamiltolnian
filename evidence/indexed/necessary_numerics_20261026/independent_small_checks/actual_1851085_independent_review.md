# Actual C1 DD full-134 independent audit: job 1851085

**Original directional criterion: NOT PASSED.** Combined source/array/arithmetic/solve-quality audit: PASS; completed tests: True.

Historical control identities: 134/134. Evaluations inspected: 134/134. Possible three-scale windows retained: 54/54. Checks recorded: 6071.

The assessment was rebuilt from the returned arrays. No trajectory was recomputed, no optimization was run, and no scientific criterion was changed. All original h values and both signed remainders were retained.

| Point | Direction | Solve quality | Tangent | Quadratic windows | Windows with centered support | Verdict |
|---|---:|---|---|---|---|---|
| initial | 0 | True | True | [1e-09,1e-10,1e-11] | [1e-09,1e-10,1e-11] | PASS |
| initial | 1 | True | True | none | none | FAIL |
| initial | 2 | True | True | none | none | FAIL |
| final | 0 | True | True | [1e-09,1e-10,1e-11]; [1e-10,1e-11,1e-12] | [1e-09,1e-10,1e-11]; [1e-10,1e-11,1e-12] | PASS |
| final | 1 | True | True | [1e-08,1e-09,1e-10]; [1e-09,1e-10,1e-11] | [1e-08,1e-09,1e-10]; [1e-09,1e-10,1e-11] | PASS |
| final | 2 | True | True | [1e-08,1e-09,1e-10]; [1e-09,1e-10,1e-11] | [1e-08,1e-09,1e-10]; [1e-09,1e-10,1e-11] | PASS |

Failure reasons under the original scientific conditions:

- initial, direction 1: no three-consecutive-h window has both signed remainders above their original arithmetic floors with both adjacent orders in [1.8,2.2].
- initial, direction 2: no three-consecutive-h window has both signed remainders above their original arithmetic floors with both adjacent orders in [1.8,2.2].

Source/array/arithmetic/solve-quality errors:

None recorded.

Full-endpoint objective reconstructions: 134. Maximum absolute error: 6.3921090642793388e-14. Maximum error divided by its reconstruction-only floor: 0.015802130442270797.

initial: old J=-24.2155319347053; new J=-24.215531938173964; old J bit reproduction=False; old gradient bit reproduction=False; maximum coordinate-gradient change=0.10653349640779197.
Tangent absolute gaps: [5.5762939155101776e-08, 2.9336661100387573e-08, 8.614733815193176e-09]; original scientific tolerances: [0.010350060663986187, 0.03298980736062908, 0.010992783130014975].

final: old J=-285.20899981027787; new J=-285.20899980845121; old J bit reproduction=False; old gradient bit reproduction=False; maximum coordinate-gradient change=0.0029988155790476867.
Tangent absolute gaps: [1.234002411365509e-08, 8.403731044381857e-10, 3.3651303965598345e-10]; original scientific tolerances: [0.002745236177800034, 0.00016584602657129148, 0.00011571157455343997].

The old C1 failure remains in the retained 1848962 evidence. These new fixed-discretization checks do not establish stationarity, continuous convergence, or full-coordinate gradient accuracy. A failed scientific window is reported as such; it is not attributed to metadata or to a particular numerical mechanism without additional evidence.

The complete 66-pair table is `actual_1851085_all_pairs.tsv`; all 54 windows and all source/artifact checks are retained in `actual_1851085_independent.json`.

External checker SHA-256: `d881a5e3b17ea1f542db758717b1e4339bb43d079ba3ba572aca9c9ed7039cdd`. Arithmetic helper SHA-256: `12aa9fd942ae39d9a8f07559a85bba7edf103806b6f822fff2439674f492b36f`.
