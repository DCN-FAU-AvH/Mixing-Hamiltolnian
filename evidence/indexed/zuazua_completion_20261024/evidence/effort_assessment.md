# Source-bound work and realized effort

Status: **offline extraction complete; independent refinement and public synchronization remain separate.** `effort_extract.py` reproduces `effort_results.json` using only saved controls, summaries, histories and small quadratures. Its 61 checks pass. No state, transport, adjoint or optimization solve was run. The report contains SHA-256 values for every input and the control arrays. Numerical checks are computational evidence, not continuum certification.

## Actual optimizer work

The following counts belong to the optimizer invocation, excluding setup/JIT and separate scalar/display evaluations. The cache counters are checked against the complete line-search history. Each accepted value trajectory is reused by its adjoint; consequently an accepted step does not require another forward sweep.

| Case | Selected job | Accepted updates | Forward sweeps | Adjoint sweeps | Evaluated trials | All trial proposals | Final normalized projected residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 1848629 | 100 | 220 | 101 | 219 | 219 | 7.086586386035424 |
| C2 | 1848630 | 100 | 227 | 101 | 226 | 226 | 10.045960518073008 |
| D1 | 1848605 | 100 | 222 | 101 | 221 | 221 | 1.2233796553931955 |
| D2 | 1848606 | 100 | 113 | 101 | 112 | 114 | 0.1927566215241747 |

All four terminate as `UPDATE_LIMIT_UNCONVERGED`, at the prescribed 100 accepted updates, above the residual tolerance `1e-6`. D2 includes two trial proposals rejected for a non-descent projected displacement before an objective evaluation. Its 112 evaluated trials consist of 100 accepted and 12 rejected values. The initial objective/gradient evaluation adds one forward and one adjoint sweep.

The reported residual is reconstructed independently from the saved coordinate gradient:

\[
r=\frac{\|u-\Pi_{R_u}(u-g)\|_{L^2}}{\max\{1,\|u\|_{L^2}\}},\qquad g=\nabla_{\mathrm{coord}}J/\Delta t.
\]

The normalization is part of the actual optimizer source (`interface_optimizer.py:80–81`), and must remain explicit when these numerical residuals are reported.

For retained Sobolev jobs C1=1836358, C2=1836359, D1=1836362, D2=1836364, complete forward/adjoint counters are absent. They remain `null`, as do unavailable projected residuals. The cellular source summaries record final loop indices 5 and 2; these are not relabeled as certified accepted-update counts. Their logs contain 11 and 24 `J_try` lines, but those are not complete sweep accounting. The original C1 stopping rule is objective change. C2 stops after an unchanged-control fallback, with zero objective change; this is not stationarity. D1/D2 retain `LINE_SEARCH_FAILED` after 12/22 accepted updates. Fresh fixed-control norm evaluation does not certify corrected Sobolev optimization or erase the old failures.

## Realized effort

Define the coefficient effort, stream-function effort and velocity effort by

\[
E_u=\Delta t\sum_n |u_n|^2,\qquad
E_\psi=\Delta t\sum_n u_n^T M u_n,\qquad
E_v=\Delta t\sum_n u_n^T K u_n.
\]

Here `M_ij=integral h_i h_j`, `K_ij=integral b_i dot b_j`, and the actual penalty is `lambda Epsi/2`, with `lambda=4e-5`. The JSON reports both `Ev` and `Ev/2`; the latter is the time integral of kinetic energy. The table uses `Ev` without the factor one-half. These are efforts for the piecewise-constant control ansatz. In the cellular finite-volume evaluation, adjacent control indices are averaged for transport; the table does not silently redefine effort using that averaging rule.

| Case | Method | `||u||_L2` | `Epsi` | Actual penalty `lambda Epsi/2` | `Ev` |
|---|---|---:|---:|---:|---:|
| C1 | Interface | 1.3660194812 | 0.4665023057 | 9.3300461145e-6 | 22.0564384503 |
| C1 | Retained Sobolev | 1.4331939174 | 0.5135112012 | 1.0270224024e-5 | 22.4953991557 |
| C2 | Interface | 1.0029449167 | 0.2514746265 | 5.0294925297e-6 | 12.3146296731 |
| C2 | Retained Sobolev | 0.9972422463 | 0.2486230245 | 4.9724604891e-6 | 12.2631646822 |
| D1 | Interface | 9.9966200091 | 0.6086773465 | 1.2173546929e-5 | 14.4788006107 |
| D1 | Retained Sobolev | 33.1266533111 | 2.0470619791 | 4.0941239582e-5 | 50.5739017643 |
| D2 | Interface | 10.0000000000 | 1.4830915843 | 2.9661831686e-5 | 34.8785947159 |
| D2 | Retained Sobolev | 17.3457138165 | 3.1192805468 | 6.2385610936e-5 | 73.5722276402 |

The full frozen polar matrix is used, including both off-diagonal terms:

\[
Q=\begin{pmatrix}
7.428673923202195\times10^{-7} & 9.832389155279354\times10^{-9}\\
9.832389155279354\times10^{-9} & 4.5087355746874435\times10^{-10}
\end{pmatrix}.
\]

For cellular modes, `M=I/4` and `K_kk=k^2 pi^2/2` follow from sine/cosine orthogonality and pass an independent 40-point tensor quadrature check. For the frozen polar basis, `K` is independently estimated by radial Gauss–Legendre and periodic angular quadrature on the five disjoint cutoff discs:

\[
K\simeq\begin{pmatrix}
0.436053908373067 & 0.006048534301435561\\
0.006048534301435561 & 0.002737711222620800
\end{pmatrix}.
\]

Changing `(radial, angular)` counts from `(96,192)` to `(192,384)` changes any entry by at most `2.95e-15`. This is numerical quadrature evidence, not a certified interval bound. The frozen polar stream-function Gram matrix is not replaced by this kinetic matrix or recomputed.

## Exact historical N2/N4 pair

The controls are N2 job1836559 and N4 job1837158, tied to the file/member hashes in the existing handoff. The new C1 control is not used in this pair.

| Historical case | `||u||_L2` | `Epsi` | Actual penalty | `Ev` | `Ev/2` |
|---|---:|---:|---:|---:|---:|
| N2 | 1.707293900238294 | 0.7287131154477217 | 1.4574262308954434e-5 | 37.82182513777049 | 18.91091256888524 |
| N4 | 1.8772697641104625 | 0.8810354418108378 | 1.7620708836216757e-5 | 103.8038953742599 | 51.90194768712996 |

Both historical runs stop on objective stabilization without stationarity: loop indices 72/101 and reported residuals 6.3238057081/5.5344691207. Their unavailable complete forward/adjoint counters remain `null`.

## Objective length versus display length

The optimized regularized length below is reconstructed from the source-defined identity `L_h,epsilon = penalty - J`, using the saved complete objective and full Q. No new trajectory is evaluated. The separate display length comes from the archived 200k redistributed open-polyline series. The difference is substantial for the cellular cases and particularly the historical pair; the columns must not be interchanged.

| Control | Optimized 100k regularized material length | Redistributed 200k display length | Independently refined material length |
|---|---:|---:|---|
| C1 | 285.2090091403240 | 477.5949720096162 | Pending separate task |
| C2 | 48.68789570270185 | 60.65035000942987 | Pending separate task |
| D1 | 39.95758463376632 | 39.00437792531831 | Pending separate task |
| D2 | 21.40395020696620 | 21.39621943029686 | Pending separate task |
| Historical N2 | 1117.083964487501 | 2235.700608127721 | Pending separate task |
| Historical N4 | 28916.33839748513 | 4647.287648119078 | Pending separate task |

## Smallest proposed paper/reply additions

No manuscript or reply file has been changed by this audit. The following two paragraphs answer work and realized effort without expanding Table1. Keep the detailed tables in a dated public companion; add a valid version-bound pointer only after publication. The separate refined-length table should be inserted after the refinement task returns, without guessed values.

Proposed work paragraph following the existing termination paragraph in Section5.4:

> In the row order of Table1, the interface runs use 220, 227, 222 and 113 forward sweeps, and 101 adjoint sweeps each, including the initial evaluation. The numbers of evaluated line-search trials are 219, 226, 221 and 112; two further Doswell oscillatory trial directions are rejected before evaluation. The final normalized projected residuals are 7.09, 10.05, 1.22 and 0.193, all above the tolerance 10^-6.

Proposed effort paragraph near the existing unequal-budget caveat, with the displayed definition of `Epsi` above or a direct pointer to the existing Gram identity:

> The realized stream-function efforts `Epsi` are 0.4665, 0.2515, 0.6087 and 1.4831 for the interface controls, and 0.5135, 0.2486, 2.0471 and 3.1193 for the retained Sobolev controls. The corresponding coefficient L2 norms are 1.366, 1.003, 9.997 and 10.000, versus 1.433, 0.997, 33.127 and 17.346. Thus the common penalty parameter does not give equal realized effort.

Proposed one-sentence N4 addition, with a short displayed definition if needed:

> For this historical pair, the velocity efforts `Ev=integral_0^T ||v(t)||_L2(Omega)^2 dt` are 37.82 and 103.80 for N2 and N4; equal stream-function penalties therefore do not impose equal kinetic effort.

Suggested compact reply addition under Major4/5:

> We now report the actual forward and adjoint work and the realized control and stream-function efforts for the returned controls. The new interface runs all stop at 100 accepted updates above the stationarity tolerance. Complete original sweep counts are unavailable for the retained Sobolev runs; their documented stopping states and line-search failures remain explicit, and the new fixed-control evaluations are not presented as corrected Sobolev optimization.

These additions address P20/P67 disclosure. They do not close P66 or turn the retained Sobolev benchmarks into corrected optimization runs. The source's P21 limitation remains explicit.
