# Compatible polar face fluxes: construction and scope

This candidate replaces only the face velocities passed to the original central advection assembler. The continuous basis, controls, time intervals, scalar initial data, norm operator and solve tolerances are unchanged. The two basis functions are evaluated from the smooth, zero-trace stream functions already defined in the paper and in the current marker source. The work below does not establish the accuracy of any evolved scalar trajectory.

## 1. The same continuous fields

The convention is

\[
v=J\nabla\psi=(-\psi_y,\psi_x),\qquad
v_r=-\frac1r\psi_\phi,\qquad v_\phi=\psi_r.
\]

With \(V=2.59807\) and \(R=0.5\), the first potential is

\[
\psi_1(r)=\frac V2\bigl(\tanh^2r-\tanh^2R\bigr).
\]

The satellite radius is \(a=R/(1+\sqrt2)\), the central cutoff radius is \(b=R-2a\), and the center distance is \(d=a+b\). The five centers/radii are \((0,0,b),(d,0,a),(0,d,a),(-d,0,a),(0,-d,a)\). For each center with local distance \(\rho\) and cutoff radius \(a_i\), the potential is

\[
\psi_i(\rho)=-\int_\rho^{a_i}
V\operatorname{sech}^2s\tanh s\,(1-s^2/a_i^2)^3\,ds
\quad(\rho<a_i),
\]

and is zero outside its support. Their sum is \(\psi_2\). Differentiation gives precisely the stated positive-rotation cutoff velocity. The signs, radii, cutoff power and all five positive directions are retained.

The original scalar source approximates the smooth angular velocity by \(V\) when \(\rho\le10^{-6}\); the marker source uses \(\sqrt{\rho^2+10^{-24}}\). The candidate uses the smooth mathematical potential, as does the previously unused compatible helper in the current marker source. Therefore “same continuous basis” is justified; bitwise equality to the two tiny-radius source approximations is not asserted. At \(\rho=10^{-6}\), the plateau versus smooth angular-velocity difference is approximately \(3.46\times10^{-12}\), hence approximately \(3.46\times10^{-18}\) in speed. No penalty or stored Gram matrix is recomputed.

## 2. Shared vertices and integrated fluxes

Let \(r_i\), \(0\le i\le N_r\), be radial faces and \(\phi_j=j\Delta\phi\), \(0\le j<N_\phi\), be periodic angular vertices. There is no separately evaluated \(2\pi\) endpoint. Cell \((i,j)\) has area

\[
w_{ij}=\tfrac12(r_{i+1}^2-r_i^2)\Delta\phi
=r_{i+1/2}\Delta r\Delta\phi.
\]

Evaluate one array \(P_{ij}=\psi(r_i,\phi_j)\). All copies of the origin are assigned the same value. The outer row is the exact zero trace. For the radial first basis, the potential is evaluated once at each radial face and broadcast across angles; this avoids tiny artificial radial fluxes from recomputing a radius by trigonometry.

The positive radial flux and positive angular flux are

\[
F^r_{ij}=P_{ij}-P_{i,j+1},\qquad
F^\phi_{ij}=P_{i+1,j}-P_{ij}.
\]

Indices in \(j\) are periodic. These are the exact face integrals when \(P\) contains exact potential values. Radial boundary fluxes vanish at both the origin and outer circle. The cell flux sum is identically zero:

\[
F^r_{i+1,j}-F^r_{ij}
+F^\phi_{i,j+1}-F^\phi_{ij}=0.
\]

This is an algebraic telescoping identity for any shared vertex array with the stated traces. It is independent of quadrature accuracy.

The retained assembler expects an averaged radial velocity on radial face \(i\) and, in angular slot \(j\), a velocity on the face between cells \(j\) and \(j+1\). Thus the adapter returns

\[
\bar v^r_{ij}=\frac{F^r_{ij}}{r_i\Delta\phi}\quad(i>0),
\qquad \bar v^r_{0j}=0,
\qquad
\bar v^\phi_{ij}=\frac{F^\phi_{i,j+1}}{\Delta r}.
\]

The angular shift is essential. The original point-sampled code used the angular center in this face slot.

## 3. Constants, mass and weighted skew symmetry

For an oriented interior face with flux \(F\) from cell \(L\) to cell \(R\), the original off-diagonal central assembler contributes

\[
A_{LR}=\frac{F}{2w_L},\qquad
A_{RL}=-\frac{F}{2w_R}.
\]

The full conservative central flux would also have diagonal terms equal to the cell flux sum divided by twice its area. The shared-vertex identity makes that sum zero, so retaining the existing zero-diagonal assembler is correct. It follows that

\[
A\mathbf1=0,\qquad WA+A^TW=0,
\qquad \mathbf1^TWA=0,
\]

where \(W=\operatorname{diag}(w)\). The third identity follows from the first two. Consequently the exact semidiscrete equation \(\dot\theta=-A\theta\) preserves constants, weighted mass and the weighted square norm. Every real linear combination \(A_k=u_{1,k}A_1+u_{2,k}A_2\) retains these properties.

The unchanged Crank–Nicolson equation is

\[
(I+\tfrac{\Delta t}{2}A_k)\theta_{k+1}
=(I-\tfrac{\Delta t}{2}A_k)\theta_k.
\]

With exact solves it preserves the same quantities on each step, even for interval-dependent controls. Numerical linear residuals and floating-point errors are monitored separately. Weighted skew symmetry alone was already present in the old operator and did not imply constant or mass preservation. This candidate does not claim positivity or a maximum principle; no clipping or artificial diffusion is added.

## 4. Numerical evaluation and retained failures

The second potential uses fixed 32-point Gauss–Legendre quadrature on each local radial interval. Order64 is a diagnostic only, not an adaptive choice. The independent return observer uses 48-point quadrature after the different substitution \(q=s^2\). At500², the32/64 potential difference is \(3.82\times10^{-17}\); the face-velocity difference is \(2.43\times10^{-14}\). These are observed stability checks, not certified quadrature error bounds.

`check_static.py` executes the unchanged original assembler AST with NumPy storage. At500², basis2 has max|A1| approximately \(2.64\times10^{-14}\), max|Aᵀw| approximately \(1.15\times10^{-19}\), and weighted-skew defect approximately \(8.13\times10^{-20}\). Here “A1” means A applied to the constant vector, not basis1. The retained original basis2 gives max|A1| approximately0.0263662. Direct integrated-face checks, asymmetric small grids, solid rotation and coordinate-field consistency are included. Coordinate-field weighted-L2 errors decrease at observed order approximately2 from125² to250² to500². This is a static test, not an evolution or continuum-convergence certificate.

The first solid-rotation check used a gate based only on matrix-entry arithmetic and failed on fine grids. That failed report and checker are retained. Subtracting zero-trace potentials near the origin amplifies their absolute rounding errors by \(1/(r_{i+1/2}\Delta r)\). The revised check separately verifies the stencil identity for the actually represented vertex values, an a priori propagated vertex-error envelope, and the same analytic rotation in a cancellation-free gauge. At500² the respective errors are \(7.19\times10^{-14}\) and \(2.42\times10^{-13}\); the original zero-trace analytic discrepancy \(3.63\times10^{-11}\) is retained. No solver tolerance was changed. The production candidate keeps the zero-trace potential.

## 5. Claim ledger and remaining work

| Claim | Status | Boundary |
|---|---|---|
| Shared-potential fluxes telescope; constants, mass and weighted skew follow | Proved algebraically | Exact arithmetic, same traces and indexing |
| Potentials define the paper's smooth continuum basis | Direct differentiation | Tiny source regularizations separately disclosed |
| Current implementation passes69 bounded static checks | Computational | CPU, no time evolution |
| Independent math/source construction review | Reviewed separately | See `../independent_audit/transport_math_review.md` |
| Accurate evolved scalar fields, norm rates or ordering | Not established | Requires returned fixed-control evidence |
| Higher rates after correction | Not asserted | Either sign and magnitude remain possible |

Only new candidate and audit files were written. The source copies, selected controls, baseline curves, manuscripts, reply, Section5.5 and original solver settings are preserved.
