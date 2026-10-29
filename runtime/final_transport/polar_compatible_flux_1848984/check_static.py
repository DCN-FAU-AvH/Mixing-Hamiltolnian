#!/usr/bin/env python3
"""Bounded CPU spatial-algebra check. No time step, PDE, ODE or linear solve.

Runs the exact AST of retained velocity/assembler functions with NumPy arrays.
The small COO collector substitutes storage only; original coefficients and
indices are executed unchanged. GPU arithmetic is not claimed to be reproduced.
"""
from pathlib import Path
import ast
import hashlib
import json
import sys
import time
import numpy as np
import compatible_polar_flux as candidate

HERE = Path(__file__).resolve().parent
EPS = np.finfo(np.float64).eps
CHECKS = []


def record(name, passed, **detail):
    CHECKS.append(dict(name=name, passed=bool(passed), **detail))


def maxabs(x):
    return float(np.max(np.abs(x))) if np.size(x) else 0.0


class HostArray(np.ndarray):
    def __new__(cls, x):
        return np.asarray(x, dtype=np.float64).view(cls)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def clone(self):
        return self.copy()


class NumpyTorch:
    float64 = np.float64
    sqrt = staticmethod(np.sqrt)
    cos = staticmethod(np.cos)
    sin = staticmethod(np.sin)
    cosh = staticmethod(np.cosh)
    tanh = staticmethod(np.tanh)

    @staticmethod
    def zeros(*shape, device=None, dtype=None):
        return HostArray(np.zeros(shape, dtype=dtype))

    @staticmethod
    def zeros_like(x):
        return HostArray(np.zeros_like(x))

    @staticmethod
    def meshgrid(*arrays, indexing):
        return tuple(HostArray(a) for a in np.meshgrid(*arrays, indexing=indexing))


class SparseCOO:
    def __init__(self, entries, shape, dtype):
        data, (rows, cols) = entries
        self.data = np.asarray(data, dtype=dtype)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.cols = np.asarray(cols, dtype=np.int64)
        self.shape = shape

    def tocsc(self):
        return self

    def mv(self, x):
        return np.bincount(self.rows, weights=self.data * x[self.cols],
                           minlength=self.shape[0])

    def tmv(self, x):
        return np.bincount(self.cols, weights=self.data * x[self.rows],
                           minlength=self.shape[1])

    def row_absolute_sums(self):
        return np.bincount(self.rows, weights=np.abs(self.data),
                           minlength=self.shape[0])

    def weighted_skew_defect(self, weights):
        # Independent reverse-index pairing; there are no duplicate edges
        # for the checked grids (Nphi>=3).
        key = self.rows * self.shape[0] + self.cols
        order = np.argsort(key)
        reverse_key = self.cols * self.shape[0] + self.rows
        reverse_pos = np.searchsorted(key[order], reverse_key)
        reverse_index = order[reverse_pos]
        assert np.array_equal(key[reverse_index], reverse_key)
        values = weights[self.rows] * self.data
        return values + values[reverse_index]


def load_original():
    ns = dict(np=np, torch=NumpyTorch, coo_matrix=SparseCOO)
    paths = (HERE / "original/tools_polar.py", HERE / "original/operators_polar.py")
    wanted = {"b1doswell_polar", "b_5circles_polar", "get_value",
              "get_advection_matrix_sparse"}
    found = set()
    for p in paths:
        tree = ast.parse(p.read_text())
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in wanted]
        found.update(node.name for node in nodes)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(p), "exec"), ns)
    assert found == wanted
    return ns


def make_grid(nr, nphi):
    radius = candidate.R_MAX
    dr, dp = radius / nr, 2 * np.pi / nphi
    rf = np.linspace(0, radius, nr + 1)
    rc = (rf[:-1] + rf[1:]) / 2
    phi = (np.arange(nphi) + .5) * dp
    rr, pp = np.meshgrid(rc, phi, indexing="ij")
    return dict(Nr=nr, Nphi=nphi, dr=dr, dphi=dp,
                r_faces=HostArray(rf), r_centers=HostArray(rc),
                R=HostArray(rr), Phi=HostArray(pp), Area=HostArray(rr * dr * dp))


def assemble(ns, grid, vr, vp):
    return ns["get_advection_matrix_sparse"](grid, HostArray(vr), HostArray(vp))


def smooth_velocity(x, y, basis):
    """Independent analytic Cartesian derivative of the defined potentials."""
    x, y = np.broadcast_arrays(x, y)
    vx, vy = np.zeros_like(x), np.zeros_like(y)
    centers = ((0., 0., None),) if basis == 1 else candidate.five_centers()
    for cx, cy, radius in centers:
        dx, dy = x - cx, y - cy
        rho = np.hypot(dx, dy)
        g = np.full_like(rho, candidate.VBAR)
        positive = rho > 0
        g[positive] = (candidate.VBAR * np.tanh(rho[positive]) /
                       (rho[positive] * np.cosh(rho[positive]) ** 2))
        if radius is not None:
            g *= np.maximum(0., 1 - (rho / radius) ** 2) ** 3
        vx -= dy * g
        vy += dx * g
    return vx, vy


def operator_stats(A, grid, seed):
    w = np.asarray(grid["Area"]).ravel()
    one = np.ones(len(w))
    row = A.mv(one)
    mass = A.tmv(w)
    skew = A.weighted_skew_defect(w)
    row_scale = A.row_absolute_sums()
    mass_scale = np.bincount(A.cols, weights=np.abs(A.data * w[A.rows]),
                             minlength=len(w))
    weighted_scale = maxabs(w[A.rows] * A.data)
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(2, len(w)))
    stats = dict(max_abs_A_one=maxabs(row), max_abs_AT_W_one=maxabs(mass),
                 max_abs_WA_plus_ATW=maxabs(skew),
                 A_one_roundoff_units=maxabs(row / (EPS * np.maximum(1, row_scale))),
                 AT_W_one_roundoff_units=maxabs(mass / (EPS * np.maximum(1, mass_scale))),
                 skew_roundoff_units=maxabs(skew) / (EPS * max(1, weighted_scale)),
                 random_mass_derivative=abs(float(w @ A.mv(x))),
                 random_energy_derivative=abs(float((w * x) @ A.mv(x))),
                 random_skew_pairing=abs(float((w * x) @ A.mv(y) + (w * y) @ A.mv(x))),
                 entries=len(A.data))
    # Fixed arithmetic gate, not a PDE accuracy or linear-solve tolerance.
    stats["arithmetic_gate_passed"] = all(stats[k] <= 64 for k in
        ("A_one_roundoff_units", "AT_W_one_roundoff_units", "skew_roundoff_units"))
    return stats


def face_quadrature(grid, basis, kind, i, j, order=128):
    z, w = np.polynomial.legendre.leggauss(order)
    rf, dp, dr = np.asarray(grid["r_faces"]), grid["dphi"], grid["dr"]
    if kind == "radial":
        phi = (j + .5) * dp + z * dp / 2
        r = np.full_like(phi, rf[i])
        vx, vy = smooth_velocity(r * np.cos(phi), r * np.sin(phi), basis)
        return float(np.dot(w, r * (vx * np.cos(phi) + vy * np.sin(phi))) * dp / 2)
    r = (rf[i] + rf[i + 1]) / 2 + z * dr / 2
    phi = np.full_like(r, j * dp)
    vx, vy = smooth_velocity(r * np.cos(phi), r * np.sin(phi), basis)
    return float(np.dot(w, -vx * np.sin(phi) + vy * np.cos(phi)) * dr / 2)


def main():
    start = time.perf_counter()
    ns = load_original()
    bindings = json.loads((HERE / "SOURCE_BINDINGS.json").read_text())
    for entry in bindings["retained_original_files"]:
        p = HERE / entry["copy"]
        record("frozen source copy " + entry["copy"],
               hashlib.sha256(p.read_bytes()).hexdigest() == entry["sha256"])
    all_stats, consistency, face_tests, solid_tests = [], [], [], []
    for nr, nphi in ((8, 13), (17, 32), (32, 64), (125, 125), (250, 250), (500, 500)):
        grid = make_grid(nr, nphi)
        rr, pp = np.asarray(grid["R"]), np.asarray(grid["Phi"])
        x, y = rr * np.cos(pp), rr * np.sin(pp)
        w = np.asarray(grid["Area"]).ravel()
        for basis in (1, 2):
            psi, trace = candidate.vertex_streamfunction(grid, basis, 32)
            vr, vp, fr, fp = candidate.face_averages_from_vertices(grid, psi)
            A = assemble(ns, grid, vr, vp)
            stats = operator_stats(A, grid, 20261024 + basis)
            divergence = fr[1:] - fr[:-1] + np.roll(fp, -1, axis=1) - fp
            stats.update(grid=[nr, nphi], basis=basis, trace=trace,
                         max_integrated_flux_divergence=maxabs(divergence),
                         origin_radial_flux=maxabs(fr[0]), outer_radial_flux=maxabs(fr[-1]))
            record(f"compatible algebra grid {nr}/{nphi} basis {basis}",
                   stats["arithmetic_gate_passed"])
            record(f"exact boundary flux grid {nr}/{nphi} basis {basis}",
                   not np.any(fr[0]) and not np.any(fr[-1]))
            if nr in (8, 500):
                psi64, _ = candidate.vertex_streamfunction(grid, basis, 64)
                vr64, vp64, _, _ = candidate.face_averages_from_vertices(grid, psi64)
                stats["quadrature32_64_vertex_difference"] = maxabs(psi - psi64)
                stats["quadrature32_64_face_velocity_difference"] = max(maxabs(vr-vr64), maxabs(vp-vp64))
                record(f"quadrature vertex stability {nr} basis{basis}",
                       maxabs(psi - psi64) <= 64 * EPS * max(1, maxabs(psi)))
                for kind, i, j in (("radial", nr//2, nphi//5),
                                   ("radial", nr-1, nphi//4),
                                   ("angular", nr//2, 0),
                                   ("angular", nr//3, nphi//7)):
                    got = fr[i, j] if kind == "radial" else fp[i, j]
                    expected = face_quadrature(grid, basis, kind, i, j)
                    discrepancy = abs(float(got) - expected)
                    face_tests.append(dict(grid=[nr,nphi], basis=basis, kind=kind,
                                           index=[i,j], integrated_flux=float(got),
                                           direct_velocity_integral=expected,
                                           absolute_difference=discrepancy))
                    # At the coarse grid a face can cross a cutoff; the source
                    # integrand is C2 and fixed128GL is not an exact oracle.
                    record(f"independent face integral {nr}/{basis}/{kind}/{i}/{j}",
                           discrepancy < 2e-10)
            old_faces = (ns["b1doswell_polar"](grid) if basis == 1 else
                         ns["b_5circles_polar"](grid, R_max=.5))
            original = assemble(ns, grid, *old_faces)
            stats["original_max_abs_A_one"] = maxabs(original.mv(np.ones(nr*nphi)))
            if nr == 500 and basis == 2:
                record("current original basis2 defect reproduced", stats["original_max_abs_A_one"] > .02,
                       observed=stats["original_max_abs_A_one"])
            vx, vy = smooth_velocity(x, y, basis)
            errx = A.mv(x.ravel()) - vx.ravel()
            erry = A.mv(y.ravel()) - vy.ravel()
            consistency.append(dict(grid=[nr,nphi], basis=basis,
                coordinate_field_weighted_L2_error=float(np.sqrt(np.dot(w, errx*errx+erry*erry))),
                coordinate_field_Linf_error=max(maxabs(errx),maxabs(erry))))
            all_stats.append(stats)

        # Analytic solid rotation benchmark, independent of Doswell quadrature.
        omega, mode = 1.3, 2
        rf = np.asarray(grid["r_faces"])
        solid_psi = .5 * omega * (rf[:,None]**2 - .5**2) * np.ones((1,nphi))
        vr, vp, _, _ = candidate.face_averages_from_vertices(grid, solid_psi)
        solid = assemble(ns, grid, vr, vp)
        observed = solid.mv(np.sin(mode*pp).ravel()).reshape(nr,nphi)
        expected = omega * np.sin(mode*grid["dphi"])/grid["dphi"] * np.cos(mode*pp)
        error = maxabs(observed-expected)
        rc, dr, dp = np.asarray(grid['r_centers']), grid['dr'], grid['dphi']
        discrete_g = (solid_psi[1:,0]-solid_psi[:-1,0])/(rc*dr)
        rounded_vertex_expected = (discrete_g[:,None] * np.sin(mode*dp)/dp
                                   * np.cos(mode*pp))
        # First test the exact discrete stencil for the actually represented
        # vertex values. This isolates signs/indexing from vertex cancellation.
        assembly_envelope = 256 * EPS * max(1, maxabs(solid.data))
        record(f"solid rotation rounded-vertex stencil {nr}/{nphi}",
               maxabs(observed-rounded_vertex_expected) < assembly_envelope,
               absolute_error=maxabs(observed-rounded_vertex_expected),
               envelope=assembly_envelope)
        # A priori propagated arithmetic bound: evaluating .5*omega*(r^2-R^2)
        # has <=8 eps times the sum of term magnitudes; subtraction and metric
        # division propagate this through 1/(r_c*dr). The first ring therefore
        # has O(eps/dr^2) sensitivity. This is not a linear-solver tolerance.
        vertex_error = 8 * EPS * .5 * abs(omega) * (rf**2 + .5**2)
        flux_error = (vertex_error[1:] + vertex_error[:-1]
                      + EPS*(np.abs(solid_psi[1:,0])+np.abs(solid_psi[:-1,0])))
        g_envelope = flux_error/(rc*dr) + 8*EPS*np.maximum(abs(omega),np.abs(discrete_g))
        propagated_envelope = maxabs(g_envelope)*abs(np.sin(mode*dp)/dp) + assembly_envelope
        record(f"solid rotation analytic propagated arithmetic {nr}/{nphi}",
               error <= propagated_envelope, absolute_error=error,
               envelope=propagated_envelope)
        # Same mathematical flux in a cancellation-free gauge is an independent
        # analytic unit check. The production candidate keeps its zero trace.
        shifted_psi = .5*omega*rf[:,None]**2*np.ones((1,nphi))
        svr, svp, _, _ = candidate.face_averages_from_vertices(grid, shifted_psi)
        shifted = assemble(ns, grid, svr, svp)
        shifted_error = maxabs(shifted.mv(np.sin(mode*pp).ravel()).reshape(nr,nphi)-expected)
        record(f"solid rotation stable-gauge analytic unit check {nr}/{nphi}",
               shifted_error < assembly_envelope, absolute_error=shifted_error,
               envelope=assembly_envelope)
        solid_tests.append(dict(grid=[nr,nphi], zero_trace_error=error,
                                rounded_vertex_stencil_error=maxabs(observed-rounded_vertex_expected),
                                assembly_envelope=assembly_envelope,
                                propagated_vertex_arithmetic_envelope=propagated_envelope,
                                stable_gauge_error=shifted_error,
                                max_angular_velocity_error_from_vertex_subtraction=maxabs(discrete_g-omega)))

    # The three larger grids refine both dimensions by two; this is a static
    # consistency observation for coordinate fields, not a trajectory result.
    orders=[]
    for basis in (1,2):
        values=[v for v in consistency if v["basis"]==basis and v["grid"][0]>=125]
        for previous,current in zip(values,values[1:]):
            rate=np.log2(previous["coordinate_field_weighted_L2_error"] /
                         current["coordinate_field_weighted_L2_error"])
            orders.append(dict(basis=basis, grids=[previous["grid"],current["grid"]],
                               observed_coordinate_test_order=float(rate)))
            record(f"static consistency refinement basis{basis} {current['grid'][0]}",rate>1.8,
                   observed_order=float(rate))
    tau=1e-6
    g_smooth=candidate.VBAR*np.tanh(tau)/(tau*np.cosh(tau)**2)
    source_convention=dict(old_scalar_flat_core_radius=tau,
        flat_core_vs_smooth_g_difference_at_tau=float(candidate.VBAR-g_smooth),
        corresponding_velocity_magnitude_difference_at_tau=float(tau*(candidate.VBAR-g_smooth)),
        marker_radius_squared_offset=1e-24,
        scope="Continuum smooth basis retained; no bitwise equivalence claim for tiny source regularizations")
    output=dict(status="PASS_STATIC_ONLY" if all(c["passed"] for c in CHECKS) else "FAIL_STATIC_CHECK",
        elapsed_seconds=time.perf_counter()-start, python=sys.version, numpy=np.__version__,
        no_evolution_or_solve=True, arithmetic_gate="64 machine-epsilon row/column/weighted-entry scales; unchanged solver tolerances",
        checks=CHECKS, operators=all_stats, independent_face_integrals=face_tests,
        coordinate_consistency=consistency, observed_static_orders=orders, solid_rotation_tests=solid_tests,
        checker_revision="V1 failed solid-rotation entry-only envelope omitted vertex cancellation; preserved as STATIC_RESULTS_v1_failed.json and check_static_v1_failed.py. V2 uses discrete identity, a priori propagated vertex envelope, and stable-gauge analytic unit check. Candidate and solver tolerances unchanged.",
        source_conventions=source_convention,
        candidate_sha256=hashlib.sha256((HERE/'compatible_polar_flux.py').read_bytes()).hexdigest(),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'STATIC_RESULTS.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(status=output['status'], checks=len(CHECKS),
                         failures=[x for x in CHECKS if not x['passed']],
                         elapsed_seconds=output['elapsed_seconds'], orders=orders),indent=2))
    return 0 if output['status']=='PASS_STATIC_ONLY' else 1


if __name__=='__main__':
    raise SystemExit(main())
