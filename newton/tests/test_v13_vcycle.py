# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSim v1.3 P1.2 CPU tests: pressure V-cycle (``implicit_mpm/pressure_multigrid.py``) float64 NumPy twins (no Warp).

F3 (v1.2, moved from test_v12_closure.py): the fine contact-projected spherical Delassus stencil, the exact Galerkin
aggregation and the hydrostatic-column convergence of Gauss-Seidel + V-cycle.
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np

# Some BLAS builds flag spurious floating-point exceptions in small matmuls; results are checked explicitly
warnings.filterwarnings("ignore", message=".*in matmul", category=RuntimeWarning)

# ---------------------------------------------------------------------------------------------------------------------
# F3: pressure V-cycle (implicit_mpm/pressure_multigrid.py)

SPHERICAL_COUPLING = 2.0 / 3.0
STENCIL_WIDTH = 3


def column_model(n, nz, h=0.02, rho=1000.0):
    """Q1 / P0 toy: n x n x nz cells in a box with walls on the sides and floor, free top. Returns cell ijk, the
    strain rows (cell -> 8 corner nodes, vec3 weights = cell integrals of the Q1 gradients), node inverse masses (light
    surface nodes) and the contact normals of the wall nodes."""
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(nz)])
    node_id = {}
    rows = []
    for c in cells:
        row = []
        for s in range(8):
            corner = np.array([s // 4, (s // 2) % 2, s % 2])
            key = tuple(c + corner)
            v = node_id.setdefault(key, len(node_id))
            row.append((v, 0.25 * h * h * np.where(corner == 1, 1.0, -1.0)))
        rows.append(row)
    nodes = np.zeros((len(node_id), 3), dtype=int)
    for key, v in node_id.items():
        nodes[v] = key
    share = np.zeros(len(nodes))
    for row in rows:
        for v, _b in row:
            share[v] += 1.0
    inv_mass = 1.0 / (rho * h**3 * share / 8.0)
    normals = np.zeros((len(nodes), 3))
    for v, p in enumerate(nodes):
        n_ = np.zeros(3)
        if p[0] == 0:
            n_ += [1, 0, 0]
        if p[0] == n:
            n_ += [-1, 0, 0]
        if p[1] == 0:
            n_ += [0, 1, 0]
        if p[1] == n:
            n_ += [0, -1, 0]
        if p[2] == 0:
            n_ += [0, 0, 1]
        if np.linalg.norm(n_) > 0:
            normals[v] = n_ / np.linalg.norm(n_)
    return cells, rows, inv_mass, normals


def transposed_rows(rows, n_nodes):
    tr = [[] for _ in range(n_nodes)]
    for i, row in enumerate(rows):
        for v, b in row:
            tr[v].append((i, b))
    return tr


def assemble_fine_stencil(cells, rows, inv_mass, normals):
    """Twin of pressure_multigrid.assemble_fine_stencil (one world)."""
    n = len(cells)
    tr = transposed_rows(rows, len(inv_mass))
    stencil = np.zeros((n, 27))
    neighbor = -np.ones((n, 27), dtype=int)
    for i, row in enumerate(rows):
        for v, bi in row:
            nv = normals[v]
            pbi = bi - nv * np.dot(nv, bi)
            for j, bj in tr[v]:
                d = cells[j] - cells[i]
                s = (d[0] + 1) * 9 + (d[1] + 1) * 3 + (d[2] + 1)
                stencil[i, s] += SPHERICAL_COUPLING * inv_mass[v] * np.dot(bj, pbi)
                neighbor[i, s] = j
    return stencil, neighbor


def dense_operator(cells, rows, inv_mass, normals):
    n, nn = len(cells), len(inv_mass)
    B = np.zeros((n, 3 * nn))
    for i, row in enumerate(rows):
        for v, b in row:
            B[i, 3 * v : 3 * v + 3] = b
    Minv = np.zeros((3 * nn, 3 * nn))
    for v in range(nn):
        P = np.eye(3) - np.outer(normals[v], normals[v])
        Minv[3 * v : 3 * v + 3, 3 * v : 3 * v + 3] = inv_mass[v] * P
    return SPHERICAL_COUPLING * B @ Minv @ B.T


def stencil_matvec(stencil, neighbor, x):
    out = np.zeros(len(x))
    for s in range(27):
        nb = neighbor[:, s]
        ok = nb >= 0
        out[ok] += stencil[ok, s] * x[nb[ok]]
    return out


def build_hierarchy(cells, stencil, neighbor, levels):
    """Twin of PressureMultigrid's aggregation (sorted (ijk >> 1) keys, exact Galerkin P^T A P)."""
    hier = [(cells, stencil, neighbor, None)]
    for _ in range(1, levels):
        ijk, A, nb, _ = hier[-1]
        coarse = ijk >> 1
        keys = [tuple(c) for c in coarse]
        uniq = sorted(set(keys))
        index = {k: q for q, k in enumerate(uniq)}
        parent = np.array([index[k] for k in keys])
        cijk = np.array(uniq)
        Ac = np.zeros((len(uniq), 27))
        nbc = -np.ones((len(uniq), 27), dtype=int)
        for i in range(len(ijk)):
            for s in range(27):
                j = nb[i, s]
                if j < 0 or A[i, s] == 0.0:
                    continue
                I, J = parent[i], parent[j]
                d = cijk[J] - cijk[I]
                slot = (d[0] + 1) * 9 + (d[1] + 1) * 3 + (d[2] + 1)
                Ac[I, slot] += A[i, s]
                nbc[I, slot] = J
        hier[-1] = (ijk, A, nb, parent)
        hier.append((cijk, Ac, nbc, None))
    return hier


def vcycle(hier, b, level=0):
    ijk, A, nb, parent = hier[level]
    l1 = np.sum(np.abs(A), axis=1)
    x = np.zeros(len(b))

    def smooth(x, sweeps):
        for _ in range(sweeps):
            x = x + np.where(l1 > 0, (b - stencil_matvec(A, nb, x)) / np.where(l1 > 0, l1, 1.0), 0.0)
        return x

    if level == len(hier) - 1:
        return smooth(x, STENCIL_WIDTH)
    x = smooth(x, 1)
    r = b - stencil_matvec(A, nb, x)
    bc = np.zeros(len(hier[level + 1][0]))
    np.add.at(bc, parent, r)
    xc = vcycle(hier, bc, level + 1)
    x = x + xc[parent]
    return smooth(x, 1)


def pgs_sweep(A, nb, p, f):
    """Projected Gauss-Seidel on A p = f with p >= 0 (pressure cannot pull)."""
    diag = A[:, 13]
    for i in range(len(p)):
        ap = 0.0
        for s in range(27):
            j = nb[i, s]
            if j >= 0:
                ap += A[i, s] * p[j]
        p[i] = max(0.0, p[i] + (f[i] - ap) / diag[i])
    return p


def solve_column(n, nz, with_vcycle, tol=1e-6, batch=5, max_sweeps=4000):
    cells, rows, inv_mass, normals = column_model(n, nz)
    A, nb = assemble_fine_stencil(cells, rows, inv_mass, normals)
    p_exact = (nz - cells[:, 2] - 0.5).astype(float)  # hydrostatic: linear in depth
    f = stencil_matvec(A, nb, p_exact)
    levels = int(np.ceil(np.log2(max(n, nz)))) + 1
    hier = build_hierarchy(cells, A, nb, levels) if with_vcycle else None
    p = np.zeros(len(cells))
    fnorm = np.linalg.norm(f)
    sweeps = 0
    while sweeps < max_sweeps:
        for _ in range(batch):
            p = pgs_sweep(A, nb, p, f)
            sweeps += 1
        if with_vcycle:
            r = f - stencil_matvec(A, nb, p)
            r = np.where((p > 0.0) | (r > 0.0), r, 0.0)  # active constraints only
            e = vcycle(hier, r)
            ae = stencil_matvec(A, nb, e)
            re, eae = float(r @ e), float(e @ ae)
            if re > 0.0 and eae > 0.0:
                p = p + (re / eae) * e
        if np.linalg.norm(f - stencil_matvec(A, nb, p)) <= tol * fnorm:
            break
    return sweeps


class TestPressureVCycle(unittest.TestCase):
    def test_fine_stencil_matches_the_dense_contact_projected_operator(self):
        cells, rows, inv_mass, normals = column_model(3, 4)
        A, nb = assemble_fine_stencil(cells, rows, inv_mass, normals)
        D = dense_operator(cells, rows, inv_mass, normals)
        dense_from_stencil = np.zeros_like(D)
        for i in range(len(cells)):
            for s in range(27):
                if nb[i, s] >= 0:
                    dense_from_stencil[i, nb[i, s]] += A[i, s]
        np.testing.assert_allclose(dense_from_stencil, D, rtol=1e-12, atol=1e-18)
        self.assertTrue(np.allclose(D, D.T, rtol=1e-12, atol=1e-18))
        self.assertGreater(float(np.min(np.linalg.eigvalsh(D))), -1e-12 * float(np.max(np.abs(D))))

    def test_aggregation_is_the_exact_galerkin_product(self):
        cells, rows, inv_mass, normals = column_model(4, 5)
        A, nb = assemble_fine_stencil(cells, rows, inv_mass, normals)
        hier = build_hierarchy(cells, A, nb, 2)
        parent = hier[0][3]
        P = np.zeros((len(cells), len(hier[1][0])))
        P[np.arange(len(cells)), parent] = 1.0
        D = dense_operator(cells, rows, inv_mass, normals)
        Dc = P.T @ D @ P
        cA, cnb = hier[1][1], hier[1][2]
        dense_c = np.zeros_like(Dc)
        for I in range(len(cA)):
            for s in range(27):
                if cnb[I, s] >= 0:
                    dense_c[I, cnb[I, s]] += cA[I, s]
        np.testing.assert_allclose(dense_c, Dc, rtol=1e-12, atol=1e-16)

    def test_vcycle_removes_the_hydrostatic_mode_with_few_sweeps(self):
        """A hydrostatic column from rest: projected GS alone needs many more sweeps, growing with the column, than
        GS with the V-cycle correction between batches."""
        plain = {nz: solve_column(2, nz, with_vcycle=False) for nz in (8, 16)}
        corrected = {nz: solve_column(2, nz, with_vcycle=True) for nz in (8, 16)}
        self.assertGreater(plain[16], 2.5 * plain[8])
        self.assertLess(corrected[16], plain[16] / 4)
        self.assertLess(corrected[16], 2.0 * corrected[8] + 10)



# ---------------------------------------------------------------------------------------------------------------------
# v1.3 P1.2: fixed-capacity strain partitions and the correction schedule


def correction_twin(stencil, neighbor, ijk, world, residual, active, world_count, levels):
    """Twin of PressureMultigrid.correct on a fixed-capacity strain array: only rows with ``active`` (a non-empty
    strain row) are defined.

    Mirrors the guarded kernels: inactive rows get no stencil, no aggregate (sentinel key), a zero residual and a zero
    delta, and the per-world dots skip them. Returns the spherical stress delta over the whole capacity.
    """
    cap = len(residual)
    active = np.asarray(active, dtype=bool)
    act = np.nonzero(active)[0]
    local = -np.ones(cap, dtype=int)
    local[act] = np.arange(len(act))
    A_act = stencil[act]
    nb_act = np.where(neighbor[act] >= 0, local[np.maximum(neighbor[act], 0)], -1)
    b = np.where(active, residual, 0.0)
    hier = build_hierarchy(ijk[act], A_act, nb_act, levels)
    e_act = vcycle(hier, b[act])
    A = np.where(active[:, None], stencil, 0.0)
    nb = np.where(active[:, None], neighbor, -1)
    e = np.zeros(cap)
    e[act] = e_act
    ae = stencil_matvec(A, nb, e)
    re = np.zeros(world_count)
    eae = np.zeros(world_count)
    for i in act:
        w = world[i]
        if 0 <= w < world_count:
            re[w] += b[i] * e[i]
            eae[w] += e[i] * ae[i]
    delta = np.zeros(cap)
    for i in act:
        w = world[i]
        if 0 <= w < world_count and eae[w] > 0.0 and re[w] > 0.0:
            delta[i] = re[w] / eae[w] * e[i]
    return delta


def unguarded_correction_twin(stencil, neighbor, ijk, world, residual, world_count, levels):
    """The v1.2 F3 behaviour: the whole capacity is treated as active (``count[0] = N``)."""
    cap = len(residual)
    hier = build_hierarchy(ijk, stencil, neighbor, levels)
    e = vcycle(hier, residual)
    ae = stencil_matvec(stencil, neighbor, e)
    w = np.clip(world, 0, world_count - 1)  # the kernel would index out of bounds instead
    re = np.bincount(w, weights=residual * e, minlength=world_count)
    eae = np.bincount(w, weights=e * ae, minlength=world_count)
    alpha = np.where((eae > 0) & (re > 0), re / np.where(eae > 0, eae, 1.0), 0.0)
    return alpha[w] * e


def solve_column_schedule(n, nz, schedule, batch=5, budget=60):
    """Projected GS + V-cycle with the correction before or after each batch; returns the final pressure."""
    cells, rows, inv_mass, normals = column_model(n, nz)
    A, nb = assemble_fine_stencil(cells, rows, inv_mass, normals)
    p_exact = (nz - cells[:, 2] - 0.5).astype(float)
    f = stencil_matvec(A, nb, p_exact)
    hier = build_hierarchy(cells, A, nb, int(np.ceil(np.log2(max(n, nz)))) + 1)
    p = np.zeros(len(cells))

    def correct(p):
        r = f - stencil_matvec(A, nb, p)
        r = np.where((p > 0.0) | (r > 0.0), r, 0.0)
        e = vcycle(hier, r)
        re, eae = float(r @ e), float(e @ stencil_matvec(A, nb, e))
        return p + (re / eae) * e if re > 0.0 and eae > 0.0 else p

    sweeps = 0
    pre = batch // 2
    while sweeps < budget:
        for k in range(batch):
            if schedule == "mid" and k == pre:
                p = correct(p)
            p = pgs_sweep(A, nb, p, f)
            sweeps += 1
        if schedule == "after":
            p = correct(p)
    return p, np.linalg.norm(f - stencil_matvec(A, nb, p)) / np.linalg.norm(f)


class TestVCycleCapacityAndSchedule(unittest.TestCase):
    def _padded_problem(self, pad, seed=0):
        cells, rows, inv_mass, normals = column_model(3, 6)
        A, nb = assemble_fine_stencil(cells, rows, inv_mass, normals)
        n = len(cells)
        rng = np.random.default_rng(seed)
        r = rng.normal(size=n)
        cap = n + pad
        # Capacity rows: stale memory (garbage coordinates colliding with real cells, garbage worlds and residuals)
        ijk = np.vstack([cells, rng.integers(0, 4, size=(pad, 3))])
        world = np.concatenate([np.zeros(n, dtype=int), rng.integers(-3, 7, size=pad)])
        A_cap = np.vstack([A, rng.normal(size=(pad, 27)) * 0.0])  # empty strain rows: zero stencil
        nb_cap = np.vstack([nb, -np.ones((pad, 27), dtype=int)])
        res = np.concatenate([r, 1e3 * rng.normal(size=pad)])
        return cells, A, nb, r, ijk, world, A_cap, nb_cap, res, n, cap

    def test_guarded_correction_ignores_the_capacity_rows(self):
        cells, A, nb, r, ijk, world, A_cap, nb_cap, res, n, cap = self._padded_problem(pad=40)
        ref = correction_twin(A, nb, cells, np.zeros(n, dtype=int), r, np.ones(n, dtype=bool), 1, 4)
        active = np.arange(cap) < n  # NodePartition layout: used rows first
        got = correction_twin(A_cap, nb_cap, ijk, world, res, active, 1, 4)
        np.testing.assert_allclose(got[:n], ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(got[n:], 0.0)

    def test_activity_mask_does_not_assume_a_prefix(self):
        cells, A, nb, r, ijk, world, A_cap, nb_cap, res, n, cap = self._padded_problem(pad=40, seed=3)
        ref = correction_twin(A, nb, cells, np.zeros(n, dtype=int), r, np.ones(n, dtype=bool), 1, 4)
        perm = np.random.default_rng(5).permutation(cap)  # scatter the used rows over the capacity
        inv = np.empty(cap, dtype=int)
        inv[perm] = np.arange(cap)
        nb_p = np.where(nb_cap[perm] >= 0, inv[np.maximum(nb_cap[perm], 0)], -1)
        active = perm < n
        got = correction_twin(A_cap[perm], nb_p, ijk[perm], world[perm], res[perm], active, 1, 4)
        np.testing.assert_allclose(got[inv[:n]], ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(got[~active], 0.0)

    def test_unguarded_correction_is_polluted_by_the_capacity_rows(self):
        cells, A, nb, r, ijk, world, A_cap, nb_cap, res, n, cap = self._padded_problem(pad=40)
        ref = correction_twin(A, nb, cells, np.zeros(n, dtype=int), r, np.ones(n, dtype=bool), 1, 4)
        bad = unguarded_correction_twin(A_cap, nb_cap, ijk, world, res, 1, 4)
        # stale residuals aggregate with real cells (colliding keys) and enter r.e: the step is wrong
        self.assertGreater(float(np.max(np.abs(bad[:n] - ref))), 1e-3 * float(np.max(np.abs(ref))))
        # out-of-range worlds exist in the stale rows (the kernel's atomics would write outside re / eae)
        self.assertTrue(np.any((world[n:] < 0) | (world[n:] >= 1)))

    def test_mid_batch_correction_ends_on_projected_sweeps(self):
        p_mid, res_mid = solve_column_schedule(2, 12, "mid")
        p_after, res_after = solve_column_schedule(2, 12, "after")
        # the solve always ends on projected sweeps (no tensile pressure) and converges like the after-batch order
        self.assertTrue(np.all(p_mid >= 0.0))
        self.assertLess(res_mid, 2.0 * res_after + 1e-6)
        _, res_plain = solve_column_schedule(2, 12, "none")
        self.assertLess(res_mid, 0.25 * res_plain)

    def test_vcycle_route_is_default_and_uniform_across_scales(self):
        import importlib
        import importlib.util
        import sys
        import types
        from pathlib import Path

        src = Path(__file__).resolve().parents[1] / "_src"
        pkg = "_v13_vc_rt_root"
        for name, path in ((pkg, src), (f"{pkg}.solvers", src / "solvers"), (f"{pkg}.solvers.coupled", src / "solvers" / "coupled")):
            if name not in sys.modules:
                m = types.ModuleType(name)
                m.__path__ = [str(path)]
                sys.modules[name] = m

        pol = importlib.import_module(f"{pkg}.runtime.policy")
        intro = importlib.import_module(f"{pkg}.runtime.introspector")
        mb = importlib.import_module(f"{pkg}.runtime.builders.mpm_builder")
        default, opt_out = set(), set()
        for n_p in (2_000, 9_999, 10_000, 50_000, 500_000):
            desc = intro.SceneIntrospector.inspect_arrays(
                domains_present=("mpm",), num_particles=n_p, fluid_density_kg_m3=1000.0, fluid_volume_m3=0.01,
            )
            for prio in ("realtime", "balanced", "high_fidelity"):
                pref = pol.UserPreference(priority=prio)
                default.add(pol.PolicySynthesizer.synthesize(desc, pref).preconditioner.mpm_solver)
                pref = pol.UserPreference(priority=prio, pressure_vcycle=False)
                opt_out.add(pol.PolicySynthesizer.synthesize(desc, pref).preconditioner.mpm_solver)
        # v1.3 Phase 1.7: one route at every scale by default (the 10_000 particle switch of KNOWN_ISSUES C2 is gone);
        # the opt-out restores plain sweeps
        self.assertEqual(default, {"colored_gs_vcycle"})
        self.assertEqual(opt_out, {"colored_gs"})
        policy_src = (src / "runtime" / "policy.py").read_text()
        self.assertNotIn("10_000", policy_src)
        self.assertNotIn("coarse_voxel_vcycle_pcg", policy_src)
        self.assertEqual([mb.pressure_vcycle_levels(n) for n in (1, 2, 3, 4, 5, 8, 9, 64)], [0, 2, 3, 3, 4, 4, 5, 7])



# ---------------------------------------------------------------------------------------------------------------------
# v1.3 P1.2: order-independent IDP cell sums (phase_fraction_idp: Q32.32 fixed point in int64)

FIXED_ONE = 2.0**32


def vcycle_dirichlet(hier, b, mask, level=0):
    """Twin of the V-cycle with the fine-level Dirichlet mask (``l1_jacobi`` / ``stencil_residual`` / ``prolong_add``
    with ``mask``): cells outside the pressure set keep a zero correction and carry no equation."""
    ijk, A, nb, parent = hier[level]
    l1 = np.sum(np.abs(A), axis=1)
    m = mask if level == 0 else np.ones(len(b), dtype=bool)

    def smooth(x, sweeps):
        for _ in range(sweeps):
            x = x + np.where(l1 > 0, (b - stencil_matvec(A, nb, x)) / np.where(l1 > 0, l1, 1.0), 0.0)
            x = np.where(m, x, 0.0)
        return x

    x = np.zeros(len(b))
    if level == len(hier) - 1:
        return smooth(x, STENCIL_WIDTH)
    x = smooth(x, 1)
    r = np.where(m, b - stencil_matvec(A, nb, x), 0.0)
    bc = np.zeros(len(hier[level + 1][0]))
    np.add.at(bc, parent, r)
    xc = vcycle_dirichlet(hier, bc, mask, level + 1)
    x = np.where(m, x + xc[parent], x)
    return smooth(x, 1)


def free_surface_problem(n, nz, sep, slack):
    """Column whose top ``sep`` layers separate (zero pressure, positive slack): the projected LCP solution is the
    hydrostatic pressure of the lower layers and zero above (a free surface)."""
    cells, rows, inv_mass, normals = column_model(n, nz)
    A, nb = assemble_fine_stencil(cells, rows, inv_mass, normals)
    k = cells[:, 2]
    p_true = np.where(k < nz - sep, (nz - sep - k - 0.5).astype(float), 0.0)
    ap = stencil_matvec(A, nb, p_true)
    f = ap - np.where(k >= nz - sep, slack * np.max(np.abs(ap)), 0.0)
    hier = build_hierarchy(cells, A, nb, int(np.ceil(np.log2(max(n, nz)))) + 1)
    return A, nb, f, p_true, hier


def solve_free_surface(n, nz, sep, slack, dirichlet, batch=10, budget=60):
    """Mid-batch schedule; returns the relative pressure error and the dual-energy change of every correction."""
    A, nb, f, p_true, hier = free_surface_problem(n, nz, sep, slack)

    def energy(p):
        return 0.5 * p @ stencil_matvec(A, nb, p) - f @ p

    p = np.zeros(len(f))
    changes, outside = [], []
    sweeps = 0
    while sweeps < budget:
        for k in range(batch):
            if k == batch // 2:
                r = f - stencil_matvec(A, nb, p)
                in_set = (p > 0.0) | (r > 0.0)
                r_set = np.where(in_set, r, 0.0)
                e = vcycle_dirichlet(hier, r_set, in_set) if dirichlet else vcycle(hier, r_set)
                re, eae = float(r_set @ e), float(e @ stencil_matvec(A, nb, e))
                if re > 0.0 and eae > 0.0:
                    p_new = p + (re / eae) * e
                    changes.append(energy(p_new) - energy(p))
                    outside.append(float(np.max(np.abs(e[~in_set]), initial=0.0)))
                    p = p_new
            p = pgs_sweep(A, nb, p, f)
            sweeps += 1
    return float(np.linalg.norm(p - p_true) / np.linalg.norm(p_true)), changes, outside


class TestFreeSurfaceDirichletCorrection(unittest.TestCase):
    CASES = ((2, 12, 3, 0.5), (2, 12, 4, 1.0), (3, 16, 5, 0.3))

    def test_dirichlet_correction_is_monotone_and_converges(self):
        for n, nz, sep, slack in self.CASES:
            err, changes, outside = solve_free_surface(n, nz, sep, slack, dirichlet=True)
            # separating cells keep zero pressure; every correction lowers the true dual energy
            self.assertEqual(max(outside), 0.0)
            self.assertLessEqual(max(changes), 1e-10 * max(abs(c) for c in changes))
            self.assertLess(err, 1e-4)
            A, nb, f, p_true, _ = free_surface_problem(n, nz, sep, slack)
            p = np.zeros(len(f))
            for _ in range(60):
                p = pgs_sweep(A, nb, p, f)
            self.assertLess(err, 1e-2 * float(np.linalg.norm(p - p_true) / np.linalg.norm(p_true)))

    def test_unmasked_correction_acts_as_a_rigid_lid(self):
        # v1.3 R2 behaviour: zero residual but free unknowns at the separating cells = a lid on the free surface;
        # the step adds pressure there and raises the true energy (M3-04 slosh damped to 0.14-0.84 Hz vs 1.18 Hz)
        for n, nz, sep, slack in self.CASES:
            err, changes, outside = solve_free_surface(n, nz, sep, slack, dirichlet=False)
            self.assertGreater(max(outside), 0.0)
            self.assertGreater(max(changes), 0.0)
            err_d, _, _ = solve_free_surface(n, nz, sep, slack, dirichlet=True)
            self.assertGreater(err, 100.0 * err_d)


def fixed(x):
    """Twin of phase_fraction_idp._fixed: float32 contribution scaled by 2^32 (exact) and rounded to int64."""
    return np.round(np.float32(x).astype(np.float64) * FIXED_ONE).astype(np.int64)


class TestDeterministicCellSums(unittest.TestCase):
    def test_fixed_point_sums_do_not_depend_on_the_order(self):
        rng = np.random.default_rng(11)
        # B-spline volume-fraction contributions of ~200 particles to one cell (float32, like the kernel inputs)
        contrib = (rng.uniform(0.0, 1.0, 200) ** 3 * 0.125).astype(np.float32)
        float_sums, fixed_sums = set(), set()
        for _ in range(50):
            order = rng.permutation(len(contrib))
            s = np.float32(0.0)
            for c in contrib[order]:
                s = np.float32(s + c)  # float32 atomics: the result depends on the order
            float_sums.add(float(s))
            fixed_sums.add(int(np.sum(fixed(contrib[order]))))
        self.assertGreater(len(float_sums), 1)
        self.assertEqual(len(fixed_sums), 1)
        exact = float(np.sum(contrib.astype(np.float64)))
        got = next(iter(fixed_sums)) / FIXED_ONE
        # each contribution is converted exactly or to within 2^-33: the sum is exact to n 2^-33
        self.assertLessEqual(abs(got - exact), len(contrib) * 2.0**-33)

    def test_range_covers_cell_sums(self):
        # 27 neighbours x a dense packing of at most 8 particles per cell, volume fraction <= 1 each: far below 2^31
        self.assertLess(27 * 8 * 1.0 * FIXED_ONE, 2.0**63)
        self.assertEqual(int(fixed(1.0)), 2**32)
        self.assertEqual(int(fixed(-0.5)), -(2**31))


if __name__ == "__main__":
    unittest.main()
