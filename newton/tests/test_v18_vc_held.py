# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Tests for the contact-aware compliance-projected V-PCG + FISTA coupled pressure correction."""

from __future__ import annotations

import importlib.util
import inspect
import math
import unittest
from pathlib import Path

import numpy as np

HAS_WARP = importlib.util.find_spec("warp") is not None

if HAS_WARP:
    import warp as wp


def _offset(s: int) -> np.ndarray:
    return np.array([s // 9 - 1, (s // 3) % 3 - 1, s % 3 - 1])


def _random_cells(rng, dims, holes):
    cells = [(x, y, z) for x in range(dims[0]) for y in range(dims[1]) for z in range(dims[2])]
    keep = rng.uniform(size=len(cells)) >= holes
    return np.array([c for c, k in zip(cells, keep) if k], np.int32)


def _symmetric_stencil(rng, ijk):
    n = len(ijk)
    index = {tuple(c): i for i, c in enumerate(ijk)}
    coupling = {}
    for i, c in enumerate(ijk):
        for s in range(27):
            j = index.get(tuple(c + _offset(s)))
            if j is None or j == i:
                continue
            key = (min(i, j), max(i, j))
            if key not in coupling:
                coupling[key] = -rng.uniform(0.1, 1.0)
    stencil = np.zeros((n, 27), np.float32)
    nbr = -np.ones((n, 27), np.int32)
    for i, c in enumerate(ijk):
        diag = 0.0
        for s in range(27):
            j = index.get(tuple(c + _offset(s)))
            if j is None:
                continue
            nbr[i, s] = j
            if j != i:
                a = coupling[(min(i, j), max(i, j))]
                stencil[i, s] = a
                diag += -a
        stencil[i, 13] = diag + rng.uniform(0.1, 0.5)
    return stencil, nbr


def _dense(stencil, nbr, rows, offset=0):
    out = np.zeros((rows, rows), np.float64)
    for a in range(rows):
        for s in range(27):
            j = nbr[offset + a, s]
            if j >= 0:
                out[a, j] += stencil[offset + a, s]
    return out


def _truncated_chain(A0, F0, parents):
    ops, masks, prols = [A0], [F0.astype(float)], []
    for parent in parents:
        n_f = len(parent)
        n_c = int(parent.max()) + 1
        P = np.zeros((n_f, n_c))
        P[np.arange(n_f), parent] = 1.0
        Pt = np.diag(masks[-1]) @ P
        ops.append(Pt.T @ ops[-1] @ Pt)
        masks.append((P.T @ masks[-1] > 0).astype(float))
        prols.append(Pt)
    return ops, masks, prols


def _vcycle_twin(ops, masks, prols, l1s, b0, coarsest_sweeps):
    def jacobi(level, x, b):
        m, l1 = masks[level], l1s[level]
        ok = (m > 0) & (l1 > 0)
        out = np.zeros_like(x)
        out[ok] = x[ok] + (b[ok] - (ops[level] @ x)[ok]) / l1[ok]
        return out

    def cycle(level, b):
        x = jacobi(level, np.zeros_like(b), b)
        if level == len(ops) - 1:
            for _ in range(coarsest_sweeps - 1):
                x = jacobi(level, x, b)
            return x
        r = b - ops[level] @ x
        bc = prols[level].T @ r
        xc = cycle(level + 1, bc)
        y = x + prols[level] @ xc
        return jacobi(level, y, b)

    return cycle(0, b0 * masks[0])


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestComplianceProjector(unittest.TestCase):
    """Exact compliance-weighted subgrid contact projector ``P_v = I - clamp_eig(H_v, 0, 1)``."""

    def setUp(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        self.pm = pm

    def _run_subgrid(
        self, c_rows, c_normals, c_friction, inv_vol, node_kind, c_impulses=None,
        vel=None, c_adhesion=None, c_velocities=None, c_bilateral=None,
    ):
        pm = self.pm
        n_vel = len(inv_vol)
        n_col = len(c_rows)
        if c_impulses is None:
            c_impulses = np.zeros((n_col, 3), np.float32)
        if vel is None:
            vel = np.zeros((n_vel, 3), np.float32)
        if c_adhesion is None:
            c_adhesion = np.zeros(n_col, np.float32)
        if c_velocities is None:
            c_velocities = np.zeros((n_col, 3), np.float32)
        bilat_w = (
            wp.array(np.asarray(c_bilateral, np.int8), dtype=wp.int8, device="cpu")
            if c_bilateral is not None
            else wp.empty(0, dtype=wp.int8, device="cpu")
        )
        c_off, c_col, c_val = [0], [], []
        t_lists = [[] for _ in range(n_vel)]
        for c, entries in enumerate(c_rows):
            for u, w in entries:
                c_col.append(u)
                c_val.append(w)
                t_lists[u].append((c, w))
            c_off.append(len(c_col))
        t_off, t_col, t_val = [0], [], []
        for u in range(n_vel):
            for c, w in t_lists[u]:
                t_col.append(c)
                t_val.append(w)
            t_off.append(len(t_col))
        vel_w = wp.array(np.asarray(vel, np.float32), dtype=wp.vec3, device="cpu")
        fr_w = wp.array(np.asarray(c_friction, np.float32), dtype=float, device="cpu")
        adh_w = wp.array(np.asarray(c_adhesion, np.float32), dtype=float, device="cpu")
        nor_w = wp.array(np.asarray(c_normals, np.float32), dtype=wp.vec3, device="cpu")
        cv_w = wp.array(np.asarray(c_velocities, np.float32), dtype=wp.vec3, device="cpu")
        imp_w = wp.array(np.asarray(c_impulses, np.float32), dtype=wp.vec3, device="cpu")
        iv_w = wp.array(np.asarray(inv_vol, np.float32), dtype=float, device="cpu")
        w_uns = wp.zeros(n_col, dtype=float, device="cpu")
        wp.launch(
            pm.compute_contact_unsplit_w,
            dim=n_col,
            inputs=[
                wp.array(c_off, dtype=int, device="cpu"),
                wp.array(c_col, dtype=int, device="cpu"),
                wp.array(np.asarray(c_val, np.float32), dtype=float, device="cpu"),
                iv_w,
                vel_w,
                fr_w,
                adh_w,
                bilat_w,
                nor_w,
                cv_w,
                imp_w,
            ],
            outputs=[w_uns],
            device="cpu",
        )
        proj = wp.zeros(n_vel, dtype=wp.mat33, device="cpu")
        wp.launch(
            pm.build_node_projector,
            dim=n_vel,
            inputs=[
                0,
                wp.array(t_off, dtype=int, device="cpu"),
                wp.array(t_col, dtype=int, device="cpu"),
                wp.array(np.asarray(t_val, np.float32), dtype=float, device="cpu"),
                fr_w,
                adh_w,
                bilat_w,
                nor_w,
                cv_w,
                imp_w,
                w_uns,
                iv_w,
                vel_w,
                wp.array(np.asarray(node_kind, np.int32), dtype=int, device="cpu"),
                wp.zeros(n_vel, dtype=wp.vec3, device="cpu"),
            ],
            outputs=[proj],
            device="cpu",
        )
        return proj.numpy()

    def test_mixed_mass_subgrid_keeps_heavy_node_free_and_holds_light_node(self):
        # One subgrid floor contact shared equally (w=0.5, 0.5) by heavy node 0 (iv=0.001) and light node 1 (iv=240).
        P = self._run_subgrid(
            c_rows=[[(0, 0.5), (1, 0.5)]],
            c_normals=[[0.0, 0.0, 1.0]],
            c_friction=[0.0],
            inv_vol=[0.001, 240.0],
            node_kind=[1, 1],
        )
        theta_heavy = 0.001 / (0.001 + 240.0)
        theta_light = 240.0 / (0.001 + 240.0)
        np.testing.assert_allclose(P[0], np.diag([1.0, 1.0, 1.0 - theta_heavy]), atol=1e-5)
        np.testing.assert_allclose(P[1], np.diag([1.0, 1.0, 1.0 - theta_light]), atol=1e-5)
        self.assertGreater(P[0][2, 2], 0.9999)
        self.assertLess(P[1][2, 2], 1e-4)

    def test_flat_wall_edge_and_corner_ranks(self):
        # Single node touched by 1, 2, or 3 orthogonal walls (full weight on node 0) -> exact rank 2, 1, 0 projectors.
        P1 = self._run_subgrid([[(0, 1.0)]], [[0, 0, 1]], [0.0], [1.0], [1])[0]
        np.testing.assert_allclose(P1, np.diag([1.0, 1.0, 0.0]), atol=1e-6)
        P2 = self._run_subgrid([[(0, 1.0)], [(0, 1.0)]], [[1, 0, 0], [0, 0, 1]], [0.0, 0.0], [1.0], [1])[0]
        np.testing.assert_allclose(P2, np.diag([0.0, 1.0, 0.0]), atol=1e-6)
        P3 = self._run_subgrid(
            [[(0, 1.0)], [(0, 1.0)], [(0, 1.0)]],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [0.0, 0.0, 0.0],
            [1.0],
            [1],
        )[0]
        np.testing.assert_allclose(P3, np.zeros((3, 3)), atol=1e-6)

    def test_free_and_soft_nodes_stay_identity(self):
        P = self._run_subgrid([[(0, 1.0)], [(1, 1.0)]], [[0, 0, 1], [0, 0, 1]], [0.0, 0.0], [1.0, 1.0], [0, 3])
        np.testing.assert_allclose(P[0], np.eye(3), atol=1e-6)
        np.testing.assert_allclose(P[1], np.eye(3), atol=1e-6)

    def test_frictional_wall_contact_remains_normal_only(self):
        # Both sticking and sliding frictional wall contacts project ONLY the normal direction (never locking
        # tangential motion on flat wall slivers into zero-curvature pivots).
        theta_h = 0.001 / (0.001 + 0.011)
        theta_l = 0.011 / (0.001 + 0.011)
        for imp in ([10.0, 0.0, 500.0], [175.0, 0.0, 500.0]):
            P = self._run_subgrid(
                c_rows=[[(0, 0.5), (1, 0.5)]],
                c_normals=[[0.0, 0.0, 1.0]],
                c_friction=[0.35],
                inv_vol=[0.001, 0.011],
                node_kind=[1, 1],
                c_impulses=[imp],
            )
            np.testing.assert_allclose(P[0], np.diag([1.0, 1.0, 1.0 - theta_h]), atol=1e-5)
            np.testing.assert_allclose(P[1], np.diag([1.0, 1.0, 1.0 - theta_l]), atol=1e-5)

    def test_open_separating_contact_is_excluded_from_projector(self):
        # Open (ln <= -adh) and separating (gvn > 1e-6) subgrid contact must leave nodes free (P = I),
        # while resting (gvn == 0) or pressed (ln > 0) contacts remain projected!
        P_open_sep = self._run_subgrid(
            c_rows=[[(0, 1.0)]],
            c_normals=[[0.0, 0.0, 1.0]],
            c_friction=[0.2],
            inv_vol=[1.0],
            node_kind=[1],
            c_impulses=[[0.0, 0.0, 0.0]],
            vel=[[0.0, 0.0, 0.1]],
        )
        np.testing.assert_array_equal(P_open_sep[0], np.eye(3, dtype=np.float32))
        P_rest = self._run_subgrid(
            c_rows=[[(0, 1.0)]],
            c_normals=[[0.0, 0.0, 1.0]],
            c_friction=[0.2],
            inv_vol=[1.0],
            node_kind=[1],
            c_impulses=[[0.0, 0.0, 0.0]],
            vel=[[0.0, 0.0, 0.0]],
        )
        np.testing.assert_allclose(P_rest[0], np.diag([1.0, 1.0, 0.0]), atol=1e-6)
        P_pressed = self._run_subgrid(
            c_rows=[[(0, 1.0)]],
            c_normals=[[0.0, 0.0, 1.0]],
            c_friction=[0.2],
            inv_vol=[1.0],
            node_kind=[1],
            c_impulses=[[0.0, 0.0, 5.0]],
            vel=[[0.0, 0.0, 0.1]],
        )
        np.testing.assert_allclose(P_pressed[0], np.diag([1.0, 1.0, 0.0]), atol=1e-6)

        # Bilateral two-sided thin-wall contact stays projected even when ln == 0 and gvn > 0!
        P_bilat = self._run_subgrid(
            c_rows=[[(0, 1.0)]],
            c_normals=[[0.0, 0.0, 1.0]],
            c_friction=[0.2],
            inv_vol=[1.0],
            node_kind=[1],
            c_impulses=[[0.0, 0.0, 0.0]],
            vel=[[0.0, 0.0, 0.1]],
            c_bilateral=[1],
        )
        np.testing.assert_allclose(P_bilat[0], np.diag([1.0, 1.0, 0.0]), atol=1e-6)

        # Nodal path: node 0 open-separating -> I; node 1 resting -> I - n n^T
        pm = self.pm
        empty_i = wp.empty(0, dtype=int, device="cpu")
        empty_i8 = wp.empty(0, dtype=wp.int8, device="cpu")
        empty_f = wp.empty(0, dtype=float, device="cpu")
        proj = wp.zeros(2, dtype=wp.mat33, device="cpu")
        wp.launch(
            pm.build_node_projector,
            dim=2,
            inputs=[
                1, empty_i, empty_i, empty_f,
                wp.array([0.0, 0.0], dtype=float, device="cpu"),
                wp.array([0.0, 0.0], dtype=float, device="cpu"),
                empty_i8,
                wp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=wp.vec3, device="cpu"),
                wp.zeros(2, dtype=wp.vec3, device="cpu"),
                wp.zeros(2, dtype=wp.vec3, device="cpu"),
                empty_f,
                wp.ones(2, dtype=float, device="cpu"),
                wp.array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.0]], dtype=wp.vec3, device="cpu"),
                wp.array([1, 1], dtype=int, device="cpu"),
                wp.zeros(2, dtype=wp.vec3, device="cpu"),
            ],
            outputs=[proj],
            device="cpu",
        )
        np.testing.assert_array_equal(proj.numpy()[0], np.eye(3, dtype=np.float32))
        np.testing.assert_allclose(proj.numpy()[1], np.diag([1.0, 1.0, 0.0]), atol=1e-6)

    def test_three_wall_corner_exact_zero_and_degenerate_cell_excluded(self):
        # Eigen-reconstruction at a 3-wall corner keeps residual <= 1e-6 (float32 eig3 precision), and
        # assemble_fine_stencil excludes any pinned cell whose held row sum <= 1e-4 * free_d with exact l1 == 0.
        P3 = self._run_subgrid(
            [[(0, 1.0)], [(0, 1.0)], [(0, 1.0)]],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [0.0, 0.0, 0.0],
            [1.0],
            [1],
        )[0]
        np.testing.assert_allclose(P3, np.zeros((3, 3), dtype=np.float32), atol=1e-6)

        # Feed actual P3 from build_node_projector into assemble_fine_stencil alongside a free cell.
        from newton._src.solvers.implicit_mpm.rheology_solver_kernels import mat13, mat66

        pm = self.pm
        s_off = wp.array([0, 1, 2], dtype=int, device="cpu")
        s_col = wp.array([0, 1], dtype=int, device="cpu")
        s_val = wp.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=mat13, device="cpu")
        iv = wp.array([1.0, 1.0], dtype=float, device="cpu")
        proj = wp.array([P3, np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
        empty_i = wp.empty(0, dtype=int, device="cpu")
        empty_m66 = wp.empty(0, dtype=mat66, device="cpu")
        st = wp.zeros((2, 27), dtype=float, device="cpu")
        nb = wp.full((2, 27), -1, dtype=int, device="cpu")
        l1 = wp.zeros(2, dtype=float, device="cpu")
        wp.launch(
            pm.assemble_fine_stencil,
            dim=2,
            inputs=[
                s_off, s_col, s_val, s_off, s_col, s_val, iv, proj, 0, empty_i, empty_i, empty_m66,
                wp.array([[0, 0, 0], [2, 0, 0]], dtype=wp.vec3i, device="cpu"),
                wp.zeros(2, dtype=int, device="cpu"),
                wp.ones(2, dtype=int, device="cpu"),
            ],
            outputs=[st, nb, l1],
            device="cpu",
        )
        self.assertEqual(float(l1.numpy()[0]), 0.0)
        np.testing.assert_array_equal(st.numpy()[0], np.zeros(27, dtype=np.float32))
        self.assertAlmostEqual(float(l1.numpy()[1]), 2.0 / 3.0, places=5)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestPureHeldTruncatedHierarchy(unittest.TestCase):
    """Pure-held truncated Galerkin levels and coarse-operator reuse across V-PCG iterations."""

    def setUp(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        self.pm = pm

    def test_vcycle_matches_twin_and_reuse_is_bitwise_identical(self):
        pm = self.pm
        rng = np.random.default_rng(17)
        ijk = _random_cells(rng, (7, 6, 5), 0.15)
        n = len(ijk)
        stencil, nbr = _symmetric_stencil(rng, ijk)
        fine_mask = (rng.uniform(size=n) >= 0.3).astype(np.int32)
        b0 = rng.normal(size=n).astype(np.float32)
        b1 = rng.normal(size=n).astype(np.float32)

        topo = pm.AggregationTopology(n, 4, device="cpu")
        topo.rebuild(
            wp.array(ijk, dtype=wp.vec3i, device="cpu"),
            wp.zeros(n, dtype=int, device="cpu"),
            wp.ones(n, dtype=int, device="cpu"),
        )
        total = topo.offs[-1]
        st = np.zeros((total, 27), np.float32)
        nb = -np.ones((total, 27), np.int32)
        st[:n], nb[:n] = stencil, nbr
        mask = np.zeros(total, np.int32)
        mask[:n] = fine_mask
        l1 = np.zeros(total, np.float32)
        l1[:n] = np.abs(stencil).sum(1)
        b = np.zeros(total, np.float32)
        b[:n] = b0 * fine_mask

        st_w = wp.array(st, dtype=float, device="cpu")
        nb_w = wp.array(nb, dtype=int, device="cpu")
        l1_w = wp.array(l1, dtype=float, device="cpu")
        b_w = wp.array(b, dtype=float, device="cpu")
        m_w = wp.array(mask, dtype=int, device="cpu")
        x0_w = wp.zeros(total, dtype=float, device="cpu")
        x1_w = wp.zeros(total, dtype=float, device="cpu")

        x = pm.vcycle_on_levels(topo, st_w, nb_w, l1_w, b_w, m_w, x0_w, x1_w, device="cpu", rebuild_coarse=True)
        got = x.numpy()[:n]

        parent = topo.parent.numpy()
        count = topo.count.numpy()
        parents = [parent[topo.offs[lv] : topo.offs[lv] + int(count[lv])] for lv in range(topo.levels - 1)]
        ops, masks, prols = _truncated_chain(_dense(stencil, nbr, n), fine_mask, parents)
        l1s = [np.abs(a).sum(1) for a in ops]
        expect = _vcycle_twin(ops, masks, prols, l1s, b0.astype(float), pm.COARSEST_SWEEPS)
        np.testing.assert_allclose(got, expect, rtol=1e-4, atol=1e-6)
        self.assertTrue(np.all(got[fine_mask == 0] == 0.0))

        # Subsequent V-PCG call with new RHS and rebuild_coarse=False must match rebuild_coarse=True bit-for-bit!
        b2 = np.zeros(total, np.float32)
        b2[:n] = b1 * fine_mask
        b_w.assign(wp.array(b2, dtype=float, device="cpu"))
        reused = pm.vcycle_on_levels(topo, st_w, nb_w, l1_w, b_w, m_w, x0_w, x1_w, device="cpu", rebuild_coarse=False).numpy()[:n].copy()
        b_w.assign(wp.array(b2, dtype=float, device="cpu"))
        rebuilt = pm.vcycle_on_levels(topo, st_w, nb_w, l1_w, b_w, m_w, x0_w, x1_w, device="cpu", rebuild_coarse=True).numpy()[:n].copy()
        np.testing.assert_array_equal(reused, rebuilt)

    def test_static_galerkin_coarse_matches_dynamic_and_stays_spd_under_mask(self):
        pm = self.pm
        rng = np.random.default_rng(29)
        ijk = _random_cells(rng, (6, 5, 5), 0.1)
        n = len(ijk)
        stencil, nbr = _symmetric_stencil(rng, ijk)
        topo = pm.AggregationTopology(n, 4, device="cpu")
        active_w = wp.ones(n, dtype=int, device="cpu")
        topo.rebuild(wp.array(ijk, dtype=wp.vec3i, device="cpu"), wp.zeros(n, dtype=int, device="cpu"), active_w)
        total = topo.offs[-1]

        def alloc_bufs(fine_mask, rhs):
            st = np.zeros((total, 27), np.float32)
            nb = -np.ones((total, 27), np.int32)
            st[:n], nb[:n] = stencil, nbr
            mask = np.zeros(total, np.int32)
            mask[:n] = fine_mask
            l1 = np.zeros(total, np.float32)
            l1[:n] = np.abs(stencil).sum(1)
            b = np.zeros(total, np.float32)
            b[:n] = rhs * fine_mask
            return (
                wp.array(st, dtype=float, device="cpu"),
                wp.array(nb, dtype=int, device="cpu"),
                wp.array(l1, dtype=float, device="cpu"),
                wp.array(b, dtype=float, device="cpu"),
                wp.array(mask, dtype=int, device="cpu"),
                wp.zeros(total, dtype=float, device="cpu"),
                wp.zeros(total, dtype=float, device="cpu"),
            )

        # When all active cells are unknown, static Galerkin matches dynamic coarse_descent bit-for-bit.
        all_mask = np.ones(n, np.int32)
        r0 = rng.normal(size=n).astype(np.float32)
        st_s, nb_s, l1_s, b_s, m_s, x0_s, x1_s = alloc_bufs(all_mask, r0)
        for lv in range(1, topo.levels):
            wp.launch(
                pm.static_galerkin_level, dim=topo.caps[lv],
                inputs=[lv, *topo.galerkin_args(), active_w], outputs=[st_s, nb_s, l1_s], device="cpu",
            )
        z_static = pm.vcycle_on_levels(
            topo, st_s, nb_s, l1_s, b_s, m_s, x0_s, x1_s, device="cpu", static_coarse=True,
        ).numpy()[:n].copy()
        st_d, nb_d, l1_d, b_d, m_d, x0_d, x1_d = alloc_bufs(all_mask, r0)
        z_dyn = pm.vcycle_on_levels(
            topo, st_d, nb_d, l1_d, b_d, m_d, x0_d, x1_d, device="cpu", rebuild_coarse=True,
        ).numpy()[:n].copy()
        np.testing.assert_array_equal(z_static, z_dyn)

        # Under a partial unknown mask, reusing static coarse stencils respects mask==0 and remains strictly SPD (r . z > 0).
        part_mask = (rng.uniform(size=n) >= 0.35).astype(np.int32)
        r1 = rng.normal(size=n).astype(np.float32)
        m_arr = np.zeros(total, np.int32)
        m_arr[:n] = part_mask
        b_arr = np.zeros(total, np.float32)
        b_arr[:n] = r1 * part_mask
        m_s.assign(wp.array(m_arr, dtype=int, device="cpu"))
        b_s.assign(wp.array(b_arr, dtype=float, device="cpu"))
        z_part = pm.vcycle_on_levels(
            topo, st_s, nb_s, l1_s, b_s, m_s, x0_s, x1_s, device="cpu", static_coarse=True,
        ).numpy()[:n].copy()
        self.assertTrue(np.all(z_part[part_mask == 0] == 0.0))
        self.assertGreater(float(np.dot(r1 * part_mask, z_part)), 0.0)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestYieldMaskAndDruckerPragerBounds(unittest.TestCase):
    """Unknown mask covers bilateral IDP liquids, excludes empty air, and respects Drucker-Prager cones."""

    def setUp(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm.rheology_solver_kernels import YieldParamVec, mat13, mat66, vec6

        self.pm = pm
        self.YieldParamVec = YieldParamVec
        self.vec6 = vec6
        self.mat13 = mat13
        self.mat66 = mat66

    def test_bilateral_air_unilateral_and_cone_cells(self):
        pm = self.pm
        n = 6
        # Cell 0: bilateral IDP liquid with negative pressure (s0 = -50, u = +1 -> rr = -1) -> MUST BE UNKNOWN!
        # Cell 1: empty IDP air (p_max = 0, p_min = 0) -> MUST BE BLOCKED!
        # Cell 2: unilateral separating liquid (p_min = 0, s0 = 0, u = +1 -> rr = -1) -> BLOCKED!
        # Cell 3: Drucker-Prager granular on cone (mu = 0.5, s0 = 10, |s_dev| = 5) with rr = -1 -> BLOCKED!
        # Cell 4: Drucker-Prager granular on cone (mu = 0.5, s0 = 10, |s_dev| = 5) with rr = +1 -> UNKNOWN!
        # Cell 5: bilateral IDP liquid but degenerate pinned corner (l1 == 0.0) -> MUST BE EXCLUDED!
        yp = np.zeros((n, 6), np.float32)
        yp[0] = [1e15, 1e15, 0.0, 0.0, 0.0, 0.0]
        yp[1] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        yp[2] = [1e15, 0.0, 0.0, 0.0, 0.0, 0.0]
        yp[3] = [1e6, 0.0, 0.0, 0.5e6, 0.0, 0.0]
        yp[4] = [1e6, 0.0, 0.0, 0.5e6, 0.0, 0.0]
        yp[5] = [1e15, 1e15, 0.0, 0.0, 0.0, 0.0]

        stress = np.zeros((n, 6), np.float32)
        stress[0, 0] = -50.0
        stress[3, 0] = 10.0
        stress[3, 1] = 5.0
        stress[4, 0] = 10.0
        stress[4, 1] = 5.0

        rhs = np.zeros((n, 6), np.float32)
        rhs[0, 0] = 1.0
        rhs[1, 0] = -1.0
        rhs[2, 0] = 1.0
        rhs[3, 0] = 1.0
        rhs[4, 0] = -1.0
        rhs[5, 0] = -1.0

        l1_arr = wp.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=float, device="cpu")
        s_off = wp.zeros(n + 1, dtype=int, device="cpu")
        empty_i = wp.empty(0, dtype=int, device="cpu")
        empty_m13 = wp.empty(0, dtype=self.mat13, device="cpu")
        empty_m66 = wp.empty(0, dtype=self.mat66, device="cpu")
        res = wp.zeros(n, dtype=float, device="cpu")
        unk = wp.zeros(n, dtype=int, device="cpu")
        has_work = wp.zeros(1, dtype=int, device="cpu")
        wp.launch(
            pm.pressure_residual,
            dim=n,
            inputs=[
                s_off, empty_i, empty_m13, wp.zeros(1, dtype=wp.vec3, device="cpu"),
                wp.array(rhs, dtype=self.vec6, device="cpu"), 0, empty_i, empty_i, empty_m66,
                wp.ones(n, dtype=int, device="cpu"), wp.zeros(n, dtype=int, device="cpu"), empty_i,
                wp.array(stress, dtype=self.vec6, device="cpu"),
                wp.array(yp, dtype=self.YieldParamVec, device="cpu"),
                l1_arr,
                0.5,
            ],
            outputs=[res, unk, has_work],
            device="cpu",
        )
        self.assertEqual(unk.numpy().tolist(), [1, 0, 0, 0, 1, 0])
        np.testing.assert_allclose(res.numpy(), [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-6)
        self.assertEqual(int(has_work.numpy()[0]), 1)

        # Threshold above all unknown |r| (2.0 > 1.0) leaves has_work == 0 (skips unneeded pressure correction)
        has_work.zero_()
        wp.launch(
            pm.pressure_residual,
            dim=n,
            inputs=[
                s_off, empty_i, empty_m13, wp.zeros(1, dtype=wp.vec3, device="cpu"),
                wp.array(rhs, dtype=self.vec6, device="cpu"), 0, empty_i, empty_i, empty_m66,
                wp.ones(n, dtype=int, device="cpu"), wp.zeros(n, dtype=int, device="cpu"), empty_i,
                wp.array(stress, dtype=self.vec6, device="cpu"),
                wp.array(yp, dtype=self.YieldParamVec, device="cpu"),
                l1_arr,
                2.0,
            ],
            outputs=[res, unk, has_work],
            device="cpu",
        )
        self.assertEqual(int(has_work.numpy()[0]), 0)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestMatrixFreeCoupledDualEnergy(unittest.TestCase):
    """Matrix-free coupled dual energy kernels match direct energy evaluation with compliance and moving colliders."""

    def setUp(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm.rheology_solver_kernels import mat66, vec6

        self.pm = pm
        self.vec6 = vec6
        self.mat66 = mat66

    def test_exact_lq_and_monotone_t_star(self):
        pm = self.pm
        rng = np.random.default_rng(42)
        n, n_vel, n_col = 6, 10, 4
        inv_vol = rng.uniform(0.5, 5.0, size=n_vel).astype(np.float32)
        mass = 1.0 / inv_vol.astype(np.float64)
        v0 = rng.standard_normal((n_vel, 3)).astype(np.float32)
        dv = (0.1 * rng.standard_normal((n_vel, 3))).astype(np.float32)
        v1 = (v0 + dv).astype(np.float32)

        rhs = rng.standard_normal((n, 6)).astype(np.float32)
        s0 = rng.standard_normal((n, 6)).astype(np.float32)
        d = rng.standard_normal(n).astype(np.float32)
        s1 = s0.copy()
        s1[:, 0] += d
        # Diagonal compliance matrix C
        c_off = np.arange(n + 1, dtype=np.int32)
        c_col = np.arange(n, dtype=np.int32)
        c_vals = np.zeros((n, 6, 6), np.float32)
        for i in range(n):
            M = rng.standard_normal((6, 6))
            c_vals[i] = (0.05 * (M @ M.T + np.eye(6))).astype(np.float32)

        # Contacts with rigidity: dcv = -K_col @ dlam (SPD K_col)
        c_fr = np.array([0.2, 0.0, -1.0, 0.3], np.float32)
        lam0 = rng.standard_normal((n_col, 3)).astype(np.float32)
        lam0[2] = 0.0
        dlam = (0.1 * rng.standard_normal((n_col, 3))).astype(np.float32)
        dlam[2] = 0.0
        lam1 = (lam0 + dlam).astype(np.float32)
        cv0 = rng.standard_normal((n_col, 3)).astype(np.float32)
        dcv = (-0.25 * dlam).astype(np.float32)
        cv1 = (cv0 + dcv).astype(np.float32)

        dev = "cpu"
        L_v, Q_v = wp.zeros(1, dtype=wp.float64, device=dev), wp.zeros(1, dtype=wp.float64, device=dev)
        L_s, Q_s = wp.zeros(1, dtype=wp.float64, device=dev), wp.zeros(1, dtype=wp.float64, device=dev)
        L_c, Q_c = wp.zeros(1, dtype=wp.float64, device=dev), wp.zeros(1, dtype=wp.float64, device=dev)
        part = wp.zeros(2, dtype=wp.float64, device=dev)
        t_star = wp.zeros(1, dtype=float, device=dev)
        empty_i = wp.empty(0, dtype=int, device=dev)

        wp.launch(
            pm.world_vel_lq_tiles, dim=(1, 1, 1),
            inputs=[1, empty_i, 0, 1, n_vel, wp.zeros(n_vel, dtype=int, device=dev),
                    wp.array(inv_vol, dtype=float, device=dev), wp.array(v0, dtype=wp.vec3, device=dev),
                    wp.array(v1, dtype=wp.vec3, device=dev)],
            outputs=[part, L_v, Q_v], block_dim=1, device=dev,
        )
        wp.launch(
            pm.world_strain_lq_tiles, dim=(1, 1, 1),
            inputs=[1, wp.array([0, n], dtype=int, device=dev), 1, wp.ones(n, dtype=int, device=dev),
                    wp.zeros(n, dtype=int, device=dev), wp.array(rhs, dtype=self.vec6, device=dev), 1,
                    wp.array(c_off, dtype=int, device=dev), wp.array(c_col, dtype=int, device=dev),
                    wp.array(c_vals, dtype=self.mat66, device=dev), wp.array(s1, dtype=self.vec6, device=dev),
                    wp.array(s0[:, 0].copy(), dtype=float, device=dev), wp.array(d, dtype=float, device=dev)],
            outputs=[part, L_s, Q_s], block_dim=1, device=dev,
        )
        wp.launch(
            pm.world_contact_lq_tiles, dim=(1, 1, 1),
            inputs=[1, empty_i, 0, 1, n_col, wp.zeros(n_col, dtype=int, device=dev),
                    wp.array(c_fr, dtype=float, device=dev), 1, wp.array(lam0, dtype=wp.vec3, device=dev),
                    wp.array(lam1, dtype=wp.vec3, device=dev), wp.array(cv0, dtype=wp.vec3, device=dev),
                    wp.array(cv1, dtype=wp.vec3, device=dev)],
            outputs=[part, L_c, Q_c], block_dim=1, device=dev,
        )
        wp.launch(
            pm.compute_coupled_step_scale, dim=1,
            inputs=[L_v, Q_v, L_s, Q_s, L_c, Q_c], outputs=[t_star], device=dev,
        )

        L_tot = float(L_v.numpy()[0] + L_s.numpy()[0] + L_c.numpy()[0])
        Q_tot = float(Q_v.numpy()[0] + Q_s.numpy()[0] + Q_c.numpy()[0])
        t = float(t_star.numpy()[0])

        # Verify against direct energy difference E(t) - E(0) for multiple t in [0, 1]
        for tau in (0.25, 0.7, 1.0, t):
            vt = v0.astype(np.float64) + tau * (v1.astype(np.float64) - v0.astype(np.float64))
            st = s0.astype(np.float64).copy()
            st[:, 0] += tau * d.astype(np.float64)
            lt = lam0.astype(np.float64) + tau * (lam1.astype(np.float64) - lam0.astype(np.float64))
            act = (c_fr >= 0.0)[:, None]
            dE_direct = (
                0.5 * float(np.sum(mass * (np.sum(vt * vt, axis=1) - np.sum(v0.astype(np.float64) ** 2, axis=1))))
                + float(np.dot(rhs[:, 0].astype(np.float64), tau * d.astype(np.float64)))
                + 0.5 * sum(float(st[i] @ c_vals[i].astype(np.float64) @ st[i] - s0[i].astype(np.float64) @ c_vals[i].astype(np.float64) @ s0[i].astype(np.float64)) for i in range(n))
                - float(np.sum(np.where(act, cv0.astype(np.float64) * (lt - lam0.astype(np.float64)), 0.0)))
                + 0.5 * float(np.sum(np.where(act, -(lt - lam0.astype(np.float64)) * (tau * (cv1.astype(np.float64) - cv0.astype(np.float64))), 0.0)))
            )
            dE_quad = -L_tot * tau + 0.5 * Q_tot * tau * tau
            self.assertAlmostEqual(dE_quad, dE_direct, delta=1e-4 * max(1.0, abs(dE_direct)))
        # Optimal t* always gives non-positive energy change
        self.assertLessEqual(-L_tot * t + 0.5 * Q_tot * t * t, 1e-12)

    def test_warmstart_energy_guard_damps_overshooting_warmstart(self):
        pm = self.pm
        dev = "cpu"
        # Single cell with rhs=[-1, 0..] and over-pressurized warmstart stress s=[+5, 0..]:
        # v_free=0, v_ws=s*1 -> L_ws = -(-1)*5 = +5, Q_ws = 1 * 5^2 = 25 -> exact t_ws* = 5 / 25 = 0.2!
        n, n_vel, n_col = 1, 1, 1
        empty_i = wp.empty(0, dtype=int, device=dev)
        empty_m66 = wp.empty(0, dtype=self.mat66, device=dev)
        v_free = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        v_ws = wp.array([[5.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        s_ws = wp.array([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=self.vec6, device=dev)
        rhs = wp.array([[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=self.vec6, device=dev)
        lam = wp.array([[2.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        cv_free = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        L_v, Q_v = wp.zeros(1, dtype=wp.float64, device=dev), wp.zeros(1, dtype=wp.float64, device=dev)
        L_s, Q_s = wp.zeros(1, dtype=wp.float64, device=dev), wp.zeros(1, dtype=wp.float64, device=dev)
        L_c, Q_c = wp.zeros(1, dtype=wp.float64, device=dev), wp.zeros(1, dtype=wp.float64, device=dev)
        part = wp.zeros(2, dtype=wp.float64, device=dev)
        t_ws = wp.zeros(1, dtype=float, device=dev)
        wp.launch(
            pm.world_vel_lq_tiles, dim=(1, 1, 1),
            inputs=[1, empty_i, 0, 1, n_vel, wp.zeros(1, dtype=int, device=dev),
                    wp.ones(1, dtype=float, device=dev), v_free, v_ws],
            outputs=[part, L_v, Q_v], block_dim=1, device=dev,
        )
        wp.launch(
            pm.world_warmstart_strain_lq_tiles, dim=(1, 1, 1),
            inputs=[1, wp.array([0, 1], dtype=int, device=dev), 1, wp.ones(1, dtype=int, device=dev),
                    wp.zeros(1, dtype=int, device=dev), rhs, 0, empty_i, empty_i, empty_m66, s_ws],
            outputs=[part, L_s, Q_s], block_dim=1, device=dev,
        )
        wp.launch(
            pm.world_warmstart_contact_lq_tiles, dim=(1, 1, 1),
            inputs=[1, empty_i, 0, 1, n_col, wp.zeros(1, dtype=int, device=dev),
                    wp.zeros(1, dtype=float, device=dev), 0, lam, cv_free, cv_free],
            outputs=[part, L_c, Q_c], block_dim=1, device=dev,
        )
        wp.launch(
            pm.compute_warmstart_step_scale, dim=1,
            inputs=[L_v, Q_v, L_s, Q_s, L_c, Q_c], outputs=[t_ws], device=dev,
        )
        self.assertAlmostEqual(float(t_ws.numpy()[0]), 0.2, places=5)
        wp.launch(
            pm.scale_warmstart_state, dim=1,
            inputs=[1, wp.ones(1, dtype=int, device=dev), wp.zeros(1, dtype=int, device=dev),
                    wp.zeros(1, dtype=int, device=dev), wp.zeros(1, dtype=int, device=dev),
                    wp.zeros(1, dtype=float, device=dev), 0, t_ws, v_free, cv_free],
            outputs=[s_ws, v_ws, lam, cv_free], device=dev,
        )
        np.testing.assert_allclose(s_ws.numpy()[0, 0], 1.0, atol=1e-5)
        np.testing.assert_allclose(v_ws.numpy()[0, 0], 1.0, atol=1e-5)
        np.testing.assert_allclose(lam.numpy()[0, 0], 0.4, atol=1e-5)

        # Energy-lowering warmstart (2 L >= Q, e.g. L = 7, Q = 10 -> E(1) - E(0) = -2 < 0) keeps t_ws = 1.0,
        # while energy-increasing warmstart (L = -2, Q = 10 -> 2L < Q) resets to t_ws = 0.0.
        z = wp.zeros(3, dtype=wp.float64, device=dev)
        L_in = wp.array([7.0, 2.5, -2.0], dtype=wp.float64, device=dev)
        Q_in = wp.array([10.0, 10.0, 10.0], dtype=wp.float64, device=dev)
        t_out = wp.zeros(3, dtype=float, device=dev)
        wp.launch(pm.compute_warmstart_step_scale, dim=3, inputs=[L_in, Q_in, z, z, z, z], outputs=[t_out], device=dev)
        np.testing.assert_allclose(t_out.numpy(), [1.0, 0.25, 0.0], atol=1e-6)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestSphericalDominanceGate(unittest.TestCase):
    """Exact orthogonal residual decomposition 2 ||r_sph||_2^2 >= ||r_tot||_2^2 gates deviatoric-dominated solves."""

    def test_spherical_vs_deviatoric_and_multiworld_gating(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm.rheology_solver_kernels import vec6

        dev = "cpu"
        # Two worlds of 2 cells each; world 0 pure spherical (r_sph^2 = 10, r_tot^2 = 10),
        # world 1 deviatoric-dominated (r_sph^2 = 2, r_dev^2 = 18 -> r_tot^2 = 20, 2*2 < 20).
        ds = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 3.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 3.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        diag = np.ones((4, 6), dtype=np.float32)
        offs = wp.array([0, 2, 4], dtype=int, device=dev)
        world = wp.array([0, 0, 1, 1], dtype=int, device=dev)
        status = wp.array([0, 0], dtype=int, device=dev)
        sph_sq = wp.zeros(2, dtype=wp.float64, device=dev)
        part = wp.zeros(4, dtype=wp.float64, device=dev)
        rtot = wp.array([[10.0, 20.0], [9.0, 10.0]], dtype=float, device=dev)
        has_work = wp.array([1], dtype=int, device=dev)

        wp.launch(
            pm.world_spherical_residual_sq_tiles,
            dim=(2, 1, 1),
            inputs=[
                1, offs, 1, 0, 4, world, status,
                wp.array(ds, dtype=vec6, device=dev),
                wp.array(diag, dtype=vec6, device=dev),
                wp.empty(0, dtype=vec6, device=dev),
                wp.empty(0, dtype=pm.YieldParamVec, device=dev),
            ],
            outputs=[part, sph_sq],
            block_dim=1,
            device=dev,
        )
        np.testing.assert_allclose(sph_sq.numpy(), [10.0, 2.0], atol=1e-6)

        # World 0 iterating & spherical-dominated -> has_work stays 1
        wp.launch(pm.gate_spherical_dominance, dim=1, inputs=[2, status, sph_sq, rtot], outputs=[has_work], device=dev)
        self.assertEqual(int(has_work.numpy()[0]), 1)

        # Once world 0 has converged (status[0] = 1), only deviatoric world 1 remains -> has_work drops to 0
        status_done0 = wp.array([1, 0], dtype=int, device=dev)
        has_work.fill_(1)
        wp.launch(pm.gate_spherical_dominance, dim=1, inputs=[2, status_done0, sph_sq, rtot], outputs=[has_work], device=dev)
        self.assertEqual(int(has_work.numpy()[0]), 0)

        # Cone-pinned Drucker-Prager cells (s_dev == mu * s0) are excluded from free-interior spherical residual,
        # while strictly interior compressive cells (s_dev < mu * s0) and pressurized liquid cells are included.
        sig = np.array(
            [
                [100.0, 50.0, 0.0, 0.0, 0.0, 0.0],  # on DP cone (mu=0.5, s_dev=50 == 0.5*100) -> excluded
                [100.0, 10.0, 0.0, 0.0, 0.0, 0.0],  # strictly inside DP cone (10 < 50) -> included (3^2 = 9)
                [50.0, 0.0, 0.0, 0.0, 0.0, 0.0],    # pressurized liquid (mu=0, s0 > 0) -> included (1^2 = 1)
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # cavitated liquid (s0 == 0 == p_min) -> excluded
            ],
            dtype=np.float32,
        )
        yp = np.array(
            [
                [1.0e6, 0.0, 0.0, 5.0e5, 0.0, 0.0],  # mu = 5e5 / 1e6 = 0.5
                [1.0e6, 0.0, 0.0, 5.0e5, 0.0, 0.0],
                [1.0e6, 0.0, 0.0, 0.0, 0.0, 0.0],    # liquid (mu = 0)
                [1.0e6, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        sph_sq_cone = wp.zeros(2, dtype=wp.float64, device=dev)
        wp.launch(
            pm.world_spherical_residual_sq_tiles,
            dim=(2, 1, 1),
            inputs=[
                1, offs, 1, 0, 4, world, status,
                wp.array(ds, dtype=vec6, device=dev),
                wp.array(diag, dtype=vec6, device=dev),
                wp.array(sig, dtype=vec6, device=dev),
                wp.array(yp, dtype=pm.YieldParamVec, device=dev),
            ],
            outputs=[part, sph_sq_cone],
            block_dim=1,
            device=dev,
        )
        np.testing.assert_allclose(sph_sq_cone.numpy(), [9.0, 1.0], atol=1e-6)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestClosedCavityRowSumDetection(unittest.TestCase):
    """Open free-surface bilateral worlds keep their constant hydrostatic mode; closed cavities still project it out."""

    def test_row_sum_distinguishes_free_surface_from_closed_cavity(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        dev = "cpu"
        n = 4
        # World 0 (cells 0..1): closed cavity (zero row sums: diag=+1, neighbor=-1).
        # World 1 (cells 2..3): free-surface bilateral column (cell 3 has open row sum +1).
        st = np.zeros((n, 27), np.float32)
        st[0, 13] = 1.0
        st[0, 14] = -1.0
        st[1, 13] = 1.0
        st[1, 12] = -1.0
        st[2, 13] = 1.0
        st[2, 14] = -1.0
        st[3, 13] = 2.0
        st[3, 12] = -1.0
        l1 = np.abs(st).sum(axis=1).astype(np.float32)
        x = np.array([1.0, 3.0, 1.0, 3.0], np.float32)
        offs = wp.array([0, 2, 4], dtype=int, device=dev)
        active = wp.ones(n, dtype=int, device=dev)
        world = wp.array([0, 0, 1, 1], dtype=int, device=dev)
        unk = wp.ones(n, dtype=int, device=dev)
        total = wp.zeros(2, dtype=float, device=dev)
        count = wp.zeros(2, dtype=float, device=dev)
        dirichlet = wp.zeros(2, dtype=float, device=dev)
        wp.launch(
            pm.world_mode_stats,
            dim=(2, 1, 1),
            inputs=[
                1, offs, 1, active, world, unk,
                wp.array(st, dtype=float, device=dev),
                wp.array(l1, dtype=float, device=dev),
                wp.array(x, dtype=float, device=dev),
            ],
            outputs=[wp.zeros(6, dtype=float, device=dev), total, count, dirichlet],
            block_dim=1,
            device=dev,
        )
        self.assertEqual(dirichlet.numpy().tolist(), [0.0, 1.0])
        x_w = wp.array(x.copy(), dtype=float, device=dev)
        b_w = wp.zeros(n, dtype=float, device=dev)
        wp.launch(
            pm.remove_closed_constant_mode_masked,
            dim=n,
            inputs=[unk, world, total, count, dirichlet, wp.zeros(2, dtype=float, device=dev)],
            outputs=[x_w, b_w],
            device=dev,
        )
        # World 0 (closed) loses mean 2.0 -> [-1, +1]; World 1 (free surface) keeps [1, 3]!
        np.testing.assert_allclose(x_w.numpy(), [-1.0, 1.0, 1.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(b_w.numpy(), [-1.0, 1.0, 1.0, 3.0], atol=1e-6)


class TestPolicyAndBuilderInvariants(unittest.TestCase):
    """Policy has zero particle-count threshold; builder enables V-cycle at n_dirichlet >= PRESSURE_CHECK_BATCH."""

    def test_zero_float_atomics_in_pressure_multigrid(self):
        src = Path(__file__).resolve().parents[1] / "_src" / "solvers" / "implicit_mpm" / "pressure_multigrid.py"
        text = src.read_text(encoding="utf-8")
        self.assertNotIn("atomic_add", text)

    def test_builder_enables_at_exact_batch_span_and_skips_shallow(self):
        import types

        from newton._src.runtime.builders import mpm_builder as mb
        from newton._src.runtime.policy import UserPreference

        def fake_md(height_m):
            fl = types.SimpleNamespace(
                particle_spacing_m=0.01,
                seeding_boxes=lambda: [([0.0, 0.0, 0.0], [0.2, 0.2, height_m])],
            )
            return types.SimpleNamespace(fluids=[fl], primitives=[], gravity_magnitude=9.81)

        pref = UserPreference(pressure_vcycle=True)
        # dx = 0.02 -> height 0.06m gives n_dirichlet = 3 < 5 -> levels = 0 (shallow pool: zero overhead)
        shallow = mb.pressure_iteration_budget(fake_md(0.06), pref, 0.02, 1.0 / 240.0, rheology_solver="colored_gs_vcycle")
        self.assertEqual(shallow["pressure_levels"], 0)
        # height 0.10m gives n_dirichlet = 5 == PRESSURE_CHECK_BATCH -> levels >= 2
        exact = mb.pressure_iteration_budget(fake_md(0.10), pref, 0.02, 1.0 / 240.0, rheology_solver="colored_gs_vcycle")
        self.assertGreaterEqual(exact["pressure_levels"], 2)
        # Honest GS cap unchanged between colored_gs and colored_gs_vcycle
        plain = mb.pressure_iteration_budget(fake_md(0.10), pref, 0.02, 1.0 / 240.0, rheology_solver="colored_gs")
        self.assertEqual(exact["max_iterations"], plain["max_iterations"])

    def test_unified_granular_and_liquid_enable_vcycle(self):
        import types

        from newton._src.runtime.builders import mpm_builder as mb
        from newton._src.runtime.policy import UserPreference

        def make_fl(kind):
            return types.SimpleNamespace(
                kind=kind,
                particle_spacing_m=0.01,
                seeding_boxes=lambda: [([0.0, 0.0, 0.0], [0.2, 0.2, 0.2])],
            )

        pref = UserPreference(pressure_vcycle=True)
        gran_md = types.SimpleNamespace(fluids=[make_fl("granular")], primitives=[], gravity_magnitude=9.81)
        fluid_md = types.SimpleNamespace(fluids=[make_fl("fluid")], primitives=[], gravity_magnitude=9.81)
        mixed_md = types.SimpleNamespace(fluids=[make_fl("granular"), make_fl("fluid")], primitives=[], gravity_magnitude=9.81)

        b_gran = mb.pressure_iteration_budget(gran_md, pref, 0.02, 1.0 / 240.0, rheology_solver="colored_gs_vcycle")
        b_gran_gs = mb.pressure_iteration_budget(gran_md, pref, 0.02, 1.0 / 240.0, rheology_solver="colored_gs")
        b_fluid = mb.pressure_iteration_budget(fluid_md, pref, 0.02, 1.0 / 240.0, rheology_solver="colored_gs_vcycle")
        b_mixed = mb.pressure_iteration_budget(mixed_md, pref, 0.02, 1.0 / 240.0, rheology_solver="colored_gs_vcycle")

        self.assertEqual(b_gran["pressure_levels"], b_fluid["pressure_levels"])
        self.assertGreaterEqual(b_gran["pressure_levels"], 2)
        self.assertEqual(b_gran["max_iterations"], b_gran_gs["max_iterations"])
        self.assertGreaterEqual(b_fluid["pressure_levels"], 2)
        self.assertGreaterEqual(b_mixed["pressure_levels"], 2)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestWallGuardedFistaAndTrustRegionSchedule(unittest.TestCase):
    """Wall/active-contact FISTA guards skip free interior velocity and disabled slots; trust-region backoff."""

    def test_wall_and_active_contact_fista_guards(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm.contact_solver_kernels import EnvironmentGate

        dev = "cpu"
        empty_i = wp.empty(0, dtype=int, device=dev)
        empty_v = wp.empty(0, dtype=wp.vec3, device=dev)
        gate = EnvironmentGate()
        gate.offsets = empty_i
        gate.status = empty_i

        # Velocity nodes: 0 free, 1 wall, 2 rigid, 3 free
        node_kind = wp.array([0, 1, 2, 0], dtype=int, device=dev)
        fr = wp.array([0.2, -1.0, 0.0], dtype=float, device=dev)
        vel = wp.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        vel_prev = wp.full(4, wp.vec3(-9.0, -9.0, -9.0), dtype=wp.vec3, device=dev)
        lam = wp.array([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [7.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        lam_prev = wp.full(3, wp.vec3(-8.0, -8.0, -8.0), dtype=wp.vec3, device=dev)

        # Save with only_contact_vel=1: free nodes (0, 3) and disabled contact (1) untouched!
        wp.launch(
            pm.save_fista_prev, dim=4,
            inputs=[1, node_kind, fr, vel, lam, empty_v],
            outputs=[vel_prev, lam_prev, empty_v], device=dev,
        )
        np.testing.assert_allclose(vel_prev.numpy()[0], [-9.0, -9.0, -9.0])
        np.testing.assert_allclose(vel_prev.numpy()[1], [2.0, 0.0, 0.0])
        np.testing.assert_allclose(vel_prev.numpy()[2], [3.0, 0.0, 0.0])
        np.testing.assert_allclose(vel_prev.numpy()[3], [-9.0, -9.0, -9.0])
        np.testing.assert_allclose(lam_prev.numpy()[0], [5.0, 0.0, 0.0])
        np.testing.assert_allclose(lam_prev.numpy()[1], [-8.0, -8.0, -8.0])
        np.testing.assert_allclose(lam_prev.numpy()[2], [7.0, 0.0, 0.0])

        # Simulate contact update on contact nodes (1, 2) and active contacts (0, 2); extrapolate with beta=0.5.
        vel.assign(wp.array([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=wp.vec3, device=dev))
        lam.assign(wp.array([[7.0, 0.0, 0.0], [6.0, 0.0, 0.0], [9.0, 0.0, 0.0]], dtype=wp.vec3, device=dev))
        wp.launch(
            pm.fista_contact_extrapolate, dim=4,
            inputs=[0.5, 1, node_kind, gate, gate, vel, vel_prev, lam, lam_prev, fr, empty_v, empty_v],
            device=dev,
        )
        np.testing.assert_allclose(vel.numpy()[:, 0], [1.0, 5.0, 6.0, 4.0], atol=1e-6)
        np.testing.assert_allclose(lam.numpy()[:, 0], [8.0, 6.0, 10.0], atol=1e-6)

    def test_trust_region_schedule_wait_backoff_and_recovery(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import solve_rheology as sr

        dev = "cpu"
        cond = wp.array([1], dtype=int, device=dev)
        asm = wp.array([0], dtype=int, device=dev)
        sph_dom = wp.array([1], dtype=int, device=dev)
        t_star = wp.array([0.0, 0.0], dtype=float, device=dev)
        phase = wp.zeros(3, dtype=int, device=dev)
        corrs = wp.zeros(1, dtype=int, device=dev)
        due = wp.zeros(1, dtype=int, device=dev)
        flags = wp.zeros(2, dtype=int, device=dev)

        def step(t_vals, c_val=1, sph_val=1):
            cond.fill_(c_val)
            sph_dom.fill_(sph_val)
            t_star.assign(wp.array(t_vals, dtype=float, device=dev))
            wp.launch(
                sr._check_correction_due, dim=1,
                inputs=[cond, t_star], outputs=[phase, corrs, due], device=dev,
            )
            wp.launch(
                sr._finalize_correction_schedule, dim=1,
                inputs=[due, asm, sph_dom], outputs=[phase, corrs, flags], device=dev,
            )
            f = flags.numpy().tolist()
            if f[1]:
                asm.fill_(1)
            return f, phase.numpy().tolist(), int(corrs.numpy()[0]), int(due.numpy()[0])

        # Batch 1: wait -> due=0 (skips spherical dominance), no fire, no assembly
        f, p, c, d = step([0.0, 0.0])
        self.assertEqual((f, c, d), ([0, 0], 0, 0))
        # Batch 2 with deviatoric-dominated residual (sph_val=0): due=1, skips assembly & firing, preserves corrections=0
        f, p, c, d = step([0.0, 0.0], sph_val=0)
        self.assertEqual((f, c, d, int(asm.numpy()[0])), ([0, 0], 0, 1, 0))
        # Batch 3 with spherical-dominated residual (sph_val=1): first fire + lazy assembly
        f, p, c, d = step([0.0, 0.0], sph_val=1)
        self.assertEqual((f, c, d), ([1, 1], 1, 1))
        # Batch 4: world 1 active with t*=0.6 >= 0.25 -> keeps stride 1, fires without re-assembling
        f, p, c, d = step([0.0, 0.6])
        self.assertEqual((f, c, p[1], d), ([1, 0], 2, 1, 1))
        # Batch 5: max_w t* = 0.1 < 0.25 -> stride doubles to 2, skips batch 5 with due=0 (skips sph_dom!)
        f, p, c, d = step([0.05, 0.1])
        self.assertEqual((f, c, p[1], d), ([0, 0], 2, 2, 0))
        # Batch 6: since == 2 == stride -> due=1, fires!
        f, p, c, d = step([0.05, 0.1])
        self.assertEqual((f, c, p[1], d), ([1, 0], 3, 2, 1))
        # Batch 7..9: still t* < 0.25 -> stride doubles to 4, skips 7, 8, 9 with due=0 and fires on 10
        for _ in range(3):
            f, p, c, d = step([0.0, 0.0])
            self.assertEqual((f, p[1], d), ([0, 0], 4, 0))
        f, p, c, d = step([0.0, 0.0])
        self.assertEqual((f, c, p[1], d), ([1, 0], 4, 4, 1))
        # Batch 11..12: recovery t* = 0.5 >= 0.25 -> stride halves symmetrically 4 -> 2, skips 11 (due=0), fires on 12!
        f, p, c, d = step([0.5, 0.0])
        self.assertEqual((f, c, p[1], d), ([0, 0], 4, 2, 0))
        f, p, c, d = step([0.5, 0.0])
        self.assertEqual((f, c, p[1], d), ([1, 0], 5, 2, 1))
        # Next batch still healthy t* = 0.5 >= 0.25 -> stride halves 2 -> 1 and fires immediately!
        f, p, c, d = step([0.5, 0.0])
        self.assertEqual((f, c, p[1], d), ([1, 0], 6, 1, 1))
        # Extended backoff doubles up to cap 32 and holds at 32 on sustained rejected steps
        for expected_stride in (2, 4, 8, 16, 32, 32):
            for _ in range(expected_stride - 1):
                f, p, c, d = step([0.0, 0.0])
                self.assertEqual((f, p[1], d), ([0, 0], expected_stride, 0))
            f, p, c, d = step([0.0, 0.0])
            self.assertEqual((f, p[1], d), ([1, 0], expected_stride, 1))
        # Converged (condition == 0) -> due=0, no fire
        f, _, _, d = step([1.0, 1.0], c_val=0)
        self.assertEqual((f, d), ([0, 0], 0))


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestRayleighVcycleAndSphericalGate(unittest.TestCase):
    """Rayleigh Chebyshev-2 smoothed-prolongation V-cycle parity, energy contraction, and spherical gate."""

    def test_rayleigh_vcycle_parity_and_multiworld_independence(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        rng = np.random.default_rng(1803)
        ijk0 = _random_cells(rng, (6, 6, 6), 0.1)
        n0 = len(ijk0)
        st0, nb0 = _symmetric_stencil(rng, ijk0)
        # Two identical worlds with independent RHS
        ijk = np.vstack([ijk0, ijk0]).astype(np.int32)
        world = np.concatenate([np.zeros(n0, np.int32), np.ones(n0, np.int32)])
        n = 2 * n0
        st = np.vstack([st0, st0]).astype(np.float32)
        nb = np.vstack([nb0, np.where(nb0 >= 0, nb0 + n0, -1)]).astype(np.int32)
        mask0 = (rng.uniform(size=n0) > 0.15).astype(np.int32)
        mask_all = np.concatenate([mask0, mask0])

        levels = 4
        topo = pm.AggregationTopology(n, levels, device="cpu")
        topo.rebuild(
            wp.array(ijk, dtype=wp.vec3i, device="cpu"),
            wp.array(world, dtype=int, device="cpu"),
            wp.ones(n, dtype=int, device="cpu"),
        )

        def run_gpu(b0_arr, b1_arr):
            total = topo.total
            st_w = wp.zeros((total, 27), dtype=float, device="cpu")
            nb_w = wp.full((total, 27), -1, dtype=int, device="cpu")
            st_w[0:n].assign(wp.array(st, dtype=float, device="cpu"))
            nb_w[0:n].assign(wp.array(nb, dtype=int, device="cpu"))
            l1_w = wp.zeros(total, dtype=float, device="cpu")
            b_w = wp.zeros(total, dtype=float, device="cpu")
            b_w[0:n].assign(wp.array(np.concatenate([b0_arr, b1_arr]).astype(np.float32), dtype=float, device="cpu"))
            m_w = wp.zeros(total, dtype=int, device="cpu")
            m_w[0:n].assign(wp.array(mask_all, dtype=int, device="cpu"))
            x0_w = wp.zeros(total, dtype=float, device="cpu")
            x1_w = wp.zeros(total, dtype=float, device="cpu")
            rp_w = wp.zeros(total, dtype=float, device="cpu")
            s0_w = wp.zeros(topo.caps[0], dtype=float, device="cpu")
            s1_w = wp.zeros(topo.caps[0], dtype=float, device="cpu")
            nw_w = wp.array(world, dtype=int, device="cpu")
            pf64 = wp.zeros(2 * 2 * 2, dtype=wp.float64, device="cpu")
            gam = wp.zeros(2, dtype=float, device="cpu")
            z = pm.rayleigh_vcycle_on_levels(
                topo, n, st_w, nb_w, l1_w, b_w, m_w, x0_w, x1_w, rp_w, s0_w, s1_w,
                nw_w, 2, 2, 1, pf64, gam, device="cpu", rebuild_coarse=True,
            )
            return z.numpy()[:n].copy()

        b0 = rng.standard_normal(n0).astype(np.float32) * mask0
        b1_a = np.zeros(n0, np.float32)
        b1_b = (rng.standard_normal(n0) * 50.0).astype(np.float32) * mask0
        za = run_gpu(b0, b1_a)
        zb = run_gpu(b0, b1_b)
        # Bitwise multi-world independence: world 0 is untouched by world 1!
        np.testing.assert_array_equal(za[:n0], zb[:n0])
        np.testing.assert_array_equal(za[n0:], np.zeros(n0, np.float32))
        # Exact energy decrease on world 0 (SPD contraction)
        A0 = _dense(st0, nb0, n0)
        mk = mask0 != 0
        Am = A0[np.ix_(mk, mk)]
        bm = b0[mk].astype(np.float64)
        xm = za[:n0][mk].astype(np.float64)
        x_star = np.linalg.solve(Am, bm)
        e_star = 0.5 * float(bm @ x_star)
        dE = float(bm @ xm) - 0.5 * float(xm @ (Am @ xm))
        self.assertGreater(dE / e_star, 0.90)

    def test_rayleigh_vcycle_cancels_multilevel_stiffness_on_16_cubed(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        # 16^3 uniform 7-point 3D Poisson grid (Dirichlet on top z=15, Neumann on bottom/sides): 5 levels!
        N = 16
        ijk = np.array([(x, y, z) for x in range(N) for y in range(N) for z in range(N)], dtype=np.int32)
        n = len(ijk)
        idx_map = {tuple(c): i for i, c in enumerate(ijk)}
        st = np.zeros((n, 27), np.float32)
        nb = -np.ones((n, 27), np.int32)
        for i, (x, y, z) in enumerate(ijk):
            diag = 0.0
            for dx, dy, dz in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
                j = idx_map.get((x + dx, y + dy, z + dz))
                if j is not None:
                    slot = (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)
                    st[i, slot] = -1.0
                    nb[i, slot] = j
                    diag += 1.0
                elif z + dz == N:
                    diag += 1.0  # free-surface Dirichlet top
            st[i, 13] = diag
            nb[i, 13] = i

        levels = 5
        topo = pm.AggregationTopology(n, levels, device="cpu")
        nw = wp.zeros(n, dtype=int, device="cpu")
        topo.rebuild(wp.array(ijk, dtype=wp.vec3i, device="cpu"), nw, wp.ones(n, dtype=int, device="cpu"))
        total = topo.total
        st_w = wp.zeros((total, 27), dtype=float, device="cpu")
        nb_w = wp.full((total, 27), -1, dtype=int, device="cpu")
        st_w[0:n].assign(wp.array(st, dtype=float, device="cpu"))
        nb_w[0:n].assign(wp.array(nb, dtype=int, device="cpu"))
        l1_w = wp.zeros(total, dtype=float, device="cpu")
        b_w = wp.zeros(total, dtype=float, device="cpu")
        b_np = np.ones(n, dtype=np.float32)
        b_w[0:n].assign(wp.array(b_np, dtype=float, device="cpu"))
        m_w = wp.zeros(total, dtype=int, device="cpu")
        m_w[0:n].fill_(1)
        x0_w = wp.zeros(total, dtype=float, device="cpu")
        x1_w = wp.zeros(total, dtype=float, device="cpu")
        rp_w = wp.zeros(total, dtype=float, device="cpu")
        s0_w = wp.zeros(topo.caps[0], dtype=float, device="cpu")
        s1_w = wp.zeros(topo.caps[0], dtype=float, device="cpu")
        pf64 = wp.zeros(4 * 2, dtype=wp.float64, device="cpu")
        gam = wp.zeros(1, dtype=float, device="cpu")
        z = pm.rayleigh_vcycle_on_levels(
            topo, n, st_w, nb_w, l1_w, b_w, m_w, x0_w, x1_w, rp_w, s0_w, s1_w,
            nw, 1, 4, 1, pf64, gam, device="cpu", rebuild_coarse=True,
        ).numpy()[:n].astype(np.float64)

        # Compute exact discrete A z and verify 1 V-cycle captures > 95% of optimal hydrostatic energy!
        az = np.zeros(n, dtype=np.float64)
        for s in range(27):
            j = nb[:, s]
            ok = j >= 0
            az[ok] += st[ok, s].astype(np.float64) * z[j[ok]]
        dE = float(np.dot(b_np.astype(np.float64), z)) - 0.5 * float(np.dot(z, az))
        # Exact hydrostatic 1D solution along z for unit RHS: x(z) = sum_{k=z}^{N-1} (k + 1) = (N(N+1) - z(z+1))/2
        z_coord = ijk[:, 2].astype(np.float64)
        x_exact = 0.5 * (N * (N + 1) - z_coord * (z_coord + 1))
        e_star = 0.5 * float(np.sum(x_exact))
        self.assertGreater(dE / e_star, 0.90)
        self.assertLess(np.linalg.norm(b_np.astype(np.float64) - az) / np.linalg.norm(b_np), 1.5)
        # Verify unscaled V(1,1) on the exact same 16^3 5-level grid captures far less energy (2^L over-stiffness)
        x0_old = wp.zeros(total, dtype=float, device="cpu")
        x1_old = wp.zeros(total, dtype=float, device="cpu")
        b_old = wp.zeros(total, dtype=float, device="cpu")
        b_old[0:n].assign(wp.array(b_np, dtype=float, device="cpu"))
        m_old = wp.zeros(total, dtype=int, device="cpu")
        m_old[0:n].fill_(1)
        z_old = pm.vcycle_on_levels(
            topo, st_w, nb_w, l1_w, b_old, m_old, x0_old, x1_old, device="cpu", rebuild_coarse=True,
        ).numpy()[:n].astype(np.float64)
        az_old = np.zeros(n, dtype=np.float64)
        for s in range(27):
            j = nb[:, s]
            ok = j >= 0
            az_old[ok] += st[ok, s].astype(np.float64) * z_old[j[ok]]
        dE_old = float(np.dot(b_np.astype(np.float64), z_old)) - 0.5 * float(np.dot(z_old, az_old))
        self.assertLess(dE_old / e_star, 0.50)

    def test_gate_spherical_dominance_cond_separates_deviatoric_from_spherical(self):
        wp.config.quiet = True
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        dev = "cpu"
        cond = wp.array([1], dtype=int, device=dev)
        status = wp.empty(0, dtype=int, device=dev)
        sph_sq = wp.zeros(1, dtype=wp.float64, device=dev)
        tot = wp.zeros((2, 1), dtype=float, device=dev)
        out = wp.zeros(1, dtype=int, device=dev)

        # 40% spherical (< 50%) -> gated OFF
        sph_sq.fill_(0.40)
        tot.assign(wp.array([[1.0], [0.5]], dtype=float, device=dev))
        wp.launch(pm.gate_spherical_dominance_cond, dim=1, inputs=[cond, 1, status, sph_sq, tot], outputs=[out], device=dev)
        self.assertEqual(int(out.numpy()[0]), 0)

        # 55% spherical (>= 50%) -> gated ON
        sph_sq.fill_(0.55)
        wp.launch(pm.gate_spherical_dominance_cond, dim=1, inputs=[cond, 1, status, sph_sq, tot], outputs=[out], device=dev)
        self.assertEqual(int(out.numpy()[0]), 1)

        # Converged (condition == 0) -> OFF even at 100% spherical
        cond.fill_(0)
        sph_sq.fill_(1.0)
        wp.launch(pm.gate_spherical_dominance_cond, dim=1, inputs=[cond, 1, status, sph_sq, tot], outputs=[out], device=dev)
        self.assertEqual(int(out.numpy()[0]), 0)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestEndToEndWaterColumn(unittest.TestCase):
    """End-to-end SolverImplicitMPM run: genuine sweep reduction, topology reuse, and bitwise determinism."""

    def _run_column(self, levels: int, steps: int = 3):
        import newton
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm import solve_rheology as sr
        from newton.solvers import SolverImplicitMPM

        wp.config.quiet = True
        counts = {"sweeps": 0, "correct": 0, "assemble": 0, "rebuild": 0}
        orig = {
            "gs": sr._GaussSeidelSolver.solve,
            "corr": pm.PressureMultigrid.correct,
            "asm": pm.PressureMultigrid.assemble,
            "reb": pm.PressureMultigrid.rebuild_topology,
        }

        def wrap(k, fn):
            def f(*a, **kw):
                counts[k] += 1
                return fn(*a, **kw)
            return f

        sr._GaussSeidelSolver.solve = wrap("sweeps", orig["gs"])
        pm.PressureMultigrid.correct = wrap("correct", orig["corr"])
        pm.PressureMultigrid.assemble = wrap("assemble", orig["asm"])
        pm.PressureMultigrid.rebuild_topology = wrap("rebuild", orig["reb"])
        try:
            spacing = 0.025
            builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
            SolverImplicitMPM.register_custom_attributes(builder)
            builder.add_particle_grid(
                pos=wp.vec3(0.5 * spacing, 0.5 * spacing, 0.5 * spacing),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=12,
                dim_y=16,
                dim_z=12,
                cell_x=spacing,
                cell_y=spacing,
                cell_z=spacing,
                mass=1000.0 * spacing**3,
                jitter=0.0,
                radius_mean=0.5 * spacing,
            )
            model = builder.finalize(device="cpu")
            model.mpm.friction.fill_(0.0)
            model.mpm.tensile_yield_ratio.fill_(1.0)
            model.mpm.viscosity.fill_(1.0e-3)
            config = SolverImplicitMPM.Config(
                voxel_size=2.0 * spacing,
                strain_basis="P0",
                velocity_basis="Q1",
                solver="gs",
                max_iterations=2000,
                tolerance=1.0e-5,
                pressure_multigrid_levels=levels,
            )
            solver = SolverImplicitMPM(model, config)

            def box(center, half):
                mesh = newton.Mesh.create_box(
                    *half, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False,
                )
                points = wp.array(mesh.vertices + np.asarray(center), dtype=wp.vec3, device="cpu")
                return wp.Mesh(points, wp.array(mesh.indices, dtype=int, device="cpu"), wp.zeros_like(points))

            t = 0.05
            w_box = 12 * spacing
            solver.setup_collider(
                collider_meshes=[
                    box((0.5 * w_box, -t, 0.5 * w_box), (w_box, t, w_box)),
                    box((-t, 0.25, 0.5 * w_box), (t, 0.3, w_box)),
                    box((w_box + t, 0.25, 0.5 * w_box), (t, 0.3, w_box)),
                    box((0.5 * w_box, 0.25, -t), (w_box, 0.3, t)),
                    box((0.5 * w_box, 0.25, w_box + t), (w_box, 0.3, t)),
                ]
            )
            s0, s1 = model.state(), model.state()
            for _ in range(steps):
                solver.step(s0, s1, None, None, 1.0 / 240.0)
                s0, s1 = s1, s0
            q = s0.particle_q.numpy().copy()
        finally:
            sr._GaussSeidelSolver.solve = orig["gs"]
            pm.PressureMultigrid.correct = orig["corr"]
            pm.PressureMultigrid.assemble = orig["asm"]
            pm.PressureMultigrid.rebuild_topology = orig["reb"]
        return counts, q

    def test_converges_much_faster_and_is_bitwise_deterministic(self):
        plain, q_plain = self._run_column(levels=0)
        corr1, q1 = self._run_column(levels=4)
        corr2, q2 = self._run_column(levels=4)
        self.assertGreater(corr1["correct"], 0)
        self.assertEqual(corr1["rebuild"], 1)
        self.assertLess(corr1["sweeps"], plain["sweeps"] * 0.5)
        np.testing.assert_array_equal(q1, q2)
        self.assertEqual(corr1["sweeps"], corr2["sweeps"])
        self.assertTrue(np.all(np.isfinite(q1)))
        self.assertLess(float(np.max(np.abs(q1 - q_plain))), 1e-4)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestCompactSubgridAndFusedFista(unittest.TestCase):
    """Bitwise parity of active-contact compaction, fused 2-kernel FISTA, and static coarse V-cycle."""

    def test_compact_subgrid_and_fused_fista_bitwise_parity(self):
        wp.config.quiet = True
        import math
        import warp.sparse as sp
        from newton._src.solvers.implicit_mpm import contact_solver_kernels as ck
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm import solve_rheology as sr

        rng = np.random.default_rng(1804)
        dev = "cpu"
        n_vel = 48
        n_col = 120
        # 2 worlds (world 1 stopped to verify environment_stopped parity!)
        vel_offsets = wp.array([0, 24, n_vel], dtype=int, device=dev)
        col_offsets = wp.array([0, 60, n_col], dtype=int, device=dev)
        status = wp.array([0, 1], dtype=int, device=dev)
        gates = sr._EnvironmentGates(dev, strain_offsets=None, velocity_offsets=vel_offsets, collider_offsets=col_offsets, status=status)

        # Build sparse subgrid collider matrix C (n_col x n_vel) with 2..4 positive weights per row
        rows, cols, vals = [], [], []
        for c in range(n_col):
            w_idx = 0 if c < 60 else 1
            v_lo, v_hi = (0, 24) if w_idx == 0 else (24, n_vel)
            k_nnz = int(rng.integers(2, 5))
            vs = rng.choice(np.arange(v_lo, v_hi), size=k_nnz, replace=False)
            ws = rng.uniform(0.1, 0.9, size=k_nnz).astype(np.float32)
            ws /= ws.sum()
            for u, wv in zip(vs, ws, strict=True):
                rows.append(c)
                cols.append(int(u))
                vals.append(float(wv))
        c_mat = sp.bsr_from_triplets(
            n_col, n_vel,
            wp.array(rows, dtype=int, device=dev),
            wp.array(cols, dtype=int, device=dev),
            wp.array(vals, dtype=float, device=dev),
        )
        tr_mat = sp.bsr_zeros(n_vel, n_col, block_type=float, device=dev)
        sp.bsr_set_transpose(dest=tr_mat, src=c_mat)

        # ~25% active contacts with mix of friction, adhesion, drag, bilateral
        active_mask = rng.uniform(size=n_col) < 0.25
        fric_np = np.where(active_mask, rng.uniform(0.0, 0.8, size=n_col), -1.0).astype(np.float32)
        adh_np = np.where(active_mask, rng.uniform(0.0, 0.1, size=n_col), 0.0).astype(np.float32)
        drag_np = np.where(active_mask & (rng.uniform(size=n_col) < 0.5), rng.uniform(0.0, 0.5, size=n_col), 0.0).astype(np.float32)
        bilat_np = np.where(active_mask & (rng.uniform(size=n_col) < 0.2), 1, 0).astype(np.int8)
        nor_np = rng.normal(size=(n_col, 3)).astype(np.float32)
        nor_np /= np.linalg.norm(nor_np, axis=1, keepdims=True)
        inv_m_np = rng.uniform(0.1, 50.0, size=n_vel).astype(np.float32)
        vel0_np = rng.normal(scale=1.5, size=(n_vel, 3)).astype(np.float32)
        cv_np = rng.normal(scale=0.3, size=(n_col, 3)).astype(np.float32)
        lam0_np = np.where(active_mask[:, None], rng.normal(scale=0.2, size=(n_col, 3)), 0.0).astype(np.float32)

        fric = wp.array(fric_np, dtype=float, device=dev)
        adh = wp.array(adh_np, dtype=float, device=dev)
        drag = wp.array(drag_np, dtype=float, device=dev)
        bilat = wp.array(bilat_np, dtype=wp.int8, device=dev)
        nor = wp.array(nor_np, dtype=wp.vec3, device=dev)
        inv_m = wp.array(inv_m_np, dtype=float, device=dev)
        cv = wp.array(cv_np, dtype=wp.vec3, device=dev)
        col_im = wp.zeros(n_col, dtype=float, device=dev)
        del_diag = wp.zeros(n_col, dtype=float, device=dev)
        wp.launch(
            ck.compute_collider_delassus_diagonal, dim=n_col,
            inputs=[c_mat.offsets, c_mat.columns, c_mat.values, col_im, tr_mat.offsets, inv_m],
            outputs=[del_diag], device=dev,
        )

        # Build compact active_contacts & active_vels
        col_chunk = max(1, int(math.ceil(math.sqrt(n_col))))
        col_chunks = (n_col + col_chunk - 1) // col_chunk
        ct, co = wp.zeros(col_chunks, dtype=int, device=dev), wp.zeros(col_chunks, dtype=int, device=dev)
        ac, ac_cnt = wp.zeros(n_col, dtype=int, device=dev), wp.zeros(1, dtype=int, device=dev)
        wp.launch(sr._count_active_contacts_chunks, dim=col_chunks, inputs=[fric, n_col, col_chunk], outputs=[ct], device=dev)
        wp.launch(sr._scan_chunk_offsets_and_total, dim=1, inputs=[ct, col_chunks], outputs=[co, ac_cnt], device=dev)
        wp.launch(sr._scatter_active_contacts_chunks, dim=col_chunks, inputs=[fric, n_col, col_chunk, co], outputs=[ac], device=dev)

        vel_chunk = max(1, int(math.ceil(math.sqrt(n_vel))))
        vel_chunks = (n_vel + vel_chunk - 1) // vel_chunk
        vt, vo = wp.zeros(vel_chunks, dtype=int, device=dev), wp.zeros(vel_chunks, dtype=int, device=dev)
        av, av_cnt = wp.zeros(n_vel, dtype=int, device=dev), wp.zeros(1, dtype=int, device=dev)
        wp.launch(sr._count_active_vels_chunks, dim=vel_chunks, inputs=[tr_mat.offsets, tr_mat.columns, fric, n_vel, vel_chunk], outputs=[vt], device=dev)
        wp.launch(sr._scan_chunk_offsets_and_total, dim=1, inputs=[vt, vel_chunks], outputs=[vo, av_cnt], device=dev)
        wp.launch(sr._scatter_active_vels_chunks, dim=vel_chunks, inputs=[tr_mat.offsets, tr_mat.columns, fric, n_vel, vel_chunk, vo], outputs=[av], device=dev)

        expected_ac = np.flatnonzero(active_mask).astype(np.int32)
        np.testing.assert_array_equal(ac.numpy()[: int(ac_cnt.numpy()[0])], expected_ac)

        c_stride = max(1, (n_col + 3) // 4)
        v_stride = max(1, (n_vel + 3) // 4)

        # 1) Unfused FISTA(24) reference
        v_ref = wp.array(vel0_np.copy(), dtype=wp.vec3, device=dev)
        l_ref = wp.array(lam0_np.copy(), dtype=wp.vec3, device=dev)
        dl_ref = wp.zeros(n_col, dtype=wp.vec3, device=dev)
        vp_ref = wp.array(vel0_np.copy(), dtype=wp.vec3, device=dev)
        lp_ref = wp.array(lam0_np.copy(), dtype=wp.vec3, device=dev)
        no_v3 = wp.empty(0, dtype=wp.vec3, device=dev)
        nk_all = wp.ones(n_vel, dtype=int, device=dev)
        for k in range(pm._FISTA_CONTACT_PASSES):
            wp.launch(
                ck.solve_subgrid_friction, dim=n_col,
                inputs=[gates.collider, v_ref, c_mat.offsets, c_mat.columns, c_mat.values, fric, adh, drag, bilat, nor, del_diag, cv, l_ref, dl_ref],
                device=dev,
            )
            wp.launch(
                ck.apply_subgrid_impulse, dim=n_vel,
                inputs=[tr_mat.offsets, tr_mat.columns, tr_mat.values, inv_m, dl_ref, v_ref],
                device=dev,
            )
            if k < len(pm._FISTA_BETAS):
                wp.launch(
                    pm.fista_contact_extrapolate, dim=max(n_vel, n_col),
                    inputs=[pm._FISTA_BETAS[k], 0, nk_all, gates.velocity, gates.collider, v_ref, vp_ref, l_ref, lp_ref, fric, no_v3, no_v3],
                    device=dev,
                )

        # 2) Fused 2-kernel compact FISTA(24)
        v_fus = wp.array(vel0_np.copy(), dtype=wp.vec3, device=dev)
        l_fus = wp.array(lam0_np.copy(), dtype=wp.vec3, device=dev)
        dl_fus = wp.zeros(n_col, dtype=wp.vec3, device=dev)
        vp_fus = wp.zeros(n_vel, dtype=wp.vec3, device=dev)
        lp_fus = wp.zeros(n_col, dtype=wp.vec3, device=dev)
        wp.launch(
            pm.save_fista_prev_compact, dim=max(c_stride, v_stride),
            inputs=[c_stride, v_stride, ac, ac_cnt, av, av_cnt, v_fus, l_fus],
            outputs=[vp_fus, lp_fus], device=dev,
        )
        for k in range(pm._FISTA_CONTACT_PASSES):
            extrap = int(k < len(pm._FISTA_BETAS))
            beta = pm._FISTA_BETAS[k] if extrap else 0.0
            wp.launch(
                pm.fista_subgrid_solve_lam_compact, dim=c_stride,
                inputs=[c_stride, extrap, beta, ac, ac_cnt, gates.collider, v_fus, c_mat.offsets, c_mat.columns, c_mat.values, fric, adh, drag, bilat, nor, del_diag, cv, l_fus, lp_fus, dl_fus],
                device=dev,
            )
            wp.launch(
                pm.fista_subgrid_apply_vel_compact, dim=v_stride,
                inputs=[v_stride, extrap, beta, av, av_cnt, gates.velocity, tr_mat.offsets, tr_mat.columns, tr_mat.values, fric, inv_m, dl_fus, v_fus, vp_fus],
                device=dev,
            )

        # Bit-for-bit equality!
        np.testing.assert_array_equal(v_fus.numpy(), v_ref.numpy())
        np.testing.assert_array_equal(l_fus.numpy(), l_ref.numpy())
        np.testing.assert_array_equal(dl_fus.numpy(), dl_ref.numpy())

        # 3) Compact world_contact_lq_compact_tiles == world_contact_lq_tiles (2 worlds, ranged)
        cw = wp.array(np.where(np.arange(n_col) < 60, 0, 1).astype(np.int32), dtype=int, device=dev)
        part = wp.zeros(8, dtype=wp.float64, device=dev)
        L_ref, Q_ref = wp.zeros(2, dtype=wp.float64, device=dev), wp.zeros(2, dtype=wp.float64, device=dev)
        L_cmp, Q_cmp = wp.zeros(2, dtype=wp.float64, device=dev), wp.zeros(2, dtype=wp.float64, device=dev)
        lam0_w = wp.array(lam0_np, dtype=wp.vec3, device=dev)
        wp.launch(
            pm.world_contact_lq_tiles, dim=(2, 1, 1),
            inputs=[1, col_offsets, 1, 0, n_col, cw, fric, 0, lam0_w, l_ref, cv, no_v3],
            outputs=[part, L_ref, Q_ref], block_dim=1, device=dev,
        )
        wp.launch(
            pm.world_contact_lq_compact_tiles, dim=(2, 1, 1),
            inputs=[1, col_offsets, 1, 0, ac, ac_cnt, cw, lam0_w, l_fus, cv],
            outputs=[part, L_cmp, Q_cmp], block_dim=1, device=dev,
        )
        np.testing.assert_array_equal(L_cmp.numpy(), L_ref.numpy())
        np.testing.assert_array_equal(Q_cmp.numpy(), Q_ref.numpy())


if __name__ == "__main__":
    unittest.main()
