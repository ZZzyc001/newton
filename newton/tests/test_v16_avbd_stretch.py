# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.3 Phase 1.6 (Worker 3): AVBD stretch duals of the SVK cloth membrane (``SolverVBD(stretch_avbd=True)``).

Discrete properties checked:
- rows: the three Green-strain rows with stiffness ``(2 (mu + lambda), 2 mu, 2 mu)`` reproduce the SVK energy exactly;
  the dual's fixed point ``lambda = K e`` gives the material stress; the update halves the dual error;
- chain twin of the full step (inertia, colored Gauss-Seidel sweeps, dual update after each sweep, warm start across
  steps; the plain solve's state has no dual): with ``rho = K`` the step map is stable (spectral radius below 1) for 1-30
  sweeps and ``K dt^2 / m`` from 0.01 to 3000 and never decays faster than the converged backward-Euler step (no added
  damping); it decays more slowly than the plain solve at one sweep and faster from 3 sweeps on stiff rows; an
  inertia-bounded penalty is unstable for stiff rows;
- Warp (CPU): the scalar (non-tiled) solve honours ``tri_constitutive_model="stvk"`` (it differs from Neo-Hookean) and its
  SVK force / vertex Hessian equal a NumPy SVK twin;
- Warp (CPU): off path unchanged (no gather, model materials passed through), the dual force equals the SVK force at
  the fixed point, the dual update converges to the material stress, a stiff corner-pinned sheet at 10 sweeps rests
  closer to the converged equilibrium with the duals, repeats are bitwise identical, reset clears the duals;
- static: no float atomics and no host reads in the stretch-dual code.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import pathlib
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
VBD = ROOT / "_src" / "solvers" / "vbd"
HAS_WARP = importlib.util.find_spec("warp") is not None


def _schedules():
    spec = importlib.util.spec_from_file_location("_v16_schedules", VBD / "schedules.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _chain_step_map(K, rho, iters, M=1.0, n=24):
    """Linear step map of a fixed-fixed chain of n segments (unit inertia M = m / dt^2, row stiffness K): backward-Euler
    inertia, red-black Gauss-Seidel vertex solves, compliant rows, dual update after each sweep, dual carried to the next
    step. State: interior positions, interior velocities (per step) and, with duals, the row duals. ``rho None``: the
    plain penalty solve, whose state has no dual."""
    ni = n - 1
    dual = rho is not None
    if dual:
        s, k = K / (K + rho), K * rho / (K + rho)
    else:
        s, k = 0.0, K
    dim = 2 * ni + (n if dual else 0)

    def step(z):
        x = np.zeros(n + 1)
        x[1:n] = z[:ni]
        v = np.zeros(n + 1)
        v[1:n] = z[ni : 2 * ni]
        lam = z[2 * ni :].copy() if dual else np.zeros(n)
        y = x + v
        xx = y.copy()
        for _ in range(iters):
            for parity in (1, 0):
                for i in range(1 + (1 - parity), n, 2):
                    xx[i] = (M * y[i] + k * xx[i - 1] + k * xx[i + 1] - s * lam[i - 1] + s * lam[i]) / (M + 2.0 * k)
            if dual:
                lam = s * (lam + rho * (xx[1:] - xx[:-1]))
        out = [xx[1:n], (xx - x)[1:n]]
        if dual:
            out.append(lam)
        return np.concatenate(out)

    A = np.zeros((dim, dim))
    for j in range(dim):
        e = np.zeros(dim)
        e[j] = 1.0
        A[:, j] = step(e)
    return A


def _chain_backward_euler_map(K, M=1.0, n=24):
    """Step map of the converged backward-Euler step of the same chain: x' = (M I + K L)^-1 M (x + v), v' = x' - x."""
    ni = n - 1
    lap = 2.0 * np.eye(ni) - np.eye(ni, k=1) - np.eye(ni, k=-1)
    S = np.linalg.solve(M * np.eye(ni) + K * lap, M * np.eye(ni))
    A = np.zeros((2 * ni, 2 * ni))
    A[:ni, :ni] = S
    A[:ni, ni:] = S
    A[ni:, :ni] = S - np.eye(ni)
    A[ni:, ni:] = S
    return A


def _spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


class TestStretchRowsTwin(unittest.TestCase):
    def setUp(self):
        self.s = _schedules()

    def test_rows_reproduce_svk_energy(self):
        s = self.s
        rng = np.random.default_rng(3)
        mu, lmbd = 38.46, 32.97
        for _ in range(20):
            e00, e11, e01 = rng.normal(scale=0.1, size=3)
            rows = s.svk_strain_rows(e00, e11, e01)
            K = s.svk_row_stiffness(mu, lmbd)
            psi_rows = sum(0.5 * Ki * ei * ei for Ki, ei in zip(K, rows))
            psi_svk = mu * (e00 * e00 + e11 * e11 + 2.0 * e01 * e01) + 0.5 * lmbd * (e00 + e11) ** 2
            self.assertAlmostEqual(psi_rows, psi_svk, delta=1e-12 * max(1.0, abs(psi_svk)))

    def test_fixed_point_is_the_material_stress(self):
        s = self.s
        K, e = 769.2, 0.0123
        self.assertAlmostEqual(s.avbd_stretch_row_stress(K * e, e, K), K * e)
        self.assertAlmostEqual(s.avbd_stretch_dual_update(K * e, e, K), K * e)
        lam = 0.0
        for n in range(1, 31):
            lam = s.avbd_stretch_dual_update(lam, e, K)
            self.assertAlmostEqual(K * e - lam, K * e * 0.5**n, delta=1e-12)

    def test_chain_twin_rho_equal_k_stable_and_no_faster_than_backward_euler(self):
        for iters in (1, 2, 3, 5, 10, 30):
            for K in (0.01, 1.0, 30.0, 300.0, 3000.0):
                r_dual = _spectral_radius(_chain_step_map(K, K, iters))
                r_be = _spectral_radius(_chain_backward_euler_map(K))
                self.assertLess(r_dual, 1.0, f"iters={iters} K={K}")
                # the duals never damp more than the converged implicit step: no damping of their own
                self.assertGreaterEqual(r_dual, r_be - 1e-9, f"iters={iters} K={K}")

    def test_chain_twin_rho_equal_k_against_plain(self):
        # one sweep: the dual memory mode decays more slowly than the plain solve
        for K in (1.0, 30.0, 300.0, 3000.0):
            self.assertGreater(
                _spectral_radius(_chain_step_map(K, K, 1)), _spectral_radius(_chain_step_map(K, None, 1)), f"K={K}"
            )
        # from 3 sweeps on stiff rows the duals decay faster than the plain solve (closer to the implicit step)
        for iters in (3, 5, 10, 30):
            for K in (30.0, 300.0, 3000.0):
                r_dual = _spectral_radius(_chain_step_map(K, K, iters))
                r_plain = _spectral_radius(_chain_step_map(K, None, iters))
                self.assertLess(r_dual, r_plain, f"iters={iters} K={K}")

    def test_chain_twin_inertia_bounded_penalty_is_unstable_for_stiff_rows(self):
        # rho at the row's inertial support (as the particle-body contact duals): the dual cannot converge within a
        # step, the stiff force is carried explicitly across steps
        for iters in (1, 10):
            self.assertGreater(_spectral_radius(_chain_step_map(300.0, 0.5, iters)), 1.0 + 1e-3)


@unittest.skipUnless(HAS_WARP, "Warp not installed")
class TestStretchDualsWarp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        wp.config.quiet = True
        import newton

        cls.wp = wp
        cls.newton = newton
        cls.device = "cpu"

    def _sheet(self, n=8, L=0.4, E=1.0e6, nu=0.3, t=0.001, rho=1000.0, kd=0.015, bend=True):
        newton = self.newton
        wp = self.wp
        b = newton.ModelBuilder()
        mu = E * t / (2.0 * (1.0 + nu))
        lmbd = E * t * nu / (1.0 - nu * nu)
        mass_p = rho * t * L * L / float((n + 1) * (n + 1))
        b.add_cloth_grid(
            pos=wp.vec3(-0.5 * L, -0.5 * L, 0.5),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            cell_x=L / n,
            cell_y=L / n,
            mass=mass_p,
            tri_ke=mu,
            tri_ka=lmbd,
            tri_kd=kd,
            edge_ke=E * t**3 / (12.0 * (1.0 - nu * nu)) if bend else 0.0,
            particle_radius=t,
        )
        for c in (0, n, n * (n + 1), (n + 1) * (n + 1) - 1):
            b.particle_mass[c] = 0.0
            b.particle_flags[c] = int(b.particle_flags[c]) & ~int(newton.ParticleFlags.ACTIVE)
        b.color()
        m = b.finalize(device=self.device)
        m.set_gravity((0.0, 0.0, -9.81))
        return m

    def _run(self, model, seconds, iters, **kw):
        solver = self.newton.solvers.SolverVBD(model, iterations=iters, **kw)
        s0, s1, ctrl = model.state(), model.state(), model.control()
        dt = 1.0 / 240.0
        for _ in range(int(round(seconds / dt))):
            solver.step(s0, s1, ctrl, None, dt)
            s0, s1 = s1, s0
        return solver, s0

    def test_off_path_unchanged_and_option_validation(self):
        m = self._sheet()
        plain = self.newton.solvers.SolverVBD(m, iterations=4)
        self.assertIsNone(plain._membrane_gather_kernel)
        self.assertIs(plain._tri_materials_elastic, m.tri_materials)
        self.assertIsNone(plain._stretch_lambda)
        self.assertFalse(plain._stretch_avbd_active())
        with self.assertRaises(ValueError):
            self.newton.solvers.SolverVBD(m, iterations=4, stretch_avbd=True)
        dual = self.newton.solvers.SolverVBD(m, iterations=4, tri_constitutive_model="stvk", stretch_avbd=True)
        self.assertTrue(dual._stretch_avbd_active())
        # the elasticity kernel sees no membrane stiffness; the model's materials are untouched
        self.assertTrue(np.all(dual._tri_materials_elastic.numpy()[:, :2] == 0.0))
        self.assertTrue(np.all(m.tri_materials.numpy()[:, 0] > 0.0))

    def _gather(self, model, positions, lam, duals):
        wp = self.wp
        from newton._src.solvers.vbd.avbd_stretch import make_accumulate_svk_membrane

        solver = self.newton.solvers.SolverVBD(model, iterations=1, tri_constitutive_model="stvk", stretch_avbd=True)
        pos = wp.array(positions, dtype=wp.vec3, device=self.device)
        ids = wp.array(np.arange(model.particle_count, dtype=np.int32), dtype=wp.int32, device=self.device)
        f = wp.zeros(model.particle_count, dtype=wp.vec3, device=self.device)
        h = wp.zeros(model.particle_count, dtype=wp.mat33, device=self.device)
        lam_wp = wp.array(lam, dtype=wp.vec3, device=self.device)
        wp.launch(
            make_accumulate_svk_membrane(duals),
            dim=model.particle_count,
            inputs=[1.0 / 240.0, ids, pos, pos, model.particle_mass, model.particle_flags, model.tri_indices,
                    model.tri_poses, model.tri_materials, model.tri_areas, solver.particle_adjacency, lam_wp],
            outputs=[f, h],
            device=self.device,
        )
        return f.numpy(), h.numpy()

    def _rows_numpy(self, model, positions):
        tri = model.tri_indices.numpy()
        poses = model.tri_poses.numpy()
        mat = model.tri_materials.numpy()
        x = positions
        x01 = x[tri[:, 1]] - x[tri[:, 0]]
        x02 = x[tri[:, 2]] - x[tri[:, 0]]
        f0 = x01 * poses[:, 0, 0][:, None] + x02 * poses[:, 1, 0][:, None]
        f1 = x01 * poses[:, 0, 1][:, None] + x02 * poses[:, 1, 1][:, None]
        e00 = 0.5 * (np.sum(f0 * f0, 1) - 1.0)
        e11 = 0.5 * (np.sum(f1 * f1, 1) - 1.0)
        e01 = 0.5 * np.sum(f0 * f1, 1)
        r = math.sqrt(0.5)
        e = np.stack([(e00 + e11) * r, (e00 - e11) * r, 2.0 * e01 * r], 1)
        K = np.stack([2.0 * (mat[:, 0] + mat[:, 1]), 2.0 * mat[:, 0], 2.0 * mat[:, 0]], 1)
        return e, K

    def _svk_forces_numpy(self, model, x):
        """NumPy twin of the plain SVK membrane force on every vertex (float64)."""
        tri = model.tri_indices.numpy()
        poses = model.tri_poses.numpy().astype(np.float64)
        mat = model.tri_materials.numpy().astype(np.float64)
        area = model.tri_areas.numpy().astype(np.float64)
        x01 = x[tri[:, 1]] - x[tri[:, 0]]
        x02 = x[tri[:, 2]] - x[tri[:, 0]]
        f0 = x01 * poses[:, 0, 0][:, None] + x02 * poses[:, 1, 0][:, None]
        f1 = x01 * poses[:, 0, 1][:, None] + x02 * poses[:, 1, 1][:, None]
        e00 = 0.5 * (np.sum(f0 * f0, 1) - 1.0)
        e11 = 0.5 * (np.sum(f1 * f1, 1) - 1.0)
        e01 = 0.5 * np.sum(f0 * f1, 1)
        mu, lm = mat[:, 0], mat[:, 1]
        tr = e00 + e11
        S00 = 2.0 * mu * e00 + lm * tr
        S11 = 2.0 * mu * e11 + lm * tr
        S01 = 2.0 * mu * e01
        P0 = S00[:, None] * f0 + S01[:, None] * f1
        P1 = S01[:, None] * f0 + S11[:, None] * f1
        out = np.zeros_like(x)
        for order in range(3):
            m0, m1, m2 = float(order == 0), float(order == 1), float(order == 2)
            df0 = poses[:, 0, 0] * (m1 - m0) + poses[:, 1, 0] * (m2 - m0)
            df1 = poses[:, 0, 1] * (m1 - m0) + poses[:, 1, 1] * (m2 - m0)
            np.add.at(out, tri[:, order], -area[:, None] * (P0 * df0[:, None] + P1 * df1[:, None]))
        return out

    def test_scalar_solve_runs_the_svk_membrane(self):
        from newton._src.solvers.vbd.avbd_stretch import make_accumulate_svk_membrane

        m = self._sheet()
        nh = self.newton.solvers.SolverVBD(m, iterations=10)
        svk = self.newton.solvers.SolverVBD(m, iterations=10, tri_constitutive_model="stvk")
        self.assertIsNone(nh._membrane_gather_kernel)
        # CPU device: no tiled solve, so the SVK membrane goes through the plain gather
        self.assertFalse(svk.use_particle_tile_solve)
        self.assertIs(svk._membrane_gather_kernel, make_accumulate_svk_membrane(False))
        _s, q_nh = self._run(m, 0.25, 10)
        _s, q_svk = self._run(m, 0.25, 10, tri_constitutive_model="stvk")
        dq = float(np.abs(q_nh.particle_q.numpy() - q_svk.particle_q.numpy()).max())
        self.assertGreater(dq, 1e-5)

    def test_plain_svk_gather_matches_numpy_force_and_vertex_hessian(self):
        m = self._sheet(kd=0.0)
        rng = np.random.default_rng(5)
        x0 = m.particle_q.numpy().astype(np.float64)
        c = x0.mean(axis=0)
        # uniform 5 % biaxial stretch (every triangle in tension: the geometric term is not clamped) plus small noise
        x = c + (x0 - c) * np.array([1.05, 1.05, 1.0]) + rng.normal(scale=2e-4, size=x0.shape)
        f_k, h_k = self._gather(m, x.astype(np.float32), np.zeros((m.tri_count, 3), dtype=np.float32), False)
        f_np = self._svk_forces_numpy(m, x)
        free = m.particle_mass.numpy() > 0.0
        scale = float(np.abs(f_np[free]).max())
        self.assertGreater(scale, 0.0)
        np.testing.assert_allclose(f_k[free], f_np[free], atol=2e-3 * scale, rtol=0.0)
        # vertex block = -d f_v / d x_v of the twin (central differences)
        n_side = int(round(math.sqrt(m.particle_count)))
        h = 1e-6
        for v in (n_side + 1, n_side * (n_side // 2) + n_side // 2, m.particle_count - n_side - 2):
            fd = np.zeros((3, 3))
            for k in range(3):
                xp = x.copy()
                xp[v, k] += h
                xm = x.copy()
                xm[v, k] -= h
                fd[:, k] = -(self._svk_forces_numpy(m, xp)[v] - self._svk_forces_numpy(m, xm)[v]) / (2.0 * h)
            hs = float(np.abs(fd).max())
            np.testing.assert_allclose(h_k[v], fd, atol=2e-3 * hs, rtol=0.0)

    def test_dual_force_equals_svk_force_at_the_fixed_point(self):
        m = self._sheet()
        rng = np.random.default_rng(7)
        x = m.particle_q.numpy().astype(np.float64)
        x = x + rng.normal(scale=0.004, size=x.shape)
        e, K = self._rows_numpy(m, x)
        f_plain, _ = self._gather(m, x.astype(np.float32), np.zeros_like(e, dtype=np.float32), False)
        f_dual, _ = self._gather(m, x.astype(np.float32), (K * e).astype(np.float32), True)
        scale = float(np.abs(f_plain).max())
        self.assertGreater(scale, 0.0)
        np.testing.assert_allclose(f_dual, f_plain, atol=2e-4 * scale, rtol=0.0)

    def _stretched(self, model, seed):
        """Planar 5 % biaxial stretch with in-plane noise (every triangle in tension, no dihedral angle)."""
        rng = np.random.default_rng(seed)
        x0 = model.particle_q.numpy().astype(np.float64)
        c = x0.mean(axis=0)
        x = c + (x0 - c) * np.array([1.05, 1.05, 1.0])
        x[:, :2] += rng.normal(scale=2e-4, size=(x.shape[0], 2))
        return x

    def test_dual_penalty_equals_row_stiffness(self):
        """rho = K: from lambda = 0 one update gives K e / 2 and a second 3 K e / 4 (fixed strain); at lambda = 0 the
        dual force is half the SVK force (row stress k e with k = K / 2)."""
        wp = self.wp
        from newton._src.solvers.vbd.avbd_stretch import stretch_avbd_dual_update

        m = self._sheet(kd=0.0)
        x = self._stretched(m, 13)
        e, K = self._rows_numpy(m, x)
        ke = K * e
        tol = 1e-4 * float(np.abs(ke).max())
        pos = wp.array(x.astype(np.float32), dtype=wp.vec3, device=self.device)
        lam = wp.zeros(m.tri_count, dtype=wp.vec3, device=self.device)
        for expected in (0.5 * ke, 0.75 * ke):
            wp.launch(stretch_avbd_dual_update, dim=m.tri_count,
                      inputs=[m.tri_indices, m.tri_poses, m.tri_materials, pos], outputs=[lam], device=self.device)
            np.testing.assert_allclose(lam.numpy(), expected, atol=tol, rtol=0.0)
        zero = np.zeros((m.tri_count, 3), dtype=np.float32)
        f_plain, _ = self._gather(m, x.astype(np.float32), zero, False)
        f_dual, _ = self._gather(m, x.astype(np.float32), zero, True)
        free = m.particle_mass.numpy() > 0.0
        scale = float(np.abs(f_plain[free]).max())
        np.testing.assert_allclose(f_dual[free], 0.5 * f_plain[free], atol=1e-3 * scale, rtol=0.0)

    def test_cpu_stvk_membrane_is_the_svk_force_alone(self):
        """On a CPU device the stvk path (plain gather + scalar elasticity kernel with the membrane columns zeroed) applies
        exactly the SVK membrane: one particle solve gives dx = (m / dt^2 + H_svk)^-1 f_svk with the NumPy SVK force;
        the same launch with the model's materials (Neo-Hookean added on top) does not."""
        wp = self.wp
        from newton._src.solvers.vbd.particle_vbd_kernels import solve_elasticity

        m = self._sheet(kd=0.0, bend=False)
        solver = self.newton.solvers.SolverVBD(m, iterations=1, tri_constitutive_model="stvk")
        self.assertIsNotNone(solver._membrane_gather_kernel)
        dt = 1.0 / 240.0
        x = self._stretched(m, 17)
        n = m.particle_count
        pos = wp.array(x.astype(np.float32), dtype=wp.vec3, device=self.device)
        ids = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=self.device)
        f_g = wp.zeros(n, dtype=wp.vec3, device=self.device)
        h_g = wp.zeros(n, dtype=wp.mat33, device=self.device)
        wp.launch(
            solver._membrane_gather_kernel,
            dim=n,
            inputs=[dt, ids, pos, pos, m.particle_mass, m.particle_flags, m.tri_indices, m.tri_poses, m.tri_materials,
                    m.tri_areas, solver.particle_adjacency, solver._stretch_lambda],
            outputs=[f_g, h_g],
            device=self.device,
        )

        def particle_solve(tri_materials):
            dx = wp.zeros(n, dtype=wp.vec3, device=self.device)
            wp.launch(
                solve_elasticity,
                dim=n,
                inputs=[dt, ids, pos, pos, m.particle_mass, wp.clone(pos), m.particle_flags, m.tri_indices, m.tri_poses,
                        tri_materials, m.tri_areas, m.edge_indices, m.edge_rest_angle, m.edge_rest_length,
                        m.edge_bending_properties, m.tet_indices, m.tet_poses, m.tet_materials, solver.particle_adjacency,
                        f_g, h_g, m.particle_world],
                outputs=[dx, None],
                device=self.device,
            )
            return dx.numpy().astype(np.float64)

        f_np = self._svk_forces_numpy(m, x)
        mass = m.particle_mass.numpy().astype(np.float64)
        h_np = h_g.numpy().astype(np.float64)
        free = np.where(mass > 0.0)[0]
        expected = np.zeros((n, 3))
        for p in free:
            expected[p] = np.linalg.solve(mass[p] / dt**2 * np.eye(3) + h_np[p], f_np[p])
        scale = float(np.abs(expected[free]).max())
        self.assertGreater(scale, 0.0)
        dx = particle_solve(solver._tri_materials_elastic)
        np.testing.assert_allclose(dx[free], expected[free], atol=2e-3 * scale, rtol=0.0)
        # sensitivity: adding the Neo-Hookean membrane of the model's materials moves the solve well away from SVK alone
        dx_both = particle_solve(m.tri_materials)
        self.assertGreater(float(np.abs(dx_both[free] - expected[free]).max()), 0.05 * scale)

    def test_dual_update_converges_to_material_stress(self):
        wp = self.wp
        from newton._src.solvers.vbd.avbd_stretch import stretch_avbd_dual_update

        m = self._sheet()
        rng = np.random.default_rng(11)
        x = (m.particle_q.numpy() + rng.normal(scale=0.003, size=(m.particle_count, 3))).astype(np.float32)
        e, K = self._rows_numpy(m, x.astype(np.float64))
        pos = wp.array(x, dtype=wp.vec3, device=self.device)
        lam = wp.zeros(m.tri_count, dtype=wp.vec3, device=self.device)
        for _ in range(40):
            wp.launch(stretch_avbd_dual_update, dim=m.tri_count,
                      inputs=[m.tri_indices, m.tri_poses, m.tri_materials, pos], outputs=[lam], device=self.device)
        np.testing.assert_allclose(lam.numpy(), K * e, rtol=2e-3, atol=1e-6 * float(np.abs(K * e).max()))

    def test_stiff_sheet_rests_closer_to_converged_equilibrium(self):
        m = self._sheet()
        z0 = 0.5
        _s, ref = self._run(m, 2.0, 120, tri_constitutive_model="stvk")
        _s, plain = self._run(m, 2.0, 10, tri_constitutive_model="stvk")
        _s, dual = self._run(m, 2.0, 10, tri_constitutive_model="stvk", stretch_avbd=True)
        sag = {k: z0 - float(st.particle_q.numpy()[:, 2].min()) for k, st in (("ref", ref), ("plain", plain), ("dual", dual))}
        self.assertTrue(np.isfinite(dual.particle_q.numpy()).all())
        self.assertLess(float(np.abs(dual.particle_qd.numpy()).max()), 0.5)
        self.assertLess(abs(sag["dual"] - sag["ref"]), abs(sag["plain"] - sag["ref"]), str(sag))

    def test_captured_equals_eager_on_cuda(self):
        wp = self.wp
        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        device = "cuda:0"
        saved = self.device
        self.device = device
        try:
            m = self._sheet()
        finally:
            self.device = saved
        dt = 1.0 / 240.0

        def run(graph):
            solver = self.newton.solvers.SolverVBD(m, iterations=10, tri_constitutive_model="stvk", stretch_avbd=True)
            s0, s1, ctrl = m.state(), m.state(), m.control()
            solver.step(s0, s1, ctrl, None, dt)
            solver.step(s1, s0, ctrl, None, dt)
            if graph:
                with wp.ScopedCapture(device=device) as cap:
                    solver.step(s0, s1, ctrl, None, dt)
                    solver.step(s1, s0, ctrl, None, dt)
                for _ in range(20):
                    wp.capture_launch(cap.graph)
            else:
                for _ in range(20):
                    solver.step(s0, s1, ctrl, None, dt)
                    solver.step(s1, s0, ctrl, None, dt)
            wp.synchronize_device(device)
            return s0.particle_q.numpy(), solver._stretch_lambda.numpy()

        q_e, l_e = run(False)
        q_g, l_g = run(True)
        self.assertTrue(np.array_equal(q_e, q_g))
        self.assertTrue(np.array_equal(l_e, l_g))

    def test_bitwise_repeat_and_reset(self):
        m = self._sheet()
        solver_a, sa = self._run(m, 0.25, 10, tri_constitutive_model="stvk", stretch_avbd=True)
        _solver_b, sb = self._run(m, 0.25, 10, tri_constitutive_model="stvk", stretch_avbd=True)
        self.assertTrue(np.array_equal(sa.particle_q.numpy(), sb.particle_q.numpy()))
        self.assertTrue(np.array_equal(solver_a._stretch_lambda.numpy(), _solver_b._stretch_lambda.numpy()))
        self.assertGreater(float(np.abs(solver_a._stretch_lambda.numpy()).max()), 0.0)
        solver_a.reset(sa, flags=0)
        self.assertEqual(float(np.abs(solver_a._stretch_lambda.numpy()).max()), 0.0)


class TestStaticDiscipline(unittest.TestCase):
    def test_no_float_atomics_or_host_reads_in_stretch_duals(self):
        src = (VBD / "avbd_stretch.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("atomic_"):
                self.fail(f"atomic in avbd_stretch.py line {node.lineno}")
        self.assertNotIn(".numpy(", src)
        solver_src = (VBD / "solver_vbd.py").read_text()
        tree = ast.parse(solver_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("_stretch_avbd_begin", "_stretch_avbd_dual_update"):
                body = ast.unparse(node)
                self.assertNotIn(".numpy(", body)
                self.assertNotIn("atomic", body)


if __name__ == "__main__":
    unittest.main()
