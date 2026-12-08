# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.3 Phase 1.5 Track C2: AVBD soft-contact rules (schedules twin) and the explicit dual of the force law.

- two-sided penalty cap: ``k_inertia = min(m_p, M_b / n_b) / dt^2`` (static bodies: the particle), ramp limit
  ``max(k_start, k_inertia)``;
- dual ascent bounded by ``k_inertia``; a record whose force ``max(0, k C + lambda)`` vanishes restarts from ``(0, k_start)``;
- Warp (when installed): the AVBD state never changes plain VBD (AVBD off and AVBD with no dual update give the plain
  trajectory bit for bit), and a cloth resting on a static support is unchanged by AVBD.
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
HAS_WARP = importlib.util.find_spec("warp") is not None


def _schedules():
    spec = importlib.util.spec_from_file_location("_v15_schedules", ROOT / "_src" / "solvers" / "vbd" / "schedules.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAVBDRules(unittest.TestCase):
    def setUp(self):
        self.s = _schedules()

    def test_two_sided_cap(self):
        s = self.s
        dt = 1.0 / 240.0
        m_p = 0.01
        # static body: the particle side only
        self.assertAlmostEqual(s.avbd_inertial_stiffness(m_p, dt), m_p / dt**2)
        # a light body carrying many records: its inertia per record bounds the penalty
        self.assertAlmostEqual(s.avbd_inertial_stiffness(m_p, dt, body_mass=0.5, body_records=165), 0.5 / 165 / dt**2)
        # a heavy body: the particle bounds it
        self.assertAlmostEqual(s.avbd_inertial_stiffness(m_p, dt, body_mass=50.0, body_records=165), m_p / dt**2)
        # the ramp limit never goes below the material penalty
        self.assertEqual(s.avbd_k_max(1.0e9, m_p, dt, body_mass=0.5, body_records=165), 1.0e9)
        # sum of the record penalties stays below the body's inertial stiffness
        n = 165
        k = s.avbd_inertial_stiffness(m_p, dt, body_mass=0.5, body_records=n)
        self.assertLessEqual(n * k, 0.5 / dt**2 * (1.0 + 1e-12))

    def test_dual_step_bounded_and_separation_reset(self):
        s = self.s
        lam, k = s.avbd_dual_update(lam=0.0, k=1.0e4, c=1.0e-3, k_start=1.0e4, k_max=1.0e5, r_c=0.01, k_inertia=576.0)
        self.assertAlmostEqual(lam, 576.0 * 1.0e-3)
        self.assertGreater(k, 1.0e4)
        # force law vanishes: restart
        lam2, k2 = s.avbd_dual_update(lam=0.1, k=5.0e4, c=-1.0e-2, k_start=1.0e4, k_max=1.0e5, r_c=0.01, k_inertia=576.0)
        self.assertEqual((lam2, k2), (0.0, 1.0e4))
        # still pushing although separated by less than lambda / k: the dual decreases, no reset
        lam3, k3 = s.avbd_dual_update(lam=1.0, k=1.0e4, c=-1.0e-5, k_start=1.0e4, k_max=1.0e5, r_c=0.01, k_inertia=576.0)
        self.assertAlmostEqual(lam3, 1.0 - 576.0 * 1.0e-5)
        self.assertEqual(k3, 1.0e4)

    def test_inertia_bounded_ascent_converges_on_a_resting_particle(self):
        """1D particle on a fixed support, one local solve per dual update: with the material penalty at or above the
        inertial stiffness (the regime the bound targets) the bounded ascent converges to the weight at zero
        penetration. (A penalty far below it, without the ramp, is an undamped elastic contact that keeps bouncing.)"""
        s = self.s
        m, g, dt = 0.01, 9.81, 1.0 / 240.0
        k_in = s.avbd_inertial_stiffness(m, dt)
        for k0 in (k_in, 10.0 * k_in):
            k, lam, x, v = k0, 0.0, 0.0, 0.0
            for _step in range(200):
                y = x + v * dt - g * dt * dt
                x0 = x
                for _it in range(5):
                    # local solve of m/dt^2 (x - y) = max(0, k (0 - x) + lam)
                    x = (m / dt**2 * y + lam) / (m / dt**2 + k) if k * (-y) + lam > 0.0 else y
                    lam, k = s.avbd_dual_update(lam, k, -x, k0, k0, 0.01, k_inertia=k_in)
                v = (x - x0) / dt
            self.assertAlmostEqual(lam, m * g, delta=1.0e-3 * m * g)
            self.assertLess(abs(x), 1.0e-6)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestAVBDWarp(unittest.TestCase):
    def _run(self, avbd, dynamic, no_dual=False, steps=80, iterations=10):
        import warp as wp

        sys.path.insert(0, str(ROOT.parents[0]))
        import newton
        import newton._src.solvers.vbd.solver_vbd as svbd

        b = newton.ModelBuilder()
        b.add_ground_plane()
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())) if dynamic else -1
        b.add_shape_box(
            body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 if body < 0 else 0.0), wp.quat_identity()),
            hx=0.2, hy=0.2, hz=0.05,
        )
        b.add_cloth_grid(pos=wp.vec3(-0.14, -0.14, 0.12), rot=wp.quat_identity(), vel=wp.vec3(0.0), dim_x=6, dim_y=6,
                         cell_x=0.045, cell_y=0.045, mass=0.01, tri_ke=1e4, tri_ka=1e4, tri_kd=0.0)
        b.color()
        m = b.finalize(device="cpu")
        solver = newton.solvers.SolverVBD(m, iterations=iterations, soft_contact_avbd=avbd)
        if no_dual:
            solver._avbd_dual_update = lambda *a, **k: None
        s0, s1, c = m.state(), m.state(), m.control()
        pipe = newton.CollisionPipeline(m)
        contacts = pipe.contacts()
        for _ in range(steps):
            s0.clear_forces()
            pipe.collide(s0, contacts)
            solver.step(s0, s1, c, contacts, 1.0 / 240.0)
            s0, s1 = s1, s0
        del svbd
        return s0.particle_q.numpy().copy(), s0.body_q.numpy().copy() if s0.body_q is not None else None

    def test_zero_dual_is_plain_vbd(self):
        q_plain, b_plain = self._run(False, dynamic=True)
        q_zero, b_zero = self._run(True, dynamic=True, no_dual=True)
        np.testing.assert_array_equal(q_zero, q_plain)
        np.testing.assert_array_equal(b_zero, b_plain)

    def test_static_support_unchanged(self):
        q_plain, _ = self._run(False, dynamic=False)
        q_avbd, _ = self._run(True, dynamic=False)
        np.testing.assert_allclose(q_avbd[:, 2], q_plain[:, 2], atol=1.0e-4)


if __name__ == "__main__":
    unittest.main()
