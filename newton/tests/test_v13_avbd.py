# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSim v1.3 P1.3 CPU tests: decoupled rigid iterations, wave-CFL cloth budget and AVBD soft contacts (no Warp).

The shipped pure-Python rules (``solvers/vbd/schedules.py``, mirrored by ``avbd_soft_contact.py``) drive a float64 VBD
twin of the hard case: a heavy body (M = 100 m) resting on a light, spring-supported vertex through one soft contact,
solved by alternating block Newton steps (rigid block, particle block, dual update) with 6-10 iterations per step.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "_src"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, SRC / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SCH = _load("_v13_vbd_schedules", "solvers/vbd/schedules.py")


def _runtime():
    pkg = "_v13_avbd_root"
    for name, path in ((pkg, SRC), (f"{pkg}.solvers", SRC / "solvers"), (f"{pkg}.solvers.coupled", SRC / "solvers" / "coupled")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    return importlib.import_module(f"{pkg}.runtime"), importlib.import_module(f"{pkg}.runtime.builders.coupled_builder")


RT, CB = _runtime()
G = 9.81


def simulate(avbd, iterations, steps=400, mass_ratio=100.0, rigid_iterations=None, dt=1.0 / 240.0, gamma=0.999,
             lift_at=None, history=None, particle_iterations=None):
    """Heavy body on a light spring-supported vertex; returns per-step penetration, support force and positions.

    ``lift_at``: from that step on the body is held far above (the contact opens); ``history`` collects
    (step, carried lambda, vertex speed)."""
    m = 1.0e-3
    M = mass_ratio * m
    r = 3.0e-3
    k_s = 50.0 * m / dt**2  # stiff "cloth" support: the vertex's own elastic stiffness
    ke = 10.0 * m / dt**2  # soft-contact material penalty (finite)
    zp, vp = 0.0, 0.0
    zb, vb = r, 0.0  # touching at rest length
    lam, k = 0.0, ke
    lam_carry, k_carry = 0.0, 0.0
    k_max = SCH.avbd_k_max(ke, m, dt) if avbd else ke  # the vertex is the light side
    pen, force, zbs = [], [], []
    for step in range(steps):
        if lift_at is not None and step >= lift_at:
            zb, vb = 10.0, 0.0
        yp = zp + dt * vp - dt * dt * G
        yb = zb + dt * vb - dt * dt * G
        xp, xb = zp, zb
        if avbd:
            lam, k = SCH.avbd_begin(lam_carry, k_carry, ke, k_max, gamma)
        else:
            lam, k = 0.0, ke
        for it in range(iterations):
            if rigid_iterations is None or SCH.rigid_iteration_due(it, rigid_iterations, iterations):
                c = xp + r - xb
                f = SCH.avbd_normal_force(lam, k, c)
                active = k * c + lam > 0.0
                g = M / dt**2 * (xb - yb) - f
                h = M / dt**2 + (k if active else 0.0)
                xb -= g / h
            if particle_iterations is not None and not SCH.rigid_iteration_due(it, particle_iterations, iterations):
                continue
            c = xp + r - xb
            f = SCH.avbd_normal_force(lam, k, c)
            active = k * c + lam > 0.0
            g = m / dt**2 * (xp - yp) + k_s * xp + f
            h = m / dt**2 + k_s + (k if active else 0.0)
            xp -= g / h
            if avbd:
                c = xp + r - xb
                lam, k = SCH.avbd_dual_update(lam, k, c, ke, k_max, r)
                lam_carry, k_carry = lam, k
        vp, vb = (xp - zp) / dt, (xb - zb) / dt
        zp, zb = xp, xb
        if history is not None:
            history.append((step, lam_carry, abs(vp)))
        c = zp + r - zb
        pen.append(c)
        force.append(SCH.avbd_normal_force(lam, k, c))
        zbs.append(zb)
    return np.array(pen), np.array(force), np.array(zbs), M * G, r


class TestRigidIterationSchedule(unittest.TestCase):
    def test_count_spread_and_last_iteration(self):
        for n in (1, 3, 10, 32):
            for rr in range(1, n + 1):
                due = [SCH.rigid_iteration_due(i, rr, n) for i in range(n)]
                self.assertEqual(sum(due), rr)
                self.assertTrue(due[-1])
                idx = [i for i, d in enumerate(due) if d]
                gaps = np.diff([-1] + idx)
                self.assertLessEqual(int(gaps.max()), math.ceil(n / rr))
        self.assertTrue(all(SCH.rigid_iteration_due(i, 40, 32) for i in range(32)))


class TestClothWaveBudget(unittest.TestCase):
    def test_m418_like_cloth_needs_three_hops_not_the_diameter(self):
        cloth = RT.DeformableEntityMeta(
            kind="cloth", particle_range=(0, 289), tris=None, tets=None, hexes=None, pinned=None, youngs_modulus_pa=5.0e4,
            poissons_ratio=0.3, density_kg_m3=555.56, damping_ratio=0.0, thickness_m=0.001, mu=0.4, self_collision=False,
            params={}, geometry="sheet", pos=(0.0, 0.0, 0.0))
        md = types.SimpleNamespace(deformables=[cloth])
        c = CB.trimedia_cloth_wave_speed(md)
        self.assertAlmostEqual(c, math.sqrt(5.0e4 / (555.56 * (1.0 - 0.09))), places=9)
        dt = (1.0 / 60.0) / 4.0  # rt_mid substep, one fast call
        edge = 0.30 / 16.0
        self.assertEqual(CB.trimedia_cloth_iterations(10, c, dt, edge), 10)  # ceil(2.2) = 3 hops < budget 10
        self.assertEqual(CB.trimedia_cloth_iterations(1, c, dt, edge), math.ceil(c * dt / edge))
        stiff = math.sqrt(1.0e7 / (555.56 * 0.91))
        self.assertGreater(CB.trimedia_cloth_iterations(10, stiff, dt, edge), 10)  # stiff sheets need more sweeps
        self.assertEqual(CB.trimedia_cloth_iterations(10, 0.0, dt, edge), 10)


class TestAVBDSoftContact(unittest.TestCase):
    def test_rules(self):
        lam, k = SCH.avbd_begin(10.0, 4.0, 5.0, 50.0, 0.5)
        self.assertEqual((lam, k), (5.0, 5.0))  # decayed dual, penalty never below its start
        lam, k = SCH.avbd_dual_update(0.0, 5.0, 0.002, 5.0, 50.0, 0.004)
        self.assertAlmostEqual(lam, 0.01)
        self.assertAlmostEqual(k, 7.5)  # half a contact radius: +50 %
        lam, k = SCH.avbd_dual_update(1.0, 5.0, -1.0, 5.0, 50.0, 0.004)
        self.assertEqual((lam, k), (0.0, 5.0))  # separation releases the dual, no ramp
        self.assertEqual(SCH.avbd_k_max(5.0, 0.0, 1.0), 5.0)  # massless light side: no growth
        self.assertAlmostEqual(SCH.avbd_k_max(5.0, 1.0, 0.1), 100.0)  # light side inertia m / dt^2
        self.assertEqual(SCH.avbd_k_max(500.0, 1.0, 0.1), 500.0)  # never below the start
        self.assertAlmostEqual(SCH.offset_from_dual(2.0, 4.0), 0.5)
        # penalty law with the body point moved out by lambda / k equals k C + lambda
        self.assertAlmostEqual(SCH.avbd_normal_force(2.0, 4.0, 0.25), 4.0 * (0.25 + SCH.offset_from_dual(2.0, 4.0)))

    def test_heavy_body_on_light_vertex_few_iterations(self):
        for iters in (6, 8, 10):
            pen_p, f_p, _zb_p, w, r = simulate(False, iters)
            pen_a, f_a, zb_a, _w, _r = simulate(True, iters)
            tail = slice(-50, None)
            # penalty: the soft contact sinks under the 100:1 load by a large fraction of the contact radius
            self.assertGreater(float(np.mean(pen_p[tail])) / r, 0.3, iters)
            # AVBD: the warm-started dual carries the weight, the penetration vanishes within few iterations
            self.assertLess(abs(float(np.mean(pen_a[tail]))) / r, 0.02, iters)
            self.assertLess(abs(float(np.mean(f_a[tail])) - w) / w, 0.02, iters)
            # stable: no growing oscillation of the body
            self.assertLess(float(np.ptp(zb_a[tail])), 0.01 * r, iters)

    def test_decoupled_rigid_iterations_keep_the_load(self):
        pen, f, zb, w, r = simulate(True, 10, rigid_iterations=4)
        tail = slice(-50, None)
        self.assertLess(abs(float(np.mean(pen[tail]))) / r, 0.02)
        self.assertLess(abs(float(np.mean(f[tail])) - w) / w, 0.02)
        self.assertLess(float(np.ptp(zb[tail])), 0.01 * r)

    def test_released_contact_carries_no_dual(self):
        # v1.3 R1 defect: the carry kept the largest dual ever seen (max over iterations, never reset) and warm-started
        # every later step with it: the contact kept pushing after the load was gone and launched the vertex / body.
        hist = []
        pen, f, zb, w, r = simulate(True, 8, steps=300, lift_at=200, history=hist)
        loaded = [lam for s, lam, _v in hist if 150 <= s < 200]
        self.assertGreater(min(loaded), 0.5 * w)  # the dual carries the weight while loaded
        after = [(s, lam, v) for s, lam, v in hist if s >= 201]
        self.assertTrue(all(lam == 0.0 for _s, lam, _v in after))
        # released vertex: back to its spring support, no launch (speed bounded by the stored elastic energy)
        m, dt = 1.0e-3, 1.0 / 240.0
        k_s = 50.0 * m / dt**2
        v_spring = (w / k_s) * (k_s / m) ** 0.5  # amplitude * omega of the unloaded spring
        self.assertLess(max(v for _s, _lam, v in after), 1.5 * v_spring)

    def test_penalty_cap_keeps_block_iteration_contracting(self):
        m, dt, M = 1.0e-3, 1.0 / 240.0, 0.1
        K = SCH.avbd_k_max(10.0 * m / dt**2, m, dt)
        rho = K * K / ((M / dt**2 + K) * (m / dt**2 + K))
        self.assertLess(rho, 0.5)
        K_old = 10.0 * m / dt**2 * (M / m)  # v1.3 R1 cap (body / particle mass ratio)
        rho_old = K_old * K_old / ((M / dt**2 + K_old) * (m / dt**2 + K_old))
        self.assertGreater(rho_old, 0.9)

    def test_particle_block_on_its_own_schedule(self):
        # v1.3 P1.3 tri-media: rigid block at its full count, particle block at the stretch-wave budget
        pen, f, zb, w, r = simulate(True, 24, particle_iterations=10)
        tail = slice(-50, None)
        self.assertLess(abs(float(np.mean(pen[tail]))) / r, 0.02)
        self.assertLess(abs(float(np.mean(f[tail])) - w) / w, 0.02)
        pen_p, f_p, _zb, w, r = simulate(False, 24, particle_iterations=10)
        self.assertLess(abs(float(np.mean(f_p[tail])) - w) / w, 0.02)  # penalty: same load, larger rest penetration

    def test_long_run_stability(self):
        pen, f, zb, w, r = simulate(True, 6, steps=2000)
        self.assertTrue(np.all(np.isfinite(zb)))
        self.assertLess(float(np.ptp(zb[-500:])), 0.01 * r)


if __name__ == "__main__":
    unittest.main()
