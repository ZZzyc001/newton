# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.3 Phase 1.5 Track B: safe step of the pressure V-cycle correction (CPU twins + Warp kernel parity).

NumPy twin of a liquid column: P0 pressure cells between Q1 velocity nodes, a static wall below (contact normal into the
liquid), optionally a wall above (closed cavity) or a free surface. The true dual energy along a pressure change ``d``
with unilateral walls: a wall the change pushes into holds (its normal motion is removed), one it pulls away from
separates. Checks:
- the one-sided curvature equals the true one along any direction (the bilateral projection reads less along pulling
  modes), so the step ``r.d / d.A d`` never raises the true energy while the bilateral step can;
- the feasible clamp keeps the pressure in ``[p_min, p_max]`` and the rescaled step still lowers the energy;
- closed cavities: the constant mode is removed from the direction (zero mean), open worlds keep it;
- Warp (when installed): ``one_sided_curvature``, ``feasible_step`` and ``remove_closed_constant_mode`` match the twin.
"""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAS_WARP = importlib.util.find_spec("warp") is not None
COUPLING = 2.0 / 3.0  # pressure_multigrid._SPHERICAL_COUPLING


def column(n, closed, rng):
    """b[j, v] (x components of the strain blocks), node inverse masses, node normals (x component, 0 = no wall)."""
    b = np.zeros((n, n + 1))
    for j in range(n):
        b[j, j] = -1.0
        b[j, j + 1] = 1.0
    inv_m = rng.uniform(0.5, 2.0, size=n + 1)
    normal = np.zeros(n + 1)
    normal[0] = 1.0  # floor: normal into the liquid (+x)
    if closed:
        normal[n] = -1.0  # lid
    return b, inv_m, normal


def one_sided_curvature(b, inv_m, normal, x):
    g = b.T @ x
    gn = normal * g
    g = np.where(gn < 0.0, g - normal * gn, g)
    return COUPLING * float(np.sum(inv_m * g * g))


def bilateral_curvature(b, inv_m, normal, x):
    g = b.T @ x
    g = np.where(normal != 0.0, 0.0, g)
    return COUPLING * float(np.sum(inv_m * g * g))


def true_energy_change(b, inv_m, normal, r, d, t):
    """Change of the (quadratic, unilateral-wall) dual energy for the step ``t d`` from a contact-free state."""
    g = b.T @ (t * d)
    gn = normal * g
    g = np.where(gn < 0.0, g - normal * gn, g)
    return -t * float(r @ d) + 0.5 * COUPLING * float(np.sum(inv_m * g * g))


class TestOneSidedStep(unittest.TestCase):
    def test_one_sided_step_never_raises_the_true_energy(self):
        rng = np.random.default_rng(7)
        worst_bilateral = 0.0
        for trial in range(200):
            n = int(rng.integers(3, 12))
            b, inv_m, normal = column(n, closed=bool(trial % 2), rng=rng)
            r = rng.standard_normal(n)
            e = r + 0.3 * rng.standard_normal(n)  # a descent direction (r.e > 0 for most draws)
            if r @ e <= 0.0:
                continue
            kappa = one_sided_curvature(b, inv_m, normal, e)
            if kappa <= 0.0:
                continue
            alpha = float(r @ e) / kappa
            self.assertLessEqual(true_energy_change(b, inv_m, normal, r, e, alpha), 1e-12)
            kb = bilateral_curvature(b, inv_m, normal, e)
            if kb > 0.0:
                worst_bilateral = max(worst_bilateral, true_energy_change(b, inv_m, normal, r, e, float(r @ e) / kb))
        # The bilateral wall projection overshoots along pulling wall modes (raises the true energy)
        self.assertGreater(worst_bilateral, 0.0)

    def test_pulling_wall_mode_reads_full_curvature(self):
        rng = np.random.default_rng(1)
        b, inv_m, normal = column(4, closed=False, rng=rng)
        pull = np.array([-1.0, 0.0, 0.0, 0.0])  # tension in the floor cell: moves the floor node away from the wall
        g = b.T @ pull
        self.assertGreater(normal[0] * g[0], 0.0)
        self.assertAlmostEqual(one_sided_curvature(b, inv_m, normal, pull), COUPLING * float(np.sum(inv_m * g * g)))
        self.assertLess(bilateral_curvature(b, inv_m, normal, pull), one_sided_curvature(b, inv_m, normal, pull))

    def test_feasible_clamp_and_rescaled_step(self):
        rng = np.random.default_rng(3)
        for _ in range(100):
            n = 8
            b, inv_m, normal = column(n, closed=False, rng=rng)
            s = rng.uniform(0.0, 1.0, size=n)
            p_min = -rng.uniform(0.0, 0.1, size=n)
            p_max = np.full(n, np.inf)
            r = rng.standard_normal(n)
            e = r.copy()
            kappa = one_sided_curvature(b, inv_m, normal, e)
            alpha = float(r @ e) / kappa
            d = np.clip(alpha * e, p_min - s, np.maximum(p_max - s, 0.0))
            self.assertTrue(np.all(s + d >= p_min - 1e-12))
            kd = one_sided_curvature(b, inv_m, normal, d)
            if kd > 0.0 and r @ d > 0.0:
                t = min(float(r @ d) / kd, 1.0)
                self.assertTrue(np.all(s + t * d >= p_min - 1e-12))  # convex combination stays feasible
                self.assertLessEqual(true_energy_change(b, inv_m, normal, r, d, t), 1e-12)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestTrackBKernels(unittest.TestCase):
    def test_kernels_match_twin(self):
        import warp as wp

        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm.rheology_solver_kernels import YieldParamVec, vec6

        rng = np.random.default_rng(11)
        n = 6
        b, inv_m, normal = column(n, closed=True, rng=rng)
        # transposed strain matrix rows (velocity node -> strain nodes), blocks as vec3 along x
        offsets, columns, values = [0], [], []
        for v in range(n + 1):
            for j in range(n):
                if b[j, v] != 0.0:
                    columns.append(j)
                    values.append([b[j, v], 0.0, 0.0])
            offsets.append(len(columns))
        dev = "cpu"
        wo = wp.array(offsets, dtype=int, device=dev)
        wc = wp.array(columns, dtype=int, device=dev)
        wv = wp.array(np.array(values, dtype=np.float32), dtype=wp.vec3, device=dev)
        active = wp.ones(n, dtype=int, device=dev)
        nrm = np.stack([normal, np.zeros(n + 1), np.zeros(n + 1)], axis=1).astype(np.float32)
        normals = wp.array(nrm, dtype=wp.vec3, device=dev)
        x = rng.standard_normal(n).astype(np.float32)
        terms = wp.zeros(n + 1, dtype=float, device=dev)
        no_capacity = wp.zeros(n + 1, dtype=float, device=dev)
        vel_world = wp.zeros(n + 1, dtype=int, device=dev)
        unit = wp.ones(1, dtype=float, device=dev)
        wp.launch(pm.one_sided_curvature, dim=n + 1,
                  inputs=[wo, wc, wv, active, wp.array(inv_m.astype(np.float32), dtype=float, device=dev), normals,
                          no_capacity, vel_world, unit, wp.array(x, dtype=float, device=dev)],
                  outputs=[terms], device=dev)
        expect = one_sided_curvature(b, inv_m, normal, x.astype(np.float64))
        self.assertAlmostEqual(float(terms.numpy().sum()), expect, delta=1e-4 * max(1.0, expect))
        # A wall whose holding impulse covers the pull stays projected (the bilateral curvature)
        big = wp.full(n + 1, 1.0e9, dtype=float, device=dev)
        wp.launch(pm.one_sided_curvature, dim=n + 1,
                  inputs=[wo, wc, wv, active, wp.array(inv_m.astype(np.float32), dtype=float, device=dev), normals,
                          big, vel_world, unit, wp.array(x, dtype=float, device=dev)],
                  outputs=[terms], device=dev)
        held = bilateral_curvature(b, inv_m, normal, x.astype(np.float64))
        self.assertAlmostEqual(float(terms.numpy().sum()), held, delta=1e-4 * max(1.0, held))

        world = wp.zeros(n, dtype=int, device=dev)
        s = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        stress = wp.array(np.concatenate([s[:, None], np.zeros((n, 5), np.float32)], axis=1), dtype=vec6, device=dev)
        yp = np.zeros((n, 6), np.float32)
        yp[:, 0] = 1.0e6  # p_max
        yp[:, 1] = 0.05  # tensile bound: p_min = -0.05
        step = wp.zeros(n, dtype=float, device=dev)
        re = wp.array([10.0], dtype=float, device=dev)
        curv = wp.array([1.0], dtype=float, device=dev)
        alpha = wp.zeros(1, dtype=float, device=dev)
        wp.launch(pm.initial_step, dim=1, inputs=[re, curv], outputs=[alpha], device=dev)
        self.assertAlmostEqual(float(alpha.numpy()[0]), 10.0)  # the bilateral minimum r.e / e.A e
        alpha.fill_(2.0)
        e = wp.array(-np.ones(n, np.float32), dtype=float, device=dev)
        wp.launch(pm.feasible_step, dim=n,
                  inputs=[active, world, e, alpha, stress, wp.array(yp, dtype=YieldParamVec, device=dev)],
                  outputs=[step], device=dev)
        # alpha = 2; the step -2 is clamped to p_min - s
        np.testing.assert_allclose(step.numpy(), np.maximum(-2.0, -0.05 - s), atol=1e-6)

        xs = wp.array(np.array([1.0, 2.0, 3.0, 6.0, 0.0, 0.0], np.float32), dtype=float, device=dev)
        total = wp.array([12.0], dtype=float, device=dev)
        count = wp.array([4.0], dtype=float, device=dev)
        act4 = wp.array([1, 1, 1, 1, 0, 0], dtype=int, device=dev)
        # Safe-step bisection: the bracket closes on the largest step with alpha * curvature(alpha) <= r.e
        lo = wp.zeros(1, dtype=float, device=dev)
        hi = wp.zeros(1, dtype=float, device=dev)
        a = wp.array([2.0], dtype=float, device=dev)
        r_e = wp.array([1.0], dtype=float, device=dev)
        for k in range(12):
            trial = float(a.numpy()[0])
            c = 0.25 if trial <= 1.0 else 2.0  # curvature jumps when a wall opens past alpha = 1
            wp.launch(pm.bracket_step, dim=1, inputs=[r_e, wp.array([c], dtype=float, device=dev), int(k == 0)],
                      outputs=[lo, hi, a], device=dev)
        self.assertLessEqual(float(lo.numpy()[0]), 1.0)
        self.assertGreater(float(lo.numpy()[0]), 0.99)
        for dirichlet, expect_x in ((0.0, [-2.0, -1.0, 0.0, 3.0, 0.0, 0.0]), (1.0, [1.0, 2.0, 3.0, 6.0, 0.0, 0.0])):
            xx = wp.clone(xs)
            wp.launch(pm.remove_closed_constant_mode, dim=6,
                      inputs=[act4, world, total, count, wp.array([dirichlet], dtype=float, device=dev)],
                      outputs=[xx], device=dev)
            np.testing.assert_allclose(xx.numpy(), expect_x, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
