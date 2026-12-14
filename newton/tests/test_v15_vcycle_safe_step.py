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
- Warp (when installed): the correction's ``curvature_tiles`` (one-sided curvature and the safe-step bisection),
  ``feasible_step_tiles`` and ``remove_closed_constant_mode`` match the twin.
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
class TestCorrectionKernels(unittest.TestCase):
    """The correction's step kernels (``curvature_tiles`` / ``_bracket_update``, ``feasible_step_tiles``,
    ``remove_closed_constant_mode``) against the column twin."""

    def _column(self, n, closed, rng):
        import warp as wp

        b, inv_m, normal = column(n, closed=closed, rng=rng)
        # transposed strain matrix rows (velocity node -> strain nodes), blocks as vec3 along x
        offsets, columns, values = [0], [], []
        for v in range(n + 1):
            for j in range(n):
                if b[j, v] != 0.0:
                    columns.append(j)
                    values.append([b[j, v], 0.0, 0.0])
            offsets.append(len(columns))
        dev = "cpu"
        arrays = {
            "to": wp.array(offsets, dtype=int, device=dev),
            "tc": wp.array(columns, dtype=int, device=dev),
            "tv": wp.array(np.array(values, dtype=np.float32), dtype=wp.vec3, device=dev),
            "inv": wp.array(inv_m.astype(np.float32), dtype=float, device=dev),
            "normal": wp.array(np.stack([normal, np.zeros(n + 1), np.zeros(n + 1)], axis=1).astype(np.float32),
                               dtype=wp.vec3, device=dev),
            "kind": wp.array((normal != 0.0).astype(np.int32), dtype=int, device=dev),
        }
        return b, inv_m, normal, arrays

    def _curvature(self, arrays, n, x, capacity, mode, step, re=1.0, lo=0.0, hi=0.0):
        import warp as wp

        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        dev = "cpu"
        nv = n + 1
        empty_i = wp.empty(0, dtype=int, device=dev)
        out = {k: wp.array([v], dtype=float, device=dev) for k, v in (("curv", 0.0), ("lo", lo), ("hi", hi), ("a", step))}
        wp.launch(
            pm.curvature_tiles,
            dim=(1, 1, 1),
            inputs=[mode, 1, empty_i, 0, nv, wp.zeros(nv, dtype=int, device=dev), arrays["to"], arrays["tc"],
                    arrays["tv"], wp.ones(n, dtype=int, device=dev), arrays["inv"], arrays["normal"], arrays["kind"],
                    wp.full(nv, -1, dtype=int, device=dev), wp.zeros(nv, dtype=wp.spatial_vector, device=dev),
                    wp.zeros(1, dtype=wp.spatial_vector, device=dev), wp.array(capacity, dtype=float, device=dev),
                    wp.array(x.astype(np.float32), dtype=float, device=dev), wp.array([re], dtype=float, device=dev)],
            outputs=[wp.zeros(3, dtype=float, device=dev), out["curv"], out["lo"], out["hi"], out["a"]],
            block_dim=1,
            device=dev,
        )
        return {k: float(v.numpy()[0]) for k, v in out.items()}

    def test_one_sided_curvature_matches_twin(self):
        rng = np.random.default_rng(11)
        n = 6
        b, inv_m, normal, arrays = self._column(n, True, rng)
        x = rng.standard_normal(n)
        # No holding impulse: a pulled wall opens (the one-sided twin)
        got = self._curvature(arrays, n, x, np.zeros(n + 1, np.float32), 0, 1.0)["curv"]
        expect = one_sided_curvature(b, inv_m, normal, x)
        self.assertAlmostEqual(got, expect, delta=1e-4 * max(1.0, expect))
        # A holding impulse covering the pull keeps the wall projected (the bilateral curvature)
        got = self._curvature(arrays, n, x, np.full(n + 1, 1.0e9, np.float32), 0, 1.0)["curv"]
        held = bilateral_curvature(b, inv_m, normal, x)
        self.assertAlmostEqual(got, held, delta=1e-4 * max(1.0, held))

    def test_bisection_closes_on_the_largest_safe_step(self):
        """The floor holds a pull up to its impulse: the curvature jumps when the step opens it. The device bisection
        (first bracket from the bilateral step, then ``_STEP_BISECTIONS`` halvings) ends on a safe step within its bracket
        resolution of the largest safe step found by a fine scan of the twin."""
        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm

        rng = np.random.default_rng(5)
        n = 5
        b, inv_m, normal, arrays = self._column(n, False, rng)
        pull = np.zeros(n)
        pull[0] = -1.0  # tension in the floor cell pulls the floor node off the wall
        r = 1.0
        g0 = (b.T @ pull)[0]
        capacity = np.zeros(n + 1, np.float32)
        held_k = bilateral_curvature(b, inv_m, normal, pull)
        open_k = one_sided_curvature(b, inv_m, normal, pull)
        self.assertLess(held_k, open_k)
        t_open = 0.6 * r / held_k  # the floor opens below the bilateral step
        capacity[0] = float(np.sqrt(2.0 / 3.0) * normal[0] * g0 * t_open)

        def curvature(t):
            return held_k if np.sqrt(2.0 / 3.0) * normal[0] * g0 * t <= capacity[0] else open_k

        ts = np.linspace(0.0, r / held_k, 200001)[1:]
        safe = ts[np.array([t * curvature(t) <= r for t in ts])]
        largest = float(safe.max())
        state = {"a": r / held_k, "lo": 0.0, "hi": 0.0}
        for k in range(pm._STEP_BISECTIONS + 1):
            mode = 1 if k == 0 else 2
            state = self._curvature(arrays, n, pull, capacity, mode, state["a"], re=r, lo=state["lo"], hi=state["hi"])
        lo, hi = state["lo"], state["hi"]
        self.assertLessEqual(lo * curvature(lo), r * (1.0 + 1e-5))
        self.assertLessEqual(lo, largest * (1.0 + 1e-5))
        self.assertGreaterEqual(lo, largest - (hi - lo) - 1e-6 * largest)
        self.assertLessEqual(hi - lo, (r / held_k) / 2**pm._STEP_BISECTIONS + 1e-6)

    def test_feasible_clamp_and_closed_mode(self):
        import warp as wp

        from newton._src.solvers.implicit_mpm import pressure_multigrid as pm
        from newton._src.solvers.implicit_mpm.rheology_solver_kernels import YieldParamVec, vec6

        rng = np.random.default_rng(2)
        dev = "cpu"
        n = 6
        world = wp.zeros(n, dtype=int, device=dev)
        active = wp.ones(n, dtype=int, device=dev)
        s = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        stress = wp.array(np.concatenate([s[:, None], np.zeros((n, 5), np.float32)], axis=1), dtype=vec6, device=dev)
        yp = np.zeros((n, 6), np.float32)
        yp[:, 0] = 1.0e6  # p_max
        yp[:, 1] = 0.05  # tensile bound: p_min = -0.05
        step = wp.zeros(n, dtype=float, device=dev)
        rd = wp.zeros(1, dtype=float, device=dev)
        r = wp.array(np.ones(n, np.float32), dtype=float, device=dev)
        e = wp.array(-np.ones(n, np.float32), dtype=float, device=dev)
        offsets = wp.array([0, n], dtype=int, device=dev)
        wp.launch(pm.feasible_step_tiles, dim=(1, 1, 1),
                  inputs=[1, offsets, 1, active, world, e, wp.array([2.0], dtype=float, device=dev), stress,
                          wp.array(yp, dtype=YieldParamVec, device=dev), r],
                  outputs=[step, wp.zeros(3, dtype=float, device=dev), rd], block_dim=1, device=dev)
        expect = np.maximum(-2.0, -0.05 - s)
        np.testing.assert_allclose(step.numpy(), expect, atol=1e-6)
        self.assertAlmostEqual(float(rd.numpy()[0]), float(expect.sum()), delta=1e-5)

        xs = wp.array(np.array([1.0, 2.0, 3.0, 6.0, 0.0, 0.0], np.float32), dtype=float, device=dev)
        total = wp.array([12.0], dtype=float, device=dev)
        count = wp.array([4.0], dtype=float, device=dev)
        act4 = wp.array([1, 1, 1, 1, 0, 0], dtype=int, device=dev)
        cases = (
            (0.0, 0.0, [-2.0, -1.0, 0.0, 3.0, 0.0, 0.0]),  # closed static cavity: zero mean
            (1.0, 0.0, [1.0, 2.0, 3.0, 6.0, 0.0, 0.0]),  # a free surface: kept
            (0.0, 3.0, [1.0, 2.0, 3.0, 6.0, 0.0, 0.0]),  # a movable boundary (body nodes): kept
        )
        for dirichlet, rigid, expect_x in cases:
            xx = wp.clone(xs)
            wp.launch(pm.remove_closed_constant_mode, dim=6,
                      inputs=[act4, world, total, count, wp.array([dirichlet], dtype=float, device=dev),
                              wp.array([rigid], dtype=float, device=dev)],
                      outputs=[xx], device=dev)
            np.testing.assert_allclose(xx.numpy(), expect_x, atol=1e-6)

if __name__ == "__main__":
    unittest.main()
