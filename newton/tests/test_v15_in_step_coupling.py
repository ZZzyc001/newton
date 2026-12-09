# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.3 Phase 1.5 Track D: in-step rigid-continuum coupling (external predictor of the slow window).

Twin: a body of mass ``m`` in a liquid whose added-mass region ``m_a = r m`` carries its own velocity between windows,
under gravity and buoyancy. The implicit (slow) solve brings body and region to a common velocity under the buoyancy
impulse from the velocity the body starts the window with; the fast solver adds gravity. Started from the window-start
velocity, the body leaves every window ``g dt`` ahead of the liquid it is coupled to (the next implicit solve meets a
velocity jump each window); started from the velocity advanced by the previous window's non-fluid acceleration, body
and liquid end every window at the same velocity, and both schemes keep the exact coupled acceleration
``(B + m g) / (m + m_a)`` for any ``r``. Warp (when installed): the predictor kernels shift dynamic bodies only and recover the
non-fluid acceleration of a window.
"""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAS_WARP = importlib.util.find_spec("warp") is not None


def simulate(r, predictor, steps=200, dt=1.0 / 240.0, g=-9.81, rho_ratio=5.0):
    """1D vertical body: buoyancy B = rho_ratio m |g| (constant), gravity m g; fluid reacts with added mass r m."""
    m = 1.0
    m_a = r * m
    buoy = -rho_ratio * m * g
    v = 0.0  # body velocity (fast domain)
    u = 0.0  # velocity of the liquid's added-mass region (slow domain, carried between windows)
    a_ext = 0.0
    acc = []
    mismatch = []
    for _ in range(steps):
        v_start = v + (dt * a_ext if predictor else 0.0)
        # implicit slow solve: body and added-mass region reach a common velocity under the buoyancy impulse
        v_common = (m * v_start + m_a * u + buoy * dt) / (m + m_a)
        impulse = m * (v_common - v_start)  # on the body, from the liquid
        u = v_common
        # fast solve: gravity plus the window's liquid impulse, from the window-start velocity
        v_new = v + g * dt + impulse / m
        a_ext = ((v_new - v) - impulse / m) / dt
        acc.append((v_new - v) / dt)
        v = v_new
        mismatch.append(v - u)
    return np.array(acc), np.array(mismatch)


class TestInStepPredictor(unittest.TestCase):
    def test_body_and_liquid_end_windows_together(self):
        dt, g = 1.0 / 240.0, -9.81
        for r in (0.2, 1.0, 2.5, 8.0):
            _acc, gap_split = simulate(r=r, predictor=False)
            _acc, gap_pred = simulate(r=r, predictor=True)
            np.testing.assert_allclose(gap_split[1:], g * dt, rtol=1e-9)
            np.testing.assert_allclose(gap_pred[1:], 0.0, atol=1e-12)

    def test_exact_coupled_acceleration_for_any_added_mass_ratio(self):
        for r in (0.2, 1.0, 2.5, 8.0):
            expected = (5.0 - 1.0) * 9.81 / (1.0 + r)
            for predictor in (False, True):
                acc, _gap = simulate(r=r, predictor=predictor)
                np.testing.assert_allclose(acc[-50:], expected, rtol=1e-6)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestPredictorKernels(unittest.TestCase):
    def test_shift_and_external_acceleration(self):
        import warp as wp

        from newton._src.solvers.coupled import coupled_n_kernels as k

        dev = "cpu"
        inv_mass = wp.array([0.5, 0.0], dtype=float, device=dev)
        accel = wp.array([[0.0, 0.0, -9.81, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=wp.spatial_vector, device=dev)
        qd = wp.zeros(2, dtype=wp.spatial_vector, device=dev)
        wp.launch(k.shift_body_velocity_kernel, dim=2, inputs=[0.1, accel, inv_mass], outputs=[qd], device=dev)
        np.testing.assert_allclose(qd.numpy(), [[0.0, 0.0, -0.981, 0.0, 0.0, 0.1], [0.0] * 6], atol=1e-6)

        H = 0.01
        q = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=dev)
        inv_inertia = wp.array([np.eye(3) * 2.0, np.eye(3)], dtype=wp.mat33, device=dev)
        start = wp.zeros(2, dtype=wp.spatial_vector, device=dev)
        wrench = wp.array([[0.0, 0.0, 4.0, 0.0, 0.0, 1.0], [0.0] * 6], dtype=wp.spatial_vector, device=dev)
        # end velocity = start + H (g + F / m) and angular H I^-1 tau + H * 3
        end = wp.array([[0.0, 0.0, H * (-9.81 + 4.0 * 0.5), 0.0, 0.0, H * (2.0 * 1.0 + 3.0)], [0.0] * 6],
                       dtype=wp.spatial_vector, device=dev)
        out = wp.zeros(2, dtype=wp.spatial_vector, device=dev)
        wp.launch(k.external_acceleration_kernel, dim=2,
                  inputs=[1.0 / H, start, end, wrench, q, inv_mass, inv_inertia], outputs=[out], device=dev)
        np.testing.assert_allclose(out.numpy()[0], [0.0, 0.0, -9.81, 0.0, 0.0, 3.0], atol=1e-4)
        np.testing.assert_allclose(out.numpy()[1], [0.0] * 6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
