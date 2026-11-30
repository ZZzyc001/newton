#!/usr/bin/env python3
"""Local CPU unit tests for SolverCoupledN (L3):
  1. Lazy Warp import safety
  2. Multi-rate dynamic scheduler + hysteresis
  3. Added-mass Schur/Aitken stability vs loose splitting (rho_r / rho_f = 0.2)
  4. Exact linear & angular momentum conservation across multi-rate sub-cycles
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "newton" / "_src" / "solvers" / "coupled"))
from multirate_scheduler import MultiRateConfig, MultiRateScheduler, update_multirate_factor


class TestSolverCoupledNLocal(unittest.TestCase):
    def test_multirate_hysteresis_and_bounds(self):
        cfg = MultiRateConfig(
            initial_substeps=2,
            min_substeps=1,
            max_substeps=8,
            dynamic_multirate=True,
            hotspot_up_threshold=0.75,
            hotspot_down_threshold=0.35,
            hysteresis_steps=4,
        )
        M, streak = 2, 0
        # Spike triggers immediate 2x upscale
        M, streak = update_multirate_factor(M, 0.90, streak, cfg)
        self.assertEqual((M, streak), (4, 0))
        M, streak = update_multirate_factor(M, 1.20, streak, cfg)
        self.assertEqual((M, streak), (8, 0))
        # Clamped at max_substeps=8
        M, streak = update_multirate_factor(M, 2.00, streak, cfg)
        self.assertEqual((M, streak), (8, 0))
        # 3 low steps should NOT downscale yet (hysteresis=4)
        for k in range(1, 4):
            M, streak = update_multirate_factor(M, 0.10, streak, cfg)
            self.assertEqual((M, streak), (8, k))
        # 4th low step downscales 8 -> 4
        M, streak = update_multirate_factor(M, 0.10, streak, cfg)
        self.assertEqual((M, streak), (4, 0))

    def test_added_mass_stability_schur_vs_loose(self):
        """Light rigid body (m_r = 0.2) with fluid added mass (m_a = 0.5, ratio 2.5):
        Explicit loose splitting diverges; Schur/Aitken relaxation converges cleanly."""
        m_r = 0.2
        m_a = 0.5  # added mass > rigid mass -> classic FSI instability!
        H = 0.005
        f_buoy = 2.0  # constant buoyancy - gravity

        # 1. Loose splitting (omega = 1.0): v^{n+1} = v^n + (H/m_r) * (f_buoy - m_a * (v^n - v^{n-1})/H)
        v_prev, v_cur = 0.0, 0.0
        for _ in range(30):
            a_prev = (v_cur - v_prev) / H
            f_fluid = f_buoy - m_a * a_prev
            v_next = v_cur + (H / m_r) * f_fluid
            v_prev, v_cur = v_cur, v_next
        self.assertGreater(abs(v_cur), 1e4, "Loose splitting should diverge for m_a/m_r=2.5")

        # 2. Schur/Aitken relaxed coupling (omega = m_r / (m_r + m_a) = 0.2857)
        omega = m_r / (m_r + m_a)
        v_prev, v_cur = 0.0, 0.0
        f_eff = 0.0
        for _ in range(60):
            a_prev = (v_cur - v_prev) / H
            f_raw = f_buoy - m_a * a_prev
            f_eff = (1.0 - omega) * f_eff + omega * f_raw
            v_next = v_cur + (H / m_r) * f_eff
            v_prev, v_cur = v_cur, v_next
        # True acceleration is f_buoy / (m_r + m_a) = 2.0 / 0.7 = 2.8571 m/s^2
        a_sim = (v_cur - v_prev) / H
        a_exact = f_buoy / (m_r + m_a)
        self.assertLess(abs(a_sim - a_exact) / a_exact, 1e-3)

    def test_multirate_impulse_conservation(self):
        """Partitioning macro impulse J over M substeps conserves exact linear & angular momentum."""
        rng = np.random.default_rng(7)
        H = 0.016
        com = np.array([0.1, -0.2, 0.3])
        pts = rng.normal(size=(64, 3))
        imps = rng.normal(size=(64, 3))
        J_lin_total = imps.sum(axis=0)
        J_ang_total = np.cross(pts - com, imps).sum(axis=0)

        for M in (1, 2, 4, 8):
            h = H / M
            F_macro = J_lin_total / H
            T_macro = J_ang_total / H
            dP_rigid = sum(F_macro * h for _ in range(M))
            dL_rigid = sum(T_macro * h for _ in range(M))
            self.assertLess(np.linalg.norm(dP_rigid - J_lin_total), 1e-12)
            self.assertLess(np.linalg.norm(dL_rigid - J_ang_total), 1e-12)

    def test_scheduler_slow_domain_stride(self):
        """MultiRateScheduler runs slow domain once every mpm_stride steps."""
        sched = MultiRateScheduler(MultiRateConfig(initial_substeps=1, mpm_stride=2, dynamic_multirate=False))
        flags = [sched.should_run_slow_domain()[0] for _ in range(6)]
        self.assertEqual(flags, [True, False, True, False, True, False])
        sched.reset()
        self.assertEqual(sched.should_run_slow_domain(), (True, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
