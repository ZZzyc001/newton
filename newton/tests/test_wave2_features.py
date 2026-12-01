# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Wave 2 Newton Next features (CPU-safe, no GPU required)."""

from __future__ import annotations

import unittest

import numpy as np

from newton._src.solvers.coupled.multirate_scheduler import (
    CouplingTelemetry,
    MultiRateConfig,
    MultiRateScheduler,
)
from newton._src.solvers.elastic_ogc.hex8_sri import (
    build_hex_box_cpu,
    edges_from_hexes,
    precompute_hex8_sri_shape_grads_cpu,
)
from newton._src.solvers.implicit_mpm.analytic_sdf_seal import AnalyticVesselSealConfig


class TestWave2Features(unittest.TestCase):
    def test_analytic_vessel_seal_config_defaults(self):
        cfg = AnalyticVesselSealConfig(
            box_min=(-0.21, -0.10, 0.0),
            box_max=(0.21, 0.10, 0.60),
            baffle_min=(-0.01, -0.10, 0.06),
            baffle_max=(0.01, 0.10, 0.60),
            piston_body_idx=0,
            piston_xy_min=(-0.21, -0.10),
            piston_xy_max=(-0.01, 0.10),
            piston_local_z_bottom=-0.01,
            margin=0.001,
        )
        self.assertEqual(cfg.piston_body_idx, 0)
        self.assertAlmostEqual(cfg.margin, 0.001)
        self.assertLess(cfg.box_min[0], cfg.box_max[0])

    def test_multirate_config_graph_pool_telemetry(self):
        cfg = MultiRateConfig(initial_substeps=2, min_substeps=1, max_substeps=4, enable_fast_graph=True)
        sched = MultiRateScheduler(cfg)
        self.assertTrue(cfg.enable_fast_graph)
        self.assertIsInstance(sched.telemetry, CouplingTelemetry)
        self.assertEqual(sched.telemetry.fast_graph_captures, 0)
        self.assertEqual(sched.telemetry.fast_graph_hits, 0)

    def test_hex8_sri_cantilever_mesh_topology(self):
        verts, hexes = build_hex_box_cpu(10, 2, 2, 1.0, 0.1, 0.1)
        self.assertEqual(verts.shape, (11 * 3 * 3, 3))
        self.assertEqual(hexes.shape, (40, 8))
        B_g, w_g, B_c, vol = precompute_hex8_sri_shape_grads_cpu(verts, hexes)
        self.assertAlmostEqual(float(vol.sum()), 1.0 * 0.1 * 0.1, places=6)
        self.assertAlmostEqual(float(w_g.sum()), 1.0 * 0.1 * 0.1, places=6)
        # Partition of unity: sum_a B_center[e, a, :] == 0
        self.assertLess(float(np.max(np.abs(B_c.sum(axis=1)))), 1e-5)
        self.assertLess(float(np.max(np.abs(B_g.sum(axis=2)))), 1e-5)
        edges = edges_from_hexes(hexes)
        self.assertGreater(len(edges), 100)


if __name__ == "__main__":
    unittest.main()
