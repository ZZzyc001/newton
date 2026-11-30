# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Stage 1 elastic_ogc modules (MAS hierarchy, OGC barrier, cloth hinges)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "newton" / "_src" / "solvers"))
from elastic_ogc.hex8_sri import build_hex_box_cpu, precompute_hex8_sri_shape_grads_cpu
from elastic_ogc.mas_preconditioner import build_mas_hierarchy_cpu
from elastic_ogc.ogc_contact import eval_ogc_cubic_barrier_cpu
from elastic_ogc.solver_elastic_ogc import build_cloth_hinges_cpu


class TestElasticOGCLocal(unittest.TestCase):
    def test_mas_hierarchy_coarsens_to_single_global_cluster(self):
        # 20x2x2 cantilever grid (189 vertices)
        nx, ny, nz = 20, 2, 2
        edges = []

        def vid(i, j, k):
            return (k * (ny + 1) + j) * (nx + 1) + i

        for k in range(nz + 1):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    u = vid(i, j, k)
                    if i < nx:
                        edges.append((u, vid(i + 1, j, k)))
                    if j < ny:
                        edges.append((u, vid(i, j + 1, k)))
                    if k < nz:
                        edges.append((u, vid(i, j, k + 1)))

        levels = build_mas_hierarchy_cpu((nx + 1) * (ny + 1) * (nz + 1), edges, max_cluster_size=8, max_levels=6)
        self.assertGreaterEqual(len(levels), 2)
        self.assertEqual(levels[-1].num_clusters, 1, "Coarsest level must be a single global cluster")
        self.assertLessEqual(levels[-1].cluster_size, 8)
        for lv in levels:
            self.assertEqual(len(lv.fine_to_cluster), 189)
            self.assertTrue(np.all(lv.fine_to_cluster >= 0))
            self.assertTrue(np.all(lv.fine_to_slot < lv.cluster_size))

    def test_ogc_cubic_barrier_c2_continuity(self):
        d_hat = 0.005
        k = 5000.0
        # Zero outside d_hat
        self.assertEqual(eval_ogc_cubic_barrier_cpu(0.006, d_hat, k), (0.0, 0.0, 0.0))
        self.assertEqual(eval_ogc_cubic_barrier_cpu(d_hat, d_hat, k), (0.0, 0.0, 0.0))
        # Finite-difference check inside (0, d_hat)
        d = 0.002
        eps = 1.0e-7
        e0, g0, h0 = eval_ogc_cubic_barrier_cpu(d, d_hat, k)
        ep, gp, _ = eval_ogc_cubic_barrier_cpu(d + eps, d_hat, k)
        em, gm, _ = eval_ogc_cubic_barrier_cpu(d - eps, d_hat, k)
        self.assertGreater(e0, 0.0)
        self.assertLess(g0, 0.0)
        self.assertGreater(h0, 0.0)
        self.assertAlmostEqual((ep - em) / (2.0 * eps), g0, places=3)
        self.assertAlmostEqual((gp - gm) / (2.0 * eps), h0, places=1)

    def test_cloth_hinges_planar_zero_residual(self):
        # 2 triangles sharing edge (0, 1) on z=0 plane: planar configuration must have sum_a c_a x_a = 0!
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -1.0, 0.0]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int32)
        hinges, weights = build_cloth_hinges_cpu(verts, tris)
        self.assertEqual(len(hinges), 1)
        q = sum(weights[0, a] * verts[hinges[0, a]] for a in range(4))
        self.assertLess(np.linalg.norm(q), 1.0e-5)

    def test_hex8_sri_partition_of_unity_and_volume(self):
        v, h = build_hex_box_cpu(4, 2, 2, 0.8, 0.2, 0.2)
        Bg, wg, Bc, vh = precompute_hex8_sri_shape_grads_cpu(v, h)
        self.assertAlmostEqual(float(vh.sum()), 0.8 * 0.2 * 0.2, places=6)
        # Sum of shape gradients across 8 nodes must be identically zero (rigid translation invariance)
        self.assertLess(float(np.max(np.abs(Bc.sum(axis=1)))), 1.0e-6)
        self.assertLess(float(np.max(np.abs(Bg.sum(axis=2)))), 1.0e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
