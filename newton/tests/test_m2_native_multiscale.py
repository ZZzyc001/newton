# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for M2 Layer 2 Data-Structure-Native Multiscale Preconditioners."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import unittest

import numpy as np

SOLVERS_ROOT = Path(__file__).resolve().parents[1] / "_src" / "solvers"


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, SOLVERS_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestM2NativeMultiscale(unittest.TestCase):
    def test_coarse_voxel_2level_vcycle_beats_jacobi_cg(self):
        mg = _load_mod("coarse_voxel_mg", "implicit_mpm/coarse_voxel_mg.py")
        nx, ny, nz = 12, 12, 12
        active = np.ones((nx, ny, nz), dtype=bool)
        # Smooth + high-frequency RHS on stiff elliptic pressure problem (alpha << beta/dx^2)
        g = np.indices((nx, ny, nz), dtype=np.float64)
        b = np.sin(np.pi * (g[0] + 0.5) / nx) * np.sin(np.pi * (g[1] + 0.5) / ny) * np.sin(np.pi * (g[2] + 0.5) / nz)
        b += 0.2 * np.cos(3.0 * np.pi * g[0] / nx)

        x_jac, tel_jac = mg.solve_coarse_voxel_pcg_cpu(
            b, active, dx=0.05, alpha=1.0e-3, beta=1.0,
            config=mg.CoarseVoxelMGConfig(max_iters=80, rel_tol=1.0e-5, use_vcycle=False),
        )
        x_mg, tel_mg = mg.solve_coarse_voxel_pcg_cpu(
            b, active, dx=0.05, alpha=1.0e-3, beta=1.0,
            config=mg.CoarseVoxelMGConfig(max_iters=80, rel_tol=1.0e-5, use_vcycle=True, coarse_iters=12),
        )
        # V-Cycle PCG must converge to same solution in dramatically fewer iterations (< 1/3 of Jacobi!)
        self.assertLessEqual(tel_mg.final_residual, 1.0e-5 * tel_mg.initial_residual * 1.01)
        self.assertLess(tel_mg.iterations, tel_jac.iterations // 2)
        self.assertLess(tel_mg.contraction_rate, tel_jac.contraction_rate)
        np.testing.assert_allclose(x_mg, x_jac, rtol=1e-3, atol=1e-5)

    def test_morton_geometric_hierarchy_rotation_invariance_and_compactness(self):
        # Load mas_preconditioner & geometric_morton under lightweight synthetic parent package
        pkg = types.ModuleType("_test_eogc")
        pkg.__path__ = [str(SOLVERS_ROOT / "elastic_ogc")]
        sys.modules["_test_eogc"] = pkg
        mas = _load_mod("_test_eogc.mas_preconditioner", "elastic_ogc/mas_preconditioner.py")
        gm = _load_mod("_test_eogc.geometric_morton", "elastic_ogc/geometric_morton.py")
        h8 = _load_mod("_test_eogc.hex8_sri", "elastic_ogc/hex8_sri.py")

        verts, hexes = h8.build_hex_box_cpu(16, 2, 2, 1.0, 0.1, 0.1)
        edges = h8.edges_from_hexes(hexes)

        lv_bfs = mas.build_mas_hierarchy_cpu(len(verts), edges, max_cluster_size=8, max_levels=4)
        lv_morton = gm.build_geometric_morton_hierarchy_cpu(verts, max_cluster_size=8, max_levels=4)
        self.assertGreaterEqual(len(lv_morton), 2)
        self.assertEqual(lv_morton[0].fine_to_cluster.shape, (len(verts),))

        # Check cluster geometric compactness (mean cluster diameter)
        def _mean_diam(lv):
            diams = []
            for c in range(lv.num_clusters):
                pts = verts[lv.fine_to_cluster == c]
                if len(pts) >= 2:
                    diams.append(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))))
            return float(np.mean(diams))

        self.assertLessEqual(_mean_diam(lv_morton[0]), _mean_diam(lv_bfs[0]) + 1e-6)

        # Rotation invariance via PCA alignment (45-deg arbitrary 3D rotation)
        theta = np.deg2rad(45.0)
        R = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
        lv_rot = gm.build_geometric_morton_hierarchy_cpu(verts @ R.T, max_cluster_size=8, max_levels=4)
        self.assertAlmostEqual(_mean_diam(lv_morton[0]), _mean_diam(lv_rot[0]), delta=0.05)

    def test_edge_colored_contacts_and_deterministic_per_world_sorting(self):
        ec = _load_mod("edge_colored_pgs", "steel/edge_colored_pgs.py")
        rng = np.random.default_rng(7)

        # Build a dense 3D 4x4x4 cube-stack contact graph (64 bodies + ground=-1)
        ba, bb, wids, pos = [], [], [], []
        for ix in range(4):
            for iy in range(4):
                for iz in range(4):
                    b = (iz * 4 + iy) * 4 + ix
                    if iz == 0:
                        ba.append(b); bb.append(-1); wids.append(0); pos.append([ix * 0.1, iy * 0.1, 0.0])
                    else:
                        b_below = ((iz - 1) * 4 + iy) * 4 + ix
                        ba.append(b); bb.append(b_below); wids.append(0); pos.append([ix * 0.1, iy * 0.1, iz * 0.1])
                    if ix + 1 < 4:
                        ba.append(b); bb.append(b + 1); wids.append(0); pos.append([(ix + 0.5) * 0.1, iy * 0.1, iz * 0.1])
                    if iy + 1 < 4:
                        ba.append(b); bb.append(b + 4); wids.append(0); pos.append([ix * 0.1, (iy + 0.5) * 0.1, iz * 0.1])
        ba_arr = np.asarray(ba, dtype=np.int32)
        bb_arr = np.asarray(bb, dtype=np.int32)
        w_arr = np.asarray(wids, dtype=np.int32)
        p_arr = np.asarray(pos, dtype=np.float64)

        colors, n_colors = ec.edge_color_contacts_cpu(ba_arr, bb_arr, max_colors=16)
        self.assertGreater(n_colors, 0)
        self.assertLessEqual(n_colors, 12)
        self.assertTrue(np.all(colors >= 0))
        self.assertTrue(ec.verify_edge_coloring_cpu(ba_arr, bb_arr, colors))

        # Verify bit-identical canonical contact ordering under random shuffling
        perm1 = rng.permutation(len(ba_arr))
        perm2 = rng.permutation(len(ba_arr))
        ord1 = ec.deterministic_contact_order_cpu(w_arr[perm1], ba_arr[perm1], bb_arr[perm1], p_arr[perm1])
        ord2 = ec.deterministic_contact_order_cpu(w_arr[perm2], ba_arr[perm2], bb_arr[perm2], p_arr[perm2])
        np.testing.assert_array_equal(ba_arr[perm1][ord1], ba_arr[perm2][ord2])
        np.testing.assert_array_equal(bb_arr[perm1][ord1], bb_arr[perm2][ord2])


if __name__ == "__main__":
    unittest.main()
