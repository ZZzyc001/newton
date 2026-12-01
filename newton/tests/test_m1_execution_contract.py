# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for M1 Layer 1 GPU Execution & Memory Contract primitives."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np

SOLVERS_ROOT = Path(__file__).resolve().parents[1] / "_src" / "solvers"


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, SOLVERS_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestM1ExecutionContract(unittest.TestCase):
    def test_rbm_basis_orthonormality_and_pinning(self):
        cs = _load_mod("coarse_space_gpu", "elastic_ogc/coarse_space_gpu.py")
        # 2x2x2 cube of vertices, 2 clusters, first 2 vertices pinned
        verts = np.array(
            [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
            dtype=np.float64,
        )
        f2c = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        pinned = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int32)
        P = cs.build_rbm_basis_cpu(verts, f2c, num_clusters=2, pinned=pinned)
        self.assertIsNotNone(P)
        assert P is not None
        self.assertEqual(P.ndim, 3)
        self.assertEqual(P.shape[1:], (8, 3))
        # Pinned vertices strictly zero across all modes
        self.assertEqual(float(np.max(np.abs(P[:, :2, :]))), 0.0)
        # Every mode is unit-normalized
        norms = np.linalg.norm(P.reshape(P.shape[0], -1), axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_cfl_safe_skip_bounds(self):
        # Load pure-Python CFL math directly without importing warp
        src = (SOLVERS_ROOT / "implicit_mpm" / "lazy_vdb_cache.py").read_text()
        ns: dict = {"__name__": "test_cfl"}
        import math
        ns["math"] = math
        start = src.index("def compute_cfl_safe_skip(")
        end = src.index("@wp.kernel")
        exec(src[start:end], ns)
        fn = ns["compute_cfl_safe_skip"]

        # Halo=2, dx=0.02m, v_max=1.0 m/s, dt=0.005s -> disp=0.005m, eff_halo*dx=0.03m -> K=6
        self.assertEqual(fn(2, 0.02, 1.0, 0.005, safety_margin=0.5, max_skip=16), 6)
        # Fast flow: disp=0.05m > eff_halo*dx=0.03m -> K=0 (must check every step)
        self.assertEqual(fn(2, 0.02, 10.0, 0.005, safety_margin=0.5, max_skip=16), 0)
        # Static/near-zero velocity -> clamped to max_skip
        self.assertEqual(fn(2, 0.02, 0.0, 0.005, safety_margin=0.5, max_skip=12), 12)
        # Invalid dt/dx -> 0
        self.assertEqual(fn(2, 0.0, 1.0, 0.005), 0)
        self.assertEqual(fn(2, 0.02, 1.0, 0.0), 0)

    def test_graph_mode_inference_contract(self):
        da = _load_mod("domain_adapters", "coupled/domain_adapters.py")

        class SolverMuJoCo:
            pass

        class SolverElasticOGC:
            graph_mode = "recordable"

        class SolverImplicitMPM:
            pass

        class CustomDynamic:
            pass

        self.assertEqual(da.infer_solver_graph_mode(SolverMuJoCo()), "owns_graph")
        self.assertEqual(da.infer_solver_graph_mode(SolverElasticOGC()), "recordable")
        self.assertEqual(da.infer_solver_graph_mode(SolverImplicitMPM()), "dynamic")
        self.assertEqual(da.infer_solver_graph_mode(CustomDynamic()), "dynamic")
        self.assertEqual(da.RigidDomainAdapter(SolverMuJoCo()).graph_mode, "owns_graph")
        self.assertEqual(da.ElasticDomainAdapter(SolverElasticOGC()).graph_mode, "recordable")

    def test_p2g_8color_disjoint_stencils(self):
        p2g = _load_mod("p2g_colored", "implicit_mpm/p2g_colored.py")
        self.assertTrue(p2g.verify_color_stencil_disjoint_cpu(8, 8, 8))


if __name__ == "__main__":
    unittest.main()
