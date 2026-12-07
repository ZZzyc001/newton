# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Wave 2 Newton Next features (CPU-safe, no GPU or warp required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

SOLVERS_ROOT = Path(__file__).resolve().parents[1] / "_src" / "solvers"


def _load_module(name: str, rel_path: str):
    path = SOLVERS_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_mr_mod = _load_module("_w2_multirate_scheduler", "coupled/multirate_scheduler.py")
_hex_mod = _load_module("_w2_hex8_sri", "elastic_ogc/hex8_sri.py")
_ogc_mod = _load_module("_w2_ogc_contact", "elastic_ogc/ogc_contact.py")

# Load solver_elastic_ogc pure-CPU helpers via temporary package stubs (no warp needed on CPU)
import types as _types
for _pkg_name, _path in [
    ("_w2_eo_root", SOLVERS_ROOT / "elastic_ogc"),
]:
    if _pkg_name not in sys.modules:
        _m = _types.ModuleType(_pkg_name)
        _m.__path__ = [str(_path)]
        sys.modules[_pkg_name] = _m
for _sub, _rel in [
    ("_w2_eo_root.coarse_space_gpu", "elastic_ogc/coarse_space_gpu.py"),
    ("_w2_eo_root.geometric_morton", "elastic_ogc/geometric_morton.py"),
    ("_w2_eo_root.hex8_sri", "elastic_ogc/hex8_sri.py"),
    ("_w2_eo_root.mas_preconditioner", "elastic_ogc/mas_preconditioner.py"),
    ("_w2_eo_root.ogc_contact", "elastic_ogc/ogc_contact.py"),
]:
    _load_module(_sub, _rel)
_eo_mod = _load_module("_w2_eo_root.solver_elastic_ogc", "elastic_ogc/solver_elastic_ogc.py")

CouplingTelemetry = _mr_mod.CouplingTelemetry
MultiRateConfig = _mr_mod.MultiRateConfig
MultiRateScheduler = _mr_mod.MultiRateScheduler
build_hex_box_cpu = _hex_mod.build_hex_box_cpu
edges_from_hexes = _hex_mod.edges_from_hexes
precompute_hex8_sri_shape_grads_cpu = _hex_mod.precompute_hex8_sri_shape_grads_cpu
eval_ogc_cubic_barrier_cpu = _ogc_mod.eval_ogc_cubic_barrier_cpu
eval_ogc_point_tri_bary_cpu = _ogc_mod.eval_ogc_point_tri_bary_cpu
eval_ogc_seg_seg_params_cpu = _ogc_mod.eval_ogc_seg_seg_params_cpu
eval_tri_svk_plane_stress_cpu = _eo_mod.eval_tri_svk_plane_stress_cpu


class TestWave2Features(unittest.TestCase):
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

    def test_2d_svk_plane_stress_grad_and_spd_hessian(self):
        # Right triangle in XY plane; test both tension (exact tangent) and compression (SPD projected)
        X0 = np.array([0.0, 0.0, 0.0])
        X1 = np.array([0.1, 0.0, 0.0])
        X2 = np.array([0.0, 0.1, 0.0])
        E, nu, t = 1.0e5, 0.30, 0.002

        # Small uniaxial stretch eps_x = 0.02 with free transverse Poisson contraction -nu * eps_x
        eps_x = 0.02
        eps_y = -nu * eps_x
        x0 = X0.copy()
        x1 = np.array([0.1 * (1.0 + eps_x), 0.0, 0.003])
        x2 = np.array([0.0, 0.1 * (1.0 + eps_y), -0.002])

        en, grad, H = eval_tri_svk_plane_stress_cpu(x0, x1, x2, X0, X1, X2, E, nu, t)
        self.assertGreater(en, 0.0)
        # Newton's 3rd law: sum of nodal gradients == 0
        self.assertLess(float(np.linalg.norm(grad.sum(axis=0))), 1e-12)
        # Finite-difference check on gradient
        fd_eps = 1e-6
        xs = [x0, x1, x2]
        for k in range(3):
            for c in range(3):
                xp = [v.copy() for v in xs]
                xm = [v.copy() for v in xs]
                xp[k][c] += fd_eps
                xm[k][c] -= fd_eps
                ep, _, _ = eval_tri_svk_plane_stress_cpu(xp[0], xp[1], xp[2], X0, X1, X2, E, nu, t)
                em, _, _ = eval_tri_svk_plane_stress_cpu(xm[0], xm[1], xm[2], X0, X1, X2, E, nu, t)
                self.assertAlmostEqual(float(grad[k, c]), (ep - em) / (2.0 * fd_eps), delta=1e-4)
        # Hessian must be symmetric and PSD (even under compression/buckling!)
        self.assertLess(float(np.max(np.abs(H - H.T))), 1e-10)
        evals = np.linalg.eigvalsh(H)
        self.assertGreaterEqual(float(evals.min()), -1e-9)

        # Pure compression check: SPD projection keeps all eigenvalues >= 0
        _, _, H_comp = eval_tri_svk_plane_stress_cpu(
            X0, np.array([0.08, 0.0, 0.0]), np.array([0.0, 0.08, 0.0]), X0, X1, X2, E, nu, t
        )
        self.assertGreaterEqual(float(np.linalg.eigvalsh(H_comp).min()), -1e-9)

    def test_ogc_vf_and_ee_closest_point_primitives(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        # Interior point directly above triangle
        d, (w0, w1, w2) = eval_ogc_point_tri_bary_cpu(np.array([0.25, 0.25, 0.002]), a, b, c)
        self.assertAlmostEqual(d, 0.002, places=9)
        self.assertAlmostEqual(w0 + w1 + w2, 1.0, places=9)
        self.assertAlmostEqual(w1, 0.25, places=9)
        self.assertAlmostEqual(w2, 0.25, places=9)

        # Skew crossing segments separated by dz = 0.003 at midpoints
        d_ee, s, t = eval_ogc_seg_seg_params_cpu(
            np.array([-1.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, -1.0, 0.003]),
            np.array([0.0, 1.0, 0.003]),
        )
        self.assertAlmostEqual(d_ee, 0.003, places=9)
        self.assertAlmostEqual(s, 0.5, places=9)
        self.assertAlmostEqual(t, 0.5, places=9)

        # Cubic OGC barrier C^2 continuity
        e0, g0, h0 = eval_ogc_cubic_barrier_cpu(0.001, 0.002, 100.0)
        self.assertGreater(e0, 0.0)
        self.assertLess(g0, 0.0)
        self.assertGreater(h0, 0.0)
        self.assertEqual(eval_ogc_cubic_barrier_cpu(0.002, 0.002, 100.0), (0.0, 0.0, 0.0))

    def test_batched_elastic_domain_adapter_contract(self) -> None:
        import inspect

        mod = _load_module("_w2_domain_adapters", "coupled/domain_adapters.py")
        self.assertTrue(hasattr(mod, "BatchedElasticDomainAdapter"))
        self.assertEqual(mod.BatchedElasticDomainAdapter.domain_kind, "elastic")
        sig = inspect.signature(mod.MPMDomainAdapter.sync_deformable_colliders)
        self.assertIn("sync_velocities", sig.parameters)


if __name__ == "__main__":
    unittest.main()
