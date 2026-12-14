# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for M4 Layer 4 Topology- & Physics-Driven Adaptive Runtime & Agent Contract."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1] / "_src"


def _load_runtime_package():
    """Load newton._src.runtime cleanly on CPU without triggering warp import."""
    for pkg_name, path in [
        ("_rt_root", SRC_ROOT),
        ("_rt_root.solvers", SRC_ROOT / "solvers"),
        ("_rt_root.solvers.coupled", SRC_ROOT / "solvers" / "coupled"),
        ("_rt_root.runtime", SRC_ROOT / "runtime"),
    ]:
        if pkg_name not in sys.modules:
            m = types.ModuleType(pkg_name)
            m.__path__ = [str(path)]
            sys.modules[pkg_name] = m

    def _load(full_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(full_name, file_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("_rt_root.solvers.coupled.interface_coupling", SRC_ROOT / "solvers" / "coupled" / "interface_coupling.py")
    intro = _load("_rt_root.runtime.introspector", SRC_ROOT / "runtime" / "introspector.py")
    pol = _load("_rt_root.runtime.policy", SRC_ROOT / "runtime" / "policy.py")
    gov = _load("_rt_root.runtime.governor", SRC_ROOT / "runtime" / "governor.py")
    diag = _load("_rt_root.runtime.diagnostics", SRC_ROOT / "runtime" / "diagnostics.py")
    return intro, pol, gov, diag


class TestM4AdaptiveRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.intro, cls.pol, cls.gov, cls.diag = _load_runtime_package()

    def test_slender_rotated_elastic_auto_selects_sri_hex8_and_sa_amg(self):
        # 10:1 slender beam rotated arbitrarily by 37 deg in 3D (no scene name!)
        xs = np.linspace(0.0, 1.0, 11)
        ys = np.linspace(0.0, 0.1, 3)
        zs = np.linspace(0.0, 0.1, 3)
        pts = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
        th = np.deg2rad(37.0)
        R = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
        desc = self.intro.SceneIntrospector.inspect_arrays(
            domains_present=("elastic",),
            deformable_verts=pts @ R.T,
            poissons_ratios=[0.30],
            num_elements=40,
        )
        self.assertAlmostEqual(desc.max_aspect_ratio, 10.0, delta=0.2)
        plan = self.pol.PolicySynthesizer.synthesize(desc, self.pol.UserPreference(priority="high_fidelity"))
        self.assertEqual(plan.discretization.elastic_element, "sri_hex8")
        self.assertEqual(plan.preconditioner.elastic_precond, "morton_sa_amg_gpu")
        self.assertGreaterEqual(plan.preconditioner.elastic_sa_omega, 0.45)
        self.assertEqual(plan.graph_ownership["elastic"], "recordable")

        # Moderate Timoshenko slender beam (aspect = 3.5 >= 3.0) must also auto-select sri_hex8
        xs2 = np.linspace(0.0, 0.28, 9)
        ys2 = np.linspace(0.0, 0.08, 3)
        zs2 = np.linspace(0.0, 0.08, 3)
        pts2 = np.array([[x, y, z] for x in xs2 for y in ys2 for z in zs2], dtype=np.float64)
        desc2 = self.intro.SceneIntrospector.inspect_arrays(
            domains_present=("elastic",),
            deformable_verts=pts2,
            poissons_ratios=[0.20],
            num_elements=32,
        )
        self.assertAlmostEqual(desc2.max_aspect_ratio, 3.5, delta=0.1)
        plan2 = self.pol.PolicySynthesizer.synthesize(desc2)
        self.assertEqual(plan2.discretization.elastic_element, "sri_hex8")

    def test_dense_large_rigid_stack_auto_sizes_buffers_and_selects_edge_colored_gs(self):
        desc = self.intro.SceneIntrospector.inspect_arrays(
            domains_present=("rigid",),
            body_masses=np.ones(1024, dtype=np.float64),
            num_worlds=1,
        )
        plan = self.pol.PolicySynthesizer.synthesize(desc)
        self.assertEqual(plan.preconditioner.rigid_pgs_mode, "edge_colored_global_gs")
        # Must prevent silent contact truncation (76k+ contacts on 1024 cubes -> buffer > 100k!)
        self.assertGreaterEqual(plan.buffers.rigid_contact_max, 100_000)
        self.assertGreaterEqual(plan.buffers.free_body_constraint_max, 3 * plan.buffers.rigid_contact_max)

    def test_sparse_zero_g_ballistic_cloud_uses_low_launch_jacobi_and_compact_buffers(self):
        # 5000 well-separated boxes on a 0.40 m pitch lattice in 0g (pf ~ 0.001)
        xs = np.linspace(0.0, 6.4, 17)
        ys = np.linspace(0.0, 6.4, 17)
        zs = np.linspace(0.0, 6.8, 18)
        pts = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)[:5000]
        exts = np.full((5000, 3), 0.04, dtype=np.float64)
        desc = self.intro.SceneIntrospector.inspect_arrays(
            domains_present=("rigid",),
            body_masses=np.full(5000, 0.05, dtype=np.float64),
            body_positions=pts,
            body_extents=exts,
            gravity_mag=0.0,
            has_static_enclosure=False,
            num_worlds=1,
        )
        self.assertLess(desc.packing_fraction, 0.02)
        plan = self.pol.PolicySynthesizer.synthesize(desc)
        self.assertEqual(plan.preconditioner.rigid_pgs_mode, "parallel_global_jacobi")
        self.assertLess(plan.buffers.rigid_contact_max, 30_000)

    def test_compact_vs_diffuse_coupling_tier_and_deterministic_p2g(self):
        # Compact high-impedance smooth interface -> Tier C exact local Schur
        desc_c = self.intro.SceneIntrospector.inspect_arrays(
            domains_present=("rigid", "elastic"),
            body_masses=np.array([0.10]),
            barrier_stiffness_n_m=50_000.0,
            support_stiffness_n_m=100.0,
            interface_dofs=6,
            has_nonsmooth_contact_or_plasticity=False,
        )
        plan_c = self.pol.PolicySynthesizer.synthesize(desc_c)
        self.assertEqual(plan_c.coupling.tier, "tier_c_local_schur")

        # Diffuse high-impedance non-smooth fluid-cloth -> Tier B; one order-independent P2G route at every scale
        # (continuum walls are handled inside the MPM step since v1.1: the plan carries no seal switch)
        desc_b = self.intro.SceneIntrospector.inspect_arrays(
            domains_present=("mpm", "cloth"),
            num_particles=200_000,
            fluid_density_kg_m3=1000.0,
            fluid_volume_m3=0.05,
            body_masses=np.array([1.0]),
            interface_dofs=1200,
            has_nonsmooth_contact_or_plasticity=True,
        )
        plan_b = self.pol.PolicySynthesizer.synthesize(desc_b, self.pol.UserPreference(require_determinism=True))
        self.assertEqual(plan_b.coupling.tier, "tier_b_robin_anderson")
        self.assertNotIn("use_analytic_subvoxel_seal", plan_b.to_dict()["discretization"])
        self.assertNotIn("min_clearance_to_voxel_ratio", desc_b.to_dict())
        self.assertEqual(plan_b.discretization.mpm_p2g_mode, "fem_gather")
        plan_small = self.pol.PolicySynthesizer.synthesize(
            self.intro.SceneIntrospector.inspect_arrays(
                domains_present=("mpm",), num_particles=2_000, fluid_density_kg_m3=1000.0, fluid_volume_m3=0.002
            ),
            self.pol.UserPreference(),
        )
        self.assertEqual(plan_small.discretization.mpm_p2g_mode, "fem_gather")  # no particle-count switch
        # One MPM route at every scale (no particle-count switch); the opt-out restores plain sweeps
        self.assertEqual(plan_b.preconditioner.mpm_solver, "colored_gs_vcycle")
        self.assertEqual(plan_small.preconditioner.mpm_solver, "colored_gs_vcycle")
        plan_v = self.pol.PolicySynthesizer.synthesize(desc_b, self.pol.UserPreference(pressure_vcycle=False))
        self.assertEqual(plan_v.preconditioner.mpm_solver, "colored_gs")

        # Verify ExecutionPlan JSON serialization round-trip
        parsed = json.loads(plan_b.to_json())
        self.assertEqual(parsed["coupling"]["tier"], "tier_b_robin_anderson")

    def test_runtime_governor_hysteresis_and_agent_diagnostics_contract(self):
        desc = self.intro.SceneIntrospector.inspect_arrays(
            domains_present=("rigid", "mpm"),
            body_masses=np.array([50.0]),
            fluid_density_kg_m3=1000.0,
            fluid_volume_m3=0.002,
            num_particles=50_000,
        )
        plan = self.pol.PolicySynthesizer.synthesize(desc)
        self.assertEqual(plan.coupling.tier, "tier_a_explicit_substep")

        gov = self.gov.RuntimeGovernor(plan, conservation_tol=1e-3, hysteresis_steps=3)
        # Spike hotspot + high buffer occupancy + slow contraction + conservation drift
        act1 = gov.update(
            self.gov.RuntimeTelemetrySample(
                step=1,
                active_contacts=int(plan.buffers.rigid_contact_max * 0.9),
                contact_buffer_occupancy=0.90,
                hotspot_cfl_ratio=0.95,
                contraction_rate=0.85,
                interface_momentum_err=0.05,
            )
        )
        self.assertEqual(act1.new_substeps_M, 2)
        self.assertTrue(act1.refactor_preconditioner)
        self.assertIsNotNone(act1.resize_contact_buffer_to)
        self.assertEqual(act1.recommended_coupling_tier, "tier_b_robin_anderson")

        # Hysteresis: 2 quiet steps must NOT halve M yet; 3rd quiet step halves M -> 1
        for _ in range(2):
            act_q = gov.update(self.gov.RuntimeTelemetrySample(hotspot_cfl_ratio=0.1))
            self.assertEqual(act_q.new_substeps_M, 2)
        act_drop = gov.update(self.gov.RuntimeTelemetrySample(hotspot_cfl_ratio=0.1))
        self.assertEqual(act_drop.new_substeps_M, 1)

        # Build AgentDiagnosticsContract JSON report
        report = self.diag.AgentDiagnosticsContract.build_report(
            desc,
            plan,
            timing=self.diag.TimeBreakdownMs(collision_ms=0.8, p2g_transfer_ms=0.3, coarse_solve_ms=1.1, coupling_sync_ms=0.2),
            governor_signals=gov.signals_log,
            metrics={"vdb_hit_rate": 0.91},
        )
        payload = json.loads(report.to_json())
        self.assertNotIn("subvoxel_gap_detected", payload["health_signals"])
        self.assertIn("contact_buffer_resized", payload["health_signals"])
        self.assertIn("interface_conservation_drift", payload["health_signals"])
        self.assertGreaterEqual(len(payload["actionable_knobs"]["recommended_actions"]), 3)
        self.assertAlmostEqual(payload["time_breakdown_ms"]["total_ms"], 2.4, places=3)


if __name__ == "__main__":
    unittest.main()
