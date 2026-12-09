# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the v1.1 Step 2 runtime migration (pure NumPy; runnable as a script without Warp).

The analytic seal route is gone: continuum walls are handled inside the MPM step (swept push-back, thin-wall transfer
mask, implicit density projection). Covers the derived density-projection tolerance / iteration cap, the derived
rigid + MPM coupling recipe (world-count invariant), the fixed / sparse grid rule for moving containers, the rigid gap
bound from authored clearances, the absence of seal fields in plans and descriptors, and the retired registry entries.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest

SRC_ROOT = Path(__file__).resolve().parents[1] / "_src"
RT_DIR = SRC_ROOT / "runtime"
COUPLED_DIR = SRC_ROOT / "solvers" / "coupled"
PKG = "_wsv11_root"

RETIRED_RIGID_MPM_34 = (
    "SEAL_COUPLING_MIN_SUBSTEPS", "SEAL_ADDED_MASS_OMEGA_HIGH_Z", "SEAL_HIGH_IMPEDANCE_Z", "RIGID_MPM_ADDED_MASS_OMEGA",
    "SEAL_MAX_COUPLING_ACCEL", "LARGE_FSI_MPM_STRIDE", "RIGID_MPM_MAX_COUPLING_ACCEL", "LARGE_FSI_EXTRAP_BETA",
    "RIGID_MPM_MAX_SUBSTEPS",
)
RETIRED_33_SAMPLE = (
    "MPM_TOLERANCE", "MPM_MAX_ITERATIONS_CAP", "MPM_MIN_ITERATIONS", "MPM_ITERATIONS_PER_BUDGET_ITER",
    "RIGID_MPM_MAX_ITERATIONS", "LARGE_FSI_MPM_MAX_ITERATIONS", "SEAL_MPM_MIN_ITERATIONS", "SEAL_MPM_TOLERANCE",
    "MPM_BAFFLE_MIN_ITERATIONS", "MPM_BAFFLE_DEFAULT_SPACING_M", "MPM_BAFFLE_VOXEL_FLOOR_M", "SEAL_VOXEL_SIZE_MAX_M",
    "MPM_LARGE_FSI_PARTICLE_THRESHOLD", "LARGE_FSI_VOLUME_RECOVERY_TIME_MAX_S", "LARGE_FSI_VOLUME_RECOVERY_TARGET",
    "SEAL_VOLUME_RECOVERY_TIME_MAX_S", "SEAL_VOLUME_RECOVERY_TARGET", "SEAL_RIGID_GAP_MAX_M", "SEAL_RIGID_GAP_FRACTION",
    "VERTICAL_AXIS_MIN_FRACTION",
)


def _load_runtime():
    """Import newton._src.runtime under a stub root so no Warp-importing package __init__ runs."""
    for pkg_name, path in (
        (PKG, SRC_ROOT),
        (f"{PKG}.solvers", SRC_ROOT / "solvers"),
        (f"{PKG}.solvers.coupled", SRC_ROOT / "solvers" / "coupled"),
    ):
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(path)]
            sys.modules[pkg_name] = mod
    rt = importlib.import_module(f"{PKG}.runtime")
    names = ("legacy_calibration", "continuum_geometry", "multirate", "mpm_builder", "coupled_builder", "rigid_builder")
    return rt, {n: importlib.import_module(f"{PKG}.runtime.builders.{n}") for n in names}


def _prim(rt, kind, pos, dims, *, static, body=-1, mass=1.0, kin=False, waypoints=()):
    return rt.PrimitiveMeta(
        kind=kind, body_index=body, pos=tuple(pos), quat_wxyz=(1.0, 0.0, 0.0, 0.0), dims=dict(dims), is_static=static,
        is_kinematic=kin, mu=0.5, restitution=0.0, mass_kg=None if static else mass, kinematic_waypoints=tuple(waypoints),
    )


def _fluid(rt, lo, hi, *, spacing=0.005, kind="liquid", density=1000.0, rng=(0, 0)):
    return rt.FluidEntityMeta(
        kind=kind, particle_range=rng, particle_spacing_m=spacing, density_kg_m3=density, viscosity_pa_s=1.0e-3,
        friction_angle_deg=30.0 if kind == "granular" else 0.0, cohesion_pa=0.0, init_box_min=tuple(lo),
        init_box_max=tuple(hi), params={"fill_box_min": list(lo), "fill_box_max": list(hi)},
    )


def _plane(rt):
    return _prim(rt, "plane", (0.0, 0.0, 0.0), {"normal": [0.0, 0.0, 1.0]}, static=True)


def _tank(rt, *, static=True, kin=False, waypoints=(), mass=2.0, z=0.0, inner=(0.4, 0.4, 0.3)):
    return _prim(rt, "open_box", (0.0, 0.0, z), {"inner_size_m": list(inner), "wall_thickness_m": 0.01},
                 static=static, body=-1 if static else 0, mass=mass, kin=kin, waypoints=waypoints)


class TestV11Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt, cls.m = _load_runtime()
        cls.LC = cls.m["legacy_calibration"]

    def _md(self, **kw):
        return self.rt.ModelMetadata(**kw)

    def _pool(self):
        """Static 0.4 x 0.4 m tank with a 0.1 m liquid layer (dx = 0.01 m) and a floating box (Z = rho V / m = 2)."""
        rt = self.rt
        box = _prim(rt, "box", (0.0, 0.0, 0.12), {"half_extents_m": [0.05, 0.05, 0.05]}, static=False, body=0, mass=0.5)
        return self._md(primitives=[_plane(rt), _tank(rt), box], fluids=[_fluid(rt, (-0.2, -0.2, 0.0), (0.2, 0.2, 0.1))],
                        bodies_per_world=1)

    # -- density projection -------------------------------------------------------------------

    def test_density_projection_tolerance_and_iterations(self):
        rt, mpm = self.rt, self.m["mpm_builder"]
        pref = rt.UserPreference()
        md = self._pool()
        dx = mpm.voxel_size_m(md, pref)
        self.assertAlmostEqual(dx, 0.01)
        rec = mpm.continuum_boundary_recipe(md, mpm.mpm_recipe(md, pref, 0.05))
        # Tolerance (one-particle volume-fraction quantum) and Krylov bound are derived by the solver from the rest
        # volumes m_p / rho_0 passed with the projection mask (the seeding may be denser than (2 r_p)^3 per particle)
        l_f, _v = mpm.fluid_reference_scales(md, dx)
        self.assertAlmostEqual(l_f, 0.4)
        self.assertIsNone(rec["idp_tolerance"])
        self.assertIsNone(rec["idp_max_iterations"])
        self.assertEqual(rec["density_projection"], "idp")
        self.assertTrue(rec["particle_wall_pushback"] and rec["thin_wall_transfer_mask"])
        # Liquids run without native volume recovery; the pressure budget is the Krylov bound of conservation_tol
        self.assertIsNone(rec["volume_recovery_time"])
        budget = mpm.pressure_iteration_budget(md, pref, dx, pref.substep_dt_s)
        self.assertEqual((rec["tolerance"], rec["max_iterations"]), (budget["tolerance"], budget["max_iterations"]))
        self.assertEqual(rec["tolerance"], pref.conservation_tol)
        # Granular continua keep the native recovery (the request passes through) and are never projected
        sand = dataclasses.replace(md, fluids=[_fluid(rt, (-0.2, -0.2, 0.0), (0.2, 0.2, 0.1), kind="granular")])
        rec_s = mpm.continuum_boundary_recipe(sand, {**mpm.mpm_recipe(sand, pref, 0.05), "volume_recovery_time": 0.05})
        self.assertEqual((rec_s["density_projection"], rec_s["idp_tolerance"], rec_s["volume_recovery_time"]), ("none", None, 0.05))
        mixed = dataclasses.replace(md, fluids=list(md.fluids) + list(sand.fluids))
        rec_m = mpm.continuum_boundary_recipe(mixed, mpm.mpm_recipe(mixed, pref, 0.05))
        self.assertEqual((rec_m["density_projection"], rec_m["volume_recovery_time"]), ("idp", 0.05))
        # The base recipe carries no v1.1 field (every continuum route applies the boundary recipe on top)
        self.assertFalse(set(mpm.V11_CONFIG_FIELDS) & set(mpm.mpm_recipe(md, pref, 0.05)))

    # -- rigid + MPM coupling -----------------------------------------------------------------

    def _expected_coupling(self, md, pref, z_b):
        rigid, mr = self.m["rigid_builder"], self.m["multirate"]
        dx = self.m["mpm_builder"].voxel_size_m(md, pref)
        ts = mr.coupling_timescales(md, dx, pref.substep_dt_s)
        cfl = rigid.cfl_recipe(md, pref)
        plan = self.rt.plan_scene(md, pref).plan
        initial = max(1, plan.coupling.initial_substeps_M, cfl["k0"])
        # Explicit held-force windows only below unit added-mass ratio (Causin-Gerbeau-Nobile); omega = 1 (implicit MPM)
        stride = max(1, int(math.floor(ts["T"]))) if ts["Z_b"] < 1.0 else 1
        self.assertAlmostEqual(ts["Z_b"], z_b)
        return {
            "initial_substeps": initial,
            "max_substeps": max(initial, cfl["k_max"]),
            "mpm_stride": stride,
            "added_mass_omega": 1.0,
            "max_coupling_accel": 0.0,
            "dynamic_multirate": max(initial, cfl["k_max"]) > initial,
            "extrap_beta": 0.0,
            # v1.3 Phase 1.5 Track D: in-step coupling (the window starts from the body's non-fluid motion)
            "external_predictor": True,
        }

    def _recipe(self, md, pref):
        mpm, cb = self.m["mpm_builder"], self.m["coupled_builder"]
        planned = self.rt.plan_scene(md, pref)
        return cb.rigid_mpm_recipe(md, planned.descriptor, planned.plan, pref, mpm.voxel_size_m(md, pref))

    def test_rigid_mpm_recipe_is_derived_and_world_count_invariant(self):
        rt, mr = self.rt, self.m["multirate"]
        pref = rt.UserPreference()
        g = 9.81
        cases = []
        # (1) Floating box in a static tank: added mass = displaced liquid (rho V_b = 1 kg on 0.5 kg)
        pool = self._pool()
        cases.append((pool, 2.0))
        # (2) Spring-hung container carrying its liquid: added mass = the whole 2 kg of liquid on a 1 kg container
        cup = _tank(rt, static=False, mass=1.0, z=0.2, inner=(0.2, 0.2, 0.1))
        spring = rt.JointMeta(kind="spring_1d", joint_index=-1, parent_body=-1, child_body=0, axis=(0.0, 0.0, 1.0),
                              limits=None, stiffness=1000.0, damping=1.0, restitution=0.0, parent_primitive=-1, child_primitive=1)
        hung = self._md(primitives=[_plane(rt), cup], joints=[spring], fluids=[_fluid(rt, (-0.1, -0.1, 0.2), (0.1, 0.1, 0.25))],
                        bodies_per_world=1)
        cases.append((hung, 2.0))
        # (3) Confined piston (0.2 mm clearance < dx): added mass = the whole 1 kg column on a 0.2 kg piston
        bore = _tank(rt, inner=(0.1, 0.1, 0.3))
        piston = _prim(rt, "box", (0.0, 0.0, 0.15), {"half_extents_m": [0.0498, 0.0498, 0.02]}, static=False, body=0, mass=0.2)
        prism = rt.JointMeta(kind="prismatic", joint_index=0, parent_body=-1, child_body=0, axis=(0.0, 0.0, 1.0),
                             limits=None, stiffness=0.0, damping=0.0, restitution=0.0, parent_primitive=-1, child_primitive=1)
        confined = self._md(primitives=[bore, piston], joints=[prism], fluids=[_fluid(rt, (-0.05, -0.05, 0.0), (0.05, 0.05, 0.1))],
                            bodies_per_world=1)
        cases.append((confined, 5.0))
        for md, z_b in cases:
            rr = self._recipe(md, pref)
            self.assertEqual(rr["coupling"], self._expected_coupling(md, pref, z_b))
            # No world-count dependence
            batched = dataclasses.replace(md, num_worlds=64)
            self.assertEqual(self._recipe(batched, pref)["coupling"], rr["coupling"])
            self.assertEqual(self._recipe(batched, pref)["timescales"], rr["timescales"])
        # Reference speed of a column resting on its support: free fall over the column height
        v_ref, dz = mr.fluid_reference_speed(pool)
        self.assertAlmostEqual((v_ref, dz), (math.sqrt(2.0 * g * 0.1), 0.1))
        # Pool time scales by hand: advection over one cell, sloshing sqrt(g k tanh(k d)) with k = pi / 0.4
        ts = self._recipe(pool, pref)["timescales"]
        kappa = math.pi / 0.4
        omega_slosh = math.sqrt(g * kappa * math.tanh(kappa * 0.1))
        self.assertAlmostEqual(ts["T_adv"], 0.01 / (math.sqrt(2.0 * g * 0.1) / 240.0))
        self.assertAlmostEqual(ts["T_int"], (1.0 / 3.0) / (omega_slosh / 240.0))
        self.assertEqual(self._recipe(pool, pref)["coupling"]["mpm_stride"], 1)
        # The confined column also tightens the pressure tolerance and widens the Krylov bound (added-mass weight Z)
        mpm = self.m["mpm_builder"]
        rec = mpm.mpm_recipe(confined, pref, None, z_ratio=5.0)
        self.assertAlmostEqual(rec["tolerance"], pref.conservation_tol / 5.0)
        self.assertGreater(rec["max_iterations"], mpm.mpm_recipe(confined, pref, None)["max_iterations"])

    # -- grid storage -----------------------------------------------------------------------

    def test_fixed_grid_only_for_containers_that_stay_in_their_grid(self):
        rt, mpm = self.rt, self.m["mpm_builder"]
        pref = rt.UserPreference()
        liquid = [_fluid(rt, (-0.2, -0.2, 0.0), (0.2, 0.2, 0.1))]
        pad = mpm.fixed_grid_padding_m(mpm.voxel_size_m(self._md(fluids=liquid), pref))
        self.assertAlmostEqual(pad, 0.02)

        def grid(tank):
            return mpm.mpm_recipe(self._md(primitives=[tank], fluids=liquid), pref, None)["grid_type"]

        self.assertEqual(grid(_tank(rt)), "fixed")
        # Kinematic container lifted 0.5 m (> 30 cells): the fluid leaves a fixed grid
        self.assertEqual(grid(_tank(rt, kin=True, waypoints=((0.0, 0.0, 0.0), (0.0, 0.0, 0.5)))), "sparse")
        # Prescribed motion within the fixed-grid headroom keeps the fixed grid
        self.assertEqual(grid(_tank(rt, kin=True, waypoints=((0.0, 0.0, 0.5 * pad),))), "fixed")
        # Prescribed motion without waypoints is unbounded; dynamic containers keep the sparse grid
        self.assertEqual(grid(_tank(rt, kin=True)), "sparse")
        self.assertEqual(grid(_tank(rt, static=False)), "sparse")

    # -- rigid gap bound ----------------------------------------------------------------------

    def test_rigid_gap_bounded_by_half_the_authored_clearance(self):
        rt = self.rt
        pref = rt.UserPreference()
        bore = _tank(rt, inner=(0.1, 0.1, 0.3))
        piston = _prim(rt, "box", (0.0, 0.0, 0.15), {"half_extents_m": [0.0495, 0.0495, 0.02]}, static=False, body=0)
        md = self._md(primitives=[bore, piston], fluids=[_fluid(rt, (-0.05, -0.05, 0.0), (0.05, 0.05, 0.1))], bodies_per_world=1)
        planned = rt.plan_scene(md, pref)
        self.assertEqual(planned.backend, "coupled_rigid_mpm")
        builder = SimpleNamespace(rigid_gap=0.1, shape_gap=[0.1, 0.0002])
        rt.prepare_builder(builder, md, planned)
        self.assertAlmostEqual(builder.rigid_gap, 0.00025)
        self.assertEqual(len(builder.shape_gap), 2)
        self.assertAlmostEqual(builder.shape_gap[0], 0.00025)
        self.assertEqual(builder.shape_gap[1], 0.0002)
        # A bound larger than the assigned gap is not applied; scenes without a clearance are untouched
        loose = SimpleNamespace(rigid_gap=0.0001, shape_gap=[0.0001])
        rt.prepare_builder(loose, md, planned)
        self.assertEqual((loose.rigid_gap, loose.shape_gap), (0.0001, [0.0001]))
        open_md = dataclasses.replace(md, primitives=[_plane(rt), piston])
        untouched = SimpleNamespace(rigid_gap=0.1, shape_gap=[0.1])
        rt.prepare_builder(untouched, open_md, rt.plan_scene(open_md, pref))
        self.assertEqual((untouched.rigid_gap, untouched.shape_gap), (0.1, [0.1]))

    # -- plans, registry, sources -------------------------------------------------------------

    def test_no_seal_fields_in_plans_or_descriptors(self):
        rt = self.rt
        planned = rt.plan_scene(self._pool())
        self.assertNotIn("use_analytic_subvoxel_seal", planned.plan.to_dict()["discretization"])
        self.assertNotIn("min_clearance_to_voxel_ratio", planned.descriptor.to_dict())
        self.assertNotIn("subvoxel_seal", " ".join(planned.plan.rationale))
        self.assertFalse((RT_DIR / "builders" / "seal_builder.py").exists())
        for path in sorted(RT_DIR.rglob("*.py")):
            self.assertNotIn("seal_builder", path.read_text(), path.name)

    def test_registry_retired_stage33_and_rigid_mpm_entries(self):
        LC = self.LC
        reg = LC.registry()
        self.assertEqual([n for n, e in reg.items() if e.retire_in == "3.3"], [])
        for name in RETIRED_RIGID_MPM_34 + RETIRED_33_SAMPLE:
            self.assertNotIn(name, reg)
            self.assertFalse(hasattr(LC, name), name)
        sources = list(RT_DIR.rglob("*.py")) + list(COUPLED_DIR.glob("*.py"))
        for path in sources:
            src = path.read_text()
            for name in RETIRED_RIGID_MPM_34 + RETIRED_33_SAMPLE:
                self.assertNotIn(f"LC.{name}", src, f"{path.name} uses retired {name}")

    def test_single_source_wall_impulse_harvest_and_no_seal_hooks(self):
        da = (COUPLED_DIR / "domain_adapters.py").read_text()
        kernels = (COUPLED_DIR / "coupled_n_kernels.py").read_text()
        coord = (COUPLED_DIR / "solver_coupled_n.py").read_text()
        self.assertIn("collect_wall_impulses", da)
        self.assertNotIn("_analytic_seal", da)
        self.assertNotIn("inject_analytic_seal", kernels)
        self.assertNotIn("body_qd_override", coord)
        # v1.1 Step 3: no post-step projection of the continuum in the coordinator (push-back inside the MPM step)
        self.assertNotIn("project_outside", coord)
        # The wall-impulse kernel sits next to the collider-impulse harvest, guarded by inv_mass > 0 and finiteness
        tree = ast.parse(kernels)
        names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(names.index("harvest_mpm_wall_impulses_kernel"), names.index("harvest_mpm_wrenches_zerocopy_kernel") + 1)
        src = ast.get_source_segment(kernels, tree.body[[n.name if isinstance(n, ast.FunctionDef) else "" for n in tree.body].index("harvest_mpm_wall_impulses_kernel")])
        self.assertIn("body_inv_mass[b] <= 0.0", src)
        self.assertIn("wp.isfinite", src)


if __name__ == "__main__":
    unittest.main()
