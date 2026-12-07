# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for ``WillSimEngine`` Layers 1-3 (pure NumPy; runnable as a script without Warp).

Covers the neutral metadata IR, metadata-first introspection, backend routing, ``ExecutionPlan`` purity,
the legacy calibration registry and the pure recipes of the Layer 3 assemblers.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import math
from pathlib import Path
import re
import sys
import types
from types import SimpleNamespace
import unittest

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1] / "_src"
RT_DIR = SRC_ROOT / "runtime"
PKG = "_wsec_root"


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
    mods = {
        name: importlib.import_module(f"{PKG}.runtime.builders.{name}")
        for name in ("legacy_calibration", "routing", "rigid_builder", "elastic_builder", "continuum_geometry", "multirate",
                     "mpm_builder", "coupled_builder")
    }
    return rt, mods


def _prim(rt, kind, pos, dims, *, static, body=-1, mass=1.0, kin=False, vel=(0.0, 0.0, 0.0), mu=0.5, rest=0.0):
    return rt.PrimitiveMeta(
        kind=kind, body_index=body, pos=tuple(pos), quat_wxyz=(1.0, 0.0, 0.0, 0.0), dims=dict(dims), is_static=static,
        is_kinematic=kin, mu=mu, restitution=rest, mass_kg=None if static else mass, vel=tuple(vel),
    )


def _cloth(rt, size=(0.4, 0.4), pos=(0.0, 0.0, 0.3), rng=(0, 0)):
    return rt.DeformableEntityMeta(
        kind="cloth", particle_range=rng, tris=None, tets=None, hexes=None, pinned=None, youngs_modulus_pa=1.0e5,
        poissons_ratio=0.3, density_kg_m3=200.0, damping_ratio=0.01, thickness_m=0.001, mu=0.4, self_collision=False,
        params={"size_m": list(size)}, geometry="sheet", pos=pos,
    )


def _solid(rt, size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5), geometry="box"):
    return rt.DeformableEntityMeta(
        kind="volumetric", particle_range=(0, 0), tris=None, tets=None, hexes=None, pinned=None,
        youngs_modulus_pa=5.0e4, poissons_ratio=0.3, density_kg_m3=1000.0, damping_ratio=0.05, thickness_m=0.0,
        mu=0.5, self_collision=False, params={"size_m": list(size)}, geometry=geometry, pos=pos,
    )


def _liquid(rt, lo=(-0.1, -0.1, 0.0), hi=(0.1, 0.1, 0.1), spacing=0.005):
    return rt.FluidEntityMeta(
        kind="liquid", particle_range=(0, 0), particle_spacing_m=spacing, density_kg_m3=1000.0, viscosity_pa_s=1.0e-3,
        friction_angle_deg=0.0, cohesion_pa=0.0, init_box_min=lo, init_box_max=hi,
        params={"fill_box_min": list(lo), "fill_box_max": list(hi)},
    )


def _spring(rt, child_prim, child_body, k=100.0, axis=(0.0, 0.0, 1.0), rest=(0.0, 0.0, 0.2)):
    return rt.JointMeta(
        kind="spring_1d", joint_index=-1, parent_body=-1, child_body=child_body, axis=axis, limits=None, stiffness=k,
        damping=1.0, restitution=0.0, parent_primitive=-1, child_primitive=child_prim, anchor=(0.0, 0.0, 0.3), rest_pos=rest,
    )


class TestWillSimEngineContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt, cls.m = _load_runtime()
        cls.LC = cls.m["legacy_calibration"]

    def _md(self, **kw):
        return self.rt.ModelMetadata(**kw)

    def _plane(self):
        return _prim(self.rt, "plane", (0.0, 0.0, 0.0), {"normal": [0.0, 0.0, 1.0]}, static=True)

    # -- metadata ----------------------------------------------------------------

    def test_metadata_dataclasses_and_authored_geometry(self):
        rt = self.rt
        box = _prim(rt, "box", (0, 0, 0.1), {"half_extents_m": [0.1, 0.2, 0.05]}, static=False, body=0, mass=None)
        self.assertEqual(box.char_extents(), (0.2, 0.4, 0.1))
        self.assertEqual(box.resolved_mass_kg(), self.LC.DEFAULT_BODY_MASS_KG)
        dense = dataclasses.replace(box, density_kg_m3=500.0)
        self.assertAlmostEqual(dense.resolved_mass_kg(), 500.0 * 0.2 * 0.4 * 0.1)
        cup = _prim(rt, "open_box", (0, 0, 0), {"inner_size_m": [0.2, 0.2, 0.1], "wall_thickness_m": 0.01}, static=True)
        self.assertEqual(cup.char_extents(), (0.22, 0.22, 0.11))
        self.assertTrue(_cloth(rt).is_cloth_family)
        self.assertFalse(_solid(rt).is_cloth_family)
        md = self._md(primitives=[box, cup], gravity=(0.0, 0.0, -9.81))
        self.assertAlmostEqual(md.gravity_magnitude, 9.81)
        self.assertIs(md.primitive_for_body(0), box)
        sub = _liquid(rt)
        self.assertEqual(len(sub.seeding_boxes()), 1)
        sub.params["sub_boxes"] = [[[0, 0, 0], [1, 1, 1]], [[2, 0, 0], [3, 1, 1]]]
        self.assertEqual(len(sub.seeding_boxes()), 2)
        for cls_name in ("PrimitiveMeta", "DeformableEntityMeta", "FluidEntityMeta", "SpringMeta", "JointMeta", "ModelMetadata"):
            self.assertTrue(dataclasses.is_dataclass(getattr(rt, cls_name)))

    # -- Layer 1 -------------------------------------------------------------------

    def test_inspect_metadata_rigid_continuum_and_spring_support(self):
        rt = self.rt
        boxes = [
            _prim(rt, "box", (0.05 * i, 0.05 * j, 0.03 + 0.05 * k), {"half_extents_m": [0.02] * 3}, static=False,
                  body=25 * i + 5 * j + k, mass=0.1)
            for i in range(5) for j in range(5) for k in range(4)
        ]
        pile = self._md(primitives=[self._plane(), *boxes])
        desc = rt.SceneIntrospector.inspect(pile)
        self.assertEqual(desc.domains_present, ("rigid",))
        self.assertEqual(desc.num_dynamic_bodies, 100)
        # Free-fall sink of one substep plus the float32 resolution of the scene extent
        gap = self.m["rigid_builder"].contact_gap_m(pile, rt.UserPreference())
        self.assertAlmostEqual(desc.contact_gap_m, round(gap, 6))
        self.assertGreater(gap, 9.81 * (1.0 / 240.0) ** 2)
        self.assertLess(gap, 9.81 * (1.0 / 240.0) ** 2 * 1.001)
        self.assertEqual(desc.max_support_chain, 4)
        self.assertGreater(desc.packing_fraction, 0.05)

        cup = _prim(rt, "open_box", (0, 0, 0), {"inner_size_m": [0.3, 0.3, 0.2], "wall_thickness_m": 0.02}, static=True)
        tank = self._md(primitives=[cup], fluids=[_liquid(rt)])
        d_tank = rt.SceneIntrospector.inspect(tank, preference=rt.UserPreference(resolution_scale=1.0))
        self.assertEqual(set(d_tank.domains_present), {"rigid", "mpm"})
        self.assertGreater(d_tank.num_particles, 0)

        pan = _prim(rt, "box", (0, 0, 0.2), {"half_extents_m": [0.1, 0.1, 0.01]}, static=False, body=0, mass=0.5)
        md_c = self._md(primitives=[pan], deformables=[_solid(rt, pos=(0.0, 0.0, 0.3))], joints=[_spring(rt, 0, 0)])
        d_c = rt.SceneIntrospector.inspect(md_c)
        # Spring-supported carrier = 1-DOF rigid block eliminated by the exact monolithic Schur complement
        self.assertEqual(d_c.rigid_block_dofs, 1)
        self.assertEqual(d_c.interface_dofs, 1)
        self.assertFalse(d_c.has_nonsmooth_contact_or_plasticity)
        k_eq = 100.0 * self.m["elastic_builder"].contact_impedance_ratio(md_c, rt.UserPreference(), 1)
        self.assertGreater(k_eq, 0.0)
        self.assertAlmostEqual(d_c.impedance_ratio_Z, round(k_eq / 100.0, 4), places=3)
        self.assertEqual(rt.plan_scene(md_c).plan.coupling.tier, "tier_c_local_schur")

    def test_inspect_model_counts_continuum_particles_next_to_cloth(self):
        class _Arr:
            def __init__(self, a):
                self._a = np.asarray(a)

            def numpy(self):
                return self._a

            def __len__(self):
                return int(self._a.size)

        model = SimpleNamespace(body_count=0, particle_count=10, tet_count=0, tri_count=2, world_count=1,
                                articulation_count=0, tri_indices=_Arr([[0, 1, 2], [1, 2, 3]]),
                                particle_q=_Arr(np.random.default_rng(0).random((10, 3))))
        d = self.rt.SceneIntrospector.inspect_model(model)
        self.assertIn("cloth", d.domains_present)
        self.assertIn("mpm", d.domains_present)
        cloth_only = SimpleNamespace(**{**model.__dict__, "particle_count": 4, "particle_q": _Arr(np.zeros((4, 3)))})
        self.assertNotIn("mpm", self.rt.SceneIntrospector.inspect_model(cloth_only).domains_present)

    # -- Layer 2 routing -------------------------------------------------------------

    def test_routing_table_covers_all_backends(self):
        rt = self.rt
        dyn_box = _prim(rt, "box", (0, 0, 0.2), {"half_extents_m": [0.05] * 3}, static=False, body=0)
        hung_cup = _prim(rt, "open_box", (0, 0, 0.2), {"inner_size_m": [0.3, 0.3, 0.1]}, static=False, body=0)
        pan = _prim(rt, "box", (0, 0, 0.2), {"half_extents_m": [0.1, 0.1, 0.01]}, static=False, body=0, mass=0.5)
        cases = {
            "steel": self._md(primitives=[self._plane(), dyn_box]),
            "elastic_ogc": self._md(deformables=[_solid(rt)]),
            "coupled_rigid_elastic": self._md(primitives=[pan], deformables=[_solid(rt, pos=(0, 0, 0.3))], joints=[_spring(rt, 0, 0)]),
            "vbd": self._md(primitives=[self._plane(), dyn_box, dataclasses.replace(dyn_box, body_index=1, pos=(0.5, 0.0, 0.2))],
                            deformables=[_cloth(rt)]),
            "implicit_mpm": self._md(primitives=[self._plane()], fluids=[_liquid(rt)]),
            "coupled_rigid_mpm": self._md(primitives=[self._plane(), dyn_box], fluids=[_liquid(rt)]),
            "coupled_cloth_mpm": self._md(primitives=[self._plane()], deformables=[_cloth(rt)], fluids=[_liquid(rt)]),
            "coupled_trimedia": self._md(primitives=[self._plane(), hung_cup], deformables=[_cloth(rt)], fluids=[_liquid(rt)]),
        }
        routing = self.m["routing"]
        for backend, md in cases.items():
            planned = rt.plan_scene(md, rt.UserPreference())
            self.assertEqual(planned.backend, backend)
            self.assertEqual(planned.plan.backend, backend)
            self.assertEqual(planned.legacy_arch, routing.BACKEND_TO_LEGACY[backend])
        self.assertEqual(set(routing.BACKEND_TO_LEGACY), set(routing.BACKENDS))
        self.assertEqual(routing.LEGACY_TO_BACKEND["mujoco"], "mujoco")
        with self.assertRaises(ValueError):
            routing.base_architecture(self._md(primitives=[dyn_box], deformables=[_solid(rt)], fluids=[_liquid(rt)]))
        # One free rigid body + cloth: monolithic rigid block (free root, n_q = 6) once FREE_BODY_COUPLING is on
        free_md = self._md(primitives=[self._plane(), dyn_box], deformables=[_cloth(rt)])
        self.assertEqual(routing.ogc_capability(free_md), (True, 6))
        self.assertEqual(rt.plan_scene(free_md).backend, "coupled_rigid_elastic")
        # Batched worlds: no OGC route (one world only), determinism requested
        batched = dataclasses.replace(cases["coupled_rigid_elastic"], num_worlds=4)
        self.assertEqual(routing.ogc_capability(batched), (False, 0))
        multiworld = dataclasses.replace(cases["steel"], num_worlds=8)
        self.assertTrue(rt.plan_scene(multiworld).plan.preconditioner.rigid_deterministic_sort)
        # Half-spaces of any normal are OGC obstacles (Stage 3.2)
        tilted = _prim(rt, "plane", (0, 0, 0), {"normal": [0.5, 0.0, 0.8]}, static=True)
        tilted_md = self._md(primitives=[tilted], deformables=[_cloth(rt)])
        self.assertEqual(routing.ogc_capability(tilted_md), (True, 0))
        self.assertEqual(rt.plan_scene(tilted_md).backend, "elastic_ogc")

    def test_default_routing_without_metadata(self):
        rt = self.rt
        for domains, backend in (
            (("rigid",), "steel"), (("mpm",), "implicit_mpm"), (("cloth",), "elastic_ogc"),
            (("rigid", "mpm"), "coupled_rigid_mpm"), (("cloth", "mpm"), "coupled_cloth_mpm"),
            (("rigid", "cloth", "mpm"), "coupled_trimedia"), (("rigid", "elastic", "mpm"), "coupled_trimedia"),
        ):
            desc = rt.SceneIntrospector.inspect_arrays(domains_present=domains, body_masses=np.ones(3))
            self.assertEqual(rt.PolicySynthesizer.synthesize(desc).backend, backend, domains)

    def test_execution_plan_purity_and_whitelist(self):
        rt = self.rt
        plan = rt.PolicySynthesizer.synthesize(rt.SceneIntrospector.inspect_arrays(domains_present=("rigid",)))
        self.assertEqual(
            [f.name for f in dataclasses.fields(rt.ExecutionPlan)],
            ["discretization", "preconditioner", "coupling", "buffers", "graph_ownership", "rationale", "backend"],
        )
        whitelist = {
            "DiscretizationPlan": {"elastic_element", "mpm_p2g_mode"},
            "PreconditionerPlan": {"mpm_solver", "elastic_precond", "elastic_sa_omega", "elastic_max_precond_reuse",
                                   "rigid_pgs_mode", "rigid_deterministic_sort", "world_pruning_mode"},
            "CouplingPlan": {"tier", "initial_substeps_M", "mpm_stride", "extrap_beta", "robin_impedance_gain", "anderson_window"},
            "BufferPlan": {"rigid_contact_max", "free_body_constraint_max", "lazy_vdb_enabled", "lazy_vdb_halo",
                           "max_cfl_safe_skip", "allow_dynamic_resize"},
        }
        for cls_name, names in whitelist.items():
            self.assertEqual({f.name for f in dataclasses.fields(getattr(rt, cls_name))}, names, cls_name)
        flat = str(plan.to_dict())
        for forbidden in ("volume_recovery", "voxel_size", "soft_contact_ke", "particle_coupling_omega", "rayleigh",
                          "contact_gap", "rigid_iterations", "newton_iters", "pcg_iters", "sleeping"):
            self.assertNotIn(forbidden, flat)
        self.assertIsInstance(plan.backend, str)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.backend = "vbd"  # type: ignore[misc]
        for field in ("substep_dt_s", "substeps_per_frame", "max_iters", "resolution_scale", "allow_cuda_graph",
                      "capacity_scale", "capacity_override"):
            self.assertIn(field, {f.name for f in dataclasses.fields(rt.UserPreference)})
        for field in ("max_body_speed_m_s", "min_feature_thickness_m", "active_world_count"):
            self.assertIn(field, {f.name for f in dataclasses.fields(rt.RuntimeTelemetrySample)})

    # -- Layer 3 ------------------------------------------------------------------------

    def test_legacy_calibration_registry_shape(self):
        LC = self.LC
        reg = LC.registry()
        # 275 constants ported; Stages 3.1 (46) and 3.2 (55) retired theirs, 3.2 added 4 non-retiring policy entries;
        # v1.1 retired the 37 "3.3" entries, the 9 rigid + MPM "3.4" ones and 2 non-retiring seal-clearance conventions;
        # v1.1 Step 3 derived 41 tri-media / VBD self-contact "3.4" entries and reclassified 5 as non-retiring (guards,
        # authoring defaults, contact-record capacity); its A/B retired the 7 proxy-route entries (cloth + continuum
        # scenes without a dynamic body run the SolverCoupledN coordinator)
        self.assertEqual(len(reg), 83)
        origin_re = re.compile(r"^(willsim|newton)_adapter\.py:\d+ @cef0c17c$")
        permanent_origin_re = re.compile(r"^[a-z_]+\.py:\d+ @cef0c17c$")
        for name, entry in reg.items():
            self.assertEqual(entry.name, name)
            self.assertIn(entry.retire_in, LC.CATEGORIES)
            self.assertEqual(getattr(LC, name), entry.value)
            if entry.retire_in == LC.NON_RETIRING:
                # Non-retiring entries may originate in solver files (OGC policy) and always carry a justification
                self.assertRegex(entry.origin, permanent_origin_re)
                self.assertTrue(entry.justification, name)
            else:
                self.assertRegex(entry.origin, origin_re)
                self.assertIn(entry.retire_in, LC.RETIRE_STAGES)
        # Stages 3.1 and 3.2 retired every rigid / elastic / OGC / Tier C calibration constant
        self.assertEqual([n for n, e in reg.items() if e.retire_in in ("3.1", "3.2")], [])
        expected = {"OGC_NEWTON_TEMPLATES": (2, 4, 6), "TRIMEDIA_SOFT_CONTACT_BUFFER_MIN": 4096}
        for name, val in expected.items():
            self.assertEqual(getattr(LC, name), val, name)
            self.assertIs(type(getattr(LC, name)), type(val), name)
        # v1.1 retired every "3.3" entry (seal route, MPM budgets, volume-recovery targets) and the rigid + MPM "3.4" ones;
        # grid sizing, capacity and guards stay non-retiring
        self.assertEqual([n for n, e in reg.items() if e.retire_in == "3.3"], [])
        self.assertFalse(hasattr(LC, "_KEPT_33"))
        for retired in ("MPM_LARGE_FSI_PARTICLE_THRESHOLD", "SEAL_VOLUME_RECOVERY_TARGET", "LARGE_FSI_VOLUME_RECOVERY_TARGET",
                        "SEAL_SUBVOXEL_FRACTION", "SEAL_VOXEL_SIZE_MAX_M", "MPM_MAX_ITERATIONS_CAP", "MPM_TOLERANCE",
                        "MPM_BAFFLE_VOXEL_FLOOR_M", "VERTICAL_AXIS_MIN_FRACTION", "SEAL_RESOLUTION_VOXELS",
                        "RIGID_MPM_ADDED_MASS_OMEGA", "RIGID_MPM_MAX_SUBSTEPS", "LARGE_FSI_MPM_STRIDE"):
            self.assertFalse(hasattr(LC, retired), retired)
            self.assertNotIn(retired, reg)
        for permanent in ("MPM_VOXEL_MAX_M", "MPM_PARTICLES_PER_CELL", "MPM_GRID_PADDING", "QUAT_NORM_EPS"):
            self.assertEqual(reg[permanent].retire_in, LC.NON_RETIRING, permanent)
        # v1.1 Step 3 retired every "3.4" entry; the proxy route's seven went with its A/B
        self.assertEqual([n for n, e in reg.items() if e.retire_in == "3.4"], [])
        proxy = {"CLOTH_MPM_PROXY_ROUTE", "PROXY_MAX_ITERATIONS", "PROXY_BUDGET_ITERS_PER_ITERATION", "PROXY_CLOTH_MASS_SCALE",
                 "PROXY_CLOTH_COLLIDER_MARGIN_M", "PROXY_CLOTH_COLLIDER_FRICTION", "PROXY_STATIC_COLLIDER_FRICTION"}
        for name in proxy:
            self.assertFalse(hasattr(LC, name), name)
            self.assertNotIn(name, reg)
        # Only non-retiring entries remain: every Phase-3 calibration target is retired
        self.assertEqual([n for n, e in reg.items() if e.retire_in != LC.NON_RETIRING], [])
        for keep in ("GRAVITY_EPS_M_S2", "DEFAULT_CLOTH_SIZE_M", "VBD_DEFAULT_CLOTH_THICKNESS_M",
                     "TRIMEDIA_SOFT_CONTACT_BUFFER_MIN", "TRIMEDIA_SOFT_CONTACT_BUFFER_PER_PARTICLE"):
            self.assertEqual(reg[keep].retire_in, LC.NON_RETIRING, keep)
        for retired in ("TRIMEDIA_MPM_STRIDE_LARGE_BATCH", "TRIMEDIA_VBD_MIN_ITERATIONS", "TRIMEDIA_ANDERSON_WINDOW",
                        "VBD_SELF_CONTACT_MARGIN_FACTOR", "SUSPENDED_PLANE_CLEARANCE_M", "DEFAULT_SUBSTEP_DT_S"):
            self.assertFalse(hasattr(LC, retired), retired)
            self.assertNotIn(retired, reg)
        # Stage 3.1 retired its rigid conditioning constants (derived in rigid_conditioning now)
        self.assertNotIn("3.1", LC.CATEGORIES)
        for retired in ("LEGACY_PADDING_BODY_MASKING", "STEEL_BASE_ITERATIONS", "STEEL_DENSE_PILE_ITERATIONS",
                        "STEEL_SLEEPING_MIN_WORLDS", "STEEL_FB_MAX_MAX", "CFL_MAX_SUBSTEPS", "RIGID_GAP_MAX_M"):
            self.assertFalse(hasattr(LC, retired), retired)
            self.assertNotIn(retired, reg)
        self.assertEqual(reg["MUJOCO_NCONMAX_CEIL"].retire_in, LC.NON_RETIRING)
        # Stage 3.2 retired every elastic / OGC / Tier C calibration constant (derived in ogc_physics now)
        for retired in ("OGC_HORIZONTAL_PLANE_MIN_NZ", "OGC_NEWTON_ITERS_CONTACT_FREE_HEX8", "OGC_NEWTON_ITERS_CONTACT",
                        "OGC_PCG_ITERS_SMALL", "OGC_SAFETY_GAMMA", "TIER_C_COUPLED_ITERS", "TIER_C_BARRIER_FORCE_N",
                        "RAYLEIGH_BETA_MAX", "STANDARD_GRAVITY_M_S2"):
            self.assertFalse(hasattr(LC, retired), retired)
            self.assertNotIn(retired, reg)
        # Algorithmic policy / physical conventions stay as non-retiring entries with a prefixed justification
        self.assertEqual(reg["OGC_NEWTON_TEMPLATES"].retire_in, LC.NON_RETIRING)
        self.assertTrue(reg["OGC_NEWTON_TEMPLATES"].justification.startswith("policy:"))
        self.assertEqual(reg["DEFAULT_GRAVITY_M_S2"].retire_in, LC.NON_RETIRING)
        self.assertTrue(reg["DEFAULT_GRAVITY_M_S2"].justification.startswith("physics:"))

    def test_builders_have_no_bare_tuning_literals(self):
        # Array shapes / indices, rounding digits, unit conversions and diagnostic-message truncation lengths only
        allowed = {0, 1, 2, 3, 4, 6, 7, 10, 160, 180, 200, 220, 0.0, 0.5, 1.0, 2.0, 1000.0}
        for path in sorted((RT_DIR / "builders").glob("*.py")) + [RT_DIR / "engine.py", RT_DIR / "metadata.py"]:
            if path.name == "legacy_calibration.py":
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                    self.assertIn(node.value, allowed, f"{path.name}:{node.lineno} bare literal {node.value!r}")

    def test_runtime_modules_do_not_import_warp_at_module_level(self):
        for path in sorted(RT_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in tree.body:
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for n in names:
                    self.assertFalse(n.split(".")[0] in ("warp", "newton", "mujoco_warp"), f"{path.name}: top-level import {n}")

    def test_no_benchmark_identifiers_in_runtime(self):
        pattern = re.compile(r"\bM[0-6]-\d\d\b|\bG-\d\d\b")
        for path in sorted(RT_DIR.rglob("*.py")):
            self.assertIsNone(pattern.search(path.read_text()), path.name)

    def test_recipe_derivations(self):
        rt, m, LC = self.rt, self.m, self.LC
        rigid = m["rigid_builder"]
        ball = _prim(rt, "sphere", (0, 0, 0.5), {"radius_m": 0.01}, static=False, body=0, vel=(0.0, 0.0, -20.0))
        slab = _prim(rt, "box", (0, 0, 0.2), {"half_extents_m": [0.2, 0.2, 0.002]}, static=True)
        md = self._md(primitives=[slab, ball])
        pref = rt.UserPreference()
        cfl = rigid.cfl_recipe(md, pref)
        self.assertEqual((cfl["k0"], cfl["k_max"]), (64, 64))
        self.assertAlmostEqual(cfl["min_feature_thickness_m"], 0.004)
        self.assertAlmostEqual(rigid.contact_gap_m(md, pref), 9.81 / 240.0**2 + float(np.finfo(np.float32).eps) * cfl["scene_extent_m"])
        # Batched worlds keep the same per-world bound (sub-cycling is world-sliced on device)
        self.assertEqual(rigid.cfl_recipe(dataclasses.replace(md, num_worlds=2), pref)["k0"], 64)

        plan = SimpleNamespace(
            buffers=SimpleNamespace(rigid_contact_max=4096, free_body_constraint_max=12288, allow_dynamic_resize=True),
            preconditioner=SimpleNamespace(rigid_deterministic_sort=True, rigid_pgs_mode="smem_tiled", world_pruning_mode="off"),
        )
        desc = SimpleNamespace(packing_fraction=0.01, num_dynamic_bodies=1, expected_max_contact_degree=8)
        cfg = rigid.steel_recipe(md, desc, plan, pref)
        self.assertEqual(cfg["iterations"], 12)
        self.assertFalse(cfg["contact_warmstart"] or cfg["nesterov_momentum"] or cfg["joint_limit_restitution"])
        # Rows are the scene's physical need (one sphere: a static support manifold and z / 2 shared ones), not the
        # plan's contact-buffer share
        self.assertEqual((cfg["contact_max"], cfg["fb_max"], cfg["art_max"]), (4096, 18, 1))
        self.assertAlmostEqual(cfg["restitution_velocity_threshold"], cfl["gap_m"] * 240.0)
        scaled = dataclasses.replace(pref, iteration_scale=2.0, capacity_override={"max_contacts": 100})
        cfg = rigid.steel_recipe(md, desc, plan, scaled, rows_cap=1000)
        # A capacity request sizes the contact buffer only
        self.assertEqual((cfg["iterations"], cfg["contact_max"], cfg["fb_max"]), (24, 100, 18))
        self.assertEqual(rigid.steel_recipe(md, desc, plan, scaled)["fb_max"], 18)
        self.assertEqual(
            rigid.grown_free_body_constraint_max(900, 600), int(math.ceil(900 * LC.CONTACT_GROWTH_FACTOR))
        )
        self.assertEqual(rigid.contact_growth_target(None, 100, 1000), 2000)

        boxes = self._md(primitives=[dataclasses.replace(ball, body_index=i) for i in range(10)])
        mj = rigid.mujoco_recipe(boxes, rt.UserPreference(max_iters=10), use_mujoco_contacts=True)
        self.assertEqual((mj["nconmax"], mj["njmax"], mj["ls_iterations"]), (1024, 4096, 20))
        mj_ov = rigid.mujoco_recipe(boxes, rt.UserPreference(capacity_override={"max_contacts": 500}), use_mujoco_contacts=False)
        self.assertEqual((mj_ov["nconmax"], mj_ov["njmax"]), (500, 2000))

        coupled = m["coupled_builder"]
        # Tri-media: spring-hung basin carrying a liner and a 0.5 kg puddle; the recipe never sees the world count
        basin = _prim(rt, "open_box", (0, 0, 0.1), {"inner_size_m": [0.3, 0.3, 0.1], "wall_thickness_m": 0.005},
                      static=False, body=0, mass=0.4)
        tri = self._md(primitives=[self._plane(), basin], joints=[_spring(rt, 1, 0, k=200.0)],
                       deformables=[_cloth(rt, size=(0.3, 0.3), pos=(0.0, 0.0, 0.11))],
                       fluids=[_liquid(rt, (-0.1, -0.1, 0.11), (0.1, 0.1, 0.1225))])
        planned = rt.plan_scene(tri)
        dx = m["mpm_builder"].voxel_size_m(tri, pref)
        recipes = [coupled.trimedia_coupling_recipe(dataclasses.replace(tri, num_worlds=nw), planned.descriptor, planned.plan,
                                                    pref, dx)["coupling"] for nw in (1, 64, 512)]
        self.assertTrue(all(r == recipes[0] for r in recipes))
        z_c = 0.5 / (200.0 * 0.3 * 0.3 * 0.001)
        self.assertEqual(recipes[0]["mpm_stride"], 1)
        self.assertAlmostEqual(recipes[0]["particle_coupling_omega"], 1.0 / (1.0 + z_c))
        self.assertEqual((recipes[0]["added_mass_omega"], recipes[0]["anderson_window"]), (1.0, 0))

        elastic = m["elastic_builder"]
        pref = rt.UserPreference()
        free_beam = self._md(deformables=[_solid(rt, size=(0.4, 0.05, 0.05))], gravity=(0.0, 0.0, 0.0))
        rec = elastic.newton_template_recipe(free_beam, pref, has_contact=False, two_sided=False)
        self.assertIn(rec["newton_iters"], LC.OGC_NEWTON_TEMPLATES)
        self.assertEqual(rec["pcg_iters"], 0)  # measured during the eager warm-up steps
        contact = elastic.newton_template_recipe(free_beam, pref, has_contact=True, two_sided=True)
        self.assertEqual(contact["newton_iters"], max(LC.OGC_NEWTON_TEMPLATES))
        self.assertEqual(len(elastic.structured_hex_indices(2, 1, 1)), 2)
        self.assertGreater(elastic.rayleigh_stiffness_beta(self._md(deformables=[_solid(rt, size=(0.4, 0.05, 0.05))]), 1.0), 0.0)
        vbd = elastic.vbd_recipe(self._md(deformables=[_cloth(rt)]), rt.UserPreference(max_iters=7))
        self.assertEqual((vbd["iterations"], vbd["particle_self_contact_gap"]), (7, 0.001))

        mpm = m["mpm_builder"]
        tank = self._md(fluids=[_liquid(rt, spacing=0.005)])
        self.assertAlmostEqual(mpm.voxel_size_m(tank, rt.UserPreference()), 0.01)
        self.assertAlmostEqual(mpm.voxel_size_m(tank, rt.UserPreference(resolution_scale=0.1)), LC.MPM_VOXEL_MAX_M)
        rec = mpm.mpm_recipe(tank, rt.UserPreference(max_iters=10), 0.05)
        # Krylov pressure budget: L_f = 0.2 m (n = 20 cells), v_ref = sqrt(2 g 0.1), r0 = v_ref dt / dx, tol = 1e-3
        n_cells, v_ref = 20.0, math.sqrt(2.0 * 9.81 * 0.1)
        r0 = min(1.0, v_ref / 240.0 / 0.01)
        k = math.ceil(0.5 * (2.0 * n_cells / math.pi) * math.log(2.0 * r0 / 1.0e-3))
        self.assertEqual((rec["grid_type"], rec["max_iterations"], rec["volume_recovery_time"]), ("sparse", k, 0.05))
        self.assertAlmostEqual(rec["tolerance"], 1.0e-3)

    def test_continuum_geometry_and_suspended_container(self):
        rt, m = self.rt, self.m
        vessel = _prim(rt, "open_box", (0, 0, 0), {"inner_size_m": [0.1, 0.1, 0.3], "wall_thickness_m": 0.01}, static=True)
        piston = _prim(rt, "box", (0, 0, 0.15), {"half_extents_m": [0.0498, 0.0498, 0.02]}, static=False, body=0)
        prism = rt.JointMeta(kind="prismatic", joint_index=0, parent_body=-1, child_body=0, axis=(0.0, 0.0, 1.0),
                             limits=None, stiffness=0.0, damping=0.0, restitution=0.0, parent_primitive=-1, child_primitive=1)
        md = self._md(primitives=[vessel, piston], joints=[prism], fluids=[_liquid(rt, (-0.05, -0.05, 0.0), (0.05, 0.05, 0.1))])
        geo = m["continuum_geometry"]
        self.assertAlmostEqual(geo.min_continuum_clearance_m(md, 0.01), 0.0002, places=9)
        self.assertTrue(geo.confined_piston(md, 0.01))
        self.assertEqual(len(geo.fluid_cavity_bounds(md, 0.01)), 1)
        # Rigid narrow-phase gap bound: half the clearance (no speculative wall-to-piston contact across it)
        self.assertAlmostEqual(rt.continuum_clearance_gap_m(md, rt.UserPreference()), 0.0001, places=9)
        self.assertIsNone(geo.min_continuum_clearance_m(dataclasses.replace(md, fluids=[]), 0.01))
        # A static body inside the vessel exchanges no contact impulse with it; touching walls are ignored (the snug
        # piston keeps only its 0.13 m clearance to the floor)
        static_piston = dataclasses.replace(piston, is_static=True, body_index=-1, mass_kg=None)
        self.assertIsNone(geo.min_continuum_clearance_m(dataclasses.replace(md, primitives=[vessel, static_piston]), 0.01))
        snug = dataclasses.replace(piston, dims={"half_extents_m": [0.05, 0.05, 0.02]})
        self.assertAlmostEqual(geo.min_continuum_clearance_m(dataclasses.replace(md, primitives=[vessel, snug]), 0.01), 0.13)

        cup = _prim(rt, "open_box", (0, 0, 0.1), {"inner_size_m": [0.3, 0.3, 0.1], "wall_thickness_m": 0.005},
                    static=False, body=0)
        hung = self._md(primitives=[cup], joints=[_spring(rt, 0, 0, k=1000.0)], deformables=[_cloth(rt)])
        coupled = m["coupled_builder"]
        z_eq = coupled.suspended_container_min_equilibrium_bottom_z(hung)
        self.assertAlmostEqual(z_eq, 0.1 - (200.0 * 0.4 * 0.4 * 0.001 * 9.81) / 1000.0 - 0.005)
        # Load projection instead of an axis threshold: a horizontal spring carries no load, a tilted one its projection
        flat = self._md(primitives=[cup], joints=[_spring(rt, 0, 0, k=1000.0, axis=(1.0, 0.0, 0.0))], deformables=[_cloth(rt)])
        self.assertIsNone(coupled.suspended_container_min_equilibrium_bottom_z(flat))
        c45 = math.sqrt(0.5)
        tilted = self._md(primitives=[cup], joints=[_spring(rt, 0, 0, k=1000.0, axis=(c45, 0.0, c45))], deformables=[_cloth(rt)])
        z_t = coupled.suspended_container_min_equilibrium_bottom_z(tilted)
        self.assertAlmostEqual(z_t, 0.1 - 0.5 * (200.0 * 0.4 * 0.4 * 0.001 * 9.81) / 1000.0 - 0.005)

    def test_engine_api_surface(self):
        rt = self.rt
        for name in ("start", "step", "capture_timing_graph", "launch_graph", "extract_contacts", "observables",
                     "diagnostics_report", "stage_breakdown_ms", "resize_contact_buffers", "readback_view", "reset",
                     "ensure_contact_capacity", "consume_report"):
            self.assertTrue(callable(getattr(rt.WillSimEngine, name, None)), name)
        self.assertEqual(
            [f.name for f in dataclasses.fields(rt.StepHooks)],
            ["host_forcing", "device_forcing", "device_post", "host_post", "host_kinematics"],
        )
        planned = rt.plan_scene(self._md(primitives=[self._plane()]))
        self.assertEqual(planned.legacy_arch, "willsim_steel")


if __name__ == "__main__":
    unittest.main()
