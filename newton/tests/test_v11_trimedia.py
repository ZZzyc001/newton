# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSim v1.1 Step 3 tests: batched tri-media with real fluid flow (pure parts run as a script without Warp).

CPU (no Warp):
- the derived tri-media recipe (``coupled_builder.trimedia_coupling_recipe``): identical at B = 1 / 64 / 512 for a
  spring-hung basin carrying a liner and a puddle (two parameter sets) and a sphere dropped on a liner over a pool;
  stride 1 whenever ``max(Z_b, Z_c) >= 1``, basin relaxation 1, liner relaxation ``1 / (1 + Z_c)``, no Anderson window,
  CFL sub-cycling, no world count in the recipe source; the stencil-halo grid (padding 1, lazy reuse off); the pressure
  budget with the basin's added-mass ratio; contact stiffness ``m_min / (h^2 n_c)``; VBD iterations from the cloth graph
  diameter; liner margin ``t / 2``; VBD self-contact from the sheet thicknesses; suspended-container defaults; the
  retired "3.4" registry entries and their absence from the runtime / coordinator sources; source contracts (vertex
  wall-impulse harvest, no post-step projection, proxy A/B switch);
- float64 NumPy twins of the corrected deformable swept push-back (``phase_fraction_idp.swept_wall_pushback``,
  deformable branch: mesh at ``t_n``, relative sweep against the mesh velocity) and of the exactly-once vertex booking.

Round 2: the suspended-container plane rule decided from the full scene (the batched cloth-only VBD model was
conditioned from a projection without the continuum and kept the ground plane under a sinking basin); NumPy twins of
the lagged liner coupling (stable range ``0 < omega < 2 / (1 + mu / m_N)`` with ``m_N = m + h^2 k / 4`` per vertex, the
common mode of liner and moving support, load transfer and settling).

Warp (CPU or CUDA device; skipped without Warp): the deformable sweep kernel against its twin; the exactly-once vertex
harvest on an interleaved B = 3 layout; the ports of the Stage 3.4-lite Warp tests (skipped-step continuum carry at
stride 2 / 3 / 4, coalesced deformable collider sync plan, x-shift voxel keys); the support-contact stiffness and
per-vertex relaxation kernels; the plane rule on a finalized model; the two-stage IDP capacity keeps the exact
over-density of the full evaluation (fixed grid); the exact plain-sparse grid reuse decides exactly like comparing the
voxel set of a rebuild, and the active-point grid mask (a world without an active point keeps all points); CUDA only:
the x-shift build with the one-cell halo equals the per-world voxel sets and the B = 1 plain sparse allocation.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1] / "_src"
RT_DIR = SRC_ROOT / "runtime"
COUPLED_DIR = SRC_ROOT / "solvers" / "coupled"
PKG = "_wsv11s3_root"

#: The "3.4" entries v1.1 Step 3 derived or deleted (41); none may remain in the registry or the sources
RETIRED_34 = (
    "VBD_SELF_CONTACT_GAP_MIN_M", "VBD_SELF_CONTACT_GAP_MAX_M", "VBD_SELF_CONTACT_MARGIN_MIN_M",
    "VBD_SELF_CONTACT_MARGIN_MAX_M", "VBD_SELF_CONTACT_MARGIN_FACTOR",
    "SUSPENDED_LOAD_THICKNESS_FLOOR_M", "SUSPENDED_DEFAULT_INNER_SIZE_M", "SUSPENDED_DEFAULT_WALL_THICKNESS_M",
    "SUSPENDED_PLANE_CLEARANCE_M", "TRIMEDIA_DEFAULT_CLOTH_MU", "DEFAULT_SUBSTEP_DT_S", "TRIMEDIA_DT2_FLOOR",
    "TRIMEDIA_SOFT_CONTACT_KE_MAX", "TRIMEDIA_SOFT_CONTACT_KE_MIN", "TRIMEDIA_SOFT_CONTACT_KE_GAIN",
    "TRIMEDIA_CONTACT_RECORDS_MIN", "TRIMEDIA_VBD_MIN_ITERATIONS",
    "TRIMEDIA_MPM_MIN_ITERS_BATCH", "TRIMEDIA_MPM_MIN_ITERS_SINGLE", "TRIMEDIA_MPM_MAX_ITERS_BATCH",
    "TRIMEDIA_MPM_MAX_ITERS_SINGLE", "TRIMEDIA_MPM_TOLERANCE_SINGLE", "TRIMEDIA_MPM_TOLERANCE_BATCH",
    "TRIMEDIA_CLOTH_COLLIDER_MARGIN_MIN_M", "TRIMEDIA_CLOTH_COLLIDER_MARGIN_VOXELS", "TRIMEDIA_MASS_FLOOR_KG",
    "TRIMEDIA_MPM_STRIDE_LARGE_BATCH", "TRIMEDIA_MPM_STRIDE_BATCH", "TRIMEDIA_LARGE_BATCH_WORLDS",
    "TRIMEDIA_OMEGA_MAX_SINGLE", "TRIMEDIA_OMEGA_MIN_SINGLE", "TRIMEDIA_OMEGA_GAIN_SINGLE",
    "TRIMEDIA_OMEGA_MAX_BATCH", "TRIMEDIA_OMEGA_MIN_BATCH", "TRIMEDIA_OMEGA_GAIN_BATCH",
    "TRIMEDIA_MAX_SUBSTEPS", "TRIMEDIA_ADDED_MASS_OMEGA", "TRIMEDIA_MAX_COUPLING_ACCEL", "TRIMEDIA_EXTRAP_BETA",
    "TRIMEDIA_ANDERSON_WINDOW", "TRIMEDIA_MAX_PARTICLE_COUPLING_ACCEL",
)
#: Reclassified as non-retiring (guards, authoring defaults, contact-record capacity)
KEPT_34 = ("GRAVITY_EPS_M_S2", "DEFAULT_CLOTH_SIZE_M", "VBD_DEFAULT_CLOTH_THICKNESS_M",
           "TRIMEDIA_SOFT_CONTACT_BUFFER_MIN", "TRIMEDIA_SOFT_CONTACT_BUFFER_PER_PARTICLE")
#: The proxy route's "3.4" entries, retired by its A/B (cloth + continuum scenes run the tri-media coordinator)
RETIRED_PROXY_34 = ("CLOTH_MPM_PROXY_ROUTE", "PROXY_MAX_ITERATIONS", "PROXY_BUDGET_ITERS_PER_ITERATION",
                    "PROXY_CLOTH_MASS_SCALE", "PROXY_CLOTH_COLLIDER_MARGIN_M", "PROXY_CLOTH_COLLIDER_FRICTION",
                    "PROXY_STATIC_COLLIDER_FRICTION")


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
    names = ("legacy_calibration", "multirate", "mpm_builder", "coupled_builder", "rigid_builder", "elastic_builder",
             "routing")
    mods = {n: importlib.import_module(f"{PKG}.runtime.builders.{n}") for n in names}
    mods["multirate_scheduler"] = importlib.import_module(f"{PKG}.solvers.coupled.multirate_scheduler")
    return rt, mods


# ---------------------------------------------------------------------------------------------------------------------
# Scene metadata (synthetic, generic): spring-hung basin + liner + puddle; sphere dropped on a liner over a pool


def _prim(rt, kind, pos, dims, *, static, body=-1, mass=1.0):
    return rt.PrimitiveMeta(
        kind=kind, body_index=body, pos=tuple(pos), quat_wxyz=(1.0, 0.0, 0.0, 0.0), dims=dict(dims), is_static=static,
        is_kinematic=False, mu=0.5, restitution=0.0, mass_kg=None if static else mass,
    )


def _cloth(rt, size, thickness, density, pos, *, self_collision=False):
    return rt.DeformableEntityMeta(
        kind="cloth", particle_range=(0, 0), tris=None, tets=None, hexes=None, pinned=None, youngs_modulus_pa=1.0e5,
        poissons_ratio=0.3, density_kg_m3=density, damping_ratio=0.01, thickness_m=thickness, mu=0.4,
        self_collision=self_collision, params={"size_m": list(size)}, geometry="sheet", pos=pos,
    )


def _liquid(rt, lo, hi, spacing=0.008):
    return rt.FluidEntityMeta(
        kind="liquid", particle_range=(0, 0), particle_spacing_m=spacing, density_kg_m3=1000.0, viscosity_pa_s=1.0e-3,
        friction_angle_deg=0.0, cohesion_pa=0.0, init_box_min=tuple(lo), init_box_max=tuple(hi),
        params={"fill_box_min": list(lo), "fill_box_max": list(hi)},
    )


def _hung_basin(rt, *, m_basin, m_fluid, cloth_size, k=200.0, inner=(0.3, 0.3, 0.1), z0=0.1):
    """Basin on a vertical spring carrying a 1 mm liner (200 kg/m^3) and a puddle (Z_b = m_fl / m_b)."""
    basin = _prim(rt, "open_box", (0.0, 0.0, z0), {"inner_size_m": list(inner), "wall_thickness_m": 0.008},
                  static=False, body=0, mass=m_basin)
    spring = rt.JointMeta(kind="spring_1d", joint_index=-1, parent_body=-1, child_body=0, axis=(0.0, 0.0, 1.0),
                          limits=None, stiffness=k, damping=1.0, restitution=0.0, parent_primitive=-1, child_primitive=1)
    half = 0.05
    height = m_fluid / (1000.0 * (2.0 * half) ** 2)
    liquid = _liquid(rt, (-half, -half, z0 + 0.01), (half, half, z0 + 0.01 + height))
    cloth = _cloth(rt, cloth_size, 0.001, 200.0, (0.0, 0.0, z0 + 0.005))
    plane = _prim(rt, "plane", (0.0, 0.0, 0.0), {"normal": [0.0, 0.0, 1.0]}, static=True)
    return rt.ModelMetadata(primitives=[plane, basin], joints=[spring], deformables=[cloth], fluids=[liquid],
                            bodies_per_world=1)


def _sphere_on_liner(rt):
    """A 0.3 kg sphere dropped on a liner spanning a static tank of liquid (no catching container: Z_b = rho V_s / m)."""
    tank = _prim(rt, "open_box", (0.0, 0.0, 0.0), {"inner_size_m": [0.36, 0.36, 0.1], "wall_thickness_m": 0.01},
                 static=True)
    sphere = _prim(rt, "sphere", (0.0, 0.0, 0.2), {"radius_m": 0.03}, static=False, body=0, mass=0.3)
    cloth = _cloth(rt, (0.36, 0.36), 0.0015, 200.0, (0.0, 0.0, 0.1))
    liquid = _liquid(rt, (-0.05, -0.05, 0.1), (0.05, 0.05, 0.13))
    return rt.ModelMetadata(primitives=[tank, sphere], deformables=[cloth], fluids=[liquid], bodies_per_world=1)


def grid_tris(nx, ny):
    """Cloth grid triangulation with uniform diagonals (vertex (i, j) = i (ny + 1) + j)."""
    tris = []
    for i in range(nx):
        for j in range(ny):
            v00, v10, v01, v11 = i * (ny + 1) + j, (i + 1) * (ny + 1) + j, i * (ny + 1) + j + 1, (i + 1) * (ny + 1) + j + 1
            tris += [[v00, v10, v11], [v00, v11, v01]]
    return np.asarray(tris, dtype=np.int64)


class TestTriMediaRecipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt, cls.m = _load_runtime()
        cls.LC = cls.m["legacy_calibration"]

    def _recipe(self, md, pref):
        cb, mpm = self.m["coupled_builder"], self.m["mpm_builder"]
        planned = self.rt.plan_scene(md, pref)
        return cb.trimedia_coupling_recipe(md, planned.descriptor, planned.plan, pref, mpm.voxel_size_m(md, pref)), planned

    def test_recipe_is_derived_and_world_count_invariant(self):
        rt, rigid = self.rt, self.m["rigid_builder"]
        pref = rt.UserPreference()
        scenes = [
            # (metadata, Z_b, Z_c): basin 0.4 kg + 0.5 kg puddle on a 0.3 m liner, basin 0.35 kg + 0.6 kg on a smaller one
            (_hung_basin(rt, m_basin=0.4, m_fluid=0.5, cloth_size=(0.3, 0.3)), 0.5 / 0.4, 0.5 / (200.0 * 0.09 * 0.001)),
            (_hung_basin(rt, m_basin=0.35, m_fluid=0.6, cloth_size=(0.14, 0.1)), 0.6 / 0.35, 0.6 / (200.0 * 0.014 * 0.001)),
            (_sphere_on_liner(rt), None, None),
        ]
        for md, z_b, z_c in scenes:
            self.assertEqual(self.rt.plan_scene(md, pref).backend, "coupled_trimedia")
            rec, planned = self._recipe(md, pref)
            ts, cc = rec["timescales"], rec["coupling"]
            if z_b is not None:
                self.assertAlmostEqual(ts["Z_b"], z_b, places=6)
                self.assertAlmostEqual(ts["Z_c"], z_c, places=6)
            # max(Z_b, Z_c) >= 1 everywhere: the held window would be explicit at an added-mass ratio above one
            self.assertGreaterEqual(max(ts["Z_b"], ts["Z_c"]), 1.0)
            self.assertEqual(cc["mpm_stride"], 1)
            self.assertEqual((cc["added_mass_omega"], cc["anderson_window"]), (1.0, 0))
            self.assertAlmostEqual(cc["particle_coupling_omega"], 1.0 / (1.0 + ts["Z_c"]))
            self.assertTrue(cc["rigidify_deformable_colliders"])
            self.assertEqual((cc["max_coupling_accel"], cc["max_particle_coupling_accel"]), (0.0, 0.0))
            cfl = rigid.cfl_recipe(md, pref)
            initial = max(1, planned.plan.coupling.initial_substeps_M, cfl["k0"])
            self.assertEqual((cc["initial_substeps"], cc["max_substeps"]), (initial, max(initial, cfl["k_max"])))
            self.assertEqual(cc["extrap_beta"], 0.5 if initial > 1 else 0.0)
            for nw in (64, 512):
                rec_b, _ = self._recipe(dataclasses.replace(md, num_worlds=nw), pref)
                self.assertEqual(rec_b["coupling"], cc)
                self.assertEqual(rec_b["timescales"], ts)
        # The world count never enters the recipe source
        tree = ast.parse((RT_DIR / "builders" / "coupled_builder.py").read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "trimedia_coupling_recipe")
        self.assertNotIn("num_worlds", ast.unparse(fn))
        # The A/B rule of a compliant liner applies only to scenes without a carrying dynamic body
        self.assertTrue(self.m["coupled_builder"].liner_carried_by_dynamic_body(scenes[0][0]))

    def test_stencil_halo_grid(self):
        mpm = self.m["mpm_builder"]
        self.assertEqual(mpm.stencil_halo_cells(), 1)
        base = {"grid_type": "sparse", "grid_padding": self.LC.MPM_GRID_PADDING, "voxel_size": 0.016}
        rec = mpm.halo_grid_recipe(base)
        keys = ("grid_padding", "lazy_vdb_cache", "exact_grid_reuse", "grid_active_points")
        self.assertEqual(tuple(rec[k] for k in keys), (1, False, True, True))
        self.assertEqual(base["grid_padding"], self.LC.MPM_GRID_PADDING)  # pure
        fixed = mpm.halo_grid_recipe({"grid_type": "fixed", "grid_padding": self.LC.MPM_GRID_PADDING})
        self.assertEqual(fixed["grid_padding"], self.LC.MPM_GRID_PADDING)  # fixed grids keep their headroom
        # A 15 x 15 x 2-cell puddle: padded cells (n + 2 p)^3 shrink 4.6x from the sparse cap p = 4 to p = 1
        cap = self.LC.MPM_SPARSE_GRID_PADDING_MAX
        self.assertGreater((15 + 2 * cap) ** 2 * (2 + 2 * cap) / ((15 + 2) ** 2 * (2 + 2)), 4.5)

    def test_pressure_budget_uses_the_basin_added_mass(self):
        rt, mpm = self.rt, self.m["mpm_builder"]
        pref = rt.UserPreference()
        md = _hung_basin(rt, m_basin=0.4, m_fluid=0.5, cloth_size=(0.3, 0.3))
        rec, planned = self._recipe(md, pref)
        z_b = rec["timescales"]["Z_b"]
        dx = mpm.voxel_size_m(md, pref)
        cont = self.m["routing"].continuum_projection(md)
        recipe = mpm.mpm_recipe(cont, pref, None, desc=planned.descriptor, mpm_stride=1, z_ratio=z_b)
        budget = mpm.pressure_iteration_budget(cont, pref, dx, pref.substep_dt_s, desc=planned.descriptor, z_ratio=z_b,
                                               confined_piston=False)
        self.assertEqual((recipe["tolerance"], recipe["max_iterations"]), (budget["tolerance"], budget["max_iterations"]))
        self.assertAlmostEqual(recipe["tolerance"], pref.conservation_tol / z_b)
        full = mpm.halo_grid_recipe(mpm.continuum_boundary_recipe(md, recipe))
        self.assertEqual((full["density_projection"], full["idp_tolerance"], full["idp_max_iterations"]), ("idp", None, None))
        self.assertTrue(full["particle_wall_pushback"] and full["thin_wall_transfer_mask"])
        self.assertIsNone(full["volume_recovery_time"])

    def test_contact_stiffness_vbd_iterations_and_margin(self):
        rt, cb, eb = self.rt, self.m["coupled_builder"], self.m["elastic_builder"]
        pref = rt.UserPreference()
        h = pref.substep_dt_s
        # ke = m_min / (h^2 n_c): 0.4 kg on 17 x 17, 0.35 kg on 15 x 11, 0.3 kg on 19 x 19 cloth vertices
        for m_b, n_c, ke in ((0.4, 289, 79.7), (0.35, 165, 122.2), (0.3, 361, 47.9)):
            md = _hung_basin(rt, m_basin=m_b, m_fluid=0.5, cloth_size=(0.3, 0.3))
            val = cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=n_c)
            self.assertAlmostEqual(val, m_b / (h * h * n_c))
            self.assertAlmostEqual(val, ke, delta=0.05)
        # Full-surface records of a sheet lying on one face: V + E + F (a 14 x 10 grid with diagonals: 165 + 444 + 280,
        # the record count measured on such a liner flat on a container floor); the stiffness is shared over them
        for (nx, ny) in ((14, 10), (16, 16), (1, 1)):
            n_v = (nx + 1) * (ny + 1)
            n_rec = cb.liner_contact_record_count(grid_tris(nx, ny), n_v)
            self.assertEqual(n_rec, n_v + (nx * (ny + 1) + ny * (nx + 1) + nx * ny) + 2 * nx * ny)
        self.assertEqual(cb.liner_contact_record_count(grid_tris(14, 10), 165), 889)
        self.assertEqual(cb.liner_contact_record_count(None, 165), 165)
        self.assertEqual(cb.liner_contact_record_count(np.zeros((0, 3), dtype=np.int64), 7), 7)
        md = _hung_basin(rt, m_basin=0.35, m_fluid=0.5, cloth_size=(0.3, 0.3))
        ke_v = cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=165)
        ke_r = cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=165, n_contact_records=889)
        self.assertAlmostEqual(ke_r * 889, ke_v * 165)  # same summed Hessian m_min / h^2
        self.assertAlmostEqual(ke_r * 889 * h * h, 0.35)
        # Per body: a flat face as large as the sheet holds every record, a smaller one its area share (never below the
        # vertex share); curved bodies keep the vertex share
        basin = next(p for p in md.primitives if not p.is_static)
        a_b = cb.primitive_flat_support_area_m2(basin)
        self.assertGreater(a_b, 0.0)
        ke_a = cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=165, n_contact_records=889, sheet_area_m2=a_b)
        self.assertAlmostEqual(ke_a, ke_r)
        ke_half = cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=165, n_contact_records=889,
                                                sheet_area_m2=2.0 * a_b)
        self.assertAlmostEqual(ke_half * h * h * 889 * 0.5, 0.35)
        ke_tiny = cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=165, n_contact_records=889,
                                                sheet_area_m2=1.0e3 * a_b)
        self.assertAlmostEqual(ke_tiny, ke_v)
        ball = dataclasses.replace(basin, kind="sphere", dims={"radius_m": 0.032})
        self.assertEqual(cb.primitive_flat_support_area_m2(ball), 0.0)
        md_ball = dataclasses.replace(md, primitives=[p if p is not basin else ball for p in md.primitives])
        ke_ball = cb.trimedia_contact_stiffness(md_ball, pref, n_cloth_vertices=165, n_contact_records=889,
                                                sheet_area_m2=a_b)
        self.assertAlmostEqual(ke_ball, ke_v)
        self.assertAlmostEqual(cb.liner_sheet_area_m2(np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], float),
                                                      np.array([[0, 1, 2]])), 1.0)
        self.assertEqual(cb.liner_sheet_area_m2(np.zeros((3, 3)), None), 0.0)
        md = _hung_basin(rt, m_basin=0.4, m_fluid=0.5, cloth_size=(0.3, 0.3))
        self.assertIsNone(cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=0))
        self.assertIsNone(cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=289, n_contact_records=0))
        no_body = dataclasses.replace(md, primitives=[md.primitives[0]], joints=[])
        self.assertIsNone(cb.trimedia_contact_stiffness(no_body, pref, n_cloth_vertices=289))
        # VBD iterations: hop diameter of the cloth graph (uniform diagonals shorten one diagonal direction only)
        for (nx, ny), d in (((16, 16), 32), ((14, 10), 24), ((18, 18), 36), ((1, 1), 2)):
            self.assertEqual(eb.mesh_edge_diameter(grid_tris(nx, ny)), d)
            self.assertEqual(cb.trimedia_vbd_iterations(10, grid_tris(nx, ny)), max(10, d))
        self.assertEqual(eb.mesh_edge_diameter(np.zeros((0, 3), dtype=np.int64)), 0)
        self.assertEqual(cb.trimedia_vbd_iterations(10, None), 10)
        # Two disconnected sheets: the larger component's diameter
        two = np.concatenate([grid_tris(4, 4), grid_tris(2, 2) + 100])
        self.assertEqual(eb.mesh_edge_diameter(two), 8)
        # Liner face material thickness: half the sheet
        self.assertAlmostEqual(cb.trimedia_cloth_collider_margin_m(md), 0.0005)

    def test_vbd_self_contact_from_sheet_thicknesses(self):
        rt, eb = self.rt, self.m["elastic_builder"]
        pref = rt.UserPreference()

        def legacy(t):  # Stage 3.2 clamps (0.5-3 mm gap, 1-4 mm margin = 2 gap), for comparison only
            gap = max(0.0005, min(0.003, t))
            return gap, max(0.001, min(0.004, 2.0 * gap))

        for t in (0.0005, 0.001, 0.0015, 0.002):
            md = rt.ModelMetadata(deformables=[_cloth(rt, (0.2, 0.2), t, 200.0, (0.0, 0.0, 0.3), self_collision=True)])
            rec = eb.vbd_recipe(md, pref)
            self.assertEqual((rec["particle_self_contact_gap"], rec["particle_self_contact_margin"]), (t, 2.0 * t))
            self.assertAlmostEqual(rec["particle_self_contact_gap"], legacy(t)[0])
            self.assertAlmostEqual(rec["particle_self_contact_margin"], legacy(t)[1])
        two = rt.ModelMetadata(deformables=[_cloth(rt, (0.2, 0.2), 0.001, 200.0, (0.0, 0.0, 0.3)),
                                            _cloth(rt, (0.2, 0.2), 0.004, 200.0, (0.0, 0.0, 0.4))])
        rec = eb.vbd_recipe(two, pref)
        self.assertEqual((rec["particle_self_contact_gap"], rec["particle_self_contact_margin"]), (0.001, 0.005))
        none = eb.vbd_recipe(rt.ModelMetadata(), pref)
        self.assertEqual(none["particle_self_contact_gap"], self.LC.VBD_DEFAULT_CLOTH_THICKNESS_M)

    def test_suspended_container_defaults(self):
        rt, cb, mr = self.rt, self.m["coupled_builder"], self.m["multirate"]
        md = _hung_basin(rt, m_basin=0.4, m_fluid=0.5, cloth_size=(0.3, 0.3))
        g = 9.81
        m_load = 0.5 + 200.0 * 0.09 * 0.001
        self.assertAlmostEqual(cb.suspended_container_min_equilibrium_bottom_z(md), 0.1 - m_load * g / 200.0 - 0.008,
                               places=6)
        # Omitted inner size / wall thickness: the one open-container source (characteristic extents, default wall)
        bare = dataclasses.replace(md.primitives[1], dims={})
        md_bare = dataclasses.replace(md, primitives=[md.primitives[0], bare])
        _ix, _iy, _lz, floor = mr.open_box_inner(bare)
        self.assertAlmostEqual(
            cb.suspended_container_min_equilibrium_bottom_z(md_bare),
            floor - m_load * g / 200.0 - self.LC.DEFAULT_OPEN_BOX_WALL_THICKNESS_M,
            places=6,
        )
        # Zero-thickness cloth carries no load (no thickness floor)
        thin = dataclasses.replace(md, deformables=[dataclasses.replace(md.deformables[0], thickness_m=0.0)])
        self.assertAlmostEqual(cb.suspended_container_min_equilibrium_bottom_z(thin), 0.1 - 0.5 * g / 200.0 - 0.008,
                               places=6)
        # Plane clearance: the largest continuum particle radius
        self.assertAlmostEqual(cb.suspended_plane_clearance_m(md), 0.004)
        self.assertEqual(cb.suspended_plane_clearance_m(dataclasses.replace(md, fluids=[])), 0.0)

    def test_registry_and_sources_without_retired_34(self):
        LC = self.LC
        reg = LC.registry()
        self.assertEqual(len(RETIRED_34), 41)
        self.assertEqual(len(reg), 83)
        for name in RETIRED_34 + RETIRED_PROXY_34:
            self.assertNotIn(name, reg)
            self.assertFalse(hasattr(LC, name), name)
        for name in KEPT_34:
            self.assertEqual(reg[name].retire_in, LC.NON_RETIRING, name)
            self.assertTrue(reg[name].justification, name)
        self.assertEqual([n for n, e in reg.items() if e.retire_in in ("3.3", "3.4")], [])
        sources = list(RT_DIR.rglob("*.py")) + list(COUPLED_DIR.glob("*.py"))
        for path in sources:
            if path.name == "legacy_calibration.py":
                continue
            src = path.read_text()
            for name in RETIRED_34 + RETIRED_PROXY_34:
                self.assertNotIn(name, src, f"{path.name} references retired {name}")

    def test_source_contracts(self):
        da = (COUPLED_DIR / "domain_adapters.py").read_text()
        kernels = (COUPLED_DIR / "coupled_n_kernels.py").read_text()
        coord = (COUPLED_DIR / "solver_coupled_n.py").read_text()
        sched = (COUPLED_DIR / "multirate_scheduler.py").read_text()
        # Vertex wall impulses: harvested once, right after the grid scatter, guarded, without atomics
        tree = ast.parse(da)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MPMDomainAdapter")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "harvest_particle_forces")
        body = ast.unparse(fn)
        self.assertIn("collect_wall_impulses", body)
        self.assertLess(body.index("harvest_mpm_deformable_forces_zerocopy_kernel,"),
                        body.index("harvest_mpm_vertex_wall_impulses_kernel,"))
        ktree = ast.parse(kernels)
        names = [n.name for n in ktree.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(names.index("harvest_mpm_vertex_wall_impulses_kernel"),
                         names.index("harvest_mpm_deformable_forces_zerocopy_kernel") + 1)
        ksrc = ast.unparse(next(n for n in ktree.body if isinstance(n, ast.FunctionDef)
                                and n.name == "harvest_mpm_vertex_wall_impulses_kernel"))
        self.assertIn("particle_inv_mass[p] <= 0.0", ksrc)
        self.assertIn("wp.isfinite", ksrc)
        self.assertNotIn("atomic", ksrc)
        # No post-step projection of the continuum in the coordinator
        self.assertNotIn("project_outside", coord)
        self.assertNotIn("project_mpm_outside", coord + sched)
        # The tri-media builder: boundary module, stencil-halo grid, projection particles, derived MultiRateConfig
        cb_tree = ast.parse((RT_DIR / "builders" / "coupled_builder.py").read_text())
        inst = next(n for n in cb_tree.body if isinstance(n, ast.FunctionDef) and n.name == "instantiate_coupled_trimedia")
        src = ast.unparse(inst)
        for needed in ("continuum_boundary_recipe", "halo_grid_recipe", "set_projection_particles",
                       "trimedia_coupling_recipe", "trimedia_cloth_collider_margin_m", "trimedia_vbd_iterations"):
            self.assertIn(needed, src)
        self.assertLess(src.index("setup_collider"), src.index("set_projection_particles"))
        call = next(n for n in ast.walk(inst) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "MultiRateConfig")
        kw = {k.arg: ast.unparse(k.value).replace("'", '"') for k in call.keywords}
        for key in ("initial_substeps", "max_substeps", "dynamic_multirate", "added_mass_omega", "max_coupling_accel",
                    "mpm_stride", "extrap_beta", "anderson_window", "particle_coupling_omega",
                    "max_particle_coupling_accel"):
            self.assertEqual(kw[key], f'cc["{key}"]', key)
        self.assertNotIn("project_mpm_outside", kw)
        self.assertIn("ppw", kw["deformable_particle_ids"])
        self.assertNotIn("LC.", src.replace("LC.TRIMEDIA_SOFT_CONTACT_BUFFER", ""))
        # Cloth + continuum without a dynamic body: the tri-media coordinator (the A/B retired the proxy route and its
        # post-step projection); the upstream proxy solver stays, nothing in the runtime routes to it
        eng = (RT_DIR / "engine.py").read_text()
        etree = ast.parse(eng)
        make = next(n for n in ast.walk(etree) if isinstance(n, ast.If) and "coupled_cloth_mpm" in ast.unparse(n.test))
        self.assertEqual(ast.unparse(make.body[-1]), "return coupled_builder.instantiate_coupled_trimedia(self)")
        for path in RT_DIR.rglob("*.py"):
            src = path.read_text()
            for gone in ("SolverCoupledProxy(", "import SolverCoupledProxy", "instantiate_coupled_cloth_mpm",
                         "project_outside(", "CLOTH_MPM_PROXY_ROUTE"):
                self.assertNotIn(gone, src, f"{path.name}: {gone}")
        self.assertTrue((COUPLED_DIR / "solver_coupled_proxy.py").exists())

    def test_suspended_plane_rule_uses_the_full_scene(self):
        rt, cb = self.rt, self.m["coupled_builder"]
        # Spring-hung basin whose loaded bottom sinks below the ground plane (z = 0) only with the puddle on board
        md = _hung_basin(rt, m_basin=0.4, m_fluid=0.5, cloth_size=(0.3, 0.3), k=120.0, inner=(0.24, 0.24, 0.08), z0=0.0273)
        limit = cb.suspended_plane_limit_z(md)
        m_load = 0.5 + 200.0 * 0.09 * 0.001
        self.assertAlmostEqual(limit, 0.0273 - m_load * 9.81 / 120.0 - 0.008 - 0.004, places=9)
        self.assertLess(limit, 0.0)  # the ground must stop colliding with particles
        # The cloth-only projection of the batched VBD model (no continuum) would keep the plane: the liner would rest
        # on the ground inside the sinking basin and the spring would carry k z_floor of the load only
        projection = dataclasses.replace(md, fluids=[])
        self.assertGreater(cb.suspended_plane_limit_z(projection), 0.0)

    def test_liner_share_and_supported_relaxation(self):
        rt, cb, mr = self.rt, self.m["coupled_builder"], self.m["multirate"]
        pref = rt.UserPreference()
        h = pref.substep_dt_s
        md = _hung_basin(rt, m_basin=0.4, m_fluid=0.5, cloth_size=(0.3, 0.3))
        ts = mr.coupling_timescales(md, 0.016, h)
        n_c = 289
        share = cb.liner_fluid_share_kg(ts, n_c)
        self.assertAlmostEqual(share, ts["fluid_mass_kg"] / n_c)
        self.assertEqual(cb.liner_fluid_share_kg(ts, 0), 0.0)
        ke = cb.trimedia_contact_stiffness(md, pref, n_cloth_vertices=n_c)
        m_c, m_fl, m_b = ts["cloth_mass_kg"], ts["fluid_mass_kg"], 0.4
        w = cb.liner_supported_relaxation(ts, share, ke, h, n_c)
        # Per vertex: (m_v + h^2 ke / 4) / (m_v + h^2 ke / 4 + share) = (m_c + m_b / 4) / (m_c + m_b / 4 + m_fl)
        self.assertAlmostEqual(w, (m_c + m_b / 4.0) / (m_c + m_b / 4.0 + m_fl))
        # A free vertex keeps the node-local 1 / (1 + Z_c)
        self.assertAlmostEqual(cb.liner_supported_relaxation(ts, share, None, h, n_c), 1.0 / (1.0 + ts["Z_c"]))
        self.assertEqual(cb.liner_supported_relaxation(ts, 0.0, ke, h, n_c), 1.0)

    def test_scheduler_windows_and_vertex_ids(self):
        ms = self.m["multirate_scheduler"]
        for s in (1, 2, 3, 4):
            sch = ms.MultiRateScheduler(ms.MultiRateConfig(mpm_stride=s))
            self.assertEqual([sch.should_run_slow_domain() for _ in range(12)], [(i % s == 0, s) for i in range(12)])
        self.assertIsNone(ms.MultiRateConfig().deformable_particle_ids)
        nworld, ppw, n_c = 3, 10, 4
        ids = (np.arange(nworld)[:, None] * ppw + np.arange(n_c)[None, :]).reshape(-1)
        self.assertEqual(ids.tolist(), [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23])


# ---------------------------------------------------------------------------------------------------------------------
# NumPy twin of the deformable branch of phase_fraction_idp.swept_wall_pushback (float64)

CLOSEST_POINT_NORMAL_EPSILON = 1.0e-3  # rasterized_collisions._CLOSEST_POINT_NORMAL_EPSILON
CORNER_PASSES = 3  # phase_fraction_idp._CORNER_PASSES


def solve_coulomb_isotropic(mu, nor, u):
    """``contact_solver_kernels.solve_coulomb_isotropic``."""
    u = u.copy()
    u_n = float(np.dot(u, nor))
    if u_n < 0.0:
        u -= u_n * nor
        tau = float(np.dot(u, u))
        alpha = mu * u_n
        if tau <= alpha * alpha:
            u = np.zeros(3)
        else:
            u *= 1.0 + mu * u_n / math.sqrt(tau)
    return u


def closest_point_triangle(p, a, b, c):
    """Closest point of triangle abc to p and its barycentric weights (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (1.0, 0.0, 0.0)
    bp = p - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b, (0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab, (1.0 - v, v, 0.0)
    cp = p - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c, (0.0, 0.0, 1.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac, (1.0 - w, 0.0, w)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), (0.0, 1.0 - w, w)
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return a + ab * v + ac * w, (1.0 - v - w, v, w)


class Sheet:
    """Triangulated liner at t_n: vertex positions / velocities, faces (corner order = barycentric order u, v, 1-u-v),
    face material thickness (half the sheet) and friction. Flat sheets only: the average face normal of the kernel's
    sign test is the face normal."""

    def __init__(self, points, velocities, tris, thickness, friction=0.4):
        self.x = np.asarray(points, dtype=np.float64)
        self.v = np.asarray(velocities, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64)
        self.thickness = float(thickness)
        self.friction = float(friction)

    def face_normal(self, f):
        a, b, c = self.x[self.tris[f]]
        n = np.cross(b - a, c - a)
        return n / np.linalg.norm(n)

    @staticmethod
    def weights(u, v):
        return (u, v, 1.0 - u - v)

    def eval_velocity(self, f, u, v):
        return sum(wk * self.v[k] for wk, k in zip(self.weights(u, v), self.tris[f]))

    def closest(self, p, max_dist):
        """``mesh_query_point_no_sign`` + average-normal sign: (found, point, normal, sign, face, u, v)."""
        best = None
        for f, (ia, ib, ic) in enumerate(self.tris):
            q, w = closest_point_triangle(p, self.x[ia], self.x[ib], self.x[ic])
            d = float(np.linalg.norm(p - q))
            if d <= max_dist and (best is None or d < best[0]):
                best = (d, q, f, w)
        if best is None:
            return False, np.zeros(3), np.zeros(3), 1.0, -1, 0.0, 0.0
        _d, q, f, w = best
        n = self.face_normal(f)
        sign = 1.0 if np.dot(n, p - q) > 0.0 else -1.0
        return True, q, n, sign, f, w[0], w[1]

    def ray(self, start, direction, max_t):
        """``mesh_query_ray`` (closest hit, both sides): (hit, t, face, u, v), point = u a + v b + (1-u-v) c."""
        best = None
        for f, (ia, ib, ic) in enumerate(self.tris):
            a, b, c = self.x[ia], self.x[ib], self.x[ic]
            e1, e2 = b - a, c - a
            pv = np.cross(direction, e2)
            det = float(np.dot(e1, pv))
            if abs(det) < 1.0e-18:
                continue
            tv = start - a
            b1 = float(np.dot(tv, pv)) / det
            qv = np.cross(tv, e1)
            b2 = float(np.dot(direction, qv)) / det
            t = float(np.dot(e2, qv)) / det
            if b1 < 0.0 or b2 < 0.0 or b1 + b2 > 1.0 or t < 0.0 or t > max_t:
                continue
            if best is None or t < best[0]:
                best = (t, f, 1.0 - b1 - b2, b1)
        if best is None:
            return False, 0.0, -1, 0.0, 0.0
        return True, best[0], best[1], best[2], best[3]


def sweep_tunnel(sheet, start, end, radius):
    """``_sweep_tunnel`` (collider frame)."""
    segment = end - start
    length = float(np.linalg.norm(segment))
    if length > 0.0:
        direction = segment / length
        hit, t, f, u, v = sheet.ray(start, direction, length)
        if hit:
            n = sheet.face_normal(f)
            if np.dot(direction, n) < 0.0:
                return True, start + t * direction + (radius + sheet.thickness) * n, n, f, u, v
    return False, end.copy(), np.zeros(3), -1, 0.0, 0.0


def sweep_proximity(sheet, start, end, radius, min_reach):
    """``_sweep_proximity`` (collider frame)."""
    reach = max(radius + float(np.linalg.norm(end - start)), min_reach) + sheet.thickness
    found, closest, normal, sign, f, u, v = sheet.closest(end, reach)
    if found:
        target = radius + sheet.thickness
        offset = end - closest
        distance = float(np.linalg.norm(offset))
        if sign < 0.0 or distance < target:
            outward = normal
            if distance >= CLOSEST_POINT_NORMAL_EPSILON:
                outward = offset * (sign / distance)
            return True, closest + target * outward, outward, f, u, v
    return False, end.copy(), np.zeros(3), -1, 0.0, 0.0


def deformable_pushback(x_start, positions, velocities, masses, radii, sheet, dt, query_distance, *, convention="v11"):
    """Deformable branch of ``swept_wall_pushback`` for one liner mesh synchronized at t_n.

    ``convention="v11"`` (Step 3 kernel): start x_n, end x_{n+1} - v_m dt, corrected x = p + v_m dt, with v_m the mesh
    velocity at the closest surface point to x_n. ``"legacy"`` (Step 2 kernel, which assumed an end-of-step mesh):
    start x_n + v_m dt with v_m at the closest point to x_{n+1}, end x_{n+1}. Returns positions, velocities, the
    per-vertex wall impulses and one record per booked correction (particle, m dv, face, weights, stage).
    """
    x_out = np.array(positions, dtype=np.float64)
    v_out = np.array(velocities, dtype=np.float64)
    vertex_impulse = np.zeros_like(sheet.x)
    records = []
    for i in range(x_out.shape[0]):
        if masses[i] == 0.0:
            continue
        x0, x, v, radius = x_start[i], x_out[i].copy(), v_out[i].copy(), radii[i]
        for _sweep in range(CORNER_PASSES):
            moved = False
            reach = max(radius + float(np.linalg.norm(x - x0)), query_distance) + sheet.thickness
            found, _c, _n, _s, f, u, w = sheet.closest(x0 if convention == "v11" else x, reach)
            v_m = sheet.eval_velocity(f, u, w) if found else np.zeros(3)
            shift = v_m * dt if convention == "v11" else np.zeros(3)
            start = x0 if convention == "v11" else x0 + v_m * dt
            for stage in range(2):
                end = x - shift
                if stage == 0:
                    corrected, p, normal, face, bu, bv = sweep_tunnel(sheet, start, end, radius)
                else:
                    corrected, p, normal, face, bu, bv = sweep_proximity(sheet, start, end, radius, query_distance)
                if not corrected:
                    continue
                moved = True
                x = p + shift
                relative = v - sheet.eval_velocity(face, bu, bv)
                dv = solve_coulomb_isotropic(sheet.friction, normal, relative) - relative
                if np.dot(dv, dv) > 0.0:
                    v = v + dv
                    impulse = -masses[i] * dv
                    weights = sheet.weights(bu, bv)
                    for wk, k in zip(weights, sheet.tris[face]):
                        vertex_impulse[k] += wk * impulse
                    records.append((i, masses[i] * dv, face, weights, stage))
            if not moved:
                break
        x_out[i], v_out[i] = x, v
    return x_out, v_out, vertex_impulse, records


def flat_sheet(n, size, z, velocity_fn, thickness):
    """(n x n)-quad sheet in the plane z, normal +z (toward the continuum above), vertex velocities velocity_fn(x)."""
    g = np.linspace(-0.5 * size, 0.5 * size, n + 1)
    pts = np.array([(gx, gy, z) for gx in g for gy in g], dtype=np.float64)
    tris = grid_tris(n, n)
    a, b, c = pts[tris[0]]
    if np.cross(b - a, c - a)[2] < 0.0:
        tris = tris[:, [0, 2, 1]]
    return Sheet(pts, np.array([velocity_fn(p) for p in pts]), tris, thickness)


def vertex_harvest(inv_H, grid_records, wall_impulse, inv_mass, n_out, tris, ids):
    """Twin of the exactly-once nodal harvest: barycentric grid scatter / H, then the vertex wall impulse / H."""
    out = np.zeros((n_out, 3))
    for face, (wu, wv), imp in grid_records:
        for wk, k in zip((wu, wv, 1.0 - wu - wv), tris[face]):
            dst = ids[k]
            if inv_mass[dst] > 0.0 and wk > 0.0:
                out[dst] += wk * imp * inv_H
    for p in range(min(len(wall_impulse), n_out)):
        if inv_mass[p] > 0.0 and np.all(np.isfinite(wall_impulse[p])):
            out[p] += wall_impulse[p] * inv_H
    return out


RADIUS, THICKNESS, QUERY = 0.004, 0.0005, 0.016  # r_p, liner material thickness (t / 2), query distance (one cell)


class TestDeformableSweepTwin(unittest.TestCase):
    def test_rising_sheet_keeps_the_particle_in_front_of_the_end_of_step_sheet(self):
        dt, v_s = 1.0 / 240.0, 0.6
        sheet = flat_sheet(4, 0.2, 0.0, lambda p: np.array([0.0, 0.0, v_s]), THICKNESS)
        x0 = np.array([[0.013, -0.021, RADIUS + THICKNESS + 0.0002]])
        v0 = np.array([[0.05, 0.0, -0.1]])
        x1 = x0 + v0 * dt
        z_end_sheet = v_s * dt
        out = {c: deformable_pushback(x0, x1, v0, np.ones(1), np.full(1, RADIUS), sheet, dt, QUERY, convention=c)
               for c in ("v11", "legacy")}
        x_new, v_new, J, rec = out["v11"]
        self.assertEqual(len(rec), 1)
        self.assertAlmostEqual(float(x_new[0, 2]) - z_end_sheet, RADIUS + THICKNESS, delta=1.0e-12)
        self.assertGreaterEqual(float(v_new[0, 2]), v_s - 1.0e-12)  # inelastic: moves at least with the sheet
        np.testing.assert_allclose(J.sum(axis=0), -(v_new[0] - v0[0]), atol=1.0e-12)
        # The Step 2 convention measured against the t_n sheet: the particle sits v_s dt too close to the moved liner
        x_old = out["legacy"][0]
        self.assertLess(float(x_old[0, 2]) - z_end_sheet, RADIUS + THICKNESS - 0.5 * v_s * dt)

    def test_sheet_moving_three_exclusion_layers_per_step_is_not_tunnelled(self):
        dt = 1.0 / 240.0
        layer = RADIUS + THICKNESS
        v_s = 3.0 * layer / dt
        sheet = flat_sheet(4, 0.2, 0.0, lambda p: np.array([0.0, 0.0, v_s]), THICKNESS)
        x0 = np.array([[0.031, 0.017, 1.2 * layer]])
        v0 = np.zeros((1, 3))
        x_new, v_new, _J, rec = deformable_pushback(x0, x0.copy(), v0, np.ones(1), np.full(1, RADIUS), sheet, dt, QUERY)
        self.assertEqual(rec[0][4], 0)  # caught by the tunnelling ray, not by proximity
        self.assertAlmostEqual(float(x_new[0, 2]) - v_s * dt, layer, delta=1.0e-12)
        self.assertAlmostEqual(float(v_new[0, 2]), v_s, delta=1.0e-12)
        # The Step 2 convention lets the sheet pass under the particle (it ends behind the moved liner)
        x_old = deformable_pushback(x0, x0.copy(), v0, np.ones(1), np.full(1, RADIUS), sheet, dt, QUERY,
                                    convention="legacy")[0]
        self.assertLess(float(x_old[0, 2]), v_s * dt)

    def test_lift_and_shake_booking_balances_and_weights_partition_unity(self):
        rng = np.random.default_rng(3)
        dt, t = 1.0 / 240.0, 0.31
        omega = 2.0 * math.pi * 2.5

        def vel(p):  # lift 0.5 m/s + lateral / vertical shake + a sagging mode (non-uniform vertex velocities)
            sag = -0.3 * math.cos(math.pi * p[0] / 0.2) * math.cos(math.pi * p[1] / 0.2)
            return np.array([0.2 * math.sin(omega * t), -0.1, 0.5 + 0.4 * math.cos(omega * t) + sag])

        sheet = flat_sheet(6, 0.2, 0.05, vel, THICKNESS)
        n = 600
        x0 = np.column_stack([rng.uniform(-0.08, 0.08, n), rng.uniform(-0.08, 0.08, n),
                              0.05 + rng.uniform(RADIUS + THICKNESS + 1.0e-4, 0.012, n)])
        v0 = rng.normal(0.0, 0.5, (n, 3)) + np.array([0.0, 0.0, -0.8])
        masses = rng.uniform(0.5, 1.5, n) * 5.0e-4
        x_new, v_new, J, rec = deformable_pushback(x0, x0 + v0 * dt, v0, masses, np.full(n, RADIUS), sheet, dt, QUERY)
        self.assertGreater(len(rec), 100)
        momentum = (masses[:, None] * (v_new - v0)).sum(axis=0)
        np.testing.assert_allclose(momentum + J.sum(axis=0), 0.0, atol=1.0e-12 * np.abs(J).sum())
        for _i, _mdv, _f, weights, _stage in rec:
            self.assertAlmostEqual(sum(weights), 1.0, delta=1.0e-12)
            self.assertTrue(all(wk >= -1.0e-12 for wk in weights))
        # Every corrected particle ends in front of the end-of-step liner (the sheet near it moves with v_m)
        for i in sorted({r[0] for r in rec}):
            _found, _c, _n, _s, f, u, w = sheet.closest(x0[i], 1.0)
            z_sheet_end = 0.05 + sheet.eval_velocity(f, u, w)[2] * dt
            self.assertGreaterEqual(float(x_new[i, 2]) - z_sheet_end, RADIUS + THICKNESS - 1.0e-12)

    def test_resting_mesh_is_the_step2_kernel_bit_for_bit(self):
        rng = np.random.default_rng(5)
        dt = 1.0 / 240.0
        sheet = flat_sheet(4, 0.2, 0.0, lambda p: np.zeros(3), THICKNESS)
        n = 200
        x0 = np.column_stack([rng.uniform(-0.09, 0.09, n), rng.uniform(-0.09, 0.09, n), rng.uniform(0.002, 0.02, n)])
        v0 = rng.normal(0.0, 1.0, (n, 3))
        a = deformable_pushback(x0, x0 + v0 * dt, v0, np.ones(n), np.full(n, RADIUS), sheet, dt, QUERY)
        b = deformable_pushback(x0, x0 + v0 * dt, v0, np.ones(n), np.full(n, RADIUS), sheet, dt, QUERY, convention="legacy")
        self.assertGreater(len(a[3]), 10)
        for ka, kb in zip(a[:3], b[:3]):
            self.assertTrue(np.array_equal(ka, kb))

    def test_exactly_once_vertex_harvest_twin(self):
        # B = 3 interleaved worlds of 4 cloth vertices (one quad) + 6 fluid particles; vertex 2 of world 1 pinned
        B, n_c, ppw = 3, 4, 10
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        inv_mass = np.ones(B * ppw)
        inv_mass[1 * ppw + 2] = 0.0
        rng = np.random.default_rng(9)
        wall = np.zeros((B * ppw, 3))
        for w in range(B):
            wall[w * ppw : w * ppw + n_c] = rng.normal(size=(n_c, 3))
        H = 1.0 / 240.0
        out = np.zeros((B * ppw, 3))
        expect = np.zeros((B * ppw, 3))
        for w in range(B):
            ids = [w * ppw + k for k in range(n_c)]
            grid = [(0, (0.2, 0.3), rng.normal(size=3)), (1, (0.5, 0.25), rng.normal(size=3))]
            out += vertex_harvest(1.0 / H, grid, np.zeros((B * ppw, 3)), inv_mass, B * ppw, tris, ids)
            for face, (wu, wv), imp in grid:
                for wk, k in zip((wu, wv, 1.0 - wu - wv), tris[face]):
                    if inv_mass[ids[k]] > 0.0:
                        expect[ids[k]] += wk * imp / H
        out += vertex_harvest(1.0 / H, [], wall, inv_mass, B * ppw, tris, list(range(n_c)))
        expect += np.where(inv_mass[:, None] > 0.0, wall / H, 0.0)
        np.testing.assert_allclose(out, expect, atol=1.0e-12)
        fluid = [w * ppw + k for w in range(B) for k in range(n_c, ppw)]
        self.assertTrue(np.all(out[fluid] == 0.0))
        self.assertTrue(np.all(out[1 * ppw + 2] == 0.0))


# ---------------------------------------------------------------------------------------------------------------------
# NumPy twin of the lagged liner coupling: one liner vertex (or the lumped liner) carrying its continuum share


def liner_vertex_matrix(omega, m_v, k_s, share, h):
    """One step of the lagged node-local coupling, state ``[x, v, u, F]`` (vertex position / velocity, continuum
    velocity, relaxed force): MPM with the vertex kinematic (the share follows the vertex, reaction
    ``-share (v - u) / h``), relaxation, implicit (backward Euler) vertex step on a support spring ``k_s`` (fixed
    support; ``k_s = 0``: free vertex). Linear: perturbations of the resting state."""
    row_f = np.array([0.0, -omega * share / h, omega * share / h, 1.0 - omega])
    den = m_v + h * h * k_s
    row_v = (np.array([-h * k_s, m_v, 0.0, 0.0]) + h * row_f) / den
    return np.array([np.array([1.0, 0.0, 0.0, 0.0]) + h * row_v, row_v, [0.0, 1.0, 0.0, 0.0], row_f])


def lumped_liner_matrix(omega, m_c, k_c, m_b, k_b, c_b, m_fl, h):
    """Lumped liner (mass ``m_c``) on its contact springs ``k_c`` to a moving support body (``m_b`` on a spring
    ``k_b`` / damper ``c_b`` to the world), the continuum ``m_fl`` lagged on the liner; state
    ``[x_v, v_v, x_b, v_b, u, F]``, implicit step of liner + body (as the converged VBD block solve)."""
    row_f = np.zeros(6)
    row_f[1], row_f[4], row_f[5] = -omega * m_fl / h, omega * m_fl / h, 1.0 - omega
    a = np.array([[m_c + h * h * k_c, -h * h * k_c], [-h * h * k_c, m_b + h * h * (k_c + k_b) + h * c_b]])
    rhs_v = h * row_f
    rhs_v[0] -= h * k_c
    rhs_v[1] += m_c
    rhs_v[2] += h * k_c
    rhs_b = np.zeros(6)
    rhs_b[0], rhs_b[2], rhs_b[3] = h * k_c, -h * (k_c + k_b), m_b
    inv = np.linalg.inv(a)
    v_v = inv[0, 0] * rhs_v + inv[0, 1] * rhs_b
    v_b = inv[1, 0] * rhs_v + inv[1, 1] * rhs_b
    eye = np.eye(6)
    return np.array([eye[0] + h * v_v, v_v, eye[2] + h * v_b, v_b, eye[1], row_f])


def spectral_radius(a):
    return float(np.max(np.abs(np.linalg.eigvals(a))))


def lumped_load_error(omega, m_c, m_b, m_fl, k_b, c_b, h, t_land, v_land, windows):
    """Time-domain lumped liner + support with gravity: the continuum lands at ``t_land`` with ``v_land``; spring load
    error ``|k_b (x_empty - x_b) - m_fl g| / (m_fl g)`` of the body over the time windows."""
    g = 9.81
    k_c = m_b / (h * h)  # n_c vertices of the derived ke = m_b / (h^2 n_c)
    x_b = -(m_b + m_c) * g / k_b
    x_v = x_b - m_c * g / k_c
    v_v = v_b = force = 0.0
    u = -v_land
    xs = []
    a = np.array([[m_c + h * h * k_c, -h * h * k_c], [-h * h * k_c, m_b + h * h * (k_c + k_b) + h * c_b]])
    steps = int(round(max(t1 for _t0, t1 in windows) / h))
    for n in range(steps):
        raw = 0.0
        if n * h >= t_land:
            raw = -m_fl * (v_v - (u - g * h)) / h
            u = v_v
        force = (1.0 - omega) * force + omega * raw
        rhs = np.array([m_c * v_v + h * (force - m_c * g - k_c * (x_v - x_b)),
                        m_b * v_b + h * (k_c * (x_v - x_b) - k_b * x_b - m_b * g)])
        v_v, v_b = np.linalg.solve(a, rhs)
        x_v, x_b = x_v + h * v_v, x_b + h * v_b
        xs.append(x_b)
    xs = np.asarray(xs)
    x_empty = -(m_b + m_c) * g / k_b
    return [abs(k_b * (x_empty - xs[int(round(t0 / h)) : int(round(t1 / h))].mean()) - m_fl * g) / (m_fl * g)
            for t0, t1 in windows]


#: (m_cloth, m_basin, m_fluid, n_c, spring k, damper c): a 15 x 11-vertex liner under a 0.6 kg column in a 0.35 kg
#: basin, and a 17 x 17-vertex liner under 0.5 kg in a 0.4 kg basin (the two public spring-basin set-ups)
LINER_CASES = ((0.0084, 0.35, 0.6, 165, 140.0, 12.0), (0.05, 0.4, 0.5, 289, 120.0, 6.0))


class TestLinerRelaxationTwin(unittest.TestCase):
    h = 1.0 / 240.0

    def _rule(self, m_v, k_s, share):
        m_n = m_v + self.h * self.h * k_s / 4.0
        return m_n / (m_n + share)

    def test_nyquist_bound_and_centre_per_vertex(self):
        h = self.h
        for m_c, m_b, m_fl, n_c, _k, _c in LINER_CASES:
            m_v, share, k_s = m_c / n_c, m_fl / n_c, m_b / (h * h * n_c)
            omegas = np.linspace(1.0e-3, 0.9, 1800)
            rho = np.array([spectral_radius(liner_vertex_matrix(w, m_v, k_s, share, h)) for w in omegas])
            limit = omegas[rho < 1.0].max()
            # Stable range (0, 2 / (1 + share / m_N)), m_N = m_v + h^2 k / 4 (the alternating mode of the vertex)
            bound = 2.0 / (1.0 + share / (m_v + h * h * k_s / 4.0))
            self.assertAlmostEqual(limit, bound, delta=2.0 * (omegas[1] - omegas[0]))
            w = self._rule(m_v, k_s, share)
            self.assertAlmostEqual(w, 0.5 * bound)
            self.assertLess(spectral_radius(liner_vertex_matrix(w, m_v, k_s, share, h)), 1.0)
            # The one-step effective mass m_v + h^2 k (no Nyquist factor) is outside the stable range
            naive = (m_v + h * h * k_s) / (m_v + h * h * k_s + share)
            self.assertGreater(spectral_radius(liner_vertex_matrix(naive, m_v, k_s, share, h)), 1.0)
            # A free vertex: the rule is the node-local 1 / (1 + Z_c)
            self.assertAlmostEqual(self._rule(m_v, 0.0, share), 1.0 / (1.0 + m_fl / m_c))

    def test_common_mode_with_the_moving_support_stays_stable(self):
        h = self.h
        for m_c, m_b, m_fl, n_c, k_b, c_b in LINER_CASES:
            m_v, share, k_s = m_c / n_c, m_fl / n_c, m_b / (h * h * n_c)
            w = self._rule(m_v, k_s, share)
            k_c = m_b / (h * h)
            omegas = np.linspace(1.0e-3, 0.9, 900)
            rho = np.array([spectral_radius(lumped_liner_matrix(o, m_c, k_c, m_b, k_b, c_b, m_fl, h)) for o in omegas])
            limit = omegas[rho < 1.0].max()
            # Series of the contact springs (h^2 k_c = m_b) and the body's alternating-mode mass (m_b / 4): m_b / 5
            self.assertAlmostEqual(limit, 2.0 / (1.0 + m_fl / (m_c + m_b / 5.0)), delta=2.0 * (omegas[1] - omegas[0]))
            self.assertLess(w, limit)
            self.assertLess(spectral_radius(lumped_liner_matrix(w, m_c, k_c, m_b, k_b, c_b, m_fl, h)), 1.0)

    def test_load_transfer_and_settling(self):
        h = self.h
        windows = ((0.75, 1.0), (2.25, 2.5))
        errors = {}
        for m_c, m_b, m_fl, n_c, k_b, c_b in LINER_CASES:
            m_v, share, k_s = m_c / n_c, m_fl / n_c, m_b / (h * h * n_c)
            free = lumped_load_error(1.0 / (1.0 + m_fl / m_c), m_c, m_b, m_fl, k_b, c_b, h, 0.1, 1.2, windows)
            supported = lumped_load_error(self._rule(m_v, k_s, share), m_c, m_b, m_fl, k_b, c_b, h, 0.1, 1.2, windows)
            errors[m_c] = (free, supported)
            # Both settle to the analytic load by the end of the card
            self.assertLess(free[1], 1.0e-2)
            self.assertLess(supported[1], 1.0e-2)
        # The light liner under the heavy column (Z_c = 71): the free-vertex rule lags (time constant h / omega ~ 0.3 s);
        # the supported rule carries the load within the first second
        free, supported = errors[0.0084]
        self.assertGreater(free[0], 0.04)
        self.assertLess(supported[0], 0.01)
        # Neither rule reaches a 1-second load error of a few tenths on these set-ups (both under 0.06)
        for free, supported in errors.values():
            self.assertLess(max(free[0], supported[0]), 0.06)


# ---------------------------------------------------------------------------------------------------------------------
# Warp tests (CPU or CUDA device)


def _warp():
    try:
        import warp as wp  # noqa: PLC0415

        wp.config.quiet = True
        return wp
    except Exception:
        return None


def _device(wp):
    return "cuda:0" if wp.is_cuda_available() else "cpu"


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestDeformableSweepKernelWarp(unittest.TestCase):
    """The deformable branch of the Warp push-back kernel against its NumPy twin (flat liner, non-uniform velocities)."""

    def test_kernel_matches_twin(self):
        wp = _warp()
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        pf = importlib.import_module("newton._src.solvers.implicit_mpm.phase_fraction_idp")
        rc = importlib.import_module("newton._src.solvers.implicit_mpm.rasterized_collisions")
        import newton  # noqa: PLC0415

        device = _device(wp)
        dt, t = 1.0 / 240.0, 0.27
        omega = 2.0 * math.pi * 2.0

        def vel(p):
            return np.array([0.15 * math.sin(omega * t) + 0.5 * p[1], -0.05, 0.45 + 0.3 * math.cos(omega * t) - 2.0 * p[0]])

        sheet = flat_sheet(5, 0.2, 0.03, vel, THICKNESS)
        n_v = sheet.x.shape[0]
        n_f = 64
        ids = np.arange(n_f, n_f + n_v, dtype=np.int32)  # fluid particles first, then the liner vertices
        rng = np.random.default_rng(13)
        layer = RADIUS + THICKNESS
        x0 = np.column_stack([rng.uniform(-0.07, 0.07, n_f), rng.uniform(-0.07, 0.07, n_f),
                              0.03 + layer + rng.choice([0.0015, 0.003, 0.006], n_f)])
        v0 = np.column_stack([rng.normal(0.0, 0.3, n_f), rng.normal(0.0, 0.3, n_f), rng.choice([-2.5, -1.2, 0.0], n_f)])
        x1 = x0 + v0 * dt
        masses = np.full(n_f, 5.0e-4)
        ref_x, ref_v, ref_J, ref_rec = deformable_pushback(x0, x1, v0, masses, np.full(n_f, RADIUS), sheet, dt, QUERY)
        self.assertGreater(len(ref_rec), 10)

        n_p = n_f + n_v

        def f3(a):
            return wp.array(np.asarray(a, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)

        def ia(a):
            return wp.array(np.asarray(a, dtype=np.int32), dtype=int, device=device)

        def fa(a):
            return wp.array(np.asarray(a, dtype=np.float32), dtype=float, device=device)

        mesh = wp.Mesh(points=f3(sheet.x), indices=wp.array(sheet.tris.reshape(-1).astype(np.int32), dtype=wp.int32,
                                                              device=device), velocities=f3(sheet.v))
        col = rc.Collider()
        col.collider_mesh = wp.array([mesh.id], dtype=wp.uint64, device=device)
        col.collider_max_thickness = fa([THICKNESS])
        col.collider_body_index = ia([-1])
        col.collider_particle_offsets = ia([0, n_v])
        col.collider_particle_ids = ia(ids)
        col.collider_world = ia([-1])
        col.collider_face_offset = ia([0])
        col.world_collider_ids = ia([0])
        col.world_collider_offsets = ia([0, 1])
        col.face_material_index = ia(np.zeros(sheet.tris.shape[0]))
        col.collider_material_offset = ia([0])
        col.collider_material_count = ia([1])
        col.material_thickness = fa([THICKNESS])
        col.material_friction = fa([sheet.friction])
        col.material_adhesion = fa([0.0])
        col.material_projection_threshold = fa([0.0])
        col.body_com = wp.empty(0, dtype=wp.vec3, device=device)
        col.query_max_dist = QUERY
        col.collider_winding_number = ia([0])

        flags = np.full(n_p, int(newton.ParticleFlags.ACTIVE), dtype=np.int32)
        flags[n_f:] = 0  # liner vertices are inactive MPM particles
        pos = f3(np.concatenate([x1, sheet.x]))
        vel_p = f3(np.concatenate([v0, sheet.v]))
        grads = wp.zeros(n_p, dtype=wp.mat33, device=device)
        # v1.5 Track A: the sweep writes per-particle vertex records (fixed-order sums) and fixed-point overflow sums
        vkey = wp.full(3 * n_p, -1, dtype=int, device=device)
        vval = wp.zeros(3 * n_p, dtype=wp.vec3, device=device)
        voverflow = wp.zeros((n_p, 3), dtype=wp.int64, device=device)
        count = wp.zeros(1, dtype=int, device=device)
        empty_t = wp.empty(0, dtype=wp.transform, device=device)
        wp.launch(
            pf.swept_wall_pushback,
            dim=n_p,
            inputs=[f3(np.concatenate([x0, sheet.x])), ia(flags), fa(np.concatenate([masses, np.full(n_v, 1.0e-3)])),
                    fa(np.full(n_p, RADIUS)), None, None, col, empty_t, empty_t,
                    wp.empty(0, dtype=wp.spatial_vector, device=device), wp.empty(0, dtype=wp.vec3, device=device), None, dt,
                    # cell size: the liner is a deformable collider, always in the sub-grid regime
                    4.0 * RADIUS],
            outputs=[pos, vel_p, grads, None, None, vkey, vval, wp.zeros((0, 6), dtype=wp.int64, device=device),
                     voverflow, wp.zeros(1, dtype=int, device=device), count, wp.zeros(3, dtype=int, device=device),
                     None, None, None],
            device=device,
        )
        keys, vals = vkey.numpy(), vval.numpy().astype(np.float64)
        got_J = voverflow.numpy().astype(np.float64) / 2.0**32
        np.add.at(got_J, keys[keys >= 0], vals[keys >= 0])
        got_x, got_v = pos.numpy()[:n_f], vel_p.numpy()[:n_f]
        np.testing.assert_allclose(got_x, ref_x, atol=2.0e-6)
        np.testing.assert_allclose(got_v, ref_v, atol=2.0e-4)
        np.testing.assert_allclose(got_J[ids], ref_J, atol=2.0e-7)
        self.assertTrue(np.all(got_J[:n_f] == 0.0))
        self.assertEqual(int(count.numpy()[0]), len({r[0] for r in ref_rec}))
        momentum = (masses[:, None] * (got_v - v0)).sum(axis=0)
        np.testing.assert_allclose(momentum + got_J.sum(axis=0), 0.0, atol=1.0e-5 * np.abs(got_J).sum())


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestVertexHarvestWarp(unittest.TestCase):
    """MPMDomainAdapter.harvest_particle_forces on an interleaved B = 3 layout: grid scatter / H + J / H, exactly once."""

    def test_exactly_once(self):
        wp = _warp()
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        da = importlib.import_module("newton._src.solvers.coupled.domain_adapters")
        device = _device(wp)
        B, n_c, ppw = 3, 4, 10
        n_p = B * ppw
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        quad = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32)
        meshes = [wp.Mesh(points=wp.array(quad + np.float32(w), dtype=wp.vec3, device=device),
                          indices=wp.array(tris.reshape(-1), dtype=wp.int32, device=device)) for w in range(B)]
        ids = np.concatenate([w * ppw + np.arange(n_c) for w in range(B)]).astype(np.int32)
        inv_mass = np.ones(n_p, dtype=np.float32)
        inv_mass[1 * ppw + 2] = 0.0
        rng = np.random.default_rng(21)
        # one grid impulse per world at an interior point of face 0 (weights 0.2, 0.3, 0.5)
        bary = np.array([0.2, 0.3, 0.5])
        pts = np.array([bary @ (quad[tris[0]] + np.float32(w)) for w in range(B)], dtype=np.float32)
        imps = rng.normal(size=(B, 3)).astype(np.float32)
        wall = np.zeros((n_p, 3), dtype=np.float32)
        wall[ids] = rng.normal(size=(len(ids), 3))
        H = 1.0 / 240.0
        collider = types.SimpleNamespace(
            collider_mesh=wp.array([m.id for m in meshes], dtype=wp.uint64, device=device),
            collider_particle_offsets=wp.array(np.arange(B + 1) * n_c, dtype=int, device=device),
            collider_particle_ids=wp.array(ids, dtype=int, device=device),
            collider_max_thickness=wp.zeros(B, dtype=float, device=device),
            query_max_dist=0.01,
        )
        ranges = [(w, w * n_c, (w + 1) * n_c) for w in range(B)]

        class _Stub:
            _mpm_model = types.SimpleNamespace(collider=collider, deformable_collider_vertex_ranges=ranges)

            def collect_collider_impulses(self, state):
                del state
                return (wp.array(imps, dtype=wp.vec3, device=device), wp.array(pts, dtype=wp.vec3, device=device),
                        wp.array(np.arange(B), dtype=int, device=device))

            def collect_wall_impulses(self):
                return None, wp.array(wall, dtype=wp.vec3, device=device)

        model = types.SimpleNamespace(particle_inv_mass=wp.array(inv_mass, dtype=float, device=device),
                                      device=wp.get_device(device))
        n_out = int(ids.max()) + 1
        raw = wp.zeros(n_out, dtype=wp.vec3, device=device)
        da.MPMDomainAdapter(_Stub()).harvest_particle_forces(model, None, H, raw)
        got = raw.numpy()
        expect = np.zeros((n_out, 3))
        for w in range(B):
            for wk, k in zip(bary, tris[0]):
                dst = w * ppw + k
                if inv_mass[dst] > 0.0:
                    expect[dst] += wk * imps[w] / H
        expect += np.where(inv_mass[:n_out, None] > 0.0, wall[:n_out] / H, 0.0)
        np.testing.assert_allclose(got, expect, rtol=1.0e-5, atol=1.0e-3)
        fluid = [w * ppw + k for w in range(B) for k in range(n_c, ppw) if w * ppw + k < n_out]
        self.assertTrue(np.all(got[fluid] == 0.0))
        self.assertTrue(np.all(got[1 * ppw + 2] == 0.0))


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestSkipCopyWarp(unittest.TestCase):
    """Skipped slow steps carry the continuum in an interleaved B-world particle layout (Stage 3.4-lite port)."""

    def test_continuum_advances_once_per_window(self):
        wp = _warp()
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        from newton._src.solvers.coupled import MultiRateConfig, SolverCoupledN  # noqa: PLC0415

        device = _device(wp)
        n_c, n_f, B = 4, 6, 3
        ppw = n_c + n_f
        n_p = B * ppw
        h = 0.01
        v_fluid = np.array([0.0, 0.0, -1.0], dtype=np.float32)

        class _State(types.SimpleNamespace):
            def clear_forces(self):
                self.particle_f.zero_()

        class _Model:
            particle_count = n_p
            body_count = 0

            def __init__(self):
                self.device = wp.get_device(device)
                self.particle_inv_mass = wp.ones(n_p, dtype=float, device=device)
                self.particle_mass = wp.ones(n_p, dtype=float, device=device)

            def state(self):
                q = np.zeros((n_p, 3), dtype=np.float32)
                qd = np.zeros((n_p, 3), dtype=np.float32)
                for w in range(B):
                    qd[w * ppw + n_c : (w + 1) * ppw] = v_fluid
                return _State(particle_q=wp.array(q, dtype=wp.vec3, device=device),
                              particle_qd=wp.array(qd, dtype=wp.vec3, device=device),
                              particle_f=wp.zeros(n_p, dtype=wp.vec3, device=device), particle_count=n_p,
                              body_q=None, body_qd=None, body_f=None)

        @wp.kernel
        def advect(dt: float, q_in: wp.array(dtype=wp.vec3), qd_in: wp.array(dtype=wp.vec3),
                   q_out: wp.array(dtype=wp.vec3), qd_out: wp.array(dtype=wp.vec3), fluid_mask: wp.array(dtype=int)):
            i = wp.tid()
            if fluid_mask[i] != 0:
                q_out[i] = q_in[i] + dt * qd_in[i]
                qd_out[i] = qd_in[i]

        mask_np = np.zeros(n_p, dtype=np.int32)
        for w in range(B):
            mask_np[w * ppw + n_c : (w + 1) * ppw] = 1
        mask = wp.array(mask_np, dtype=int, device=device)

        class _StubMPM:
            domain_kind = "mpm"
            name = "stub_mpm"
            graph_mode = "dynamic"

            def enrich_state(self, state):
                del state

            def step_domain(self, s_in, s_out, control, contacts, dt):
                wp.launch(advect, dim=n_p, inputs=[dt, s_in.particle_q, s_in.particle_qd, s_out.particle_q,
                                                   s_out.particle_qd, mask], device=device)

        @wp.kernel
        def copy_cloth(n_c: int, ppw: int, q_in: wp.array(dtype=wp.vec3), q_out: wp.array(dtype=wp.vec3)):
            t = wp.tid()
            gi = (t // n_c) * ppw + t % n_c
            q_out[gi] = q_in[gi] + wp.vec3(0.0, 0.0, 1.0)

        class _StubCloth:
            domain_kind = "elastic"
            name = "stub_cloth"
            graph_mode = "dynamic"

            def enrich_state(self, state):
                del state

            def step_domain(self, s_in, s_out, control, contacts, dt):
                wp.launch(copy_cloth, dim=B * n_c, inputs=[n_c, ppw, s_in.particle_q, s_out.particle_q], device=device)

        ids = (np.arange(B)[:, None] * ppw + np.arange(n_c)[None, :]).reshape(-1).tolist()
        for s in (2, 3, 4):
            model = _Model()
            cfg = MultiRateConfig(initial_substeps=1, max_substeps=1, dynamic_multirate=False, mpm_stride=s,
                                  cloth_particle_count=n_c, fluid_particle_start=n_c, deformable_particle_ids=ids)
            solver = SolverCoupledN(model, slow_domains=[_StubMPM()], fast_domains=[_StubCloth()], config=cfg)
            s0, s1 = model.state(), model.state()
            n_calls = 6 * s
            for _ in range(n_calls):
                solver.step(s0, s1, None, None, h)
                s0, s1 = s1, s0
            q = s0.particle_q.numpy()
            for w in range(B):
                np.testing.assert_allclose(q[w * ppw + n_c : (w + 1) * ppw, 2], -1.0 * h * n_calls, rtol=1.0e-5)
                np.testing.assert_allclose(q[w * ppw : w * ppw + n_c, 2], float(n_calls), rtol=1.0e-6)


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestBatchedGridWarp(unittest.TestCase):
    """Coalesced deformable collider sync plan and x-shift voxel keys (CPU or CUDA); the x-shift build with the
    one-cell halo against the per-world and B = 1 allocations (CUDA)."""

    def setUp(self):
        self.wp = _warp()
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        self.mpm = importlib.import_module("newton._src.solvers.implicit_mpm.solver_implicit_mpm")
        self.device = _device(self.wp)

    def _fake_solver(self, meshes, ranges):
        return types.SimpleNamespace(
            _mpm_model=types.SimpleNamespace(
                deformable_collider_vertex_ranges=ranges,
                _collider_meshes={c: m for (c, _s, _e), m in zip(ranges, meshes)},
            )
        )

    def test_coalesced_sync_plan_requires_one_allocation(self):
        wp = self.wp
        B, n_v = 3, 4
        tri = wp.array(np.array([0, 1, 2, 0, 2, 3], dtype=np.int32), dtype=wp.int32, device=self.device)
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(B * n_v, 3)).astype(np.float32)
        ranges = [(2 + w, 7 + w * n_v, 7 + (w + 1) * n_v) for w in range(B)]
        pts_all = wp.array(pts, dtype=wp.vec3, device=self.device)
        vel_all = wp.zeros(B * n_v, dtype=wp.vec3, device=self.device)
        shared = [wp.Mesh(points=pts_all[w * n_v : (w + 1) * n_v], indices=tri, velocities=vel_all[w * n_v : (w + 1) * n_v])
                  for w in range(B)]
        plan = self.mpm.SolverImplicitMPM._deformable_collider_sync_plan(self._fake_solver(shared, ranges))
        self.assertIsNotNone(plan)
        points, velocities, lo, count, meshes = plan
        self.assertEqual((lo, count, len(meshes)), (7, B * n_v, B))
        np.testing.assert_array_equal(points.numpy(), pts)
        self.assertIsNotNone(velocities)
        separate = [wp.Mesh(points=wp.array(pts[w * n_v : (w + 1) * n_v], dtype=wp.vec3, device=self.device), indices=tri,
                            velocities=wp.zeros(n_v, dtype=wp.vec3, device=self.device)) for w in range(B)]
        self.assertIsNone(self.mpm.SolverImplicitMPM._deformable_collider_sync_plan(self._fake_solver(separate, ranges)))
        self.assertIsNone(
            self.mpm.SolverImplicitMPM._deformable_collider_sync_plan(self._fake_solver(shared[:1], ranges[:1]))
        )

    def test_voxel_keys_round_trip_per_world(self):
        wp = self.wp
        B, n_pw, dx, padding, domain = 4, 50, 0.016, 1, 0.5
        rng = np.random.default_rng(1)
        pos = rng.uniform(-0.3, 0.3, size=(B * n_pw, 3)).astype(np.float32)
        pos[3] = np.nan  # non-finite and out-of-domain points stay in their own world's index range
        pos[n_pw + 5] = (50.0, -50.0, 0.0)
        env = np.repeat(np.arange(B, dtype=np.int32), n_pw)
        half_extent = int(np.ceil(domain / dx)) + padding + 1
        stride = 2 * half_extent + 1
        keys = wp.empty(B * n_pw, dtype=wp.vec3i, device=self.device)
        wp.launch(self.mpm._shifted_environment_voxel_kernel, dim=B * n_pw,
                  inputs=[wp.array(pos, dtype=wp.vec3, device=self.device), wp.array(env, dtype=wp.int32, device=self.device),
                          1.0 / dx, half_extent - padding - 1, stride, keys], device=self.device)
        k = keys.numpy()
        self.assertTrue(np.all(np.abs(k[:, 0] - env * stride) + padding < half_extent))
        offsets = np.array([[i, j, m] for i in range(-padding, padding + 1) for j in range(-padding, padding + 1)
                            for m in range(-padding, padding + 1)])
        padded = (k[:, None, :] + offsets[None]).reshape(-1, 3).astype(np.int32)
        cell_ijk = wp.empty(padded.shape[0], dtype=wp.vec3i, device=self.device)
        cell_env = wp.empty(padded.shape[0], dtype=wp.int32, device=self.device)
        wp.launch(self.mpm._unshift_environment_voxel_kernel, dim=padded.shape[0],
                  inputs=[wp.array(padded, dtype=wp.vec3i, device=self.device), half_extent, stride, cell_ijk, cell_env],
                  device=self.device)
        np.testing.assert_array_equal(cell_env.numpy(), np.repeat(env, offsets.shape[0]))
        with np.errstate(invalid="ignore"):
            finite = np.all(np.isfinite(pos), axis=1) & np.all(np.abs(pos) < domain, axis=1)
        base = np.floor(pos[finite] / dx + 0.5).astype(np.int64)
        centre = offsets.shape[0] // 2
        np.testing.assert_array_equal(cell_ijk.numpy().reshape(B * n_pw, -1, 3)[finite, centre, :], base)

    @unittest.skipUnless(_warp() is not None and _warp().is_cuda_available(), "NanoVDB allocation needs CUDA")
    def test_xshift_halo_build_equals_per_world_and_single_world_grids(self):
        wp = self.wp
        from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import (  # noqa: PLC0415
            allocate_by_voxels,
            voxel_coordinates,
        )
        from newton._src.solvers.implicit_mpm.lazy_vdb_cache import LazyVDBCache  # noqa: PLC0415

        B, n_pw, dx = 3, 400, 0.016
        rng = np.random.default_rng(4)
        world_pts = [(rng.uniform(-0.12, 0.12, size=(n_pw, 3)) * np.array([1.0, 1.0, 0.1]) + 0.01 * w).astype(np.float32)
                     for w in range(B)]
        pos = wp.array(np.concatenate(world_pts), dtype=wp.vec3, device=self.device)
        fake = types.SimpleNamespace(_vdb_cache=LazyVDBCache(domain_max_coord=20.0),
                                     _particle_world_ranges=[(w * n_pw, (w + 1) * n_pw) for w in range(B)],
                                     _batched_voxel_env_cache=None)
        cell_ijk, cell_env = self.mpm.SolverImplicitMPM._batched_environment_voxels(fake, pos, dx, 1, 1)
        got = {(int(e), int(i), int(j), int(k)) for (i, j, k), e in zip(cell_ijk.numpy(), cell_env.numpy())}
        self.assertEqual(len(got), cell_ijk.shape[0])  # no duplicate cell
        for w in range(B):
            pw = wp.array(world_pts[w], dtype=wp.vec3, device=self.device)
            ref = {tuple(int(c) for c in v) for v in voxel_coordinates(pw, dx, padding_voxels=1).numpy()}
            single = allocate_by_voxels(pw, dx, padding_voxels=1)
            vox = wp.empty((single.get_voxel_count(),), dtype=wp.vec3i, device=self.device)
            single.get_voxels(vox)
            self.assertEqual({c[1:] for c in got if c[0] == w}, ref)
            self.assertEqual({tuple(int(c) for c in v) for v in vox.numpy()}, ref)


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestExactGridReuseWarp(unittest.TestCase):
    """Exact plain-sparse grid reuse: the previous volume is kept iff a rebuild from the current points activates the
    same voxel set (the rounding and padding rounds of allocate_by_voxels), so results equal rebuilding every step."""

    def test_reuse_decision_equals_voxel_set_equality(self):
        wp = _warp()
        device = _device(wp)
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import allocate_by_voxels  # noqa: PLC0415
        from newton._src.solvers.implicit_mpm.lazy_vdb_cache import LazyVDBCache  # noqa: PLC0415

        dx, pad = 0.016, 1
        rng = np.random.default_rng(7)
        base = (rng.uniform(-0.1, 0.1, size=(300, 3)) * np.array([1.0, 1.0, 0.3])).astype(np.float32)

        def voxel_set(pts):
            vol = allocate_by_voxels(wp.array(pts, dtype=wp.vec3, device=device), dx, padding_voxels=pad)
            vox = wp.empty((vol.get_voxel_count(),), dtype=wp.vec3i, device=device)
            vol.get_voxels(vox)
            return vol, {tuple(int(c) for c in v) for v in vox.numpy()}

        try:
            vol0, set0 = voxel_set(base)
        except Exception as exc:  # NanoVDB allocation unavailable on this device / build
            self.skipTest(f"allocate_by_voxels unavailable on {device}: {exc}")
        flags = wp.ones(base.shape[0], dtype=wp.int32, device=device)

        def decide(pts, eligible=True):
            cache = LazyVDBCache(exact=True)
            cache.record_volume(vol0, pad)
            return cache.try_reuse_grid(object(), wp.array(pts, dtype=wp.vec3, device=device), flags, eligible=eligible)

        decisions = []
        for trial in range(40):
            # Jitter of 0 to 1/2 cell: interior crossings keep the set, crossings at its boundary change it
            pts = base + rng.normal(scale=(trial % 5) * 0.25 * 0.5 * dx, size=base.shape).astype(np.float32)
            hit = decide(pts)
            self.assertEqual(hit, voxel_set(pts)[1] == set0)
            decisions.append(hit)
        self.assertIn(True, decisions)
        self.assertIn(False, decisions)
        # A point leaving the set's cells adds cells; a dropped point (stale cells) is detected too
        moved = base.copy()
        moved[0] += np.float32(10.0 * dx)
        self.assertFalse(decide(moved))
        fewer = base.copy()
        fewer[0] = base[1]  # point 0 joins point 1: cells only point 0 activated become stale
        self.assertEqual(decide(fewer), voxel_set(fewer)[1] == set0)
        bad = base.copy()
        bad[0] = np.nan
        self.assertFalse(decide(bad))
        self.assertFalse(decide(base, eligible=False))  # batched worlds rebuild every step
        self.assertTrue(decide(base))
        # The superset (lazy) reuse takes precedence over the exact mode
        self.assertFalse(LazyVDBCache(exact=True, enabled=True).exact)

    def test_active_point_grid_and_masked_reuse(self):
        wp = _warp()
        device = _device(wp)
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        from newton._src.solvers.implicit_mpm import solver_implicit_mpm as sim  # noqa: PLC0415
        from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import allocate_by_voxels  # noqa: PLC0415
        from newton._src.solvers.implicit_mpm.lazy_vdb_cache import LazyVDBCache  # noqa: PLC0415

        dx, pad, n = 0.016, 1, 200
        rng = np.random.default_rng(11)
        pts = rng.uniform(-0.05, 0.05, size=(2 * n, 3)).astype(np.float32)
        pts[n:] += np.float32(0.5)  # world 1 sits elsewhere
        active = np.ones(2 * n, dtype=np.int32)
        active[n // 2 : n] = 0  # half of world 0 inactive (e.g. kinematic liner vertices)
        active[n:] = 0  # world 1: no active point
        env = np.repeat(np.arange(2), n).astype(np.int32)
        flags = wp.array(active, dtype=wp.int32, device=device)
        positions = wp.array(pts, dtype=wp.vec3, device=device)
        mask = wp.empty(2 * n, dtype=wp.int32, device=device)
        counts = wp.zeros(2, dtype=wp.int32, device=device)
        envs = wp.array(env, dtype=int, device=device)
        wp.launch(sim._active_grid_point_mask_kernel, dim=2 * n, inputs=[positions, flags, 1, envs],
                  outputs=[mask, counts], device=device)
        wp.launch(sim._all_points_where_world_empty_kernel, dim=2 * n, inputs=[envs, counts], outputs=[mask],
                  device=device)
        np.testing.assert_array_equal(counts.numpy(), [n // 2, 0])
        expect = active.copy()
        expect[n:] = 1  # a world without an active point keeps all its points
        np.testing.assert_array_equal(mask.numpy(), expect)
        # World 0's masked grid: the cells of its active points only
        m0 = wp.array(expect[:n], dtype=wp.int32, device=device)
        p0 = wp.array(pts[:n], dtype=wp.vec3, device=device)
        try:
            vol = allocate_by_voxels(p0, dx, padding_voxels=pad, active_point_mask=m0)
            ref = allocate_by_voxels(wp.array(pts[: n // 2], dtype=wp.vec3, device=device), dx, padding_voxels=pad)
        except Exception as exc:  # NanoVDB allocation unavailable on this device / build
            self.skipTest(f"allocate_by_voxels unavailable on {device}: {exc}")

        def cells(v):
            out = wp.empty((v.get_voxel_count(),), dtype=wp.vec3i, device=device)
            v.get_voxels(out)
            return {tuple(int(c) for c in x) for x in out.numpy()}

        self.assertEqual(cells(vol), cells(ref))
        # Masked exact reuse: inactive points may move anywhere, an active point leaving its cells forces a rebuild
        cache = LazyVDBCache(exact=True)
        cache.record_volume(vol, pad)
        moved = pts[:n].copy()
        moved[n // 2 :] += np.float32(3.0)
        def reuse(pts_np):
            return cache.try_reuse_grid(object(), wp.array(pts_np, dtype=wp.vec3, device=device), m0, eligible=True,
                                        point_mask=m0)

        self.assertTrue(reuse(moved))
        moved[0] += np.float32(10.0 * dx)
        self.assertFalse(reuse(moved))


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestSupportRelaxationWarp(unittest.TestCase):
    """Support-contact stiffness per vertex (VBD body-particle law, packed -> interleaved ids) and the per-vertex
    relaxation of the kinematic liner."""

    def test_support_stiffness_and_relaxation(self):
        wp = _warp()
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        ck = importlib.import_module("newton._src.solvers.coupled.coupled_n_kernels")
        device = _device(wp)
        n_c, ppw, B = 3, 10, 2
        radius, margin = 0.001, 0.0005
        # shape 0: static plane z = 0 (body -1); shape 1: on body 0 whose frame sits at z = 0.1
        shape_body = wp.array([-1, 0], dtype=int, device=device)
        shape_margin = wp.array([0.0, margin], dtype=float, device=device)
        shape_ke = wp.array([300.0, 500.0], dtype=float, device=device)
        soft_ke = 100.0
        body_q = wp.array([wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())], dtype=wp.transform, device=device)
        q = np.zeros((B * n_c, 3), dtype=np.float32)
        q[0] = (0.0, 0.0, 0.5 * radius)  # world 0, vertex 0: penetrates the plane
        q[1] = (0.0, 0.0, 2.0 * radius)  # world 0, vertex 1: listed, not penetrating
        q[3] = (0.0, 0.0, 0.1 + margin)  # world 1, vertex 0: penetrates body 0 (two records)
        q[4] = (0.01, 0.0, 0.1 + margin)  # world 1, vertex 1
        q[5] = (0.0, 0.01, 0.1 + margin)  # world 1, vertex 2
        contacts = [  # (corners, shape, body_pos, normal)
            ((0, -1, -1), 0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ((1, -1, -1), 0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ((3, -1, -1), 1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ((3, -1, -1), 1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            # active edge and face records: they leave the alternating modes free, so they add no support stiffness
            ((3, 4, -1), 1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ((3, 4, 5), 1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ((-1, -1, -1), 0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # empty slot
        ]
        n_rec = len(contacts)
        out = wp.zeros(B * ppw, dtype=float, device=device)
        wp.launch(
            ck.accumulate_support_stiffness_kernel,
            dim=n_rec + 3,  # capacity beyond the count is ignored
            inputs=[
                wp.array([n_rec], dtype=int, device=device),
                wp.array([c[0] for c in contacts] + [(0, -1, -1)] * 3, dtype=wp.vec3i, device=device),
                wp.array([c[1] for c in contacts] + [0, 0, 0], dtype=int, device=device),
                wp.array([c[2] for c in contacts] + [(0.0, 0.0, 0.0)] * 3, dtype=wp.vec3, device=device),
                wp.array([c[3] for c in contacts] + [(0.0, 0.0, 1.0)] * 3, dtype=wp.vec3, device=device),
                shape_body, shape_margin, shape_ke, soft_ke,
                wp.full(B * n_c, radius, dtype=float, device=device),
                wp.array(q, dtype=wp.vec3, device=device), body_q, n_c, ppw,
            ],
            outputs=[out],
            device=device,
        )
        support = out.numpy()
        expect = np.zeros(B * ppw)
        expect[0] = 0.5 * (soft_ke + 300.0)
        expect[ppw + 0] = 2.0 * 0.5 * (soft_ke + 500.0)
        np.testing.assert_allclose(support, expect, rtol=1.0e-6)
        # Per-vertex relaxation: free vertices 1 / (1 + share / m), supported ones (m + h^2 k / 4) / (... + share)
        ids = np.array([w * ppw + k for w in range(B) for k in range(n_c)], dtype=np.int32)
        m_v, share, h = 2.0e-4, 2.0e-3, 1.0 / 240.0
        raw = np.zeros((B * ppw, 3), dtype=np.float32)
        raw[ids] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        eff = wp.zeros(B * ppw, dtype=wp.vec3, device=device)
        mass = np.full(B * ppw, m_v, dtype=np.float32)
        wp.launch(
            ck.relax_and_apply_particle_force_kernel,
            dim=len(ids),
            inputs=[wp.array(ids, dtype=int, device=device), 0.5, share, h * h, 0.0,
                    wp.array(mass, dtype=float, device=device), wp.array(1.0 / mass, dtype=float, device=device), out,
                    wp.array(raw, dtype=wp.vec3, device=device)],
            outputs=[eff],
            device=device,
        )
        got = -eff.numpy()[ids, 2]
        m_n = m_v + h * h * support[ids] / 4.0
        np.testing.assert_allclose(got, m_n / (m_n + share), rtol=1.0e-5)
        self.assertAlmostEqual(float(got[2]), 1.0 / (1.0 + share / m_v), places=6)
        # Scalar omega without a share
        eff.zero_()
        wp.launch(
            ck.relax_and_apply_particle_force_kernel,
            dim=len(ids),
            inputs=[wp.array(ids, dtype=int, device=device), 0.5, 0.0, h * h, 0.0,
                    wp.array(mass, dtype=float, device=device), wp.array(1.0 / mass, dtype=float, device=device), out,
                    wp.array(raw, dtype=wp.vec3, device=device)],
            outputs=[eff],
            device=device,
        )
        np.testing.assert_allclose(-eff.numpy()[ids, 2], 0.5, rtol=1.0e-6)


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestSuspendedPlaneModelWarp(unittest.TestCase):
    """The suspended-container plane rule on a finalized (batched cloth-only) model, from the full scene metadata."""

    def test_model_planes_follow_the_full_scene(self):
        wp = _warp()
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        import newton  # noqa: PLC0415

        cb = importlib.import_module("newton._src.runtime.builders.coupled_builder")
        rt, _m = _load_runtime()
        md = _hung_basin(rt, m_basin=0.4, m_fluid=0.5, cloth_size=(0.3, 0.3), k=120.0, inner=(0.24, 0.24, 0.08), z0=0.0273)

        def model():
            b = newton.ModelBuilder()
            b.add_ground_plane()
            body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0273), wp.quat_identity()))
            b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.004)
            return b.finalize(device=_device(wp))

        cp = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        m = model()
        plane = int(np.nonzero(m.shape_type.numpy() == int(newton.GeoType.PLANE))[0][0])
        self.assertNotEqual(int(m.shape_flags.numpy()[plane]) & cp, 0)
        # The cloth-only projection keeps the plane, the full scene clears it (once)
        self.assertEqual(cb.filter_suspended_container_planes_model(m, dataclasses.replace(md, fluids=[])), 0)
        self.assertEqual(cb.filter_suspended_container_planes_model(m, md), 1)
        flags = m.shape_flags.numpy()
        self.assertEqual(int(flags[plane]) & cp, 0)
        self.assertNotEqual(int(flags[1 - plane]) & cp, 0)  # the body shape keeps particle collision
        self.assertEqual(cb.filter_suspended_container_planes_model(m, md), 0)


@unittest.skipUnless(_warp() is not None, "Warp not installed")
class TestCapacityTwoStageWarp(unittest.TestCase):
    """The two-stage capacity (certified terms first, rays and unallocated masks only below alpha_f) gives the exact
    over-density r of the full evaluation (fixed grid, thin walls, CPU or CUDA)."""

    def test_two_stage_capacity_keeps_the_residual(self):
        wp = _warp()
        sys.path.insert(0, str(SRC_ROOT.parents[1]))
        import newton  # noqa: PLC0415
        from newton.solvers import SolverImplicitMPM  # noqa: PLC0415

        device = _device(wp)
        spacing, h, wall = 0.01, 0.02, 0.004
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        hx, hy, height = 0.08, 0.06, 0.12
        for (x, y, z), (ex, ey, ez) in (
            ((0.0, 0.0, -0.5 * wall), (hx + wall, hy + wall, 0.5 * wall)),
            ((-(hx + 0.5 * wall), 0.0, 0.5 * height), (0.5 * wall, hy, 0.5 * height)),
            ((hx + 0.5 * wall, 0.0, 0.5 * height), (0.5 * wall, hy, 0.5 * height)),
            ((0.0, -(hy + 0.5 * wall), 0.5 * height), (hx + wall, 0.5 * wall, 0.5 * height)),
            ((0.0, hy + 0.5 * wall, 0.5 * height), (hx + wall, 0.5 * wall, 0.5 * height)),
            ((0.0, 0.0, 0.04), (0.5 * wall, hy, 0.04)),  # thin baffle splitting the tank
        ):
            builder.add_shape_box(-1, xform=wp.transform(wp.vec3(x, y, z), wp.quat_identity()), hx=ex, hy=ey, hz=ez)
        builder.add_particle_grid(
            pos=wp.vec3(-hx + 0.5 * spacing, -hy + 0.5 * spacing, 0.5 * spacing), rot=wp.quat_identity(),
            vel=wp.vec3(0.0), dim_x=7, dim_y=12, dim_z=6, cell_x=spacing, cell_y=spacing, cell_z=spacing,
            mass=1000.0 * spacing**3, jitter=0.0, radius_mean=0.5 * spacing,
        )
        builder.add_particle_grid(
            pos=wp.vec3(0.01 + 0.5 * spacing, -hy + 0.5 * spacing, 0.5 * spacing), rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, -0.5), dim_x=6, dim_y=12, dim_z=9, cell_x=spacing, cell_y=spacing, cell_z=spacing,
            mass=1000.0 * spacing**3, jitter=0.0, radius_mean=0.5 * spacing,
        )
        model = builder.finalize(device=device)
        model.mpm.friction.fill_(0.0)
        model.mpm.tensile_yield_ratio.fill_(1.0)
        model.mpm.viscosity.fill_(0.0)
        cfg = SolverImplicitMPM.Config()
        cfg.voxel_size = h
        cfg.max_iterations = 50
        cfg.tolerance = 1.0e-3
        cfg.grid_type = "fixed"
        cfg.grid_padding = 2
        cfg.max_active_cell_count = model.particle_count
        cfg.collider_winding_number = True
        cfg.particle_wall_pushback = True
        cfg.thin_wall_transfer_mask = True
        cfg.density_projection = "idp"
        solver = SolverImplicitMPM(model, cfg)
        s0, s1 = model.state(), model.state()
        s0.mpm.particle_Jp.fill_(1.0)
        for _ in range(3):
            solver.step(s0, s1, None, None, 1.0 / 240.0)
            s0, s1 = s1, s0
        idp = solver._idp
        scratch = solver._scratchpad
        idp._phase_fractions(s1, s0.particle_q, scratch)
        n = idp._cell_count
        alpha = idp.alpha_fluid.numpy().copy()
        two = idp.capacity.numpy().copy()
        # Reference: every term (stage 1 never skips when its alpha reads +inf in the fluid cells)
        grid = scratch.grid
        kernels = idp._grid_kernels(grid)
        collider = solver._mpm_model.collider
        old = collider.query_max_dist
        collider.query_max_dist = max(old, h)
        reference = wp.zeros_like(idp.capacity)
        no_skip = wp.array(np.where(alpha > 0.0, np.inf, 0.0).astype(np.float32), dtype=float, device=device)
        try:
            # Both passes in every fluid cell (its alpha reads +inf, so the second pass never skips)
            tile = idp._capacity_tile
            wp.launch(
                kernels["capacity"],
                dim=(n, tile),
                inputs=[grid.cell_arg_value(device), no_skip, idp.alpha_raw, idp.fluid_moment, idp.masks,
                        idp.center_sdf, collider, idp._end_frames(s1), None, None, solver._separate_worlds, h,
                        idp.capacity_shift],
                outputs=[reference],
                block_dim=tile,
                device=device,
            )
        finally:
            collider.query_max_dist = old
        full = reference.numpy()
        fluid = alpha[:n] > 0.0
        r_two = np.maximum(alpha[:n] - two[:n], 0.0)
        r_full = np.maximum(alpha[:n] - full[:n], 0.0)
        np.testing.assert_allclose(r_two, r_full, atol=1.0e-6)
        self.assertTrue(np.all(two[:n][fluid] <= full[:n][fluid] + 1.0e-6))
        self.assertGreater(int(np.count_nonzero(r_full > 1.0e-6)), 0)  # over-dense cells exist (the falling block)
        self.assertGreater(int(np.count_nonzero(two[:n][fluid] < full[:n][fluid] - 1.0e-6)), 0)  # terms were skipped


if __name__ == "__main__":
    unittest.main()
