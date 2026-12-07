# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Stage 3.2 (OGC generalization): pure-NumPy twins of the device algorithms.

Covers the OGC capability / rigid-block extraction, load-rotation and Newton-template selection,
generalized-alpha amplification, the total-Lagrangian SRI-Hex8 element, obstacle SDF / barrier / friction
twins, the monolithic Schur elimination (incl. the 1-DOF legacy carrier), boundary-vertex extraction, the
inversion guard, derived contact / damping parameters, registry retirements and the graph-safety of the
solver's device path. Runnable as a script without Warp.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1] / "_src"
EO_DIR = SRC_ROOT / "solvers" / "elastic_ogc"
PKG = "_s32_root"


def _stub(name: str, path: Path) -> None:
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod


def _load():
    _stub(PKG, SRC_ROOT)
    _stub(f"{PKG}.solvers", SRC_ROOT / "solvers")
    _stub(f"{PKG}.solvers.coupled", SRC_ROOT / "solvers" / "coupled")
    _stub(f"{PKG}.solvers.elastic_ogc", EO_DIR)
    out = {name: importlib.import_module(f"{PKG}.solvers.elastic_ogc.{name}")
           for name in ("ogc_physics", "hex8_sri", "ogc_contact", "rigid_block", "solver_elastic_ogc")}
    out["rt"] = importlib.import_module(f"{PKG}.runtime")
    for name in ("legacy_calibration", "routing", "elastic_builder"):
        out[name] = importlib.import_module(f"{PKG}.runtime.builders.{name}")
    return out


M = _load()
OP = M["ogc_physics"]
H8 = M["hex8_sri"]
OC = M["ogc_contact"]
RB = M["rigid_block"]
RT = M["rt"]
LC = M["legacy_calibration"]
ROUTING = M["routing"]
EB = M["elastic_builder"]


# ---------------------------------------------------------------------------
# Neutral metadata helpers
# ---------------------------------------------------------------------------


def _prim(kind, pos, dims, *, static, body=-1, mass=1.0, quat=(1.0, 0.0, 0.0, 0.0), kin=False, vel=(0.0, 0.0, 0.0), mu=0.5):
    return RT.PrimitiveMeta(kind=kind, body_index=body, pos=tuple(pos), quat_wxyz=tuple(quat), dims=dict(dims),
                            is_static=static, is_kinematic=kin, mu=mu, restitution=0.0,
                            mass_kg=None if static else mass, vel=tuple(vel))


def _solid(size=(0.06, 0.05, 0.04), pos=(0.0, 0.0, 0.5), geometry="box", **params):
    p = {"size_m": list(size)} if geometry == "box" else {"radius_m": size[0]}
    p.update(params)
    return RT.DeformableEntityMeta(kind="volumetric", particle_range=(0, 0), tris=None, tets=None, hexes=None, pinned=None,
                                   youngs_modulus_pa=1.2e5, poissons_ratio=0.3, density_kg_m3=1000.0, damping_ratio=0.12,
                                   thickness_m=0.0, mu=0.6, self_collision=False, params=p, geometry=geometry, pos=pos)


def _cloth(pos=(0.0, 0.0, 0.6), t=0.001, self_collision=True):
    return RT.DeformableEntityMeta(kind="cloth", particle_range=(0, 0), tris=None, tets=None, hexes=None, pinned=None,
                                   youngs_modulus_pa=2.0e5, poissons_ratio=0.3, density_kg_m3=400.0, damping_ratio=0.1,
                                   thickness_m=t, mu=0.2, self_collision=self_collision, params={"size_m": [0.22, 0.16]},
                                   geometry="sheet", pos=pos)


def _joint(kind, child_prim, child_body, *, parent_prim=-1, parent_body=-1, axis=(0.0, 0.0, 1.0), anchor=(0.0, 0.0, 0.0),
           k=100.0, c=1.0, limits=None, rest=None, loop=False):
    return RT.JointMeta(kind=kind, joint_index=-1, parent_body=parent_body, child_body=child_body, axis=tuple(axis),
                        limits=limits, stiffness=k, damping=c, restitution=0.0, parent_primitive=parent_prim,
                        child_primitive=child_prim, anchor=tuple(anchor), rest_pos=rest, is_loop_closure=loop)


def _chain_md(tilt_deg=25.0):
    th = math.radians(tilt_deg)
    ax = (math.sin(th), 0.0, math.cos(th))
    carrier = _prim("box", (0.0, 0.0, 0.25), {"half_extents_m": [0.03, 0.03, 0.015]}, static=False, body=0, mass=0.12)
    pan = _prim("box", (0.0, 0.0, 0.30), {"half_extents_m": [0.09, 0.07, 0.008]}, static=False, body=1, mass=0.15)
    joints = [
        _joint("spring_1d", 0, 0, axis=ax, anchor=(0.0, 0.0, 0.25), k=160.0, c=8.0, rest=(0.0, 0.0, 0.25)),
        _joint("revolute", 1, 1, parent_prim=0, parent_body=0, axis=(0.0, 1.0, 0.0), anchor=(0.0, 0.0, 0.28), k=0.6, c=0.03),
    ]
    return RT.ModelMetadata(primitives=[carrier, pan], deformables=[_solid(pos=(0.04, 0.0, 0.33))], joints=joints)


def _pan_md():
    pan = _prim("box", (0.0, 0.0, 0.2), {"half_extents_m": [0.1, 0.1, 0.01]}, static=False, body=0, mass=0.5)
    return RT.ModelMetadata(primitives=[pan], deformables=[_solid(pos=(0.0, 0.0, 0.3))],
                            joints=[_joint("spring_1d", 0, 0, rest=(0.0, 0.0, 0.2))])


def _incline(deg, *, mu=0.5):
    th = math.radians(deg)
    return _prim("plane", (0.0, 0.0, 0.0), {"normal": [math.sin(th), 0.0, math.cos(th)]}, static=True, mu=mu)


# ---------------------------------------------------------------------------
# F6: routing capability and rigid-block extraction
# ---------------------------------------------------------------------------


class TestOGCCapability(unittest.TestCase):
    def test_chain_spring_pan_and_free_body_dofs(self):
        self.assertEqual(ROUTING.ogc_capability(_chain_md()), (True, 2))
        self.assertEqual(ROUTING.ogc_capability(_pan_md()), (True, 1))
        striker = _prim("box", (0.0, -0.3, 0.55), {"half_extents_m": [0.03, 0.025, 0.025]}, static=False, body=0,
                        mass=0.2, vel=(0.0, 1.6, 0.0))
        free_md = RT.ModelMetadata(primitives=[striker], deformables=[_solid(pos=(0.0, 0.0, 0.55))])
        self.assertEqual(ROUTING.ogc_capability(free_md, allow_free_bodies=True), (True, 6))
        self.assertEqual(ROUTING.ogc_capability(free_md, allow_free_bodies=False), (False, 0))
        self.assertEqual(ROUTING.ogc_capability(free_md), (ROUTING.FREE_BODY_COUPLING, 6 if ROUTING.FREE_BODY_COUPLING else 0))

    def test_rejections(self):
        md = _chain_md()
        limited = dataclasses.replace(md, joints=[md.joints[0], dataclasses.replace(md.joints[1], limits=(-0.5, 0.5))])
        self.assertEqual(ROUTING.ogc_capability(limited), (False, 0))
        looped = dataclasses.replace(md, joints=[md.joints[0], dataclasses.replace(md.joints[1], is_loop_closure=True)])
        self.assertEqual(ROUTING.ogc_capability(looped), (False, 0))
        a = _prim("box", (0.0, 0.0, 0.5), {"half_extents_m": [0.02] * 3}, static=False, body=0)
        b = _prim("box", (0.3, 0.0, 0.5), {"half_extents_m": [0.02] * 3}, static=False, body=1)
        two_free = RT.ModelMetadata(primitives=[a, b], deformables=[_solid()])
        self.assertEqual(ROUTING.ogc_capability(two_free, allow_free_bodies=True), (False, 0))
        cyl = _prim("cylinder", (0.0, 0.0, 0.1), {"radius_m": 0.05, "height_m": 0.2}, static=True)
        self.assertEqual(ROUTING.ogc_capability(RT.ModelMetadata(primitives=[cyl], deformables=[_cloth()])), (False, 0))
        att = _solid(has_rigid_attachments=True)
        self.assertEqual(ROUTING.ogc_capability(RT.ModelMetadata(deformables=[att])), (False, 0))
        self.assertEqual(ROUTING.ogc_capability(dataclasses.replace(_pan_md(), num_worlds=2)), (False, 0))
        actuated = dataclasses.replace(_pan_md(), num_actuators=1)
        self.assertEqual(ROUTING.ogc_capability(actuated), (False, 0))

    def test_backends_and_descriptor(self):
        md = _chain_md()
        planned = RT.plan_scene(md)
        self.assertEqual(planned.backend, "coupled_rigid_elastic")
        self.assertEqual(planned.plan.coupling.tier, "tier_c_local_schur")
        self.assertEqual(planned.descriptor.rigid_block_dofs, 2)
        self.assertEqual(planned.descriptor.interface_dofs, 2)
        self.assertFalse(planned.descriptor.has_nonsmooth_contact_or_plasticity)
        # Cloth stack on an inclined plane with a box wedge -> elastic_ogc
        wedge = _prim("box", (0.4, 0.0, 0.1), {"half_extents_m": [0.02, 0.1, 0.025]}, static=True)
        g08 = RT.ModelMetadata(primitives=[_incline(30.0), wedge], deformables=[_cloth(), _cloth(pos=(0.0, 0.0, 0.603))])
        self.assertEqual(RT.plan_scene(g08).backend, "elastic_ogc")
        # Volumetric solid above a static (tilted) plane -> elastic_ogc (no longer VBD)
        ball = _solid(size=(0.045,), geometry="sphere", pos=(0.0, 0.0, 0.4))
        self.assertEqual(RT.plan_scene(RT.ModelMetadata(primitives=[_incline(20.0)], deformables=[ball])).backend, "elastic_ogc")
        # Clamped beam with declared loads -> elastic_ogc, order-one load rotation
        beam = _solid(size=(0.3, 0.04, 0.025), has_pinned_vertices=True, has_applied_load=True)
        d = RT.plan_scene(RT.ModelMetadata(deformables=[beam], gravity=(0.0, 0.0, 0.0))).descriptor
        self.assertEqual(d.load_rotation_rad, 1.0)
        self.assertGreater(d.step_rotation_rad, 0.0)

    def test_free_body_and_moving_obstacle_recipes(self):
        striker = _prim("box", (0.0, -0.3, 0.55), {"half_extents_m": [0.03, 0.025, 0.025]}, static=False, body=0,
                        mass=0.2, vel=(0.0, 1.6, 0.0))
        md = RT.ModelMetadata(primitives=[_incline(20.0), striker], deformables=[_solid(pos=(0.0, 0.0, 0.55))])
        rec = EB.rigid_block_recipe(md, RT.UserPreference())
        spec = RB.build_rigid_block_spec(rec["bodies"])
        self.assertEqual((spec.n_q, rec["n_q"]), (6, 6))
        self.assertTrue(spec.has_free_roots)
        self.assertEqual(rec["obstacles"][0]["dims"], (0.03, 0.025, 0.025))
        # moving bodies widen the solid barrier so they may advance a full step per Newton iteration
        cc = EB.ogc_contact_recipe(md, RT.UserPreference())
        h = RT.UserPreference().substep_dt_s
        self.assertGreaterEqual(cc["per_deformable"][0]["d_hat"], 1.6 * h / OP.contact_gamma(1.0e-3, two_sided=False) - 1e-12)
        jaw = _prim("box", (0.1, 0.0, 0.2), {"half_extents_m": [0.01, 0.05, 0.05]}, static=False, body=1, kin=True)
        mv = EB.moving_obstacle_specs(RT.ModelMetadata(primitives=[jaw], deformables=[_cloth()]))
        self.assertEqual((mv["kind"], mv["body"], mv["dims"]), ([1], [1], [(0.01, 0.05, 0.05)]))
        self.assertTrue(ROUTING.is_moving_obstacle(md, jaw))
        # geometry authored static but moved kinematically follows its body (not a world-fixed obstacle)
        platen = _prim("box", (0.0, 0.0, 0.112), {"half_extents_m": [0.12, 0.12, 0.01]}, static=True, body=1, kin=True)
        ground = _prim("plane", (0.0, 0.0, 0.0), {"normal": [0.0, 0.0, 1.0]}, static=True)
        md_k = RT.ModelMetadata(primitives=[ground, platen], deformables=[_solid(pos=(0.0, 0.0, 0.05))])
        mv_k = EB.moving_obstacle_specs(md_k)
        self.assertEqual((mv_k["kind"], mv_k["body"]), ([1], [1]))
        self.assertEqual([p.kind for p in EB.ogc_contact_recipe(md_k, RT.UserPreference())["statics"]], ["plane"])
        self.assertEqual(ROUTING.ogc_capability(md_k), (False, 0))  # volumetric solid under a prescribed crush
        md_kc = RT.ModelMetadata(primitives=[ground, platen], deformables=[_cloth(pos=(0.0, 0.0, 0.01))])
        self.assertEqual(ROUTING.ogc_capability(md_kc), (True, 0))
        # a ball rolling 2 mm above a ramp approaches it by free fall, not with its rolling speed
        ramp = _prim("box", (0.0, 0.0, 0.1), {"half_extents_m": [0.2, 0.1, 0.01]}, static=True)
        ball = _prim("sphere", (0.0, 0.0, 0.137), {"radius_m": 0.025}, static=False, body=0, mass=0.5, vel=(0.85, 0.0, 0.0))
        md_b = RT.ModelMetadata(primitives=[ramp, ball], deformables=[_solid(pos=(0.5, 0.0, 0.2))])
        rec_b = EB.rigid_block_recipe(md_b, RT.UserPreference())
        v_app = EB.rigid_approach_speed(md_b, ball, rec_b["bodies"][0])
        self.assertAlmostEqual(v_app, math.sqrt(2.0 * 9.81 * 0.002), places=6)
        md_free = RT.ModelMetadata(primitives=[ball], deformables=[_solid(pos=(0.5, 0.0, 0.2))])
        self.assertAlmostEqual(EB.rigid_approach_speed(md_free, ball, rec_b["bodies"][0]), 0.85)

    def test_layout_and_spec_extraction(self):
        md = _chain_md()
        layout = ROUTING.rigid_block_layout(md)
        self.assertEqual([r["joint"] for r in layout], ["spring_1d", "revolute"])
        rec = EB.rigid_block_recipe(md, RT.UserPreference())
        spec = RB.build_rigid_block_spec(rec["bodies"])
        self.assertEqual(spec.n_q, 2)
        self.assertEqual(spec.affects.tolist(), [[1, 0], [1, 1]])
        self.assertEqual(spec.dof_type.tolist(), [0, 1])
        self.assertEqual(len(rec["obstacles"]), 2)
        free = RB.build_rigid_block_spec([RB.RigidBlockBody(body_index=0, parent=-1, joint="free", mass=1.0)])
        self.assertEqual((free.n_q, free.dof_type.tolist(), free.dof_free.tolist()), (6, [0, 0, 0, 1, 1, 1], [1] * 6))
        with self.assertRaises(ValueError):
            RB.build_rigid_block_spec([RB.RigidBlockBody(body_index=0, parent=0, joint="revolute")])


# ---------------------------------------------------------------------------
# F1: load rotation and Newton templates
# ---------------------------------------------------------------------------


class TestNewtonTemplates(unittest.TestCase):
    def test_load_rotation_formulas(self):
        self.assertAlmostEqual(OP.load_rotation_clamped_free(2.0, 3.0, 0.5, 7.0), 2.0 * 0.25 / 14.0 + 3.0 * 0.125 / 42.0)
        self.assertAlmostEqual(OP.load_rotation_simply_supported(2.0, 3.0, 0.5, 7.0), 2.0 * 0.25 / 112.0 + 3.0 * 0.125 / 168.0)
        self.assertAlmostEqual(OP.load_rotation_torsion(1.0, 2.0, 0.5, 4.0), 0.25 / 8.0 + 1.0 / 4.0)
        self.assertAlmostEqual(OP.load_rotation_membrane(8.0, 1.0, 1.0, 1.0), 2.0)
        self.assertAlmostEqual(OP.load_rotation_impact(2.0, 100.0), 0.02)
        self.assertAlmostEqual(OP.load_rotation_prescribed(0.01, 0.1), 0.1)
        self.assertAlmostEqual(OP.step_rotation(0.5, 10.0, 0.01, 2.0), 0.05 + 0.02)
        self.assertAlmostEqual(OP.step_rotation(0.5, 1000.0, 0.01), 0.5)

    def test_iteration_bounds_and_selection(self):
        tol = 1.0e-3
        self.assertEqual(OP.newton_iteration_bound(0.01, tol), 1)
        d = 0.2  # Delta^2 = 0.04: 0.04^2 > tol, 0.04^4 < tol -> 3 iterations
        self.assertEqual(OP.newton_iteration_bound(d, tol), 1 + math.ceil(math.log2(math.log(tol) / math.log(d * d))))
        self.assertEqual(OP.newton_iteration_bound(d, tol), 3)
        self.assertEqual(OP.newton_iteration_bound(1.5, tol), -1)
        self.assertEqual(OP.contact_iteration_bound(tol, OP.contact_gamma(tol, two_sided=True)), 6)
        self.assertEqual(OP.contact_iteration_bound(tol, OP.contact_gamma(tol, two_sided=False)), 1)
        T = LC.OGC_NEWTON_TEMPLATES
        self.assertEqual([OP.select_newton_template(k, T) for k in (-1, 1, 2, 3, 5, 6, 9)], [6, 2, 2, 4, 6, 6, 6])
        self.assertEqual([OP.pow2_ceil(n) for n in (0, 1, 3, 17, 64)], [1, 1, 4, 32, 64])


# ---------------------------------------------------------------------------
# F4: generalized-alpha in incremental-potential form
# ---------------------------------------------------------------------------


def _principal(A):
    ev = np.linalg.eigvals(A)
    ev = ev[np.argsort(-np.abs(np.imag(ev)))]
    return ev[:2]


class TestGeneralizedAlpha(unittest.TestCase):
    h = 1.0 / 240.0

    def test_rho_inf_one_matches_newmark(self):
        for omega_h in (0.1, 1.1, 5.0):
            w = omega_h / self.h
            A_ga = OP.amplification_matrix("gen_alpha", self.h, w, 1.0)
            A_nm = OP.amplification_matrix("newmark", self.h, w)
            p_ga = np.sort_complex(_principal(A_ga))
            p_nm = np.sort_complex(_principal(A_nm))
            np.testing.assert_allclose(p_ga, p_nm, rtol=1e-10, atol=1e-12)
            self.assertAlmostEqual(float(np.max(np.abs(np.linalg.eigvals(A_ga)))), 1.0, places=10)

    def test_dissipation_and_design_values(self):
        for rho in (0.0, 0.27, 0.6, 1.0):
            A_inf = OP.amplification_matrix("gen_alpha", self.h, 1.0e6 / self.h, rho)
            self.assertAlmostEqual(float(np.max(np.abs(np.linalg.eigvals(A_inf)))), rho, delta=1e-3)
            for omega_h in (0.01, 0.5, 1.1, 3.0):
                A = OP.amplification_matrix("gen_alpha", self.h, omega_h / self.h, rho)
                self.assertLessEqual(float(np.max(np.abs(np.linalg.eigvals(A)))), 1.0 + 1e-12)
        r = OP.rho_inf_from_contact_time(1.0e-3, self.h, 0.022)
        self.assertAlmostEqual(r, 0.27, delta=0.01)
        keep = float(np.max(np.abs(_principal(OP.amplification_matrix("gen_alpha", self.h, 1.1 / self.h, r)))))
        self.assertGreater(keep, 0.95)
        bdf1 = float(np.max(np.abs(np.linalg.eigvals(OP.amplification_matrix("bdf1", self.h, 1.1 / self.h)))))
        self.assertAlmostEqual(bdf1, 0.67, delta=0.01)
        # second-order accuracy at small omega h: phase error ~ (omega h)^2
        A = OP.amplification_matrix("gen_alpha", self.h, 0.05 / self.h, 0.5)
        lam = _principal(A)[0]
        self.assertAlmostEqual(abs(np.angle(lam)), 0.05, delta=1e-3)

    def test_coefficients_reduce_to_classic_schemes(self):
        nm = OP.integrator_coefficients("newmark", self.h)
        self.assertAlmostEqual(nm["c_m"], 4.0 / self.h ** 2)
        self.assertAlmostEqual(nm["c_v"], 2.0 / self.h)
        self.assertAlmostEqual(nm["q_v"], -1.0)
        self.assertAlmostEqual(nm["q_a"], 0.0)
        bd = OP.integrator_coefficients("bdf1", self.h)
        self.assertEqual((bd["c_m"], bd["c_v"], bd["s_f"]), (1.0 / self.h ** 2, 1.0 / self.h, 1.0))
        ga = OP.gen_alpha_coefficients(0.0)
        self.assertEqual((ga["alpha_m"], ga["alpha_f"]), (-1.0, 0.0))


# ---------------------------------------------------------------------------
# F2: total-Lagrangian SRI-Hex8
# ---------------------------------------------------------------------------


class TestTotalLagrangianHex(unittest.TestCase):
    def setUp(self):
        v, h = H8.build_hex_box_cpu(1, 1, 1, 0.3, 0.1, 0.05)
        Bg, wg, Bc, vol = H8.precompute_hex8_sri_shape_grads_cpu(v, h)
        self.X = v[h[0]].astype(np.float64)
        self.args = (Bg[0], wg[0], Bc[0], vol[0], 1.0e4, 2.0e4)
        self.rng = np.random.default_rng(3)

    def _e(self, x):
        return H8.eval_hex8_tl_cpu(x, self.X, *self.args)

    def test_gradient_matches_finite_differences(self):
        x = self.X + 0.02 * self.rng.standard_normal(self.X.shape)
        _e, g, _H = self._e(x)
        gfd = np.zeros_like(g)
        eps = 1.0e-6
        for i in range(8):
            for k in range(3):
                xp, xm = x.copy(), x.copy()
                xp[i, k] += eps
                xm[i, k] -= eps
                gfd[i, k] = (self._e(xp)[0] - self._e(xm)[0]) / (2.0 * eps)
        self.assertLess(np.abs(g - gfd).max() / np.abs(g).max(), 1.0e-6)

    def test_tangent_is_psd_and_exact_under_tension(self):
        x = self.X + 0.02 * self.rng.standard_normal(self.X.shape)
        _e, _g, H = self._e(x)
        self.assertGreater(np.linalg.eigvalsh(0.5 * (H + H.T)).min(), -1.0e-9 * np.abs(H).max())
        # uniform stretch: every stress is non-negative, so the clamped tangent equals the exact Hessian
        xs = self.X * np.array([1.05, 1.03, 1.02])
        _e, g0, H0 = self._e(xs)
        Hfd = np.zeros((24, 24))
        eps = 1.0e-6
        for i in range(8):
            for k in range(3):
                xp, xm = xs.copy(), xs.copy()
                xp[i, k] += eps
                xm[i, k] -= eps
                Hfd[:, 3 * i + k] = ((self._e(xp)[1] - self._e(xm)[1]) / (2.0 * eps)).reshape(-1)
        self.assertLess(np.abs(H0 - Hfd).max() / np.abs(H0).max(), 1.0e-5)

    def test_rotation_invariance(self):
        x = self.X + 0.02 * self.rng.standard_normal(self.X.shape)
        e0, g0, _ = self._e(x)
        th = 1.1
        R = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(th), -math.sin(th)], [0.0, math.sin(th), math.cos(th)]])
        e1, g1, _ = self._e(x @ R.T + np.array([0.3, -0.1, 0.2]))
        self.assertLess(abs(e1 - e0) / e0, 1.0e-6)
        self.assertLess(np.abs(g1 - g0 @ R.T).max() / np.abs(g0).max(), 1.0e-6)
        e_rigid, _g, _H = self._e(self.X @ R.T)
        self.assertLess(e_rigid, 1.0e-9 * e0)

    def test_rotated_reference_element(self):
        """Shape gradients and the element-frame SRI split are invariant to a rigid rotation of the reference."""
        th = 0.6
        R0 = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
        v, hx = H8.build_hex_box_cpu(1, 1, 1, 0.3, 0.1, 0.05)
        X = v.astype(np.float64)
        Bg0, wg0, Bc0, vol0 = H8.precompute_hex8_sri_shape_grads_cpu(X, hx)
        Bg1, wg1, Bc1, vol1 = H8.precompute_hex8_sri_shape_grads_cpu(X @ R0.T, hx)
        np.testing.assert_allclose(Bc1[0], Bc0[0] @ R0.T, atol=1e-5)
        np.testing.assert_allclose(Bg1[0], Bg0[0] @ R0.T, atol=1e-5)
        R, Bg_t, Bc_t = H8.precompute_hex8_frames_cpu(X @ R0.T, hx, Bg1, Bc1)
        np.testing.assert_allclose(R[0], R0, atol=1e-6)
        np.testing.assert_allclose(Bc_t[0], Bc0[0], atol=1e-5)
        x = X + 0.003 * self.rng.standard_normal(X.shape)
        e0, g0, _ = H8.eval_hex8_tl_cpu(x, X, Bg0[0], wg0[0], Bc0[0], vol0[0], 1.0e4, 2.0e4)
        e1, g1, _ = H8.eval_hex8_tl_cpu(x @ R0.T, X @ R0.T, Bg1[0], wg1[0], Bc1[0], vol1[0], 1.0e4, 2.0e4, R=R[0])
        self.assertLess(abs(e1 - e0) / e0, 1.0e-5)
        self.assertLess(np.abs(g1 - g0 @ R0.T).max() / np.abs(g0).max(), 1.0e-4)

    def test_second_order_agreement_with_small_strain_element(self):
        U = self.rng.standard_normal(self.X.shape)
        diffs = []
        for eps in (1.0e-3, 5.0e-4, 2.5e-4):
            _e, g_tl, _H = self._e(self.X + eps * U)
            _el, g_lin = H8.eval_hex8_small_strain_cpu(self.X + eps * U, self.X, *self.args)
            diffs.append(np.abs(g_tl - g_lin).max())
        self.assertAlmostEqual(diffs[0] / diffs[1], 4.0, delta=0.2)
        self.assertAlmostEqual(diffs[1] / diffs[2], 4.0, delta=0.2)


# ---------------------------------------------------------------------------
# F3: obstacle SDF / barrier / friction twins
# ---------------------------------------------------------------------------


class TestObstacleContact(unittest.TestCase):
    def test_sdf_kinds(self):
        th = math.radians(30.0)
        n = np.array([math.sin(th), 0.0, math.cos(th)])
        q = OC.quat_from_z_to_cpu(n)
        p0 = np.array([0.1, 0.2, 0.3])
        for x in (np.array([0.5, -0.2, 0.9]), np.array([-0.3, 0.1, 0.1])):
            d, nn = OC.eval_obstacle_sdf_cpu(OC.OBS_HALF_SPACE, x, p0, q, np.zeros(3))
            self.assertAlmostEqual(d, float(np.dot(n, x - p0)), places=12)
            np.testing.assert_allclose(nn, n, atol=1e-12)
        ident = np.array([0.0, 0.0, 0.0, 1.0])
        d, nn = OC.eval_obstacle_sdf_cpu(OC.OBS_BOX, np.array([0.0, 0.0, 0.3]), np.zeros(3), ident, np.array([0.1, 0.1, 0.1]))
        self.assertAlmostEqual(d, 0.2)
        np.testing.assert_allclose(nn, [0.0, 0.0, 1.0])
        d, nn = OC.eval_obstacle_sdf_cpu(OC.OBS_BOX, np.array([0.0, 0.0, 0.08]), np.zeros(3), ident, np.array([0.1, 0.1, 0.1]))
        self.assertAlmostEqual(d, -0.02)
        d, _ = OC.eval_obstacle_sdf_cpu(OC.OBS_SPHERE, np.array([0.0, 0.3, 0.4]), np.zeros(3), ident, np.array([0.2, 0.0, 0.0]))
        self.assertAlmostEqual(d, 0.3)
        d, nn = OC.eval_obstacle_sdf_cpu(OC.OBS_CAPSULE, np.array([0.3, 0.0, 0.5]), np.zeros(3), ident, np.array([0.1, 0.2, 0.0]))
        self.assertAlmostEqual(d, math.hypot(0.3, 0.3) - 0.1)

    def test_barrier_gradient_and_offset(self):
        kw = dict(d_hat=0.002, k=10.0, mu=0.0, eps_v=1.0e-3, h=1.0 / 240.0, gamma=0.9, r_min=1.0e-6)
        n = np.array([0.0, 0.0, 1.0])
        ident = np.array([0.0, 0.0, 0.0, 1.0])
        for off in (0.0, 0.0005):
            x = np.array([0.0, 0.0, off + 0.0012])
            r = OC.eval_obstacle_contact_cpu(x, x, OC.OBS_HALF_SPACE, np.zeros(3), ident, np.zeros(3), offset=off, **kw)
            e = lambda z: OC.eval_ogc_cubic_barrier_cpu(z - off, kw["d_hat"], kw["k"])[0]
            g_fd = (e(x[2] + 1e-8) - e(x[2] - 1e-8)) / 2e-8
            self.assertAlmostEqual(r["grad"][2], g_fd, places=5)
            self.assertAlmostEqual(r["hess"][2, 2], OC.eval_ogc_cubic_barrier_cpu(x[2] - off, kw["d_hat"], kw["k"])[2])
            self.assertAlmostEqual(r["safety_r"], 0.9 * 0.0012)
            np.testing.assert_allclose(r["n"], n)

    def test_friction_twin_and_incline_slide_acceleration(self):
        g = 9.81
        m = 0.01
        h = 1.0 / 240.0
        tol = 1.0e-3
        for deg, mu in ((30.0, 0.2), (20.0, 0.1)):
            th = math.radians(deg)
            n = np.array([math.sin(th), 0.0, math.cos(th)])
            q = OC.quat_from_z_to_cpu(n)
            t_dn = np.array([-math.cos(th), 0.0, math.sin(th)])
            t_dn = -t_dn if t_dn[2] > 0 else t_dn  # downslope tangent
            d_hat = 0.0005
            k = OP.barrier_stiffness(tol, g * math.cos(th), m, 1)
            s = math.sqrt(m * g * math.cos(th) / k)  # barrier compression carrying the normal weight
            x = (d_hat * (1.0 - s)) * n
            v_slide = 1.0
            x_prev = x - v_slide * h * t_dn
            r = OC.eval_obstacle_contact_cpu(x, x_prev, OC.OBS_HALF_SPACE, np.zeros(3), q, np.zeros(3), offset=0.0,
                                             d_hat=d_hat, k=k, mu=mu, eps_v=OP.friction_eps_v(tol, d_hat, h), h=h,
                                             gamma=0.9, r_min=tol * d_hat)
            f_contact = -r["grad"]
            f_total = f_contact + m * np.array([0.0, 0.0, -g])
            self.assertAlmostEqual(float(np.dot(f_total, n)), 0.0, delta=1e-9)
            a_tan = float(np.dot(f_total, t_dn)) / m
            self.assertAlmostEqual(a_tan, g * (math.sin(th) - mu * math.cos(th)), delta=1e-3 * g)
            # friction Hessian is PSD and tangential
            w = np.linalg.eigvalsh(r["hess"])
            self.assertGreaterEqual(w.min(), 0.0)

    def test_directional_step_bound_on_convex_obstacles(self):
        ident = np.array([0.0, 0.0, 0.0, 1.0])
        x = np.array([0.0, 0.0, 0.001])
        kw = dict(offset=0.0, gamma=0.9, r_min=1.0e-7)
        # tangential sliding is never limited, approach is limited to gamma d
        self.assertEqual(OC.obstacle_step_fraction_cpu(x, np.array([0.5, 0.0, 0.0]), OC.OBS_HALF_SPACE, np.zeros(3), ident,
                                                       np.zeros(3), **kw), 1.0)
        f = OC.obstacle_step_fraction_cpu(x, np.array([0.0, 0.0, -0.01]), OC.OBS_HALF_SPACE, np.zeros(3), ident, np.zeros(3), **kw)
        self.assertAlmostEqual(f, 0.09)
        # convexity: for random steps bounded by the fraction the vertex stays outside every convex kind
        rng = np.random.default_rng(5)
        dims = {OC.OBS_BOX: np.array([0.1, 0.2, 0.05]), OC.OBS_SPHERE: np.array([0.1, 0.0, 0.0]),
                OC.OBS_CAPSULE: np.array([0.05, 0.1, 0.0])}
        for kind, dm in dims.items():
            for _ in range(200):
                p = rng.standard_normal(3) * 0.2
                d0, _n = OC.eval_obstacle_sdf_cpu(kind, p, np.zeros(3), ident, dm)
                if d0 <= 1.0e-4:
                    continue
                step = rng.standard_normal(3) * 0.3
                a = OC.obstacle_step_fraction_cpu(p, step, kind, np.zeros(3), ident, dm, **kw)
                d1, _n = OC.eval_obstacle_sdf_cpu(kind, p + a * step, np.zeros(3), ident, dm)
                self.assertGreaterEqual(d1, (1.0 - 0.9) * d0 - 1e-12)

    def test_moving_obstacle_relative_slip(self):
        ident = np.array([0.0, 0.0, 0.0, 1.0])
        h = 0.01
        x = np.array([0.0, 0.0, 0.0005])
        kw = dict(offset=0.0, d_hat=0.001, k=5.0, mu=0.5, eps_v=1.0e-4, h=h, gamma=0.9, r_min=1.0e-6)
        moving = OC.eval_obstacle_contact_cpu(x, x - np.array([0.01, 0.0, 0.0]), OC.OBS_HALF_SPACE, np.zeros(3), ident,
                                              np.zeros(3), obs_vel=np.array([1.0, 0.0, 0.0]), **kw)
        self.assertLess(abs(moving["grad"][0]), 1.0e-6)  # co-moving: no slip, no friction


# ---------------------------------------------------------------------------
# F5: monolithic Schur coupling
# ---------------------------------------------------------------------------


class TestRigidBlockSchur(unittest.TestCase):
    def test_schur_matches_dense(self):
        rng = np.random.default_rng(0)
        for n_s, n_q in ((12, 1), (15, 2), (18, 6)):
            B = rng.standard_normal((n_s, n_s))
            A_ss = B @ B.T + n_s * np.eye(n_s)
            C = rng.standard_normal((n_s, n_q))
            D = rng.standard_normal((n_q, n_q))
            A_qq = D @ D.T + np.eye(n_q) + C.T @ np.linalg.solve(A_ss, C)
            g_s, g_q = rng.standard_normal(n_s), rng.standard_normal(n_q)
            dx, dq, S = RB.schur_solve_cpu(A_ss, C, A_qq, g_s, g_q)
            dense = -np.linalg.solve(np.block([[A_ss, C], [C.T, A_qq]]), np.concatenate([g_s, g_q]))
            np.testing.assert_allclose(np.concatenate([dx, dq]), dense, rtol=1e-10, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(S).min(), 0.0)

    def test_schur_columns_from_small_correction(self):
        # Contact much stiffer than the soft body: W = A_ss^-1 H J is ~J, so an inexact solve for W ruins
        # S = A_qq + C^T W by cancellation, while W = J - U with U = A_ss^-1 (A_ss J + C) keeps it accurate.
        rng = np.random.default_rng(1)
        n_s, n_q, n_c = 30, 3, 6
        B = rng.standard_normal((n_s, n_s))
        K_s = B @ B.T / n_s + np.eye(n_s)
        H = np.zeros((n_s, n_s))
        J = np.zeros((n_s, n_q))
        for i in range(n_c):
            H[i, i] = 1.0e7
            J[i] = rng.standard_normal(n_q)
        A_ss = K_s + H
        C = -H @ J
        A_qq = np.eye(n_q) + J.T @ H @ J
        W_exact = np.linalg.solve(A_ss, H @ J)
        U = np.linalg.solve(A_ss, A_ss @ J + C)
        np.testing.assert_allclose(J - U, W_exact, rtol=1e-8, atol=1e-10)
        S_exact = A_qq + C.T @ W_exact
        eta = 1.0e-3  # relative residual of an inexact (PCG) column solve

        def inexact_solve(b):
            r = rng.standard_normal(b.shape)
            return np.linalg.solve(A_ss, b + eta * np.linalg.norm(b) * r / np.linalg.norm(r))

        err_w = np.linalg.norm(A_qq + C.T @ inexact_solve(H @ J) - S_exact)
        err_u = np.linalg.norm(A_qq + C.T @ (J - inexact_solve(A_ss @ J + C)) - S_exact)
        self.assertLess(err_u, 1.0e-2 * err_w)
        self.assertLess(err_u, 0.1 * np.linalg.norm(S_exact))

    def test_one_dof_matches_legacy_carrier(self):
        M_s, m_p, h, k, c, h_ogc = 0.25, 0.5, 1.0 / 240.0, 400.0, 2.0, 3.0e5
        g_soft, g_pan = -0.7, 1.3
        dz_s, dz_p = RB.legacy_spring_carrier_step_cpu(M_s, m_p, h, k, c, h_ogc, g_soft, g_pan)
        A_ss = np.array([[M_s / h ** 2 + h_ogc]])
        C = np.array([[-h_ogc]])
        A_qq = np.array([[m_p / h ** 2 + k + c / h + h_ogc]])
        dx, dq, _S = RB.schur_solve_cpu(A_ss, C, A_qq, np.array([g_soft]), np.array([g_pan]))
        self.assertAlmostEqual(dx[0], dz_s, places=12)
        self.assertAlmostEqual(dq[0], dz_p, places=12)

    def test_contact_coupling_blocks_and_reaction_balance(self):
        # soft vertex x against a half-space carried by a 1-DOF prismatic body (normal n, axis a)
        n = np.array([0.0, 0.6, 0.8])
        a = np.array([0.0, 0.0, 1.0])
        d_hat, k = 0.01, 50.0

        def energy(x, q):
            return OC.eval_ogc_cubic_barrier_cpu(float(np.dot(n, x - a * q)), d_hat, k)[0]

        x0, q0 = np.array([0.0, 0.0, 0.004]), 0.0
        d = float(np.dot(n, x0))
        _e, dB, d2B = OC.eval_ogc_cubic_barrier_cpu(d, d_hat, k)
        H = d2B * np.outer(n, n)
        J = a.reshape(3, 1)
        g_x = dB * n
        g_q = -(J.T @ g_x)  # g_q -= J^T g_c
        blocks = np.block([[H, -H @ J], [-(H @ J).T, J.T @ H @ J]])
        z0 = np.concatenate([x0, [q0]])
        eps = 1.0e-6

        def grad(z):
            out = np.zeros(4)
            for i in range(4):
                zp, zm = z.copy(), z.copy()
                zp[i] += eps
                zm[i] -= eps
                out[i] = (energy(zp[:3], zp[3]) - energy(zm[:3], zm[3])) / (2 * eps)
            return out

        np.testing.assert_allclose(grad(z0), np.concatenate([g_x, g_q]), rtol=1e-5, atol=1e-8)
        Hfd = np.zeros((4, 4))
        for i in range(4):
            zp, zm = z0.copy(), z0.copy()
            zp[i] += eps
            zm[i] -= eps
            Hfd[:, i] = (grad(zp) - grad(zm)) / (2 * eps)
        np.testing.assert_allclose(Hfd, blocks, rtol=1e-3, atol=1e-3 * np.abs(blocks).max())
        # Newton's third law along the carrier axis: force on the soft vertex (-g_x) and on the carrier (-g_q) cancel
        self.assertAlmostEqual(float(np.dot(-g_x, a) + (-g_q[0])), 0.0, places=12)
        self.assertGreater(abs(g_q[0]), 0.0)

    def test_forward_kinematics_jacobian_and_mass(self):
        rec = EB.rigid_block_recipe(_chain_md(), RT.UserPreference())
        spec = RB.build_rigid_block_spec(rec["bodies"])
        poses0 = [(np.eye(3), np.array([0.0, 0.0, 0.25])), (np.eye(3), np.array([0.0, 0.0, 0.30]))]
        q = np.array([0.01, 0.3])
        p_local = np.array([0.05, 0.02, 0.008])

        def world(qq):
            P, _a, _c = RB.forward_kinematics_cpu(spec, poses0, qq)
            return P[1][1] + P[1][0] @ p_local

        _P, axes, anchors = RB.forward_kinematics_cpu(spec, poses0, q)
        J = RB.point_jacobian_cpu(spec, axes, anchors, 1, world(q))
        Jfd = np.zeros((3, 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = 1.0e-6
            Jfd[:, j] = (world(q + e) - world(q - e)) / 2.0e-6
        np.testing.assert_allclose(J, Jfd, atol=1e-8)
        Mq = RB.generalized_mass_cpu(spec, _P, axes, anchors)
        self.assertGreater(np.linalg.eigvalsh(Mq).min(), 0.0)
        self.assertAlmostEqual(Mq[0, 0], 0.12 + 0.15, places=9)  # both bodies translate along the spring axis


# ---------------------------------------------------------------------------
# Boundary extraction, inversion guard, derived parameters
# ---------------------------------------------------------------------------


def _hex_to_tets(hexes):
    # Conforming 6-tet (Kuhn) split around the 0-6 diagonal
    split = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
    return np.asarray([[h[a], h[b], h[c], h[d]] for h in hexes for (a, b, c, d) in split], dtype=np.int32)


class TestGeometryAndGuards(unittest.TestCase):
    def test_boundary_vertices(self):
        nx, ny, nz = 4, 3, 2
        v, hx = H8.build_hex_box_cpu(nx, ny, nz, 0.4, 0.3, 0.2)
        n_total = (nx + 1) * (ny + 1) * (nz + 1)
        n_inner = (nx - 1) * (ny - 1) * (nz - 1)
        b_hex = OP.boundary_vertices(len(v), hexes=hx)
        self.assertEqual(len(b_hex), n_total - n_inner)
        b_tet = OP.boundary_vertices(len(v), tets=_hex_to_tets(hx))
        np.testing.assert_array_equal(b_hex, b_tet)
        self.assertEqual(len(OP.boundary_vertices(5, tris=np.array([[0, 1, 2]]))), 3)

    def test_inversion_step_fraction(self):
        rng = np.random.default_rng(7)
        s = math.sqrt(1.0e-3)
        hits = 0
        for _ in range(200):
            F = np.eye(3) + 0.2 * rng.standard_normal((3, 3))
            if np.linalg.det(F) <= 0.0:
                continue
            G = 1.5 * rng.standard_normal((3, 3))
            a = OP.inversion_step_fraction(F, G, s)
            ts = np.linspace(0.0, a, 400)
            dets = np.array([np.linalg.det(F + t * G) for t in ts])
            self.assertTrue(np.all(dets >= s * np.linalg.det(F) * (1.0 - 1e-5)))
            if a < 1.0:
                hits += 1
                self.assertAlmostEqual(np.linalg.det(F + a * G), s * np.linalg.det(F), delta=1e-5 * abs(np.linalg.det(F)) + 1e-6)
                # brute force: first crossing on a fine grid
                fine = np.linspace(0.0, 1.0, 20001)
                below = np.nonzero(np.array([np.linalg.det(F + t * G) for t in fine]) < s * np.linalg.det(F))[0]
                self.assertAlmostEqual(a, fine[below[0]], delta=1e-4)
        self.assertGreater(hits, 10)

    def test_derived_contact_parameters(self):
        tol, h, g = 1.0e-3, 1.0 / 240.0, 9.81
        self.assertAlmostEqual(OP.contact_gamma(tol, two_sided=False), 1.0 - math.sqrt(tol))
        self.assertAlmostEqual(OP.contact_gamma(tol, two_sided=True), 0.5 * (1.0 - math.sqrt(tol)))
        self.assertAlmostEqual(OP.solid_barrier_distance(g, h, 0.5, tol, 0.0, 0.9), max(g * h * h, OP.FLOAT32_EPS * 0.5 / tol))
        self.assertAlmostEqual(OP.solid_barrier_distance(g, h, 0.5, tol, 3.0, 0.5), 3.0 * h / 0.5)
        k = OP.barrier_stiffness(tol, g, 0.25, 25)
        f_rest = k * tol  # force at compression s = sqrt(tol)
        self.assertAlmostEqual(f_rest, g * 0.25 / 25)
        self.assertAlmostEqual(OP.barrier_stiffness(tol, g, 0.25, 1, p_imp=1.0, tau_c=0.01), 100.0 / tol)
        self.assertAlmostEqual(OP.friction_eps_v(tol, 0.002, h), math.sqrt(tol) * 0.002 / h)
        self.assertAlmostEqual(OP.min_clearance(tol, 0.002), tol * 0.002)
        off = OP.cloth_contact_offsets(0.001)
        self.assertEqual((off["obstacle_offset"], off["self_offset"], off["d_hat"]), (0.0005, 0.001, 0.0005))
        self.assertAlmostEqual(OP.combine_friction(0.8, 0.2), 0.4)
        self.assertAlmostEqual(OP.CLAMPED_FREE_BEAM_ROOT, 1.8751040687, places=9)
        self.assertAlmostEqual(OP.FREE_FREE_BEAM_ROOT, 4.7300407449, places=9)
        self.assertAlmostEqual(OP.HERTZ_DURATION_COEFF, 2.943, places=3)

    def test_rayleigh_from_lowest_admissible_mode(self):
        E, nu, rho = 4.0e6, 0.3, 1100.0
        size = (0.3, 0.04, 0.025)
        w_clamped = OP.lowest_mode_box(size, E, nu, rho, clamped=True)
        EI_over_rhoA = E * 0.025 ** 2 / (12.0 * rho)
        self.assertAlmostEqual(w_clamped, (OP.CLAMPED_FREE_BEAM_ROOT / 0.3) ** 2 * math.sqrt(EI_over_rhoA), places=6)
        self.assertGreater(OP.lowest_mode_box(size, E, nu, rho, clamped=False), w_clamped)
        self.assertAlmostEqual(OP.rayleigh_beta(0.35, w_clamped), 0.7 / w_clamped)
        self.assertEqual(OP.rayleigh_beta(0.0, w_clamped), 0.0)
        cube = OP.lowest_mode_box((0.1, 0.1, 0.1), E, nu, rho, clamped=False)
        self.assertAlmostEqual(cube, min((OP.FREE_FREE_BEAM_ROOT / 0.1) ** 2 * math.sqrt(E * 0.01 / (12 * rho)),
                                         math.pi / 0.2 * math.sqrt(E / (2 * (1 + nu)) / rho)))
        # A sheet too limp to carry its weight in bending hangs on its membrane: that mode governs under gravity
        E_s, t_s, rho_s, L_s = 1.0e5, 1.0e-3, 1000.0, 0.4
        w_min = OP.lowest_mode_sheet((L_s, L_s), t_s, E_s, nu, rho_s, clamped=True)
        w_mem = math.pi / (2.0 * L_s) * math.sqrt(E_s * t_s / ((1.0 - nu * nu) * rho_s * t_s))
        self.assertLess(w_min, w_mem)
        self.assertAlmostEqual(OP.lowest_mode_sheet((L_s, L_s), t_s, E_s, nu, rho_s, clamped=True, g_mag=9.81), w_mem)
        # a plate stiff enough to carry its weight keeps its (lower) bending mode
        t_p = 0.01
        plate = OP.lowest_mode_sheet((0.1, 0.1), t_p, 2.0e11, nu, 7800.0, clamped=True, g_mag=9.81)
        self.assertAlmostEqual(plate, OP.lowest_mode_sheet((0.1, 0.1), t_p, 2.0e11, nu, 7800.0, clamped=True))
        self.assertLess(plate, math.pi / 0.2 * math.sqrt(2.0e11 / ((1.0 - nu * nu) * 7800.0)))
        I = OP.solid_inertia("box", (0.1, 0.2, 0.3), 2.0)
        np.testing.assert_allclose(np.diag(I), [2.0 / 12.0 * (0.16 + 0.36), 2.0 / 12.0 * (0.04 + 0.36), 2.0 / 12.0 * (0.04 + 0.16)])

    def test_recipes_on_metadata(self):
        pref = RT.UserPreference()
        tol, h = pref.conservation_tol, pref.substep_dt_s
        wedge = _prim("box", (0.4, 0.0, 0.1), {"half_extents_m": [0.02, 0.1, 0.025]}, static=True)
        md = RT.ModelMetadata(primitives=[_incline(30.0), wedge], deformables=[_cloth(), _cloth(pos=(0.0, 0.0, 0.603))])
        rec = EB.ogc_contact_recipe(md, pref)
        self.assertTrue(rec["want_self_contact"])
        for r in rec["per_deformable"]:
            self.assertAlmostEqual(r["d_hat"], 0.0005)
            self.assertAlmostEqual(r["offset"], 0.0005)
            self.assertAlmostEqual(r["eps_v"], math.sqrt(tol) * 0.0005 / h)
        self.assertAlmostEqual(rec["self_offset"], 0.001)
        self.assertLess(rec["rho_inf"], 1.0e-2)  # resting cloth: unresolved barrier modes are annihilated
        ball = _solid(size=(0.045,), geometry="sphere", pos=(0.0, 0.0, 0.4))
        rb = EB.ogc_contact_recipe(RT.ModelMetadata(primitives=[_incline(20.0)], deformables=[ball]), pref)
        self.assertGreater(rb["tau_c"], h)  # Hertz impact of a soft ball outlasts the step
        self.assertGreater(rb["rho_inf"], 0.0)
        tmpl = EB.newton_template_recipe(md, pref, has_contact=True, two_sided=True)
        self.assertEqual(tmpl["newton_iters"], max(LC.OGC_NEWTON_TEMPLATES))


# ---------------------------------------------------------------------------
# Registry retirements and graph safety of the device path
# ---------------------------------------------------------------------------


RETIRED = (
    "OGC_HORIZONTAL_PLANE_MIN_NZ", "TIER_C_REST_CONTACT_TOL_M", "TIER_C_BARRIER_FORCE_N", "TIER_C_BARRIER_DISTANCE_M",
    "TIER_C_INTERFACE_DOFS", "TIER_C_COUPLED_ITERS", "STANDARD_GRAVITY_M_S2", "OGC_NEWTON_ITERS_CONTACT_FREE_HEX8",
    "OGC_NEWTON_ITERS_CONTACT_FREE", "OGC_NEWTON_ITERS_CONTACT", "OGC_PCG_ITERS_SMALL", "OGC_PCG_ITERS_LARGE",
    "OGC_SMALL_MESH_VERTS", "OGC_PCG_REL_TOL", "OGC_MAX_PRECOND_REUSE_CONTACT_FREE",
    *[f"OGC_CLOTH_{a}_{b}" for a in ("FLOOR", "BOX", "SELF") for b in ("DHAT_MIN_M", "DHAT_THICKNESS", "K_MIN", "K_FACTOR")],
    *[f"OGC_SOLID_{a}_{b}" for a in ("FLOOR", "BOX", "SELF") for b in ("DHAT_M", "K")],
    "OGC_SAFETY_GAMMA", "OGC_SAFETY_GAMMA_SELF_CONTACT", "OGC_MIN_CLEARANCE_M", "OGC_FRICTION_EPS_V_M_S", "OGC_DEFAULT_MU",
    "OGC_THICKNESS_FLOOR_M", "OGC_BEND_DENOM_FLOOR",
    *[f"RAYLEIGH_{s}" for s in ("SLENDER_ASPECT", "BETA_MAX", "OMEGA_FLOOR", "MATERIAL_FLOOR", "LENGTH_FLOOR_M",
                                "THICKNESS_FLOOR_M", "AREA_FLOOR_M2", "VOLUME_FLOOR_M3")],
    "DEFAULT_DEFORMABLE_BOX_SIZE_M", "DEFAULT_DEFORMABLE_RADIUS_M", "DEFAULT_FEM_BOX_GRID_RES", "INTROSPECT_DIM_EPS_M",
    "INTROSPECT_RADIUS_FLOOR_M",
)
STAGE32_KEEP = ("OGC_NEWTON_TEMPLATES", "OGC_SELF_BROADPHASE_DHAT_MULTIPLE", "OGC_SELF_CONTACT_ALL_PAIRS_MAX",
                "DEFAULT_GRAVITY_M_S2")
# Re-tagged to 3.4 by Stage 3.2; v1.1 Step 3 derived the gap / margin from the sheet thicknesses and kept the default
RETAGGED = ("VBD_DEFAULT_CLOTH_THICKNESS_M", "VBD_SELF_CONTACT_GAP_MIN_M", "VBD_SELF_CONTACT_GAP_MAX_M",
            "VBD_SELF_CONTACT_MARGIN_MIN_M", "VBD_SELF_CONTACT_MARGIN_MAX_M", "VBD_SELF_CONTACT_MARGIN_FACTOR")
RETAGGED_KEPT = ("VBD_DEFAULT_CLOTH_THICKNESS_M",)


class TestRegistryAndGraphSafety(unittest.TestCase):
    def test_registry_retirements(self):
        self.assertEqual(len(RETIRED), 53)
        reg = LC.registry()
        for name in RETIRED + ("CANTILEVER_FIRST_MODE_EIGENVALUE", "BEAM_SECTION_INERTIA_DIVISOR"):
            self.assertNotIn(name, reg)
            self.assertFalse(hasattr(LC, name), name)
        for name in RETAGGED:
            if name in RETAGGED_KEPT:
                self.assertEqual(reg[name].retire_in, LC.NON_RETIRING, name)
            else:
                self.assertNotIn(name, reg)
                self.assertFalse(hasattr(LC, name), name)
        self.assertEqual([n for n, e in reg.items() if e.retire_in == "3.2"], [])
        # Policy / physics constants stay as non-retiring entries whose justification carries the documented reason
        by_design = [n for n, e in reg.items() if e.justification.startswith(("policy:", "physics:"))]
        self.assertEqual(sorted(by_design), sorted(STAGE32_KEEP))
        for name in by_design:
            self.assertEqual(reg[name].retire_in, LC.NON_RETIRING, name)
            self.assertGreater(len(reg[name].justification), 40, name)
        # Math constants moved to the solver-side physics module
        self.assertAlmostEqual(OP.CLAMPED_FREE_BEAM_ROOT, 1.87510407, places=7)
        self.assertEqual(OP.RECT_SECTION_INERTIA_DIVISOR, 12.0)

    def test_device_path_has_no_host_syncs(self):
        tree = ast.parse((EO_DIR / "solver_elastic_ogc.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SolverElasticOGC")
        device_path = ("_record_step", "_newton_iteration", "_solve_and_update", "_assemble", "_pcg", "_matvec",
                       "_check_convergence", "_final_check", "_elastic_grad", "_elastic_mas", "_elastic_matvec",
                       "_self_contact_assemble", "_apply_precond", "step", "step_domain")
        methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
        for name in device_path:
            for node in ast.walk(methods[name]):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("numpy", "synchronize", "synchronize_device", "assign"), f"{name}: .{node.attr}")
        # control flow goes through device flags (conditional nodes) when graphed
        src = ast.get_source_segment((EO_DIR / "solver_elastic_ogc.py").read_text(), methods["_cond_while"])
        self.assertIn("capture_while", src)
        src_if = ast.get_source_segment((EO_DIR / "solver_elastic_ogc.py").read_text(), methods["_cond_if"])
        self.assertIn("capture_if", src_if)
        for rb_fn in ("begin_step", "fk", "assemble", "static_contacts", "norm", "schur_solve", "static_step_limit",
                      "update", "end_step", "write_back"):
            rb_cls = next(n for n in ast.parse((EO_DIR / "rigid_block.py").read_text()).body
                          if isinstance(n, ast.ClassDef) and n.name == "RigidBlockGPU")
            fn = next(n for n in rb_cls.body if isinstance(n, ast.FunctionDef) and n.name == rb_fn)
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("numpy", "synchronize", "assign"), f"RigidBlockGPU.{rb_fn}")

    def test_legacy_carrier_wrapper_builds_one_dof_block(self):
        SolverElasticOGC = M["solver_elastic_ogc"].SolverElasticOGC
        s = object.__new__(SolverElasticOGC)
        s.config = M["solver_elastic_ogc"].ElasticOGCConfig()
        s.ogc_cfg = OC.OGCContactConfig(friction_mu=0.3)
        s._spring_pan_cfg = None
        s._rb_bodies = None
        s.configure_spring_pan(pan_body_idx=2, pan_mass=0.5, pan_anchor_z=0.3, pan_top_offset_z=0.01, spring_k=400.0,
                               spring_c=2.0, pan_half_extents_xy=(0.05, 0.06))
        self.assertEqual(s.rigid_block_dofs, 1)
        self.assertTrue(s.owns_body_springs)
        bq = np.zeros((3, 7))
        bq[:, 6] = 1.0
        bq[2, 2] = 0.25
        s._legacy_spring_pan_block(bq)
        spec = RB.build_rigid_block_spec(s._rb_bodies)
        self.assertEqual((spec.n_q, spec.dof_type.tolist()), (1, [0]))
        self.assertAlmostEqual(spec.dof_rest[0], 0.3 - 0.25)
        self.assertAlmostEqual(spec.dof_k[0], 400.0)
        self.assertEqual(s._rb_obstacles[0]["dims"], (0.05, 0.06, 0.01))
        self.assertEqual(s._rb_gravity, (0.0, 0.0, -9.81))


# ---------------------------------------------------------------------------
# Round 3: barrier entry bound, clamped stable Neo-Hookean tangent, hex corner guard table
# ---------------------------------------------------------------------------


class TestBarrierEntryAndTangents(unittest.TestCase):
    def test_barrier_entry_bound(self):
        ident = np.array([0.0, 0.0, 0.0, 1.0])
        tol = 1.0e-3
        s_e = math.sqrt(tol)
        g1 = 1.0 - s_e
        d_hat = 2.0e-4
        kw = dict(offset=0.0, r_min=tol * d_hat, d_hat=d_hat, entry=s_e, gamma_one=g1)
        down = np.array([0.0, 0.0, -0.05])
        for z in (d_hat * 1.0001, 3.0 * d_hat, 20.0 * d_hat, 0.004):
            x = np.array([0.0, 0.0, z])
            a = OC.obstacle_step_fraction_cpu(x, down, OC.OBS_HALF_SPACE, np.zeros(3), ident, np.zeros(3), gamma=g1, **kw)
            z1 = z + a * down[2]
            # never deeper than the design compression, never closer than the OGC bound
            self.assertGreaterEqual(z1, d_hat * (1.0 - s_e) - 1e-12)
            self.assertGreaterEqual(z1, (1.0 - g1) * z - 1e-12)
            if z < d_hat * (1.0 - s_e) / s_e:  # within the entry range the update lands exactly on the entry level
                self.assertAlmostEqual(z1, d_hat * (1.0 - s_e), delta=1e-12)
        # inside the barrier layer the plain OGC bound applies; entry = 1 reproduces it everywhere
        x = np.array([0.0, 0.0, 0.5 * d_hat])
        a = OC.obstacle_step_fraction_cpu(x, down, OC.OBS_HALF_SPACE, np.zeros(3), ident, np.zeros(3), gamma=g1, **kw)
        self.assertAlmostEqual(a, g1 * 0.5 * d_hat / 0.05)
        x = np.array([0.0, 0.0, 0.004])
        a_plain = OC.obstacle_step_fraction_cpu(x, down, OC.OBS_HALF_SPACE, np.zeros(3), ident, np.zeros(3), gamma=g1,
                                                offset=0.0, r_min=tol * d_hat)
        self.assertAlmostEqual(a_plain, g1 * 0.004 / 0.05)
        # the barrier carries its design force at the entry level: f = k s^2 = F_v at s = sqrt(tol)
        k = OP.barrier_stiffness(tol, 9.81, 0.5, 1)
        f = OC.eval_ogc_cubic_barrier_cpu(d_hat * (1.0 - s_e), d_hat, k)
        self.assertAlmostEqual(abs(f[1]) if isinstance(f, tuple) else 0.0, 9.81 * 0.5, delta=1e-6 * 9.81 * 0.5)

    @staticmethod
    def _snh_hessian_fd(F, mu, lam, h=1.0e-6):
        H = np.zeros((9, 9))
        for c in range(9):
            E = np.zeros(9)
            E[c] = h
            dP = (OP.snh_first_piola(F + E.reshape(3, 3), mu, lam) - OP.snh_first_piola(F - E.reshape(3, 3), mu, lam)) / (2 * h)
            H[:, c] = dP.reshape(-1)
        return 0.5 * (H + H.T)

    @staticmethod
    def _apply_matrix(F, mu, lam):
        H = np.zeros((9, 9))
        for c in range(9):
            E = np.zeros(9)
            E[c] = 1.0
            H[:, c] = OP.snh_psd_tangent_apply(F, E.reshape(3, 3), mu, lam).reshape(-1)
        return H

    def test_snh_tangent_is_the_psd_projection_of_the_exact_hessian(self):
        mu, lam = 7.4e4, 1.73e5
        rng = np.random.default_rng(11)
        n_indef = 0
        for trial in range(60):
            R = np.linalg.qr(rng.standard_normal((3, 3)))[0]
            if np.linalg.det(R) < 0.0:
                R[:, 0] = -R[:, 0]
            S = np.diag(rng.uniform(0.45, 1.3, 3)) if trial % 3 else np.diag([0.6, 0.7, 0.8])
            F = R @ S @ np.linalg.qr(rng.standard_normal((3, 3)))[0]
            if np.linalg.det(F) < 0.0:
                F[:, 0] = -F[:, 0]
            H = self._snh_hessian_fd(F, mu, lam)
            w, Q = np.linalg.eigh(H)
            n_indef += int(w.min() < -1e-6 * mu)
            H_ref = np.einsum("ij,j,kj->ik", Q, np.maximum(w, 0.0), Q)
            H_dev = self._apply_matrix(F, mu, lam)
            scale = np.abs(H).max()
            np.testing.assert_allclose(H_dev, H_dev.T, atol=1e-9 * scale)
            self.assertGreaterEqual(np.linalg.eigvalsh(H_dev).min(), -1e-9 * scale)
            np.testing.assert_allclose(H_dev, H_ref, atol=1e-5 * scale)
        self.assertGreater(n_indef, 5)  # compression really produces indefinite exact tangents
        # rest state: the linear-elastic tangent (rotations are zero modes)
        H0 = self._apply_matrix(np.eye(3), mu, lam)
        E = rng.standard_normal((3, 3))
        np.testing.assert_allclose(OP.snh_psd_tangent_apply(np.eye(3), E, mu, lam),
                                   mu * (E + E.T) + lam * np.trace(E) * np.eye(3), atol=1e-9 * mu)
        W = np.array([[0.0, -0.3, 0.2], [0.3, 0.0, -0.1], [-0.2, 0.1, 0.0]])
        np.testing.assert_allclose(H0 @ W.reshape(-1), 0.0, atol=1e-9 * mu)

    def test_hex_corner_edges_are_right_handed(self):
        v, hx = H8.build_hex_box_cpu(2, 2, 2, 0.2, 0.3, 0.1)
        for e in hx:
            for c, (a1, a2, a3) in enumerate(H8.HEX_CORNER_EDGES):
                o = v[e[c]].astype(np.float64)
                M_ = np.stack([v[e[a1]] - o, v[e[a2]] - o, v[e[a3]] - o], axis=1)
                self.assertGreater(np.linalg.det(M_), 0.0)


if __name__ == "__main__":
    unittest.main()
