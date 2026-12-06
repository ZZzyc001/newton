# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage 3.3(-lite) CPU tests: oriented analytic seal primitives, discovery and dispatch (no Warp required).

Float64 twins of the GPU kernels: identity configurations reproduce the axis-aligned kernel, projections are
rotation covariant, fast thin walls are never crossed, the reaction balances the particle momentum (force and
torque), sealed bores and tilted vessels hold a particle lattice. Dispatch: only geometry the axis-aligned finder
cannot express takes the oriented seal, under the legacy activation criterion, and the legacy MPM / coupling
recipes and calibration constants stay in place. The (unwired) volume-recovery reference packing and boundary-bias
mask follow their definitions.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import math
from pathlib import Path
import re
import sys
import types
from types import SimpleNamespace
import unittest
import warnings

import numpy as np

# Some BLAS builds flag spurious floating-point exceptions in small matmuls; results are checked explicitly
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def setUpModule():
    np.seterr(all="ignore")

SRC_ROOT = Path(__file__).resolve().parents[1] / "_src"
PKG = "_s33_root"


def _load_seal_module():
    path = SRC_ROOT / "solvers" / "implicit_mpm" / "analytic_sdf_seal.py"
    spec = importlib.util.spec_from_file_location("_s33_analytic_sdf_seal", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_s33_analytic_sdf_seal"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_runtime():
    for name, path in ((PKG, SRC_ROOT), (f"{PKG}.solvers", SRC_ROOT / "solvers"), (f"{PKG}.solvers.coupled", SRC_ROOT / "solvers" / "coupled")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    rt = importlib.import_module(f"{PKG}.runtime")
    mods = {n: importlib.import_module(f"{PKG}.runtime.builders.{n}") for n in ("seal_builder", "mpm_builder", "coupled_builder", "legacy_calibration")}
    return rt, mods


S = _load_seal_module()
RT, M = _load_runtime()
SB, MB, LC = M["seal_builder"], M["mpm_builder"], M["legacy_calibration"]


def _quat_axis_angle_wxyz(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    s = math.sin(0.5 * angle)
    return (math.cos(0.5 * angle), a[0] * s, a[1] * s, a[2] * s)


def _wxyz_to_xyzw(q):
    return (q[1], q[2], q[3], q[0])


def _rotmat(q_wxyz):
    return SB._rot(q_wxyz)


def _prim(kind, pos, dims, *, static=True, body=-1, quat=(1.0, 0.0, 0.0, 0.0), kin=False, mass=1.0):
    return RT.PrimitiveMeta(kind=kind, body_index=body, pos=tuple(pos), quat_wxyz=tuple(quat), dims=dict(dims),
                            is_static=static, is_kinematic=kin, mu=0.1, restitution=0.0, mass_kg=None if static else mass)


def _fluid(boxes, spacing=0.008, rng=(0, 0)):
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    return RT.FluidEntityMeta(kind="liquid", particle_range=rng, particle_spacing_m=spacing, density_kg_m3=1000.0,
                              viscosity_pa_s=1.0e-3, friction_angle_deg=0.0, cohesion_pa=0.0, init_box_min=tuple(lo),
                              init_box_max=tuple(hi), params={"sub_boxes": [[list(b[0]), list(b[1])] for b in boxes]})


def _joint(kind, child_prim, child_body, axis, limits=None):
    return RT.JointMeta(kind=kind, joint_index=0, parent_body=-1, child_body=child_body, axis=tuple(axis), limits=limits,
                        stiffness=0.0, damping=0.0, restitution=0.0, parent_primitive=-1, child_primitive=child_prim)


def _config(md, dx):
    disc = SB.discover_seal_primitives(md, dx)
    recs, n_slots, slot_body = SB.seal_primitive_records(disc)
    return disc, S.OrientedSealConfig(prims=[S.SealPrimitive(**r) for r in recs], n_slots=n_slots, slot_body=tuple(slot_body))


def _body_state(md):
    bq = SB._authored_body_q(md)
    n = 0 if bq is None else len(bq)
    return bq, np.zeros((max(n, 1), 6)), np.zeros((max(n, 1), 3))


class TestOrientedSealKernelTwin(unittest.TestCase):
    """CPU twin of ``project_particles_oriented_seal_kernel``."""

    def _legacy_pair(self):
        margin = 7.0e-4
        legacy = S.AnalyticVesselSealConfig(
            box_min=(-0.2, -0.1, 0.0), box_max=(0.2, 0.1, 0.3), baffle_min=(0.04, -0.1, 0.0), baffle_max=(0.043, 0.1, 0.3),
            piston_body_idx=0, piston_xy_min=(-0.2, -0.1), piston_xy_max=(0.04, 0.1), piston_local_z_bottom=-0.02,
            piston_local_z_top=0.02, piston_side="top", seal_bottom=True, seal_top=False, margin=margin,
        )
        body_x, body_y = -0.08, 0.0
        prims = [
            S.SealPrimitive(kind=S.SEAL_CAVITY_BOX, pos=(0.0, 0.0, 0.15), h=(0.2, 0.1, 0.15),
                            closed=S.ALL_FACES & ~S.face_bit(2, 1), margin=margin, shell=0.01),
            S.SealPrimitive(kind=S.SEAL_SLAB, pos=(0.0415, 0.0, 0.15), h=(0.0015, 0.1, 0.15), axis=0, margin=margin),
            S.SealPrimitive(kind=S.SEAL_PISTON, body=0, h=(0.12, 0.1, 0.02), axis=2, fluid_side=-1, margin=margin,
                            foot_lo=(-0.2 - body_x, -0.1 - body_y), foot_hi=(0.04 - body_x, 0.1 - body_y), slot=0),
        ]
        cfg = S.OrientedSealConfig(prims=prims, n_slots=1, slot_body=(0,))
        body_q = np.array([[body_x, body_y, 0.2, 0.0, 0.0, 0.0, 1.0]])
        body_qd = np.array([[0.0, 0.0, -0.35, 0.0, 0.0, 0.0]])
        return legacy, cfg, body_q, body_qd

    def test_identity_configuration_matches_axis_aligned_kernel(self):
        legacy, cfg, body_q, body_qd = self._legacy_pair()
        rng = np.random.default_rng(3)
        n = 4000
        q0 = np.column_stack([rng.uniform(-0.19, 0.19, n), rng.uniform(-0.095, 0.095, n), rng.uniform(0.005, 0.17, n)])
        v = rng.normal(0.0, 0.8, (n, 3))
        dt = 1.0 / 60.0
        p = q0 + v * dt
        p[:, 2] = np.minimum(p[:, 2], 0.29)  # stay below the rim (the axis-aligned kernel has no rim)
        m = rng.uniform(0.5, 1.5, n) * 1.0e-3
        q_leg, v_leg, fz = S.project_particles_analytic_seal_cpu(p, v, m, body_q[:, :3], body_qd[:, :3], legacy, dt, prev_particle_q=q0)
        q_new, v_new, reac = S.project_particles_oriented_seal_cpu(p, v, m, body_q, body_qd, np.zeros((1, 3)), cfg, dt, prev_particle_q=q0)
        self.assertGreater(int(np.sum(np.any(q_leg != p, axis=1))), n // 10)
        np.testing.assert_allclose(q_new, q_leg, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(v_new, v_leg, rtol=0.0, atol=1.0e-12)
        self.assertAlmostEqual(reac[0, 2], fz, delta=1.0e-12 * max(1.0, abs(fz)))
        np.testing.assert_allclose(reac[0, :2], 0.0, atol=1.0e-12)

    def test_legacy_equivalent_config_roundtrip(self):
        legacy, cfg, body_q, _ = self._legacy_pair()
        back = S.legacy_equivalent_config(cfg.prims, legacy.margin, body_q)
        self.assertIsNotNone(back)
        for f in ("box_min", "box_max", "baffle_min", "baffle_max", "piston_side", "seal_bottom", "seal_top", "piston_body_idx"):
            got, want = getattr(back, f), getattr(legacy, f)
            if isinstance(want, tuple):
                np.testing.assert_allclose(got, want, atol=1.0e-12)
            else:
                self.assertEqual(got, want, f)
        np.testing.assert_allclose(back.piston_xy_min, legacy.piston_xy_min, atol=1.0e-12)
        np.testing.assert_allclose(back.piston_xy_max, legacy.piston_xy_max, atol=1.0e-12)
        tilted = dataclasses.replace(cfg.prims[0], quat_xyzw=_wxyz_to_xyzw(_quat_axis_angle_wxyz((0, 1, 0), 0.3)))
        self.assertIsNone(S.legacy_equivalent_config([tilted, *cfg.prims[1:]], legacy.margin, body_q))

    def test_rotation_covariance(self):
        _legacy, cfg, body_q, body_qd = self._legacy_pair()
        body_qd = np.array([[0.05, -0.02, -0.35, 0.3, -0.2, 0.4]])
        rng = np.random.default_rng(5)
        n = 1500
        q0 = np.column_stack([rng.uniform(-0.19, 0.19, n), rng.uniform(-0.095, 0.095, n), rng.uniform(0.005, 0.17, n)])
        v = rng.normal(0.0, 0.8, (n, 3))
        dt = 1.0 / 60.0
        p = q0 + v * dt
        m = np.full(n, 1.0e-3)
        com = np.array([[0.01, -0.02, 0.005]])
        qa, va, ra = S.project_particles_oriented_seal_cpu(p, v, m, body_q, body_qd, com, cfg, dt, prev_particle_q=q0)
        q_rot = _quat_axis_angle_wxyz((0.3, -0.5, 0.8), 1.1)
        R = _rotmat(q_rot)
        T = np.array([0.4, -0.7, 1.3])
        qx = _wxyz_to_xyzw(q_rot)

        def move_prim(pr):
            if pr.body >= 0:
                return pr
            pos = R @ np.asarray(pr.pos) + T
            return dataclasses.replace(pr, pos=tuple(pos), quat_xyzw=tuple(S._qmul(qx, pr.quat_xyzw)))

        cfg_r = S.OrientedSealConfig(prims=[move_prim(pr) for pr in cfg.prims], n_slots=1, slot_body=(0,))
        bq_r = np.concatenate([R @ body_q[0, :3] + T, S._qmul(qx, body_q[0, 3:])])[None, :]
        bqd_r = np.concatenate([R @ body_qd[0, :3], R @ body_qd[0, 3:]])[None, :]
        qb, vb, rb = S.project_particles_oriented_seal_cpu(
            p @ R.T + T, v @ R.T, m, bq_r, bqd_r, com, cfg_r, dt, prev_particle_q=q0 @ R.T + T
        )
        np.testing.assert_allclose(qb, qa @ R.T + T, atol=1.0e-9)
        np.testing.assert_allclose(vb, va @ R.T, atol=1.0e-9)
        np.testing.assert_allclose(rb[0, :3], R @ ra[0, :3], atol=1.0e-7)
        np.testing.assert_allclose(rb[0, 3:], R @ ra[0, 3:], atol=1.0e-7)

    def test_fast_kinematic_paddle_has_zero_crossings(self):
        t = 0.002
        dt = 1.0 / 60.0
        speed = 3.0 * t / dt  # sweeps three thicknesses per step
        q_tilt = _quat_axis_angle_wxyz((0.0, 1.0, 0.0), 0.35)
        prims = [S.SealPrimitive(kind=S.SEAL_SLAB, body=0, h=(0.5 * t, 0.06, 0.15), axis=0, margin=1.0e-6)]
        cfg = S.OrientedSealConfig(prims=prims)
        xs, ys, zs = np.meshgrid(np.linspace(-0.1, 0.1, 41), np.linspace(-0.05, 0.05, 6), np.linspace(-0.1, 0.1, 21), indexing="ij")
        R = _rotmat(q_tilt)
        n_dir = R[:, 0]
        q = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
        q = q[(q @ n_dir) > 0.5 * t + 1.0e-6]  # start entirely in front of the paddle
        v = np.zeros_like(q)
        x_b = np.zeros(3)
        for _step in range(40):
            body_q = np.array([[*x_b, *_wxyz_to_xyzw(q_tilt)]])
            body_qd = np.array([[*(speed * n_dir), 0.0, 0.0, 0.0]])
            p = q + v * dt
            p, v, _ = S.project_particles_oriented_seal_cpu(p, v, np.ones(len(q)), body_q, body_qd, np.zeros((1, 3)), cfg, dt, prev_particle_q=q)
            x_b = x_b + speed * n_dir * dt
            s = (p - x_b) @ n_dir
            lateral = np.abs((p - x_b) @ R[:, 1]) <= 0.06
            lateral &= np.abs((p - x_b) @ R[:, 2]) <= 0.15
            self.assertEqual(int(np.sum(lateral & (s < 0.5 * t))), 0)
            q = p
        hit = np.abs(((q - x_b) @ n_dir) - 0.5 * t) < 1.0e-5
        self.assertGreater(int(np.sum(hit)), 0)
        np.testing.assert_allclose(v[hit] @ n_dir, speed, rtol=1.0e-9)

    def test_reaction_balances_linear_and_angular_momentum(self):
        q_c = _quat_axis_angle_wxyz((1.0, 0.2, -0.4), 0.7)
        q_s = _quat_axis_angle_wxyz((0.0, 1.0, 0.0), -0.4)
        prims = [
            S.SealPrimitive(kind=S.SEAL_CAVITY_BOX, body=0, pos=(0.0, 0.0, 0.05), h=(0.1, 0.08, 0.06),
                            closed=S.ALL_FACES & ~S.face_bit(2, 1), margin=1.0e-6, shell=0.01, slot=0),
            S.SealPrimitive(kind=S.SEAL_SLAB, body=1, pos=(0.01, 0.0, 0.0), quat_xyzw=_wxyz_to_xyzw(q_s), h=(0.002, 0.05, 0.05), axis=0, margin=1.0e-6, slot=1),
            S.SealPrimitive(kind=S.SEAL_PISTON, body=2, h=(0.05, 0.05, 0.01), axis=2, fluid_side=0, margin=1.0e-6,
                            foot_lo=(-0.06, -0.06), foot_hi=(0.06, 0.06), slot=2),
        ]
        cfg = S.OrientedSealConfig(prims=prims, n_slots=3, slot_body=(0, 1, 2))
        body_q = np.array([[0.0, 0.0, 0.0, *_wxyz_to_xyzw(q_c)], [0.02, 0.01, 0.04, 0.0, 0.0, 0.0, 1.0], [-0.01, 0.0, 0.03, 0.0, 0.0, 0.0, 1.0]])
        body_qd = np.array([[0.1, -0.2, 0.05, 1.0, -2.0, 0.5], [0.3, 0.0, -0.1, 0.0, 2.5, 0.0], [0.0, 0.1, -0.4, 0.2, 0.1, -0.3]])
        com = np.array([[0.005, 0.0, 0.01], [0.0, 0.002, 0.0], [0.0, 0.0, -0.003]])
        rng = np.random.default_rng(11)
        n = 3000
        q0 = rng.uniform(-0.09, 0.09, (n, 3))
        v = rng.normal(0.0, 1.5, (n, 3))
        m = rng.uniform(0.5, 2.0, n) * 1.0e-3
        dt = 1.0 / 120.0
        p = q0 + v * dt
        p_out, v_out, reac = S.project_particles_oriented_seal_cpu(p, v, m, body_q, body_qd, com, cfg, dt, prev_particle_q=q0)
        dv = v_out - v
        self.assertGreater(int(np.sum(np.linalg.norm(dv, axis=1) > 0.0)), 50)
        np.testing.assert_allclose(np.sum(m[:, None] * dv, axis=0) + dt * reac[:, :3].sum(axis=0), 0.0, atol=1.0e-12)
        # Angular momentum about each body COM: per slot (the particle impulses of every primitive are distinct)
        frames = [S._prim_frames(pr, body_q, body_qd, com, dt) for pr in prims]
        per_slot = np.zeros((3, 6))
        q_i, v_i = p.copy(), v.copy()
        for i in range(n):
            for pr, (X_s, X_e, x_c0, x_c1, v_c, w) in zip(prims, frames):
                v_old = v_i[i].copy()
                q_i[i], v_i[i] = S._project_one_cpu(pr, q_i[i], q0[i], v_i[i], X_s, X_e, x_c1, v_c, w)
                imp = m[i] * (v_i[i] - v_old)
                per_slot[pr.slot, :3] += imp
                per_slot[pr.slot, 3:] += np.cross(q_i[i] - x_c0, imp)
        np.testing.assert_allclose(per_slot + dt * reac, 0.0, atol=1.0e-12)


class TestSealDiscovery(unittest.TestCase):
    """Discovery from neutral metadata: any-orientation cavities, slabs and pistons; activation criterion."""

    def _bore(self, gap=0.0008, axis_tilt=0.0):
        q_y90 = _quat_axis_angle_wxyz((0.0, 1.0, 0.0), 0.5 * math.pi)
        bore = _prim("hollow_cylinder", (0.0, 0.0, 0.12), {"inner_radius_m": 0.07, "height_m": 0.3, "wall_thickness_m": 0.012,
                                                            "origin_bottom": False}, quat=q_y90)
        piston = _prim("cylinder", (0.034, 0.0, 0.12), {"radius_m": 0.07 - gap, "half_length_m": 0.02}, static=False, body=0, quat=q_y90, mass=0.3)
        fluid = _fluid([((-0.146, -0.04, 0.065), (0.006, 0.04, 0.11))])
        ax = (math.cos(axis_tilt), 0.0, math.sin(axis_tilt))
        return RT.ModelMetadata(primitives=[bore, piston], fluids=[fluid], joints=[_joint("prismatic", 1, 0, ax, (-0.1, 0.02))])

    def _tilted(self, tilt=math.radians(30.0), gap=0.0008):
        q_t = _quat_axis_angle_wxyz((0.0, 1.0, 0.0), tilt)
        R = _rotmat(q_t)
        base = np.array([0.0, 0.0, 0.06])
        vessel = _prim("open_box", base, {"inner_size_m": [0.12, 0.12, 0.36], "wall_thickness_m": 0.012, "origin_bottom": True}, quat=q_t)
        p_c = base + R[:, 2] * (0.06 + 0.015)
        piston = _prim("box", p_c, {"half_extents_m": [0.06 - gap, 0.06 - gap, 0.015]}, static=False, body=0, quat=q_t, mass=0.35)
        # Lattice of seeding boxes strictly inside the tilted column above the piston
        boxes = []
        for u in np.arange(0.13, 0.25, 0.02):
            c = base + R[:, 2] * u
            boxes.append((tuple(c - 0.02), tuple(c + 0.02)))
        return RT.ModelMetadata(primitives=[vessel, piston], fluids=[_fluid(boxes)], joints=[_joint("spring_1d", 1, 0, R[:, 2])]), R, base

    def test_hollow_cylinder_bore_and_axis_piston(self):
        disc = SB.discover_seal_primitives(self._bore(), 0.016)
        kinds = [p["kind"] for p in disc["prims"]]
        self.assertEqual(kinds, [SB.CAVITY_CYL, SB.PISTON])
        pis = disc["prims"][1]
        self.assertEqual((pis["axis"], pis["fluid_side"], pis["body"]), (2, -1, 0))
        self.assertAlmostEqual(disc["piston_clearance"], 0.0008, places=9)
        self.assertTrue(disc["has_dynamic_piston"])
        self.assertTrue(SB.needs_seal(disc, 0.016))
        # A joint axis that would jam the piston in its clearance over the stroke is not a piston
        jam = SB.discover_seal_primitives(self._bore(axis_tilt=0.05), 0.016)
        self.assertNotIn(SB.PISTON, [p["kind"] for p in jam["prims"]])

    def test_tilted_open_box_and_spring_piston(self):
        md, R, _base = self._tilted()
        disc = SB.discover_seal_primitives(md, 0.016)
        self.assertEqual([p["kind"] for p in disc["prims"]], [SB.CAVITY_BOX, SB.PISTON])
        cav, pis = disc["prims"]
        np.testing.assert_allclose(cav["R"], R, atol=1.0e-12)
        self.assertEqual(cav["closed"], (1 << 6) - 1 - (1 << 5))
        self.assertEqual(pis["fluid_side"], 1)
        np.testing.assert_allclose(pis["foot_lo"], (-0.06, -0.06), atol=1.0e-12)
        np.testing.assert_allclose(pis["foot_hi"], (0.06, 0.06), atol=1.0e-12)
        self.assertIsNone(SB.legacy_seal_kwargs(disc, md))

    def test_thin_static_and_kinematic_walls_and_activation(self):
        tank = _prim("open_box", (0.0, 0.0, 0.0), {"inner_size_m": [0.42, 0.14, 0.22], "wall_thickness_m": 0.015})
        q_b = _quat_axis_angle_wxyz((0.0, 1.0, 0.0), -math.radians(35.0))
        baffle = _prim("box", (-0.05, 0.0, 0.1), {"half_extents_m": [0.001, 0.07, 0.124]}, quat=q_b)
        paddle = _prim("box", (0.12, 0.0, 0.11), {"half_extents_m": [0.001, 0.07, 0.11]}, body=0, kin=True)
        water = _fluid([((-0.2, -0.06, 0.004), (-0.1, 0.06, 0.1))])
        md = RT.ModelMetadata(primitives=[tank, baffle, paddle], fluids=[water])
        disc = SB.discover_seal_primitives(md, 0.016)
        slabs = [p for p in disc["prims"] if p["kind"] == SB.SLAB]
        self.assertEqual([(s["body"], s["axis"]) for s in slabs], [(-1, 0), (0, 0)])
        np.testing.assert_allclose(slabs[0]["R"], _rotmat(q_b), atol=1.0e-12)
        self.assertTrue(disc["thin_static_slab"])
        self.assertAlmostEqual(disc["min_feature"], 0.002)
        # A tilted static wall and a prescribed-motion wall are beyond the axis-aligned finder: oriented seal
        self.assertEqual(len(SB.novel_seal_primitives(disc)), 2)
        self.assertIsNotNone(SB.oriented_seal_discovery(md, 0.016))
        self.assertAlmostEqual(SB.seal_feature_m(md, 0.016), 0.002)
        # Legacy activation: walls below half a cell are sealed, walls at or above half a cell are not; axis-aligned
        # vessels keep the axis-aligned finder (descriptor feature = its sub-voxel clearance)
        for wall, sealed in ((0.009, True), (0.01, False), (0.02, False)):
            box = _prim("open_box", (0.0, 0.0, 0.0), {"inner_size_m": [0.2, 0.13, 0.3], "wall_thickness_m": wall})
            md_w = RT.ModelMetadata(primitives=[box], fluids=[_fluid([((-0.09, -0.06, 0.005), (0.09, 0.06, 0.12))], spacing=0.01)])
            self.assertEqual(SB.needs_seal(SB.discover_seal_primitives(md_w, 0.02), 0.02), sealed, wall)
            self.assertIsNone(SB.oriented_seal_discovery(md_w, 0.02))
            self.assertEqual(SB.seal_feature_m(md_w, 0.02), SB.estimate_subvoxel_clearance_m(md_w))
            planned = RT.plan_scene(md_w, RT.UserPreference())
            self.assertEqual(planned.plan.discretization.use_analytic_subvoxel_seal, sealed, wall)
            self.assertEqual(SB.analytic_seal_kwargs(md_w, 0.02) is not None, sealed, wall)
        # Fluid seeded above an open rim is not enclosed (no seal)
        cup = _prim("open_box", (0.0, 0.0, 0.0), {"inner_size_m": [0.2, 0.2, 0.05], "wall_thickness_m": 0.005})
        above = RT.ModelMetadata(primitives=[cup], fluids=[_fluid([((-0.05, -0.05, 0.1), (0.05, 0.05, 0.15))])])
        self.assertIsNone(SB.discover_seal_primitives(above, 0.016)["min_feature"])

    def test_compound_vessel_divider_and_piston(self):
        subs = [
            {"shape": "box", "local_pos": [0.0, 0.0, -0.018], "half_extents_m": [0.194, 0.106, 0.018]},
            {"shape": "box", "local_pos": [-0.176, 0.0, 0.17], "half_extents_m": [0.018, 0.106, 0.17]},
            {"shape": "box", "local_pos": [0.176, 0.0, 0.17], "half_extents_m": [0.018, 0.106, 0.17]},
            {"shape": "box", "local_pos": [0.0, -0.088, 0.17], "half_extents_m": [0.158, 0.018, 0.17]},
            {"shape": "box", "local_pos": [0.0, 0.088, 0.17], "half_extents_m": [0.158, 0.018, 0.17]},
            {"shape": "box", "local_pos": [0.0, 0.0, 0.205], "half_extents_m": [0.018, 0.07, 0.135]},
        ]
        vessel = _prim("compound", (0.0, 0.0, 0.0), {"sub_shapes": subs})
        piston = _prim("box", (-0.088, 0.0, 0.171), {"half_extents_m": [0.069, 0.069, 0.022]}, static=False, body=0)
        water = _fluid([((-0.153, -0.065, 0.005), (0.153, 0.065, 0.065)), ((-0.153, -0.065, 0.07), (-0.023, 0.065, 0.145))], spacing=0.01)
        md = RT.ModelMetadata(primitives=[vessel, piston], fluids=[water], joints=[_joint("prismatic", 1, 0, (0.0, 0.0, 1.0))])
        disc = SB.discover_seal_primitives(md, 0.02)
        self.assertEqual([p["kind"] for p in disc["prims"]], [SB.CAVITY_BOX, SB.SLAB, SB.PISTON])
        pis = disc["prims"][2]
        np.testing.assert_allclose(pis["foot_lo"], (-0.07, -0.07), atol=1.0e-12)
        np.testing.assert_allclose(pis["foot_hi"], (0.07, 0.07), atol=1.0e-12)
        self.assertAlmostEqual(disc["narrowest_passage"], 0.07, places=12)
        # Passage refinement of the derived recipe (used only if the scene took the oriented seal)
        self.assertAlmostEqual(MB.refined_voxel_size_m(md, 0.02, disc, piston_coupling=True), 0.07 / 4.0, places=12)
        # Axis-aligned compound vessel + vertical piston: the axis-aligned finder handles it (Phase-1 configuration),
        # and the general discovery reproduces its geometry (margins differ: legacy clamp vs float32 guard)
        self.assertEqual(SB.novel_seal_primitives(disc), [])
        self.assertIsNone(SB.oriented_seal_discovery(md, 0.02))
        legacy = SB.analytic_seal_kwargs(md, 0.02)
        kw = SB.legacy_seal_kwargs(disc, md)
        for key, val in legacy.items():
            if key == "margin":
                self.assertAlmostEqual(val, LC.SEAL_MARGIN_MAX_M)
            elif isinstance(val, tuple):
                np.testing.assert_allclose(kw[key], val, atol=1.0e-12, err_msg=key)
            else:
                self.assertEqual(kw[key], val, key)
        self.assertEqual((kw["piston_body_idx"], kw["piston_side"], kw["seal_bottom"]), (0, "top", True))
        np.testing.assert_allclose(kw["baffle_min"], (-0.018, -0.07, 0.07), atol=1.0e-12)
        np.testing.assert_allclose(kw["piston_xy_max"], (-0.018, 0.07), atol=1.0e-12)
        # The solver-side equivalent agrees with the builder-side mirror
        recs, _n, _b = SB.seal_primitive_records(disc)
        cfg = S.legacy_equivalent_config([S.SealPrimitive(**r) for r in recs], SB.seal_margin_m(), SB._authored_body_q(md))
        for key, val in kw.items():
            got = getattr(cfg, key)
            if isinstance(val, tuple):
                np.testing.assert_allclose(got, val, atol=1.0e-12)
            else:
                self.assertEqual(got, val, key)
        self.assertAlmostEqual(disc["piston_clearance"], 0.001, places=12)
        self.assertAlmostEqual(SB.seal_feature_m(md, 0.02), SB.estimate_subvoxel_clearance_m(md))

    def test_bore_and_tilted_vessel_dispatch(self):
        for md in (self._bore(), self._tilted()[0]):
            # The axis-aligned finder sees neither the horizontal bore nor the tilted vessel
            self.assertIsNone(SB.estimate_subvoxel_clearance_m(md))
            disc = SB.oriented_seal_discovery(md, 0.016)
            self.assertIsNotNone(disc)
            self.assertIsNone(SB.legacy_seal_kwargs(disc, md))
            self.assertAlmostEqual(SB.seal_feature_m(md, 0.016), 0.0008, places=9)
        # Too wide a clearance for the legacy criterion (>= half a cell): no seal, axis-aligned finder result
        wide = self._bore(gap=0.009)
        self.assertIsNone(SB.oriented_seal_discovery(wide, 0.016))
        self.assertIsNone(SB.seal_feature_m(wide, 0.016))

    def _hold_lattice(self, md, dx, steps=60, dt=1.0 / 240.0):
        disc, cfg = _config(md, dx)
        body_q, body_qd, com = _body_state(md)
        pts = []
        for lo, hi in md.fluids[0].seeding_boxes():
            g = [np.arange(lo[k] + 0.25 * dx, hi[k], 0.5 * dx) for k in range(3)]
            pts.append(np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3))
        q = np.unique(np.vstack(pts), axis=0)
        v = np.zeros_like(q)
        grav = np.array([0.0, 0.0, -9.81])
        for _ in range(steps):
            v = v + grav * dt
            p = q + v * dt
            p, v, reac = S.project_particles_oriented_seal_cpu(p, v, np.full(len(q), 1.0e-3), body_q, body_qd, com, cfg, dt, prev_particle_q=q)
            q = p
        return disc, cfg, q, reac

    def test_bore_and_tilted_vessel_hold_a_lattice(self):
        md = self._bore()
        disc, _cfg, q, reac = self._hold_lattice(md, 0.016)
        cav, pis = disc["prims"]
        x_l = (q - cav["center"]) @ cav["R"]
        self.assertTrue(np.all(np.hypot(x_l[:, 0], x_l[:, 1]) <= cav["h"][0] + 1.0e-12))
        self.assertTrue(np.all(x_l[:, 2] >= -cav["h"][2] - 1.0e-12))
        a = (q - pis["center"]) @ pis["R"][:, 2]
        self.assertTrue(np.all(a <= -pis["h"][2] + 1.0e-12))
        self.assertTrue(np.all(np.isfinite(reac)))
        md_t, R, base = self._tilted()
        disc_t, _cfg_t, q_t, reac_t = self._hold_lattice(md_t, 0.016)
        cav_t, pis_t = disc_t["prims"]
        x_t = (q_t - cav_t["center"]) @ cav_t["R"]
        self.assertTrue(np.all(np.abs(x_t[:, :2]) <= cav_t["h"][:2] + 1.0e-12))
        a_t = (q_t - pis_t["center"]) @ pis_t["R"][:, 2]
        self.assertTrue(np.all(a_t >= pis_t["h"][2] - 1.0e-12))
        # The liquid weight presses on the spring piston (+axis fluid side): reaction along -axis
        self.assertLess(float(reac_t[0, :3] @ R[:, 2]), 0.0)


class TestVolumeRecoveryAndBudgets(unittest.TestCase):
    def test_rest_packing_fraction(self):
        s = 0.01
        lattice = SimpleNamespace(particle_radius=np.full(100, 0.5 * s), particle_mass=np.full(100, 1000.0 * s**3))
        md = RT.ModelMetadata(fluids=[_fluid([((0.0, 0.0, 0.0), (0.1, 0.1, 0.01))], spacing=s, rng=(0, 100))])
        self.assertAlmostEqual(MB.rest_packing_fraction(lattice, md), 1.0, places=12)
        # Sub-box seeding: n particles of radius r carry the exact volume V -> phi = n (2r)^3 / V
        n, r, vol = 80, 0.006, 0.1 * 0.1 * 0.01
        carved = SimpleNamespace(particle_radius=np.full(n, r), particle_mass=np.full(n, 1000.0 * vol / n))
        md_c = RT.ModelMetadata(fluids=[_fluid([((0.0, 0.0, 0.0), (0.1, 0.1, 0.01))], spacing=s, rng=(0, n))])
        self.assertAlmostEqual(MB.rest_packing_fraction(carved, md_c), n * (2.0 * r) ** 3 / vol, places=12)
        self.assertEqual(MB.rest_packing_fraction(SimpleNamespace(), md_c), 1.0)

    def test_boundary_bias_mask(self):
        h = 0.016
        centers = np.array([[x, 0.0, 0.0] for x in (-0.032, -0.016, 0.0, 0.016, 0.032)])
        free = np.array([255, 255, 255, 0x0F, 255])
        slab = S.SealPrimitive(kind=S.SEAL_SLAB, pos=(0.0, 0.0, 0.0), h=(0.001, 1.0, 1.0), axis=0)
        masks, biased = S.boundary_bias_mask_cpu(centers, free, h, [slab])
        # The 2 mm wall falls between the half-cell samples (mask stays free) but crosses the centre cell
        self.assertEqual(int(masks[2]), 255)
        self.assertEqual(biased.tolist(), [False, False, True, False, False])
        # Partly solid cells without a thin seal wall are measured (no bias flag)
        _m, no_seal = S.boundary_bias_mask_cpu(centers, free, h, [])
        self.assertEqual(no_seal.tolist(), [False] * 5)
        thick = S.SealPrimitive(kind=S.SEAL_SLAB, pos=(-0.016, 0.0, 0.0), h=(0.005, 1.0, 1.0), axis=0)
        masks_t, b_t = S.boundary_bias_mask_cpu(centers, free, h, [thick])
        self.assertEqual(int(masks_t[1]), 0)  # all half-cell centers (offset 4 mm) lie inside the 10 mm wall
        self.assertEqual(b_t.tolist(), [True, True, True, False, False])  # 10 mm < 16 mm cell: thin
        # A cavity with a half-cell wall: the space behind the wall (within two cells) leaves the free mask
        cav = S.SealPrimitive(kind=S.SEAL_CAVITY_BOX, pos=(0.0, 0.0, 0.0), h=(0.02, 1.0, 1.0),
                              closed=S.ALL_FACES & ~S.face_bit(2, 1), shell=0.004)
        m_c, b_c = S.boundary_bias_mask_cpu(np.array([[0.0, 0.0, 0.0], [0.024, 0.0, 0.0], [0.04, 0.0, 0.0], [0.08, 0.0, 0.0]]),
                                            np.array([255, 255, 255, 255]), h, [cav])
        self.assertEqual(int(m_c[0]), 255)
        self.assertEqual(bin(int(m_c[1])).count("1"), 4)  # half of the cell lies behind the +x wall
        self.assertEqual(int(m_c[2]), 0)
        self.assertEqual(int(m_c[3]), 255)  # beyond the reach of the measurement kernels
        self.assertFalse(np.any(b_c))

    def test_legacy_mpm_and_coupling_recipes(self):
        tank = RT.ModelMetadata(fluids=[_fluid([((-0.1, -0.1, 0.0), (0.1, 0.1, 0.2))], spacing=0.01)])
        rec = MB.mpm_recipe(tank, RT.UserPreference(max_iters=10), 0.05)
        self.assertEqual(rec["tolerance"], LC.MPM_TOLERANCE)
        self.assertEqual(rec["max_iterations"], min(LC.MPM_MAX_ITERATIONS_CAP, max(LC.MPM_MIN_ITERATIONS, 10 * LC.MPM_ITERATIONS_PER_BUDGET_ITER)))
        cb = M["coupled_builder"]
        coupling = SimpleNamespace(initial_substeps_M=1, mpm_stride=1, extrap_beta=0.0)

        def plan(seal):
            return SimpleNamespace(discretization=SimpleNamespace(use_analytic_subvoxel_seal=seal), coupling=coupling)

        def desc(n):
            return SimpleNamespace(num_articulations=0, num_particles=n, impedance_ratio_Z=3.0)

        large = cb.rigid_mpm_recipe(desc(LC.MPM_LARGE_FSI_PARTICLE_THRESHOLD), plan(False))
        self.assertTrue(large["large_fsi"])
        self.assertEqual((large["coupling"]["mpm_stride"], large["coupling"]["extrap_beta"]), (LC.LARGE_FSI_MPM_STRIDE, LC.LARGE_FSI_EXTRAP_BETA))
        small = cb.rigid_mpm_recipe(desc(LC.MPM_LARGE_FSI_PARTICLE_THRESHOLD - 1), plan(False))
        self.assertFalse(small["large_fsi"])
        sealed = cb.rigid_mpm_recipe(desc(LC.MPM_LARGE_FSI_PARTICLE_THRESHOLD), plan(True))
        self.assertFalse(sealed["large_fsi"])
        self.assertEqual((sealed["coupling"]["mpm_stride"], sealed["coupling"]["initial_substeps"]), (1, LC.SEAL_COUPLING_MIN_SUBSTEPS))
        self.assertEqual(sealed["coupling"]["added_mass_omega"], LC.SEAL_ADDED_MASS_OMEGA_HIGH_Z)

    def test_oriented_seal_derived_recipe(self):
        tank = RT.ModelMetadata(fluids=[_fluid([((-0.1, -0.1, 0.0), (0.1, 0.1, 0.2))], spacing=0.01)])
        pref = RT.UserPreference()
        dt = 1.0 / 240.0
        desc = SimpleNamespace(impedance_ratio_Z=20.0)
        gs = MB.pressure_iteration_budget(tank, pref, 0.02, dt, desc=desc)
        self.assertAlmostEqual(gs["tolerance"], pref.conservation_tol / 20.0)
        v_ref = math.sqrt(2.0 * 9.81 * 0.2)
        r0 = min(1.0, v_ref * dt / 0.02)
        n = 0.2 / 0.02
        self.assertEqual(gs["max_iterations"], math.ceil(0.5 * (2.0 * n / math.pi) * math.log(2.0 * r0 / gs["tolerance"])))
        piston = MB.pressure_iteration_budget(tank, pref, 0.02, dt, desc=desc, confined_piston=True)
        self.assertEqual(piston["max_iterations"], math.ceil(0.5 * (2.0 * n / math.pi) * math.sqrt(21.0) * math.log(2.0 * r0 / gs["tolerance"])))
        scaled = MB.pressure_iteration_budget(tank, dataclasses.replace(pref, iteration_scale=2.0), 0.02, dt, desc=desc)
        self.assertEqual(scaled["max_iterations"], 2 * gs["max_iterations"])
        # The bore scene (oriented seal, dynamic piston): refined grid, derived budget, uncapped recovery time
        md = TestSealDiscovery._bore(None)
        disc = SB.oriented_seal_discovery(md, 0.016)
        self.assertIsNotNone(disc)
        rec = MB.oriented_seal_mpm_recipe(md, pref, 0.05, disc, desc=desc, piston_coupling=True)
        dx = MB.refined_voxel_size_m(md, MB.voxel_size_m(md, pref), disc, piston_coupling=True)
        budget = MB.pressure_iteration_budget(md, pref, dx, float(pref.substep_dt_s), desc=desc, confined_piston=True)
        self.assertEqual((rec["voxel_size"], rec["tolerance"], rec["max_iterations"]), (dx, budget["tolerance"], budget["max_iterations"]))
        self.assertEqual(rec["volume_recovery_time"], MB.mpm_recipe(md, pref, 0.05)["volume_recovery_time"])
        # Without overrides the recipe is the legacy one
        legacy = MB.mpm_recipe(md, pref, 0.05)
        self.assertEqual((legacy["tolerance"], legacy["voxel_size"]), (LC.MPM_TOLERANCE, MB.voxel_size_m(md, pref)))

    def test_registry_kept_constants_and_no_identifiers(self):
        reg = LC.registry()
        # Stage 3.3 could not retire these without regressions: legacy values in category "3.3", flagged in the note
        for name in ("MPM_LARGE_FSI_PARTICLE_THRESHOLD", "SEAL_VOLUME_RECOVERY_TARGET", "LARGE_FSI_VOLUME_RECOVERY_TARGET",
                     "SEAL_MARGIN_MIN_M", "SEAL_SUBVOXEL_FRACTION", "MPM_TOLERANCE", "MPM_MIN_ITERATIONS", "SEAL_VOXEL_SIZE_MAX_M",
                     "MPM_BAFFLE_VOXEL_FLOOR_M", "RIGID_MPM_MAX_ITERATIONS", "SEAL_RIGID_GAP_MAX_M"):
            self.assertEqual(reg[name].retire_in, "3.3", name)
            self.assertTrue(reg[name].note.endswith(LC._KEPT_33), name)
        self.assertEqual((LC.SEAL_VOLUME_RECOVERY_TARGET, LC.LARGE_FSI_VOLUME_RECOVERY_TARGET, LC.SEAL_SUBVOXEL_FRACTION), (0.91, 0.96, 0.5))
        self.assertEqual(reg["SEAL_RESOLUTION_VOXELS"].retire_in, LC.NON_RETIRING)
        self.assertEqual(LC.NON_RETIRING, "keep")
        for k, v in reg.items():
            self.assertIn(v.retire_in, LC.CATEGORIES, k)
            if v.retire_in == LC.NON_RETIRING:
                self.assertTrue(v.justification, k)
        pattern = re.compile(r"\bM[0-6]-\d\d\b|\bG-\d\d\b")
        for rel in ("solvers/implicit_mpm/analytic_sdf_seal.py", "solvers/implicit_mpm/seal_kernels.py",
                    "solvers/implicit_mpm/density_measurement.py", "runtime/builders/seal_builder.py"):
            self.assertIsNone(pattern.search((SRC_ROOT / rel).read_text()), rel)

    def test_seal_margin_is_float32_guard(self):
        self.assertAlmostEqual(SB.seal_margin_m(), 2.0 * float(np.spacing(np.float32(LC.MPM_DOMAIN_MAX_COORD_M))))


if __name__ == "__main__":
    unittest.main()
