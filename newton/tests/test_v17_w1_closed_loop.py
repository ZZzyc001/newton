# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""v1.7 W1: closed kinematic loops on the WillSim MuJoCo route (``rigid_builder.closed_loop_recipe``).

A planar four-bar (crank, coupler, rocker; loop closed by a MuJoCo CONNECT equality) is driven from rest by a
velocity servo whose ``h kv`` is ~26x the crank inertia, so the crank reaches its target speed in one step.

- With the recipe (discrete step map, equality rows solved in the effective metric ``M - h df/dv``) the loop stays
  closed through the start; with Newton's default (implicitfast: rows solved with ``M``, damping applied after) the
  first steps open it by several percent of the coupler length.
- The derived equality reference ``tc = h / sqrt(d_max)``, ``zeta = 1`` sits on the discrete resolvability bound
  ``h^2 k d_max = 1`` and lowers the steady loop drift against MuJoCo's default reference under the same step map.
- A model without a loop closure is built exactly as before (bitwise identical trajectory).
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import warp as wp

    import newton
    from newton._src.runtime import UserPreference
    from newton._src.runtime.builders import rigid_builder

    try:
        import mujoco  # noqa: F401
        import mujoco_warp  # noqa: F401

        _HAVE_MJ = True
    except ImportError:
        _HAVE_MJ = False
except ImportError:  # pragma: no cover
    wp = None
    _HAVE_MJ = False

H = 1.0 / 240.0
L0, L1, L2, L3 = 0.30, 0.08, 0.25, 0.18
MASS = 0.15
HALF_T = 0.008
OMEGA = 4.0 * math.pi
KV = 2.0
THETA0 = 0.5
Y_LAYERS = (0.0, 0.02, 0.04)


def _fourbar_points():
    oa = np.array([0.0, 0.5])
    ob = np.array([L0, 0.5])
    pa = oa + L1 * np.array([math.cos(THETA0), math.sin(THETA0)])
    d = ob - pa
    dist = float(np.linalg.norm(d))
    a = (L2 * L2 - L3 * L3 + dist * dist) / (2.0 * dist)
    hgt = math.sqrt(max(L2 * L2 - a * a, 0.0))
    mid = pa + a * d / dist
    pb = mid + hgt * np.array([-d[1], d[0]]) / dist
    return oa, ob, pa, pb


def _quat_y(angle):
    return wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(angle))


def _link(b, p0, p1, y, length):
    c = 0.5 * (p0 + p1)
    phi = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    q = _quat_y(-phi)
    body = b.add_link(xform=wp.transform(wp.vec3(float(c[0]), y, float(c[1])), q))
    vol = length * (2.0 * HALF_T) ** 2
    cfg = newton.ModelBuilder.ShapeConfig(density=MASS / vol)
    b.add_shape_box(body, hx=0.5 * length, hy=HALF_T, hz=HALF_T, cfg=cfg)
    return body, np.array([c[0], y, c[1]]), q


def _rel(q, p, a_w):
    return wp.quat_rotate_inv(q, wp.vec3(*(np.asarray(a_w) - p).tolist()))


def _build_fourbar(closed=True):
    """Planar four-bar from rest; returns (model, loop anchor in coupler frame, in rocker frame)."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    oa, ob, pa, pb = _fourbar_points()
    yc, yp, yr = Y_LAYERS
    crank, p_c, q_c = _link(b, oa, pa, yc, L1)
    coup, p_p, q_p = _link(b, pa, pb, yp, L2)
    rock, p_r, q_r = _link(b, ob, pb, yr, L3)
    axis = wp.vec3(0.0, 1.0, 0.0)
    a_oa = np.array([oa[0], yc, oa[1]])
    j0 = b.add_joint_revolute(
        parent=-1, child=crank, parent_xform=wp.transform(wp.vec3(*a_oa.tolist()), wp.quat_identity()),
        child_xform=wp.transform(_rel(q_c, p_c, a_oa), wp.quat_inverse(q_c)), axis=axis, target_ke=0.0, target_kd=KV,
        target_qd=OMEGA, actuator_mode=newton.JointTargetMode.VELOCITY, damping=0.01,
    )
    a_pa = np.array([pa[0], 0.5 * (yc + yp), pa[1]])
    j1 = b.add_joint_revolute(
        parent=crank, child=coup, parent_xform=wp.transform(_rel(q_c, p_c, a_pa), wp.quat_inverse(q_c)),
        child_xform=wp.transform(_rel(q_p, p_p, a_pa), wp.quat_inverse(q_p)), axis=axis, damping=0.01,
    )
    a_ob = np.array([ob[0], yr, ob[1]])
    j2 = b.add_joint_revolute(
        parent=-1, child=rock, parent_xform=wp.transform(wp.vec3(*a_ob.tolist()), wp.quat_identity()),
        child_xform=wp.transform(_rel(q_r, p_r, a_ob), wp.quat_inverse(q_r)), axis=axis, damping=0.01,
    )
    b.add_articulation([j0, j1])
    b.add_articulation([j2])
    a_pb = np.array([pb[0], 0.5 * (yp + yr), pb[1]])
    anc_c = np.array(_rel(q_p, p_p, a_pb))
    anc_r = np.array(_rel(q_r, p_r, a_pb))
    if closed:
        newton.solvers.mujoco.add_equality_connect(b, coup, rock, anchor=wp.vec3(*anc_c.tolist()))
    return b.finalize(device="cpu"), anc_c, anc_r


def _engine(model, closed):
    joints = [SimpleNamespace(is_loop_closure=False, limit_solref=None) for _ in range(3)]
    if closed:
        joints.append(SimpleNamespace(is_loop_closure=True, limit_solref=None))
    md = SimpleNamespace(primitives=[None, None, None], num_worlds=1, joints=joints)
    return SimpleNamespace(model=model, metadata=md, preference=UserPreference(max_iters=10, substep_dt_s=H),
                           mujoco_cfg=None)


def _run(model, solver, steps, anc_c=None, anc_r=None):
    s0, s1 = model.state(), model.state()
    ctrl = model.control()
    seps, qs = [], []
    for _ in range(steps):
        solver.step(s0, s1, ctrl, None, H)
        s0, s1 = s1, s0
        bq = s0.body_q.numpy().astype(np.float64)
        qs.append(bq.copy())
        if anc_c is not None:
            def world(i, a):
                p, q = bq[i, :3], bq[i, 3:]
                v = np.asarray(a, dtype=np.float64)
                t = 2.0 * np.cross(q[:3], v)
                return p + v + q[3] * t + np.cross(q[:3], t)
            seps.append(float(np.linalg.norm(world(1, anc_c) - world(2, anc_r))))
    return np.asarray(seps), np.asarray(qs)


@unittest.skipUnless(wp is not None, "warp / newton not importable")
class TestClosedLoopRecipe(unittest.TestCase):
    def test_recipe_only_for_loop_closures(self):
        pref = UserPreference(substep_dt_s=H)
        open_md = SimpleNamespace(joints=[SimpleNamespace(is_loop_closure=False)])
        self.assertIsNone(rigid_builder.closed_loop_recipe(open_md, pref))
        self.assertIsNone(rigid_builder.closed_loop_recipe(SimpleNamespace(joints=[]), pref))
        loop = rigid_builder.closed_loop_recipe(SimpleNamespace(joints=[SimpleNamespace(is_loop_closure=True)]), pref)
        self.assertEqual(loop["integrator"], "discrete")
        self.assertEqual(loop["eq_timeconst_h"], H)
        self.assertEqual(loop["eq_dampratio"], 1.0)


@unittest.skipUnless(wp is not None and _HAVE_MJ, "mujoco / mujoco_warp not available")
class TestClosedLoopFourBar(unittest.TestCase):
    STEPS_START = 24  # 0.1 s: the servo start and the first quarter revolution

    def test_loop_stays_closed_through_servo_start(self):
        model, anc_c, anc_r = _build_fourbar()
        eng = _engine(model, True)
        solver, _ = rigid_builder.instantiate_mujoco(eng)
        seps, _ = _run(model, solver, self.STEPS_START, anc_c, anc_r)
        self.assertLess(seps.max() / L2, 0.01, seps.max())
        self.assertEqual(int(solver.mjw_model.opt.integrator), int(mujoco.mjtIntegrator.mjINT_DISCRETE))
        # Newton's default construction (implicitfast) opens the loop at the servo start
        model_d, _, _ = _build_fourbar()
        solver_d = newton.solvers.SolverMuJoCo(model_d, iterations=10, ls_iterations=20, use_mujoco_contacts=True)
        seps_d, _ = _run(model_d, solver_d, self.STEPS_START, anc_c, anc_r)
        self.assertGreater(seps_d.max() / L2, 0.05, seps_d.max())

    def test_equality_reference_on_discrete_bound(self):
        model, anc_c, anc_r = _build_fourbar()
        solver, _ = rigid_builder.instantiate_mujoco(_engine(model, True))
        # Under the same step map, the derived reference halves (at least) the steady loop drift of MuJoCo's default
        steps = 240
        seps, _ = _run(model, solver, steps, anc_c, anc_r)
        model_d, _, _ = _build_fourbar()
        solver_d = newton.solvers.SolverMuJoCo(model_d, iterations=10, ls_iterations=20, use_mujoco_contacts=True,
                                               integrator="discrete")
        seps_d, _ = _run(model_d, solver_d, steps, anc_c, anc_r)
        tail = slice(steps // 2, steps)
        self.assertLess(seps[tail].mean(), 0.5 * seps_d[tail].mean(), (seps[tail].mean(), seps_d[tail].mean()))
        # The rows sit on the bound: tc = h / sqrt(d_max), zeta = 1, i.e. h^2 k d_max = 1
        sr = solver.mjw_model.eq_solref.numpy().reshape(-1, 2).astype(np.float64)
        dmax = np.clip(solver.mjw_model.eq_solimp.numpy().reshape(-1, 5)[:, 1].astype(np.float64), mujoco.mjMINIMP,
                       mujoco.mjMAXIMP)
        np.testing.assert_allclose(sr[:, 0], H / np.sqrt(dmax), rtol=1e-6)
        np.testing.assert_array_equal(sr[:, 1], 1.0)
        k = 1.0 / (dmax**2 * sr[:, 0] ** 2 * sr[:, 1] ** 2)
        np.testing.assert_allclose(H * H * k * dmax, 1.0, rtol=1e-5)

    def test_open_chain_built_as_before(self):
        model, _, _ = _build_fourbar(closed=False)
        eng = _engine(model, False)
        solver, _ = rigid_builder.instantiate_mujoco(eng)
        self.assertNotIn("closed_loop", eng.mujoco_cfg)
        self.assertEqual(int(solver.mjw_model.opt.integrator), int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST))
        _, qs = _run(model, solver, 12)
        model_d, _, _ = _build_fourbar(closed=False)
        mjc = eng.mujoco_cfg
        solver_d = rigid_builder.configure_mujoco_guards(newton.solvers.SolverMuJoCo(
            model_d, iterations=mjc["iterations"], ls_iterations=mjc["ls_iterations"],
            use_mujoco_contacts=mjc["use_mujoco_contacts"], njmax=mjc["njmax"], nconmax=mjc["nconmax"]))
        _, qs_d = _run(model_d, solver_d, 12)
        np.testing.assert_array_equal(qs, qs_d)


if __name__ == "__main__":
    unittest.main()
