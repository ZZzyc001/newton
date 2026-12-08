# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSim v1.3 P1.4 CPU tests: Agent exports, snapshots / forks and error attribution of ``WillSimEngine`` (no Warp).

A NumPy toy model and solver stand in for Newton: their arrays mimic ``wp.array`` (``numpy()`` / ``assign()``, every
host read counted) and the solver keeps internal state (a persistent warm-start array, a step counter and a NumPy
history) so that a restore which missed solver internals would diverge. The real engine, recorder, snapshot and
validation code runs unchanged.
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "_src"
PKG = "_v13_agent_root"


def _load_runtime():
    for name, path in ((PKG, SRC), (f"{PKG}.solvers", SRC / "solvers"), (f"{PKG}.solvers.coupled", SRC / "solvers" / "coupled")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    return importlib.import_module(f"{PKG}.runtime")


RT = _load_runtime()
READS = {"n": 0}


class HostArray:
    """``wp.array`` stand-in: ``numpy()`` counts a host read (a device sync on GPU)."""

    def __init__(self, a):
        self._a = np.array(a, copy=True)

    def numpy(self):
        READS["n"] += 1
        return self._a

    def assign(self, v):
        self._a[...] = np.asarray(v, dtype=self._a.dtype)

    @property
    def shape(self):
        return self._a.shape

    def __len__(self):
        return len(self._a)


class ToyState:
    def __init__(self, model):
        self.particle_q = HostArray(model.particle_q._a)
        self.particle_qd = HostArray(model.particle_qd._a)
        self.body_q = HostArray(model.body_q._a)
        self.body_qd = HostArray(model.body_qd._a)

    def clear_forces(self):
        pass


class ToyModel:
    def __init__(self, n=40, seed=0):
        rng = np.random.default_rng(seed)
        self.device = "cpu"
        self.particle_count = n
        self.body_count = 1
        q = np.column_stack([rng.uniform(-0.05, 0.05, n), rng.uniform(-0.05, 0.05, n), rng.uniform(0.02, 0.2, n)])
        self.particle_q = HostArray(q.astype(np.float32))
        self.particle_qd = HostArray(np.zeros((n, 3), np.float32))
        self.particle_mass = HostArray(np.full(n, 1.0e-3, np.float32))
        self.particle_flags = HostArray(np.ones(n, np.int32))
        self.particle_drag = HostArray(np.full(n, 0.5, np.float32))
        self.body_q = HostArray(np.array([[0.3, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0]], np.float32))
        self.body_qd = HostArray(np.zeros((1, 6), np.float32))
        self.body_mass = HostArray(np.array([2.0], np.float32))
        self.notified = []

    def state(self):
        return ToyState(self)

    def control(self):
        return types.SimpleNamespace()

    def get_attribute_update_flags(self, name):
        return 1 << 3


class ToySolver:
    """Particles and one body falling onto an inelastic floor; internal warm start, counter and history."""

    def __init__(self, model):
        self.model = model
        self.lam = HostArray(np.zeros(model.particle_count, np.float32))  # persistent warm start
        self.counter = 0
        self.hist = np.zeros(4)
        self.fail_at = None

    def notify_model_changed(self, flags):
        self.model.notified.append(int(flags))

    def step(self, s_in, s_out, control, contacts, dt):
        self.counter += 1
        if self.fail_at is not None and self.counter >= self.fail_at:
            raise FloatingPointError("toy solver produced nan velocities")
        g = np.array([0.0, 0.0, -9.81], np.float32)
        q, v = s_in.particle_q._a.copy(), s_in.particle_qd._a.copy()
        drag = self.model.particle_drag._a[:, None]
        # the warm start (and the history) feed back into the dynamics: a restore must bring them back
        v = v + dt * (g - drag * v) + 1.0e-3 * self.lam._a[:, None] * np.array([0.0, 0.0, 1.0], np.float32)
        q = q + dt * v
        hit = q[:, 2] < 0.0
        q[hit, 2] = 0.0
        v[hit, 2] = 0.0
        self.lam._a[:] = np.where(hit, self.lam._a + 1.0, 0.5 * self.lam._a)
        self.hist = np.roll(self.hist, 1)
        self.hist[0] = float(np.mean(q[:, 2]))
        s_out.particle_q._a[:] = q
        s_out.particle_qd._a[:] = v
        bq, bv = s_in.body_q._a.copy(), s_in.body_qd._a.copy()
        bv[0, 2] += dt * -9.81
        bq[0, 2] += dt * bv[0, 2]
        if bq[0, 2] < 0.05:
            bq[0, 2] = 0.05
            bv[0, 2] = 0.0
        s_out.body_q._a[:] = bq
        s_out.body_qd._a[:] = bv


def _liquid(rng=(0, 40), density=1000.0, lo=(-0.1, -0.1, 0.0), hi=(0.1, 0.1, 0.2)):
    return RT.FluidEntityMeta(
        kind="liquid", particle_range=rng, particle_spacing_m=0.01, density_kg_m3=density, viscosity_pa_s=1.0e-3,
        friction_angle_deg=0.0, cohesion_pa=0.0, init_box_min=lo, init_box_max=hi, params={},
    )


def _container():
    return RT.PrimitiveMeta(
        kind="open_box", body_index=-1, pos=(0.0, 0.0, 0.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        dims={"inner_size_m": [0.12, 0.12, 0.3], "wall_thickness_m": 0.01, "origin_bottom": True}, is_static=True,
        is_kinematic=False, mu=0.3, restitution=0.0,
    )


def _md(fluids=None, primitives=None, deformables=None, particles=40):
    return RT.ModelMetadata(
        num_worlds=1, bodies_per_world=1, particles_per_world=particles, gravity=(0.0, 0.0, -9.81),
        primitives=list(primitives if primitives is not None else [_container()]),
        deformables=list(deformables or []), fluids=list(fluids if fluids is not None else [_liquid()]), springs=[],
        joints=[], kinematic_bodies=[], world_initial_overrides={}, aux_models={}, declared_media=("rigid", "fluid"),
        num_actuators=0,
    )


class ToyEngine(RT.WillSimEngine):
    def _instantiate(self):
        return ToySolver(self.model), None


def make_engine(exports=None, seed=0, md=None):
    return ToyEngine(ToyModel(seed=seed), RT.UserPreference(), md or _md(), exports=exports)


def all_on(**kw):
    return RT.ExportOptions(event_timeline=True, dynamics_curves=True, spatial_hotspots=True, time_breakdown=True,
                            trajectory_4d=True, **kw)


def state_vec(e):
    s = e.state_0
    return np.concatenate([s.particle_q._a.ravel(), s.particle_qd._a.ravel(), s.body_q._a.ravel(), e.solver.lam._a])


class TestExports(unittest.TestCase):
    def test_all_off_is_identical_and_reads_nothing(self):
        base, rec = make_engine(), make_engine(exports=all_on())
        base.start()
        rec.start()
        READS["n"] = 0
        for _ in range(30):
            base.step(4)
        self.assertEqual(READS["n"], 0, "an engine without exports must not read device arrays")
        for _ in range(30):
            rec.step(4)
        self.assertGreater(READS["n"], 0)
        np.testing.assert_array_equal(state_vec(base), state_vec(rec))
        self.assertEqual(base.export_report(), {})

    def test_each_export_switches_independently_and_serializes(self):
        keys = {"event_timeline": "event_timeline", "dynamics_curves": "dynamics_curves",
                "spatial_hotspots": "spatial_hotspots", "time_breakdown": "time_breakdown_ms", "trajectory_4d": "trajectory_4d"}
        for flag, key in keys.items():
            e = make_engine(exports=RT.ExportOptions(**{flag: True}))
            for _ in range(20):
                e.step(4)
            rep = e.export_report()
            json.loads(json.dumps(rep))
            present = {k for k in keys.values() if k in rep}
            self.assertEqual(present, {key}, flag)

    def test_events_curves_hotspots_and_trajectory(self):
        e = make_engine(exports=all_on(trajectory_max_particles=10))
        for _ in range(90):
            e.step(4)
        rep = e.export_report()
        events = rep["event_timeline"]
        self.assertEqual([x["t_s"] for x in events], sorted(x["t_s"] for x in events))
        names = {(x["event"], x["entity"]) for x in events}
        self.assertIn(("first_contact", "body[0]"), names)  # the body lands on the floor
        self.assertIn(("comes_to_rest", "scene"), names)
        cont = rep["dynamics_curves"]["curves"]["continua"]["continuum[0]"]
        self.assertEqual(len(cont["com"]), len(rep["dynamics_curves"]["curves"]["t"]))
        self.assertAlmostEqual(cont["volume_m3"][0], 40 * 1.0e-3 / 1000.0, delta=1e-9)  # float32 masses
        self.assertLess(cont["z_p95"][-1], cont["z_p95"][0])  # it fell
        self.assertIn("body[0].support_N", rep["dynamics_curves"]["summary"])
        self.assertIn("max_contact_slip_m_s", rep["spatial_hotspots"])
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "traj.npz")
            traj = e.export_trajectory(p)
            with np.load(p) as z:
                self.assertEqual(z["t"].shape[0], rep["trajectory_4d"]["frames"])
                self.assertEqual(z["continuum[0]/q"].shape[1], 10)
                np.testing.assert_array_equal(z["body_q"], traj["body_q"])

    def test_overflow_event_from_the_container(self):
        # particles start above the open box and spill beside it
        md = _md(primitives=[RT.PrimitiveMeta(
            kind="open_box", body_index=-1, pos=(0.08, 0.0, 0.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            dims={"inner_size_m": [0.2, 0.2, 0.3], "origin_bottom": True}, is_static=True, is_kinematic=False, mu=0.3,
            restitution=0.0)])
        e = make_engine(exports=RT.ExportOptions(event_timeline=True), md=md)
        e.model.particle_qd.assign(np.tile(np.array([-1.0, 0.0, 0.0], np.float32), (40, 1)))
        e.start()
        e.state_0.particle_qd.assign(e.model.particle_qd._a)
        for _ in range(30):
            e.step(4)
        self.assertIn("overflow", {x["event"] for x in e.export_report()["event_timeline"]})


class TestSnapshots(unittest.TestCase):
    def _run(self, e, frames):
        for _ in range(frames):
            e.step(4)
        return state_vec(e)

    def test_restore_then_rerun_equals_continuous_run(self):
        e = make_engine()
        self._run(e, 10)
        snap = e.save_snapshot()
        cont = self._run(e, 15)
        counter, hist = e.solver.counter, e.solver.hist.copy()
        rep = e.restore_snapshot(snap)
        self.assertFalse([k for k in rep["skipped"] if "solver" in k])
        self.assertEqual(e.sim_time, snap.sim_time)
        rerun = self._run(e, 15)
        np.testing.assert_array_equal(cont, rerun)
        self.assertEqual(e.solver.counter, counter)
        np.testing.assert_array_equal(e.solver.hist, hist)

    def test_restore_brings_back_solver_internals(self):
        e = make_engine()
        self._run(e, 10)
        snap = e.save_snapshot()
        self.assertTrue(any(k.endswith(".lam") for k in snap.arrays))
        self.assertTrue(any(k.endswith(".hist") for k in snap.host_values))
        self._run(e, 5)
        e.solver.lam.assign(np.full(40, 99.0, np.float32))
        e.restore_snapshot(snap)
        np.testing.assert_array_equal(e.solver.lam._a, snap.arrays[next(k for k in snap.arrays if k.endswith(".lam"))])

    def test_fork_with_override_differs_and_same_value_reproduces(self):
        e = make_engine()
        self._run(e, 10)
        snap = e.save_snapshot()
        ref = self._run(e, 15)
        out = e.fork_from_snapshot(snap, {"model.particle_drag": 5.0})
        self.assertEqual(out["model_overrides"], ["particle_drag"])
        self.assertEqual(e.model.notified[-1], 1 << 3)
        forked = self._run(e, 15)
        self.assertGreater(float(np.max(np.abs(forked - ref))), 1e-6)
        e.fork_from_snapshot(snap, {"model.particle_drag": 0.5})
        np.testing.assert_array_equal(self._run(e, 15), ref)
        with self.assertRaises(KeyError):
            e.fork_from_snapshot(snap, {"solver.iterations": 3})

    def test_fork_with_preference_override_rebuilds(self):
        e = make_engine()
        self._run(e, 6)
        snap = e.save_snapshot()
        out = e.fork_from_snapshot(snap, {"preference.max_iters": 3})
        self.assertEqual(out["preference_overrides"], ["max_iters"])
        self.assertEqual(e.preference.max_iters, 3)
        self.assertEqual(e.sim_time, snap.sim_time)
        self._run(e, 3)

    def test_npz_and_json_roundtrip(self):
        e = make_engine()
        self._run(e, 8)
        snap = e.save_snapshot()
        ref = self._run(e, 10)
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "snap.npz")
            snap.save(p)
            loaded = RT.EngineSnapshot.load(p)
        json.loads(json.dumps(loaded.manifest()))
        self.assertEqual(set(loaded.arrays), set(snap.arrays))
        e.restore_snapshot(loaded)
        np.testing.assert_array_equal(self._run(e, 10), ref)

    def test_backend_mismatch_is_refused(self):
        e = make_engine()
        snap = e.save_snapshot()
        snap.backend = "steel"
        with self.assertRaises(ValueError):
            e.restore_snapshot(snap)


class TestErrorAttribution(unittest.TestCase):
    def test_clean_run_is_none(self):
        e = make_engine()
        e.step(4)
        self.assertEqual(e.diagnostics_report()["error_source"], "none")

    def test_unit_conflict_is_a_scene_error(self):
        with self.assertRaises(RT.SceneValidationError) as ctx:
            make_engine(md=_md(fluids=[_liquid(density=1.0)]))
        self.assertEqual(ctx.exception.error_source, "scene_or_param_error")
        issue = ctx.exception.issues[0]
        self.assertEqual((issue.entity, issue.field), ("fluid[0]", "density_kg_m3"))
        self.assertIn("unit conflict", issue.reason)
        self.assertTrue(issue.fix)

    def test_missing_and_invalid_fields(self):
        sphere = RT.PrimitiveMeta(kind="sphere", body_index=0, pos=(0.0, 0.0, 0.5), quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                                  dims={"radius_m": 0.05}, is_static=False, is_kinematic=False, mu=-0.1,
                                  restitution=1.5, mass_kg=None, density_kg_m3=None)
        solid = RT.DeformableEntityMeta(
            kind="volumetric", particle_range=(0, 0), tris=None, tets=None, hexes=None, pinned=None, youngs_modulus_pa=-1.0,
            poissons_ratio=0.5, density_kg_m3=1000.0, damping_ratio=0.0, thickness_m=0.0, mu=0.5, self_collision=False,
            params={}, geometry="box", pos=(0.0, 0.0, 0.0))
        issues = RT.validate_metadata(_md(primitives=[sphere], deformables=[solid], fluids=[_liquid(rng=(0, 0))]))
        fields = {(i.entity.split("(")[0], i.field) for i in issues if i.severity == "error"}
        self.assertTrue({("primitive[0]", "mass_kg"), ("primitive[0]", "mu"), ("primitive[0]", "restitution"),
                         ("deformable[0]", "youngs_modulus_pa"), ("deformable[0]", "poissons_ratio"),
                         ("fluid[0]", "particle_range")} <= fields, fields)

    def test_severe_initial_penetration(self):
        def sph(x, r=0.05):
            return RT.PrimitiveMeta(kind="sphere", body_index=0, pos=(x, 0.0, 0.5), quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                                    dims={"radius_m": r}, is_static=False, is_kinematic=False, mu=0.5, restitution=0.0,
                                    mass_kg=1.0)
        plane = RT.PrimitiveMeta(kind="plane", body_index=-1, pos=(0.0, 0.0, 0.48), quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                                 dims={"normal": [0.0, 0.0, 1.0]}, is_static=True, is_kinematic=False, mu=0.5, restitution=0.0)
        bad = [i for i in RT.validate_metadata(_md(primitives=[sph(0.0), sph(0.03)])) if i.severity == "error"]
        self.assertTrue(any("severe initial penetration" in i.reason for i in bad))
        touching = [i for i in RT.validate_metadata(_md(primitives=[sph(0.0), sph(0.1)])) if i.severity == "error"]
        self.assertEqual(touching, [])
        sunk = [i for i in RT.validate_metadata(_md(primitives=[sph(0.0), plane])) if i.severity == "error"]
        self.assertTrue(any("plane" in i.reason for i in sunk))

    def test_unsupported_channel(self):
        solid = RT.DeformableEntityMeta(
            kind="volumetric", particle_range=(0, 0), tris=None, tets=None, hexes=None, pinned=None, youngs_modulus_pa=5e4,
            poissons_ratio=0.3, density_kg_m3=1000.0, damping_ratio=0.0, thickness_m=0.0, mu=0.5, self_collision=False,
            params={}, geometry="box", pos=(0.0, 0.0, 0.5))
        with self.assertRaises(RT.UnsupportedChannelError) as ctx:
            make_engine(md=_md(deformables=[solid]))
        self.assertEqual(ctx.exception.error_source, "unsupported_channel")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_solver_crash_is_internal(self):
        e = make_engine()
        e.solver.fail_at = 3
        with self.assertRaises(FloatingPointError):
            for _ in range(5):
                e.step(1)
        rep = e.diagnostics_report()
        self.assertEqual(rep["error_source"], "solver_internal_error")
        self.assertIn("nan", rep["error_detail"]["error"])


if __name__ == "__main__":
    unittest.main()
