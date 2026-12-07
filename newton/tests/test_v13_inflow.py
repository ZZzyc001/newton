# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSim v1.3 P1.1 CPU tests: continuous inflow emitter (no Warp; the module is loaded with a kernel stub).

The shipped pure-Python schedule of ``implicit_mpm/particle_emitter.py`` (mirrored exactly by its two stepping kernels)
and the runtime's pool sizing (``runtime/builders/mpm_builder.inflow_pool_box / inflow_emitter_specs``):

* mass-flux conservation: released volume ``V_p n(t)`` stays within half a particle of ``Q (t - t_start)`` for any step
  sequence (fixed or variable ``dt``), every pool particle is released exactly once, always as a prefix of the pool, and
  the pool is empty exactly at the end of the authored duration;
* not-yet-released particles are never touched by the step twin (zero disturbance of the pool and of the other
  particles) and the release never moves an already released particle;
* tilted and variable-speed nozzles: released particles lie in the exit disk, move with the exit velocity, and the
  stream carries the prescribed line density ``Q / (|v| V_p)`` (flux through any plane downstream of the exit);
* the pool box holds exactly the delivered volume upstream of the exit for any direction.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

import warnings

import numpy as np

# Some BLAS builds flag spurious floating-point exceptions in small matmuls; results are checked explicitly
warnings.filterwarnings("ignore", message=".*in matmul", category=RuntimeWarning)

SRC = Path(__file__).resolve().parents[1] / "_src"


def _load_emitter_module():
    """Load particle_emitter.py with stub ``warp`` / ``newton`` modules (only its pure-Python schedule is exercised)."""
    saved = {k: sys.modules.get(k) for k in ("warp", "newton")}
    wp_stub = types.ModuleType("warp")
    wp_stub.kernel = lambda *a, **k: (lambda f: f)
    nt_stub = types.ModuleType("newton")
    nt_stub.ParticleFlags = types.SimpleNamespace(ACTIVE=1)
    sys.modules["warp"], sys.modules["newton"] = wp_stub, nt_stub
    try:
        spec = importlib.util.spec_from_file_location("_v13_particle_emitter", SRC / "solvers" / "implicit_mpm" / "particle_emitter.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses resolve their module while the class body runs
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


def _load_mpm_builder():
    pkg = "_v13_rt_root"
    for name, path in ((pkg, SRC), (f"{pkg}.solvers", SRC / "solvers"), (f"{pkg}.solvers.coupled", SRC / "solvers" / "coupled")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    return importlib.import_module(f"{pkg}.runtime.builders.mpm_builder")


PE = _load_emitter_module()
MB = _load_mpm_builder()
G = np.array([0.0, 0.0, -9.81])


def make_spec(**kw):
    base = {
        "begin": 100,
        "count": 2744,
        "nozzle_pos": (0.0, 0.0, 0.36),
        "nozzle_radius": 0.0075,
        "velocity": (0.0, 0.0, -1.5),
        "volume_rate": math.pi * 0.0075**2 * 1.5,
        "particle_volume": math.pi * 0.0075**2 * 1.5 * 3.0 / 2744,
        "start_time": 0.0,
        "duration": 3.0,
    }
    base.update(kw)
    return PE.EmitterSpec(**base)


class StepTwin:
    """Float64 twin of ``ParticleEmitter.emit``: advance kernel + activate kernel on host arrays."""

    def __init__(self, spec, n_total, gravity=G):
        self.spec = spec
        self.clock = 0.0
        self.counts = [0, 0]
        self.flags = np.ones(n_total, dtype=np.int32)
        self.x = np.zeros((n_total, 3))
        self.v = np.zeros((n_total, 3))
        self.gravity = gravity
        sl = slice(spec.begin, spec.begin + spec.count)
        self.flags[sl] = 0  # retired pool
        self.x[sl] = spec.nozzle_pos

    def emit(self, dt):
        s = self.spec
        t1 = self.clock + dt
        self.counts[0] = self.counts[1]
        tau = min(t1, s.stop_time) - s.start_time
        n = math.ceil(tau / s.release_interval - 0.5) if tau > 0.0 else 0
        self.counts[1] = min(max(n, 0), s.count)
        self.clock = t1
        k = np.arange(self.counts[0], self.counts[1])
        if len(k):
            xk, vk = PE.released_particle_state(s, k, t1 - dt, self.gravity)
            self.x[s.begin + k] = xk
            self.v[s.begin + k] = vk
            self.flags[s.begin + k] |= 1
        return k

    def advect(self, dt):
        """Ballistic free flight of the released particles (stand-in for the MPM step of a free jet)."""
        act = self.flags == 1
        self.x[act] += dt * self.v[act] + 0.5 * dt * dt * self.gravity
        self.v[act] += dt * self.gravity


class TestEmissionSchedule(unittest.TestCase):
    def test_flux_conservation_fixed_and_variable_dt(self):
        spec = make_spec()
        rng = np.random.default_rng(3)
        var = rng.uniform(0.5, 1.5, 900)
        for dts in (np.full(720, 1.0 / 240.0), var * (3.0 / float(np.sum(var)))):
            twin = StepTwin(spec, 4000)
            seen = np.zeros(spec.count, dtype=int)
            t = 0.0
            for dt in dts:
                k = twin.emit(float(dt))
                seen[k] += 1
                t += float(dt)
                n = twin.counts[1]
                if t < spec.stop_time:
                    self.assertLessEqual(abs(n * spec.particle_volume - spec.volume_rate * t), 0.5 * spec.particle_volume + 1e-15)
                # released particles are exactly the pool prefix
                pool_flags = twin.flags[spec.begin : spec.begin + spec.count]
                self.assertTrue(np.all(pool_flags[:n] == 1) and np.all(pool_flags[n:] == 0))
            self.assertTrue(np.all(seen <= 1))
            self.assertEqual(twin.counts[1], spec.count)  # pool empty at the end of the duration
            self.assertTrue(np.all(seen == 1))

    def test_count_function_matches_twin_and_window(self):
        spec = make_spec(start_time=0.5, duration=1.0, count=5000)
        self.assertEqual(PE.emission_count(spec, 0.4), 0)
        self.assertEqual(PE.emission_count(spec, 0.5), 0)
        n_end = PE.emission_count(spec, 10.0)
        self.assertLessEqual(abs(n_end * spec.particle_volume - spec.volume_rate * 1.0), 0.5 * spec.particle_volume)
        self.assertEqual(n_end, PE.emission_count(spec, 1.5))
        ts = np.linspace(0.0, 2.0, 401)
        ns = [PE.emission_count(spec, t) for t in ts]
        self.assertTrue(all(b >= a for a, b in zip(ns, ns[1:])))
        twin = StepTwin(spec, 6000)
        t = 0.0
        for _ in range(480):
            twin.emit(1.0 / 240.0)
            t += 1.0 / 240.0
            self.assertEqual(twin.counts[1], PE.emission_count(spec, t))

    def test_unreleased_particles_and_others_untouched(self):
        spec = make_spec(begin=10, count=500, duration=500 * make_spec().release_interval)
        twin = StepTwin(spec, 1000)
        others = np.r_[0:10, 510:1000]
        twin.x[others] = np.random.default_rng(0).normal(size=(len(others), 3))
        x_ref, f_ref = twin.x.copy(), twin.flags.copy()
        for step in range(50):
            prev = twin.x.copy()
            twin.emit(1.0 / 240.0)
            n0, n1 = twin.counts
            # other particles and not-yet-released pool particles are bit-identical; earlier releases are not moved
            np.testing.assert_array_equal(twin.x[others], x_ref[others])
            np.testing.assert_array_equal(twin.flags[others], f_ref[others])
            np.testing.assert_array_equal(twin.x[spec.begin + n1 : spec.begin + spec.count], prev[spec.begin + n1 : spec.begin + spec.count])
            np.testing.assert_array_equal(twin.flags[spec.begin + n1 : spec.begin + spec.count], 0)
            np.testing.assert_array_equal(twin.x[spec.begin : spec.begin + n0], prev[spec.begin : spec.begin + n0])


class TestNozzleGeometry(unittest.TestCase):
    def _check_stream(self, spec, steps=240, dt=1.0 / 240.0, gravity=G):
        n_dir, e1, e2 = PE.emitter_basis(spec.velocity)
        self.assertAlmostEqual(float(n_dir @ e1), 0.0, places=12)
        self.assertAlmostEqual(float(n_dir @ e2), 0.0, places=12)
        self.assertAlmostEqual(float(e1 @ e2), 0.0, places=12)
        speed = float(np.linalg.norm(spec.velocity))
        c = np.asarray(spec.nozzle_pos)
        twin = StepTwin(spec, spec.begin + spec.count + 10, gravity=gravity)
        for _ in range(steps):
            k = twin.emit(dt)
            if len(k):
                rel = twin.x[spec.begin + k] - c
                axial = rel @ n_dir
                lateral = rel - np.outer(axial, n_dir)
                # in the exit disk, at most one CFL distance |v| dt upstream, moving with the exit velocity
                self.assertTrue(np.all(np.linalg.norm(lateral, axis=1) <= spec.nozzle_radius * (1 + 1e-9)))
                self.assertTrue(np.all(axial >= -speed * dt * (1 + 1e-9)))
                self.assertTrue(np.all(axial <= 1e-12))
                np.testing.assert_allclose(twin.v[spec.begin + k], np.tile(spec.velocity, (len(k), 1)), atol=1e-12)
            twin.advect(dt)
        # Line density of the free stream right after the exit (before gravity changes its speed): Q / (|v| V_p)
        t_end = steps * dt
        act = np.where(twin.flags[spec.begin : spec.begin + spec.count] == 1)[0]
        rel = twin.x[spec.begin + act] - c
        axial = rel @ n_dir
        window = 0.25 * speed * t_end
        n_win = int(np.sum((axial >= 0.0) & (axial < window)))
        # time to cover the window from the exit: window = |v| t + g_n t^2 / 2 (g_n = gravity along the exit direction)
        g_n = float(np.asarray(gravity) @ n_dir)
        t_win = window / speed if abs(g_n) < 1e-12 else (-speed + math.sqrt(speed * speed + 2.0 * g_n * window)) / g_n
        expected = spec.volume_rate * t_win / spec.particle_volume
        self.assertLessEqual(abs(n_win - expected), 0.05 * expected + 2.0)
        # every released particle left through the exit plane; none is behind it after its step
        self.assertTrue(np.all(axial >= -1e-12))
        return twin

    def test_vertical_nozzle(self):
        self._check_stream(make_spec())

    def test_tilted_nozzles(self):
        for d in ((1.0, 0.0, -1.0), (0.3, -0.8, -0.2), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)):
            v = 1.8 * np.asarray(d) / np.linalg.norm(d)
            rate = math.pi * 0.009**2 * 1.8
            spec = make_spec(velocity=tuple(v), nozzle_radius=0.009, volume_rate=rate, count=3000, particle_volume=rate * 2.0 / 3000, duration=2.0)
            self._check_stream(spec, gravity=np.zeros(3))

    def test_variable_speed_nozzles(self):
        for speed in (1.2, 1.5, 2.0, 3.5):
            rate = math.pi * 0.006**2 * speed
            spec = make_spec(velocity=(0.0, 0.0, -speed), nozzle_radius=0.006, volume_rate=rate, count=1500,
                             particle_volume=rate * 1.0 / 1500, duration=1.0)
            self._check_stream(spec, gravity=np.zeros(3))

    def test_disk_sampling_area_uniform(self):
        spec = make_spec(nozzle_radius=0.05, particle_volume=1e-7, count=20000)
        nd = PE.disk_point_count(spec)
        self.assertEqual(nd, max(1, round(math.pi * 0.05**2 / 1e-7 ** (2 / 3))))
        x, _ = PE.released_particle_state(spec, np.arange(20 * nd), 0.0, np.zeros(3))
        r = np.linalg.norm(x[:, :2] - np.asarray(spec.nozzle_pos)[:2], axis=1)
        # area-uniform: fraction inside radius rho is (rho / r)^2
        for q in (0.25, 0.5, 0.75):
            frac = float(np.mean(r <= 0.05 * math.sqrt(q)))
            self.assertAlmostEqual(frac, q, delta=0.03)
        thin = make_spec(nozzle_radius=1e-4)
        self.assertEqual(PE.disk_point_count(thin), 1)
        x1, _ = PE.released_particle_state(thin, np.arange(5), 0.0, np.zeros(3))
        np.testing.assert_allclose(x1[:, :2], 0.0, atol=1e-15)

    def test_spec_validation(self):
        with self.assertRaises(ValueError):
            make_spec(velocity=(0.0, 0.0, 0.0)).validate()
        with self.assertRaises(ValueError):
            make_spec(volume_rate=0.0).validate()
        with self.assertRaises(ValueError):
            make_spec(world_count=2, world_stride=10).validate()


class TestRuntimePool(unittest.TestCase):
    def test_pool_box_volume_and_position(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            d = rng.normal(size=3)
            inf = {"nozzle_pos_m": list(rng.normal(size=3)), "velocity_m_s": list(2.0 * d / np.linalg.norm(d)),
                   "volume_rate_m3_s": float(rng.uniform(1e-5, 1e-3)), "duration_s": float(rng.uniform(0.5, 5.0)), "nozzle_radius_m": 0.01}
            lo, hi = MB.inflow_pool_box(inf)
            lo, hi = np.asarray(lo), np.asarray(hi)
            self.assertAlmostEqual(float(np.prod(hi - lo)), inf["volume_rate_m3_s"] * inf["duration_s"], delta=1e-12)
            centre = 0.5 * (lo + hi)
            n = np.asarray(inf["velocity_m_s"]) / 2.0
            # upstream of the exit: the exit centre is half a side downstream of the cube centre
            np.testing.assert_allclose(centre + 0.5 * (hi[0] - lo[0]) * n, inf["nozzle_pos_m"], atol=1e-12)
        with self.assertRaises(ValueError):
            MB.inflow_pool_box({**inf, "duration_s": math.inf})

    def test_emitter_specs_from_metadata(self):
        fl = types.SimpleNamespace(
            kind="liquid", particle_range=(30, 2774), density_kg_m3=1000.0,
            params={"inflow": {"nozzle_pos_m": (0.0, 0.0, 0.36), "nozzle_radius_m": 0.0075, "velocity_m_s": (0.0, 0.0, -1.5),
                               "volume_rate_m3_s": 2.65e-4, "duration_s": 3.0}},
        )
        plain = types.SimpleNamespace(kind="liquid", particle_range=(0, 30), density_kg_m3=1000.0, params={})
        md = types.SimpleNamespace(fluids=[plain, fl])
        specs = MB.inflow_emitter_specs(md)
        self.assertEqual(len(specs), 1)
        sp = specs[0]
        self.assertEqual((sp["begin"], sp["count"]), (30, 2744))
        self.assertEqual(sp["rest_density"], 1000.0)
        self.assertEqual(sp["duration"], 3.0)
        self.assertEqual(MB.inflow_emitter_specs(types.SimpleNamespace(fluids=[plain])), [])


if __name__ == "__main__":
    unittest.main()
