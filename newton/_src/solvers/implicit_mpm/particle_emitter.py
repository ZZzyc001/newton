# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Continuous particle emission (inflow nozzle) for :class:`SolverImplicitMPM`.

A nozzle releases a liquid at a prescribed volume rate ``Q`` [m^3/s] through a disk of radius ``r`` centred at ``c``
with exit velocity ``v`` (any direction). The particles it will ever release are allocated up front as a fixed pool
(contiguous model particle range, one per world) whose particles start without :attr:`newton.ParticleFlags.ACTIVE`:
the existing device-side particle mask of the model. Inactive particles carry no mass to the grid and take no part in
P2G, G2P, collisions, push-back, the density projection or grid allocation (every MPM kernel tests the flag), so the
pool is invisible until released. No memory is allocated after construction and no host synchronization happens
while stepping; both stepping kernels below are graph-capturable.

Schedule (exact to half a particle): pool particle ``k`` carries the rest volume ``V_p = m_p / rho_0`` and is released at

    t_k = t_start + (k + 1/2) V_p / Q,

so the volume released by time ``t`` is ``V_p n(t)`` with ``n(t) = clamp(ceil((min(t, t_stop) - t_start) Q / V_p - 1/2),
0, N)`` and ``|V_p n(t) - Q (t - t_start)| <= V_p / 2`` while the pool lasts. The emission order is the pool index
order, so the released particles are always the prefix ``[begin, begin + n)`` of each world's pool.

Placement: a particle released at ``t_k`` inside the step ``[t0, t0 + dt)`` enters the step at its exact kinematic
position ``x = c + d_k + v (t0 - t_k)`` (at most ``|v| dt``, one cell-CFL distance, upstream of the exit plane: still in the
nozzle) with velocity ``v``, so that after the step it has travelled ``v (t0 + dt - t_k)`` past the exit. Particles whose
release time already passed (``t_k < t0``) are placed ballistically downstream (``+ g a^2 / 2``, velocity ``v + g a``).
The cross-section offsets ``d_k`` sample the exit disk area-uniformly with a sunflower (Vogel) pattern of
``n_d = max(1, round(pi r^2 / V_p^(2/3)))`` points (lateral spacing ~ ``V_p^(1/3)``, the seeding spacing) rotated by the
golden angle per particle; consecutive particles are ``|v| V_p / Q`` apart along the axis, so the stream carries the
prescribed flux ``Q`` and the density ``Q / (pi r^2 |v|)`` of the authored nozzle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

import newton

__all__ = [
    "EmitterSpec",
    "ParticleEmitter",
    "disk_point_count",
    "emission_count",
    "emitter_basis",
    "released_particle_state",
]

#: Golden angle [rad] of the sunflower (Vogel) disk sampling: area-uniform, no radial alignment between particles.
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


@dataclass(frozen=True)
class EmitterSpec:
    """Nozzle and pool of one emitter (SI units).

    Attributes:
        begin: First pool particle of world 0 (global model index).
        count: Pool size ``N`` per world (particles the nozzle can ever release).
        nozzle_pos: Exit centre ``c`` [m].
        nozzle_radius: Exit radius ``r`` [m].
        velocity: Exit velocity ``v`` [m/s] (non-zero).
        volume_rate: Volume flux ``Q`` [m^3/s] (> 0).
        particle_volume: Rest volume ``V_p = m_p / rho_0`` [m^3] of one pool particle.
        start_time: Release start ``t_start`` [s].
        duration: Release duration [s] (``inf``: until the pool is empty).
        world_count: Number of worlds holding an identical pool.
        world_stride: Particle index offset between consecutive worlds.
    """

    begin: int
    count: int
    nozzle_pos: tuple[float, float, float]
    nozzle_radius: float
    velocity: tuple[float, float, float]
    volume_rate: float
    particle_volume: float
    start_time: float = 0.0
    duration: float = math.inf
    world_count: int = 1
    world_stride: int = 0

    @property
    def release_interval(self) -> float:
        """Time between consecutive releases ``V_p / Q`` [s]."""
        return float(self.particle_volume) / float(self.volume_rate)

    @property
    def stop_time(self) -> float:
        """End of the release window [s] (finite: the pool is empty at ``t_start + N V_p / Q``)."""
        return float(self.start_time) + min(float(self.duration), self.count * self.release_interval)

    def validate(self) -> None:
        if self.count < 0:
            raise ValueError("emitter pool size must be non-negative")
        if not (self.volume_rate > 0.0 and self.particle_volume > 0.0 and self.nozzle_radius >= 0.0):
            raise ValueError("emitter needs a positive volume rate and particle volume and a non-negative radius")
        if math.sqrt(sum(float(x) * float(x) for x in self.velocity)) <= 0.0:
            raise ValueError("emitter exit velocity must be non-zero")
        if self.world_count > 1 and self.world_stride < self.count:
            raise ValueError("emitter pools of different worlds overlap (world_stride < count)")


# ---------------------------------------------------------------------------------------------------------------------
# Pure-Python schedule (host-side bookkeeping and CPU tests; mirrored exactly by the kernels)


def emission_count(spec: EmitterSpec, t: float) -> int:
    """Particles released per world by time ``t`` [s]: ``clamp(ceil((min(t, t_stop) - t_start) Q / V_p - 1/2), 0, N)``."""
    tau = min(float(t), spec.stop_time) - float(spec.start_time)
    if tau <= 0.0:
        return 0
    n = math.ceil(tau / spec.release_interval - 0.5)
    return int(min(max(n, 0), spec.count))


def disk_point_count(spec: EmitterSpec) -> int:
    """Sunflower points ``n_d = max(1, round(pi r^2 / V_p^(2/3)))`` of the exit disk (lateral spacing ~ V_p^(1/3))."""
    area = math.pi * float(spec.nozzle_radius) ** 2
    return max(1, int(round(area / float(spec.particle_volume) ** (2.0 / 3.0))))


def emitter_basis(velocity) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit exit direction ``n`` and an orthonormal pair ``(e1, e2)`` spanning the exit plane."""
    n = np.asarray(velocity, dtype=np.float64)
    n = n / np.linalg.norm(n)
    # Reference axis least aligned with n (any choice gives a valid basis; this one is the best conditioned)
    ref = np.eye(3)[int(np.argmin(np.abs(n)))]
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return n, e1, e2


def released_particle_state(spec: EmitterSpec, k, t0: float, gravity) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities of pool particles ``k`` released in the step starting at ``t0`` (float64 kernel twin)."""
    k = np.atleast_1d(np.asarray(k, dtype=np.int64))
    g = np.asarray(gravity, dtype=np.float64)
    v = np.asarray(spec.velocity, dtype=np.float64)
    c = np.asarray(spec.nozzle_pos, dtype=np.float64)
    _, e1, e2 = emitter_basis(v)
    nd = disk_point_count(spec)
    j = k % nd
    rho = np.zeros(k.shape) if nd == 1 else float(spec.nozzle_radius) * np.sqrt((j + 0.5) / nd)
    theta = np.mod(k.astype(np.float64) * GOLDEN_ANGLE, 2.0 * math.pi)
    t_k = float(spec.start_time) + (k + 0.5) * spec.release_interval
    age = float(t0) - t_k
    a_pos = np.maximum(age, 0.0)
    off = rho[:, None] * (np.cos(theta)[:, None] * e1[None, :] + np.sin(theta)[:, None] * e2[None, :])
    x = c[None, :] + off + v[None, :] * age[:, None] + 0.5 * g[None, :] * (a_pos * a_pos)[:, None]
    u = v[None, :] + g[None, :] * a_pos[:, None]
    return x, u


# ---------------------------------------------------------------------------------------------------------------------
# Kernels


@wp.kernel(enable_backward=False)
def _emitter_advance_kernel(
    clock: wp.array(dtype=wp.float64),
    counts: wp.array(dtype=wp.int32),
    dt: wp.float64,
    start_time: wp.float64,
    stop_time: wp.float64,
    release_interval: wp.float64,
    pool: int,
):
    """Advance the emitter clock by one step; ``[counts[0], counts[1])`` is the range released in this step."""
    t1 = clock[0] + dt
    counts[0] = counts[1]
    tau = wp.min(t1, stop_time) - start_time
    n = int(0)
    if tau > wp.float64(0.0):
        n = int(wp.ceil(tau / release_interval - wp.float64(0.5)))
    counts[1] = wp.clamp(n, 0, pool)
    clock[0] = t1


@wp.kernel(enable_backward=False)
def _emitter_activate_kernel(
    clock: wp.array(dtype=wp.float64),
    counts: wp.array(dtype=wp.int32),
    dt: wp.float64,
    start_time: wp.float64,
    release_interval: wp.float64,
    pool: int,
    begin: int,
    world_stride: int,
    nozzle: wp.vec3,
    e1: wp.vec3,
    e2: wp.vec3,
    velocity: wp.vec3,
    radius: float,
    disk_points: int,
    golden_angle: wp.float64,
    full_turn: wp.float64,
    gravity: wp.array(dtype=wp.vec3),
    active_flag: int,
    particle_volume: wp.array(dtype=float),
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    velocity_gradients: wp.array(dtype=wp.mat33),
    elastic_strains: wp.array(dtype=wp.mat33),
    transforms: wp.array(dtype=wp.mat33),
    stresses: wp.array(dtype=wp.mat33),
    plastic_jacobians: wp.array(dtype=float),
    model_flags: wp.array(dtype=wp.int32),
    transfer_flags: wp.array(dtype=wp.int32),
    material_flags: wp.array(dtype=wp.int32),
    material_volume: wp.array(dtype=float),
):
    """Release the pool particles of this step: kinematic exit state, rest material state, ACTIVE in every mask."""
    tid = wp.tid()
    w = tid // pool
    k = tid - w * pool
    if k < counts[0] or k >= counts[1]:
        return
    p = begin + w * world_stride + k

    t0 = clock[0] - dt
    t_k = start_time + (wp.float64(k) + wp.float64(0.5)) * release_interval
    age = float(t0 - t_k)
    a_pos = wp.max(age, 0.0)

    j = k % disk_points
    rho = float(0.0)
    if disk_points > 1:
        rho = radius * wp.sqrt((float(j) + 0.5) / float(disk_points))
    phase = wp.float64(k) * golden_angle
    theta = float(phase - full_turn * wp.floor(phase / full_turn))
    offset = rho * (wp.cos(theta) * e1 + wp.sin(theta) * e2)

    g = gravity[0]
    if gravity.shape[0] > 1:
        g = gravity[w]
    positions[p] = nozzle + offset + velocity * age + (0.5 * a_pos * a_pos) * g
    velocities[p] = velocity + a_pos * g
    velocity_gradients[p] = wp.mat33(0.0)
    elastic_strains[p] = wp.identity(n=3, dtype=float)
    transforms[p] = wp.identity(n=3, dtype=float)
    stresses[p] = wp.mat33(0.0)
    plastic_jacobians[p] = 1.0
    model_flags[p] = model_flags[p] | active_flag
    transfer_flags[p] = transfer_flags[p] | active_flag
    material_flags[p] = material_flags[p] | active_flag
    material_volume[p] = particle_volume[p]


@wp.kernel(enable_backward=False)
def _emitter_retire_pool_kernel(
    pool: int,
    begin: int,
    world_stride: int,
    nozzle: wp.vec3,
    active_flag: int,
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    model_flags: wp.array(dtype=wp.int32),
    transfer_flags: wp.array(dtype=wp.int32),
    material_flags: wp.array(dtype=wp.int32),
    material_volume: wp.array(dtype=float),
):
    """Take the pool out of every particle mask (setup only); parked at rest at the nozzle centre."""
    tid = wp.tid()
    w = tid // pool
    k = tid - w * pool
    p = begin + w * world_stride + k
    positions[p] = nozzle
    velocities[p] = wp.vec3(0.0)
    model_flags[p] = model_flags[p] & ~active_flag
    transfer_flags[p] = transfer_flags[p] & ~active_flag
    material_flags[p] = material_flags[p] & ~active_flag
    material_volume[p] = 0.0


class ParticleEmitter:
    """Device side of one :class:`EmitterSpec` on a :class:`SolverImplicitMPM` (see the module docstring).

    Device state: ``clock`` (float64 start time of the next step) and ``counts`` (int32 ``[released before the last
    step, released after it]``). Both are plain arrays, so snapshots copy them like any other state array.
    """

    def __init__(self, solver, spec: EmitterSpec):
        spec.validate()
        self.spec = spec
        self.solver = solver
        self.device = solver.model.device
        _, e1, e2 = emitter_basis(spec.velocity)
        self._e1 = wp.vec3(*[float(x) for x in e1])
        self._e2 = wp.vec3(*[float(x) for x in e2])
        self._nozzle = wp.vec3(*[float(x) for x in spec.nozzle_pos])
        self._velocity = wp.vec3(*[float(x) for x in spec.velocity])
        self.disk_points = disk_point_count(spec)
        self.clock = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.counts = wp.zeros(2, dtype=wp.int32, device=self.device)
        self._active_flag = int(newton.ParticleFlags.ACTIVE)
        self._retire_pool()

    @property
    def begin(self) -> int:
        return int(self.spec.begin)

    @property
    def launch_dim(self) -> int:
        return int(self.spec.count) * max(1, int(self.spec.world_count))

    def _masks(self) -> tuple:
        mpm_model = self.solver._mpm_model
        return (
            self.solver.model.particle_flags,
            mpm_model.particle_flags,
            mpm_model.material_particle_flags,
            mpm_model.material_particle_volume,
        )

    def _retire_pool(self) -> None:
        if self.launch_dim == 0:
            return
        model = self.solver.model
        wp.launch(
            _emitter_retire_pool_kernel,
            dim=self.launch_dim,
            inputs=[int(self.spec.count), int(self.spec.begin), int(self.spec.world_stride), self._nozzle, self._active_flag],
            outputs=[model.particle_q, model.particle_qd, *self._masks()],
            device=self.device,
        )

    def emit(self, state, dt: float) -> None:
        """Release the particles due in the step ``[clock, clock + dt)`` into ``state`` (graph-capturable)."""
        if self.launch_dim == 0:
            return
        spec = self.spec
        wp.launch(
            _emitter_advance_kernel,
            dim=1,
            inputs=[
                self.clock,
                self.counts,
                wp.float64(dt),
                wp.float64(spec.start_time),
                wp.float64(spec.stop_time),
                wp.float64(spec.release_interval),
                int(spec.count),
            ],
            device=self.device,
        )
        mpm = state.mpm
        wp.launch(
            _emitter_activate_kernel,
            dim=self.launch_dim,
            inputs=[
                self.clock,
                self.counts,
                wp.float64(dt),
                wp.float64(spec.start_time),
                wp.float64(spec.release_interval),
                int(spec.count),
                int(spec.begin),
                int(spec.world_stride),
                self._nozzle,
                self._e1,
                self._e2,
                self._velocity,
                float(spec.nozzle_radius),
                int(self.disk_points),
                wp.float64(GOLDEN_ANGLE),
                wp.float64(2.0 * math.pi),
                self.solver.model.gravity,
                self._active_flag,
                self.solver._mpm_model.particle_volume,
            ],
            outputs=[
                state.particle_q,
                state.particle_qd,
                mpm.particle_qd_grad,
                mpm.particle_elastic_strain,
                mpm.particle_transform,
                mpm.particle_stress,
                mpm.particle_Jp,
                *self._masks(),
            ],
            device=self.device,
        )

    def released_count(self) -> int:
        """Particles released per world so far (host read: call between steps, never inside a capture)."""
        return int(self.counts.numpy()[1])

    def state_arrays(self) -> dict:
        """Device arrays that, with the particle state and masks, fully describe the emitter (for snapshots)."""
        return {"clock": self.clock, "counts": self.counts}

    def describe(self) -> dict:
        s = self.spec
        return {
            "begin": int(s.begin),
            "pool": int(s.count),
            "worlds": int(s.world_count),
            "volume_rate_m3_s": float(s.volume_rate),
            "particle_volume_m3": float(s.particle_volume),
            "release_interval_s": float(s.release_interval),
            "stop_time_s": float(s.stop_time),
            "disk_points": int(self.disk_points),
        }
