# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Analytic thin-wall vessel and moving-piston SDF particle seal for SolverImplicitMPM.

Eliminates sub-voxel fluid leakage through sub-millimeter piston-to-wall clearances
(e.g., 1 mm gaps when MPM voxel_size >= 10 mm in M4-04) via a zero-sync GPU particle
projection kernel applied immediately after particle advection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "AnalyticVesselSealConfig",
    "AnalyticSDFSealGPU",
]


@dataclass
class AnalyticVesselSealConfig:
    """Geometry for an analytic thin-wall vessel + optional central baffle + moving piston cap."""

    # Outer containment box inner bounds [m]
    box_min: tuple[float, float, float] = (-1.0e6, -1.0e6, 0.0)
    box_max: tuple[float, float, float] = (1.0e6, 1.0e6, 1.0e6)
    # Optional interior solid baffle box (disabled if max <= min on any axis)
    baffle_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    baffle_max: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    # Optional moving piston cap attached to a rigid body (disabled if piston_body_idx < 0)
    piston_body_idx: int = -1
    piston_xy_min: tuple[float, float] = (-1.0e6, -1.0e6)
    piston_xy_max: tuple[float, float] = (1.0e6, 1.0e6)
    piston_local_z_bottom: float = 0.0
    margin: float = 0.001


_SEAL_KERNEL = None


def _get_seal_kernel():
    global _SEAL_KERNEL
    if _SEAL_KERNEL is not None:
        return _SEAL_KERNEL
    import warp as wp

    @wp.kernel(enable_backward=False)
    def project_particles_analytic_seal_kernel(
        particle_q: wp.array[wp.vec3],
        particle_qd: wp.array[wp.vec3],
        particle_mass: wp.array[float],
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        box_min: wp.vec3,
        box_max: wp.vec3,
        baffle_min: wp.vec3,
        baffle_max: wp.vec3,
        piston_body_idx: int,
        piston_x_min: float,
        piston_x_max: float,
        piston_y_min: float,
        piston_y_max: float,
        piston_local_z_bottom: float,
        margin: float,
        inv_dt: float,
        piston_reaction_fz: wp.array[float],
    ):
        i = wp.tid()
        p = particle_q[i]
        v = particle_qd[i]

        # 1. Outer vessel inner walls
        px = p[0]
        py = p[1]
        pz = p[2]
        vx = v[0]
        vy = v[1]
        vz = v[2]

        x_lo = box_min[0] + margin
        x_hi = box_max[0] - margin
        y_lo = box_min[1] + margin
        y_hi = box_max[1] - margin
        z_lo = box_min[2] + margin
        z_hi = box_max[2] - margin

        if px < x_lo:
            px = x_lo
            if vx < 0.0:
                vx = 0.0
        elif px > x_hi:
            px = x_hi
            if vx > 0.0:
                vx = 0.0

        if py < y_lo:
            py = y_lo
            if vy < 0.0:
                vy = 0.0
        elif py > y_hi:
            py = y_hi
            if vy > 0.0:
                vy = 0.0

        if pz < z_lo:
            pz = z_lo
            if vz < 0.0:
                vz = 0.0
        elif pz > z_hi:
            pz = z_hi
            if vz > 0.0:
                vz = 0.0

        # 2. Optional central baffle (push out along minimum penetration axis)
        if baffle_max[0] > baffle_min[0] and baffle_max[1] > baffle_min[1] and baffle_max[2] > baffle_min[2]:
            bx0 = baffle_min[0] - margin
            bx1 = baffle_max[0] + margin
            by0 = baffle_min[1] - margin
            by1 = baffle_max[1] + margin
            bz0 = baffle_min[2] - margin
            bz1 = baffle_max[2] + margin
            if px > bx0 and px < bx1 and py > by0 and py < by1 and pz > bz0 and pz < bz1:
                dx0 = px - bx0
                dx1 = bx1 - px
                dz0 = pz - bz0
                if dz0 <= dx0 and dz0 <= dx1:
                    pz = bz0
                    if vz > 0.0:
                        vz = 0.0
                elif dx0 <= dx1:
                    px = bx0
                    if vx > 0.0:
                        vx = 0.0
                else:
                    px = bx1
                    if vx < 0.0:
                        vx = 0.0

        # 3. Optional moving piston cap (seals 1 mm side gap without leaking particles above piston)
        if piston_body_idx >= 0:
            if px >= piston_x_min and px <= piston_x_max and py >= piston_y_min and py <= piston_y_max:
                tf = body_q[piston_body_idx]
                qd_b = body_qd[piston_body_idx]
                z_cap = wp.transform_get_translation(tf)[2] + piston_local_z_bottom - margin
                v_piston_z = qd_b[2]
                if pz > z_cap:
                    vz_old = vz
                    pz = z_cap
                    if vz > v_piston_z:
                        vz = v_piston_z
                    # Momentum-conserving upward reaction force on the piston
                    m_i = particle_mass[i]
                    if m_i > 0.0:
                        wp.atomic_add(piston_reaction_fz, 0, m_i * (vz_old - vz) * inv_dt)

        particle_q[i] = wp.vec3(px, py, pz)
        particle_qd[i] = wp.vec3(vx, vy, vz)

    _SEAL_KERNEL = project_particles_analytic_seal_kernel
    return _SEAL_KERNEL


class AnalyticSDFSealGPU:
    """Zero-sync GPU analytic vessel + moving-piston seal attached to SolverImplicitMPM."""

    def __init__(self, config: AnalyticVesselSealConfig, device: Any = None) -> None:
        import warp as wp

        self.config = config
        self.device = device
        self.kernel = _get_seal_kernel()
        self.piston_reaction_fz = wp.zeros(1, dtype=float, device=device)

    def project(self, state_in: Any, state_out: Any, model: Any, dt: float) -> None:
        import warp as wp

        if state_out.particle_q is None or state_out.particle_qd is None:
            return
        n = int(state_out.particle_q.shape[0])
        if n <= 0:
            return
        cfg = self.config
        self.piston_reaction_fz.zero_()
        body_q = state_in.body_q if state_in.body_q is not None else wp.zeros(1, dtype=wp.transform, device=self.device)
        body_qd = state_in.body_qd if state_in.body_qd is not None else wp.zeros(1, dtype=wp.spatial_vector, device=self.device)
        pmass = model.particle_mass if getattr(model, "particle_mass", None) is not None else wp.ones(n, dtype=float, device=self.device)
        wp.launch(
            self.kernel,
            dim=n,
            inputs=[
                state_out.particle_q,
                state_out.particle_qd,
                pmass,
                body_q,
                body_qd,
                wp.vec3(*cfg.box_min),
                wp.vec3(*cfg.box_max),
                wp.vec3(*cfg.baffle_min),
                wp.vec3(*cfg.baffle_max),
                int(cfg.piston_body_idx),
                float(cfg.piston_xy_min[0]),
                float(cfg.piston_xy_max[0]),
                float(cfg.piston_xy_min[1]),
                float(cfg.piston_xy_max[1]),
                float(cfg.piston_local_z_bottom),
                float(cfg.margin),
                1.0 / max(float(dt), 1.0e-8),
                self.piston_reaction_fz,
            ],
            device=self.device,
        )
