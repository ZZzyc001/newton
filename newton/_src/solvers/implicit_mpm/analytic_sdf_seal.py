# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Analytic thin-wall vessel and bidirectional moving-piston SDF particle seal for SolverImplicitMPM.

Eliminates sub-voxel fluid leakage through sub-millimeter piston-to-wall clearances
(e.g., 1 mm gaps when MPM voxel_size >= 10 mm) via a zero-sync GPU particle projection
kernel applied immediately after particle advection, with exact Newton's 3rd-law
reaction impulse accounting for both top-pushing and bottom-supporting pistons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "AnalyticVesselSealConfig",
    "AnalyticSDFSealGPU",
    "piston_side_to_mode",
    "project_particles_analytic_seal_cpu",
]


def piston_side_to_mode(piston_side: str) -> int:
    """Convert semantic piston side to integer kernel mode (+1 top, -1 bottom, 0 both)."""
    s = str(piston_side).strip().lower()
    if s == "top":
        return 1
    if s == "bottom":
        return -1
    if s == "both":
        return 0
    raise ValueError(f"Unsupported piston_side={piston_side!r}; expected 'top', 'bottom', or 'both'.")


@dataclass
class AnalyticVesselSealConfig:
    """Geometry for an analytic thin-wall vessel + optional central baffle + bidirectional moving piston."""

    # Outer containment box inner bounds [m]
    box_min: tuple[float, float, float] = (-1.0e6, -1.0e6, 0.0)
    box_max: tuple[float, float, float] = (1.0e6, 1.0e6, 1.0e6)
    # Optional interior solid baffle box (disabled if max <= min on any axis)
    baffle_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    baffle_max: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    # Optional moving piston seal attached to a rigid body (disabled if piston_body_idx < 0)
    piston_body_idx: int = -1
    piston_xy_min: tuple[float, float] = (-1.0e6, -1.0e6)
    piston_xy_max: tuple[float, float] = (1.0e6, 1.0e6)
    piston_local_z_bottom: float = 0.0
    piston_local_z_top: float = 0.0
    # Piston orientation relative to sealed fluid column:
    #   "top"    (+1): piston above fluid (keeps fluid <= z_piston + local_z_bottom - margin; Fz >= 0)
    #   "bottom" (-1): piston below fluid (keeps fluid >= z_piston + local_z_top + margin; Fz <= 0)
    #   "both"   ( 0): seals both top and bottom faces of a submerged/internal piston slab
    piston_side: str = "top"
    # Outer vessel floor / ceiling sealing flags (disable seal_bottom for open-bottom shafts)
    seal_bottom: bool = True
    seal_top: bool = False
    piston_reaction_enabled: bool = True
    margin: float = 0.001


def project_particles_analytic_seal_cpu(
    particle_q: np.ndarray,
    particle_qd: np.ndarray,
    particle_mass: np.ndarray,
    body_q_xyz: np.ndarray | None,
    body_qd_xyz: np.ndarray | None,
    config: AnalyticVesselSealConfig,
    dt: float,
    prev_particle_q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure-NumPy CPU reference implementation matching ``project_particles_analytic_seal_kernel``.

    When ``prev_particle_q`` is supplied, thin interior baffles are enforced with swept-plane
    anti-tunneling so fast particles (``|v| * dt > baffle_thickness``) cannot jump across
    a sub-voxel baffle in a single step while still permitting flow under elevated U-tube
    dividers (``baffle_min[2] > box_min[2] + 1e-3``).

    Returns ``(new_q, new_qd, piston_reaction_fz)``.
    """
    q = np.asarray(particle_q, dtype=np.float64).copy()
    q_prev = np.asarray(prev_particle_q, dtype=np.float64) if prev_particle_q is not None else q.copy()
    v = np.asarray(particle_qd, dtype=np.float64).copy()
    m = np.asarray(particle_mass, dtype=np.float64)
    n = q.shape[0]
    dt_f = max(float(dt), 1.0e-8)
    inv_dt = 1.0 / dt_f
    margin = float(config.margin)
    side_mode = piston_side_to_mode(config.piston_side)

    x_lo = float(config.box_min[0]) + margin
    x_hi = float(config.box_max[0]) - margin
    y_lo = float(config.box_min[1]) + margin
    y_hi = float(config.box_max[1]) - margin
    z_lo = float(config.box_min[2]) + margin
    z_hi = float(config.box_max[2]) - margin

    has_baffle = (
        config.baffle_max[0] > config.baffle_min[0]
        and config.baffle_max[1] > config.baffle_min[1]
        and config.baffle_max[2] > config.baffle_min[2]
    )
    bx0, by0, bz0 = (
        float(config.baffle_min[0]) - margin,
        float(config.baffle_min[1]) - margin,
        float(config.baffle_min[2]) - margin,
    )
    bx1, by1, bz1 = (
        float(config.baffle_max[0]) + margin,
        float(config.baffle_max[1]) + margin,
        float(config.baffle_max[2]) + margin,
    )
    bx_mid = 0.5 * (float(config.baffle_min[0]) + float(config.baffle_max[0]))
    by_mid = 0.5 * (float(config.baffle_min[1]) + float(config.baffle_max[1]))
    baffle_thin_x = (float(config.baffle_max[0]) - float(config.baffle_min[0])) <= (
        float(config.baffle_max[1]) - float(config.baffle_min[1])
    )
    baffle_reaches_floor = float(config.baffle_min[2]) <= float(config.box_min[2]) + 1.0e-3

    reaction_fz = 0.0
    pidx = int(config.piston_body_idx)
    if pidx >= 0 and body_q_xyz is not None and body_qd_xyz is not None:
        v_piston_z = float(body_qd_xyz[pidx, 2])
        z_piston_end = float(body_q_xyz[pidx, 2]) + v_piston_z * dt_f
    else:
        v_piston_z = 0.0
        z_piston_end = 0.0

    for i in range(n):
        px, py, pz = float(q[i, 0]), float(q[i, 1]), float(q[i, 2])
        qx0, qy0, qz0 = float(q_prev[i, 0]), float(q_prev[i, 1]), float(q_prev[i, 2])
        vx, vy, vz = float(v[i, 0]), float(v[i, 1]), float(v[i, 2])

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

        if config.seal_bottom and pz < z_lo:
            pz = z_lo
            if vz < 0.0:
                vz = 0.0
        if config.seal_top and pz > z_hi:
            pz = z_hi
            if vz > 0.0:
                vz = 0.0

        if has_baffle:
            z_hits = (pz > bz0 or qz0 > bz0) and min(pz, qz0) < bz1
            under_pass = (not baffle_reaches_floor) and (qz0 <= bz0) and (pz <= bz0)
            if z_hits and (not under_pass):
                if baffle_thin_x:
                    y_hits = (py > by0 and py < by1) or (qy0 > by0 and qy0 < by1)
                    if y_hits:
                        if qx0 <= bx_mid and px > bx0:
                            if (
                                (not baffle_reaches_floor)
                                and (px < bx1)
                                and (pz - bz0) <= (px - bx0)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                px = bx0
                                if vx > 0.0:
                                    vx = 0.0
                        elif qx0 > bx_mid and px < bx1:
                            if (
                                (not baffle_reaches_floor)
                                and (px > bx0)
                                and (pz - bz0) <= (bx1 - px)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                px = bx1
                                if vx < 0.0:
                                    vx = 0.0
                else:
                    x_hits = (px > bx0 and px < bx1) or (qx0 > bx0 and qx0 < bx1)
                    if x_hits:
                        if qy0 <= by_mid and py > by0:
                            if (
                                (not baffle_reaches_floor)
                                and (py < by1)
                                and (pz - bz0) <= (py - by0)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                py = by0
                                if vy > 0.0:
                                    vy = 0.0
                        elif qy0 > by_mid and py < by1:
                            if (
                                (not baffle_reaches_floor)
                                and (py > by0)
                                and (pz - bz0) <= (by1 - py)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                py = by1
                                if vy < 0.0:
                                    vy = 0.0

        if pidx >= 0 and body_q_xyz is not None and body_qd_xyz is not None:
            if (
                config.piston_xy_min[0] <= px <= config.piston_xy_max[0]
                and config.piston_xy_min[1] <= py <= config.piston_xy_max[1]
            ):
                z_cap = z_piston_end + float(config.piston_local_z_bottom) - margin
                if config.seal_bottom and z_cap < z_lo:
                    z_cap = z_lo
                z_floor = z_piston_end + float(config.piston_local_z_top) + margin
                vz_old = vz
                hit = False
                if side_mode == 1:
                    if pz > z_cap:
                        pz = z_cap
                        if vz > v_piston_z:
                            vz = v_piston_z
                        hit = True
                elif side_mode == -1:
                    if pz < z_floor:
                        pz = z_floor
                        if vz < v_piston_z:
                            vz = v_piston_z
                        hit = True
                else:
                    if z_cap < pz < z_floor:
                        z_mid = z_piston_end + 0.5 * (
                            float(config.piston_local_z_bottom) + float(config.piston_local_z_top)
                        )
                        if pz <= z_mid:
                            pz = z_cap
                            if vz > v_piston_z:
                                vz = v_piston_z
                        else:
                            pz = z_floor
                            if vz < v_piston_z:
                                vz = v_piston_z
                        hit = True
                if hit and m[i] > 0.0:
                    # Exact Newton 3rd law: F_piston = -d(m_i * vz)/dt = m_i * (vz_old - vz_new) / dt
                    reaction_fz += float(m[i]) * (vz_old - vz) * inv_dt

        q[i, 0], q[i, 1], q[i, 2] = px, py, pz
        v[i, 0], v[i, 1], v[i, 2] = vx, vy, vz

    return q, v, reaction_fz


_SEAL_KERNEL = None


def _get_seal_kernel():
    global _SEAL_KERNEL
    if _SEAL_KERNEL is not None:
        return _SEAL_KERNEL
    import warp as wp

    @wp.kernel(enable_backward=False)
    def project_particles_analytic_seal_kernel(
        particle_q: wp.array[wp.vec3],
        prev_particle_q: wp.array[wp.vec3],
        particle_qd: wp.array[wp.vec3],
        particle_mass: wp.array[float],
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        box_min: wp.vec3,
        box_max: wp.vec3,
        seal_bottom: int,
        seal_top: int,
        baffle_min: wp.vec3,
        baffle_max: wp.vec3,
        piston_body_idx: int,
        piston_side_mode: int,
        piston_x_min: float,
        piston_x_max: float,
        piston_y_min: float,
        piston_y_max: float,
        piston_local_z_bottom: float,
        piston_local_z_top: float,
        margin: float,
        dt: float,
        inv_dt: float,
        piston_reaction_fz: wp.array[float],
    ):
        i = wp.tid()
        p = particle_q[i]
        p_prev = prev_particle_q[i]
        v = particle_qd[i]

        # 1. Outer vessel inner walls
        px = p[0]
        py = p[1]
        pz = p[2]
        qx0 = p_prev[0]
        qy0 = p_prev[1]
        qz0 = p_prev[2]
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

        if seal_bottom != 0 and pz < z_lo:
            pz = z_lo
            if vz < 0.0:
                vz = 0.0
        if seal_top != 0 and pz > z_hi:
            pz = z_hi
            if vz > 0.0:
                vz = 0.0

        # 2. Optional interior baffle (swept-plane anti-tunneling + U-tube underflow support)
        if baffle_max[0] > baffle_min[0] and baffle_max[1] > baffle_min[1] and baffle_max[2] > baffle_min[2]:
            bx0 = baffle_min[0] - margin
            bx1 = baffle_max[0] + margin
            by0 = baffle_min[1] - margin
            by1 = baffle_max[1] + margin
            bz0 = baffle_min[2] - margin
            bz1 = baffle_max[2] + margin
            bx_mid = 0.5 * (baffle_min[0] + baffle_max[0])
            by_mid = 0.5 * (baffle_min[1] + baffle_max[1])
            baffle_thin_x = (baffle_max[0] - baffle_min[0]) <= (baffle_max[1] - baffle_min[1])
            reaches_floor = baffle_min[2] <= box_min[2] + 1.0e-3
            z_min_step = wp.min(pz, qz0)
            z_hits = (pz > bz0 or qz0 > bz0) and (z_min_step < bz1)
            under_pass = (not reaches_floor) and (qz0 <= bz0) and (pz <= bz0)
            if z_hits and (not under_pass):
                if baffle_thin_x:
                    y_hits = (py > by0 and py < by1) or (qy0 > by0 and qy0 < by1)
                    if y_hits:
                        if qx0 <= bx_mid and px > bx0:
                            if (
                                (not reaches_floor)
                                and (px < bx1)
                                and (pz - bz0) <= (px - bx0)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                px = bx0
                                if vx > 0.0:
                                    vx = 0.0
                        elif qx0 > bx_mid and px < bx1:
                            if (
                                (not reaches_floor)
                                and (px > bx0)
                                and (pz - bz0) <= (bx1 - px)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                px = bx1
                                if vx < 0.0:
                                    vx = 0.0
                else:
                    x_hits = (px > bx0 and px < bx1) or (qx0 > bx0 and qx0 < bx1)
                    if x_hits:
                        if qy0 <= by_mid and py > by0:
                            if (
                                (not reaches_floor)
                                and (py < by1)
                                and (pz - bz0) <= (py - by0)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                py = by0
                                if vy > 0.0:
                                    vy = 0.0
                        elif qy0 > by_mid and py < by1:
                            if (
                                (not reaches_floor)
                                and (py > by0)
                                and (pz - bz0) <= (by1 - py)
                                and (qz0 <= bz0 + 0.005)
                            ):
                                pz = bz0
                                if vz > 0.0:
                                    vz = 0.0
                            else:
                                py = by1
                                if vy < 0.0:
                                    vy = 0.0

        # 3. Optional moving piston seal (top-pushing, bottom-supporting, or bidirectional)
        if piston_body_idx >= 0:
            if px >= piston_x_min and px <= piston_x_max and py >= piston_y_min and py <= piston_y_max:
                tf = body_q[piston_body_idx]
                qd_b = body_qd[piston_body_idx]
                v_piston_z = qd_b[2]
                z_piston_end = wp.transform_get_translation(tf)[2] + v_piston_z * dt
                z_cap = z_piston_end + piston_local_z_bottom - margin
                if seal_bottom != 0 and z_cap < z_lo:
                    z_cap = z_lo
                z_floor = z_piston_end + piston_local_z_top + margin

                vz_old = vz
                hit = int(0)
                if piston_side_mode == 1:
                    if pz > z_cap:
                        pz = z_cap
                        if vz > v_piston_z:
                            vz = v_piston_z
                        hit = 1
                elif piston_side_mode == -1:
                    if pz < z_floor:
                        pz = z_floor
                        if vz < v_piston_z:
                            vz = v_piston_z
                        hit = 1
                else:
                    if pz > z_cap and pz < z_floor:
                        z_mid = z_piston_end + 0.5 * (piston_local_z_bottom + piston_local_z_top)
                        if pz <= z_mid:
                            pz = z_cap
                            if vz > v_piston_z:
                                vz = v_piston_z
                        else:
                            pz = z_floor
                            if vz < v_piston_z:
                                vz = v_piston_z
                        hit = 1

                if hit != 0:
                    m_i = particle_mass[i]
                    if m_i > 0.0:
                        # Exact Newton 3rd law: top-cap yields Fz >= 0; bottom-support yields Fz <= 0
                        wp.atomic_add(piston_reaction_fz, 0, m_i * (vz_old - vz) * inv_dt)

        particle_q[i] = wp.vec3(px, py, pz)
        particle_qd[i] = wp.vec3(vx, vy, vz)

    _SEAL_KERNEL = project_particles_analytic_seal_kernel
    return _SEAL_KERNEL


class AnalyticSDFSealGPU:
    """Zero-sync GPU analytic vessel + bidirectional moving-piston seal attached to SolverImplicitMPM."""

    def __init__(self, config: AnalyticVesselSealConfig, device: Any = None) -> None:
        import warp as wp

        self.config = config
        self.device = device
        self.kernel = _get_seal_kernel()
        self.piston_reaction_fz = wp.zeros(1, dtype=float, device=device)
        # Optional zero-copy override for un-rewound body_qd supplied by SolverCoupledN
        self.body_qd_override: Any | None = None

    def project(self, state_in: Any, state_out: Any, model: Any, dt: float) -> None:
        import warp as wp

        if state_out.particle_q is None or state_out.particle_qd is None:
            return
        n = int(state_out.particle_q.shape[0])
        if n <= 0:
            return
        cfg = self.config
        self.piston_reaction_fz.zero_()
        body_q = (
            state_in.body_q
            if state_in.body_q is not None
            else wp.zeros(1, dtype=wp.transform, device=self.device)
        )
        src_qd = self.body_qd_override if self.body_qd_override is not None else state_in.body_qd
        body_qd = (
            src_qd
            if src_qd is not None
            else wp.zeros(1, dtype=wp.spatial_vector, device=self.device)
        )
        pmass = (
            model.particle_mass
            if getattr(model, "particle_mass", None) is not None
            else wp.ones(n, dtype=float, device=self.device)
        )
        dt_f = max(float(dt), 1.0e-8)
        prev_q = state_in.particle_q if getattr(state_in, "particle_q", None) is not None else state_out.particle_q
        wp.launch(
            self.kernel,
            dim=n,
            inputs=[
                state_out.particle_q,
                prev_q,
                state_out.particle_qd,
                pmass,
                body_q,
                body_qd,
                wp.vec3(*cfg.box_min),
                wp.vec3(*cfg.box_max),
                1 if cfg.seal_bottom else 0,
                1 if cfg.seal_top else 0,
                wp.vec3(*cfg.baffle_min),
                wp.vec3(*cfg.baffle_max),
                int(cfg.piston_body_idx),
                piston_side_to_mode(cfg.piston_side),
                float(cfg.piston_xy_min[0]),
                float(cfg.piston_xy_max[0]),
                float(cfg.piston_xy_min[1]),
                float(cfg.piston_xy_max[1]),
                float(cfg.piston_local_z_bottom),
                float(cfg.piston_local_z_top),
                float(cfg.margin),
                dt_f,
                1.0 / dt_f,
                self.piston_reaction_fz,
            ],
            device=self.device,
        )
