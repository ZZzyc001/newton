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
import math
from typing import Any

import numpy as np

__all__ = [
    "ALL_FACES",
    "SEAL_CAVITY_BOX",
    "SEAL_CAVITY_CYL",
    "SEAL_PISTON",
    "SEAL_SLAB",
    "AnalyticSDFSealGPU",
    "AnalyticVesselSealConfig",
    "OrientedSealConfig",
    "SealPrimitive",
    "boundary_bias_mask_cpu",
    "face_bit",
    "legacy_equivalent_config",
    "piston_side_to_mode",
    "project_particles_analytic_seal_cpu",
    "project_particles_oriented_seal_cpu",
    "seal_solid_sdf_cpu",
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


# ---------------------------------------------------------------------------
# Oriented seal primitives (cavity box / cylinder, slab, piston at any orientation)
# ---------------------------------------------------------------------------

SEAL_CAVITY_BOX = 0
SEAL_CAVITY_CYL = 1
SEAL_SLAB = 2
SEAL_PISTON = 3


def face_bit(axis: int, side: int) -> int:
    """Bit of the face ``side * e_axis`` (``side`` = -1 or +1) in a primitive's closed-face mask."""
    return 1 << (2 * int(axis) + (1 if side > 0 else 0))


ALL_FACES = (1 << 6) - 1


@dataclass
class SealPrimitive:
    """One oriented seal primitive (host description of :class:`seal_kernels.SealPrim`).

    Attributes:
        kind: ``SEAL_CAVITY_BOX``, ``SEAL_CAVITY_CYL``, ``SEAL_SLAB`` or ``SEAL_PISTON``.
        body: Rigid body carrying the primitive (``-1``: static, frame in world coordinates).
        pos, quat_xyzw: Primitive frame in the body frame (world frame when static).
        h: Half extents; cylinders use ``(R_in, R_in, H / 2)`` around the local z axis.
        closed: Closed-face bit mask of cavities (:func:`face_bit`).
        foot_lo, foot_hi: Piston footprint (bore cross-section) along the two lateral axes
            ``(axis + 1) % 3`` and ``(axis + 2) % 3`` of the primitive frame.
        axis: Slab normal / piston axis in the primitive frame.
        fluid_side: Piston side holding fluid along ``+axis`` (``+1``), ``-axis`` (``-1``) or both (``0``).
        margin: Distance kept from the solid surface [m].
        shell: Wall thickness of cavities [m] (start-of-step region governed by the cavity).
        slot: Reaction slot of a dynamic body (``-1``: no reaction).
    """

    kind: int
    body: int = -1
    pos: tuple = (0.0, 0.0, 0.0)
    quat_xyzw: tuple = (0.0, 0.0, 0.0, 1.0)
    h: tuple = (0.0, 0.0, 0.0)
    closed: int = ALL_FACES
    foot_lo: tuple = (0.0, 0.0)
    foot_hi: tuple = (0.0, 0.0)
    axis: int = 2
    fluid_side: int = 0
    margin: float = 0.0
    shell: float = 0.0
    slot: int = -1


@dataclass
class OrientedSealConfig:
    """Seal primitives of one solver, reaction slot count and the legacy-kernel equivalent when one exists.

    ``legacy`` holds the :class:`AnalyticVesselSealConfig` that the axis-aligned kernel projects identically;
    the oriented kernel runs only when it is ``None``. ``slot_body`` maps reaction slots to body indices.
    """

    prims: list
    n_slots: int = 0
    slot_body: tuple = ()
    legacy: AnalyticVesselSealConfig | None = None


def _qrot(q_xyzw, v) -> np.ndarray:
    x, y, z, w = (float(c) for c in q_xyzw)
    u = np.array([x, y, z])
    v = np.asarray(v, dtype=np.float64)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _qmul(a, b) -> np.ndarray:
    ax, ay, az, aw = (float(c) for c in a)
    bx, by, bz, bw = (float(c) for c in b)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _qinv(q) -> np.ndarray:
    x, y, z, w = (float(c) for c in q)
    return np.array([-x, -y, -z, w])


def _tf_mul(a, b) -> tuple[np.ndarray, np.ndarray]:
    """Compose transforms ``(p, q_xyzw)``: ``a * b``."""
    return np.asarray(a[0], dtype=np.float64) + _qrot(a[1], b[0]), _qmul(a[1], b[1])


def _tf_inv_point(tf, x) -> np.ndarray:
    return _qrot(_qinv(tf[1]), np.asarray(x, dtype=np.float64) - np.asarray(tf[0], dtype=np.float64))


def _tf_point(tf, x) -> np.ndarray:
    return np.asarray(tf[0], dtype=np.float64) + _qrot(tf[1], x)


def _quat_integrate(q, w, dt: float) -> np.ndarray:
    dq = _qmul((float(w[0]), float(w[1]), float(w[2]), 0.0), q)
    q1 = np.asarray(q, dtype=np.float64) + 0.5 * float(dt) * dq
    return q1 / np.linalg.norm(q1)


def _prim_frames(prim: SealPrimitive, body_q, body_qd, body_com, dt: float):
    X_bl = (np.asarray(prim.pos, dtype=np.float64), np.asarray(prim.quat_xyzw, dtype=np.float64))
    zero = np.zeros(3)
    if prim.body < 0:
        return X_bl, X_bl, zero, zero, zero, zero
    bq = np.asarray(body_q[prim.body], dtype=np.float64)
    X_b = (bq[:3], bq[3:7])
    qd = np.asarray(body_qd[prim.body], dtype=np.float64)
    v_c, w = qd[:3], qd[3:6]
    com = np.asarray(body_com[prim.body], dtype=np.float64)
    x_c0 = _tf_point(X_b, com)
    x_c1 = x_c0 + v_c * dt
    q1 = _quat_integrate(X_b[1], w, dt)
    X_b1 = (x_c1 - _qrot(q1, com), q1)
    return _tf_mul(X_b, X_bl), _tf_mul(X_b1, X_bl), x_c0, x_c1, v_c, w


def _remove_normal_cpu(v, v_s, n, outward: float) -> np.ndarray:
    vn = float(np.dot(v - v_s, n))
    return v - vn * n if vn * outward > 0.0 else v


def _project_one_cpu(prim: SealPrimitive, p, q0, v, X_s, X_e, x_c, v_c, w):
    p_l = _tf_inv_point(X_e, p)
    q_l = _tf_inv_point(X_s, q0)
    h = np.asarray(prim.h, dtype=np.float64)
    R = X_e[1]

    def v_surf(x):
        return v_c + np.cross(w, x - x_c)

    if prim.kind in (SEAL_CAVITY_BOX, SEAL_CAVITY_CYL):
        is_cyl = prim.kind == SEAL_CAVITY_CYL
        sh = float(prim.shell)
        gov = True
        for a in range(3):
            if is_cyl and a < 2:
                continue
            for s in (-1.0, 1.0):
                if prim.closed & face_bit(a, int(s)):
                    gov = gov and not (s * q_l[a] > h[a] + sh)
                else:
                    gov = gov and not (s * q_l[a] > h[a] or s * p_l[a] > h[a])
        if is_cyl and math.hypot(q_l[0], q_l[1]) > h[0] + sh:
            gov = False
        if not gov:
            return p, v
        moved = False
        if is_cyl:
            r = math.hypot(p_l[0], p_l[1])
            r_lim = h[0] - prim.margin
            if r > r_lim and r > 0.0:
                n_l = np.array([p_l[0] / r, p_l[1] / r, 0.0])
                p_l = np.array([p_l[0] * r_lim / r, p_l[1] * r_lim / r, p_l[2]])
                v = _remove_normal_cpu(v, v_surf(_tf_point(X_e, p_l)), _qrot(R, n_l), 1.0)
                moved = True
        for a in range(3):
            if is_cyl and a < 2:
                continue
            for s in (-1.0, 1.0):
                lim = h[a] - prim.margin
                if (prim.closed & face_bit(a, int(s))) and s * p_l[a] > lim:
                    p_l = p_l.copy()
                    p_l[a] = s * lim
                    e = np.zeros(3)
                    e[a] = s
                    v = _remove_normal_cpu(v, v_surf(_tf_point(X_e, p_l)), _qrot(R, e), 1.0)
                    moved = True
        if moved:
            p = _tf_point(X_e, p_l)
        return p, v

    if prim.kind == SEAL_SLAB:
        hp = h + prim.margin
        inside_end = bool(np.all(np.abs(p_l) < hp))
        inside_start = bool(np.all(np.abs(q_l) < hp))
        d = p_l - q_l
        t_near, t_far, a_near, miss = -math.inf, math.inf, -1, False
        for a in range(3):
            if d[a] == 0.0:
                miss = miss or abs(q_l[a]) > hp[a]
            else:
                t1 = (-hp[a] - q_l[a]) / d[a]
                t2 = (hp[a] - q_l[a]) / d[a]
                if min(t1, t2) > t_near:
                    t_near, a_near = min(t1, t2), a
                t_far = min(t_far, max(t1, t2))
        swept = (not miss) and a_near >= 0 and t_near <= t_far and 0.0 <= t_near <= 1.0
        s_start = -1.0 if q_l[prim.axis] < 0.0 else 1.0
        if inside_start and (inside_end or s_start * p_l[prim.axis] <= -hp[prim.axis]):
            # Started in the inflated wall: back to the start side unless it left the wall on that side
            face, s = prim.axis, s_start
        elif inside_start:
            return p, v
        elif swept:
            face, s = a_near, (-1.0 if q_l[a_near] < 0.0 else 1.0)
        elif inside_end:
            face, s = prim.axis, (-1.0 if p_l[prim.axis] < 0.0 else 1.0)
        else:
            return p, v
        p_l = p_l.copy()
        p_l[face] = s * hp[face]
        p = _tf_point(X_e, p_l)
        e = np.zeros(3)
        e[face] = s
        return p, _remove_normal_cpu(v, v_surf(p), _qrot(R, e), -1.0)

    ax = int(prim.axis)
    b, c = (ax + 1) % 3, (ax + 2) % 3
    if not (prim.foot_lo[0] <= p_l[b] <= prim.foot_hi[0] and prim.foot_lo[1] <= p_l[c] <= prim.foot_hi[1]):
        return p, v
    hax = h[ax] + prim.margin
    s = 0.0
    if prim.fluid_side != 0:
        sf = float(prim.fluid_side)
        if sf * q_l[ax] >= -hax and sf * p_l[ax] < hax:
            s = sf
    else:
        crossed = q_l[ax] * p_l[ax] < 0.0 and abs(q_l[ax]) >= hax
        if abs(p_l[ax]) < hax or crossed:
            ref = q_l[ax] if abs(q_l[ax]) >= hax else p_l[ax]
            s = -1.0 if ref < 0.0 else 1.0
    if s == 0.0:
        return p, v
    p_l = p_l.copy()
    p_l[ax] = s * hax
    p = _tf_point(X_e, p_l)
    e = np.zeros(3)
    e[ax] = s
    return p, _remove_normal_cpu(v, v_surf(p), _qrot(R, e), -1.0)


def project_particles_oriented_seal_cpu(
    particle_q: np.ndarray,
    particle_qd: np.ndarray,
    particle_mass: np.ndarray,
    body_q: np.ndarray | None,
    body_qd: np.ndarray | None,
    body_com: np.ndarray | None,
    config: OrientedSealConfig,
    dt: float,
    prev_particle_q: np.ndarray | None = None,
    accumulate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 reference of ``project_particles_oriented_seal_kernel``.

    ``body_q`` rows are ``(p, q_xyzw)``, ``body_qd`` rows ``(v_com, omega)`` and ``body_com`` the body-frame centers
    of mass. Returns ``(new_q, new_qd, reaction)`` with one ``(force, torque about the COM)`` row per reaction slot.
    """
    q = np.asarray(particle_q, dtype=np.float64).copy()
    q_prev = np.asarray(prev_particle_q, dtype=np.float64) if prev_particle_q is not None else q.copy()
    v = np.asarray(particle_qd, dtype=np.float64).copy()
    m = np.asarray(particle_mass, dtype=np.float64)
    dt_f = float(dt)
    reaction = np.zeros((max(1, int(config.n_slots)), 6))
    frames = [_prim_frames(pr, body_q, body_qd, body_com, dt_f) for pr in config.prims]
    for i in range(q.shape[0]):
        p_i, v_i = q[i].copy(), v[i].copy()
        for pr, (X_s, X_e, x_c0, x_c1, v_c, w) in zip(config.prims, frames):
            v_old = v_i.copy()
            p_i, v_i = _project_one_cpu(pr, p_i, q_prev[i], v_i, X_s, X_e, x_c1, v_c, w)
            if accumulate and pr.slot >= 0 and m[i] > 0.0:
                force = m[i] * (v_old - v_i) / dt_f
                reaction[pr.slot, :3] += force
                reaction[pr.slot, 3:] += np.cross(p_i - x_c0, force)
        q[i], v[i] = p_i, v_i
    return q, v, reaction


def _sdf_box_cpu(p, lo, hi) -> float:
    c = 0.5 * (np.asarray(lo) + np.asarray(hi))
    e = 0.5 * (np.asarray(hi) - np.asarray(lo))
    d = np.abs(np.asarray(p) - c) - e
    return float(np.linalg.norm(np.maximum(d, 0.0)) + min(float(np.max(d)), 0.0))


def _sdf_cyl_cpu(p, radius: float, z_lo: float, z_hi: float) -> float:
    dr = math.hypot(p[0], p[1]) - radius
    dz = abs(p[2] - 0.5 * (z_lo + z_hi)) - 0.5 * (z_hi - z_lo)
    return float(math.hypot(max(dr, 0.0), max(dz, 0.0)) + min(max(dr, dz), 0.0))


def seal_solid_sdf_cpu(
    x: np.ndarray, prims: list, body_q: np.ndarray | None = None, reach: float = 0.0, *, thin_below: float | None = None
) -> float:
    """Float64 reference of ``seal_kernels.seal_solid_sdf`` (start-of-step frames; positive outside).

    Cavities are solid behind closed faces up to ``shell + reach``; with ``thin_below`` only slabs thinner than it
    count (``seal_kernels.thin_wall_sdf``).
    """
    d = math.inf
    for pr in prims:
        if thin_below is not None and not (pr.kind == SEAL_SLAB and 2.0 * pr.h[pr.axis] < thin_below):
            continue
        X = (np.asarray(pr.pos, dtype=np.float64), np.asarray(pr.quat_xyzw, dtype=np.float64))
        if pr.body >= 0 and body_q is not None:
            bq = np.asarray(body_q[pr.body], dtype=np.float64)
            X = _tf_mul((bq[:3], bq[3:7]), X)
        p = _tf_inv_point(X, x)
        h = np.asarray(pr.h, dtype=np.float64)
        if pr.kind == SEAL_SLAB:
            d = min(d, _sdf_box_cpu(p, -h, h))
            continue
        if pr.kind == SEAL_PISTON:
            ax = int(pr.axis)
            lo, hi = np.zeros(3), np.zeros(3)
            lo[ax], hi[ax] = -h[ax], h[ax]
            lo[(ax + 1) % 3], hi[(ax + 1) % 3] = pr.foot_lo[0], pr.foot_hi[0]
            lo[(ax + 2) % 3], hi[(ax + 2) % 3] = pr.foot_lo[1], pr.foot_hi[1]
            d = min(d, _sdf_box_cpu(p, lo, hi))
            continue
        sh = float(pr.shell) + float(reach)
        lo_o, hi_o, lo_i, hi_i = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
        for a in range(3):
            through = 2.0 * (h[a] + sh)
            c_lo = bool(pr.closed & face_bit(a, -1))
            c_hi = bool(pr.closed & face_bit(a, 1))
            lo_o[a] = -h[a] - (sh if c_lo else 0.0)
            hi_o[a] = h[a] + (sh if c_hi else 0.0)
            lo_i[a] = -h[a] - (0.0 if c_lo else through)
            hi_i[a] = h[a] + (0.0 if c_hi else through)
        if pr.kind == SEAL_CAVITY_CYL:
            d = min(d, max(_sdf_cyl_cpu(p, h[0] + sh, lo_o[2], hi_o[2]), -_sdf_cyl_cpu(p, h[0], lo_i[2], hi_i[2])))
        else:
            d = min(d, max(_sdf_box_cpu(p, lo_o, hi_o), -_sdf_box_cpu(p, lo_i, hi_i)))
    return d


HALF_CELL_DIAGONAL = 0.5 * math.sqrt(3.0)
"""Half diagonal of a unit cell: a surface closer than this to a cell center crosses the cell."""


def boundary_bias_mask_cpu(
    centers: np.ndarray, free_masks: np.ndarray, h: float, prims: list, body_q: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 reference of the cell boundary-bias mask of the volume-recovery measurement.

    ``free_masks`` are the collider free half-cell bits of each cell (8 bits). Half-cell boxes whose centers lie in a
    seal solid (thin walls; behind closed cavity faces within two cells) are cleared; a cell is biased when a seal
    wall thinner than a cell crosses it (``|sdf_thin(center)| < (sqrt 3 / 2) h``). Returns ``(seal-aware masks,
    biased)``.
    """
    centers = np.asarray(centers, dtype=np.float64)
    masks = np.asarray(free_masks, dtype=np.int64).copy()
    biased = np.zeros(len(centers), dtype=bool)
    if not prims:
        return masks, biased
    for ci, c in enumerate(centers):
        mask = int(masks[ci])
        for k in range(8):
            off = np.array([float(k // 4) - 0.5, float((k // 2) % 2) - 0.5, float(k % 2) - 0.5])
            if (mask >> k) & 1 and seal_solid_sdf_cpu(c + 0.5 * h * off, prims, body_q, 2.0 * h) < 0.0:
                mask &= ~(1 << k)
        masks[ci] = mask
        biased[ci] = abs(seal_solid_sdf_cpu(c, prims, body_q, thin_below=h)) < HALF_CELL_DIAGONAL * h
    return masks, biased


def legacy_equivalent_config(
    prims: list, margin: float, body_q0: np.ndarray | None = None
) -> AnalyticVesselSealConfig | None:
    """Axis-aligned kernel configuration projecting ``prims`` identically, or ``None``.

    Expressible: one static, unrotated box cavity with closed lateral faces, at most one static unrotated slab and
    at most one vertical piston whose frame is its unrotated body frame (the shapes of the axis-aligned
    discovery). ``body_q0`` (rows ``(p, q_xyzw)``) places the piston footprint in world coordinates.
    """
    cav = [p for p in prims if p.kind in (SEAL_CAVITY_BOX, SEAL_CAVITY_CYL)]
    slabs = [p for p in prims if p.kind == SEAL_SLAB]
    pistons = [p for p in prims if p.kind == SEAL_PISTON]
    identity = (0.0, 0.0, 0.0, 1.0)

    def unrotated(p: SealPrimitive) -> bool:
        return tuple(float(c) for c in p.quat_xyzw) == identity

    if len(cav) != 1 or len(slabs) > 1 or len(pistons) > 1:
        return None
    c = cav[0]
    lateral = face_bit(0, -1) | face_bit(0, 1) | face_bit(1, -1) | face_bit(1, 1)
    if c.kind != SEAL_CAVITY_BOX or c.body >= 0 or not unrotated(c) or (c.closed & lateral) != lateral:
        return None
    ctr, h = np.asarray(c.pos, dtype=np.float64), np.asarray(c.h, dtype=np.float64)
    kw: dict[str, Any] = {
        "box_min": tuple(float(x) for x in ctr - h),
        "box_max": tuple(float(x) for x in ctr + h),
        "seal_bottom": bool(c.closed & face_bit(2, -1)),
        "seal_top": bool(c.closed & face_bit(2, 1)),
        "margin": float(margin),
        "piston_reaction_enabled": False,
    }
    if slabs:
        s = slabs[0]
        if s.body >= 0 or not unrotated(s) or s.axis == 2:
            return None
        sc, sh = np.asarray(s.pos, dtype=np.float64), np.asarray(s.h, dtype=np.float64)
        kw["baffle_min"] = tuple(float(x) for x in sc - sh)
        kw["baffle_max"] = tuple(float(x) for x in sc + sh)
    if pistons:
        pr = pistons[0]
        if pr.body < 0 or body_q0 is None or not unrotated(pr) or pr.axis != 2:
            return None
        bq = np.asarray(body_q0[pr.body], dtype=np.float64)
        if tuple(float(x) for x in pr.pos) != (0.0, 0.0, 0.0) or tuple(float(x) for x in bq[3:7]) != identity:
            return None
        kw.update(
            {
                "piston_body_idx": int(pr.body),
                "piston_xy_min": (float(bq[0] + pr.foot_lo[0]), float(bq[1] + pr.foot_lo[1])),
                "piston_xy_max": (float(bq[0] + pr.foot_hi[0]), float(bq[1] + pr.foot_hi[1])),
                "piston_local_z_bottom": -float(pr.h[2]),
                "piston_local_z_top": float(pr.h[2]),
                "piston_side": {1: "bottom", -1: "top", 0: "both"}[int(pr.fluid_side)],
                "piston_reaction_enabled": True,
            }
        )
    return AnalyticVesselSealConfig(**kw)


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
    """Zero-sync GPU analytic seal attached to SolverImplicitMPM.

    Accepts an :class:`AnalyticVesselSealConfig` (axis-aligned kernel) or an :class:`OrientedSealConfig`; the
    latter runs the axis-aligned kernel when it carries a legacy equivalent and the oriented kernel otherwise.
    All buffers (fallback body arrays, reaction slots, primitive array) are allocated here, so :meth:`project`
    allocates nothing and can be captured.
    """

    def __init__(self, config: Any, device: Any = None) -> None:
        import warp as wp

        from .seal_kernels import SealPrim  # noqa: PLC0415

        self.device = device
        self.oriented: OrientedSealConfig | None = config if isinstance(config, OrientedSealConfig) else None
        legacy = config.legacy if self.oriented is not None else config
        # ``config`` stays the axis-aligned configuration whenever that kernel runs (coupling reads its piston)
        self.config = legacy if legacy is not None else config
        self.uses_legacy_kernel = legacy is not None
        self.kernel = _get_seal_kernel() if self.uses_legacy_kernel else None
        self.piston_reaction_fz = wp.zeros(1, dtype=float, device=device)
        self._zero_body_q = wp.zeros(1, dtype=wp.transform, device=device)
        self._zero_body_qd = wp.zeros(1, dtype=wp.spatial_vector, device=device)
        self._zero_body_com = wp.zeros(1, dtype=wp.vec3, device=device)
        self._unit_mass: Any | None = None
        prims = list(self.oriented.prims) if self.oriented is not None else []
        structs = []
        for pr in prims:
            s = SealPrim()
            s.kind = int(pr.kind)
            s.body = int(pr.body)
            s.X_bl = wp.transform(wp.vec3(*[float(c) for c in pr.pos]), wp.quat(*[float(c) for c in pr.quat_xyzw]))
            s.h = wp.vec3(*[float(c) for c in pr.h])
            s.closed = int(pr.closed)
            s.foot_lo = wp.vec2(*[float(c) for c in pr.foot_lo])
            s.foot_hi = wp.vec2(*[float(c) for c in pr.foot_hi])
            s.axis = int(pr.axis)
            s.fluid_side = int(pr.fluid_side)
            s.margin = float(pr.margin)
            s.shell = float(pr.shell)
            s.slot = int(pr.slot)
            structs.append(s)
        self.n_prims = len(structs)
        self.prims = wp.array(structs if structs else [SealPrim()], dtype=SealPrim, device=device)
        # Reaction slots of the oriented kernel (the axis-aligned kernel keeps its Fz-only piston reaction)
        self.n_slots = 0 if self.uses_legacy_kernel else int(self.oriented.n_slots if self.oriented is not None else 0)
        slot_body = list(self.oriented.slot_body) if (self.oriented is not None and self.n_slots > 0) else [-1]
        self.slot_body = wp.array([int(b) for b in slot_body], dtype=int, device=device)
        self.reaction = wp.zeros(max(1, self.n_slots), dtype=wp.spatial_vector, device=device)
        # Optional zero-copy override for un-rewound body_qd supplied by SolverCoupledN
        self.body_qd_override: Any | None = None

    def body_q_or_fallback(self, state: Any) -> Any:
        """Start-of-step body transforms of ``state`` (a preallocated identity when the model has no bodies)."""
        bq = getattr(state, "body_q", None)
        return bq if bq is not None else self._zero_body_q

    def project(
        self, state_in: Any, state_out: Any, model: Any, dt: float, accumulate: bool = True, extrapolate_bodies: bool = True
    ) -> None:
        """Project ``state_out`` particles; ``state_in`` holds the start-of-step particles and bodies.

        Args:
            accumulate: Oriented kernel: record the reaction of this projection (the solver step); post-step
                projections pass ``False`` so the harvested reaction is the step's own. The axis-aligned kernel keeps
                its Phase-1 semantics: every projection overwrites ``piston_reaction_fz`` (bit-identical legacy runs).
            extrapolate_bodies: Sweep moving primitives over ``dt`` (oriented kernel); post-step projections
                that already see end-of-step bodies pass ``False``.
        """
        import warp as wp

        if state_out.particle_q is None or state_out.particle_qd is None:
            return
        n = int(state_out.particle_q.shape[0])
        if n <= 0:
            return
        body_q = self.body_q_or_fallback(state_in)
        src_qd = self.body_qd_override if self.body_qd_override is not None else getattr(state_in, "body_qd", None)
        body_qd = src_qd if src_qd is not None else self._zero_body_qd
        pmass = getattr(model, "particle_mass", None)
        if pmass is None:
            if self._unit_mass is None or int(self._unit_mass.shape[0]) != n:
                self._unit_mass = wp.ones(n, dtype=float, device=self.device)
            pmass = self._unit_mass
        dt_f = max(float(dt), 1.0e-8)
        prev_q = state_in.particle_q if getattr(state_in, "particle_q", None) is not None else state_out.particle_q
        if self.uses_legacy_kernel:
            cfg = self.config
            out_fz = self.piston_reaction_fz
            out_fz.zero_()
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
                    out_fz,
                ],
                device=self.device,
            )
            return
        from .seal_kernels import project_particles_oriented_seal_kernel  # noqa: PLC0415

        if self.n_prims <= 0:
            return
        if accumulate:
            self.reaction.zero_()
        body_com = getattr(model, "body_com", None)
        wp.launch(
            project_particles_oriented_seal_kernel,
            dim=n,
            inputs=[
                state_out.particle_q,
                prev_q,
                state_out.particle_qd,
                pmass,
                body_q,
                body_qd,
                body_com if body_com is not None and int(body_com.shape[0]) > 0 else self._zero_body_com,
                self.prims,
                int(self.n_prims),
                dt_f if extrapolate_bodies else 0.0,
                1.0 / dt_f,
                1 if accumulate else 0,
                self.reaction,
            ],
            device=self.device,
        )
