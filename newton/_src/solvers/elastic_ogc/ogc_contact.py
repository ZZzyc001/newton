# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""OGC (Offset Geometric Contact, Chen/Macklin et al., SIGGRAPH 2025) local safety bubbles.

Provides:
  - Smooth C^2 cubic barrier energy, gradient, and SPD Hessian for contact offset d_hat
  - A general obstacle table (half-spaces of any normal, oriented boxes, spheres, capsules; static,
    kinematic or rigid-block driven) contacted by boundary vertices with offset surfaces (cloth half
    thickness) and lagged mollified Coulomb friction on the relative tangential displacement
  - Rigid-block coupling terms (generalized gradient, Gauss-Newton block and Schur coupling columns)
  - Unified 4-node VF (vertex-triangle) & EE (edge-edge) cloth self-contact OGC stencils on offset surfaces
  - Per-vertex local trust-region safety radius r_i = gamma * max(d_i, r_min)
  - Local displacement clamping (||dx_i|| <= r_i) requiring ZERO global CCD line search
  - Hotspot ratio telemetry eta = max_i (||dx_i|| / r_i) for multi-rate SolverCoupledN
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class OGCContactConfig:
    """Configuration for Offset Geometric Contact local safety bubbles."""

    enabled: bool = True
    floor_z: float = 0.0
    d_hat: float = 0.005  # floor contact activation offset [m]
    stiffness: float = 5000.0  # floor cubic barrier stiffness [N]
    safety_gamma: float = 0.45  # trust-region fraction of clearance (0 < gamma < 0.5)
    min_clearance: float = 1.0e-4  # floor clamp for safety radius [m]
    friction_mu: float = 0.0  # mollified Coulomb friction coefficient
    friction_eps_v: float = 1.0e-3  # IPC friction smoothing velocity [m/s]
    box_d_hat: float = 0.002  # oriented box obstacle offset [m]
    box_stiffness: float = 200.0  # oriented box obstacle cubic barrier stiffness [N]
    self_contact_enabled: bool = False  # enable VF + EE cloth self-contact OGC
    self_contact_d_hat: float = 0.0015  # self-contact activation offset [m]
    self_contact_stiffness: float = 5.0  # self-contact cubic barrier stiffness [N]
    self_contact_max_pairs: int = 65536  # GPU active stencil buffer capacity
    self_contact_offset: float = 0.0  # offset-surface distance of cloth-cloth pairs (sum of half thicknesses) [m]
    self_contact_broadphase: float = 4.0  # broadphase radius beyond offset + barrier, in units of the barrier width
    two_sided_gamma: float = 0.45  # trust-region fraction for pairs where both sides move (rigid-block obstacles)
    obstacle_offset: float = 0.0  # default offset-surface distance of vertices to obstacles [m]


def eval_ogc_cubic_barrier_cpu(d: float, d_hat: float, stiffness: float) -> tuple[float, float, float]:
    """Pure-Python C^2 cubic OGC barrier (energy, dE/dd, d2E/dd2) for unit testing."""
    if d >= d_hat:
        return 0.0, 0.0, 0.0
    s = (d_hat - d) / d_hat
    energy = (stiffness * d_hat / 3.0) * (s ** 3)
    grad = -stiffness * (s ** 2)
    hess = (2.0 * stiffness / d_hat) * s
    return energy, grad, hess


def eval_ogc_point_tri_bary_cpu(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[float, tuple[float, float, float]]:
    """Exact closest-point distance and barycentric weights (w0, w1, w2) from point p to triangle (a, b, c)."""
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        w = (1.0, 0.0, 0.0)
    else:
        bp = p - b
        d3 = float(np.dot(ab, bp))
        d4 = float(np.dot(ac, bp))
        if d3 >= 0.0 and d4 <= d3:
            w = (0.0, 1.0, 0.0)
        else:
            vc = d1 * d4 - d3 * d2
            if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                v = d1 / max(d1 - d3, 1.0e-20)
                w = (1.0 - v, v, 0.0)
            else:
                cp = p - c
                d5 = float(np.dot(ab, cp))
                d6 = float(np.dot(ac, cp))
                if d6 >= 0.0 and d5 <= d6:
                    w = (0.0, 0.0, 1.0)
                else:
                    vb = d5 * d2 - d1 * d6
                    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                        u = d2 / max(d2 - d6, 1.0e-20)
                        w = (1.0 - u, 0.0, u)
                    else:
                        va = d3 * d6 - d5 * d4
                        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                            u = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1.0e-20)
                            w = (0.0, 1.0 - u, u)
                        else:
                            denom = 1.0 / max(va + vb + vc, 1.0e-20)
                            v = vb * denom
                            u = vc * denom
                            w = (1.0 - v - u, v, u)
    q = w[0] * a + w[1] * b + w[2] * c
    return float(np.linalg.norm(p - q)), w


def eval_ogc_seg_seg_params_cpu(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> tuple[float, float, float]:
    """Exact closest-point distance and parameters (s, t) in [0, 1]^2 between segments (p1, q1) and (p2, q2)."""
    p1 = np.asarray(p1, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    if a <= 1.0e-20 and e <= 1.0e-20:
        s, t = 0.0, 0.0
    elif a <= 1.0e-20:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= 1.0e-20:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > 1.0e-20 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    c1 = p1 + s * d1
    c2 = p2 + t * d2
    return float(np.linalg.norm(c1 - c2)), s, t



# ---------------------------------------------------------------------------
# General obstacle table (half-space / OBB / sphere / capsule): CPU twins
# ---------------------------------------------------------------------------

#: Obstacle kinds of the OGC obstacle table (half-space normal = local +z through the local origin;
#: box dims = half extents; sphere dims[0] = radius; capsule dims = (radius, half length along local z)).
OBS_HALF_SPACE = 0
OBS_BOX = 1
OBS_SPHERE = 2
OBS_CAPSULE = 3


def quat_rotate_cpu(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` by the unit quaternion ``(x, y, z, w)``."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    u = q[:3]
    w = float(q[3])
    v = np.asarray(v, dtype=np.float64)
    return 2.0 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2.0 * w * np.cross(u, v)


def quat_from_z_to_cpu(n: np.ndarray) -> np.ndarray:
    """Unit quaternion ``(x, y, z, w)`` rotating local +z onto the unit vector ``n``."""
    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, n))
    if c <= -1.0 + np.finfo(np.float64).eps:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = np.cross(z, n)
    q = np.array([axis[0], axis[1], axis[2], 1.0 + c])
    return q / np.linalg.norm(q)


def eval_obstacle_sdf_cpu(kind: int, x: np.ndarray, pos: np.ndarray, quat_xyzw: np.ndarray, dims: np.ndarray):
    """Signed distance ``d`` and outward world normal ``n`` of point ``x`` to one obstacle (device twin)."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    q_inv = np.array([-q[0], -q[1], -q[2], q[3]])
    p = quat_rotate_cpu(q_inv, np.asarray(x, dtype=np.float64) - np.asarray(pos, dtype=np.float64))
    dims = np.asarray(dims, dtype=np.float64)
    if kind == OBS_HALF_SPACE:
        n_l, d = np.array([0.0, 0.0, 1.0]), float(p[2])
    elif kind == OBS_BOX:
        a = np.abs(p) - dims
        if np.any(a > 0.0):
            o = np.maximum(a, 0.0)
            d = float(np.linalg.norm(o))
            n_l = o / max(d, 1.0e-300) * np.where(p >= 0.0, 1.0, -1.0)
        else:
            k = int(np.argmax(a))
            n_l = np.zeros(3)
            n_l[k] = 1.0 if p[k] >= 0.0 else -1.0
            d = float(a[k])
    elif kind == OBS_SPHERE:
        r = float(np.linalg.norm(p))
        n_l = p / r if r > 0.0 else np.array([0.0, 0.0, 1.0])
        d = r - float(dims[0])
    elif kind == OBS_CAPSULE:
        c = np.array([0.0, 0.0, float(np.clip(p[2], -dims[1], dims[1]))])
        dv = p - c
        r = float(np.linalg.norm(dv))
        n_l = dv / r if r > 0.0 else np.array([0.0, 0.0, 1.0])
        d = r - float(dims[0])
    else:
        raise ValueError(f"unknown obstacle kind {kind}")
    return d, quat_rotate_cpu(q, n_l)


def eval_obstacle_sdf_batch_cpu(
    kind: int,
    pts: np.ndarray,
    pos: np.ndarray,
    quat_xyzw: np.ndarray,
    dims: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized CPU SDF ``(d[N], n[N, 3])`` for ``N`` points against one obstacle (matches ``eval_obstacle_sdf_cpu``)."""
    pts_a = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    pos_a = np.asarray(pos, dtype=np.float64).reshape(3)
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    q = q / max(float(np.linalg.norm(q)), 1.0e-30)
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    R = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)
    p = (pts_a - pos_a) @ R  # R^T (x - pos)
    dm = np.asarray(dims, dtype=np.float64).reshape(3)
    n = len(pts_a)
    if kind == OBS_HALF_SPACE:
        d = p[:, 2].copy()
        n_l = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (n, 1))
    elif kind == OBS_BOX:
        a = np.abs(p) - dm
        out_mask = np.any(a > 0.0, axis=1)
        d = np.empty(n, dtype=np.float64)
        n_l = np.zeros((n, 3), dtype=np.float64)
        if np.any(out_mask):
            o = np.maximum(a[out_mask], 0.0)
            do = np.linalg.norm(o, axis=1)
            d[out_mask] = do
            sgn = np.where(p[out_mask] >= 0.0, 1.0, -1.0)
            n_l[out_mask] = (o / np.maximum(do, 1.0e-300)[:, None]) * sgn
        if np.any(~out_mask):
            ai = a[~out_mask]
            pi = p[~out_mask]
            idx = np.argmax(ai, axis=1)
            rows = np.arange(len(idx))
            d[~out_mask] = ai[rows, idx]
            ni = np.zeros_like(pi)
            ni[rows, idx] = np.where(pi[rows, idx] >= 0.0, 1.0, -1.0)
            n_l[~out_mask] = ni
    elif kind == OBS_SPHERE:
        r = np.linalg.norm(p, axis=1)
        d = r - float(dm[0])
        n_l = np.where(r[:, None] > 0.0, p / np.maximum(r, 1.0e-300)[:, None], np.array([[0.0, 0.0, 1.0]]))
    elif kind == OBS_CAPSULE:
        c = np.zeros_like(p)
        c[:, 2] = np.clip(p[:, 2], -float(dm[1]), float(dm[1]))
        dv = p - c
        r = np.linalg.norm(dv, axis=1)
        d = r - float(dm[0])
        n_l = np.where(r[:, None] > 0.0, dv / np.maximum(r, 1.0e-300)[:, None], np.array([[0.0, 0.0, 1.0]]))
    else:
        raise ValueError(f"unknown obstacle kind {kind}")
    return d, n_l @ R.T


def barrier_reach_cpu(d_raw: float, r_min: float, d_hat: float, entry: float, gamma_one: float) -> float:
    """CPU twin of the device ``_barrier_reach``: the full gap inside the barrier layer; outside it the reach down
    to the design compression ``d_hat (1 - entry)`` (scaled by ``1 / gamma_one``)."""
    d = max(float(d_raw), float(r_min))
    if d_raw >= d_hat and entry < 1.0:
        d = min(d, (float(d_raw) - float(d_hat) * (1.0 - float(entry))) / float(gamma_one))
    return d


def obstacle_step_fraction_cpu(x: np.ndarray, dx: np.ndarray, kind: int, pos: np.ndarray, quat_xyzw: np.ndarray,
                               dims: np.ndarray, *, offset: float, gamma: float, r_min: float, d_hat: float = 0.0,
                               entry: float = 1.0, gamma_one: float | None = None) -> float:
    """Largest fraction of ``dx`` whose approach ``-n.dx`` toward a convex obstacle stays within ``gamma d``
    (``d`` the barrier reach: a vertex outside the layer enters it at most down to the design compression)."""
    d_raw, n = eval_obstacle_sdf_cpu(kind, x, pos, quat_xyzw, dims)
    approach = -float(np.dot(n, dx))
    if approach <= 0.0:
        return 1.0
    g1 = float(gamma) if gamma_one is None else float(gamma_one)
    reach = barrier_reach_cpu(d_raw - float(offset), float(r_min), float(d_hat), float(entry), g1)
    return min(1.0, float(gamma) * reach / approach)


def eval_obstacle_contact_cpu(
    x: np.ndarray,
    x_prev: np.ndarray,
    kind: int,
    pos: np.ndarray,
    quat_xyzw: np.ndarray,
    dims: np.ndarray,
    *,
    offset: float,
    d_hat: float,
    k: float,
    mu: float,
    eps_v: float,
    h: float,
    gamma: float,
    r_min: float,
    obs_vel: np.ndarray | None = None,
    obs_omega: np.ndarray | None = None,
    obs_center: np.ndarray | None = None,
) -> dict:
    """One boundary vertex against one obstacle, exactly as ``add_obstacle_contacts_kernel``.

    Offset-surface cubic barrier ``d = sdf(x) - offset``, lagged mollified Coulomb friction on the relative
    tangential displacement ``u_t = (I - n n^T)((x - x_prev) - (v_o + w_o x (x - c_o)) h)``.
    Returns ``grad`` (3,), PSD ``hess`` (3, 3), the safety radius, ``d``, ``n`` and the normal force.
    """
    d_raw, n = eval_obstacle_sdf_cpu(kind, x, pos, quat_xyzw, dims)
    d = d_raw - float(offset)
    out = {"grad": np.zeros(3), "hess": np.zeros((3, 3)), "safety_r": float(gamma) * max(d, float(r_min)),
           "d": d, "n": n, "f_n": 0.0}  # safety_r: the bound on the approach n.dx (directional, see step limit)
    if d >= d_hat:
        return out
    s = (d_hat - d) / d_hat
    fn = k * s * s
    hn = 2.0 * k * s / d_hat
    nn = np.outer(n, n)
    g = -fn * n
    H = hn * nn
    if mu > 0.0:
        v_o = np.zeros(3) if obs_vel is None else np.asarray(obs_vel, dtype=np.float64)
        w_o = np.zeros(3) if obs_omega is None else np.asarray(obs_omega, dtype=np.float64)
        c_o = np.asarray(pos, dtype=np.float64) if obs_center is None else np.asarray(obs_center, dtype=np.float64)
        u_rel = (np.asarray(x, dtype=np.float64) - np.asarray(x_prev, dtype=np.float64)) - (v_o + np.cross(w_o, x - c_o)) * h
        v_t = (u_rel - np.dot(u_rel, n) * n) / h
        vn = math.sqrt(float(np.dot(v_t, v_t)) + eps_v * eps_v)
        coeff = mu * fn / vn
        g = g + coeff * v_t
        H = H + (coeff / h) * (np.eye(3) - nn)
    out.update(grad=g, hess=H, f_n=fn)
    return out


_OGC_KERNELS = None


def get_ogc_kernels():
    global _OGC_KERNELS
    if _OGC_KERNELS is not None:
        return _OGC_KERNELS

    import warp as wp

    # With postponed annotations Warp resolves parameter types from the function globals + closure:
    # bind wp module-wide so functions whose body does not reference wp still resolve their annotations.
    globals()["wp"] = wp

    @wp.func
    def _closest_bary_point_tri(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
        """Ericson `5.1.5 exact closest point on triangle (a, b, c) as barycentric weights (w0, w1, w2)."""
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = wp.dot(ab, ap)
        d2 = wp.dot(ac, ap)
        if d1 <= 0.0 and d2 <= 0.0:
            return wp.vec3(1.0, 0.0, 0.0)

        bp = p - b
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= 0.0 and d4 <= d3:
            return wp.vec3(0.0, 1.0, 0.0)

        vc = d1 * d4 - d3 * d2
        if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
            v = d1 / wp.max(d1 - d3, 1.0e-18)
            return wp.vec3(1.0 - v, v, 0.0)

        cp = p - c
        d5 = wp.dot(ab, cp)
        d6 = wp.dot(ac, cp)
        if d6 >= 0.0 and d5 <= d6:
            return wp.vec3(0.0, 0.0, 1.0)

        vb = d5 * d2 - d1 * d6
        if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
            u = d2 / wp.max(d2 - d6, 1.0e-18)
            return wp.vec3(1.0 - u, 0.0, u)

        va = d3 * d6 - d5 * d4
        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
            u = (d4 - d3) / wp.max((d4 - d3) + (d5 - d6), 1.0e-18)
            return wp.vec3(0.0, 1.0 - u, u)

        denom = 1.0 / wp.max(va + vb + vc, 1.0e-18)
        v = vb * denom
        u = vc * denom
        return wp.vec3(1.0 - v - u, v, u)

    @wp.func
    def _closest_params_seg_seg(p1: wp.vec3, q1: wp.vec3, p2: wp.vec3, q2: wp.vec3) -> wp.vec2:
        """Ericson `5.1.9 exact closest-point parameters (s, t) in [0, 1]^2 for segments (p1, q1), (p2, q2)."""
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        a = wp.dot(d1, d1)
        e = wp.dot(d2, d2)
        f = wp.dot(d2, r)
        if a <= 1.0e-18 and e <= 1.0e-18:
            return wp.vec2(0.0, 0.0)
        if a <= 1.0e-18:
            return wp.vec2(0.0, wp.clamp(f / e, 0.0, 1.0))
        c = wp.dot(d1, r)
        if e <= 1.0e-18:
            return wp.vec2(wp.clamp(-c / a, 0.0, 1.0), 0.0)
        b = wp.dot(d1, d2)
        denom = a * e - b * b
        s = wp.clamp((b * f - c * e) / denom, 0.0, 1.0) if denom > 1.0e-18 else 0.0
        t = (b * s + f) / e
        if t < 0.0:
            t = 0.0
            s = wp.clamp(-c / a, 0.0, 1.0)
        elif t > 1.0:
            t = 1.0
            s = wp.clamp((b - c) / a, 0.0, 1.0)
        return wp.vec2(s, t)

    @wp.func
    def _box_sdf_and_normal_local(p_loc: wp.vec3, he: wp.vec3) -> wp.vec4:
        """Exact signed distance d and outward unit normal (nx, ny, nz) to centered box [-he, +he]."""
        ax = wp.abs(p_loc[0]) - he[0]
        ay = wp.abs(p_loc[1]) - he[1]
        az = wp.abs(p_loc[2]) - he[2]
        if ax > 0.0 or ay > 0.0 or az > 0.0:
            ox = wp.max(ax, 0.0)
            oy = wp.max(ay, 0.0)
            oz = wp.max(az, 0.0)
            dist = wp.sqrt(ox * ox + oy * oy + oz * oz)
            inv_d = 1.0 / wp.max(dist, 1.0e-12)
            nx = (ox * inv_d) * (1.0 if p_loc[0] >= 0.0 else -1.0)
            ny = (oy * inv_d) * (1.0 if p_loc[1] >= 0.0 else -1.0)
            nz = (oz * inv_d) * (1.0 if p_loc[2] >= 0.0 else -1.0)
            return wp.vec4(nx, ny, nz, dist)
        # Inside box: push along nearest face
        if ax >= ay and ax >= az:
            return wp.vec4(1.0 if p_loc[0] >= 0.0 else -1.0, 0.0, 0.0, ax)
        if ay >= ax and ay >= az:
            return wp.vec4(0.0, 1.0 if p_loc[1] >= 0.0 else -1.0, 0.0, ay)
        return wp.vec4(0.0, 0.0, 1.0 if p_loc[2] >= 0.0 else -1.0, az)


    # ------------------------------------------------------------------
    # General obstacle table (half-space / OBB / sphere / capsule)
    # ------------------------------------------------------------------

    @wp.func
    def _obstacle_sdf(kind: int, X: wp.transform, dims: wp.vec3, x: wp.vec3) -> wp.vec4:
        """World outward normal (xyz) and signed distance (w) of ``x`` to one obstacle."""
        p = wp.transform_point(wp.transform_inverse(X), x)
        n_l = wp.vec3(0.0, 0.0, 1.0)
        d = float(0.0)
        if kind == 0:
            d = p[2]
        elif kind == 1:
            res = _box_sdf_and_normal_local(p, dims)
            n_l = wp.vec3(res[0], res[1], res[2])
            d = res[3]
        elif kind == 2:
            r = wp.length(p)
            if r > 0.0:
                n_l = p / r
            d = r - dims[0]
        else:
            c = wp.vec3(0.0, 0.0, wp.clamp(p[2], -dims[1], dims[1]))
            dv = p - c
            r = wp.length(dv)
            if r > 0.0:
                n_l = dv / r
            d = r - dims[0]
        n_w = wp.quat_rotate(wp.transform_get_rotation(X), n_l)
        return wp.vec4(n_w[0], n_w[1], n_w[2], d)

    @wp.func
    def rb_jacobian_column(
        j: int,
        b: int,
        n_q: int,
        p: wp.vec3,
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
    ) -> wp.vec3:
        """Column ``j`` of the point Jacobian of a point ``p`` rigidly attached to rigid-block body ``b``."""
        if affects[b * n_q + j] == 0:
            return wp.vec3(0.0)
        a = dof_axis[j]
        if dof_type[j] == 0:
            return a
        return wp.cross(a, p - dof_anchor[j])

    @wp.kernel
    def sync_obstacles_kernel(
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        obs_body: wp.array[int],
        obs_rb: wp.array[int],
        obs_local: wp.array[wp.transform],
        h: float,
        obs_X: wp.array[wp.transform],
        obs_v: wp.array[wp.vec3],
        obs_w: wp.array[wp.vec3],
        obs_c: wp.array[wp.vec3],
    ):
        """End-of-step pose and twist of body-attached (kinematic / externally driven) obstacles: the state
        pose advanced by its twist over the step, so the implicit solve meets the obstacle where it will be."""
        o = wp.tid()
        bi = obs_body[o]
        if bi < 0 or obs_rb[o] >= 0 or bi >= body_q.shape[0]:
            return
        Tb = body_q[bi]
        qd = body_qd[bi]
        v = wp.spatial_top(qd)
        w = wp.spatial_bottom(qd)
        R = wp.transform_get_rotation(Tb)
        wn = wp.length(w)
        if wn > 0.0:
            R = wp.normalize(wp.quat_from_axis_angle(w / wn, wn * h) * R)
        p_end = wp.transform_get_translation(Tb) + v * h
        obs_X[o] = wp.transform_multiply(wp.transform(p_end, R), obs_local[o])
        obs_v[o] = v
        obs_w[o] = w
        obs_c[o] = p_end

    @wp.kernel
    def init_inertia_kernel(
        x: wp.array[wp.vec3],
        x_hat: wp.array[wp.vec3],
        mass: wp.array[float],
        pinned: wp.array[int],
        f_ext: wp.array[wp.vec3],
        c_m: float,
        r_free: float,
        grad: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
        contact_diag: wp.array[wp.mat33],
        safety_r: wp.array[float],
        alpha_v: wp.array[float],
    ):
        """Inertia + external forces; resets the contact diagonal, safety radius and inversion step fraction."""
        i = wp.tid()
        contact_diag[i] = wp.mat33(0.0)
        alpha_v[i] = 1.0
        if pinned[i] != 0:
            grad[i] = wp.vec3(0.0)
            nodal_diag[i] = wp.mat33(0.0)
            safety_r[i] = 0.0
            return
        mi = mass[i]
        grad[i] = grad[i] + (mi * c_m) * (x[i] - x_hat[i]) - f_ext[i]
        nodal_diag[i] = (mi * c_m) * wp.identity(n=3, dtype=float)
        safety_r[i] = r_free

    @wp.kernel
    def add_obstacle_contacts_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        boundary: wp.array[int],
        v_offset: wp.array[float],
        v_mu: wp.array[float],
        v_dhat: wp.array[float],
        v_k: wp.array[float],
        v_rmin: wp.array[float],
        v_epsv: wp.array[float],
        n_obs: int,
        obs_kind: wp.array[int],
        obs_dims: wp.array[wp.vec3],
        obs_mu: wp.array[float],
        obs_k: wp.array[float],
        obs_rb: wp.array[int],
        obs_X: wp.array[wp.transform],
        obs_v: wp.array[wp.vec3],
        obs_w: wp.array[wp.vec3],
        obs_c: wp.array[wp.vec3],
        gamma_one: float,
        gamma_two: float,
        h: float,
        n_q: int,
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        grad: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
        contact_diag: wp.array[wp.mat33],
        safety_r: wp.array[float],
        rb_g: wp.array[float],
        rb_A: wp.array[float],
        rb_C: wp.array[wp.vec3],
        rb_Jc: wp.array[wp.vec3],
    ):
        """Boundary vertex vs every obstacle: offset cubic barrier, lagged friction and the rigid-block coupling
        terms (``g_q -= J^T g_c``, ``A_qq += J^T H_c J``, ``C = -H_rb J``) of moving obstacles. The non-penetration step
        bound is directional (:func:`obstacle_step_limit_kernel`), so the isotropic safety radius is untouched.

        ``rb_Jc`` (column-major, ``[j * n_verts + i]``) receives the point Jacobian ``J`` of the vertex on the rigid-block
        body it presses hardest (``C = -H_rb J`` with ``H_rb`` the summed block-obstacle Hessian), so the Schur
        columns can be formed from the small correction ``A_ss^-1 (A_ss J + C)`` instead of ``A_ss^-1 H_rb J``."""
        t = wp.tid()
        i = boundary[t]
        if pinned[i] != 0:
            return
        xi = x[i]
        dxi = xi - x_prev[i]
        off = v_offset[i]
        d_hat = v_dhat[i]
        vk = v_k[i]
        r_min = v_rmin[i]
        eps_v = v_epsv[i]
        I3 = wp.identity(n=3, dtype=float)
        g = grad[i]
        D = contact_diag[i]
        ND = nodal_diag[i]
        H_rb = wp.mat33(0.0)
        rb_best = int(-1)
        fn_best = float(-1.0)
        for o in range(n_obs):
            res = _obstacle_sdf(obs_kind[o], obs_X[o], obs_dims[o], xi)
            n = wp.vec3(res[0], res[1], res[2])
            d = res[3] - off
            rb = obs_rb[o]
            if d < d_hat:
                kb = wp.max(vk, obs_k[o])
                s = (d_hat - d) / d_hat
                fn = kb * s * s
                # Exact quadratic-secant normal tangent for f_n(s) = k s^2:
                # Given current normal load f_eq = max(n.g_other, 0), target compression is s* = sqrt(f_eq / k).
                # When backing out from deep penetration (s > s*), floor s* at s_min = s_design (= sqrt(tol), passed
                # via 1 - gamma_one) so a single back-out step lands inside the barrier layer rather than ejecting
                # outside d_hat (Hc = 0) and ping-ponging back in on the next iteration.
                f_eq = wp.max(wp.dot(n, g), 0.0)
                s_star = wp.sqrt(f_eq / kb) if kb > 0.0 else s
                s_floor = wp.min(s, 1.0 - gamma_one)
                s_tgt = wp.max(s_star, s_floor)
                hn = (kb * (s + s_tgt)) / d_hat
                nn = wp.outer(n, n)
                gc = -fn * n
                Hc = hn * nn
                mu = wp.sqrt(wp.max(v_mu[i], 0.0) * wp.max(obs_mu[o], 0.0))
                if mu > 0.0:
                    u_obs = (obs_v[o] + wp.cross(obs_w[o], xi - obs_c[o])) * h
                    u_rel = dxi - u_obs
                    v_t = (u_rel - wp.dot(u_rel, n) * n) / h
                    vt2 = wp.dot(v_t, v_t)
                    vn = wp.sqrt(vt2 + eps_v * eps_v)
                    coeff = mu * fn / vn
                    gc = gc + coeff * v_t
                    # Zero-overshoot exact/secant PSD friction tangent along v_t:
                    # Exact Hessian eigenvalue along v_t is (eps_v/vn)^2 * (coeff/h); secant majorizer is 1 * (coeff/h).
                    # Subtracting the known pre-contact vertex diagonal h * v_t^T ND v_t (strict lower bound on total
                    # diagonal curvature) yields exact Newton whenever the step stays on the sliding branch and falls
                    # back smoothly to the non-overshooting secant tangent whenever braking toward v_t = 0.
                    drop = float(0.0)
                    if vt2 > 0.0 and coeff > 0.0:
                        gf_dot = coeff * vt2
                        gt_dot = wp.dot(g + gc, v_t) - h * wp.dot(v_t, ND * v_t)
                        if gt_dot < gf_dot:
                            s_par = wp.max((eps_v * eps_v) / (vn * vn), wp.max(gt_dot, 0.0) / gf_dot)
                            drop = (1.0 - s_par) / vt2
                    Hc = Hc + (coeff / h) * (I3 - nn - drop * wp.outer(v_t, v_t))
                g = g + gc
                D = D + Hc
                ND = ND + Hc
                if rb >= 0 and n_q > 0:
                    H_rb = H_rb + Hc
                    if fn > fn_best:
                        fn_best = fn
                        rb_best = rb
                    for j in range(n_q):
                        Jj = rb_jacobian_column(j, rb, n_q, xi, dof_type, dof_axis, dof_anchor, affects)
                        if wp.dot(Jj, Jj) > 0.0:
                            wp.atomic_add(rb_g, j, -wp.dot(Jj, gc))
                            HJ = Hc * Jj
                            for k2 in range(n_q):
                                Jk = rb_jacobian_column(k2, rb, n_q, xi, dof_type, dof_axis, dof_anchor, affects)
                                wp.atomic_add(rb_A, j * n_q + k2, wp.dot(Jk, HJ))
        if rb_best >= 0:
            n_v = rb_Jc.shape[0] // n_q
            for j in range(n_q):
                Jj = rb_jacobian_column(j, rb_best, n_q, xi, dof_type, dof_axis, dof_anchor, affects)
                rb_C[i * n_q + j] = -(H_rb * Jj)
                rb_Jc[j * n_v + i] = Jj
        grad[i] = g
        contact_diag[i] = D
        nodal_diag[i] = ND

    @wp.func
    def _barrier_reach(d_raw: float, r_min: float, d_hat: float, entry: float, gamma_one: float) -> float:
        """Distance a vertex may close toward an obstacle (before the one-/two-sided fraction is applied).

        Inside the barrier layer (``d < d_hat``) the Newton step carries the barrier curvature: the OGC bound
        ``gamma d`` applies to the full gap. Outside it the linearization carries no contact force at all, so an
        update may enter the layer only down to the design compression ``s = entry`` (``d_hat (1 - entry)``, where
        one contact vertex carries its design force): extrapolating deeper lands where the quadratic barrier force
        exceeds the physical contact force by orders of magnitude and Newton then needs ``log2(s / s*)`` halving
        iterations to back out. Written as a reach scaled by ``1 / gamma_one`` so the one-sided fraction closes
        exactly to the entry level (static / kinematic obstacles only, see :func:`obstacle_step_limit_kernel`)."""
        d = wp.max(d_raw, r_min)
        if d_raw >= d_hat and entry < 1.0:
            d = wp.min(d, (d_raw - d_hat * (1.0 - entry)) / gamma_one)
        return d

    @wp.kernel
    def obstacle_step_limit_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        pinned: wp.array[int],
        boundary: wp.array[int],
        v_offset: wp.array[float],
        v_rmin: wp.array[float],
        v_dhat: wp.array[float],
        n_obs: int,
        obs_kind: wp.array[int],
        obs_dims: wp.array[wp.vec3],
        obs_rb: wp.array[int],
        obs_X: wp.array[wp.transform],
        gamma_one: float,
        gamma_two: float,
        entry: float,
        alpha_v: wp.array[float],
    ):
        """Directional OGC bound for convex obstacles: the distance to a convex set is a convex function, so
        ``d(x + a dx) >= d(x) + a n.dx`` and ``a <= gamma d / (-n.dx)`` keeps every vertex outside while leaving
        tangential (sliding) motion unrestricted. Rigid-block obstacles move during the same update and use the
        two-sided fraction (their own approach is bounded by :func:`rb_soft_step_limit_kernel`). A vertex outside the
        barrier layer of a static / kinematic obstacle enters it at most down to the design compression
        (:func:`_barrier_reach`). Rigid-block obstacles keep the plain two-sided bound: the block's step is one fraction
        for all its contact points, so an entry bound there would brake the whole rigid body (its momentum and its
        equilibrium pose) for every vertex near the layer edge."""
        t = wp.tid()
        i = boundary[t]
        if pinned[i] != 0:
            return
        xi = x[i]
        step = dx[i]
        frac = float(1.0)
        for o in range(n_obs):
            if obs_rb[o] >= 0:
                continue
            res = _obstacle_sdf(obs_kind[o], obs_X[o], obs_dims[o], xi)
            approach = -(res[0] * step[0] + res[1] * step[1] + res[2] * step[2])
            if approach > 0.0:
                d = _barrier_reach(res[3] - v_offset[i], v_rmin[i], v_dhat[i], entry, gamma_one)
                frac = wp.min(frac, gamma_one * d / approach)
        if frac < 1.0:
            alpha_v[i] = wp.min(alpha_v[i], frac)

    @wp.kernel
    def rb_soft_step_limit_kernel(
        x: wp.array[wp.vec3],
        pinned: wp.array[int],
        boundary: wp.array[int],
        v_offset: wp.array[float],
        v_rmin: wp.array[float],
        n_obs: int,
        obs_kind: wp.array[int],
        obs_dims: wp.array[wp.vec3],
        obs_rb: wp.array[int],
        obs_X: wp.array[wp.transform],
        gamma_two: float,
        n_q: int,
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        dq: wp.array[float],
        rb_alpha: wp.array[float],
    ):
        """Rigid step fraction: a rigid-block obstacle surface may approach a vertex by at most ``gamma_two d``
        (two-sided: the vertex's own approach is bounded by the same fraction in :func:`obstacle_step_limit_kernel`)."""
        t = wp.tid()
        i = boundary[t]
        if pinned[i] != 0:
            return
        xi = x[i]
        for o in range(n_obs):
            rb = obs_rb[o]
            if rb >= 0:
                res = _obstacle_sdf(obs_kind[o], obs_X[o], obs_dims[o], xi)
                n = wp.vec3(res[0], res[1], res[2])
                d = wp.max(res[3] - v_offset[i], v_rmin[i])
                approach = float(0.0)
                for j in range(n_q):
                    approach += wp.dot(n, rb_jacobian_column(j, rb, n_q, xi, dof_type, dof_axis, dof_anchor, affects)) * dq[j]
                if approach > 0.0:
                    wp.atomic_min(rb_alpha, 0, gamma_two * d / approach)

    @wp.kernel
    def matvec_inertia_contact_kernel(
        v: wp.array[wp.vec3],
        mass: wp.array[float],
        pinned: wp.array[int],
        c_m: float,
        contact_diag: wp.array[wp.mat33],
        Av: wp.array[wp.vec3],
    ):
        """Inertia + per-vertex contact 3x3 blocks; zeroes pinned rows (must run last in the mat-vec)."""
        i = wp.tid()
        if pinned[i] != 0:
            Av[i] = wp.vec3(0.0)
            return
        Av[i] = Av[i] + (mass[i] * c_m) * v[i] + contact_diag[i] * v[i]

    @wp.kernel
    def clamped_update_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        pinned: wp.array[int],
        safety_r: wp.array[float],
        alpha_v: wp.array[float],
        active: wp.array[int],
        out_hotspot_ratio: wp.array[float],
    ):
        """Newton update scaled by the inversion-guard fraction and clamped to the OGC safety bubble."""
        i = wp.tid()
        if active[0] == 0 or pinned[i] != 0:
            return
        step = alpha_v[i] * dx[i]
        nrm = wp.length(step)
        rmax = safety_r[i]
        if nrm > 0.0:
            wp.atomic_max(out_hotspot_ratio, 0, nrm / wp.max(rmax, nrm * 1.0e-30))
        if nrm > rmax:
            step = step * (rmax / nrm)
        x[i] = x[i] + step

    # --- Unified 4-Node OGC Cloth Self-Contact (VF + EE) on offset surfaces ---

    @wp.kernel
    def build_vf_self_contacts_kernel(
        x: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        r_broad: float,
        d_hat: float,
        offset: float,
        gamma: float,
        min_clear: float,
        max_contacts: int,
        contact_count: wp.array[int],
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        safety_r: wp.array[float],
    ):
        """Broadphase + exact VF closest-point active stencil builder + OGC safety radius shrink.

        Distances are offset surfaces: ``d = |p - q| - offset`` (cloth-cloth offset = thickness)."""
        v, t_idx = wp.tid()
        tri = tris[t_idx]
        a = tri[0]; b = tri[1]; c = tri[2]
        if v == a or v == b or v == c:
            return
        pv = x[v]
        pa = x[a]; pb = x[b]; pc = x[c]
        if pv[0] < wp.min(pa[0], wp.min(pb[0], pc[0])) - r_broad:
            return
        if pv[0] > wp.max(pa[0], wp.max(pb[0], pc[0])) + r_broad:
            return
        if pv[1] < wp.min(pa[1], wp.min(pb[1], pc[1])) - r_broad:
            return
        if pv[1] > wp.max(pa[1], wp.max(pb[1], pc[1])) + r_broad:
            return
        if pv[2] < wp.min(pa[2], wp.min(pb[2], pc[2])) - r_broad:
            return
        if pv[2] > wp.max(pa[2], wp.max(pb[2], pc[2])) + r_broad:
            return

        bary = _closest_bary_point_tri(pv, pa, pb, pc)
        q = bary[0] * pa + bary[1] * pb + bary[2] * pc
        d_raw = wp.length(pv - q)
        if d_raw >= r_broad:
            return
        d = d_raw - offset

        r_pair = gamma * wp.max(d, min_clear)
        wp.atomic_min(safety_r, v, r_pair)
        wp.atomic_min(safety_r, a, r_pair)
        wp.atomic_min(safety_r, b, r_pair)
        wp.atomic_min(safety_r, c, r_pair)

        if d < d_hat:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                contact_ids[slot] = wp.vec4i(v, a, b, c)
                contact_w[slot] = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])

    @wp.kernel
    def build_ee_self_contacts_kernel(
        x: wp.array[wp.vec3],
        edges: wp.array[wp.vec2i],
        r_broad: float,
        d_hat: float,
        offset: float,
        gamma: float,
        min_clear: float,
        max_contacts: int,
        contact_count: wp.array[int],
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        safety_r: wp.array[float],
    ):
        """Broadphase + exact EE closest-point active stencil builder + OGC safety radius shrink (offset surfaces)."""
        e1, e2 = wp.tid()
        if e1 >= e2:
            return
        ed1 = edges[e1]; ed2 = edges[e2]
        u1 = ed1[0]; v1 = ed1[1]
        u2 = ed2[0]; v2 = ed2[1]
        if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
            return
        p1 = x[u1]; q1 = x[v1]
        p2 = x[u2]; q2 = x[v2]
        if wp.max(p1[0], q1[0]) < wp.min(p2[0], q2[0]) - r_broad:
            return
        if wp.min(p1[0], q1[0]) > wp.max(p2[0], q2[0]) + r_broad:
            return
        if wp.max(p1[1], q1[1]) < wp.min(p2[1], q2[1]) - r_broad:
            return
        if wp.min(p1[1], q1[1]) > wp.max(p2[1], q2[1]) + r_broad:
            return
        if wp.max(p1[2], q1[2]) < wp.min(p2[2], q2[2]) - r_broad:
            return
        if wp.min(p1[2], q1[2]) > wp.max(p2[2], q2[2]) + r_broad:
            return

        st = _closest_params_seg_seg(p1, q1, p2, q2)
        s = st[0]; t = st[1]
        c1 = (1.0 - s) * p1 + s * q1
        c2 = (1.0 - t) * p2 + t * q2
        d_raw = wp.length(c1 - c2)
        if d_raw >= r_broad:
            return
        d = d_raw - offset

        r_pair = gamma * wp.max(d, min_clear)
        wp.atomic_min(safety_r, u1, r_pair)
        wp.atomic_min(safety_r, v1, r_pair)
        wp.atomic_min(safety_r, u2, r_pair)
        wp.atomic_min(safety_r, v2, r_pair)

        if d < d_hat:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                contact_ids[slot] = wp.vec4i(u1, v1, u2, v2)
                contact_w[slot] = wp.vec4(1.0 - s, s, -(1.0 - t), -t)

    @wp.kernel
    def vf_relative_step_fraction_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        alpha_v: wp.array[float],
        tris: wp.array[wp.vec3i],
        r_broad: float,
        offset: float,
        gamma: float,
        min_clear: float,
        frac: wp.array[float],
    ):
        """Common step fraction from the relative motion of VF pairs inside the broadphase radius: with every
        vertex scaled by the same fraction s, the offset distance drops by at most s max_k |s_k - s_v|
        (distance to a triangle is 1-Lipschitz in its vertices), so pairs moving together are not limited."""
        v, t_idx = wp.tid()
        tri = tris[t_idx]
        a = tri[0]; b = tri[1]; c = tri[2]
        if v == a or v == b or v == c:
            return
        pv = x[v]
        pa = x[a]; pb = x[b]; pc = x[c]
        if pv[0] < wp.min(pa[0], wp.min(pb[0], pc[0])) - r_broad or pv[0] > wp.max(pa[0], wp.max(pb[0], pc[0])) + r_broad:
            return
        if pv[1] < wp.min(pa[1], wp.min(pb[1], pc[1])) - r_broad or pv[1] > wp.max(pa[1], wp.max(pb[1], pc[1])) + r_broad:
            return
        if pv[2] < wp.min(pa[2], wp.min(pb[2], pc[2])) - r_broad or pv[2] > wp.max(pa[2], wp.max(pb[2], pc[2])) + r_broad:
            return
        bary = _closest_bary_point_tri(pv, pa, pb, pc)
        q = bary[0] * pa + bary[1] * pb + bary[2] * pc
        d_raw = wp.length(pv - q)
        if d_raw >= r_broad:
            return
        sv = alpha_v[v] * dx[v]
        rel = wp.max(wp.length(alpha_v[a] * dx[a] - sv),
                     wp.max(wp.length(alpha_v[b] * dx[b] - sv), wp.length(alpha_v[c] * dx[c] - sv)))
        if rel > 0.0:
            wp.atomic_min(frac, 0, gamma * wp.max(d_raw - offset, min_clear) / rel)

    @wp.kernel
    def ee_relative_step_fraction_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        alpha_v: wp.array[float],
        edges: wp.array[wp.vec2i],
        r_broad: float,
        offset: float,
        gamma: float,
        min_clear: float,
        frac: wp.array[float],
    ):
        """EE counterpart of :func:`vf_relative_step_fraction_kernel` (perturbation of both segments)."""
        e1, e2 = wp.tid()
        if e1 >= e2:
            return
        ed1 = edges[e1]; ed2 = edges[e2]
        u1 = ed1[0]; v1 = ed1[1]
        u2 = ed2[0]; v2 = ed2[1]
        if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
            return
        p1 = x[u1]; q1 = x[v1]
        p2 = x[u2]; q2 = x[v2]
        if wp.max(p1[0], q1[0]) < wp.min(p2[0], q2[0]) - r_broad or wp.min(p1[0], q1[0]) > wp.max(p2[0], q2[0]) + r_broad:
            return
        if wp.max(p1[1], q1[1]) < wp.min(p2[1], q2[1]) - r_broad or wp.min(p1[1], q1[1]) > wp.max(p2[1], q2[1]) + r_broad:
            return
        if wp.max(p1[2], q1[2]) < wp.min(p2[2], q2[2]) - r_broad or wp.min(p1[2], q1[2]) > wp.max(p2[2], q2[2]) + r_broad:
            return
        st = _closest_params_seg_seg(p1, q1, p2, q2)
        c1 = (1.0 - st[0]) * p1 + st[0] * q1
        c2 = (1.0 - st[1]) * p2 + st[1] * q2
        d_raw = wp.length(c1 - c2)
        if d_raw >= r_broad:
            return
        s0 = alpha_v[u1] * dx[u1]
        rel = wp.length(alpha_v[v1] * dx[v1] - s0) + wp.max(wp.length(alpha_v[u2] * dx[u2] - s0),
                                                             wp.length(alpha_v[v2] * dx[v2] - s0))
        if rel > 0.0:
            wp.atomic_min(frac, 0, gamma * wp.max(d_raw - offset, min_clear) / rel)

    @wp.kernel
    def step_sum_kernel(dx: wp.array[wp.vec3], alpha_v: wp.array[float], acc: wp.array[wp.vec3]):
        i = wp.tid()
        wp.atomic_add(acc, 0, alpha_v[i] * dx[i])

    @wp.kernel
    def far_pair_fraction_kernel(
        dx: wp.array[wp.vec3],
        alpha_v: wp.array[float],
        acc: wp.array[wp.vec3],
        inv_n: float,
        clearance: float,
        gamma: float,
        frac: wp.array[float],
    ):
        """Pairs outside the broadphase radius are at least ``clearance`` apart: bound their relative motion
        (at most twice the largest deviation from the mean step) by ``gamma clearance``."""
        i = wp.tid()
        dev = wp.length(alpha_v[i] * dx[i] - acc[0] * inv_n)
        if dev > 0.0:
            wp.atomic_min(frac, 0, gamma * clearance / (2.0 * dev))

    @wp.kernel
    def assemble_stencil4_ogc_grad_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        contact_count: wp.array[int],
        max_contacts: int,
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        d_hat: float,
        offset: float,
        k_self: float,
        mu_fric: float,
        eps_v: float,
        c_v: float,
        grad: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
    ):
        """Assemble C^2 cubic OGC gradient, mollified friction, and nodal diag for active 4-node stencils."""
        cid = wp.tid()
        n_act = wp.min(contact_count[0], max_contacts)
        if cid >= n_act:
            return
        ids = contact_ids[cid]
        w = contact_w[cid]
        delta = w[0] * x[ids[0]] + w[1] * x[ids[1]] + w[2] * x[ids[2]] + w[3] * x[ids[3]]
        d_raw = wp.length(delta)
        d = d_raw - offset
        if d >= d_hat:
            return
        if d_raw > 1.0e-10:
            n = delta / d_raw
        else:
            d_prev = w[0] * x_prev[ids[0]] + w[1] * x_prev[ids[1]] + w[2] * x_prev[ids[2]] + w[3] * x_prev[ids[3]]
            dp_len = wp.length(d_prev)
            n = (d_prev / dp_len) if dp_len > 1.0e-10 else wp.vec3(0.0, 0.0, 1.0)

        s = (d_hat - d) / d_hat
        fn = k_self * s * s
        hn = (2.0 * k_self * s) / d_hat
        nn = wp.outer(n, n)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        f_fric = wp.vec3(0.0)
        hf = float(0.0)
        if mu_fric > 0.0 and fn > 0.0:
            d_prev = w[0] * x_prev[ids[0]] + w[1] * x_prev[ids[1]] + w[2] * x_prev[ids[2]] + w[3] * x_prev[ids[3]]
            v_rel = (delta - d_prev) * c_v
            v_t = v_rel - wp.dot(v_rel, n) * n
            vn = wp.sqrt(wp.dot(v_t, v_t) + eps_v * eps_v)
            coeff = (mu_fric * fn) / vn
            f_fric = coeff * v_t
            hf = coeff * c_v

        for a in range(4):
            va = ids[a]
            wa = w[a]
            if pinned[va] != 0 or wp.abs(wa) < 1.0e-12:
                continue
            wp.atomic_add(grad, va, wa * (-fn * n + f_fric))
            Haa = (wa * wa) * (hn * nn + hf * (I3 - nn))
            wp.atomic_add(nodal_diag, va, Haa)

    @wp.kernel
    def assemble_stencil4_ogc_mas_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        contact_count: wp.array[int],
        max_contacts: int,
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        d_hat: float,
        offset: float,
        k_self: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        """Assemble exact intra-cluster off-diagonal SPD blocks for active 4-node contact stencils."""
        cid = wp.tid()
        n_act = wp.min(contact_count[0], max_contacts)
        if cid >= n_act:
            return
        ids = contact_ids[cid]
        w = contact_w[cid]
        delta = w[0] * x[ids[0]] + w[1] * x[ids[1]] + w[2] * x[ids[2]] + w[3] * x[ids[3]]
        d_raw = wp.length(delta)
        d = d_raw - offset
        if d >= d_hat:
            return
        if d_raw > 1.0e-10:
            n = delta / d_raw
        else:
            d_prev = w[0] * x_prev[ids[0]] + w[1] * x_prev[ids[1]] + w[2] * x_prev[ids[2]] + w[3] * x_prev[ids[3]]
            dp_len = wp.length(d_prev)
            n = (d_prev / dp_len) if dp_len > 1.0e-10 else wp.vec3(0.0, 0.0, 1.0)
        s = (d_hat - d) / d_hat
        hn = (2.0 * k_self * s) / d_hat
        nn = wp.outer(n, n)

        for a in range(4):
            va = ids[a]
            wa = w[a]
            if pinned[va] != 0 or wp.abs(wa) < 1.0e-12:
                continue
            ca = fine_to_cluster[va]
            sa = fine_to_slot[va]
            for b in range(4):
                if a == b:
                    continue  # diagonal already accumulated via nodal_diag
                vb = ids[b]
                wb = w[b]
                if pinned[vb] != 0 or wp.abs(wb) < 1.0e-12 or fine_to_cluster[vb] != ca:
                    continue
                sb = fine_to_slot[vb]
                Hab = (hn * wa * wb) * nn
                base = ca * (block_dim * block_dim)
                r0 = sa * 3; c0 = sb * 3
                for r in range(3):
                    for col in range(3):
                        wp.atomic_add(level_blocks, base + (r0 + r) * block_dim + (c0 + col), Hab[r, col])

    @wp.kernel
    def matvec_stencil4_ogc_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        pinned: wp.array[int],
        contact_count: wp.array[int],
        max_contacts: int,
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        d_hat: float,
        offset: float,
        k_self: float,
        mu_fric: float,
        eps_v: float,
        c_v: float,
        Av: wp.array[wp.vec3],
    ):
        """Exact SPD matrix-free Hessian-vector product for active 4-node OGC stencils."""
        cid = wp.tid()
        n_act = wp.min(contact_count[0], max_contacts)
        if cid >= n_act:
            return
        ids = contact_ids[cid]
        w = contact_w[cid]
        delta = w[0] * x[ids[0]] + w[1] * x[ids[1]] + w[2] * x[ids[2]] + w[3] * x[ids[3]]
        d_raw = wp.length(delta)
        d = d_raw - offset
        if d >= d_hat:
            return
        if d_raw > 1.0e-10:
            n = delta / d_raw
        else:
            d_prev = w[0] * x_prev[ids[0]] + w[1] * x_prev[ids[1]] + w[2] * x_prev[ids[2]] + w[3] * x_prev[ids[3]]
            dp_len = wp.length(d_prev)
            n = (d_prev / dp_len) if dp_len > 1.0e-10 else wp.vec3(0.0, 0.0, 1.0)
        s = (d_hat - d) / d_hat
        hn = (2.0 * k_self * s) / d_hat

        dv = w[0] * v[ids[0]] + w[1] * v[ids[1]] + w[2] * v[ids[2]] + w[3] * v[ids[3]]
        dv_n = wp.dot(dv, n)
        f_mat = (hn * dv_n) * n

        if mu_fric > 0.0:
            fn = k_self * s * s
            d_prev = w[0] * x_prev[ids[0]] + w[1] * x_prev[ids[1]] + w[2] * x_prev[ids[2]] + w[3] * x_prev[ids[3]]
            v_rel = (delta - d_prev) * c_v
            v_t = v_rel - wp.dot(v_rel, n) * n
            vn = wp.sqrt(wp.dot(v_t, v_t) + eps_v * eps_v)
            hf = (mu_fric * fn * c_v) / vn
            f_mat = f_mat + hf * (dv - dv_n * n)

        for a in range(4):
            va = ids[a]
            wa = w[a]
            if pinned[va] != 0 or wp.abs(wa) < 1.0e-12:
                continue
            wp.atomic_add(Av, va, wa * f_mat)

    _OGC_KERNELS = {
        "obstacle_sdf": _obstacle_sdf,
        "barrier_reach": _barrier_reach,
        "rb_jacobian_column": rb_jacobian_column,
        "sync_obstacles": sync_obstacles_kernel,
        "init_inertia": init_inertia_kernel,
        "add_obstacle_contacts": add_obstacle_contacts_kernel,
        "obstacle_step_limit": obstacle_step_limit_kernel,
        "rb_soft_step_limit": rb_soft_step_limit_kernel,
        "matvec_inertia_contact": matvec_inertia_contact_kernel,
        "clamped_update": clamped_update_kernel,
        "build_vf_self": build_vf_self_contacts_kernel,
        "build_ee_self": build_ee_self_contacts_kernel,
        "vf_relative_fraction": vf_relative_step_fraction_kernel,
        "ee_relative_fraction": ee_relative_step_fraction_kernel,
        "step_sum": step_sum_kernel,
        "far_pair_fraction": far_pair_fraction_kernel,
        "stencil4_grad": assemble_stencil4_ogc_grad_kernel,
        "stencil4_mas": assemble_stencil4_ogc_mas_kernel,
        "stencil4_matvec": matvec_stencil4_ogc_kernel,
    }
    return _OGC_KERNELS
