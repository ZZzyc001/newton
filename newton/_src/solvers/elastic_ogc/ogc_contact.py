# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""OGC (Offset Geometric Contact, Chen/Macklin et al., SIGGRAPH 2025) local safety bubbles.

Provides:
  - Smooth C^2 cubic barrier energy, gradient, and SPD Hessian for contact offset d_hat
  - Floor plane barrier + mollified Coulomb friction
  - Oriented rigid box obstacle OGC barrier + mollified Coulomb friction
  - Unified 4-node VF (vertex-triangle) & EE (edge-edge) cloth self-contact OGC stencils
  - Per-vertex local trust-region safety radius r_i = gamma * max(d_i, d_min)
  - Local displacement clamping (||dx_i|| <= r_i) requiring ZERO global CCD line search
  - Hotspot ratio telemetry eta = max_i (||dx_i|| / r_i) for multi-rate SolverCoupledN
"""

from __future__ import annotations

from dataclasses import dataclass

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


_OGC_KERNELS = None


def get_ogc_kernels():
    global _OGC_KERNELS
    if _OGC_KERNELS is not None:
        return _OGC_KERNELS

    import warp as wp

    @wp.func
    def _closest_bary_point_tri(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
        """Ericson §5.1.5 exact closest point on triangle (a, b, c) as barycentric weights (w0, w1, w2)."""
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
        """Ericson §5.1.9 exact closest-point parameters (s, t) in [0, 1]^2 for segments (p1, q1), (p2, q2)."""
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

    @wp.kernel
    def add_inertia_and_ogc_floor_kernel(
        x: wp.array[wp.vec3],
        x_tilde: wp.array[wp.vec3],
        mass: wp.array[float],
        pinned: wp.array[int],
        f_ext: wp.array[wp.vec3],
        inv_h2: float,
        use_floor: int,
        floor_z: float,
        d_hat: float,
        k_ogc: float,
        gamma: float,
        min_clear: float,
        grad: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
        safety_r: wp.array[float],
    ):
        """Add inertia, external forces, and OGC C^2 floor barrier."""
        i = wp.tid()
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        if pinned[i] != 0:
            grad[i] = wp.vec3(0.0)
            nodal_diag[i] = wp.mat33(0.0)
            safety_r[i] = 0.0
            return

        mi = mass[i]
        g = grad[i] + (mi * inv_h2) * (x[i] - x_tilde[i]) - f_ext[i]
        D = (mi * inv_h2) * I3

        r_safe = 1.0e6
        if use_floor != 0:
            d = x[i][2] - floor_z
            r_safe = gamma * wp.max(d, min_clear)
            if d < d_hat:
                s = (d_hat - d) / d_hat
                g = g + wp.vec3(0.0, 0.0, -k_ogc * s * s)
                D = D + wp.mat33(
                    0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0,
                    0.0, 0.0, (2.0 * k_ogc * s) / d_hat,
                )

        grad[i] = g
        nodal_diag[i] = D
        safety_r[i] = r_safe

    @wp.kernel
    def add_floor_friction_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        floor_z: float,
        d_hat: float,
        k_ogc: float,
        mu_fric: float,
        eps_v: float,
        c_v: float,
        grad: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
    ):
        """Add mollified Coulomb floor friction gradient and SPD tangent Hessian."""
        i = wp.tid()
        if pinned[i] != 0 or mu_fric <= 0.0:
            return
        d = x[i][2] - floor_z
        if d >= d_hat:
            return
        s = (d_hat - d) / d_hat
        fn = k_ogc * s * s
        vt_x = (x[i][0] - x_prev[i][0]) * c_v
        vt_y = (x[i][1] - x_prev[i][1]) * c_v
        vn = wp.sqrt(vt_x * vt_x + vt_y * vt_y + eps_v * eps_v)
        coeff = (mu_fric * fn) / vn
        grad[i] = grad[i] + wp.vec3(coeff * vt_x, coeff * vt_y, 0.0)
        hf = coeff * c_v
        nodal_diag[i] = nodal_diag[i] + wp.mat33(hf, 0.0, 0.0, 0.0, hf, 0.0, 0.0, 0.0, 0.0)

    @wp.kernel
    def matvec_floor_friction_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        pinned: wp.array[int],
        floor_z: float,
        d_hat: float,
        k_ogc: float,
        mu_fric: float,
        eps_v: float,
        c_v: float,
        Av: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0 or mu_fric <= 0.0:
            return
        d = x[i][2] - floor_z
        if d >= d_hat:
            return
        s = (d_hat - d) / d_hat
        fn = k_ogc * s * s
        vt_x = (x[i][0] - x_prev[i][0]) * c_v
        vt_y = (x[i][1] - x_prev[i][1]) * c_v
        vn = wp.sqrt(vt_x * vt_x + vt_y * vt_y + eps_v * eps_v)
        hf = (mu_fric * fn * c_v) / vn
        Av[i] = Av[i] + wp.vec3(hf * v[i][0], hf * v[i][1], 0.0)

    @wp.kernel
    def matvec_inertia_and_ogc_floor_kernel(
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        mass: wp.array[float],
        pinned: wp.array[int],
        inv_h2: float,
        use_floor: int,
        floor_z: float,
        d_hat: float,
        k_ogc: float,
        Av: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            Av[i] = wp.vec3(0.0)
            return
        res = Av[i] + (mass[i] * inv_h2) * v[i]
        if use_floor != 0:
            d = x[i][2] - floor_z
            if d < d_hat:
                s = (d_hat - d) / d_hat
                res = res + wp.vec3(0.0, 0.0, ((2.0 * k_ogc * s) / d_hat) * v[i][2])
        Av[i] = res

    @wp.kernel
    def matvec_inertia_and_ogc_floor_arr_kernel(
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        mass: wp.array[float],
        pinned: wp.array[int],
        inv_h2: float,
        use_floor: int,
        floor_z_arr: wp.array[float],
        d_hat: float,
        k_ogc: float,
        Av: wp.array[wp.vec3],
    ):
        """CUDA-Graph-friendly variant reading dynamic floor_z from a 1-element GPU buffer."""
        i = wp.tid()
        if pinned[i] != 0:
            Av[i] = wp.vec3(0.0)
            return
        res = Av[i] + (mass[i] * inv_h2) * v[i]
        if use_floor != 0:
            d = x[i][2] - floor_z_arr[0]
            if d < d_hat:
                s = (d_hat - d) / d_hat
                res = res + wp.vec3(0.0, 0.0, ((2.0 * k_ogc * s) / d_hat) * v[i][2])
        Av[i] = res

    @wp.kernel
    def set_scalar_float_kernel(buf: wp.array[float], val: float):
        if wp.tid() == 0:
            buf[0] = val

    # --- Oriented Box Obstacle OGC Barrier + Friction ---

    @wp.kernel
    def add_box_obstacles_ogc_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        box_pos: wp.array[wp.vec3],
        box_quat: wp.array[wp.quat],
        box_vel: wp.array[wp.vec3],
        box_he: wp.array[wp.vec3],
        n_boxes: int,
        d_hat: float,
        k_box: float,
        mu_fric: float,
        eps_v: float,
        c_v: float,
        gamma: float,
        min_clear: float,
        grad: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
        safety_r: wp.array[float],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            return
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        xi = x[i]
        vi_est = (xi - x_prev[i]) * c_v
        g = grad[i]
        D = nodal_diag[i]
        r_safe = safety_r[i]

        for b in range(n_boxes):
            qb = box_quat[b]
            p_loc = wp.quat_rotate_inv(qb, xi - box_pos[b])
            res = _box_sdf_and_normal_local(p_loc, box_he[b])
            d = res[3]
            r_safe = wp.min(r_safe, gamma * wp.max(d, min_clear))
            if d < d_hat:
                n_w = wp.quat_rotate(qb, wp.vec3(res[0], res[1], res[2]))
                s = (d_hat - d) / d_hat
                fn = k_box * s * s
                hn = (2.0 * k_box * s) / d_hat
                nn = wp.outer(n_w, n_w)
                g = g - fn * n_w
                D = D + hn * nn
                if mu_fric > 0.0 and fn > 0.0:
                    v_rel = vi_est - box_vel[b]
                    v_t = v_rel - wp.dot(v_rel, n_w) * n_w
                    vn = wp.sqrt(wp.dot(v_t, v_t) + eps_v * eps_v)
                    coeff = (mu_fric * fn) / vn
                    g = g + coeff * v_t
                    D = D + (coeff * c_v) * (I3 - nn)

        grad[i] = g
        nodal_diag[i] = D
        safety_r[i] = r_safe

    @wp.kernel
    def matvec_box_obstacles_ogc_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        pinned: wp.array[int],
        box_pos: wp.array[wp.vec3],
        box_quat: wp.array[wp.quat],
        box_vel: wp.array[wp.vec3],
        box_he: wp.array[wp.vec3],
        n_boxes: int,
        d_hat: float,
        k_box: float,
        mu_fric: float,
        eps_v: float,
        c_v: float,
        Av: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            return
        xi = x[i]
        vi = v[i]
        vi_est = (xi - x_prev[i]) * c_v
        res_v = Av[i]
        for b in range(n_boxes):
            qb = box_quat[b]
            p_loc = wp.quat_rotate_inv(qb, xi - box_pos[b])
            res = _box_sdf_and_normal_local(p_loc, box_he[b])
            d = res[3]
            if d < d_hat:
                n_w = wp.quat_rotate(qb, wp.vec3(res[0], res[1], res[2]))
                s = (d_hat - d) / d_hat
                hn = (2.0 * k_box * s) / d_hat
                vn_proj = wp.dot(vi, n_w)
                res_v = res_v + (hn * vn_proj) * n_w
                if mu_fric > 0.0:
                    fn = k_box * s * s
                    v_rel = vi_est - box_vel[b]
                    v_t = v_rel - wp.dot(v_rel, n_w) * n_w
                    vn = wp.sqrt(wp.dot(v_t, v_t) + eps_v * eps_v)
                    hf = (mu_fric * fn * c_v) / vn
                    res_v = res_v + hf * (vi - vn_proj * n_w)
        Av[i] = res_v

    # --- Unified 4-Node OGC Cloth Self-Contact (VF + EE) ---

    @wp.kernel
    def build_vf_self_contacts_kernel(
        x: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        r_broad: float,
        d_hat: float,
        gamma: float,
        min_clear: float,
        max_contacts: int,
        contact_count: wp.array[int],
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        safety_r: wp.array[float],
    ):
        """Broadphase + exact VF closest-point active stencil builder + OGC safety radius shrink."""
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
        d = wp.length(pv - q)
        if d >= r_broad:
            return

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
        gamma: float,
        min_clear: float,
        max_contacts: int,
        contact_count: wp.array[int],
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        safety_r: wp.array[float],
    ):
        """Broadphase + exact EE closest-point active stencil builder + OGC safety radius shrink."""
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
        d = wp.length(c1 - c2)
        if d >= r_broad:
            return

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
    def assemble_stencil4_ogc_grad_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        contact_count: wp.array[int],
        max_contacts: int,
        contact_ids: wp.array[wp.vec4i],
        contact_w: wp.array[wp.vec4],
        d_hat: float,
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
        d = wp.length(delta)
        if d >= d_hat:
            return
        if d > 1.0e-10:
            n = delta / d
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
        d = wp.length(delta)
        if d >= d_hat:
            return
        if d > 1.0e-10:
            n = delta / d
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
        d = wp.length(delta)
        if d >= d_hat:
            return
        if d > 1.0e-10:
            n = delta / d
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

    @wp.kernel
    def ogc_clamped_update_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        pinned: wp.array[int],
        safety_r: wp.array[float],
        alpha: float,
        out_hotspot_ratio: wp.array[float],
    ):
        """Apply Newton step clamped to each vertex's local OGC safety bubble r_i."""
        i = wp.tid()
        if pinned[i] != 0:
            return
        step = alpha * dx[i]
        nrm = wp.length(step)
        rmax = safety_r[i]
        if rmax < 1.0e5 and rmax > 1.0e-12:
            wp.atomic_max(out_hotspot_ratio, 0, nrm / rmax)
        if nrm > rmax and nrm > 1.0e-12:
            step = step * (rmax / nrm)
        x[i] = x[i] + step

    _OGC_KERNELS = {
        "add_inertia_ogc": add_inertia_and_ogc_floor_kernel,
        "matvec_inertia_ogc": matvec_inertia_and_ogc_floor_kernel,
        "matvec_inertia_ogc_arr": matvec_inertia_and_ogc_floor_arr_kernel,
        "set_scalar": set_scalar_float_kernel,
        "add_floor_friction": add_floor_friction_kernel,
        "matvec_floor_friction": matvec_floor_friction_kernel,
        "add_box_ogc": add_box_obstacles_ogc_kernel,
        "matvec_box_ogc": matvec_box_obstacles_ogc_kernel,
        "build_vf_self": build_vf_self_contacts_kernel,
        "build_ee_self": build_ee_self_contacts_kernel,
        "stencil4_grad": assemble_stencil4_ogc_grad_kernel,
        "stencil4_mas": assemble_stencil4_ogc_mas_kernel,
        "stencil4_matvec": matvec_stencil4_ogc_kernel,
        "clamped_update": ogc_clamped_update_kernel,
    }
    return _OGC_KERNELS
