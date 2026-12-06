# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels of the oriented analytic seal primitives (:mod:`analytic_sdf_seal`).

Each :class:`SealPrim` is an oriented box or cylinder in the frame of a rigid body (world frame when static):

- ``CAVITY_BOX`` / ``CAVITY_CYL``: a fluid cavity (inner faces of a vessel); particles that start the step inside
  the cavity or its walls stay on the cavity side of every closed face.
- ``SLAB``: a thin solid wall (baffle, paddle); the relative particle motion, start position in the body frame at
  the start of the step to end position in the body frame at the end of the step, is swept against the
  margin-inflated box, so walls moving several thicknesses per step are not crossed.
- ``PISTON``: the face of a body sliding in a bore with a sub-voxel clearance; it acts over the bore footprint on
  its fluid side(s).

Responses keep tangential slip and remove only the approaching normal velocity relative to the solid surface; the
velocity change of every projected particle of a dynamic body is accumulated as a force and torque about the body
center of mass (exact action-reaction). The module also provides the solid signed distance of the primitives used
by the boundary-bias mask of the volume-recovery measurement.
"""

import warp as wp

SEAL_CAVITY_BOX = wp.constant(0)
SEAL_CAVITY_CYL = wp.constant(1)
SEAL_SLAB = wp.constant(2)
SEAL_PISTON = wp.constant(3)
SEAL_SDF_FAR = wp.constant(1.0e30)


@wp.struct
class SealPrim:
    """One oriented seal primitive (see the module docstring)."""

    kind: int
    body: int
    X_bl: wp.transform
    h: wp.vec3
    closed: int
    foot_lo: wp.vec2
    foot_hi: wp.vec2
    axis: int
    fluid_side: int
    margin: float
    shell: float
    slot: int


@wp.func
def _unit(a: int):
    return wp.vec3(wp.where(a == 0, 1.0, 0.0), wp.where(a == 1, 1.0, 0.0), wp.where(a == 2, 1.0, 0.0))


@wp.func
def _vset(v: wp.vec3, a: int, x: float):
    return wp.vec3(wp.where(a == 0, x, v[0]), wp.where(a == 1, x, v[1]), wp.where(a == 2, x, v[2]))


@wp.func
def _sgn(x: float):
    return wp.where(x < 0.0, -1.0, 1.0)


@wp.func
def _closed(prim: SealPrim, a: int, s: float):
    bit = 2 * a + wp.where(s > 0.0, 1, 0)
    return (prim.closed & (1 << bit)) != 0


@wp.func
def _quat_integrate(q: wp.quat, w: wp.vec3, dt: float):
    dq = wp.quat(w[0], w[1], w[2], 0.0) * q
    return wp.normalize(q + dq * (0.5 * dt))


@wp.func
def _body_start(prim: SealPrim, body_q: wp.array(dtype=wp.transform)):
    if prim.body < 0:
        return prim.X_bl
    return wp.transform_multiply(body_q[prim.body], prim.X_bl)


@wp.func
def _body_end(
    prim: SealPrim,
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    dt: float,
):
    """End-of-step primitive frame, end-of-step center of mass, COM velocity and angular velocity."""
    if prim.body < 0:
        return prim.X_bl, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    X_b = body_q[prim.body]
    qd = body_qd[prim.body]
    v_c = wp.spatial_top(qd)
    w = wp.spatial_bottom(qd)
    com = body_com[prim.body]
    x_c1 = wp.transform_point(X_b, com) + v_c * dt
    q1 = _quat_integrate(wp.transform_get_rotation(X_b), w, dt)
    X_b1 = wp.transform(x_c1 - wp.quat_rotate(q1, com), q1)
    return wp.transform_multiply(X_b1, prim.X_bl), x_c1, v_c, w


@wp.func
def _remove_normal(v: wp.vec3, v_s: wp.vec3, n: wp.vec3, outward: float):
    """Remove the relative normal velocity along ``n`` when its sign is ``outward`` (approaching the solid)."""
    vn = wp.dot(v - v_s, n)
    if vn * outward > 0.0:
        return v - vn * n
    return v


@wp.func
def _project_cavity(
    prim: SealPrim, p: wp.vec3, q0: wp.vec3, v: wp.vec3, X_s: wp.transform, X_e: wp.transform,
    x_c: wp.vec3, v_c: wp.vec3, w: wp.vec3,
):
    p_l = wp.transform_point(wp.transform_inverse(X_e), p)
    q_l = wp.transform_point(wp.transform_inverse(X_s), q0)
    h = prim.h
    sh = prim.shell
    is_cyl = prim.kind == SEAL_CAVITY_CYL
    gov = True
    for a in range(3):
        for si in range(2):
            s = float(2 * si - 1)
            lateral_cyl = is_cyl and a < 2
            if not lateral_cyl:
                if _closed(prim, a, s):
                    if s * q_l[a] > h[a] + sh:
                        gov = False
                else:
                    if s * q_l[a] > h[a] or s * p_l[a] > h[a]:
                        gov = False
    if is_cyl:
        if wp.sqrt(q_l[0] * q_l[0] + q_l[1] * q_l[1]) > h[0] + sh:
            gov = False
    if not gov:
        return p, v
    R = wp.transform_get_rotation(X_e)
    moved = False
    if is_cyl:
        r = wp.sqrt(p_l[0] * p_l[0] + p_l[1] * p_l[1])
        r_lim = h[0] - prim.margin
        if r > r_lim and r > 0.0:
            scale = r_lim / r
            n_l = wp.vec3(p_l[0] / r, p_l[1] / r, 0.0)
            p_l = wp.vec3(p_l[0] * scale, p_l[1] * scale, p_l[2])
            n = wp.quat_rotate(R, n_l)
            p_w = wp.transform_point(X_e, p_l)
            v = _remove_normal(v, v_c + wp.cross(w, p_w - x_c), n, 1.0)
            moved = True
    for a in range(3):
        if not (is_cyl and a < 2):
            for si in range(2):
                s = float(2 * si - 1)
                lim = h[a] - prim.margin
                if _closed(prim, a, s) and s * p_l[a] > lim:
                    p_l = _vset(p_l, a, s * lim)
                    n = wp.quat_rotate(R, _unit(a) * s)
                    p_w = wp.transform_point(X_e, p_l)
                    v = _remove_normal(v, v_c + wp.cross(w, p_w - x_c), n, 1.0)
                    moved = True
    if moved:
        p = wp.transform_point(X_e, p_l)
    return p, v


@wp.func
def _project_slab(
    prim: SealPrim, p: wp.vec3, q0: wp.vec3, v: wp.vec3, X_s: wp.transform, X_e: wp.transform,
    x_c: wp.vec3, v_c: wp.vec3, w: wp.vec3,
):
    p_l = wp.transform_point(wp.transform_inverse(X_e), p)
    q_l = wp.transform_point(wp.transform_inverse(X_s), q0)
    hp = prim.h + wp.vec3(prim.margin)
    inside_end = wp.abs(p_l[0]) < hp[0] and wp.abs(p_l[1]) < hp[1] and wp.abs(p_l[2]) < hp[2]
    inside_start = wp.abs(q_l[0]) < hp[0] and wp.abs(q_l[1]) < hp[1] and wp.abs(q_l[2]) < hp[2]
    d = p_l - q_l
    t_near = float(-SEAL_SDF_FAR)
    t_far = float(SEAL_SDF_FAR)
    a_near = int(-1)
    miss = False
    for a in range(3):
        if d[a] == 0.0:
            if wp.abs(q_l[a]) > hp[a]:
                miss = True
        else:
            t1 = (-hp[a] - q_l[a]) / d[a]
            t2 = (hp[a] - q_l[a]) / d[a]
            t_lo = wp.min(t1, t2)
            t_hi = wp.max(t1, t2)
            if t_lo > t_near:
                t_near = t_lo
                a_near = a
            t_far = wp.min(t_far, t_hi)
    swept = (not miss) and a_near >= 0 and t_near <= t_far and t_near >= 0.0 and t_near <= 1.0
    face = int(-1)
    s = float(1.0)
    s_start = _sgn(q_l[prim.axis])
    if inside_start:
        # Started in the inflated wall: back to the start side unless it left the wall on that side
        if inside_end or s_start * p_l[prim.axis] <= -hp[prim.axis]:
            face = prim.axis
            s = s_start
    elif swept:
        face = a_near
        s = _sgn(q_l[a_near])
    elif inside_end:
        face = prim.axis
        s = _sgn(p_l[prim.axis])
    if face < 0:
        return p, v
    p_l = _vset(p_l, face, s * hp[face])
    p = wp.transform_point(X_e, p_l)
    n = wp.quat_rotate(wp.transform_get_rotation(X_e), _unit(face) * s)
    v = _remove_normal(v, v_c + wp.cross(w, p - x_c), n, -1.0)
    return p, v


@wp.func
def _project_piston(
    prim: SealPrim, p: wp.vec3, q0: wp.vec3, v: wp.vec3, X_s: wp.transform, X_e: wp.transform,
    x_c: wp.vec3, v_c: wp.vec3, w: wp.vec3,
):
    p_l = wp.transform_point(wp.transform_inverse(X_e), p)
    q_l = wp.transform_point(wp.transform_inverse(X_s), q0)
    ax = prim.axis
    b = (ax + 1) % 3
    c = (ax + 2) % 3
    if p_l[b] < prim.foot_lo[0] or p_l[b] > prim.foot_hi[0] or p_l[c] < prim.foot_lo[1] or p_l[c] > prim.foot_hi[1]:
        return p, v
    hax = prim.h[ax] + prim.margin
    s = float(0.0)
    if prim.fluid_side != 0:
        sf = float(prim.fluid_side)
        if sf * q_l[ax] >= -hax and sf * p_l[ax] < hax:
            s = sf
    else:
        crossed = q_l[ax] * p_l[ax] < 0.0 and wp.abs(q_l[ax]) >= hax
        if wp.abs(p_l[ax]) < hax or crossed:
            if wp.abs(q_l[ax]) >= hax:
                s = _sgn(q_l[ax])
            else:
                s = _sgn(p_l[ax])
    if s == 0.0:
        return p, v
    p_l = _vset(p_l, ax, s * hax)
    p = wp.transform_point(X_e, p_l)
    n = wp.quat_rotate(wp.transform_get_rotation(X_e), _unit(ax) * s)
    v = _remove_normal(v, v_c + wp.cross(w, p - x_c), n, -1.0)
    return p, v


@wp.kernel(enable_backward=False)
def project_particles_oriented_seal_kernel(
    particle_q: wp.array(dtype=wp.vec3),
    prev_particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    particle_mass: wp.array(dtype=float),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    prims: wp.array(dtype=SealPrim),
    n_prims: int,
    dt: float,
    inv_dt: float,
    accumulate: int,
    reaction: wp.array(dtype=wp.spatial_vector),
):
    """Project particles out of every seal primitive in order (see the module docstring)."""
    i = wp.tid()
    p = particle_q[i]
    q0 = prev_particle_q[i]
    v = particle_qd[i]
    m = particle_mass[i]
    for k in range(n_prims):
        prim = prims[k]
        X_s = _body_start(prim, body_q)
        X_e, x_c1, v_c, w = _body_end(prim, body_q, body_qd, body_com, dt)
        v_old = v
        if prim.kind == SEAL_CAVITY_BOX or prim.kind == SEAL_CAVITY_CYL:
            p, v = _project_cavity(prim, p, q0, v, X_s, X_e, x_c1, v_c, w)
        elif prim.kind == SEAL_SLAB:
            p, v = _project_slab(prim, p, q0, v, X_s, X_e, x_c1, v_c, w)
        else:
            p, v = _project_piston(prim, p, q0, v, X_s, X_e, x_c1, v_c, w)
        if accumulate != 0 and prim.slot >= 0 and m > 0.0:
            dv = v_old - v
            if wp.length_sq(dv) > 0.0:
                force = (m * inv_dt) * dv
                x_c0 = wp.transform_point(body_q[prim.body], body_com[prim.body])
                wp.atomic_add(reaction, prim.slot, wp.spatial_vector(force, wp.cross(p - x_c0, force)))
    particle_q[i] = p
    particle_qd[i] = v


@wp.func
def _sdf_box(p: wp.vec3, lo: wp.vec3, hi: wp.vec3):
    c = 0.5 * (lo + hi)
    e = 0.5 * (hi - lo)
    d = wp.vec3(wp.abs(p[0] - c[0]) - e[0], wp.abs(p[1] - c[1]) - e[1], wp.abs(p[2] - c[2]) - e[2])
    outside = wp.length(wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0)))
    return outside + wp.min(wp.max(d[0], wp.max(d[1], d[2])), 0.0)


@wp.func
def _sdf_cyl(p: wp.vec3, radius: float, z_lo: float, z_hi: float):
    dr = wp.sqrt(p[0] * p[0] + p[1] * p[1]) - radius
    dz = wp.abs(p[2] - 0.5 * (z_lo + z_hi)) - 0.5 * (z_hi - z_lo)
    outside = wp.sqrt(wp.max(dr, 0.0) * wp.max(dr, 0.0) + wp.max(dz, 0.0) * wp.max(dz, 0.0))
    return outside + wp.min(wp.max(dr, dz), 0.0)


@wp.func
def seal_prim_solid_sdf(prim: SealPrim, x: wp.vec3, body_q: wp.array(dtype=wp.transform), reach: float):
    """Signed distance to the solid of one primitive (positive outside), in the start-of-step frame.

    Cavities are solid on the far side of every closed face up to ``shell + reach`` from it (the wall and the space
    behind it that the fluid inside cannot reach), and open through their open faces.
    """
    p = wp.transform_point(wp.transform_inverse(_body_start(prim, body_q)), x)
    h = prim.h
    if prim.kind == SEAL_SLAB:
        return _sdf_box(p, -h, h)
    if prim.kind == SEAL_PISTON:
        ax = prim.axis
        b = (ax + 1) % 3
        c = (ax + 2) % 3
        lo = _vset(_vset(_vset(wp.vec3(0.0), ax, -h[ax]), b, prim.foot_lo[0]), c, prim.foot_lo[1])
        hi = _vset(_vset(_vset(wp.vec3(0.0), ax, h[ax]), b, prim.foot_hi[0]), c, prim.foot_hi[1])
        return _sdf_box(p, lo, hi)
    band = prim.shell + reach
    lo_o = wp.vec3(0.0)
    hi_o = wp.vec3(0.0)
    lo_i = wp.vec3(0.0)
    hi_i = wp.vec3(0.0)
    for a in range(3):
        through = 2.0 * (h[a] + band)
        c_lo = _closed(prim, a, -1.0)
        c_hi = _closed(prim, a, 1.0)
        lo_o = _vset(lo_o, a, -h[a] - wp.where(c_lo, band, 0.0))
        hi_o = _vset(hi_o, a, h[a] + wp.where(c_hi, band, 0.0))
        lo_i = _vset(lo_i, a, -h[a] - wp.where(c_lo, 0.0, through))
        hi_i = _vset(hi_i, a, h[a] + wp.where(c_hi, 0.0, through))
    if prim.kind == SEAL_CAVITY_CYL:
        return wp.max(_sdf_cyl(p, h[0] + band, lo_o[2], hi_o[2]), -_sdf_cyl(p, h[0], lo_i[2], hi_i[2]))
    return wp.max(_sdf_box(p, lo_o, hi_o), -_sdf_box(p, lo_i, hi_i))


@wp.func
def seal_solid_sdf(
    x: wp.vec3, prims: wp.array(dtype=SealPrim), n_prims: int, body_q: wp.array(dtype=wp.transform), reach: float
):
    """Signed distance to the union of the seal solids (positive outside; ``SEAL_SDF_FAR`` without primitives)."""
    d = float(SEAL_SDF_FAR)
    for k in range(n_prims):
        d = wp.min(d, seal_prim_solid_sdf(prims[k], x, body_q, reach))
    return d


@wp.func
def thin_wall_sdf(
    x: wp.vec3, prims: wp.array(dtype=SealPrim), n_prims: int, body_q: wp.array(dtype=wp.transform), h: float
):
    """Signed distance to the seal slabs thinner than a cell (walls the half-cell sampling cannot resolve)."""
    d = float(SEAL_SDF_FAR)
    for k in range(n_prims):
        prim = prims[k]
        if prim.kind == SEAL_SLAB and 2.0 * prim.h[prim.axis] < h:
            d = wp.min(d, seal_prim_solid_sdf(prim, x, body_q, 0.0))
    return d
