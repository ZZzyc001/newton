# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp GPU kernels for zero-copy multi-rate coupling in SolverCoupledN."""

from __future__ import annotations

import warp as wp


@wp.kernel
def harvest_mpm_wrenches_zerocopy_kernel(
    inv_H: float,
    collider_ids: wp.array[int],
    impulses: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    collider_body_index: wp.array[int],
    body_com: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_inv_mass: wp.array[float],
    record_body: wp.array[int],
    record_wrench: wp.array[wp.spatial_vector],
):
    """Zero-copy linear & angular wrench records of the MPM collider impulses, one per collider node (key: the dynamic
    body, -1 for none), summed per body in a fixed order by :class:`SegmentedSum` (no float atomics: bit-identical)."""
    i = wp.tid()
    record_body[i] = -1
    cid = collider_ids[i]
    if cid < 0 or cid >= collider_body_index.shape[0]:
        return
    bid = collider_body_index[cid]
    if bid < 0 or bid >= body_inv_mass.shape[0]:
        return
    if body_inv_mass[bid] <= 0.0:
        return
    imp = impulses[i]
    if not wp.isfinite(imp[0]) or not wp.isfinite(imp[1]) or not wp.isfinite(imp[2]):
        return
    force = imp * inv_H
    xform = body_q[bid]
    com_world = wp.transform_point(xform, body_com[bid])
    arm = positions[i] - com_world
    torque = wp.cross(arm, force)
    record_body[i] = bid
    record_wrench[i] = wp.spatial_vector(force, torque)


@wp.kernel
def harvest_mpm_wall_impulses_kernel(
    inv_H: float,
    body_wall_impulse: wp.array[wp.spatial_vector],
    body_inv_mass: wp.array[float],
    out_raw_wrench: wp.array[wp.spatial_vector],
):
    """Mean wrench of the MPM swept wall push-back impulses (linear, angular about the COM) on dynamic bodies."""
    b = wp.tid()
    if b >= body_inv_mass.shape[0] or body_inv_mass[b] <= 0.0:
        return
    j = body_wall_impulse[b]
    finite = True
    for k in range(6):
        if not wp.isfinite(j[k]):
            finite = False
    if finite:
        # One thread per body after the fixed-order node sums: no atomics
        out_raw_wrench[b] = out_raw_wrench[b] + j * inv_H


@wp.kernel
def relax_and_apply_wrench_kernel(
    omega: float,
    max_accel: float,
    body_mass: wp.array[float],
    body_inv_mass: wp.array[float],
    raw_wrench: wp.array[wp.spatial_vector],
    eff_wrench: wp.array[wp.spatial_vector],
):
    """Added-mass Schur/Aitken under-relaxation on device (zero host sync)."""
    b = wp.tid()
    if body_inv_mass[b] <= 0.0:
        eff_wrench[b] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return
    raw = raw_wrench[b]
    prev = eff_wrench[b]
    blended = prev * (1.0 - omega) + raw * omega
    if max_accel > 0.0:
        f = wp.spatial_top(blended)
        t = wp.spatial_bottom(blended)
        fn = wp.length(f)
        fmax = max_accel * body_mass[b]
        if fn > fmax and fn > 1.0e-12:
            scale = fmax / fn
            f = f * scale
            t = t * scale
            blended = wp.spatial_vector(f, t)
    eff_wrench[b] = blended


@wp.kernel
def add_coupling_wrench_to_body_f_kernel(
    eff_wrench: wp.array[wp.spatial_vector],
    body_inv_mass: wp.array[float],
    body_f: wp.array[wp.spatial_vector],
):
    b = wp.tid()
    if body_inv_mass[b] <= 0.0:
        return
    body_f[b] = body_f[b] + eff_wrench[b]


@wp.kernel
def rewind_restore_body_qd_kernel(
    scale_dt: float,
    eff_wrench: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_inv_inertia: wp.array[wp.mat33],
    body_inv_mass: wp.array[float],
    body_qd: wp.array[wp.spatial_vector],
):
    """Zero-copy lagged-velocity rewind (scale_dt = -H) / restore (scale_dt = +H)."""
    b = wp.tid()
    im = body_inv_mass[b]
    if im <= 0.0:
        return
    f = eff_wrench[b]
    dv = scale_dt * im * wp.spatial_top(f)
    rot = wp.transform_get_rotation(body_q[b])
    dw = scale_dt * wp.quat_rotate(
        rot,
        body_inv_inertia[b] * wp.quat_rotate_inv(rot, wp.spatial_bottom(f)),
    )
    body_qd[b] = body_qd[b] + wp.spatial_vector(dv, dw)


@wp.kernel
def eval_rigid_hotspot_ratio_kernel(
    body_qd: wp.array[wp.spatial_vector],
    body_inv_mass: wp.array[float],
    H: float,
    inv_char_len: float,
    out_ratio: wp.array[float],
):
    """Device-side hotspot monitor: ``eta = max_b (||v_b|| * H / L_char)``."""
    b = wp.tid()
    if body_inv_mass[b] <= 0.0:
        return
    v = wp.spatial_top(body_qd[b])
    eta = wp.length(v) * H * inv_char_len
    wp.atomic_max(out_ratio, 0, eta)


@wp.kernel
def copy_particle_kinematics_kernel(
    src_q: wp.array[wp.vec3],
    src_qd: wp.array[wp.vec3],
    dst_q: wp.array[wp.vec3],
    dst_qd: wp.array[wp.vec3],
):
    p = wp.tid()
    dst_q[p] = src_q[p]
    dst_qd[p] = src_qd[p]


@wp.kernel
def copy_particle_slice_kinematics_kernel(
    start_idx: int,
    src_q: wp.array[wp.vec3],
    src_qd: wp.array[wp.vec3],
    dst_q: wp.array[wp.vec3],
    dst_qd: wp.array[wp.vec3],
):
    """Copy a contiguous particle slice [start_idx, start_idx + dim) without touching other domains."""
    p = start_idx + wp.tid()
    dst_q[p] = src_q[p]
    dst_qd[p] = src_qd[p]


@wp.kernel(enable_backward=False)
def harvest_mpm_deformable_forces_zerocopy_kernel(
    inv_H: float,
    collider_ids: wp.array[int],
    impulses: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    collider_mesh: wp.array[wp.uint64],
    collider_particle_offsets: wp.array[int],
    collider_particle_ids: wp.array[int],
    collider_max_thickness: wp.array[float],
    query_max_dist: float,
    particle_inv_mass: wp.array[float],
    n_out: int,
    record_particle: wp.array[int],
    record_force: wp.array[wp.vec3],
):
    """Zero-copy barycentric force records of the MPM deformable-collider impulses (three per collider node, key: the
    face vertex, -1 for none), summed per vertex in a fixed order by :class:`SegmentedSum` (no float atomics)."""
    i = wp.tid()
    for c in range(3):
        record_particle[3 * i + c] = -1
    cid = collider_ids[i]
    if cid < 0 or cid + 1 >= collider_particle_offsets.shape[0]:
        return
    vertex_offset = collider_particle_offsets[cid]
    vertex_end = collider_particle_offsets[cid + 1]
    if vertex_end <= vertex_offset:
        return
    imp = impulses[i]
    if not wp.isfinite(imp[0]) or not wp.isfinite(imp[1]) or not wp.isfinite(imp[2]):
        return

    mesh = collider_mesh[cid]
    max_dist = query_max_dist + collider_max_thickness[cid]
    query = wp.mesh_query_point_no_sign(mesh, positions[i], max_dist)
    if not query.result:
        return

    indices = wp.mesh_get(mesh).indices
    tri = query.face
    local_i = indices[3 * tri + 0]
    local_j = indices[3 * tri + 1]
    local_k = indices[3 * tri + 2]

    dst_i = collider_particle_ids[vertex_offset + local_i]
    dst_j = collider_particle_ids[vertex_offset + local_j]
    dst_k = collider_particle_ids[vertex_offset + local_k]

    force = imp * inv_H
    w_i = query.u
    w_j = query.v
    w_k = 1.0 - w_i - w_j

    if dst_i >= 0 and dst_i < n_out and w_i > 0.0:
        if particle_inv_mass[dst_i] > 0.0:
            record_particle[3 * i] = dst_i
            record_force[3 * i] = w_i * force
    if dst_j >= 0 and dst_j < n_out and w_j > 0.0:
        if particle_inv_mass[dst_j] > 0.0:
            record_particle[3 * i + 1] = dst_j
            record_force[3 * i + 1] = w_j * force
    if dst_k >= 0 and dst_k < n_out and w_k > 0.0:
        if particle_inv_mass[dst_k] > 0.0:
            record_particle[3 * i + 2] = dst_k
            record_force[3 * i + 2] = w_k * force


@wp.kernel
def harvest_mpm_vertex_wall_impulses_kernel(
    inv_H: float,
    particle_wall_impulse: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    out_raw_particle_f: wp.array[wp.vec3],
):
    """Mean nodal force of the MPM swept push-back on deformable collider vertices (booked once per correction by the
    solver, barycentrically on the hit face); pinned vertices (zero inverse mass) leave it to their support."""
    p = wp.tid()
    if particle_inv_mass[p] <= 0.0:
        return
    j = particle_wall_impulse[p]
    if not wp.isfinite(j[0]) or not wp.isfinite(j[1]) or not wp.isfinite(j[2]):
        return
    # One thread per vertex index: no atomics, each vertex impulse is added exactly once
    out_raw_particle_f[p] = out_raw_particle_f[p] + j * inv_H


@wp.kernel
def accumulate_support_stiffness_kernel(
    contact_count: wp.array[int],
    contact_indices: wp.array[wp.vec3i],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_body: wp.array[int],
    shape_margin: wp.array[float],
    shape_material_ke: wp.array[float],
    soft_contact_ke: float,
    particle_radius: wp.array[float],
    particle_q: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    n_per_world: int,
    particles_per_world: int,
    out_support_ke: wp.array[float],
):
    """Normal stiffness of the active rigid-soft contacts of each deformable vertex (contact Hessian of its VBD block).

    Same geometry and material law as the VBD body-particle contact (penetration ``r_p + margin - n . (x - X b)``,
    arithmetic mean of the particle-side and shape stiffness). Particle records ``(p, -1, -1)`` only: the per-vertex
    relaxation must stay inside the stable range of every mode of the liner, and an edge or face record (corners
    ``v_k``, weights ``w_k``) resists only motions that move its contact point ``sum w_k x_k``; modes whose corner
    displacements cancel in every such record (alternating across the sheet) see the particle records alone, the
    smallest support stiffness and so the tightest bound. Contact particle ids ``i`` of the contact model map to the
    coupled model as ``(i // n_per_world) * particles_per_world + i % n_per_world`` (identity when ``n_per_world``
    covers every id).
    """
    c = wp.tid()
    if c >= contact_count[0]:
        return
    corners = contact_indices[c]
    if corners[0] < 0 or corners[1] >= 0:
        return
    s = contact_shape[c]
    if s < 0:
        return
    p = corners[0]
    b = shape_body[s]
    X = wp.transform_identity()
    if b >= 0:
        X = body_q[b]
    margin = float(0.0)
    if shape_margin.shape[0] > 0:
        margin = shape_margin[s]
    contact_point = wp.transform_point(X, contact_body_pos[c])
    penetration = particle_radius[p] + margin - wp.dot(contact_normal[c], particle_q[p] - contact_point)
    if penetration <= 0.0:
        return
    gi = (p // n_per_world) * particles_per_world + p % n_per_world
    if gi < out_support_ke.shape[0]:
        wp.atomic_add(out_support_ke, gi, 0.5 * (soft_contact_ke + shape_material_ke[s]))


@wp.kernel
def relax_and_apply_particle_force_kernel(
    particle_ids: wp.array[int],
    omega: float,
    fluid_share: float,
    h2: float,
    max_accel: float,
    particle_mass: wp.array[float],
    particle_inv_mass: wp.array[float],
    support_ke: wp.array[float],
    raw_particle_f: wp.array[wp.vec3],
    eff_particle_f: wp.array[wp.vec3],
):
    """Under-relax MPM-to-deformable nodal coupling forces on device (zero host sync) over explicit vertex ids.

    With a continuum share ``fluid_share > 0`` (continuum mass ``mu`` per vertex, the vertex kinematic inside the MPM
    solve) the relaxation is per vertex: the centre of the stable range of the lagged node-local iteration. The
    continuum reacts one step late to the vertex acceleration; the fastest (alternating) mode of the force error sees
    the vertex of the implicit fast step (mass ``m``, active support-contact stiffness ``k``) with the effective mass
    ``m_N = m + h^2 k / |1 - z^-1|^2 = m + h^2 k / 4`` at ``z = -1``, so the iteration is stable for
    ``0 < omega < 2 / (1 + mu / m_N)`` and ``omega = 1 / (1 + mu / m_N)`` is its centre: ``1 / (1 + Z_c)`` for a free
    vertex, larger for a vertex resting on its support. Otherwise the scalar ``omega``.
    """
    p = particle_ids[wp.tid()]
    if particle_inv_mass[p] <= 0.0:
        eff_particle_f[p] = wp.vec3(0.0)
        return
    raw = raw_particle_f[p]
    if not wp.isfinite(raw[0]) or not wp.isfinite(raw[1]) or not wp.isfinite(raw[2]):
        raw = wp.vec3(0.0)
    w = omega
    if fluid_share > 0.0:
        # Nyquist gain of the second difference of the supported (quasi-static) vertex: |1 - z^-1|^2 = 4 at z = -1
        m_nyquist = particle_mass[p]
        if p < support_ke.shape[0]:
            m_nyquist += h2 * support_ke[p] / 4.0
        w = m_nyquist / (m_nyquist + fluid_share)
    prev = eff_particle_f[p]
    blended = prev * (1.0 - w) + raw * w
    if max_accel > 0.0:
        fn = wp.length(blended)
        fmax = max_accel * particle_mass[p]
        if fn > fmax and fn > 1.0e-12:
            blended = blended * (fmax / fn)
    eff_particle_f[p] = blended


@wp.kernel
def add_coupling_force_to_particle_f_kernel(
    particle_ids: wp.array[int],
    eff_particle_f: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    particle_f: wp.array[wp.vec3],
):
    """Inject relaxed deformable coupling forces into ``particle_f`` at the coupled vertex ids."""
    p = particle_ids[wp.tid()]
    if particle_inv_mass[p] <= 0.0:
        return
    particle_f[p] = particle_f[p] + eff_particle_f[p]


@wp.kernel
def rewind_restore_particle_qd_kernel(
    particle_ids: wp.array[int],
    scale_dt: float,
    eff_particle_f: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    particle_qd: wp.array[wp.vec3],
):
    """Zero-copy lagged-velocity rewind (-H) / restore (+H) on deformable mesh vertices."""
    p = particle_ids[wp.tid()]
    im = particle_inv_mass[p]
    if im <= 0.0:
        return
    particle_qd[p] = particle_qd[p] + (scale_dt * im) * eff_particle_f[p]


@wp.kernel
def add_extrapolated_robin_wrench_kernel(
    curr_wrench: wp.array[wp.spatial_vector],
    prev_wrench: wp.array[wp.spatial_vector],
    tau_center: float,
    extrap_beta: float,
    robin_gain: float,
    body_qd: wp.array[wp.spatial_vector],
    ref_body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_inv_mass: wp.array[float],
    body_f: wp.array[wp.spatial_vector],
):
    """Fused 2nd-order zero-mean wrench predictor + local Robin impedance stabilization."""
    b = wp.tid()
    if body_inv_mass[b] <= 0.0:
        return
    wc = curr_wrench[b]
    wp_prev = prev_wrench[b]
    w_pred = wc + (tau_center * extrap_beta) * (wc - wp_prev)
    if robin_gain > 0.0:
        dv = wp.spatial_top(body_qd[b]) - wp.spatial_top(ref_body_qd[b])
        f_robin = -(robin_gain * body_mass[b]) * dv
        w_pred = w_pred + wp.spatial_vector(f_robin, wp.vec3(0.0))
    body_f[b] = body_f[b] + w_pred


@wp.kernel
def gather_world_cloth_particles_kernel(
    n_cloth_per_world: int,
    particles_per_world: int,
    src_q: wp.array[wp.vec3],
    src_qd: wp.array[wp.vec3],
    src_f: wp.array[wp.vec3],
    dst_q: wp.array[wp.vec3],
    dst_qd: wp.array[wp.vec3],
    dst_f: wp.array[wp.vec3],
):
    """Gather interleaved multi-world cloth particles [w*ppw + lc] -> packed [w*nc + lc]."""
    tid = wp.tid()
    w = tid // n_cloth_per_world
    lc = tid - w * n_cloth_per_world
    gi = w * particles_per_world + lc
    dst_q[tid] = src_q[gi]
    dst_qd[tid] = src_qd[gi]
    dst_f[tid] = src_f[gi]


@wp.kernel
def scatter_world_cloth_particles_kernel(
    n_cloth_per_world: int,
    particles_per_world: int,
    src_q: wp.array[wp.vec3],
    src_qd: wp.array[wp.vec3],
    dst_q: wp.array[wp.vec3],
    dst_qd: wp.array[wp.vec3],
):
    """Scatter packed VBD cloth particles [w*nc + lc] -> interleaved [w*ppw + lc] without touching fluid."""
    tid = wp.tid()
    w = tid // n_cloth_per_world
    lc = tid - w * n_cloth_per_world
    gi = w * particles_per_world + lc
    dst_q[gi] = src_q[tid]
    dst_qd[gi] = src_qd[tid]


@wp.kernel
def shift_body_velocity_kernel(
    scale_dt: float,
    accel: wp.array[wp.spatial_vector],
    body_inv_mass: wp.array[float],
    body_qd: wp.array[wp.spatial_vector],
):
    """``qd += scale_dt * a`` on dynamic bodies (in-step predictor of the slow window, see ``external_predictor``)."""
    b = wp.tid()
    if body_inv_mass[b] <= 0.0:
        return
    body_qd[b] = body_qd[b] + scale_dt * accel[b]


@wp.kernel
def external_acceleration_kernel(
    inv_H: float,
    qd_start: wp.array[wp.spatial_vector],
    qd_end: wp.array[wp.spatial_vector],
    coupling_wrench: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    accel: wp.array[wp.spatial_vector],
):
    """Non-fluid acceleration of a window: ``(qd_end - qd_start) / H`` minus the coupling wrench's own acceleration
    (linear ``F / m``, angular ``R I^-1 R^T tau``): what gravity, springs, joints and contacts of the fast domain did."""
    b = wp.tid()
    if body_inv_mass[b] <= 0.0:
        accel[b] = wp.spatial_vector()
        return
    dqd = (qd_end[b] - qd_start[b]) * inv_H
    w = coupling_wrench[b]
    rot = wp.transform_get_rotation(body_q[b])
    a_lin = body_inv_mass[b] * wp.spatial_top(w)
    a_ang = wp.quat_rotate(rot, body_inv_inertia[b] * wp.quat_rotate_inv(rot, wp.spatial_bottom(w)))
    accel[b] = dqd - wp.spatial_vector(a_lin, a_ang)
