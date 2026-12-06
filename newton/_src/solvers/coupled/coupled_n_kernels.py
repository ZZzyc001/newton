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
    out_raw_wrench: wp.array[wp.spatial_vector],
):
    """Zero-copy linear & angular wrench harvesting from MPM collider impulses."""
    i = wp.tid()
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
    wp.atomic_add(out_raw_wrench, bid, wp.spatial_vector(force, torque))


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
    out_raw_particle_f: wp.array[wp.vec3],
):
    """Zero-copy barycentric MPM deformable-collider impulse harvest into cloth/elastic nodal forces."""
    i = wp.tid()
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
    n_out = out_raw_particle_f.shape[0]

    if dst_i >= 0 and dst_i < n_out and particle_inv_mass[dst_i] > 0.0 and w_i > 0.0:
        wp.atomic_add(out_raw_particle_f, dst_i, w_i * force)
    if dst_j >= 0 and dst_j < n_out and particle_inv_mass[dst_j] > 0.0 and w_j > 0.0:
        wp.atomic_add(out_raw_particle_f, dst_j, w_j * force)
    if dst_k >= 0 and dst_k < n_out and particle_inv_mass[dst_k] > 0.0 and w_k > 0.0:
        wp.atomic_add(out_raw_particle_f, dst_k, w_k * force)


@wp.kernel
def relax_and_apply_particle_force_kernel(
    omega: float,
    max_accel: float,
    particle_mass: wp.array[float],
    particle_inv_mass: wp.array[float],
    raw_particle_f: wp.array[wp.vec3],
    eff_particle_f: wp.array[wp.vec3],
):
    """Under-relax MPM-to-deformable nodal coupling forces on device (zero host sync)."""
    p = wp.tid()
    if particle_inv_mass[p] <= 0.0:
        eff_particle_f[p] = wp.vec3(0.0)
        return
    raw = raw_particle_f[p]
    if not wp.isfinite(raw[0]) or not wp.isfinite(raw[1]) or not wp.isfinite(raw[2]):
        raw = wp.vec3(0.0)
    prev = eff_particle_f[p]
    blended = prev * (1.0 - omega) + raw * omega
    if max_accel > 0.0:
        fn = wp.length(blended)
        fmax = max_accel * particle_mass[p]
        if fn > fmax and fn > 1.0e-12:
            blended = blended * (fmax / fn)
    eff_particle_f[p] = blended


@wp.kernel
def add_coupling_force_to_particle_f_kernel(
    eff_particle_f: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    particle_f: wp.array[wp.vec3],
):
    """Inject relaxed deformable coupling forces into particle_f[:n_cloth]."""
    p = wp.tid()
    if particle_inv_mass[p] <= 0.0:
        return
    particle_f[p] = particle_f[p] + eff_particle_f[p]


@wp.kernel
def rewind_restore_particle_qd_kernel(
    scale_dt: float,
    eff_particle_f: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    particle_qd: wp.array[wp.vec3],
):
    """Zero-copy lagged-velocity rewind (-H) / restore (+H) on deformable mesh vertices."""
    p = wp.tid()
    im = particle_inv_mass[p]
    if im <= 0.0:
        return
    particle_qd[p] = particle_qd[p] + (scale_dt * im) * eff_particle_f[p]


@wp.kernel
def inject_analytic_seal_reaction_kernel(
    piston_body_idx: int,
    seal_reaction_fz: wp.array[float],
    body_inv_mass: wp.array[float],
    out_raw_wrench: wp.array[wp.spatial_vector],
):
    """Fold AnalyticSDFSealGPU piston reaction force into raw body wrench (exact Newton 3rd law)."""
    tid = wp.tid()
    if tid != 0 or piston_body_idx < 0 or piston_body_idx >= body_inv_mass.shape[0]:
        return
    if body_inv_mass[piston_body_idx] <= 0.0:
        return
    fz = seal_reaction_fz[0]
    if wp.isfinite(fz) and fz != 0.0:
        wp.atomic_add(out_raw_wrench, piston_body_idx, wp.spatial_vector(0.0, 0.0, fz, 0.0, 0.0, 0.0))


@wp.kernel
def inject_analytic_seal_wrench_kernel(
    slot_body: wp.array[int],
    reaction: wp.array[wp.spatial_vector],
    body_inv_mass: wp.array[float],
    out_raw_wrench: wp.array[wp.spatial_vector],
):
    """Fold each oriented-seal reaction slot (force, torque about the COM) into its dynamic body's raw wrench."""
    s = wp.tid()
    b = slot_body[s]
    if b < 0 or b >= body_inv_mass.shape[0]:
        return
    if body_inv_mass[b] <= 0.0:
        return
    r = reaction[s]
    finite = True
    for k in range(6):
        if not wp.isfinite(r[k]):
            finite = False
    if finite:
        wp.atomic_add(out_raw_wrench, b, r)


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
