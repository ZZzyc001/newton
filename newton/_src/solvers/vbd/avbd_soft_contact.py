# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""AVBD dual / penalty state of the particle-vs-body soft contacts (kernels of :mod:`.schedules`'s rules).

Each step's contact records (rebuilt by the collision pass) are initialized from their particle's carried dual and
penalty (the previous step's final values, for particles with a single record in both steps; the carry is cleared
after the warm start, so a released contact carries nothing); the dual enters the shared force law as an outward shift ``lambda / k`` of the body-side contact point (in the
body frame) and the penalty as the record's material stiffness, so every evaluation (particle block, rigid block,
force export) applies the same ``max(0, k C + lambda)``. Edge / face records keep the plain penalty. Graph-capturable,
no host synchronization.
"""

from __future__ import annotations

import warp as wp

__all__ = [
    "avbd_count_particle_records",
    "avbd_soft_contact_begin",
    "avbd_soft_contact_dual_update",
    "avbd_soft_contact_reset_carry",
]


@wp.func
def _record_frame(shape: int, shape_body: wp.array[int], body_q: wp.array[wp.transform]):
    body = int(-1)
    if shape >= 0:
        body = shape_body[shape]
    X = wp.transform_identity()
    if body >= 0:
        X = body_q[body]
    return body, X


@wp.kernel(enable_backward=False)
def avbd_count_particle_records(
    contact_count: wp.array[int],
    contact_max: int,
    contact_indices: wp.array[wp.vec3i],
    record_count: wp.array[int],
):
    """Particle-vs-body records per particle this step (only single-record particles carry a dual across steps)."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], contact_max):
        return
    corners = contact_indices[c]
    if corners[1] >= 0 or corners[0] < 0:
        return
    wp.atomic_add(record_count, corners[0], 1)


@wp.kernel(enable_backward=False)
def avbd_soft_contact_begin(
    contact_count: wp.array[int],
    contact_max: int,
    contact_indices: wp.array[wp.vec3i],
    contact_shape: wp.array[int],
    contact_normal: wp.array[wp.vec3],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    particle_mass: wp.array[float],
    record_count: wp.array[int],
    carry_lambda: wp.array[float],
    carry_k: wp.array[float],
    gamma: float,
    inv_dt2: float,
    material_ke: wp.array[float],
    body_pos: wp.array[wp.vec3],
    base_pos: wp.array[wp.vec3],
    k_start: wp.array[float],
    k_max: wp.array[float],
    k: wp.array[float],
    lam: wp.array[float],
):
    c = wp.tid()
    if c >= wp.min(contact_count[0], contact_max):
        return
    ke = material_ke[c]
    base_pos[c] = body_pos[c]
    k_start[c] = ke
    corners = contact_indices[c]
    if corners[1] >= 0 or corners[0] < 0:
        # Edge / face record: plain penalty
        k_max[c] = ke
        k[c] = ke
        lam[c] = 0.0
        return
    p = corners[0]
    _body, X = _record_frame(contact_shape[c], shape_body, body_q)
    # Penalty cap: the light side's inertial stiffness (schedules.avbd_k_max); a particle is always the light side
    kmax = wp.max(ke, particle_mass[p] * inv_dt2)
    lam_c = float(0.0)
    k_c = ke
    if record_count[p] == 1:
        # Warm start from the particle's previous single record (the carry holds that step's final dual)
        lam_c = wp.max(0.0, gamma * carry_lambda[p])
        if carry_k[p] > 0.0:
            k_c = wp.min(wp.max(gamma * carry_k[p], ke), kmax)
    k_max[c] = kmax
    k[c] = k_c
    lam[c] = lam_c
    material_ke[c] = k_c
    if k_c > 0.0 and lam_c > 0.0:
        shift = (lam_c / k_c) * contact_normal[c]
        body_pos[c] = base_pos[c] + wp.transform_vector(wp.transform_inverse(X), shift)


@wp.kernel(enable_backward=False)
def avbd_soft_contact_reset_carry(carry_lambda: wp.array[float], carry_k: wp.array[float]):
    p = wp.tid()
    carry_lambda[p] = 0.0
    carry_k[p] = 0.0


@wp.kernel(enable_backward=False)
def avbd_soft_contact_dual_update(
    contact_count: wp.array[int],
    contact_max: int,
    contact_indices: wp.array[wp.vec3i],
    contact_shape: wp.array[int],
    contact_normal: wp.array[wp.vec3],
    shape_body: wp.array[int],
    shape_margin: wp.array[float],
    body_q: wp.array[wp.transform],
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    base_pos: wp.array[wp.vec3],
    k_start: wp.array[float],
    k_max: wp.array[float],
    k: wp.array[float],
    lam: wp.array[float],
    record_count: wp.array[int],
    write_carry: int,
    material_ke: wp.array[float],
    body_pos: wp.array[wp.vec3],
    carry_lambda: wp.array[float],
    carry_k: wp.array[float],
):
    """Dual ascent / penalty ramp of every particle record at the current iterate. On the step's last iteration
    (``write_carry``) single-record particles store their final dual and penalty for the next step's warm start."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], contact_max):
        return
    corners = contact_indices[c]
    if corners[1] >= 0 or corners[0] < 0:
        return
    p = corners[0]
    shape = contact_shape[c]
    body, X = _record_frame(shape, shape_body, body_q)
    n = contact_normal[c]
    margin = float(0.0)
    if shape >= 0 and shape_margin.shape[0] > 0:
        margin = shape_margin[shape]
    r_c = particle_radius[p] + margin
    bx = wp.transform_point(X, base_pos[c])
    pen = r_c - wp.dot(n, particle_q[p] - bx)
    k_c = k[c]
    lam_c = wp.max(0.0, k_c * pen + lam[c])
    if pen > 0.0 and r_c > 0.0:
        k_c = wp.min(k_c + (k_start[c] / r_c) * pen, k_max[c])
    k[c] = k_c
    lam[c] = lam_c
    material_ke[c] = k_c
    shift = wp.vec3(0.0)
    if k_c > 0.0:
        shift = (lam_c / k_c) * n
    body_pos[c] = base_pos[c] + wp.transform_vector(wp.transform_inverse(X), shift)
    if write_carry != 0 and record_count[p] == 1:
        carry_lambda[p] = lam_c
        carry_k[p] = k_c
