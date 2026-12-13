# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import warp as wp
import warp.fem as fem
import warp.sparse as wps

import newton

from .contact_solver_kernels import solve_coulomb_isotropic

__all__ = [
    "Collider",
    "build_rigidity_operator",
    "interpolate_collider_normals",
    "project_outside_collider",
    "rasterize_collider",
]

_COLLIDER_ACTIVATION_DISTANCE = wp.constant(0.5)
"""Grid contact activation distance in voxel units, divided by the basis degree."""
_PIC_COLLIDER_ACTIVATION_DISTANCE = wp.constant(0.25)
"""Particle contact activation distance in voxel units."""
_PIC_COLLIDER_CONTACT_GAP = 1.0
"""Predictive activation distance of particle contacts from the particle surface, in voxel units."""

_INFINITY = wp.constant(1.0e12)
"""Threshold over which values are considered infinite"""

_CLOSEST_POINT_NORMAL_EPSILON = wp.constant(1.0e-3)
"""Maximum neighborhood radius for closest point normal calculation"""

_SLIVER_NORMAL_RATIO = wp.constant(1.0e-6)
"""Faces whose doubled area is below this fraction of their squared longest edge are slivers."""

_NORMAL_RADIUS_EDGE_FRACTION = wp.constant(0.1)
"""Normal neighborhoods are capped at this fraction of each face's shortest edge."""

_CANCELLED_NORMAL_RATIO = wp.constant(1.0e-4)
"""Relative length below which an averaged normal is cancelled by opposing faces.

Sharp convex features keep much larger ratios, e.g. about 0.07 for an 8 degree wedge.
"""

_SDF_SIGN_FROM_AVERAGE_NORMAL = True
"""If true, determine the sign of the sdf from the average normal of the faces around the closest point.
Otherwise, use Warp's default sign determination strategy (raycasts).
"""

_SMALL_ANGLE_EPS = wp.constant(1.0e-4)
"""Small angle threshold to use more robust and faster path for angular velocity calculations"""

_NULL_COLLIDER_ID = -1
"""Indicator for no collider"""

_ALL_COLLIDER_WORLDS = -2
"""Environment sentinel that queries every collider in stable order."""


@wp.struct
class Collider:
    """Packed collider parameters and geometry queried during rasterization."""

    collider_mesh: wp.array[wp.uint64]
    """Mesh of the collider. Shape (collider_count,)."""

    collider_max_thickness: wp.array[float]
    """Max thickness of each collider mesh. Shape (collider_count,)."""

    collider_body_index: wp.array[int]
    """Body index of each collider. Shape (collider_count,)"""

    collider_particle_offsets: wp.array[int]
    """Offsets into collider_particle_ids for deformable collider mesh vertices. Shape (collider_count + 1,)"""

    collider_particle_ids: wp.array[int]
    """Model particle index for each deformable collider mesh vertex. Shape (sum(deformable mesh vertex counts),)"""

    collider_world: wp.array[int]
    """Newton world ID of each stable collider. Shape (collider_count,)."""

    collider_face_offset: wp.array[int]
    """Start of each stable collider's faces in ``face_material_index``. Shape (collider_count,)."""

    world_collider_ids: wp.array[int]
    """Stable collider IDs affecting each world, grouped by world."""

    world_collider_offsets: wp.array[int]
    """Offsets into ``world_collider_ids`` for each world. Shape (world_count + 1,)."""

    face_material_index: wp.array[int]
    """Collider-local material index for each collider mesh face. Shape (sum(mesh.face_count for mesh in meshes),)"""

    collider_material_offset: wp.array[int]
    """Global id of the first material of each stable collider. Shape (collider_count,)."""

    collider_material_count: wp.array[int]
    """Number of materials of each stable collider. Shape (collider_count,)."""

    material_thickness: wp.array[float]
    """Thickness for each collider material. Shape (material_count,)"""

    material_friction: wp.array[float]
    """Friction coefficient for each collider material. Shape (material_count,)"""

    material_adhesion: wp.array[float]
    """Adhesion coefficient for each collider material (Pa). Shape (material_count,)"""

    material_projection_threshold: wp.array[float]
    """Projection threshold for each collider material. Shape (material_count,)"""

    body_com: wp.array[wp.vec3]
    """Body center of mass of each collider. Shape (body_count,)"""

    query_max_dist: float
    """Maximum distance to query collider sdf"""

    collider_winding_number: wp.array[int]
    """Per collider, nonzero to sign distances with generalized winding numbers (closed meshes built with
    ``support_winding_number=True``); zero to sign them from the average normal around the closest point."""

    collider_two_sided_thin: wp.array[int]
    """Optional per-collider flag (nonzero when a dynamic sub-node-spacing solid is immersed with liquid on both sides)."""


@wp.func
def _triangle_pseudonormal_dist(q: wp.vec3, e1: wp.vec3, e2: wp.vec3, eps_sq: float):
    """Return ``(weighted_normal, dist_sq, signed_plane_dist)`` of triangle (0, e1, e2) at its closest point to ``q``.

    Reuse the projection coordinates for vertex/edge classification. Degenerate
    faces and faces beyond the adaptive neighborhood contribute a zero normal.
    """
    e3 = e2 - e1
    e1_sq = wp.length_sq(e1)
    e2_sq = wp.length_sq(e2)
    e3_sq = wp.length_sq(e3)
    e1e2 = wp.dot(e1, e2)
    normal = wp.cross(e1, e2)
    normal_sq = wp.length_sq(normal)
    edge_scale = wp.max(wp.max(e1_sq, e2_sq), e3_sq)
    if normal_sq <= (_SLIVER_NORMAL_RATIO * edge_scale) * (_SLIVER_NORMAL_RATIO * edge_scale):
        return wp.vec3(0.0), _INFINITY, float(0.0)

    # Keep vertex neighborhoods disjoint, even on faces smaller than the search radius.
    eps_sq = wp.min(
        eps_sq, _NORMAL_RADIUS_EDGE_FRACTION * _NORMAL_RADIUS_EDGE_FRACTION * wp.min(wp.min(e1_sq, e2_sq), e3_sq)
    )

    e1q = wp.dot(e1, q)
    e2q = wp.dot(e2, q)
    d3 = e1q - e1_sq
    d4 = e2q - e1e2
    d5 = e1q - e1e2
    d6 = e2q - e2_sq
    interior = False
    s = float(0.0)
    t = float(0.0)
    closest = wp.vec3(0.0)
    if e1q <= 0.0 and e2q <= 0.0:
        closest = wp.vec3(0.0)
    elif d3 >= 0.0 and d4 <= d3:
        closest = e1
    elif d6 >= 0.0 and d5 <= d6:
        closest = e2
    else:
        # Voronoi tests select one edge projection instead of trying all three.
        vc = e1q * d4 - d3 * e2q
        vb = d5 * e2q - e1q * d6
        va = d3 * d6 - d5 * d4
        if vc <= 0.0 and e1q >= 0.0 and d3 <= 0.0:
            closest = (e1q / e1_sq) * e1
        elif vb <= 0.0 and e2q >= 0.0 and d6 <= 0.0:
            closest = (e2q / e2_sq) * e2
        elif va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
            closest = e1 + ((d4 - d3) / (d4 - d3 + d5 - d6)) * e3
        else:
            interior = True
            denom = 1.0 / (va + vb + vc)
            s = vb * denom
            t = vc * denom
            closest = s * e1 + t * e2
    offset = q - closest
    dist_sq = wp.length_sq(offset)
    if dist_sq >= eps_sq:
        return wp.vec3(0.0), dist_sq, float(0.0)

    normal_length = wp.sqrt(normal_sq)
    signed_plane_dist = wp.dot(offset, normal) / normal_length
    # Divide all weights by pi; only vertex weights need angles.
    weight = float(2.0)
    if wp.length_sq(closest) < eps_sq:
        weight = wp.atan2(normal_length, e1e2) / wp.pi
    elif wp.length_sq(closest - e1) < eps_sq:
        weight = wp.atan2(normal_length, e1_sq - e1e2) / wp.pi
    elif wp.length_sq(closest - e2) < eps_sq:
        weight = wp.atan2(normal_length, e2_sq - e1e2) / wp.pi
    else:
        u = 1.0 - s - t
        # Barycentric coordinates give edge distances without reprojecting.
        if (
            not interior
            or t * t * normal_sq < eps_sq * e1_sq
            or s * s * normal_sq < eps_sq * e2_sq
            or u * u * normal_sq < eps_sq * e3_sq
        ):
            weight = 1.0
    return normal * (weight / normal_length), dist_sq, signed_plane_dist


@wp.func
def _triangle_pseudonormal(q: wp.vec3, e1: wp.vec3, e2: wp.vec3, eps_sq: float):
    """Return the weighted pseudonormal of triangle (0, e1, e2) at its closest point to ``q``."""
    weighted_normal, _dist_sq, _signed_plane_dist = _triangle_pseudonormal_dist(q, e1, e2, eps_sq)
    return weighted_normal


@wp.func
def get_average_face_normal(
    mesh_id: wp.uint64,
    point: wp.vec3,
):
    """Compute an angle-weighted pseudonormal within an adaptive-distance neighborhood.

    Use corner angles at vertices, pi at edges, and 2*pi in face interiors.
    Face selection and feature classification use the same radius, capped at
    one tenth of each face's shortest edge and the absolute search radius.
    On sub-millimetre walls thinner than ``_CLOSEST_POINT_NORMAL_EPSILON``, back-side
    faces strictly behind ``point`` whose outward normal opposes the strictly incident
    surface normal are excluded so the opposite side of a thin sheet cannot cancel or
    flip the front-side normal.

    Args:
        mesh_id: The mesh to query.
        point: The point to query.

    Returns:
        The average face normal at the point, or zero when opposing faces cancel
        it to roundoff relative to their weights.
    """

    face_normal = wp.vec3(0.0)
    weight_sq_sum = float(0.0)
    inc_normal = wp.vec3(0.0)
    has_back_face = bool(False)

    vidx = wp.mesh_get(mesh_id).indices
    points = wp.mesh_get(mesh_id).points
    eps_sq = _CLOSEST_POINT_NORMAL_EPSILON * _CLOSEST_POINT_NORMAL_EPSILON
    inc_eps = wp.min(_CLOSEST_POINT_NORMAL_EPSILON, 1.0e-5 * wp.max(0.1, wp.length(point)))
    inc_eps_sq = inc_eps * inc_eps

    epsilon = wp.vec3(_CLOSEST_POINT_NORMAL_EPSILON)
    aabb_query = wp.mesh_query_aabb(mesh_id, point - epsilon, point + epsilon)
    face_index = wp.int32(0)
    while wp.mesh_query_aabb_next(aabb_query, face_index):
        V0 = points[vidx[face_index * 3 + 0]]
        V1 = points[vidx[face_index * 3 + 1]]
        V2 = points[vidx[face_index * 3 + 2]]

        weighted_normal, dist_sq, signed_plane_dist = _triangle_pseudonormal_dist(point - V0, V1 - V0, V2 - V0, eps_sq)
        w_sq = wp.length_sq(weighted_normal)
        face_normal += weighted_normal
        weight_sq_sum += w_sq
        if w_sq > 0.0:
            if dist_sq <= inc_eps_sq:
                inc_normal += weighted_normal
            elif signed_plane_dist < -inc_eps:
                has_back_face = True

    if has_back_face and wp.length_sq(inc_normal) > 0.0:
        face_normal = wp.vec3(0.0)
        weight_sq_sum = float(0.0)
        aabb_query = wp.mesh_query_aabb(mesh_id, point - epsilon, point + epsilon)
        face_index = wp.int32(0)
        while wp.mesh_query_aabb_next(aabb_query, face_index):
            V0 = points[vidx[face_index * 3 + 0]]
            V1 = points[vidx[face_index * 3 + 1]]
            V2 = points[vidx[face_index * 3 + 2]]

            weighted_normal, dist_sq, signed_plane_dist = _triangle_pseudonormal_dist(
                point - V0, V1 - V0, V2 - V0, eps_sq
            )
            if signed_plane_dist < -inc_eps and wp.dot(weighted_normal, inc_normal) < 0.0:
                continue
            face_normal += weighted_normal
            weight_sq_sum += wp.length_sq(weighted_normal)

    if wp.length_sq(face_normal) <= _CANCELLED_NORMAL_RATIO * _CANCELLED_NORMAL_RATIO * weight_sq_sum:
        return wp.vec3(0.0)
    return wp.normalize(face_normal)


@wp.func
def _query_collider_sdf(
    x: wp.vec3,
    collider: Collider,
    body_q: wp.array[wp.transform],
    stable_collider_id: int,
):
    mesh = collider.collider_mesh[stable_collider_id]
    thickness = collider.collider_max_thickness[stable_collider_id]
    body_id = collider.collider_body_index[stable_collider_id]

    if body_id >= 0:
        b_pos = wp.transform_get_translation(body_q[body_id])
        b_rot = wp.transform_get_rotation(body_q[body_id])
        x_local = wp.quat_rotate_inv(b_rot, x - b_pos)
    else:
        x_local = x

    max_dist = collider.query_max_dist + thickness

    winding = collider.collider_winding_number[stable_collider_id] != 0
    if winding:
        query = wp.mesh_query_point_sign_winding_number(mesh, x_local, max_dist)
    elif wp.static(_SDF_SIGN_FROM_AVERAGE_NORMAL):
        query = wp.mesh_query_point_no_sign(mesh, x_local, max_dist)
    else:
        query = wp.mesh_query_point(mesh, x_local, max_dist)

    query_result = query.result
    sdf = float(_INFINITY)
    sdf_grad = wp.vec3(0.0)
    sdf_vel = wp.vec3(0.0)
    closest_point = wp.vec3(0.0)
    material_id = int(0)  # default material, always valid

    if query_result:
        cp = wp.mesh_eval_position(mesh, query.face, query.u, query.v)

        if winding:
            face_normal = wp.mesh_eval_face_normal(mesh, query.face)
            sign = query.sign
        elif wp.static(_SDF_SIGN_FROM_AVERAGE_NORMAL):
            face_normal = get_average_face_normal(mesh, cp)
            if wp.length_sq(face_normal) == 0.0:
                # Edge rounding or cancellation can leave the average normal zero.
                face_normal = wp.mesh_eval_face_normal(mesh, query.face)
            sign = wp.where(wp.dot(face_normal, x_local - cp) > 0.0, 1.0, -1.0)
        else:
            face_normal = wp.mesh_eval_face_normal(mesh, query.face)
            sign = query.sign

        local_material_id = collider.face_material_index[collider.collider_face_offset[stable_collider_id] + query.face]
        local_material_id = wp.clamp(local_material_id, 0, collider.collider_material_count[stable_collider_id] - 1)
        mesh_material_id = collider.collider_material_offset[stable_collider_id] + local_material_id
        thickness = collider.material_thickness[mesh_material_id]

        offset = x_local - cp
        d = wp.length(offset) * sign
        sdf = d - thickness

        if wp.abs(d) < _CLOSEST_POINT_NORMAL_EPSILON:
            sdf_grad = face_normal
        else:
            sdf_grad = wp.normalize(offset) * sign

        sdf_vel = wp.mesh_eval_velocity(mesh, query.face, query.u, query.v)
        closest_point = cp
        material_id = mesh_material_id

    return query_result, sdf, sdf_grad, sdf_vel, closest_point, material_id


@wp.func
def _collision_sdf_impl(
    x: wp.vec3,
    environment_index: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    dt: float,
    skip_two_sided_thin: bool,
):
    min_sdf = float(_INFINITY)
    sdf_grad = wp.vec3(0.0)
    sdf_vel = wp.vec3(0.0)
    closest_point = wp.vec3(0.0)
    collider_id = int(_NULL_COLLIDER_ID)
    material_id = int(0)  # default material, always valid

    shared_worlds = environment_index == _ALL_COLLIDER_WORLDS
    query_begin = int(0)
    query_count = collider.collider_mesh.shape[0]

    if not shared_worlds:
        query_begin = collider.world_collider_offsets[environment_index]
        query_count = collider.world_collider_offsets[environment_index + 1] - query_begin

    for query_offset in range(query_count):
        stable_collider_id = query_offset
        if not shared_worlds:
            stable_collider_id = collider.world_collider_ids[query_begin + query_offset]
        if skip_two_sided_thin and collider.collider_two_sided_thin:
            if collider.collider_two_sided_thin[stable_collider_id] != 0:
                continue

        query_result, sdf, query_grad, query_vel, query_closest_point, query_material_id = _query_collider_sdf(
            x, collider, body_q, stable_collider_id
        )
        if query_result and sdf < min_sdf:
            min_sdf = sdf
            sdf_grad = query_grad
            sdf_vel = query_vel
            closest_point = query_closest_point
            collider_id = stable_collider_id
            material_id = query_material_id

    # If closest collider has rigid motion, transform back to world frame
    # Do that as a second step to avoid requiring more registers inside bvh query loop
    if collider_id >= 0:
        body_id = collider.collider_body_index[collider_id]
        if body_id >= 0:
            b_xform = body_q[body_id]
            b_rot = wp.transform_get_rotation(b_xform)

            sdf_vel = wp.quat_rotate(b_rot, sdf_vel)
            sdf_grad = wp.normalize(wp.quat_rotate(b_rot, sdf_grad))

            # Compute rigid body velocity at the contact point
            if body_q_prev:
                # backward-differenced velocity from position change
                b_xform_prev = body_q_prev[body_id]
                closest_point_world = wp.transform_point(b_xform, closest_point)
                closest_point_world_prev = wp.transform_point(b_xform_prev, closest_point)
                sdf_vel += (closest_point_world - closest_point_world_prev) / dt

            if body_qd:
                b_v = wp.spatial_top(body_qd[body_id])
                b_w = wp.spatial_bottom(body_qd[body_id])
                b_com = collider.body_com[body_id]
                com_offset_cur = wp.quat_rotate(b_rot, closest_point - b_com)
                ang_vel = wp.length(b_w)
                angle_delta = ang_vel * dt
                if angle_delta > _SMALL_ANGLE_EPS:
                    # forward-differenced velocity from current velocity
                    # (using exponential map)
                    b_rot_delta = wp.quat_from_axis_angle(b_w / ang_vel, angle_delta)
                    com_offset_next = wp.quat_rotate(b_rot_delta, com_offset_cur)
                    sdf_vel += b_v + (com_offset_next - com_offset_cur) / dt
                else:
                    # Instantaneous rigid body velocity (v + omega x r)
                    sdf_vel += b_v + wp.cross(b_w, com_offset_cur)

    return min_sdf, sdf_grad, sdf_vel, collider_id, material_id


@wp.func
def collision_sdf(
    x: wp.vec3,
    environment_index: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    dt: float,
):
    return _collision_sdf_impl(x, environment_index, collider, body_q, body_qd, body_q_prev, dt, False)


@wp.func
def collision_sdf_skip_two_sided(
    x: wp.vec3,
    environment_index: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    dt: float,
):
    return _collision_sdf_impl(x, environment_index, collider, body_q, body_qd, body_q_prev, dt, True)


@wp.func
def environment_from_offsets(index: int, offsets: wp.array[int]):
    """Return the environment containing a packed-array index."""
    return wp.lower_bound(offsets, index + 1) - 1


@wp.func
def collider_is_dynamic(collider_id: int, collider: Collider, body_mass: wp.array[float]):
    if collider_id < 0:
        return False
    body_id = collider.collider_body_index[collider_id]
    if body_id < 0:
        return False
    return body_mass[body_id] > 0.0


@wp.kernel
def project_outside_collider(
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    velocity_gradients: wp.array[wp.mat33],
    particle_flags: wp.array[wp.int32],
    particle_mass: wp.array[float],
    particle_environment: wp.array[int],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    dt: float,
    particle_radius: wp.array[float],
    positions_out: wp.array[wp.vec3],
    velocities_out: wp.array[wp.vec3],
    velocity_gradients_out: wp.array[wp.mat33],
):
    """Project particles outside colliders and apply Coulomb response.

    For active particles, queries the nearest collider surface, computes the
    penetration at the end of the step, applies a Coulomb friction response
    against the collider velocity, projects positions outside by the required
    signed distance, and rigidifies the particle velocity gradient. Inactive
    and kinematic (zero-mass) particles are passed through unchanged.

    Args:
        positions: Current particle positions.
        velocities: Current particle velocities.
        velocity_gradients: Current particle velocity gradients.
        particle_flags: Per-particle flags; particles without :attr:`ACTIVE` are skipped.
        particle_mass: Per-particle mass; zero-mass (kinematic) particles are skipped.
        particle_environment: Per-particle world IDs, or null to query every collider.
        collider: Collider description and geometry.
        body_q: Rigid body transforms.
        body_qd: Rigid body velocities.
        body_q_prev: Previous rigid body transforms (for finite-difference velocity).
        dt: Timestep length.
        particle_radius: Per-particle radius kept between particle centers and collider surfaces,
            or null to project particle centers onto the surfaces.
        positions_out: Output particle positions.
        velocities_out: Output particle velocities.
        velocity_gradients_out: Output particle velocity gradients.
    """
    i = wp.tid()

    pos_adv = positions[i]
    p_vel = velocities[i]
    vel_grad = velocity_gradients[i]

    if (~particle_flags[i] & newton.ParticleFlags.ACTIVE) or particle_mass[i] == 0.0:
        positions_out[i] = positions[i]
        velocities_out[i] = p_vel
        velocity_gradients_out[i] = vel_grad
        return

    environment_index = int(_ALL_COLLIDER_WORLDS)
    if particle_environment:
        environment_index = particle_environment[i]

    # project outside of collider
    sdf, sdf_gradient, sdf_vel, _collider_id, material_id = collision_sdf(
        pos_adv, environment_index, collider, body_q, body_qd, body_q_prev, dt
    )
    if particle_radius:
        sdf -= particle_radius[i]

    sdf_end = sdf - wp.dot(sdf_vel, sdf_gradient) * dt + collider.material_projection_threshold[material_id]
    if sdf_end < 0:
        # remove normal vel
        friction = collider.material_friction[material_id]
        delta_vel = solve_coulomb_isotropic(friction, sdf_gradient, p_vel - sdf_vel) + sdf_vel - p_vel

        p_vel += delta_vel
        pos_adv += delta_vel * dt

        # project out
        pos_adv -= wp.min(0.0, sdf_end + dt * wp.dot(delta_vel, sdf_gradient)) * sdf_gradient  # delta_vel * dt

        # make velocity gradient rigid
        vel_grad = 0.5 * (vel_grad - wp.transpose(vel_grad))

    positions_out[i] = pos_adv
    velocities_out[i] = p_vel
    velocity_gradients_out[i] = vel_grad


_FLOAT32_EPSILON = wp.constant(1.1920929e-07)
"""Machine epsilon of float32 (2^-23)."""

_TIE_ROUNDING_ULPS = wp.constant(4.0)
"""Rounding budget, in ulps of the coordinate scale, of the difference of two distances that are equal in exact
arithmetic (each a float32 closest-point or ray distance with about one ulp of the scale of error from the coordinates
and one from the evaluation: two ulps per distance, four for the difference)."""


_SAME_EXIT_COSINE = wp.constant(0.70710678)
"""cos 45 degrees: half the 90 degrees between distinct candidate exits of :func:`_orient_inside_tie` (the six frame
axes). A tied ray leaves perpendicular to its face (at the angle a from the face normal it would travel depth / cos a,
beyond the tie), so a direction within 45 degrees of a tied axis leaves through that axis' face, and two exits within
45 degrees of each other are one exit."""


@wp.func
def _collider_point_velocity(
    collider: Collider,
    collider_id: int,
    mesh_velocity: wp.vec3,
    point_local: wp.vec3,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    dt: float,
):
    """World velocity of a collider surface point given in the collider frame (the formula of :func:`collision_sdf`)."""
    velocity = mesh_velocity
    body_id = collider.collider_body_index[collider_id]
    if body_id >= 0:
        b_xform = body_q[body_id]
        b_rot = wp.transform_get_rotation(b_xform)
        velocity = wp.quat_rotate(b_rot, velocity)
        if body_q_prev:
            point_world = wp.transform_point(b_xform, point_local)
            point_world_prev = wp.transform_point(body_q_prev[body_id], point_local)
            velocity += (point_world - point_world_prev) / dt
        if body_qd:
            b_v = wp.spatial_top(body_qd[body_id])
            b_w = wp.spatial_bottom(body_qd[body_id])
            com_offset_cur = wp.quat_rotate(b_rot, point_local - collider.body_com[body_id])
            ang_vel = wp.length(b_w)
            angle_delta = ang_vel * dt
            if angle_delta > _SMALL_ANGLE_EPS:
                b_rot_delta = wp.quat_from_axis_angle(b_w / ang_vel, angle_delta)
                com_offset_next = wp.quat_rotate(b_rot_delta, com_offset_cur)
                velocity += b_v + (com_offset_next - com_offset_cur) / dt
            else:
                velocity += b_v + wp.cross(b_w, com_offset_cur)
    return velocity


@wp.func
def _exit_key(direction: wp.vec3):
    """Device-independent order of exit directions without material: z first, then y, then x, positive before
    negative (a strict order of the six axis directions)."""
    return 4.0 * direction[2] + 2.0 * direction[1] + direction[0]


@wp.func
def _dual_cell_flanks_outside(
    x: wp.vec3,
    direction: wp.vec3,
    x_local: wp.vec3,
    dir_local: wp.vec3,
    half_cell: float,
    tolerance: float,
    collider: Collider,
    body_q: wp.array[wp.transform],
    collider_id: int,
):
    """Whether both flanking S2 dual-cell points ``x +/- (h/2) direction`` lie strictly outside ``collider_id``.

    Enforces the exact finite-cell criterion for a sub-grid thin-wall interior node: opposing faces at distances
    ``< h/2`` along ``+/-direction`` belong to a thin wall (rather than internal end-caps of overlapping compound
    primitives such as hollow-cylinder box staves) if and only if both flanking S2 points lie strictly outside the
    solid. Checks both the collider SDF (``sdf > tolerance``) and an outward mesh ray from each flanking point:
    if a flanking point lies inside an overlapping primitive whose internal end-cap is closer than its exterior,
    the outward ray exits that primitive (``dot(face_normal, ray_dir) > 0``) rather than missing or entering a wall.
    """
    qr_p, sdf_p, _gp, _vp, _cp, _mp = _query_collider_sdf(x + half_cell * direction, collider, body_q, collider_id)
    if qr_p and sdf_p <= tolerance:
        return False
    qr_m, sdf_m, _gm, _vm, _cm, _mm = _query_collider_sdf(x - half_cell * direction, collider, body_q, collider_id)
    if qr_m and sdf_m <= tolerance:
        return False
    mesh = collider.collider_mesh[collider_id]
    ray_p = wp.mesh_query_ray(mesh, x_local + half_cell * dir_local, dir_local, _INFINITY)
    if ray_p.result and wp.dot(wp.mesh_eval_face_normal(mesh, ray_p.face), dir_local) > 0.0:
        return False
    ray_m = wp.mesh_query_ray(mesh, x_local - half_cell * dir_local, -dir_local, _INFINITY)
    if ray_m.result and wp.dot(wp.mesh_eval_face_normal(mesh, ray_m.face), -dir_local) > 0.0:
        return False
    return True


@wp.func
def _orient_inside_tie(
    x: wp.vec3,
    sdf: float,
    normal: wp.vec3,
    velocity: wp.vec3,
    collider_id: int,
    material_id: int,
    material_offset: wp.vec3,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    voxel_size: float,
    dt: float,
):
    """Orient grid-resolved opposite-exit ties and classify sub-grid thin-wall interior contacts.

    Finite-cell boundary classification around the node's dual cell ``[x - h/2, x + h/2]`` (``half_cell = h / 2``):

    1. **Sub-grid thin-wall interior** (both opposite faces of the solid lie strictly inside the dual cell:
       ``depth < h/2 - tol`` and the opposing back face along ``-n`` is also at distance ``< h/2 - tol``):
       both flanking S2 nodes ``x +/- (h/2) n`` lie outside the solid on opposite sides and are closed by
       :func:`close_thin_wall_contacts` with opposing normals ``+/-n``. A unilateral contact at ``x`` admits a
       checkerboard zero-mode ``(+V, -V, +V)`` on whichever side its normal faces. Enforcing non-penetration from
       both faces inside the dual cell constrains the normal relative velocity bilaterally (``u . n = 0``), with
       the normal canonicalized by :func:`_exit_key` when opposite faces are tied (CPU == CUDA, L/R symmetric).
    2. **Grid-resolved slab mid-plane** (opposite faces tied at ``depth >= h/2 - tol``, so local wall thickness
       ``2 * depth >= h`` and the two faces lie in separate cells where :func:`close_thin_wall_contacts` is
       inactive): orient the unilateral contact normal toward ``material_offset`` (fallback :func:`_exit_key`),
       making CPU and CUDA agree unconditionally (e.g. a one-cell-thick floor slab faces the liquid above it).
    3. **All other inside nodes** (single closest exit of a resolved solid, or 90-degree outer box corners without
       opposing exits): kept bit for bit as rasterized.

    Returns ``(sdf, normal, velocity, material_id, changed, bilateral)``.
    """
    depth = -(sdf + collider.material_thickness[material_id])
    if depth <= 0.0:
        return sdf, normal, velocity, material_id, False, False
    mesh = collider.collider_mesh[collider_id]
    body_id = collider.collider_body_index[collider_id]
    X = wp.transform_identity()
    if body_id >= 0:
        X = body_q[body_id]
    X_inv = wp.transform_inverse(X)
    x_local = wp.transform_point(X_inv, x)
    # Coordinate scale of the rounding: the node in world and collider frames (the local point and the material
    # offset are computed from world coordinates), the depth, and the grid spacing
    scale = wp.max(
        wp.max(wp.max(wp.abs(x[0]), wp.abs(x[1])), wp.max(wp.abs(x[2]), wp.max(depth, voxel_size))),
        wp.max(wp.max(wp.abs(x_local[0]), wp.abs(x_local[1])), wp.abs(x_local[2])),
    )
    tolerance = _TIE_ROUNDING_ULPS * _FLOAT32_EPSILON * scale
    # A node within the rounding of the surface is on it, not inside: no exit to choose
    if depth <= tolerance:
        return sdf, normal, velocity, material_id, False, False
    half_cell = 0.5 * voxel_size
    has_material = wp.length_sq(material_offset) > 0.0
    normal_local = wp.normalize(wp.transform_vector(X_inv, normal))
    tied_axes = int(0)
    tied_rep_pos = bool(False)
    tied_rep_neg = bool(False)
    exits = int(0)
    best_score = float(0.0)
    best_key = float(0.0)
    best_direction = normal
    best_t = depth
    best_face = int(-1)
    best_u = float(0.0)
    best_v = float(0.0)
    for c in range(8):
        # 0..5: +x, -x, +y, -y, +z, -z of the collider frame; 6: the reported exit; 7: its opposite
        direction_local = wp.vec3(0.0)
        counted = bool(False)
        if c < 6:
            axis = c // 2
            sign = wp.where(c % 2 == 0, 1.0, -1.0)
            direction_local = wp.vec3(
                wp.where(axis == 0, sign, 0.0), wp.where(axis == 1, sign, 0.0), wp.where(axis == 2, sign, 0.0)
            )
        else:
            direction_local = wp.where(c == 6, normal_local, -normal_local)
            # Same face as a tied axis within 45 degrees (at most one axis is)
            axis = int(0)
            if wp.abs(direction_local[1]) > wp.abs(direction_local[axis]):
                axis = 1
            if wp.abs(direction_local[2]) > wp.abs(direction_local[axis]):
                axis = 2
            if wp.abs(direction_local[axis]) > _SAME_EXIT_COSINE:
                bit = 2 * axis + wp.where(direction_local[axis] > 0.0, 0, 1)
                counted = ((tied_axes >> bit) & 1) == 1
                if counted:
                    if c == 6:
                        tied_rep_pos = True
                    else:
                        tied_rep_neg = True
        if not counted:
            ray = wp.mesh_query_ray(mesh, x_local, direction_local, depth + tolerance)
            if ray.result:
                if ray.t > tolerance and wp.abs(ray.t - depth) <= tolerance:
                    if c < 6:
                        tied_axes = tied_axes | (1 << c)
                    elif c == 6:
                        tied_rep_pos = True
                    else:
                        tied_rep_neg = True
                    exits += 1
                    direction = wp.normalize(wp.transform_vector(X, direction_local))
                    score = wp.dot(direction, material_offset)
                    key = _exit_key(direction)
                    better = exits == 1
                    if not better:
                        # Alignments within their rounding (two offsets, each rounded like a coordinate) are equal
                        if has_material and wp.abs(score - best_score) > 2.0 * tolerance:
                            better = score > best_score
                        else:
                            better = key > best_key
                    if better:
                        best_score = score
                        best_key = key
                        best_direction = direction
                        best_t = ray.t
                        best_face = ray.face
                        best_u = ray.u
                        best_v = ray.v

    opp_axis_mask = (tied_axes & (tied_axes >> 1)) & 0x15
    has_opposite = (opp_axis_mask != 0) or (tied_rep_pos and tied_rep_neg)
    if has_opposite:
        if depth < half_cell - tolerance:
            # Sub-grid thin-wall mid-plane: choose the opposite-tied normal canonically (CPU == CUDA) and mark bilateral
            canon_local = normal_local
            if (opp_axis_mask & 0x10) != 0:
                canon_local = wp.vec3(0.0, 0.0, 1.0)
            elif (opp_axis_mask & 0x04) != 0:
                canon_local = wp.vec3(0.0, 1.0, 0.0)
            elif (opp_axis_mask & 0x01) != 0:
                canon_local = wp.vec3(1.0, 0.0, 0.0)
            else:
                d_pos = wp.normalize(wp.transform_vector(X, normal_local))
                canon_local = wp.where(_exit_key(d_pos) >= 0.0, normal_local, -normal_local)
            canon_direction = wp.normalize(wp.transform_vector(X, canon_local))
            if not _dual_cell_flanks_outside(
                x, canon_direction, x_local, canon_local, half_cell, tolerance, collider, body_q, collider_id
            ):
                return sdf, normal, velocity, material_id, False, False
            if wp.dot(canon_direction, normal) > _SAME_EXIT_COSINE:
                return sdf, normal, velocity, material_id, False, True
            ray = wp.mesh_query_ray(mesh, x_local, canon_local, depth + tolerance)
            if not ray.result:
                return sdf, normal, velocity, material_id, False, True
            local_material = collider.face_material_index[collider.collider_face_offset[collider_id] + ray.face]
            local_material = wp.clamp(local_material, 0, collider.collider_material_count[collider_id] - 1)
            exit_material = collider.collider_material_offset[collider_id] + local_material
            exit_point = x_local + ray.t * canon_local
            exit_velocity = _collider_point_velocity(
                collider,
                collider_id,
                wp.mesh_eval_velocity(mesh, ray.face, ray.u, ray.v),
                exit_point,
                body_q,
                body_qd,
                body_q_prev,
                dt,
            )
            return -ray.t - collider.material_thickness[exit_material], canon_direction, exit_velocity, exit_material, True, True
        # Grid-resolved solid slab mid-plane (2 * depth >= h): orient unilaterally toward material
        if exits < 2 or wp.dot(best_direction, normal) > _SAME_EXIT_COSINE:
            return sdf, normal, velocity, material_id, False, False
        local_material = collider.face_material_index[collider.collider_face_offset[collider_id] + best_face]
        local_material = wp.clamp(local_material, 0, collider.collider_material_count[collider_id] - 1)
        exit_material = collider.collider_material_offset[collider_id] + local_material
        exit_point = x_local + best_t * wp.transform_vector(X_inv, best_direction)
        exit_velocity = _collider_point_velocity(
            collider,
            collider_id,
            wp.mesh_eval_velocity(mesh, best_face, best_u, best_v),
            exit_point,
            body_q,
            body_qd,
            body_q_prev,
            dt,
        )
        return -best_t - collider.material_thickness[exit_material], best_direction, exit_velocity, exit_material, True, False

    # Off-center node strictly inside a sub-grid thin wall: both opposite faces lie inside the dual cell [x-h/2, x+h/2]
    # and strictly away from the node (ray_back.t > tolerance rejects zero-distance coplanar seams between abutting boxes),
    # and both flanking S2 points x +/- (h/2) n lie strictly outside the collider (rejects overlapping compound staves)
    if depth < half_cell - tolerance:
        ray_back = wp.mesh_query_ray(mesh, x_local, -normal_local, half_cell)
        if ray_back.result and ray_back.t > tolerance and ray_back.t < half_cell - tolerance:
            if wp.dot(wp.mesh_eval_face_normal(mesh, ray_back.face), normal_local) < 0.0:
                if _dual_cell_flanks_outside(
                    x, normal, x_local, normal_local, half_cell, tolerance, collider, body_q, collider_id
                ):
                    return sdf, normal, velocity, material_id, False, True

    return sdf, normal, velocity, material_id, False, False


@wp.kernel
def rasterize_collider_kernel(
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    voxel_size: float,
    activation_distance: float,
    speculative: bool,
    stop_distance: float,
    dt: float,
    node_positions: wp.array[wp.vec3],
    node_environment_offsets: wp.array[int],
    node_volumes: wp.array[float],
    node_radii: wp.array[float],
    collider_sdf: wp.array[float],
    collider_velocity: wp.array[wp.vec3],
    collider_normals: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_ids: wp.array[int],
):
    """Sample collider data at grid nodes.

    Writes per-node signed distance, contact normal, collider velocity, and
    material parameters (friction and adhesion). Nodes that are too far from
    any collider are marked inactive with a null id and zeroed outputs. The
    adhesion value is scaled by ``dt * voxel_size`` to match the nodal impulse
    units used by the solver.

    Args:
        collider: Collider description and geometry.
        body_q: Rigid body transforms.
        body_qd: Rigid body velocities.
        body_q_prev: Previous rigid body transforms (for finite-difference velocity).
        voxel_size: Grid voxel size [m], used to scale the activation distance.
        activation_distance: Distance (in voxels) below which to activate the collider. Point contacts
            also activate within their stopping distance.
        speculative: Whether to offset the collider velocity so a positive gap can close within the step.
        stop_distance: Distance [m] from the surface where speculative approach stops. Point contacts
            stop with their center at the larger of their radius and this distance.
        dt: Timestep length (used to scale adhesion and finite-difference velocity).
        node_positions: Grid node positions to sample at.
        node_environment_offsets: Packed node offsets by world, or null to query every collider.
        node_volumes: Per-node integration volumes.
        node_radii: Per-node radius kept from collider surfaces, such as the radius of the particle
            carrying a point contact, or null for none.
        collider_sdf: Output signed distance per node, less its radius.
        collider_velocity: Output collider velocity per node, with the speculative offset if enabled.
        collider_normals: Output contact normals per node.
        collider_friction: Output friction coefficient per node, or -1 if inactive.
        collider_adhesion: Output scaled adhesion per node.
        collider_ids: Output collider id per node, or null id if inactive.
    """
    i = wp.tid()
    x = node_positions[i]

    stop = stop_distance
    if x[0] == fem.OUTSIDE:
        bc_active = False
        sdf = _INFINITY
    else:
        environment_index = int(_ALL_COLLIDER_WORLDS)
        if node_environment_offsets:
            environment_index = environment_from_offsets(i, node_environment_offsets)
        sdf, sdf_gradient, sdf_vel, collider_id, material_id = collision_sdf_skip_two_sided(
            x, environment_index, collider, body_q, body_qd, body_q_prev, dt
        )
        activation = activation_distance * voxel_size
        if node_radii:
            # Point contacts measure gaps from the particle surface, and their centers stop at the
            # larger of the radius and the stopping distance
            sdf -= node_radii[i]
            stop = wp.max(stop_distance - node_radii[i], 0.0)
            activation = wp.max(activation, stop)
        bc_active = sdf < activation

    collider_sdf[i] = sdf

    if not bc_active:
        collider_velocity[i] = wp.vec3(0.0)
        collider_normals[i] = wp.vec3(0.0)
        collider_friction[i] = -1.0
        collider_adhesion[i] = 0.0
        collider_ids[i] = _NULL_COLLIDER_ID
        return

    collider_ids[i] = collider_id
    collider_normals[i] = sdf_gradient

    collider_friction[i] = collider.material_friction[material_id]
    # Speculative contacts adhere once within their stopping distance, so adhesion pulls no material across the gap.
    adhesion = 0.0
    if not speculative or sdf <= stop:
        adhesion = collider.material_adhesion[material_id] * dt * node_volumes[i] / voxel_size
    collider_adhesion[i] = adhesion

    # Allow approach until the end-of-step gap reaches the stopping distance, in the activation band of
    # grid contacts, so particles near a wall keep sampling the volume around them instead of bunching
    # against it; nodes within that distance keep the collider velocity.
    if speculative and dt > 0.0:
        sdf_vel -= (wp.max(sdf - stop, 0.0) / dt) * sdf_gradient
    collider_velocity[i] = sdf_vel


@wp.kernel
def orient_inside_tie_contacts(
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    voxel_size: float,
    dt: float,
    node_positions: wp.array[wp.vec3],
    node_environment_offsets: wp.array[int],
    node_volumes: wp.array[float],
    node_material_offsets: wp.array[wp.vec3],
    collider_sdf: wp.array[float],
    collider_velocity: wp.array[wp.vec3],
    collider_normals: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_ids: wp.array[int],
    collider_bilateral: wp.array[wp.int8],
):
    """Apply :func:`_orient_inside_tie` to active grid contacts inside colliders."""
    i = wp.tid()
    if collider_bilateral:
        collider_bilateral[i] = wp.int8(0)
    if collider_ids[i] < 0 or collider_sdf[i] >= 0.0:
        return
    x = node_positions[i]
    environment = int(_ALL_COLLIDER_WORLDS)
    if node_environment_offsets:
        environment = environment_from_offsets(i, node_environment_offsets)
    sdf, normal, velocity, collider_id, material_id = collision_sdf_skip_two_sided(
        x, environment, collider, body_q, body_qd, body_q_prev, dt
    )
    if collider_id != collider_ids[i]:
        return
    tie_sdf, tie_normal, tie_velocity, tie_material, changed, bilateral = _orient_inside_tie(
        x,
        sdf,
        normal,
        velocity,
        collider_id,
        material_id,
        node_material_offsets[i],
        collider,
        body_q,
        body_qd,
        body_q_prev,
        voxel_size,
        dt,
    )
    if bilateral:
        if collider_bilateral:
            collider_bilateral[i] = wp.int8(1)
        collider_adhesion[i] = 0.0
    if not changed:
        return
    collider_sdf[i] = tie_sdf
    collider_normals[i] = tie_normal
    collider_velocity[i] = tie_velocity
    collider_friction[i] = collider.material_friction[tie_material]
    if not bilateral:
        collider_adhesion[i] = collider.material_adhesion[tie_material] * dt * node_volumes[i] / voxel_size


@wp.kernel
def close_thin_wall_contacts(
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    voxel_size: float,
    dt: float,
    node_positions: wp.array[wp.vec3],
    node_environment_offsets: wp.array[int],
    node_volumes: wp.array[float],
    node_radii: wp.array[float],
    collider_sdf: wp.array[float],
    collider_velocity: wp.array[wp.vec3],
    collider_normals: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_ids: wp.array[int],
):
    """Close the contacts of collider nodes next to walls thinner than one cell.

    Grid nodes never move, so a wall lying between two nodes leaves both outside every solid with a positive gap
    that never closes: the native contact stays inactive and the velocity solve sees no wall there. For a node
    outside every solid (``0 < sdf``) with a surface within one cell, the six axis segments of one cell length to
    the neighbouring lattice points are cast against the colliders of the node's world, each in its body frame at
    the step-start pose. A segment that crosses a surface while its far end is outside every solid too crosses a
    wall thinner than the segment (a thick wall has the far end inside, and its own inner nodes carry the native
    contact). The nearest such crossing closes the node's contact: distance 0, the hit face normal oriented toward
    the node, the collider velocity at the crossing point (as :func:`collision_sdf`), and the friction, adhesion and
    id of the hit face's collider and material, so dynamic bodies take the reaction through the rigidity operator
    and the impulse harvest like any contact. Nodes inside a solid and nodes without a surface within one cell are
    left as rasterized. The one-cell segment and the closed distance are structural.
    """
    i = wp.tid()
    x = node_positions[i]
    if x[0] == fem.OUTSIDE:
        return
    sdf = collider_sdf[i]
    if node_radii:
        sdf += node_radii[i]
    if sdf <= 0.0 or sdf > voxel_size:
        return

    environment = int(_ALL_COLLIDER_WORLDS)
    if node_environment_offsets:
        environment = environment_from_offsets(i, node_environment_offsets)
    shared_worlds = environment == _ALL_COLLIDER_WORLDS
    query_begin = int(0)
    query_count = collider.collider_mesh.shape[0]
    if not shared_worlds:
        query_begin = collider.world_collider_offsets[environment]
        query_count = collider.world_collider_offsets[environment + 1] - query_begin

    best_t = float(voxel_size)
    best_collider = int(_NULL_COLLIDER_ID)
    best_face = int(-1)
    best_u = float(0.0)
    best_v = float(0.0)
    best_direction = wp.vec3(0.0)
    for query_offset in range(query_count):
        stable_collider_id = query_offset
        if not shared_worlds:
            stable_collider_id = collider.world_collider_ids[query_begin + query_offset]
        if collider.collider_two_sided_thin:
            if collider.collider_two_sided_thin[stable_collider_id] != 0:
                continue
        mesh = collider.collider_mesh[stable_collider_id]
        body_id = collider.collider_body_index[stable_collider_id]
        b_xform = wp.transform_identity()
        if body_id >= 0:
            b_xform = body_q[body_id]
        b_rot = wp.transform_get_rotation(b_xform)
        x_local = wp.quat_rotate_inv(b_rot, x - wp.transform_get_translation(b_xform))
        for f in range(6):
            axis = f // 2
            step = wp.where(f % 2 == 0, 1.0, -1.0)
            direction = wp.vec3(
                wp.where(axis == 0, step, 0.0), wp.where(axis == 1, step, 0.0), wp.where(axis == 2, step, 0.0)
            )
            ray = wp.mesh_query_ray(mesh, x_local, wp.quat_rotate_inv(b_rot, direction), voxel_size)
            if ray.result and ray.t < best_t:
                far_sdf, _n, _v, _c, _m = collision_sdf_skip_two_sided(
                    x + voxel_size * direction, environment, collider, body_q, body_qd, body_q_prev, dt
                )
                if far_sdf > 0.0:
                    best_t = ray.t
                    best_collider = stable_collider_id
                    best_face = ray.face
                    best_u = ray.u
                    best_v = ray.v
                    best_direction = direction

    if best_collider == _NULL_COLLIDER_ID:
        return

    mesh = collider.collider_mesh[best_collider]
    body_id = collider.collider_body_index[best_collider]
    face_normal = wp.mesh_eval_face_normal(mesh, best_face)
    closest_point = wp.mesh_eval_position(mesh, best_face, best_u, best_v)
    sdf_vel = wp.mesh_eval_velocity(mesh, best_face, best_u, best_v)
    if body_id >= 0:
        # Same rigid velocity at the crossing point as collision_sdf
        b_xform = body_q[body_id]
        b_rot = wp.transform_get_rotation(b_xform)
        sdf_vel = wp.quat_rotate(b_rot, sdf_vel)
        face_normal = wp.quat_rotate(b_rot, face_normal)
        if body_q_prev:
            closest_point_world = wp.transform_point(b_xform, closest_point)
            closest_point_world_prev = wp.transform_point(body_q_prev[body_id], closest_point)
            sdf_vel += (closest_point_world - closest_point_world_prev) / dt
        if body_qd:
            b_v = wp.spatial_top(body_qd[body_id])
            b_w = wp.spatial_bottom(body_qd[body_id])
            b_com = collider.body_com[body_id]
            com_offset_cur = wp.quat_rotate(b_rot, closest_point - b_com)
            ang_vel = wp.length(b_w)
            angle_delta = ang_vel * dt
            if angle_delta > _SMALL_ANGLE_EPS:
                b_rot_delta = wp.quat_from_axis_angle(b_w / ang_vel, angle_delta)
                com_offset_next = wp.quat_rotate(b_rot_delta, com_offset_cur)
                sdf_vel += b_v + (com_offset_next - com_offset_cur) / dt
            else:
                sdf_vel += b_v + wp.cross(b_w, com_offset_cur)
    # The node lies against the segment direction from the crossing point
    normal = wp.normalize(face_normal)
    if wp.dot(normal, best_direction) > 0.0:
        normal = -normal

    local_material_id = collider.face_material_index[collider.collider_face_offset[best_collider] + best_face]
    local_material_id = wp.clamp(local_material_id, 0, collider.collider_material_count[best_collider] - 1)
    material_id = collider.collider_material_offset[best_collider] + local_material_id

    collider_sdf[i] = 0.0
    collider_normals[i] = normal
    collider_velocity[i] = sdf_vel
    collider_friction[i] = collider.material_friction[material_id]
    collider_adhesion[i] = collider.material_adhesion[material_id] * dt * node_volumes[i] / voxel_size
    collider_ids[i] = best_collider


@wp.kernel
def point_contact_radii(
    collider_space_node: wp.array[int],
    evaluation_particle: wp.array[int],
    particle_radius: wp.array[float],
    node_radii: wp.array[float],
):
    """Radius of the particle carrying each point contact node."""
    n = wp.tid()
    space_node = collider_space_node[n]
    node_radii[n] = wp.where(space_node >= 0, particle_radius[evaluation_particle[wp.max(space_node, 0)]], 0.0)


# A capped "picN" collider basis keeps the first N particles of each cell. Ordering them by contact priority first
# keeps resting contacts (deepest first), then approaching ones by time to impact, then separating ones, then
# particles that cannot activate a contact this step: outside the contact band or out of collider range, and last
# inactive particles.


@wp.struct
class PicContactMotion:
    """Particle state that ranks the contacts of a capped particle collider basis."""

    flags: wp.array[wp.int32]
    positions: wp.array[wp.vec3]
    velocities: wp.array[wp.vec3]
    radii: wp.array[float]
    world: wp.array[wp.int32]
    gravity: wp.array[wp.vec3]
    forces: wp.array[wp.vec3]
    inv_mass: wp.array[float]


@wp.func
def _pic_contact_priority(
    p: int,
    particle_environment: wp.array[int],
    motion: PicContactMotion,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    dt: float,
    voxel_size: float,
    contact_gap: float,
):
    """Contact priority as (tier, value), lower first: resting by depth, approaching by time to impact,
    separating by gap, then particles without a contact this step, then inactive particles."""
    if (motion.flags[p] & newton.ParticleFlags.ACTIVE) == 0:
        return wp.vec2(4.0, 0.0)
    environment_index = int(_ALL_COLLIDER_WORLDS)
    if particle_environment:
        environment_index = particle_environment[p]
    sdf, normal, collider_velocity, collider_id, _material_id = collision_sdf(
        motion.positions[p], environment_index, collider, body_q, body_qd, body_q, dt
    )
    if collider_id == _NULL_COLLIDER_ID or sdf >= _INFINITY:
        return wp.vec2(3.0, 0.0)
    radius = motion.radii[p]
    gap = sdf - radius
    stop = wp.max(_PIC_COLLIDER_ACTIVATION_DISTANCE * voxel_size - radius, 0.0)
    # Same band as the contact activation in rasterize_collider_kernel
    if gap >= wp.max(contact_gap, stop):
        return wp.vec2(3.0, gap)
    if gap <= 0.0:
        return wp.vec2(0.0, gap)
    # Free velocity at the end of the step, before contacts and stresses act
    acceleration = motion.gravity[motion.world[p]]
    if motion.forces:
        acceleration += motion.forces[p] * motion.inv_mass[p]
    free_velocity = motion.velocities[p] + dt * acceleration
    approach = -wp.dot(free_velocity - collider_velocity, normal)
    if approach <= 0.0:
        return wp.vec2(2.0, gap)
    return wp.vec2(1.0, wp.max(gap - stop, 0.0) / approach)


@wp.func
def _priority_less(a: wp.vec2, b: wp.vec2):
    return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1])


@wp.kernel
def _pic_select_contacts(
    max_per_cell: int,
    cell_offsets: wp.array[int],
    indices: wp.array[int],
    fraction: wp.array[float],
    coords: wp.array[fem.Coords],
    particle_environment: wp.array[int],
    motion: PicContactMotion,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    dt: float,
    voxel_size: float,
    contact_gap: float,
    keys: wp.array[wp.vec2],
):
    # One thread per cell. Cells within the cap keep their order; fuller cells move their max_per_cell
    # highest-priority entries to the front by partial selection sort.
    cell = wp.tid()
    begin = cell_offsets[cell]
    end = cell_offsets[cell + 1]
    if end - begin <= max_per_cell:
        return
    for j in range(begin, end):
        keys[j] = _pic_contact_priority(
            indices[j], particle_environment, motion, collider, body_q, body_qd, dt, voxel_size, contact_gap
        )
    for i in range(begin, begin + max_per_cell):
        best = i
        best_key = keys[i]
        for j in range(i + 1, end):
            if _priority_less(keys[j], best_key):
                best = j
                best_key = keys[j]
        if best != i:
            keys[best] = keys[i]
            keys[i] = best_key
            tmp_index = indices[i]
            indices[i] = indices[best]
            indices[best] = tmp_index
            tmp_fraction = fraction[i]
            fraction[i] = fraction[best]
            fraction[best] = tmp_fraction
            tmp_coords = coords[i]
            coords[i] = coords[best]
            coords[best] = tmp_coords


def prioritize_pic_contacts(
    pic: fem.PicQuadrature,
    max_per_cell: int,
    particle_environment: wp.array[int] | None,
    motion: PicContactMotion,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    dt: float,
    voxel_size: float,
    temporary_store: fem.TemporaryStore,
):
    """Move the ``max_per_cell`` highest-priority particles of each over-full cell of ``pic`` to the front.

    ``particle_environment`` selects each particle's collider world, or None for all. ``motion`` holds the particle
    state and the forces of the step, which give each particle's free velocity.
    """
    indices = pic._cell_particle_indices
    offsets = pic._cell_particle_offsets
    device = indices.device
    keys = fem.borrow_temporary(temporary_store, shape=indices.shape[0], dtype=wp.vec2, device=device)
    wp.launch(
        _pic_select_contacts,
        dim=offsets.shape[0] - 1,
        inputs=[
            max_per_cell,
            offsets,
            indices,
            pic._cell_particle_fraction,
            pic._cell_particle_coords,
            particle_environment,
            motion,
            collider,
            body_q,
            body_qd,
            dt,
            voxel_size,
            particle_contact_gap(voxel_size),
            keys,
        ],
        device=device,
    )
    keys.release()


@wp.func
def quadratic_bspline(x: float):
    x = wp.abs(x)
    if x < 0.5:
        return 0.75 - x * x
    if x < 1.5:
        return 0.5 * (1.5 - x) * (1.5 - x)
    return 0.0


def make_cell_locator(grid):
    """Functions locating a position's cell and its neighbor cells, on dense or sparse grids."""

    @fem.cache.dynamic_func(suffix=grid.name)
    def containing_cell(geo: grid.CellArg, x: wp.vec3, environment: int, h: float):
        """Lattice coordinates and center of the cell containing ``x``, and whether it exists."""
        if wp.static(isinstance(grid, fem.Nanogrid)):
            uvw = wp.volume_world_to_index(geo.cell_grid, x) + wp.vec3(0.5)
            local_cell = wp.vec3i(int(wp.floor(uvw[0])), int(wp.floor(uvw[1])), int(wp.floor(uvw[2])))
            return local_cell, wp.volume_index_to_world(geo.cell_grid, wp.vec3(local_cell)), True
        sample = grid.cell_lookup(geo, x, 0.0, environment)
        if sample.element_index < 0:
            return wp.vec3i(0), wp.vec3(0.0), False
        sample.element_coords = wp.vec3(0.5)
        return wp.vec3i(0), grid.cell_position(geo, sample), True

    @fem.cache.dynamic_func(suffix=grid.name)
    def neighbor_cell(
        geo: grid.CellArg, local_cell: wp.vec3i, center: wp.vec3, offset: wp.vec3i, environment: int, h: float
    ):
        """Index of the cell ``offset`` away from the containing cell, or -1 outside the grid."""
        if wp.static(isinstance(grid, fem.Nanogrid)):
            ijk = local_cell + offset + geo.env_offsets[environment]
            cell = wp.volume_lookup_index(geo.cell_grid, ijk[0], ijk[1], ijk[2])
            if cell >= 0:
                if geo.cell_env[cell] != environment:
                    cell = -1
            return cell
        target_center = center + h * wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
        target = grid.cell_lookup(geo, target_center, 0.0, environment)
        if target.element_index < 0:
            return -1
        # Grid3D lookups clamp at their boundary: reject clamped cells.
        actual = grid.cell_position(geo, target)
        if wp.length_sq(actual - target_center) >= 1.0e-8 * h * h:
            return -1
        return target.element_index

    return containing_cell, neighbor_cell


@wp.func
def quadratic_bspline_derivative(x: float):
    a = wp.abs(x)
    if a < 0.5:
        return -2.0 * x
    if a < 1.5:
        return -wp.sign(x) * (1.5 - a)
    return 0.0


# Reflected-depth reconstruction of the collider distance around contact nodes: vertex-centred quadratic B-splines
# interpolate the collider distance at the 27 cell vertices around each contact. A vertex behind the contact's exact
# tangent plane, or outside the grid, takes its depth below that plane, so the reconstructed gap stays at or below the
# exact one. Vertex distances are computed once and shared by the contacts around them. Worlds never share vertices:
# sparse grids pack each world in its own tile of the Nanogrid index space, dense grids hold one vertex block per world.


@wp.func
def _node_environment(i: int, node_environment_offsets: wp.array[int]):
    environment = int(0)
    if node_environment_offsets:
        environment = environment_from_offsets(i, node_environment_offsets)
    return environment


def _make_reflect_kernels(grid):
    containing_cell, _neighbor_cell = make_cell_locator(grid)

    @fem.cache.dynamic_func(suffix=grid.name)
    def lower_corner_vertex(geo: grid.CellArg, local_cell: wp.vec3i, center: wp.vec3, environment: int, h: float):
        """Vertex coordinates of the containing cell's lower corner, and the vertex lattice resolution (dense grids)."""
        ijk = wp.vec3i(0)
        res = wp.vec3i(0)
        if wp.static(isinstance(grid, fem.Nanogrid)):
            ijk = local_cell + geo.env_offsets[environment]
        else:
            g = wp.cw_div(center - geo.origin, geo.cell_size) - wp.vec3(0.5)
            ijk = wp.vec3i(int(wp.round(g[0])), int(wp.round(g[1])), int(wp.round(g[2])))
            res = geo.res
        return ijk, res

    # Stencil loops index vertices from the containing cell's lower corner, read once outside the loops.
    @fem.cache.dynamic_func(suffix=grid.name)
    def vertex_index(vertex_grid: wp.uint64, corner: wp.vec3i, res: wp.vec3i, vertex: wp.vec3i, environment: int):
        """Index of the vertex ``vertex`` away from the lower corner ``corner``, or -1 outside the grid."""
        index = int(-1)
        ijk = corner + vertex
        if wp.static(isinstance(grid, fem.Nanogrid)):
            index = wp.volume_lookup_index(vertex_grid, ijk[0], ijk[1], ijk[2])
        elif wp.min(ijk) >= 0 and ijk[0] <= res[0] and ijk[1] <= res[1] and ijk[2] <= res[2]:
            index = ((environment * (res[0] + 1) + ijk[0]) * (res[1] + 1) + ijk[1]) * (res[2] + 1) + ijk[2]
        return index

    @fem.cache.dynamic_func(suffix=grid.name)
    def vertex_position(geo: grid.CellArg, vertex_ijk: wp.array[wp.vec3i], index: int, environment: int):
        x = wp.vec3(0.0)
        if wp.static(isinstance(grid, fem.Nanogrid)):
            ijk = vertex_ijk[index] - geo.env_offsets[environment]
            x = wp.volume_index_to_world(
                geo.cell_grid, wp.vec3(float(ijk[0]), float(ijk[1]), float(ijk[2])) - wp.vec3(0.5)
            )
        else:
            res = geo.res
            k = index % (res[2] + 1)
            j = (index // (res[2] + 1)) % (res[1] + 1)
            i = (index // ((res[1] + 1) * (res[2] + 1))) % (res[0] + 1)
            x = geo.origin + wp.cw_mul(wp.vec3(float(i), float(j), float(k)), geo.cell_size)
        return x

    @fem.cache.dynamic_kernel(suffix=grid.name)
    def mark_stencil_vertices(
        vertex_grid: wp.uint64,
        geo: grid.CellArg,
        h: float,
        node_environment_offsets: wp.array[int],
        node_positions: wp.array[wp.vec3],
        contact_normals: wp.array[wp.vec3],
        contact_gaps: wp.array[float],
        node_radii: wp.array[float],
        needed: wp.array[int],
    ):
        """Flag the stencil vertices in front of each contact's tangent plane with their world plus one."""
        i = wp.tid()
        x = node_positions[i]
        n_p = contact_normals[i]
        if x[0] == fem.OUTSIDE or wp.length_sq(n_p) == 0.0:
            return
        radius = float(0.0)
        if node_radii:
            radius = node_radii[i]
        c_p = x - (contact_gaps[i] + radius) * n_p
        environment = _node_environment(i, node_environment_offsets)
        local_cell, center, found = containing_cell(geo, x, environment, h)
        if not found:
            return
        corner, res = lower_corner_vertex(geo, local_cell, center, environment, h)
        # Vertex coordinates relative to the containing cell's lower corner
        u = (x - center) / h + wp.vec3(0.5)
        base = wp.vec3i(int(wp.floor(u[0] + 0.5)), int(wp.floor(u[1] + 0.5)), int(wp.floor(u[2] + 0.5)))
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    vertex = base + wp.vec3i(a, b, c)
                    x_k = center + h * (wp.vec3(float(vertex[0]), float(vertex[1]), float(vertex[2])) - wp.vec3(0.5))
                    if wp.dot(n_p, x_k - c_p) >= 0.0:
                        index = vertex_index(vertex_grid, corner, res, vertex, environment)
                        if index >= 0 and index < needed.shape[0]:
                            needed[index] = environment + 1

    @fem.cache.dynamic_kernel(suffix=grid.name)
    def vertex_distances(
        geo: grid.CellArg,
        vertex_ijk: wp.array[wp.vec3i],
        separate_worlds: int,
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        max_distance: float,
        needed: wp.array[int],
        values: wp.array[float],
    ):
        """Collider distance at each flagged vertex, clamped to ``max_distance``."""
        index = wp.tid()
        if needed[index] == 0:
            return
        environment = needed[index] - 1
        world = int(_ALL_COLLIDER_WORLDS)
        if separate_worlds != 0:
            world = environment
        sdf, _gradient, _velocity, _collider_id, _material_id = collision_sdf_skip_two_sided(
            vertex_position(geo, vertex_ijk, index, environment),
            world,
            collider,
            body_q,
            body_qd,
            body_q,
            1.0,
        )
        values[index] = wp.min(sdf, max_distance)

    @fem.cache.dynamic_kernel(suffix=grid.name)
    def reflect(
        vertex_grid: wp.uint64,
        geo: grid.CellArg,
        h: float,
        values: wp.array[float],
        node_environment_offsets: wp.array[int],
        node_positions: wp.array[wp.vec3],
        contact_normals: wp.array[wp.vec3],
        contact_gaps: wp.array[float],
        node_radii: wp.array[float],
        out_normals: wp.array[wp.vec3],
        out_values: wp.array[float],
    ):
        """Vertex-centred quadratic B-spline sum of the vertex distances, vertices behind the contact's tangent plane
        or outside the grid taken at their depth below that plane; normal = normalized gradient."""
        i = wp.tid()
        out_normals[i] = wp.vec3(0.0)
        out_values[i] = _INFINITY
        x = node_positions[i]
        n_p = contact_normals[i]
        if x[0] == fem.OUTSIDE or wp.length_sq(n_p) == 0.0:
            return
        radius = float(0.0)
        if node_radii:
            radius = node_radii[i]
        c_p = x - (contact_gaps[i] + radius) * n_p
        environment = _node_environment(i, node_environment_offsets)
        local_cell, center, found = containing_cell(geo, x, environment, h)
        if not found:
            return
        corner, res = lower_corner_vertex(geo, local_cell, center, environment, h)

        u = (x - center) / h + wp.vec3(0.5)
        base = wp.vec3i(int(wp.floor(u[0] + 0.5)), int(wp.floor(u[1] + 0.5)), int(wp.floor(u[2] + 0.5)))
        value = float(0.0)
        gradient = wp.vec3(0.0)
        for a in range(-1, 2):
            qx = u[0] - float(base[0] + a)
            wx = quadratic_bspline(qx)
            dwx = quadratic_bspline_derivative(qx)
            for b in range(-1, 2):
                qy = u[1] - float(base[1] + b)
                wy = quadratic_bspline(qy)
                dwy = quadratic_bspline_derivative(qy)
                for c in range(-1, 2):
                    qz = u[2] - float(base[2] + c)
                    wz = quadratic_bspline(qz)
                    w = wx * wy * wz
                    if w != 0.0:
                        vertex = base + wp.vec3i(a, b, c)
                        x_k = center + h * (
                            wp.vec3(float(vertex[0]), float(vertex[1]), float(vertex[2])) - wp.vec3(0.5)
                        )
                        d_k = wp.dot(n_p, x_k - c_p)
                        if d_k >= 0.0:
                            index = vertex_index(vertex_grid, corner, res, vertex, environment)
                            if index >= 0 and index < values.shape[0]:
                                d_k = values[index]
                        value += w * d_k
                        gradient += d_k * wp.vec3(
                            dwx * wy * wz, wx * dwy * wz, wx * wy * quadratic_bspline_derivative(qz)
                        )

        gradient_length = wp.length(gradient)
        if gradient_length == 0.0:
            return
        out_normals[i] = gradient / gradient_length
        out_values[i] = value

    return mark_stencil_vertices, vertex_distances, reflect


def collider_distance_reflect(
    grid: fem.Geometry,
    collider: Collider,
    body_q: wp.array[wp.transform],
    voxel_size: float,
    node_positions: wp.array[wp.vec3],
    node_environment_offsets: wp.array[int] | None,
    separate_worlds: bool,
    contact_normals: wp.array[wp.vec3],
    contact_gaps: wp.array[float],
    node_radii: wp.array[float] | None,
    temporary_store: fem.TemporaryStore,
):
    """Reflected-depth distance and unit normal at each contact node, from collider distances at the cell
    vertices of ``grid`` around it.

    ``contact_normals`` and ``contact_gaps`` are the exact per-contact query. Contact nodes are packed by world
    along ``node_environment_offsets`` when worlds are separate. Returns ``(normals, values)``; a zero normal and an
    infinite value mark contacts without a normal.
    """
    device = node_positions.device
    mark_stencil_vertices, vertex_distances, reflect = _make_reflect_kernels(grid)
    geo = grid.cell_arg_value(device)
    sparse = isinstance(grid, fem.Nanogrid)
    vertex_grid = grid.vertex_grid.id if sparse else 0
    vertex_ijk = grid._node_ijk if sparse else None
    vertex_count = grid.vertex_count()
    n = node_positions.shape[0]
    max_distance = 4.0 * voxel_size
    values = fem.borrow_temporary(temporary_store, shape=vertex_count, dtype=float, device=device)
    needed = fem.borrow_temporary(temporary_store, shape=vertex_count, dtype=int, device=device)
    out_normals = fem.borrow_temporary(temporary_store, shape=n, dtype=wp.vec3, device=device)
    out_values = fem.borrow_temporary(temporary_store, shape=n, dtype=float, device=device)
    needed.zero_()
    wp.launch(
        mark_stencil_vertices,
        dim=n,
        inputs=[
            vertex_grid,
            geo,
            voxel_size,
            node_environment_offsets,
            node_positions,
            contact_normals,
            contact_gaps,
            node_radii,
            needed,
        ],
        device=device,
    )
    old_query_distance = collider.query_max_dist
    collider.query_max_dist = max(old_query_distance, max_distance)
    try:
        wp.launch(
            vertex_distances,
            dim=vertex_count,
            inputs=[geo, vertex_ijk, int(separate_worlds), collider, body_q, None, max_distance, needed, values],
            device=device,
        )
    finally:
        collider.query_max_dist = old_query_distance
    needed.release()
    wp.launch(
        reflect,
        dim=n,
        inputs=[
            vertex_grid,
            geo,
            voxel_size,
            values,
            node_environment_offsets,
            node_positions,
            contact_normals,
            contact_gaps,
            node_radii,
            out_normals,
            out_values,
        ],
        device=device,
    )
    values.release()
    return out_normals, out_values


@wp.func
def collider_is_deformable(collider_id: int, collider: Collider):
    if collider_id < 0:
        return False
    return collider.collider_particle_offsets[collider_id + 1] > collider.collider_particle_offsets[collider_id]


@wp.kernel
def stabilize_collider_velocity(
    dt: float,
    fraction: float,
    collider_sdf: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    collider_velocity: wp.array[wp.vec3],
):
    """Push penetrating contacts back out by ``fraction`` of their penetration per step."""
    i = wp.tid()
    normal = collider_normals[i]
    if wp.length_sq(normal) == 0.0:
        return
    gap = collider_sdf[i]
    if gap < 0.0:
        collider_velocity[i] -= (fraction * gap / dt) * normal


@wp.kernel
def particle_collider_penetration(
    positions: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    particle_environment: wp.array[int],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    penetration: wp.array[float],
):
    """Depth of each active particle center inside its closest collider, zero outside and out of query range."""
    i = wp.tid()
    penetration[i] = 0.0
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0:
        return
    environment_index = int(_ALL_COLLIDER_WORLDS)
    if particle_environment:
        environment_index = particle_environment[i]
    sdf, _gradient, _velocity, collider_id, _material_id = collision_sdf(
        positions[i], environment_index, collider, body_q, body_qd, body_q_prev, 0.0
    )
    if collider_id != _NULL_COLLIDER_ID and sdf < 0.0:
        penetration[i] = -sdf


@wp.kernel
def recover_node_penetration(
    dt: float,
    fraction: float,
    node_penetration: wp.array[float],
    node_volume: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    collider_velocity: wp.array[wp.vec3],
):
    """Push grid contacts out by ``fraction`` per step of the volume-averaged penetration of the particles they carry."""
    i = wp.tid()
    normal = collider_normals[i]
    volume = node_volume[i]
    if wp.length_sq(normal) == 0.0 or volume <= 0.0:
        return
    collider_velocity[i] += (fraction * node_penetration[i] / (volume * dt)) * normal


@wp.kernel
def fill_collider_coupling_matrices(
    node_positions: wp.array[wp.vec3],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    particle_mass: wp.array[float],
    cell_volume: float,
    particle_block_offset: int,
    collider_ids: wp.array[int],
    J_rows: wp.array[int],
    J_cols: wp.array[int],
    J_values: wp.array[wp.mat33],
    IJtm_values: wp.array[wp.mat33],
):
    i = wp.tid()
    slot = 3 * i

    J_rows[slot + 0] = -1
    J_rows[slot + 1] = -1
    J_rows[slot + 2] = -1
    J_cols[slot + 0] = -1
    J_cols[slot + 1] = -1
    J_cols[slot + 2] = -1

    collider_id = collider_ids[i]

    if collider_is_dynamic(collider_id, collider, body_mass):
        body_id = collider.collider_body_index[collider_id]

        J_rows[slot + 0] = i
        J_rows[slot + 1] = i
        J_cols[slot + 0] = 2 * body_id
        J_cols[slot + 1] = 2 * body_id + 1

        b_pos = wp.transform_get_translation(body_q[body_id])
        b_rot = wp.transform_get_rotation(body_q[body_id])
        R = wp.quat_to_matrix(b_rot)

        x = node_positions[i]
        W = wp.skew(b_pos + R * collider.body_com[body_id] - x)

        Id = wp.identity(n=3, dtype=float)
        J_values[slot + 0] = W
        J_values[slot + 1] = Id

        # Grid impulses need to be scaled by cell_volume

        world_inv_inertia = R @ body_inv_inertia[body_id] @ wp.transpose(R)
        IJtm_values[slot + 0] = -cell_volume * world_inv_inertia @ W
        IJtm_values[slot + 1] = (cell_volume / body_mass[body_id]) * Id

    elif collider_is_deformable(collider_id, collider):
        mesh = collider.collider_mesh[collider_id]
        x = node_positions[i]
        max_dist = collider.query_max_dist + collider.collider_max_thickness[collider_id]
        query = wp.mesh_query_point_no_sign(mesh, x, max_dist)
        if not query.result:
            return

        indices = wp.mesh_get(mesh).indices
        face = query.face
        local_i = indices[3 * face + 0]
        local_j = indices[3 * face + 1]
        local_k = indices[3 * face + 2]

        offset = collider.collider_particle_offsets[collider_id]
        flat_i = offset + local_i
        flat_j = offset + local_j
        flat_k = offset + local_k
        particle_i = collider.collider_particle_ids[flat_i]
        particle_j = collider.collider_particle_ids[flat_j]
        particle_k = collider.collider_particle_ids[flat_k]

        w_i = query.u
        w_j = query.v
        w_k = 1.0 - w_i - w_j

        Id = wp.identity(n=3, dtype=float)

        m_i = particle_mass[particle_i]
        if m_i > 0.0 and w_i > 0.0:
            J_rows[slot + 0] = i
            J_cols[slot + 0] = particle_block_offset + flat_i
            J_values[slot + 0] = w_i * Id
            IJtm_values[slot + 0] = (cell_volume * w_i / m_i) * Id

        m_j = particle_mass[particle_j]
        if m_j > 0.0 and w_j > 0.0:
            J_rows[slot + 1] = i
            J_cols[slot + 1] = particle_block_offset + flat_j
            J_values[slot + 1] = w_j * Id
            IJtm_values[slot + 1] = (cell_volume * w_j / m_j) * Id

        m_k = particle_mass[particle_k]
        if m_k > 0.0 and w_k > 0.0:
            J_rows[slot + 2] = i
            J_cols[slot + 2] = particle_block_offset + flat_k
            J_values[slot + 2] = w_k * Id
            IJtm_values[slot + 2] = (cell_volume * w_k / m_k) * Id


@fem.integrand
def world_position(
    s: fem.Sample,
    domain: fem.Domain,
):
    return domain(s)


@wp.kernel
def normalize_gradient(
    gradient: wp.array[wp.vec3],
    values: wp.array[float],
    normal: wp.array[wp.vec3],
    sdf: wp.array[float],
    velocity: wp.array[wp.vec3],
    dt: float,
    stop_distance: float,
    node_radii: wp.array[float],
):
    """Replace each contact's normal with its normalized distance gradient, and its gap with ``values`` when given,
    up to the closest-point gap, moving the speculative approach velocity from the old normal and gap to the new
    ones."""
    i = wp.tid()
    g = gradient[i]
    # Contacts without a reconstructed gradient keep their closest-point normal
    if wp.length_sq(g) < 1.0e-6:
        return
    corrected_normal = wp.normalize(g)
    previous_normal = normal[i]
    if wp.length_sq(previous_normal) == 0.0:
        normal[i] = corrected_normal
        return
    radius = float(0.0)
    if node_radii:
        radius = node_radii[i]
    stop = wp.max(stop_distance - radius, 0.0)
    sdf_old = sdf[i]
    sdf_new = sdf_old
    if values:
        # The closest-point distance bounds the free travel in every direction, so it caps the reconstructed
        # gap, which interpolation raises near convex edges and corners
        if values[i] < _INFINITY:
            sdf_new = wp.min(values[i] - radius, sdf_old)
    if dt > 0.0:
        velocity[i] += (wp.max(sdf_old - stop, 0.0) / dt) * previous_normal - (
            wp.max(sdf_new - stop, 0.0) / dt
        ) * corrected_normal
    sdf[i] = sdf_new
    normal[i] = corrected_normal


def speculative_stop_distance(voxel_size: float) -> float:
    """Distance [m] from collider surfaces where speculative particle contacts stop approaching.

    It matches the particle contact activation band, where grid contacts activate too. Particle
    centers stop at the larger of their radius and this distance.
    """
    return float(_PIC_COLLIDER_ACTIVATION_DISTANCE) * voxel_size


def particle_contact_gap(voxel_size: float) -> float:
    """Distance [m] from the particle surface within which particle contacts activate.

    Particle contacts may approach at this gap divided by the timestep, so they reach the contact
    band during the step.
    """
    return _PIC_COLLIDER_CONTACT_GAP * voxel_size


def _is_speculative(field: fem.DiscreteField) -> bool:
    """Point (particle) contacts close positive gaps within the step; grid contacts keep their activation band."""
    return field.degree == 0


def rasterize_collider(
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    voxel_size: float,
    dt: float,
    collider_space_restriction: fem.SpaceRestriction,
    collider_node_volume: wp.array[float],
    collider_position_field: fem.DiscreteField,
    collider_distance_field: fem.DiscreteField,
    collider_normal_field: fem.DiscreteField,
    collider_velocity: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_ids: wp.array[int],
    temporary_store: fem.TemporaryStore,
    node_environment_offsets: wp.array | None = None,
    *,
    contact_gap: float = 0.0,
    node_radii: wp.array | None = None,
    thin_wall_closure: bool = False,
    node_material_offsets: wp.array | None = None,
    collider_bilateral: wp.array | None = None,
):
    """Rasterize collider signed-distance, normals, velocity, and material onto grid nodes.

    For each collision node, queries the nearest collider surface and writes the
    signed distance, outward normal, collider velocity, friction, adhesion, and
    collider id to the corresponding output arrays.

    Args:
        collider: Packed collider parameters and geometry.
        body_q: Rigid body transforms.
        body_qd: Rigid body velocities (spatial vectors).
        body_q_prev: Previous rigid body transforms (for finite-difference velocity).
        voxel_size: Grid voxel edge length [m].
        dt: Timestep length [s].
        collider_space_restriction: Space restriction for collision nodes.
        collider_node_volume: Output per-node volume fractions.
        collider_position_field: Output world-space node positions.
        collider_distance_field: Output signed-distance values per node.
        collider_normal_field: Output outward normals per node.
        collider_velocity: Output collider velocity [m/s], with a speculative normal offset for point contacts.
        collider_friction: Output Coulomb friction coefficient per node.
        collider_adhesion: Output adhesion per node [Pa].
        collider_ids: Output collider index per node, or ``_NULL_COLLIDER_ID``.
        temporary_store: Temporary storage for intermediate buffers.
        node_environment_offsets: Packed collision-node offsets by world. If ``None``, every node
            queries every collider in stable order.
        contact_gap: Minimum contact activation distance [m].
        node_radii: Per-node radius subtracted from the signed distance, or ``None`` for none.
            Point contacts pass the radius of their particle, so particles rest on their surface.
        thin_wall_closure: Also close the contacts of nodes next to walls thinner than the node spacing
            (:func:`close_thin_wall_contacts`).
        node_material_offsets: Per-node material centroid minus node position (collision nodes), orienting the
            contact normal of nodes at a distance tie inside a collider (:func:`_orient_inside_tie`); ``None`` keeps
            the closest-point query's face.
    """
    collision_node_count = collider_position_field.dof_values.shape[0]

    collider_position_field.dof_values.fill_(wp.vec3(fem.OUTSIDE))
    fem.interpolate(
        world_position,
        dest=collider_position_field,
        at=collider_space_restriction,
        reduction="first",
        temporary_store=temporary_store,
    )

    # Point contacts also activate within their stopping distance, in the kernel
    activation_distance = (
        0.0 if collider_position_field.degree == 0 else _COLLIDER_ACTIVATION_DISTANCE / collider_position_field.degree
    )
    activation_distance = max(activation_distance, contact_gap / voxel_size)

    wp.launch(
        rasterize_collider_kernel,
        dim=collision_node_count,
        inputs=[
            collider,
            body_q,
            body_qd,
            body_q_prev,
            voxel_size,
            activation_distance,
            _is_speculative(collider_position_field),
            speculative_stop_distance(voxel_size),
            dt,
            collider_position_field.dof_values,
            node_environment_offsets,
            collider_node_volume,
            node_radii,
            collider_distance_field.dof_values,
            collider_velocity,
            collider_normal_field.dof_values,
            collider_friction,
            collider_adhesion,
            collider_ids,
        ],
    )

    if node_material_offsets is not None and not _is_speculative(collider_position_field) and node_radii is None:
        wp.launch(
            orient_inside_tie_contacts,
            dim=collision_node_count,
            inputs=[
                collider,
                body_q,
                body_qd,
                body_q_prev,
                voxel_size,
                dt,
                collider_position_field.dof_values,
                node_environment_offsets,
                collider_node_volume,
                node_material_offsets,
            ],
            outputs=[
                collider_distance_field.dof_values,
                collider_velocity,
                collider_normal_field.dof_values,
                collider_friction,
                collider_adhesion,
                collider_ids,
                collider_bilateral,
            ],
        )

    if thin_wall_closure:
        wp.launch(
            close_thin_wall_contacts,
            dim=collision_node_count,
            inputs=[
                collider,
                body_q,
                body_qd,
                body_q_prev,
                voxel_size,
                dt,
                collider_position_field.dof_values,
                node_environment_offsets,
                collider_node_volume,
                node_radii,
            ],
            outputs=[
                collider_distance_field.dof_values,
                collider_velocity,
                collider_normal_field.dof_values,
                collider_friction,
                collider_adhesion,
                collider_ids,
            ],
        )


def interpolate_collider_normals(
    collider_distance_field: fem.DiscreteField,
    collider_normal_field: fem.DiscreteField,
    distance_gradients: wp.array[wp.vec3],
    *,
    collider_velocity: wp.array[wp.vec3],
    dt: float,
    stop_distance: float = 0.0,
    node_radii: wp.array | None = None,
    distance_values: wp.array | None = None,
):
    """Replace collider normals with the normalized ``distance_gradients``.

    The gradients come from :func:`collider_distance_reflect`. With ``distance_values``, point (particle)
    contacts also take the reconstructed distances as their gaps, up to their closest-point gaps; grid contacts keep
    their exact gaps.

    Args:
        collider_distance_field: Per-node signed-distance field (gaps updated in place with ``distance_values``).
        collider_normal_field: Per-node normal field (updated in place).
        distance_gradients: Per-node distance gradients; zero gradients keep the closest-point normal.
        collider_velocity: Collider constraint velocities, updated for the corrected normals [m/s].
        dt: Timestep length [s].
        stop_distance: Distance [m] where speculative contacts stop approaching, as in
            :func:`rasterize_collider`.
        node_radii: Per-node radius of point contacts, as in :func:`rasterize_collider`, or ``None``.
        distance_values: Per-node reconstructed distances [m] replacing the gaps of point contacts when smaller,
            or ``None``.
    """
    wp.launch(
        normalize_gradient,
        dim=collider_normal_field.dof_values.shape,
        inputs=[
            distance_gradients,
            distance_values,
            collider_normal_field.dof_values,
            collider_distance_field.dof_values,
            collider_velocity,
            dt if _is_speculative(collider_normal_field) else 0.0,
            stop_distance,
            node_radii,
        ],
    )


def build_rigidity_operator(
    cell_volume: float,
    node_volumes: wp.array[float],
    node_positions: wp.array[wp.vec3],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    particle_mass: wp.array[float],
    collider_ids: wp.array[int],
) -> tuple[wps.BsrMatrix, wps.BsrMatrix]:
    """Build the collider operator that couples collider impulses to finite-mass DOFs.

    Builds block-sparse maps between active collider nodes and finite-mass
    collider DOFs. Rigid-body DOFs occupy the first ``2 * body_count`` block
    columns; deformable collider vertices use a compact block range after that
    rather than their global model particle ids.

    Internally constructs:
      - J: kinematic Jacobian blocks per node relating collider DOF velocity to nodal velocity.
      - IJtm: mass- and inertia-scaled transpose mapping.

    The returned operator is (J @ IJtm) and corresponds the collider Delassus operator.

    Args:
        cell_volume: Grid cell volume as scaling factor to node_volumes.
        node_volumes: Per-velocity-node volume fractions.
        node_positions: World-space node positions (3D).
        collider: Packed collider parameters and geometry handles.
        body_q: Rigid body transforms.
        body_mass: Rigid body masses.
        body_inv_inertia: Rigid body inverse inertia tensors.
        particle_mass: Particle masses for deformable mesh colliders.
        collider_ids: Per-velocity-node collider id, or `_NULL_COLLIDER_ID` when not active.

    Returns:
        A tuple of ``warp.sparse.BsrMatrix`` (J, IJtm) representing the rigidity coupling operator ``J @ IJtm``
    """

    vel_node_count = node_volumes.shape[0]
    body_count = body_q.shape[0]
    deformable_vertex_count = collider.collider_particle_ids.shape[0]
    particle_block_offset = 2 * body_count

    max_blocks_per_node = 3
    J_rows = wp.empty(vel_node_count * max_blocks_per_node, dtype=int)
    J_cols = wp.empty(vel_node_count * max_blocks_per_node, dtype=int)
    J_values = wp.empty(vel_node_count * max_blocks_per_node, dtype=wp.mat33)
    IJtm_values = wp.empty(vel_node_count * max_blocks_per_node, dtype=wp.mat33)

    wp.launch(
        fill_collider_coupling_matrices,
        dim=vel_node_count,
        inputs=[
            node_positions,
            collider,
            body_q,
            body_mass,
            body_inv_inertia,
            particle_mass,
            cell_volume,
            particle_block_offset,
            collider_ids,
            J_rows,
            J_cols,
            J_values,
            IJtm_values,
        ],
    )

    J = wps.bsr_from_triplets(
        rows_of_blocks=vel_node_count,
        cols_of_blocks=particle_block_offset + deformable_vertex_count,
        rows=J_rows,
        columns=J_cols,
        values=J_values,
    )

    IJtm = wps.bsr_from_triplets(
        cols_of_blocks=vel_node_count,
        rows_of_blocks=particle_block_offset + deformable_vertex_count,
        columns=J_rows,
        rows=J_cols,
        values=IJtm_values,
    )

    return J, IJtm
