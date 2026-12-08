# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Swept wall push-back, phase fractions and implicit density projection (IDP) for implicit MPM.

Runs inside :meth:`SolverImplicitMPM._step_impl` after the particles are advected (``_update_particles``)::

    [snapshot x_n] -> G2P + advection -> [same-side G2P on thin-wall cuts] -> [swept wall push-back]
                   -> [phase fractions + IDP + position-only clip]

Swept wall push-back
    Every collider of the particle's world is swept in its own frame: the start point is the particle position at
    the start of the step in the body frame at ``t_n`` (``X_s^-1 x_n``), the end point the advected position in the
    body frame at ``t_{n+1}`` (``X_e^-1 x_{n+1}``), so a wall moving several thicknesses per step, a rotating baffle
    or a lifted and shaken thin container is never crossed. ``X_e`` integrates the body velocity over the step
    with the same formula as the analytic seal (COM + v dt, quaternion integrate w dt). Two tests per collider:
    (a) tunnelling, the segment enters the solid through a face on its way (ray query, entering when the ray
    direction opposes the face normal), and (b) proximity or already inside (closest point, sign as the collider
    distance of the grid contacts: winding number for winding-number colliders, averaged face normal otherwise),
    searched up to the step length plus the particle radius, and at least the collider query distance.
    Two regimes, so that every contact has a single source of momentum exchange:

    * sub-grid, where the grid cannot resolve the boundary at the contact: a THIN solid (a ray from one cell ``h``
      behind the contact enters the solid's back face, :func:`_thin_solid`), a NARROW gap (a facing surface of the
      same collider along ``+n``, or another collider of the world in any direction, within a particle diameter
      ``2 r_p`` plus two ulps, :func:`_narrow_gap`), deformable colliders (thin cloth), and tunnelling (a segment
      passing through a solid). The particle centre keeps the physical particle radius ``r_p``
      (``mpm_model.particle_radius``, half the seeding spacing) plus the face material thickness from the surface:
      the corrected point is ``surface + (r_p + thickness) n``, so a gap narrower than ``2 r_p`` admits no
      particle centre. The approaching relative normal velocity against the wall velocity ``v_c + w x (x - x_c)``
      (deformable colliders: the mesh velocity) is removed with the face Coulomb friction
      (:func:`solve_coulomb_isotropic`), the velocity gradient is rigidified, and the impulse ``-m_p dv`` is booked
      once per correction on the body (linear, and angular about the COM at ``t_{n+1}``) or on the three face
      vertices of a deformable collider (barycentric).
    * grid-resolved, everywhere else (thick colliders with room for particles): the native grid contact is the only
      momentum exchange. The push-back only removes a penetration of the standoff, position only: velocity, velocity
      gradient and impulses untouched. Density-projected particles keep ``r_p + thickness`` (the phase fractions model
      them as their rest-volume box, so a centre closer than ``r_p`` reads over-dense); the others (granular and solid
      continua) only the offset surface (``surface + thickness n``, the native ``project_outside`` convention). A
      swept crossing that does not leave the solid again before its end is such a penetration (removed back through
      its entry face), not a tunnel.

    Corrections are counted per regime in ``pushback_regime_counts`` (tunnel, sub-grid proximity, grid-resolved).

Phase fractions (cell centred, after push-back, collider frames at ``t_{n+1}``)
    ``alpha_f = sum_p V_p w(x_p - x_c) / h^3`` over the IDP particles (quadratic B-spline, the measurement of
    :func:`density_measurement.make_grid_volume_kernel`); ``capacity = 1 - alpha_s`` is the same B-spline summed
    over the free half-cell boxes of the 27 neighbour cells (:func:`density_measurement.free_box_mask`).

    B-spline consistency: lattice seeding at spacing ``h/2`` puts one particle of volume ``(h/2)^3`` at the centre
    of every half-cell box, so its deposit is exactly the midpoint quadrature of the B-spline over the occupied
    half boxes. The capacity uses the same quadrature over the free half boxes
    (:func:`density_measurement.free_kernel_midpoint_mass`), hence a perfectly packed fluid reads
    ``alpha_f == capacity`` in every cell, wall cells included. (The exact half-box integrals of
    :func:`density_measurement.free_kernel_mass` differ from the midpoint rule by ``f''/192`` per half box, e.g.
    ``1/96`` in a cell next to a face-aligned wall: the midpoint rule is exact for the full lattice sum, the
    B-spline transform vanishing at every non-zero integer frequency, but not per half box. Reading the exact
    integral as capacity would compress every resting wall layer.) ``r = max(0, alpha_f - capacity)``.

Face openness
    Each cell face is split into 4 sub-faces (``2 x 2`` half-box pairs); a sub-face is open when both half boxes
    it separates are free and the segment between their centres (length ``h/2``) crosses no collider surface (the
    thin-wall test). ``beta = open / 4``. Each face is evaluated once, by its lower cell (or by the existing cell
    when the other one is not allocated), so the operator is exactly symmetric. Masks, capacities and faces are
    evaluated only in the fluid neighbourhood (cells with ``alpha_f > 0`` and their neighbours): nothing else is read,
    so large fixed grids cost little away from the fluid.

IDP Poisson problem (sign corrected): ``-div(beta grad psi) = r``, ``dx_face = -beta d(psi)/dn``
    An over-dense cell has ``r > 0`` and must spread outward, ``div dx = +r``. With the scaled unknown
    ``phi = psi / h^2`` the finite-volume operator is ``(A phi)_c = sum_f beta_f (phi_c - phi_nb) = r_c``
    (symmetric positive semi-definite): unknown neighbours give off-diagonal terms, air neighbours and
    unallocated sparse-grid neighbours behind an open face are Dirichlet (``phi_nb = 0``, diagonal ``+= beta``),
    closed faces (``beta = 0``: solid, thin wall) are Neumann. The operator is singular on every connected
    component of unknowns that touches no Dirichlet face (an all-Neumann pocket, or wall-sliver cells whose open faces
    only join each other, even inside a world that has a free surface); the components are labelled on the device
    (min-label propagation) and the residuals of each singular one are projected to zero mean over it, so CG from
    zero stays in the range. Face displacement (metres) along ``+e_a``: ``g = -beta h (phi_upper - phi_lower)``.
    Particle displacement: staggered trilinear interpolation of the face values (face lattice = cell lattice
    shifted by ``h/2`` along ``a``; missing faces read zero), clamped to ``|dx_p| <= 0.5 h`` (user rule, half a
    cell per step), then clipped against the colliders at ``t_{n+1}`` with the same ``r_p`` tests
    (position only: velocities, velocity gradients and impulses are never touched by IDP).

Solver tolerance: one-particle volume-fraction quantum
    Jacobi-preconditioned CG, matrix free, on the unknown cells only (compacted every step: prefix scan for one
    world, stable radix sort by world otherwise), one batch per world, stops when the residual 2-norm of a world is
    below ``q = min(V_p) / h^3``, the volume fraction one particle adds to a cell: density errors below one particle
    are not resolvable by moving particles. The CG kernels follow ``warp.optim.linear.cg``, but its batched dot
    products cannot serve here: on CUDA they plan their segments once, from the batch offsets at construction, while
    the per-world unknowns change every step (the stale plan stopped every world at iteration 0). The per-world dot
    products read the current offsets; captured, the loop is a conditional graph that exits at convergence. In particular a resting packing, whose ``r`` is round-off, is not moved.
    The iteration cap ``k = ceil((n / pi) ln(2 / q))`` with ``n`` the largest initial extent of the IDP particles
    of a world in cells is the Jacobi-PCG estimate for reducing the residual by ``q / 2`` on an ``n``-cell domain.

Same-side G2P on thin-wall cuts (``thin_wall_transfer_mask``)
    A particle whose Q1 velocity stencil has a node on the other side of a thin wall (the segment from the
    particle to the node crosses a collider surface and the node lies outside every collider) gathers its velocity
    and velocity gradient only from the same-side nodes, renormalized, and is re-advected from ``x_n``. Particles
    without such nodes keep the native transfer bit for bit. The P2G counterpart is not implemented.
"""

import contextlib
import math
import time

import numpy as np
import warp as wp
import warp.fem as fem
import warp.sparse as wps
from warp.fem import cache

import newton

from .contact_solver_kernels import solve_coulomb_isotropic
from .density_measurement import free_kernel_midpoint_mass, make_grid_volume_kernel
from .rasterized_collisions import (
    _ALL_COLLIDER_WORLDS,
    _CLOSEST_POINT_NORMAL_EPSILON,
    _INFINITY,
    _SDF_SIGN_FROM_AVERAGE_NORMAL,
    Collider,
    collision_sdf,
    get_average_face_normal,
    make_cell_locator,
    quadratic_bspline,
)

wp.set_module_options({"enable_backward": False, "max_unroll": 0})

__all__ = ["PhaseFractionIDP", "projection_budget"]

_HALF_CELL_DIAGONAL = wp.constant(0.5 * math.sqrt(3.0))
"""Half diagonal of a unit cell. The segments between the half-box centres of a cell and of its face neighbours stay
within ``sqrt(0.75^2 + 2 * 0.25^2) ~ 0.83`` cells of the cell centre, so no surface farther than this crosses them."""

_CELL_DIAGONAL = wp.constant(math.sqrt(3.0))
"""Cell diagonal: the farthest Q1 node of its containing cell from a particle."""

_HALF_BOX_REACH = wp.constant(0.25 * math.sqrt(3.0))
"""Distance of the half-box centres from their cell centre, in cells."""

_SUBFACE_FRACTION = wp.constant(0.25)
"""Each cell face is split into 2 x 2 half-box sub-faces."""

_MAX_DISPLACEMENT_CELLS = 0.5
"""User rule: an IDP step moves a particle by at most half a cell."""

_DOT_TILE = 256

#: Q32.32 fixed point of the order-independent cell sums (phase fractions, fluid moments, capacities, residual sums):
#: every float32 contribution is scaled by 2^32 (a power of two: exact) and summed in int64, so a sum no longer depends on
#: the order of the atomics and repeated runs give identical projections. Cell sums stay far below 2^31 (volume fractions
#: and moments [m] of one cell; residual sums over a component of one grid); contributions below 2^-32 round to the
#: nearest multiple (a 2.3e-10 absolute floor, far below the one-particle volume-fraction tolerance).
_FIXED_ONE = 4294967296.0
_FIXED_SCALE = wp.constant(_FIXED_ONE)


@wp.func
def _fixed(x: float):
    return wp.int64(wp.round(x * _FIXED_SCALE))


@wp.kernel
def fixed_to_float(fixed: wp.array[wp.int64], out: wp.array[float]):
    i = wp.tid()
    out[i] = float(wp.float64(fixed[i]) / wp.float64(_FIXED_SCALE))


@wp.kernel
def fixed_to_vec3(fixed: wp.array2d[wp.int64], out: wp.array[wp.vec3]):
    i = wp.tid()
    s = wp.float64(_FIXED_SCALE)
    out[i] = wp.vec3(
        float(wp.float64(fixed[i, 0]) / s), float(wp.float64(fixed[i, 1]) / s), float(wp.float64(fixed[i, 2]) / s)
    )
"""Threads per reduction tile of the CG dot products (launch configuration)."""

_FLOAT32_EPSILON = wp.constant(1.1920929e-07)
"""Machine epsilon of float32 (2^-23): two ulps of guard on the particle-diameter gap test."""

_CORNER_PASSES = 3
"""Collider sweeps per particle: a point in a concave corner needs one correction per face meeting there, and at most
three independent face normals meet at a corner in 3D. Sweeps stop early once nothing moves."""


# ---------------------------------------------------------------------------------------------------------------------
# Body frames at the end of the step


@wp.func
def _quat_integrate(q: wp.quat, w: wp.vec3, dt: float):
    """Rotation after ``dt`` at angular velocity ``w`` (as ``seal_kernels._quat_integrate``)."""
    dq = wp.quat(w[0], w[1], w[2], 0.0) * q
    return wp.normalize(q + dq * (0.5 * dt))


@wp.kernel
def body_end_frames(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    dt: float,
    body_q_end: wp.array[wp.transform],
    body_com_end: wp.array[wp.vec3],
):
    """Body frames and centres of mass at ``t_{n+1}`` (formula of ``seal_kernels._body_end``)."""
    b = wp.tid()
    X_b = body_q[b]
    v_c = wp.vec3(0.0)
    w = wp.vec3(0.0)
    if body_qd:
        v_c = wp.spatial_top(body_qd[b])
        w = wp.spatial_bottom(body_qd[b])
    com = wp.vec3(0.0)
    if body_com:
        com = body_com[b]
    x_c1 = wp.transform_point(X_b, com) + v_c * dt
    q1 = _quat_integrate(wp.transform_get_rotation(X_b), w, dt)
    body_q_end[b] = wp.transform(x_c1 - wp.quat_rotate(q1, com), q1)
    body_com_end[b] = x_c1


# ---------------------------------------------------------------------------------------------------------------------
# Collider queries


@wp.func
def _world_collider_range(environment: int, collider: Collider):
    """First entry, count and sharing of the colliders of a world (all colliders for the shared sentinel)."""
    if environment == _ALL_COLLIDER_WORLDS:
        return int(0), collider.collider_mesh.shape[0], True
    begin = collider.world_collider_offsets[environment]
    return begin, collider.world_collider_offsets[environment + 1] - begin, False


@wp.func
def _world_collider_id(collider: Collider, shared: bool, begin: int, offset: int):
    if shared:
        return offset
    return collider.world_collider_ids[begin + offset]


@wp.func
def _face_material(collider: Collider, collider_id: int, face: int):
    """Global material of a collider face (as ``_query_collider_sdf``)."""
    local = collider.face_material_index[collider.collider_face_offset[collider_id] + face]
    local = wp.clamp(local, 0, collider.collider_material_count[collider_id] - 1)
    return collider.collider_material_offset[collider_id] + local


@wp.func
def _closest_surface(mesh: wp.uint64, x: wp.vec3, max_dist: float, winding: bool):
    """Closest surface point, outward normal there and sign of ``x`` (sign convention of ``_query_collider_sdf``)."""
    if winding:
        query = wp.mesh_query_point_sign_winding_number(mesh, x, max_dist)
    elif wp.static(_SDF_SIGN_FROM_AVERAGE_NORMAL):
        query = wp.mesh_query_point_no_sign(mesh, x, max_dist)
    else:
        query = wp.mesh_query_point(mesh, x, max_dist)

    found = query.result
    closest = wp.vec3(0.0)
    normal = wp.vec3(0.0)
    sign = float(1.0)
    face = int(-1)
    bary_u = float(0.0)
    bary_v = float(0.0)
    if found:
        face = query.face
        bary_u = query.u
        bary_v = query.v
        closest = wp.mesh_eval_position(mesh, face, bary_u, bary_v)
        if winding:
            normal = wp.mesh_eval_face_normal(mesh, face)
            sign = query.sign
        elif wp.static(_SDF_SIGN_FROM_AVERAGE_NORMAL):
            normal = get_average_face_normal(mesh, closest)
            if wp.length_sq(normal) == 0.0:
                normal = wp.mesh_eval_face_normal(mesh, face)
            sign = wp.where(wp.dot(normal, x - closest) > 0.0, 1.0, -1.0)
        else:
            normal = wp.mesh_eval_face_normal(mesh, face)
            sign = query.sign
    return found, closest, normal, sign, face, bary_u, bary_v


@wp.func
def _sweep_tunnel(mesh: wp.uint64, collider: Collider, collider_id: int, start: wp.vec3, end: wp.vec3, radius: float):
    """(a) Tunnelling: the segment ``start -> end`` (collider frame) enters the solid through a face; the end point
    goes back to ``radius + thickness`` in front of the entry point.

    Returns whether the end point moved, the corrected end point, the outward contact normal, the contact material
    and the contact face with its barycentric coordinates.
    """
    corrected = bool(False)
    p = end
    normal = wp.vec3(0.0)
    material = int(0)
    face = int(-1)
    bary_u = float(0.0)
    bary_v = float(0.0)
    segment = end - start
    length = wp.length(segment)
    if length > 0.0:
        direction = segment / length
        ray = wp.mesh_query_ray(mesh, start, direction, length)
        if ray.result:
            face_normal = wp.mesh_eval_face_normal(mesh, ray.face)
            if wp.dot(direction, face_normal) < 0.0:
                material = _face_material(collider, collider_id, ray.face)
                p = start + ray.t * direction + (radius + collider.material_thickness[material]) * face_normal
                normal = face_normal
                face = ray.face
                bary_u = ray.u
                bary_v = ray.v
                corrected = True
    return corrected, p, normal, material, face, bary_u, bary_v


@wp.func
def _sweep_proximity(
    mesh: wp.uint64,
    winding: bool,
    collider: Collider,
    collider_id: int,
    start: wp.vec3,
    end: wp.vec3,
    radius: float,
    min_reach: float,
):
    """(b) Proximity or already inside: the end point goes to ``radius + thickness`` outside the closest surface.

    The surface is searched up to the segment length plus the radius, and at least ``min_reach`` (the collider query
    distance for the push-back, so resting points inside a solid are found). Returns as :func:`_sweep_tunnel`.
    """
    corrected = bool(False)
    p = end
    normal = wp.vec3(0.0)
    material = int(0)
    face = int(-1)
    bary_u = float(0.0)
    bary_v = float(0.0)
    reach = wp.max(radius + wp.length(end - start), min_reach) + collider.collider_max_thickness[collider_id]
    found, closest, surface_normal, sign, closest_face, closest_u, closest_v = _closest_surface(
        mesh, end, reach, winding
    )
    if found:
        closest_material = _face_material(collider, collider_id, closest_face)
        target = radius + collider.material_thickness[closest_material]
        offset = end - closest
        distance = wp.length(offset)
        if sign < 0.0 or distance < target:
            outward = surface_normal
            if distance >= _CLOSEST_POINT_NORMAL_EPSILON:
                outward = offset * (sign / distance)
            p = closest + target * outward
            normal = outward
            material = closest_material
            face = closest_face
            bary_u = closest_u
            bary_v = closest_v
            corrected = True
    return corrected, p, normal, material, face, bary_u, bary_v


@wp.func
def _sweep_surface(
    mesh: wp.uint64,
    winding: bool,
    collider: Collider,
    collider_id: int,
    start: wp.vec3,
    end: wp.vec3,
    radius: float,
    min_reach: float,
):
    """(a) then (b), position only: whether the end point moved, and the corrected end point."""
    tunnelled, p, _n0, _m0, _f0, _u0, _v0 = _sweep_tunnel(mesh, collider, collider_id, start, end, radius)
    near, p, _n1, _m1, _f1, _u1, _v1 = _sweep_proximity(
        mesh, winding, collider, collider_id, start, p, radius, min_reach
    )
    return tunnelled or near, p


@wp.func
def _thin_solid(mesh: wp.uint64, contact: wp.vec3, normal: wp.vec3, cell: float):
    """Whether the solid behind a contact (along ``-normal``, collider frame) ends within one cell.

    A ray from one cell behind the contact toward it enters the solid through its back face when the solid is
    thinner than the cell; a thicker solid holds that point inside, and the ray then only exits at the contact.
    """
    ray = wp.mesh_query_ray(mesh, contact - cell * normal, normal, cell)
    if ray.result:
        return wp.dot(wp.mesh_eval_face_normal(mesh, ray.face), normal) < 0.0
    return False


@wp.func
def _narrow_gap(
    contact: wp.vec3,
    normal: wp.vec3,
    own_collider: int,
    gap: float,
    environment: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
):
    """Whether the contact (world frame) has less than ``gap`` of room: a surface of its own collider faces it along
    ``normal`` within ``gap`` (ray), or another collider of the world comes within ``gap`` of it in any direction
    (closest point), as in the wedge between a piston corner and its bore wall."""
    begin, count, shared = _world_collider_range(environment, collider)
    for k in range(count):
        collider_id = _world_collider_id(collider, shared, begin, k)
        body = collider.collider_body_index[collider_id]
        X = wp.transform_identity()
        if body >= 0:
            X = body_q[body]
        X_inv = wp.transform_inverse(X)
        mesh = collider.collider_mesh[collider_id]
        local = wp.transform_point(X_inv, contact)
        if collider_id == own_collider:
            direction = wp.transform_vector(X_inv, normal)
            ray = wp.mesh_query_ray(mesh, local, direction, gap)
            if ray.result:
                # Surfaces facing the contact; the contact's own face (facing away) is ignored
                if wp.dot(wp.mesh_eval_face_normal(mesh, ray.face), direction) < 0.0:
                    return True
        else:
            query = wp.mesh_query_point_no_sign(mesh, local, gap)
            if query.result:
                return True
    return False


@wp.func
def _subgrid_contact(
    mesh: wp.uint64,
    collider_id: int,
    contact: wp.vec3,
    normal: wp.vec3,
    X: wp.transform,
    cell: float,
    gap: float,
    environment: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
):
    """Whether the grid cannot resolve the boundary at a contact (collider frame ``X``): the solid is thinner than one
    cell behind it, or another surface faces it closer than a particle diameter (``gap``)."""
    if _thin_solid(mesh, contact, normal, cell):
        return True
    return _narrow_gap(
        wp.transform_point(X, contact), wp.transform_vector(X, normal), collider_id, gap, environment, collider, body_q
    )


@wp.func
def _sweep_proximity_regime(
    mesh: wp.uint64,
    winding: bool,
    collider: Collider,
    collider_id: int,
    start: wp.vec3,
    end: wp.vec3,
    radius: float,
    resolved_radius: float,
    min_reach: float,
    always_subgrid: bool,
    X: wp.transform,
    cell: float,
    gap: float,
    environment: int,
    body_q: wp.array[wp.transform],
):
    """(b) of the push-back in two regimes (collider frame ``X``).

    Sub-grid (:func:`_subgrid_contact`, or ``always_subgrid`` for deformable colliders): the end point goes to
    ``radius + thickness`` outside the closest surface, as :func:`_sweep_proximity`. Grid-resolved: only a
    penetration of the standoff ``resolved_radius + thickness`` is removed (``resolved_radius``: the particle
    radius for density-projected particles, zero otherwise). Returns as :func:`_sweep_tunnel`, plus whether the
    contact is sub-grid.
    """
    corrected = bool(False)
    subgrid = bool(True)
    p = end
    normal = wp.vec3(0.0)
    material = int(0)
    face = int(-1)
    bary_u = float(0.0)
    bary_v = float(0.0)
    reach = wp.max(radius + wp.length(end - start), min_reach) + collider.collider_max_thickness[collider_id]
    found, closest, surface_normal, sign, closest_face, closest_u, closest_v = _closest_surface(
        mesh, end, reach, winding
    )
    if found:
        closest_material = _face_material(collider, collider_id, closest_face)
        thickness = collider.material_thickness[closest_material]
        offset = end - closest
        distance = wp.length(offset)
        if sign < 0.0 or distance < radius + thickness:
            outward = surface_normal
            if distance >= _CLOSEST_POINT_NORMAL_EPSILON:
                outward = offset * (sign / distance)
            if not always_subgrid:
                subgrid = _subgrid_contact(
                    mesh, collider_id, closest, outward, X, cell, gap, environment, collider, body_q
                )
            target = wp.where(subgrid, radius, resolved_radius) + thickness
            if sign < 0.0 or distance < target:
                p = closest + target * outward
                normal = outward
                material = closest_material
                face = closest_face
                bary_u = closest_u
                bary_v = closest_v
                corrected = True
    return corrected, p, normal, material, face, bary_u, bary_v, subgrid


@wp.func
def _segment_blocked(a: wp.vec3, b: wp.vec3, environment: int, collider: Collider, body_q: wp.array[wp.transform]):
    """Whether the segment ``a -> b`` (world frame) crosses a collider surface of the world."""
    segment = b - a
    length = wp.length(segment)
    if length == 0.0:
        return False
    direction = segment / length
    begin, count, shared = _world_collider_range(environment, collider)
    for k in range(count):
        collider_id = _world_collider_id(collider, shared, begin, k)
        body = collider.collider_body_index[collider_id]
        X = wp.transform_identity()
        if body >= 0:
            X = body_q[body]
        X_inv = wp.transform_inverse(X)
        ray = wp.mesh_query_ray(
            collider.collider_mesh[collider_id],
            wp.transform_point(X_inv, a),
            wp.transform_vector(X_inv, direction),
            length,
        )
        if ray.result:
            return True
    return False


@wp.func
def _near_surface(x: wp.vec3, environment: int, collider: Collider, body_q: wp.array[wp.transform], max_dist: float):
    """Whether a collider surface of the world lies within ``max_dist`` (plus its thickness) of ``x`` (unsigned)."""
    begin, count, shared = _world_collider_range(environment, collider)
    for k in range(count):
        collider_id = _world_collider_id(collider, shared, begin, k)
        body = collider.collider_body_index[collider_id]
        X = wp.transform_identity()
        if body >= 0:
            X = body_q[body]
        query = wp.mesh_query_point_no_sign(
            collider.collider_mesh[collider_id],
            wp.transform_point(wp.transform_inverse(X), x),
            max_dist + collider.collider_max_thickness[collider_id],
        )
        if query.result:
            return True
    return False


@wp.func
def _clip_segment(
    start: wp.vec3,
    end: wp.vec3,
    radius: float,
    environment: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
):
    """Position-only clip of ``start -> end`` against the colliders in their frames ``body_q`` (no response)."""
    p = end
    begin, count, shared = _world_collider_range(environment, collider)
    for _sweep in range(_CORNER_PASSES):
        moved = bool(False)
        for k in range(count):
            collider_id = _world_collider_id(collider, shared, begin, k)
            body = collider.collider_body_index[collider_id]
            X = wp.transform_identity()
            if body >= 0:
                X = body_q[body]
            X_inv = wp.transform_inverse(X)
            corrected, p_local = _sweep_surface(
                collider.collider_mesh[collider_id],
                collider.collider_winding_number[collider_id] != 0,
                collider,
                collider_id,
                wp.transform_point(X_inv, start),
                wp.transform_point(X_inv, p),
                radius,
                0.0,
            )
            if corrected:
                p = wp.transform_point(X, p_local)
                moved = True
        if not moved:
            break
    return p


# ---------------------------------------------------------------------------------------------------------------------
# Swept wall push-back


@wp.kernel
def swept_wall_pushback(
    x_start: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    particle_mass: wp.array[float],
    particle_radius: wp.array[float],
    particle_environment: wp.array[int],
    projection_mask: wp.array[int],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_q_end: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com_end: wp.array[wp.vec3],
    body_mass: wp.array[float],
    dt: float,
    voxel_size: float,
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    velocity_gradients: wp.array[wp.mat33],
    body_wall_impulse: wp.array[wp.spatial_vector],
    particle_wall_impulse: wp.array[wp.vec3],
    wall_contact_count: wp.array[int],
    regime_counts: wp.array[int],
    split_body: wp.array[int],
    split_dv: wp.array[wp.vec3],
    contact_mass: wp.array[float],
    contact_arm: wp.array[float],
):
    """Sweep each particle's step against the colliders of its world, in two regimes (single momentum source).

    Sub-grid contacts, where the grid cannot resolve the boundary (a solid thinner than one cell behind the contact,
    a gap narrower than a particle diameter in front of it, deformable colliders, and segments tunnelling through a
    solid), keep the particle radius off the surface, take the inelastic Coulomb response and book the impulse once.
    Grid-resolved contacts (thick colliders with room for particles) are the native grid contact's: the push-back
    only removes a penetration of the standoff, position only, without velocity change or impulse. The standoff is
    the particle radius for density-projected particles (``projection_mask``, null when the IDP is off: the phase
    fractions model them as their rest-volume box, centre at least ``r_p`` from a wall) and zero otherwise (centre
    on the offset surface, the native convention of granular and solid continua). A swept crossing that does not
    leave the solid again is such a penetration, not a tunnel; it is removed back through its entry face (the
    nearest face of a deep penetration can lead elsewhere, e.g. into a narrow gap).
    Density-projected (liquid) particles take the sub-grid response at every contact: their phase-fraction model is
    the rest-volume box (centre ``r_p`` off any wall), and only the inelastic correction keeps that standoff free of
    the approach velocity the grid keeps imposing (a position-only standoff leaves a compressed wall layer and, under a
    floating or pushing body, removes its support: v1.1 GPU round 3, a floating box sank 3.6 cm and 20 particles passed
    a 1 mm piston annulus with liquid contacts at thick dynamic bodies made position-only). Each particle's velocity
    change is booked once, as the momentum it loses at its standoff; the grid-node exchange of the native contact is a
    separate momentum transfer (nothing is counted twice). Granular and solid continua keep the two regimes.
    ``regime_counts``: corrections as [tunnel, sub-grid proximity, grid-resolved penetration].

    Dynamic bodies (``body_mass > 0``): ``body_qd`` is the body velocity the grid solve converged to (the native
    contact already moved the collider nodes with it, so the particles' G2P velocities are relative to it, see
    :meth:`PhaseFractionIDP.reference_body_velocity`). The velocity change of a particle touching a single dynamic body
    is not booked here: it is stored (``split_body``, ``split_dv``) with the contact mass and arm of the body
    (``contact_mass``, ``contact_arm``) and booked by :func:`split_dynamic_wall_response`, scaled by the body's
    mass-splitting factor (positions keep the full standoff correction).
    """
    i = wp.tid()
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0 or particle_mass[i] == 0.0:
        return

    environment = int(_ALL_COLLIDER_WORLDS)
    if particle_environment:
        environment = particle_environment[i]

    x0 = x_start[i]
    x = positions[i]
    v = velocities[i]
    vel_grad = velocity_gradients[i]
    mass = particle_mass[i]
    radius = particle_radius[i]
    # Gaps narrower than a particle diameter (two ulps of guard) are sub-grid
    gap = 2.0 * radius * (1.0 + 2.0 * _FLOAT32_EPSILON)
    # Grid-resolved standoff: r_p for density-projected particles, the offset surface otherwise
    resolved_radius = float(0.0)
    if projection_mask:
        if projection_mask[i] != 0:
            resolved_radius = radius
    touched = bool(False)
    # Velocity change against a single dynamic body, booked after the sweep with the body's mass-splitting factor
    dyn_body = int(-1)
    dyn_dv = wp.vec3(0.0)

    begin, count, shared = _world_collider_range(environment, collider)
    # A particle in a concave corner needs one correction per face meeting there (see _CORNER_PASSES)
    for _sweep in range(_CORNER_PASSES):
        moved = bool(False)
        for k in range(count):
            collider_id = _world_collider_id(collider, shared, begin, k)
            mesh = collider.collider_mesh[collider_id]
            winding = collider.collider_winding_number[collider_id] != 0
            body = collider.collider_body_index[collider_id]
            vertex_begin = collider.collider_particle_offsets[collider_id]
            deformable = collider.collider_particle_offsets[collider_id + 1] > vertex_begin
            # Density-projected (liquid) particles take the sub-grid response at every contact (see docstring)
            projected_subgrid = resolved_radius > 0.0

            # Segment in the collider frame: body frames at t_n (start) and t_{n+1} (end) for rigid colliders; deformable
            # colliders: see the mesh-velocity frame below
            X_s = wp.transform_identity()
            X_e = wp.transform_identity()
            mesh_velocity = wp.vec3(0.0)
            if deformable:
                reach = wp.max(radius + wp.length(x - x0), collider.query_max_dist)
                reach += collider.collider_max_thickness[collider_id]
                found, _closest, _n, _sign, near_face, near_u, near_v = _closest_surface(mesh, x0, reach, winding)
                if found:
                    mesh_velocity = wp.mesh_eval_velocity(mesh, near_face, near_u, near_v)
            elif body >= 0:
                X_s = body_q[body]
                X_e = body_q_end[body]
            # Deformable colliders hold their mesh at t_n with vertex velocities: sweep in the frame translating with the
            # mesh velocity v_m at the closest surface point to x_n (start x_n, end x_{n+1} - v_m dt; corrected points
            # map back by + v_m dt). Rigid colliders have v_m = 0.
            shift = mesh_velocity * dt
            start = wp.transform_point(wp.transform_inverse(X_s), x0)

            # (a) tunnelling, then (b) proximity: each correction is answered and booked on its own normal
            for stage in range(2):
                end = wp.transform_point(wp.transform_inverse(X_e), x) - shift
                corrected = bool(False)
                p = end
                normal = wp.vec3(0.0)
                material = int(0)
                face = int(-1)
                bary_u = float(0.0)
                bary_v = float(0.0)
                subgrid = bool(True)
                if stage == 0:
                    corrected, p, normal, material, face, bary_u, bary_v = _sweep_tunnel(
                        mesh, collider, collider_id, start, end, radius
                    )
                    if corrected and not deformable and not projected_subgrid:
                        thickness = collider.material_thickness[material]
                        entry = p - (radius + thickness) * normal
                        if not _subgrid_contact(
                            mesh, collider_id, entry, normal, X_e, voxel_size, gap, environment, collider, body_q_end
                        ):
                            # A crossing that does not leave the solid again is a grid-resolved penetration: removed
                            # back through its entry face onto the offset surface, position only. Seen from the end,
                            # the last surface crossed is an exit face (outward normal along the motion) only when the
                            # segment passed through the solid (a ray, consistent with the entry test at the surface)
                            # (cast back along the segment direction, well defined even when the end lies on the
                            # entry face, as after a resolved correction in an earlier corner pass)
                            motion = wp.normalize(end - start)
                            back_length = wp.length(end - entry)
                            passed = bool(False)
                            if back_length > 0.0:
                                exit_ray = wp.mesh_query_ray(mesh, end, -motion, back_length)
                                if exit_ray.result:
                                    passed = wp.dot(wp.mesh_eval_face_normal(mesh, exit_ray.face), motion) > 0.0
                            if not passed:
                                p = entry + (resolved_radius + thickness) * normal
                                subgrid = False
                else:
                    corrected, p, normal, material, face, bary_u, bary_v, subgrid = _sweep_proximity_regime(
                        mesh,
                        winding,
                        collider,
                        collider_id,
                        start,
                        end,
                        radius,
                        resolved_radius,
                        collider.query_max_dist,
                        deformable or projected_subgrid,
                        X_e,
                        voxel_size,
                        gap,
                        environment,
                        body_q_end,
                    )
                if corrected and not subgrid:
                    # Grid-resolved: position only, the native contact carries the momentum exchange
                    touched = True
                    moved = True
                    x = wp.transform_point(X_e, p) + shift
                    wp.atomic_add(regime_counts, 2, 1)
                elif corrected:
                    wp.atomic_add(regime_counts, stage, 1)
                    touched = True
                    moved = True
                    x = wp.transform_point(X_e, p) + shift
                    normal = wp.transform_vector(X_e, normal)
                    wall_velocity = wp.vec3(0.0)
                    arm_origin = wp.vec3(0.0)
                    if deformable:
                        wall_velocity = wp.mesh_eval_velocity(mesh, face, bary_u, bary_v)
                    elif body >= 0:
                        arm_origin = body_com_end[body]
                        qd = body_qd[body]
                        wall_velocity = wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), x - arm_origin)
                    relative = v - wall_velocity
                    dv = solve_coulomb_isotropic(collider.material_friction[material], normal, relative) - relative
                    if wp.length_sq(dv) > 0.0:
                        v += dv
                        vel_grad = 0.5 * (vel_grad - wp.transpose(vel_grad))
                        impulse = -mass * dv  # on the wall
                        if deformable:
                            if particle_wall_impulse:
                                indices = wp.mesh_get(mesh).indices
                                for corner in range(3):
                                    weight = wp.where(
                                        corner == 0, bary_u, wp.where(corner == 1, bary_v, 1.0 - bary_u - bary_v)
                                    )
                                    vertex = indices[face * 3 + corner]
                                    particle = collider.collider_particle_ids[vertex_begin + vertex]
                                    wp.atomic_add(particle_wall_impulse, particle, weight * impulse)
                        elif body >= 0:
                            deferred = bool(False)
                            if split_body and body_mass:
                                if body_mass[body] > 0.0:
                                    if dyn_body == -1:
                                        dyn_body = body
                                    if dyn_body == body:
                                        dyn_dv += dv
                                        deferred = True
                                    elif dyn_body >= 0:
                                        # A second dynamic body: this particle's exchanges are booked unsplit
                                        held = -mass * dyn_dv
                                        if body_wall_impulse:
                                            wp.atomic_add(
                                                body_wall_impulse,
                                                dyn_body,
                                                wp.spatial_vector(held, wp.cross(x - body_com_end[dyn_body], held)),
                                            )
                                        dyn_dv = wp.vec3(0.0)
                                        dyn_body = -2
                            if body_wall_impulse and not deferred:
                                wp.atomic_add(
                                    body_wall_impulse,
                                    body,
                                    wp.spatial_vector(impulse, wp.cross(x - arm_origin, impulse)),
                                )
        if not moved:
            break

    if touched:
        positions[i] = x
        velocities[i] = v
        velocity_gradients[i] = vel_grad
        wp.atomic_add(wall_contact_count, 0, 1)
        if split_body and dyn_body >= 0:
            if wp.length_sq(dyn_dv) > 0.0:
                split_body[i] = dyn_body
                split_dv[i] = dyn_dv
                arm = wp.cross(x - body_com_end[dyn_body], wp.normalize(dyn_dv))
                wp.atomic_add(contact_mass, dyn_body, mass)
                wp.atomic_add(contact_arm, dyn_body, mass * wp.dot(arm, arm))


@wp.kernel
def split_dynamic_wall_response(
    split_body: wp.array[int],
    split_dv: wp.array[wp.vec3],
    particle_mass: wp.array[float],
    positions: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_com_end: wp.array[wp.vec3],
    contact_mass: wp.array[float],
    contact_arm: wp.array[float],
    velocities: wp.array[wp.vec3],
    body_wall_impulse: wp.array[wp.spatial_vector],
):
    """Book the push-back exchanges with dynamic bodies, scaled by the body's Jacobi mass-splitting factor.

    The push-back impulses act on the body after the MPM step (explicitly). A body error ``delta`` in the reference
    velocity shows up as an approach ``delta`` of every contact particle; the inelastic response sends back
    ``sum_p m_p (1/m_b + (r_p x d_p)^T I^-1 (r_p x d_p)) delta <= G delta`` with the bound
    ``G = M_c / m_b + A_c lambda_max(I^-1)`` (``M_c = sum_p m_p`` the contact mass, ``A_c = sum_p m_p |r_p x d_p|^2``
    its arm, ``d_p`` the direction of the particle's velocity change). Each exchange is scaled by ``s = 1 / (1 + G)``,
    so the loop gain ``s G = G / (1 + G)`` stays below one for any contact mass (the two-body inelastic law of the
    body against the contact layer, mass split over its particles). Particle and body take ``+-m_p s dv``
    (momentum conserving); positions keep the full standoff correction of the sweep.
    """
    i = wp.tid()
    b = split_body[i]
    if b < 0:
        return
    _q, eig = wp.eig3(body_inv_inertia[b])
    lam = wp.max(eig[0], wp.max(eig[1], eig[2]))
    gain = contact_mass[b] / body_mass[b] + contact_arm[b] * wp.max(lam, 0.0)
    s = 1.0 / (1.0 + gain)
    dv = split_dv[i]
    velocities[i] = velocities[i] + (s - 1.0) * dv
    impulse = -particle_mass[i] * s * dv
    if body_wall_impulse:
        wp.atomic_add(body_wall_impulse, b, wp.spatial_vector(impulse, wp.cross(positions[i] - body_com_end[b], impulse)))


@wp.kernel
def converged_body_velocity(
    body_qd: wp.array[wp.spatial_vector],
    rigid_dq: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_qd_ref: wp.array[wp.spatial_vector],
):
    """Body velocity the grid solve converged to: ``qd + dq`` with ``dq = -IJtm lambda`` (blocks ``2b`` angular,
    ``2b + 1`` linear, as :func:`rasterized_collisions.fill_collider_coupling_matrices`)."""
    b = wp.tid()
    qd = wp.spatial_vector()
    if body_qd:
        qd = body_qd[b]
    v = wp.spatial_top(qd)
    w = wp.spatial_bottom(qd)
    if 2 * b + 1 < rigid_dq.shape[0] and body_mass[b] > 0.0:
        w += rigid_dq[2 * b]
        v += rigid_dq[2 * b + 1]
    body_qd_ref[b] = wp.spatial_vector(v, w)


# ---------------------------------------------------------------------------------------------------------------------
# Face openness and cell classification


@wp.func
def _axis_offset(axis: int, step: int):
    return wp.vec3i(wp.where(axis == 0, step, 0), wp.where(axis == 1, step, 0), wp.where(axis == 2, step, 0))


@wp.func
def _axis_unit(axis: int):
    return wp.vec3(wp.where(axis == 0, 1.0, 0.0), wp.where(axis == 1, 1.0, 0.0), wp.where(axis == 2, 1.0, 0.0))


@wp.func
def _half_box_bits(axis: int, along: int, tangent_0: int, tangent_1: int):
    """Half-box coordinates (0 lower, 1 upper half per axis): ``along`` on ``axis``, then the next two axes."""
    t0 = (axis + 1) % 3
    return wp.vec3i(
        wp.where(axis == 0, along, wp.where(t0 == 0, tangent_0, tangent_1)),
        wp.where(axis == 1, along, wp.where(t0 == 1, tangent_0, tangent_1)),
        wp.where(axis == 2, along, wp.where(t0 == 2, tangent_0, tangent_1)),
    )


@wp.func
def _half_box_index(bits: wp.vec3i):
    """Bit of the half box in the free-box masks (``density_measurement.half_box_lower`` ordering)."""
    return bits[0] * 4 + bits[1] * 2 + bits[2]


@wp.func
def _half_box_offset(bits: wp.vec3i):
    """Half-box centre relative to its cell centre, in cells (+-1/4)."""
    return 0.5 * (wp.vec3(float(bits[0]), float(bits[1]), float(bits[2])) - wp.vec3(0.5))


@wp.func
def _free_half_boxes(
    center: wp.vec3,
    environment: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    h: float,
):
    """Free half-cell boxes of the cell at ``center`` (bits of :func:`density_measurement.free_box_mask`) and the
    collider distance at the centre.

    The half-box centres lie ``sqrt(3)/4 h`` from the cell centre, so a centre distance beyond that decides all eight
    (the distance is 1-Lipschitz) and the eight half-box queries are only made next to a surface.
    """
    sdf, _n, _v, _c, _m = collision_sdf(center, environment, collider, body_q, body_qd, body_q_prev, 1.0)
    mask = wp.uint32(0)
    if sdf > _HALF_BOX_REACH * h:
        mask = wp.uint32(255)
    elif sdf >= -_HALF_BOX_REACH * h:
        for k in range(8):
            q = wp.vec3(float(k // 4) - 0.5, float((k // 2) % 2) - 0.5, float(k % 2) - 0.5)
            phi, _normal, _velocity, _collider, _material = collision_sdf(
                center + 0.5 * h * q, environment, collider, body_q, body_qd, body_q_prev, 1.0
            )
            if phi >= 0.0:
                mask |= wp.uint32(1) << wp.uint32(k)
    return mask, sdf


_STENCIL_REACH = wp.constant(1.5 * math.sqrt(3.0))
"""Farthest point of a cell's quadratic B-spline support from the cell centre (1.5 cells per axis), in cells. The fluid
reference point of a cell and every particle depositing into it lie in that support, at most twice this apart."""


@wp.func
def _surface_distance(
    x: wp.vec3, environment: int, collider: Collider, body_q: wp.array[wp.transform], max_dist: float
):
    """Unsigned distance from ``x`` to the nearest collider surface of the world (mesh surface, no thickness), or
    ``max_dist`` when none is closer."""
    distance = max_dist
    begin, count, shared = _world_collider_range(environment, collider)
    for k in range(count):
        collider_id = _world_collider_id(collider, shared, begin, k)
        body = collider.collider_body_index[collider_id]
        X = wp.transform_identity()
        if body >= 0:
            X = body_q[body]
        mesh = collider.collider_mesh[collider_id]
        local = wp.transform_point(wp.transform_inverse(X), x)
        query = wp.mesh_query_point_no_sign(mesh, local, distance)
        if query.result:
            distance = wp.min(distance, wp.length(local - wp.mesh_eval_position(mesh, query.face, query.u, query.v)))
    return distance


@wp.func
def _fluid_reference(cell: int, center: wp.vec3, alpha_raw: wp.array[float], moment: wp.array[wp.vec3]):
    """Fluid reference point of a cell: the volume-weighted mean position of the fluid depositing into it (both sides
    of any wall), the cell centre without fluid. Phase fractions and faces of the cell count only what this point
    sees without crossing a collider surface (same side)."""
    if cell >= 0:
        a = alpha_raw[cell]
        if a > 0.0:
            return center + moment[cell] / a
    return center


def make_fluid_deposit_kernels(grid):
    """Same-side fluid fractions, two passes over the particles.

    ``fluid_deposit``: B-spline volume fraction and volume-weighted offset of every cell, from both sides of any wall
    (the reference point of :func:`_fluid_reference`). ``same_side_deposit``: ``alpha_f``, the deposits of the
    particles that see the reference point of the cell without crossing a collider surface. A thin wall inside the
    stencil then splits the cell: the fluid beyond it is measured by the cells on its own side, as the capacity
    (:func:`make_capacity_kernel`) counts only the free half boxes seen from the same point, so a packed fluid still
    reads ``alpha_f == capacity``. Away from surfaces (no surface within twice the stencil reach) both passes agree.
    """
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=grid.name)
    def fluid_deposit(
        geo: grid.CellArg,
        positions: wp.array[wp.vec3],
        volumes: wp.array[float],
        flags: wp.array[int],
        environments: wp.array[int],
        h: float,
        alpha_raw: wp.array[wp.int64],
        moment: wp.array2d[wp.int64],
    ):
        p = wp.tid()
        if (flags[p] & newton.ParticleFlags.ACTIVE) == 0 or volumes[p] == 0.0:
            return
        environment = int(0)
        if environments:
            environment = environments[p]
        x = positions[p]
        local_cell, containing_center, found = containing_cell(geo, x, environment, h)
        if not found:
            return
        for k in range(27):
            offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
            relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
            q = (x - containing_center) / h - relative
            weight = quadratic_bspline(q[0]) * quadratic_bspline(q[1]) * quadratic_bspline(q[2])
            if weight > 0.0:
                cell = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
                if cell >= 0 and cell < alpha_raw.shape[0]:
                    a = weight * volumes[p] / (h * h * h)
                    m = a * (x - containing_center - h * relative)
                    # Fixed-point sums: the deposit does not depend on the particle order (deterministic)
                    wp.atomic_add(alpha_raw, cell, _fixed(a))
                    wp.atomic_add(moment, cell, 0, _fixed(m[0]))
                    wp.atomic_add(moment, cell, 1, _fixed(m[1]))
                    wp.atomic_add(moment, cell, 2, _fixed(m[2]))

    @cache.dynamic_kernel(suffix=grid.name)
    def same_side_deposit(
        geo: grid.CellArg,
        positions: wp.array[wp.vec3],
        volumes: wp.array[float],
        flags: wp.array[int],
        environments: wp.array[int],
        collider: Collider,
        body_q: wp.array[wp.transform],
        h: float,
        alpha_raw: wp.array[float],
        moment: wp.array[wp.vec3],
        alpha_fluid: wp.array[wp.int64],
    ):
        p = wp.tid()
        if (flags[p] & newton.ParticleFlags.ACTIVE) == 0 or volumes[p] == 0.0:
            return
        environment = int(0)
        collider_environment = int(_ALL_COLLIDER_WORLDS)
        if environments:
            environment = environments[p]
            collider_environment = environment
        x = positions[p]
        local_cell, containing_center, found = containing_cell(geo, x, environment, h)
        if not found:
            return
        # Distance to the nearest surface (up to the farthest reference point): a segment shorter than it crosses none
        surface_distance = _surface_distance(x, collider_environment, collider, body_q, 2.0 * _STENCIL_REACH * h)
        for k in range(27):
            offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
            relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
            q = (x - containing_center) / h - relative
            weight = quadratic_bspline(q[0]) * quadratic_bspline(q[1]) * quadratic_bspline(q[2])
            if weight > 0.0:
                cell = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
                if cell >= 0 and cell < alpha_fluid.shape[0]:
                    same_side = bool(True)
                    reference = _fluid_reference(cell, containing_center + h * relative, alpha_raw, moment)
                    if wp.length(reference - x) > surface_distance:
                        same_side = not _segment_blocked(x, reference, collider_environment, collider, body_q)
                    if same_side:
                        wp.atomic_add(alpha_fluid, cell, _fixed(weight * volumes[p] / (h * h * h)))

    return fluid_deposit, same_side_deposit


@wp.func
def _same_side_certified(
    mask: wp.uint32, box_center: wp.vec3, box_sdf: float, reference: wp.vec3, query: float, h: float
):
    """Whether every free half box of the cell at ``box_center`` is seen from ``reference`` without a ray test.

    ``box_sdf`` (collider distance at ``box_center``, a lower bound of the surface distance up to the collider query
    distance ``query``) certifies the segments when no surface can reach them: every half-box centre is then farther
    from a surface than from the reference point.
    """
    if mask == wp.uint32(0):
        return True
    # The collider distance saturates at the query distance (no surface found): only that much is certified
    bound = wp.min(box_sdf, query)
    return bound - _HALF_BOX_REACH * h > wp.length(reference - box_center) + _HALF_BOX_REACH * h


@wp.func
def _same_side_mask(
    mask: wp.uint32,
    box_center: wp.vec3,
    box_sdf: float,
    reference: wp.vec3,
    environment: int,
    collider: Collider,
    body_q: wp.array[wp.transform],
    h: float,
):
    """Free half boxes of the cell at ``box_center`` seen from ``reference`` without crossing a collider surface (ray
    tests only where :func:`_same_side_certified` cannot certify them)."""
    if _same_side_certified(mask, box_center, box_sdf, reference, collider.query_max_dist, h):
        return mask
    seen = wp.uint32(0)
    for b in range(8):
        if (mask >> wp.uint32(b)) & wp.uint32(1) != wp.uint32(0):
            bits = wp.vec3i(b // 4, (b // 2) % 2, b % 2)
            if not _segment_blocked(reference, box_center + h * _half_box_offset(bits), environment, collider, body_q):
                seen |= wp.uint32(1) << wp.uint32(b)
    return seen


def make_fluid_neighborhood_kernel(grid):
    """Cells holding fluid or next to one (27-neighbourhood): the cells whose free-box masks are read.

    Dense grids: one pass of a separable dilation along ``axis`` (three passes, the first with a null ``source`` reading
    ``alpha_fluid`` and writing the world of every cell). Sparse grids: the 27 neighbours in the first pass.
    """
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=grid.name)
    def fluid_neighborhood(
        geo: grid.CellArg,
        alpha_fluid: wp.array[float],
        source: wp.array[int],
        axis: int,
        separate_worlds: bool,
        h: float,
        cell_world: wp.array[int],
        dest: wp.array[int],
    ):
        cell = wp.tid()
        dest[cell] = 0
        if wp.static(isinstance(grid, fem.Nanogrid)):
            if cell >= wp.volume_voxel_count(geo.cell_grid):
                if not source:
                    cell_world[cell] = -1
                return
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        environment = grid.cell_environment_index(geo, sample)
        if not source:
            cell_world[cell] = wp.where(separate_worlds, environment, 0)
            if alpha_fluid[cell] > 0.0:
                dest[cell] = 1
                return
        elif source[cell] != 0:
            dest[cell] = 1
            return
        center = grid.cell_position(geo, sample)
        local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
        if wp.static(isinstance(grid, fem.Nanogrid)):
            # Sparse grids have holes a separable dilation cannot cross: one pass over the 27 neighbours (cheap,
            # every allocated cell holds particles)
            for k in range(27):
                offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
                neighbor = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
                if neighbor >= 0 and neighbor < dest.shape[0]:
                    if alpha_fluid[neighbor] > 0.0:
                        dest[cell] = 1
                        return
            return
        for side in range(2):
            neighbor = neighbor_cell(
                geo, local_cell, containing_center, _axis_offset(axis, 2 * side - 1), environment, h
            )
            if neighbor >= 0 and neighbor < dest.shape[0]:
                if not source:
                    if alpha_fluid[neighbor] > 0.0:
                        dest[cell] = 1
                elif source[neighbor] != 0:
                    dest[cell] = 1

    return fluid_neighborhood


def make_near_free_box_mask_kernel(grid):
    """Free half-box masks and centre collider distances of the fluid neighbourhood (zero elsewhere)."""

    @cache.dynamic_kernel(suffix=grid.name)
    def near_free_box_masks(
        geo: grid.CellArg,
        near: wp.array[int],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        separate_worlds: bool,
        h: float,
        masks: wp.array[wp.uint32],
        center_sdf: wp.array[float],
    ):
        cell = wp.tid()
        masks[cell] = wp.uint32(0)
        center_sdf[cell] = _INFINITY
        if near[cell] == 0:
            return
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        center = grid.cell_position(geo, sample)
        environment = grid.cell_environment_index(geo, sample)
        mask, sdf = _free_half_boxes(
            center,
            wp.where(separate_worlds, environment, _ALL_COLLIDER_WORLDS),
            collider,
            body_q,
            body_qd,
            body_q_prev,
            h,
        )
        masks[cell] = mask
        center_sdf[cell] = sdf

    return near_free_box_masks


def make_capacity_kernel(grid):
    """``capacity = 1 - alpha_s`` of the cells holding fluid: midpoint quadrature of the cell B-spline over the free
    half boxes of the 27 neighbours (:func:`density_measurement.free_kernel_midpoint_mass`), one thread per
    (cell, neighbour). ``capacity`` must be zero.

    Two launches (``stage`` 0, 1). Stage 0 adds the neighbours whose free masks are precomputed (allocated) and whose
    same-side view needs no ray (:func:`_same_side_certified`). Stage 1 adds the rest (masks of unallocated neighbours
    recomputed, same-side rays) only for cells still below their fluid fraction: a cell whose partial capacity already
    reaches ``alpha_f`` has ``r = max(0, alpha_f - capacity) = 0`` whatever the remaining (non-negative) terms add, and
    a cell that ends below ``alpha_f`` skipped no term, so ``r`` is exact in every cell (the capacity itself is then a
    lower bound where ``r = 0``). Both stages add to the fixed-point sum ``capacity_fixed`` (order-independent); the
    stage-1 skip reads the float capacity of stage 0, which only skips cells whose ``r`` is already zero.
    """
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=grid.name)
    def capacity_kernel(
        geo: grid.CellArg,
        alpha_fluid: wp.array[float],
        alpha_raw: wp.array[float],
        moment: wp.array[wp.vec3],
        masks: wp.array[wp.uint32],
        center_sdf: wp.array[float],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        separate_worlds: bool,
        h: float,
        stage: int,
        capacity: wp.array[float],
        capacity_fixed: wp.array[wp.int64],
    ):
        cell, k = wp.tid()
        fluid = alpha_fluid[cell]
        if fluid <= 0.0:
            return
        if stage != 0 and capacity[cell] >= fluid:
            return
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        center = grid.cell_position(geo, sample)
        environment = grid.cell_environment_index(geo, sample)
        local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
        offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
        relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
        neighbor = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
        collider_environment = wp.where(separate_worlds, environment, _ALL_COLLIDER_WORLDS)
        # Same side: only the free half boxes the cell's fluid reaches without crossing a (thin) wall
        reference = _fluid_reference(cell, center, alpha_raw, moment)
        mask = wp.uint32(0)
        neighbor_sdf = float(0.0)
        deferred = bool(True)
        if neighbor >= 0:
            mask = masks[neighbor]
            neighbor_sdf = center_sdf[neighbor]
            deferred = not _same_side_certified(
                mask, center + h * relative, neighbor_sdf, reference, collider.query_max_dist, h
            )
        if deferred != (stage != 0):
            return
        if neighbor < 0:
            # Cells outside the grid hold no particles, but their free space still counts
            mask, neighbor_sdf = _free_half_boxes(
                center + h * relative,
                collider_environment,
                collider,
                body_q,
                body_qd,
                body_q_prev,
                h,
            )
        if deferred:
            mask = _same_side_mask(
                mask, center + h * relative, neighbor_sdf, reference, collider_environment, collider, body_q, h
            )
        if mask != wp.uint32(0):
            wp.atomic_add(capacity_fixed, cell, _fixed(free_kernel_midpoint_mass(-relative, mask)))

    return capacity_kernel


def make_face_openness_kernel(grid):
    """Face openness ``beta`` (face ``2a`` is ``+e_a``, ``2a+1`` is ``-e_a``), face neighbours and cut flags, one thread
    per (cell, face). Faces are evaluated only next to fluid: the operator and the displacements read no other face."""
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=grid.name)
    def face_openness(
        geo: grid.CellArg,
        near: wp.array[int],
        alpha_fluid: wp.array[float],
        alpha_raw: wp.array[float],
        moment: wp.array[wp.vec3],
        masks: wp.array[wp.uint32],
        center_sdf: wp.array[float],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        separate_worlds: bool,
        h: float,
        face_beta: wp.array2d[float],
        face_neighbor: wp.array2d[int],
        face_cut: wp.array2d[int],
    ):
        cell, f = wp.tid()
        face_beta[cell, f] = 0.0
        face_neighbor[cell, f] = -1
        face_cut[cell, f] = 0
        # A face next to fluid has a cell holding fluid on one side, so both its cells are in the neighbourhood
        if near[cell] == 0:
            return
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        center = grid.cell_position(geo, sample)
        environment = grid.cell_environment_index(geo, sample)
        collider_environment = wp.where(separate_worlds, environment, _ALL_COLLIDER_WORLDS)
        local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
        axis = f // 2
        positive = (f % 2) == 0
        offset = _axis_offset(axis, wp.where(positive, 1, -1))
        neighbor = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
        face_neighbor[cell, f] = neighbor
        # Minus faces between allocated cells belong to the neighbour's plus face (copied by symmetric_faces)
        if not positive and neighbor >= 0:
            return
        neighbor_fluid = bool(False)
        if neighbor >= 0:
            neighbor_fluid = alpha_fluid[neighbor] > 0.0
        if alpha_fluid[cell] <= 0.0 and not neighbor_fluid:
            return
        mask = masks[cell]
        neighbor_center = center + h * wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
        # Same side: each half box of a sub-face must be seen from the fluid reference point of its cell
        reference = _fluid_reference(cell, center, alpha_raw, moment)
        neighbor_reference = _fluid_reference(neighbor, neighbor_center, alpha_raw, moment)
        # No surface within the farthest segment point (sub-face segments stay within the half diagonal, reference
        # segments within the reference distances): no segment of this face can cross one
        reach = wp.max(
            _HALF_CELL_DIAGONAL * h, wp.max(wp.length(reference - center), wp.length(neighbor_reference - center))
        )
        far = wp.min(center_sdf[cell], collider.query_max_dist) > reach  # distances saturate at the query distance
        neighbor_mask = wp.uint32(0)
        if neighbor >= 0:
            neighbor_mask = masks[neighbor]
        else:
            neighbor_mask, _sdf = _free_half_boxes(
                neighbor_center, collider_environment, collider, body_q, body_qd, body_q_prev, h
            )
        open_count = int(0)
        cut = int(0)
        for j in range(4):
            own_bits = _half_box_bits(axis, wp.where(positive, 1, 0), j // 2, j % 2)
            other_bits = _half_box_bits(axis, wp.where(positive, 0, 1), j // 2, j % 2)
            own_free = (mask >> wp.uint32(_half_box_index(own_bits))) & wp.uint32(1)
            other_free = (neighbor_mask >> wp.uint32(_half_box_index(other_bits))) & wp.uint32(1)
            if own_free != wp.uint32(0) and other_free != wp.uint32(0):
                if far:
                    open_count += 1
                else:
                    own_point = center + h * _half_box_offset(own_bits)
                    other_point = neighbor_center + h * _half_box_offset(other_bits)
                    # Rays always run along +e_a, from the lower to the upper cell
                    lower = wp.where(positive, own_point, other_point)
                    upper = wp.where(positive, other_point, own_point)
                    blocked = _segment_blocked(lower, upper, collider_environment, collider, body_q)
                    if not blocked:
                        blocked = _segment_blocked(reference, own_point, collider_environment, collider, body_q)
                    if not blocked:
                        blocked = _segment_blocked(
                            neighbor_reference, other_point, collider_environment, collider, body_q
                        )
                    if blocked:
                        cut = 1
                    else:
                        open_count += 1
        face_beta[cell, f] = float(open_count) * _SUBFACE_FRACTION
        face_cut[cell, f] = cut

    return face_openness


@wp.kernel
def symmetric_faces(
    face_neighbor: wp.array2d[int],
    face_cut: wp.array2d[int],
    face_beta: wp.array2d[float],
    cell_cut: wp.array[int],
):
    """Copy the plus face of each allocated minus neighbour, so both cells read one value per face."""
    cell = wp.tid()
    cut = int(0)
    for f in range(6):
        if face_cut[cell, f] != 0:
            cut = 1
    for axis in range(3):
        neighbor = face_neighbor[cell, 2 * axis + 1]
        if neighbor >= 0:
            face_beta[cell, 2 * axis + 1] = face_beta[neighbor, 2 * axis]
            if face_cut[neighbor, 2 * axis] != 0:
                cut = 1
    cell_cut[cell] = cut


@wp.kernel
def classify_cells(
    alpha_fluid: wp.array[float],
    cell_world: wp.array[int],
    face_beta: wp.array2d[float],
    unknown: wp.array[int],
):
    """Unknown cells hold fluid and have at least one open face."""
    cell = wp.tid()
    is_unknown = int(0)
    if cell_world[cell] >= 0 and alpha_fluid[cell] > 0.0:
        for f in range(6):
            if face_beta[cell, f] > 0.0:
                is_unknown = 1
    unknown[cell] = is_unknown


@wp.kernel
def cell_residuals(
    alpha_fluid: wp.array[float],
    capacity: wp.array[float],
    cell_world: wp.array[int],
    unknown: wp.array[int],
    face_beta: wp.array2d[float],
    face_neighbor: wp.array2d[int],
    residual: wp.array[float],
    diagonal: wp.array[float],
    world_dirichlet: wp.array[int],
    world_residual_sum: wp.array[float],
    world_unknown_count: wp.array[int],
    world_max_residual: wp.array[float],
    max_residual: wp.array[float],
    sum_residual: wp.array[float],
):
    """``r = max(0, alpha_f - capacity)`` and the operator diagonal of unknown cells; per-world reductions."""
    cell = wp.tid()
    residual[cell] = 0.0
    diagonal[cell] = 0.0
    if unknown[cell] == 0:
        return
    d = float(0.0)
    dirichlet = int(0)
    for f in range(6):
        beta = face_beta[cell, f]
        if beta > 0.0:
            d += beta
            neighbor = face_neighbor[cell, f]
            if neighbor < 0:
                dirichlet = 1
            elif unknown[neighbor] == 0:
                dirichlet = 1
    r = wp.max(alpha_fluid[cell] - capacity[cell], 0.0)
    residual[cell] = r
    diagonal[cell] = d
    world = cell_world[cell]
    if dirichlet != 0:
        wp.atomic_max(world_dirichlet, world, 1)
    wp.atomic_add(world_residual_sum, world, r)
    wp.atomic_add(world_unknown_count, world, 1)
    wp.atomic_max(world_max_residual, world, r)
    wp.atomic_max(max_residual, 0, r)
    wp.atomic_add(sum_residual, 0, r)


@wp.kernel
def world_residual_bound(
    alpha_fluid: wp.array[float],
    capacity: wp.array[float],
    cell_world: wp.array[int],
    world_bound_sq: wp.array[wp.int64],
):
    """Per world ``sum max(0, alpha_f - capacity)^2`` over the cells holding fluid: a bound of the CG's initial residual."""
    cell = wp.tid()
    world = cell_world[cell]
    if world < 0 or alpha_fluid[cell] <= 0.0:
        return
    r = wp.max(alpha_fluid[cell] - capacity[cell], 0.0)
    if r > 0.0:
        wp.atomic_add(world_bound_sq, world, _fixed(r * r))


@wp.kernel
def settle_resolved_worlds(
    alpha_fluid: wp.array[float],
    capacity: wp.array[float],
    cell_world: wp.array[int],
    world_bound_sq: wp.array[float],
    tolerance_sq: float,
    near: wp.array[int],
    max_residual: wp.array[float],
    sum_residual: wp.array[float],
):
    """Cells of worlds within the tolerance leave the fluid neighbourhood (see ``PhaseFractionIDP._phase_fractions``)."""
    cell = wp.tid()
    world = cell_world[cell]
    if world < 0 or world_bound_sq[world] > tolerance_sq:
        return
    near[cell] = 0
    if alpha_fluid[cell] > 0.0:
        r = wp.max(alpha_fluid[cell] - capacity[cell], 0.0)
        wp.atomic_max(max_residual, 0, r)
        wp.atomic_add(sum_residual, 0, r)


@wp.kernel
def component_init(unknown: wp.array[int], component: wp.array[int]):
    """Each unknown cell starts as its own component (label = its cell index); other cells belong to none."""
    cell = wp.tid()
    component[cell] = wp.where(unknown[cell] != 0, cell, -1)


@wp.kernel
def component_propagate(
    unknown: wp.array[int],
    face_beta: wp.array2d[float],
    face_neighbor: wp.array2d[int],
    component: wp.array[int],
    changed: wp.array[int],
):
    """One min-label sweep over the open faces between unknown cells, with pointer jumping.

    A label is always the index of a cell of the same component and only decreases, so concurrent sweeps stay
    valid; repeated until nothing changes, every unknown cell holds the smallest cell index of its connected
    component of the operator graph (faces are symmetric, see :func:`symmetric_faces`)."""
    cell = wp.tid()
    if unknown[cell] == 0:
        return
    label = component[cell]
    smallest = component[label]
    for f in range(6):
        if face_beta[cell, f] > 0.0:
            neighbor = face_neighbor[cell, f]
            if neighbor >= 0:
                if unknown[neighbor] != 0:
                    smallest = wp.min(smallest, component[neighbor])
    if smallest < label:
        component[cell] = smallest
        wp.atomic_min(component, label, smallest)
        changed[0] = 1


@wp.kernel
def component_residuals(
    unknown: wp.array[int],
    face_beta: wp.array2d[float],
    face_neighbor: wp.array2d[int],
    residual: wp.array[float],
    component: wp.array[int],
    component_dirichlet: wp.array[int],
    component_residual_sum: wp.array[wp.int64],
    component_unknown_count: wp.array[int],
):
    """Per connected component (at its root cell): Dirichlet contact, residual sum and unknown count."""
    cell = wp.tid()
    if unknown[cell] == 0:
        return
    root = component[cell]
    dirichlet = int(0)
    for f in range(6):
        if face_beta[cell, f] > 0.0:
            neighbor = face_neighbor[cell, f]
            if neighbor < 0:
                dirichlet = 1
            elif unknown[neighbor] == 0:
                dirichlet = 1
    if dirichlet != 0:
        wp.atomic_max(component_dirichlet, root, 1)
    wp.atomic_add(component_residual_sum, root, _fixed(residual[cell]))
    wp.atomic_add(component_unknown_count, root, 1)


@wp.func
def _slot(cell: int, slot_of_cell: wp.array[int]):
    if slot_of_cell:
        return slot_of_cell[cell]
    return cell


@wp.kernel
def assemble_projection_system(
    batch_offsets: wp.array[int],
    cell_of_slot: wp.array[int],
    cell_count: int,
    cell_world: wp.array[int],
    unknown: wp.array[int],
    residual: wp.array[float],
    diagonal: wp.array[float],
    component: wp.array[int],
    component_dirichlet: wp.array[int],
    component_residual_sum: wp.array[float],
    component_unknown_count: wp.array[int],
    rhs: wp.array[float],
    inverse_diagonal: wp.array[float],
    solution: wp.array[float],
):
    """Right-hand side, Jacobi preconditioner and zero initial guess, per solver slot; the slots past the last world
    (no unknown cell) are inactive.

    The operator is singular on every connected component of unknowns that touches no Dirichlet face (its kernel is
    the component's indicator), not only on whole worlds: such a component (an all-Neumann pocket, or a sliver of
    wall cells whose open faces only join each other) can only redistribute its volume, so its residuals are projected
    to zero mean over the component. Otherwise CG on the inconsistent block grows without bound and, through the
    shared world step lengths, corrupts the whole world's solution."""
    slot = wp.tid()
    rhs[slot] = 0.0
    inverse_diagonal[slot] = 1.0
    solution[slot] = 0.0
    if _batch_of(slot, batch_offsets) < 0:
        return
    cell = cell_of_slot[slot]
    if cell < 0 or cell >= cell_count:
        return
    if unknown[cell] == 0:
        return
    r = residual[cell]
    root = component[cell]
    if component_dirichlet[root] == 0:
        r -= component_residual_sum[root] / float(component_unknown_count[root])
    rhs[slot] = r
    inverse_diagonal[slot] = 1.0 / diagonal[cell]


@wp.kernel
def projection_matvec(
    x: wp.array[float],
    y: wp.array[float],
    alpha: float,
    beta: float,
    batch_offsets: wp.array[int],
    cell_of_slot: wp.array[int],
    slot_of_cell: wp.array[int],
    unknown: wp.array[int],
    face_beta: wp.array2d[float],
    face_neighbor: wp.array2d[int],
    z: wp.array[float],
):
    """``z = alpha A x + beta y`` on the active slots (unknown cells), ``(A x)_c = sum_f beta_f (x_c - x_nb)``."""
    slot = wp.tid()
    if _batch_of(slot, batch_offsets) < 0:
        return
    cell = cell_of_slot[slot]
    ax = float(0.0)
    for f in range(6):
        face = face_beta[cell, f]
        if face > 0.0:
            neighbor_value = float(0.0)
            neighbor = face_neighbor[cell, f]
            if neighbor >= 0:
                if unknown[neighbor] != 0:
                    neighbor_value = x[slot_of_cell[neighbor]]
            ax += face * (x[slot] - neighbor_value)
    z[slot] = alpha * ax + beta * y[slot]


@wp.kernel
def jacobi_matvec(
    x: wp.array[float],
    y: wp.array[float],
    alpha: float,
    beta: float,
    batch_offsets: wp.array[int],
    inverse_diagonal: wp.array[float],
    z: wp.array[float],
):
    i = wp.tid()
    if _batch_of(i, batch_offsets) < 0:
        return
    z[i] = alpha * inverse_diagonal[i] * x[i] + beta * y[i]


@wp.func
def _batch_of(slot: int, batch_offsets: wp.array[int]):
    """World of a solver slot, -1 for the inactive slots past the last world."""
    world_count = batch_offsets.shape[0] - 1
    if slot >= batch_offsets[world_count]:
        return -1
    return wp.lower_bound(batch_offsets, 0, world_count + 1, slot + 1) - 1


@wp.kernel
def world_dots(
    a: wp.array[float],
    b: wp.array[float],
    c: wp.array[float],
    d: wp.array[float],
    batch_offsets: wp.array[int],
    ab: wp.array[float],
    cd: wp.array[float],
):
    """Per-world dot products ``a.b`` and ``c.d``, one tile per world reading the current batch offsets."""
    world, lane = wp.tid()
    begin = batch_offsets[world]
    end = batch_offsets[world + 1]
    acc_ab = float(0.0)
    acc_cd = float(0.0)
    for i in range(begin + lane, end, wp.block_dim()):
        acc_ab += a[i] * b[i]
        acc_cd += c[i] * d[i]
    wp.tile_store(ab, wp.tile_sum(wp.tile(acc_ab)), offset=world)
    wp.tile_store(cd, wp.tile_sum(wp.tile(acc_cd)), offset=world)


@wp.kernel
def block_dots(
    a: wp.array[float],
    b: wp.array[float],
    c: wp.array[float],
    d: wp.array[float],
    batch_offsets: wp.array[int],
    partial_ab: wp.array[float],
    partial_cd: wp.array[float],
):
    """First level of the single-world dot products over the active slots: one partial sum per tile."""
    block, lane = wp.tid()
    i = block * wp.block_dim() + lane
    acc_ab = float(0.0)
    acc_cd = float(0.0)
    if i < batch_offsets[1]:
        acc_ab = a[i] * b[i]
        acc_cd = c[i] * d[i]
    wp.tile_store(partial_ab, wp.tile_sum(wp.tile(acc_ab)), offset=block)
    wp.tile_store(partial_cd, wp.tile_sum(wp.tile(acc_cd)), offset=block)


@wp.kernel
def sum_partials(
    partial_ab: wp.array[float],
    partial_cd: wp.array[float],
    ab: wp.array[float],
    cd: wp.array[float],
):
    """Second level of the single-world dot products."""
    _block, lane = wp.tid()
    acc_ab = float(0.0)
    acc_cd = float(0.0)
    for i in range(lane, partial_ab.shape[0], wp.block_dim()):
        acc_ab += partial_ab[i]
        acc_cd += partial_cd[i]
    wp.tile_store(ab, wp.tile_sum(wp.tile(acc_ab)), offset=0)
    wp.tile_store(cd, wp.tile_sum(wp.tile(acc_cd)), offset=0)


@wp.kernel
def cg_update_solution(
    batch_offsets: wp.array[int],
    rz: wp.array[float],
    p_ap: wp.array[float],
    rr: wp.array[float],
    atol_sq: float,
    p: wp.array[float],
    ap: wp.array[float],
    x: wp.array[float],
    r: wp.array[float],
):
    """CG step of each world whose residual is above its tolerance (``warp.optim.linear`` CG kernel 1)."""
    i = wp.tid()
    world = _batch_of(i, batch_offsets)
    if world < 0:
        return
    if rr[world] > atol_sq:
        alpha = rz[world] / p_ap[world]
        x[i] = x[i] + alpha * p[i]
        r[i] = r[i] - alpha * ap[i]


@wp.kernel
def cg_update_direction(
    batch_offsets: wp.array[int],
    rz_new: wp.array[float],
    rz: wp.array[float],
    rr: wp.array[float],
    atol_sq: float,
    z: wp.array[float],
    p: wp.array[float],
):
    """New search direction of each world still above its tolerance (``warp.optim.linear`` CG kernel 2)."""
    i = wp.tid()
    world = _batch_of(i, batch_offsets)
    if world < 0:
        return
    beta = float(0.0)
    if rr[world] > atol_sq:
        beta = rz_new[world] / rz[world]
    p[i] = z[i] + beta * p[i]


@wp.kernel
def cg_condition(
    rr: wp.array[float],
    atol_sq: float,
    max_iterations: int,
    iteration: wp.array[int],
    condition: wp.array[int],
):
    """Continue while a world is above its tolerance and the iteration cap is not reached.

    ``iteration`` counts the cycles run and the cycles that started with a world above its tolerance (the useful
    ones, also when an uncaptured solve runs every cycle).
    """
    if condition[0] != 0:
        iteration[1] = iteration[1] + 1
    iteration[0] = iteration[0] + 1
    active = int(0)
    for world in range(rr.shape[0]):
        if rr[world] > atol_sq:
            active = 1
    condition[0] = wp.where(active != 0 and iteration[0] < max_iterations, 1, 0)


@wp.kernel
def face_displacements(
    solution: wp.array[float],
    slot_of_cell: wp.array[int],
    unknown: wp.array[int],
    face_beta: wp.array2d[float],
    face_neighbor: wp.array2d[int],
    h: float,
    displacement: wp.array2d[float],
):
    """Face displacement along ``+e_a``: ``g = -beta h (phi_upper - phi_lower)``, ``phi = 0`` off the unknowns."""
    cell = wp.tid()
    phi = float(0.0)
    if unknown[cell] != 0:
        phi = solution[_slot(cell, slot_of_cell)]
    for f in range(6):
        neighbor_phi = float(0.0)
        neighbor = face_neighbor[cell, f]
        if neighbor >= 0:
            if unknown[neighbor] != 0:
                neighbor_phi = solution[_slot(neighbor, slot_of_cell)]
        gradient = wp.where(f % 2 == 0, neighbor_phi - phi, phi - neighbor_phi)
        displacement[cell, f] = -face_beta[cell, f] * h * gradient


def make_particle_displacement_kernel(grid):
    """Staggered trilinear interpolation of the face displacements and the 0.5 h clamp, into ``target``."""
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_func(suffix=grid.name)
    def face_value(
        geo: grid.CellArg,
        local_cell: wp.vec3i,
        center: wp.vec3,
        offset: wp.vec3i,
        axis: int,
        environment: int,
        h: float,
        displacement: wp.array2d[float],
    ):
        """Plus face of the cell at ``offset`` (or minus face of the cell above it); zero where no cell holds it."""
        cell = neighbor_cell(geo, local_cell, center, offset, environment, h)
        if cell >= 0 and cell < displacement.shape[0]:
            return displacement[cell, 2 * axis]
        upper = neighbor_cell(geo, local_cell, center, offset + _axis_offset(axis, 1), environment, h)
        if upper >= 0 and upper < displacement.shape[0]:
            return displacement[upper, 2 * axis + 1]
        return 0.0

    @cache.dynamic_kernel(suffix=grid.name)
    def particle_displacement(
        geo: grid.CellArg,
        particle_flags: wp.array[int],
        projection_mask: wp.array[int],
        environments: wp.array[int],
        positions: wp.array[wp.vec3],
        h: float,
        max_displacement: float,
        displacement: wp.array2d[float],
        target: wp.array[wp.vec3],
        moved: wp.array[int],
        clamped_count: wp.array[int],
    ):
        p = wp.tid()
        moved[p] = 0
        if (particle_flags[p] & newton.ParticleFlags.ACTIVE) == 0 or projection_mask[p] == 0:
            return
        environment = int(0)
        if environments:
            environment = environments[p]
        x = positions[p]
        local_cell, containing_center, found = containing_cell(geo, x, environment, h)
        if not found:
            return
        t = (x - containing_center) / h
        dx = wp.vec3(0.0)
        for axis in range(3):
            # Face lattice of axis a: the cell lattice shifted by h/2 along a
            ta = t - 0.5 * _axis_unit(axis)
            base = wp.vec3i(int(wp.floor(ta[0])), int(wp.floor(ta[1])), int(wp.floor(ta[2])))
            value = float(0.0)
            for k in range(8):
                corner = base + wp.vec3i(k // 4, (k // 2) % 2, k % 2)
                weight = float(1.0)
                for d in range(3):
                    weight *= wp.max(1.0 - wp.abs(ta[d] - float(corner[d])), 0.0)
                if weight > 0.0:
                    value += weight * face_value(
                        geo, local_cell, containing_center, corner, axis, environment, h, displacement
                    )
            dx += value * _axis_unit(axis)
        length = wp.length(dx)
        if length == 0.0:
            return
        if length > max_displacement:
            dx *= max_displacement / length
            wp.atomic_add(clamped_count, 0, 1)
        target[p] = x + dx
        moved[p] = 1

    return particle_displacement


@wp.kernel
def clip_displacements(
    target: wp.array[wp.vec3],
    moved: wp.array[int],
    particle_radius: wp.array[float],
    environments: wp.array[int],
    collider: Collider,
    body_q: wp.array[wp.transform],
    positions: wp.array[wp.vec3],
):
    """Position-only clip of the displaced particles against the colliders at the end of the step."""
    p = wp.tid()
    if moved[p] == 0:
        return
    collider_environment = int(_ALL_COLLIDER_WORLDS)
    if environments:
        collider_environment = environments[p]
    # Start points are valid (pushed back) positions: no deep-inside search, min_reach = 0
    positions[p] = _clip_segment(positions[p], target[p], particle_radius[p], collider_environment, collider, body_q)


@wp.kernel
def masked_volumes(
    volumes: wp.array[float],
    material_volumes: wp.array[float],
    projection_mask: wp.array[int],
    output: wp.array[float],
):
    p = wp.tid()
    output[p] = wp.where(projection_mask[p] != 0 and material_volumes[p] > 0.0, volumes[p], 0.0)


@wp.kernel
def merge_particle_masks(other: wp.array[int], mask: wp.array[int]):
    """``mask |= other``: particles excluded from the native volume recovery."""
    p = wp.tid()
    if other[p] != 0:
        mask[p] = 1


@wp.kernel
def world_sort_keys(
    cell_world: wp.array[int],
    unknown: wp.array[int],
    world_count: int,
    keys: wp.array[int],
    values: wp.array[int],
):
    """Sort key of each cell: its world for the unknown cells, past the last world (inactive slots) otherwise."""
    cell = wp.tid()
    world = cell_world[cell]
    keys[cell] = wp.where(world >= 0 and unknown[cell] != 0, world, world_count)
    values[cell] = cell


@wp.kernel
def compact_unknowns(
    unknown: wp.array[int],
    scan: wp.array[int],
    cell_count: int,
    slot_of_cell: wp.array[int],
    cell_of_slot: wp.array[int],
    batch_offsets: wp.array[int],
):
    """Single-world solver slots: the unknown cells in cell order (inclusive scan of ``unknown``)."""
    cell = wp.tid()
    slot = int(-1)
    if unknown[cell] != 0:
        slot = scan[cell] - 1
        cell_of_slot[slot] = cell
    slot_of_cell[cell] = slot
    if cell == cell_count - 1:
        batch_offsets[0] = 0
        batch_offsets[1] = scan[cell]


@wp.kernel
def world_slots(cell_of_slot: wp.array[int], slot_of_cell: wp.array[int]):
    slot = wp.tid()
    slot_of_cell[cell_of_slot[slot]] = slot


@wp.kernel
def world_batch_offsets(sorted_keys: wp.array[int], cell_count: int, batch_offsets: wp.array[int]):
    world = wp.tid()
    batch_offsets[world] = wp.lower_bound(sorted_keys, 0, cell_count, world)


# ---------------------------------------------------------------------------------------------------------------------
# Same-side G2P on thin-wall cuts


@fem.integrand
def same_side_transfer(
    s: fem.Sample,
    domain: fem.Domain,
    grid_vel: fem.Field,
    dt: float,
    max_vel: float,
    h: float,
    particle_flags: wp.array[wp.int32],
    particle_environment: wp.array[int],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    x_start: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    vel_grad: wp.array[wp.mat33],
    masked_count: wp.array[int],
):
    """Velocity and gradient from the same-side nodes when a free node lies behind a thin wall (grid-time frames)."""
    p = s.qp_index
    if ~particle_flags[p] & newton.ParticleFlags.ACTIVE:
        return
    environment = int(_ALL_COLLIDER_WORLDS)
    if particle_environment:
        environment = particle_environment[p]
    x = fem.position(domain, s)
    # No surface within a cell diagonal: no segment to a node of the containing cell crosses one
    if not _near_surface(x, environment, collider, body_q, _CELL_DIAGONAL * h):
        return

    weight_sum = float(0.0)
    weight_gradient_sum = wp.vec3(0.0)
    momentum = wp.vec3(0.0)
    momentum_gradient = wp.mat33(0.0)
    masked = bool(False)
    for k in range(fem.node_count(grid_vel, s)):
        node_position = fem.position(domain, fem.at_node(grid_vel, s, k))
        hidden = bool(False)
        if _segment_blocked(x, node_position, environment, collider, body_q):
            node_sdf, _nn, _nv, _nc, _nm = collision_sdf(
                node_position, environment, collider, body_q, body_qd, body_q_prev, 1.0
            )
            hidden = node_sdf >= 0.0
        if hidden:
            masked = True
        else:
            weight_sum += fem.node_inner_weight(grid_vel, s, k)
            weight_gradient_sum += fem.node_inner_weight_gradient(grid_vel, s, k)
            momentum += fem.inner(grid_vel, s, k)
            momentum_gradient += fem.grad(grid_vel, s, k)
    if not masked or weight_sum <= 0.0:
        return

    p_vel = momentum / weight_sum
    p_vel_grad = (momentum_gradient - wp.outer(p_vel, weight_gradient_sum)) / weight_sum
    vel_n_sq = wp.length_sq(p_vel)
    p_vel_cfl = wp.where(vel_n_sq > max_vel * max_vel, p_vel * max_vel / wp.sqrt(vel_n_sq), p_vel)
    pos[p] = x_start[p] + dt * p_vel_cfl
    vel[p] = p_vel_cfl
    vel_grad[p] = p_vel_grad
    wp.atomic_add(masked_count, 0, 1)


# ---------------------------------------------------------------------------------------------------------------------
# Host driver


def projection_budget(
    positions: np.ndarray,
    volumes: np.ndarray,
    worlds: np.ndarray | None,
    voxel_size: float,
) -> tuple[float, int]:
    """Default tolerance ``q = min(V_p) / h^3`` and iteration cap ``k = ceil((n / pi) ln(2 / q))``.

    ``volumes`` are zero off the IDP particles. ``n`` is the largest extent, in cells, of the bounding box of the IDP
    particles of one world, at least one cell. Returns ``(1, 1)`` without IDP particles.
    """
    selected = np.asarray(volumes) > 0.0
    if not np.any(selected):
        return 1.0, 1
    q = float(np.min(np.asarray(volumes)[selected])) / voxel_size**3
    positions = np.asarray(positions, dtype=np.float64)
    world_ids = np.zeros(positions.shape[0], dtype=int) if worlds is None else np.asarray(worlds)
    extent = 0.0
    for world in np.unique(world_ids[selected]):
        points = positions[selected & (world_ids == world)]
        extent = max(extent, float(np.max(np.max(points, axis=0) - np.min(points, axis=0))))
    cells = max(extent / voxel_size, 1.0)
    reduction = math.log(2.0 / q)
    k = max(1, math.ceil(cells / math.pi * reduction)) if reduction > 0.0 else 1
    return q, k


class PhaseFractionIDP:
    """Swept wall push-back, phase fractions and IDP of one :class:`SolverImplicitMPM` (see the module docstring).

    Buffers are allocated at construction and on grid (re)allocation, outside graph capture; every per-step call is
    graph capturable (no host synchronization).
    """

    def __init__(
        self,
        solver,
        *,
        pushback: bool,
        density_projection: bool,
        transfer_mask: bool,
        tolerance: float | None,
        max_iterations: int | None,
    ):
        self._solver = solver
        model = solver.model
        self.device = model.device
        self.pushback_enabled = bool(pushback)
        self.projection_enabled = bool(density_projection)
        self.transfer_mask_enabled = bool(transfer_mask)
        if tolerance is not None and not (math.isfinite(float(tolerance)) and float(tolerance) > 0.0):
            raise ValueError("idp_tolerance must be finite and positive")
        if max_iterations is not None and int(max_iterations) < 1:
            raise ValueError("idp_max_iterations must be at least 1")
        self._configured_tolerance = None if tolerance is None else float(tolerance)
        self._configured_max_iterations = None if max_iterations is None else int(max_iterations)

        particle_count = model.particle_count
        body_count = int(model.body_count)
        with wp.ScopedDevice(self.device):
            self.x_start = wp.empty(particle_count, dtype=wp.vec3)
            self.body_q_end = wp.empty(body_count, dtype=wp.transform) if body_count > 0 else None
            self.body_com_end = wp.empty(body_count, dtype=wp.vec3) if body_count > 0 else None
            self.body_wall_impulse = (
                wp.zeros(body_count, dtype=wp.spatial_vector) if self.pushback_enabled and body_count > 0 else None
            )
            self.particle_wall_impulse = None
            # Converged body velocity of the grid solve (push-back wall velocity and end frames)
            self.body_qd_ref = wp.zeros(body_count, dtype=wp.spatial_vector) if body_count > 0 else None
            self._rigid_dq = None
            self._qd_ref_valid = False
            # Mass-split exchanges with dynamic bodies (see split_dynamic_wall_response)
            split = self.pushback_enabled and body_count > 0
            self.split_body = wp.full(particle_count if split else 0, -1, dtype=int)
            self.split_dv = wp.zeros(particle_count if split else 0, dtype=wp.vec3)
            self.contact_mass = wp.zeros(body_count if split else 0, dtype=float)
            self.contact_arm = wp.zeros(body_count if split else 0, dtype=float)
            self.wall_contact_count = wp.zeros(1, dtype=int)
            # Push-back corrections of the last step: [tunnel, sub-grid proximity, grid-resolved penetration]
            self.pushback_regime_counts = wp.zeros(3, dtype=int)
            self.transfer_masked_count = wp.zeros(1, dtype=int)
            self.projection_mask = wp.ones(particle_count, dtype=int)
            self.projection_volumes = wp.zeros(particle_count, dtype=float)
            self.rest_volumes = None
            self.max_residual = wp.zeros(1, dtype=float)
            self.sum_residual = wp.zeros(1, dtype=float)
            self.clamped_count = wp.zeros(1, dtype=int)
            self.target = wp.zeros(particle_count if self.projection_enabled else 0, dtype=wp.vec3)
            self.moved = wp.zeros(particle_count if self.projection_enabled else 0, dtype=int)

        self.profile: dict | None = None
        """Set to a dict to accumulate synchronized per-stage wall times [ms] (eager steps only)."""

        self.tolerance = 1.0
        self.max_iterations = 1
        self._cell_capacity = 0
        self._cell_count = 0
        self._world_count = 1
        self._tile = 1
        self._layout = None
        self._volume_source = None
        self._cg_graph = None
        self._kernels = None
        self._configure_budget()
        if self.pushback_enabled:
            self._require_particle_impulse()
        grid = getattr(solver._scratchpad, "grid", None)
        if self.projection_enabled and grid is not None:
            # Persistent grids (fixed, rebuildable sparse) keep these buffers; the first step can then be captured
            self._require_grid_buffers(grid)

    # -- configuration ------------------------------------------------------------------------------------------------

    def set_projection_mask(self, mask: wp.array | None, rest_volumes: wp.array | None = None):
        """Select the IDP particles (1 = projected); ``None`` selects every MPM particle. Not graph capturable.

        ``rest_volumes`` (one float per model particle): the volume of liquid each particle carries at rest density,
        ``m_p / rho_0``. The phase fraction ``alpha_f`` must measure the liquid volume, whatever the seeding: the
        native cuboid volume ``8 r^3`` of :class:`ImplicitMPMModel` equals it only when the particles are seeded at
        spacing ``2 r`` with ``m_p = rho_0 (2 r)^3``. ``None`` keeps the native volume.
        """
        if rest_volumes is not None:
            if rest_volumes.shape[0] != self.projection_mask.shape[0]:
                raise ValueError("rest volumes must have one entry per model particle")
            self.rest_volumes = wp.array(rest_volumes.numpy().astype(np.float32), dtype=float, device=self.device)
        if mask is None:
            self.projection_mask.fill_(1)
        else:
            if mask.shape[0] != self.projection_mask.shape[0]:
                raise ValueError("density projection mask must have one entry per model particle")
            if mask.dtype != self.projection_mask.dtype:
                mask = wp.array(mask.numpy().astype(np.int32), dtype=int, device=self.device)
            wp.copy(self.projection_mask, mask)
        self._configure_budget()

    def _configure_budget(self):
        solver = self._solver
        mpm_model = solver._mpm_model
        volumes = self._volume_array().numpy() * (self.projection_mask.numpy() != 0)
        worlds = solver.model.particle_world.numpy() if solver._separate_worlds else None
        q, k = projection_budget(solver.model.particle_q.numpy(), volumes, worlds, mpm_model.voxel_size)
        self.tolerance = self._configured_tolerance if self._configured_tolerance is not None else q
        self.max_iterations = self._configured_max_iterations if self._configured_max_iterations is not None else k
        self._cg_graph = None  # the captured loop holds the budget
        if self.projection_enabled:
            self._update_projection_volumes()

    def _require_particle_impulse(self):
        collider = self._solver._mpm_model.collider
        ids = collider.collider_particle_ids
        if ids is not None and ids.shape[0] > 0 and self.particle_wall_impulse is None:
            self.particle_wall_impulse = wp.zeros(self._solver.model.particle_count, dtype=wp.vec3, device=self.device)

    # -- per step -------------------------------------------------------------------------------------------------

    def snapshot(self, state_in):
        """Positions at the start of the step (in-place stepping overwrites them during advection)."""
        wp.copy(self.x_start, state_in.particle_q)

    def reference_body_velocity(self, state_in, rigidity_operator, collider_impulse):
        """Body velocities the grid solve converged to, the reference of the push-back and of the end frames.

        The rheology solve moves the dynamic colliders implicitly (``dq = -IJtm lambda``, ``collider_velocity += J dq``,
        :func:`solve_rheology.apply_rigidity_operator`) but never writes the body velocity back, so the particles leave
        G2P moving relative to ``qd + dq``. Measured against the input velocity instead, every contact particle would
        show a spurious approach ``dq`` and send it back to the body as a push-back impulse. Rebuilt after the solve from
        the total collider impulse (the iterates update impulses and collider velocities through the same affine map),
        one sparse product and one small kernel, no host synchronization. Without a rigidity operator (no dynamic
        collider) the input velocity is the reference.
        """
        self._qd_ref_valid = False
        if self.body_qd_ref is None or rigidity_operator is None or state_in.body_qd is None:
            return
        _J, IJtm = rigidity_operator
        rows = int(IJtm.nrow)
        if self._rigid_dq is None or self._rigid_dq.shape[0] != rows:
            self._rigid_dq = wp.zeros(rows, dtype=wp.vec3, device=self.device)
        wps.bsr_mv(IJtm, x=collider_impulse, y=self._rigid_dq, alpha=-1.0, beta=0.0)
        wp.launch(
            converged_body_velocity,
            dim=self.body_qd_ref.shape[0],
            inputs=[state_in.body_qd, self._rigid_dq, self._solver._mpm_model.collider_body_mass],
            outputs=[self.body_qd_ref],
            device=self.device,
        )
        self._qd_ref_valid = True

    def _reference_qd(self, state_in):
        return self.body_qd_ref if self._qd_ref_valid else state_in.body_qd

    def begin_step(self, state_in, dt: float):
        """Body frames at ``t_{n+1}`` (reference velocities) and zeroed per-step accumulators."""
        collider = self._solver._mpm_model.collider
        if self.body_q_end is not None and state_in.body_q is not None:
            wp.launch(
                body_end_frames,
                dim=self.body_q_end.shape[0],
                inputs=[state_in.body_q, self._reference_qd(state_in), collider.body_com, dt],
                outputs=[self.body_q_end, self.body_com_end],
                device=self.device,
            )
        if self.pushback_enabled:
            # Deformable colliders may be set up after construction (host check; allocates once, before capture)
            self._require_particle_impulse()
            if self.body_wall_impulse is not None:
                self.body_wall_impulse.zero_()
            if self.particle_wall_impulse is not None:
                self.particle_wall_impulse.zero_()
            self.wall_contact_count.zero_()
            self.pushback_regime_counts.zero_()
            if self.split_body.shape[0] > 0:
                self.split_body.fill_(-1)
                self.contact_mass.zero_()
                self.contact_arm.zero_()
        if self.transfer_mask_enabled:
            self.transfer_masked_count.zero_()
        if self.projection_enabled:
            self.max_residual.zero_()
            self.sum_residual.zero_()
            self.clamped_count.zero_()

    def _end_frames(self, state_in):
        if self.body_q_end is not None and state_in.body_q is not None:
            return self.body_q_end
        return state_in.body_q

    def same_side_transfer(self, state_in, state_out, dt: float, pic):
        """Same-side G2P for particles with a free Q1 node behind a thin wall (grid-time frames ``body_q``)."""
        solver = self._solver
        if solver.gimp:
            return  # one quadrature point per particle only
        with self._stage("transfer_mask"):
            self._same_side_transfer(state_in, state_out, dt, pic)

    def _same_side_transfer(self, state_in, state_out, dt: float, pic):
        solver = self._solver
        fem.interpolate(
            same_side_transfer,
            at=pic,
            values={
                "dt": dt,
                "max_vel": solver.model.particle_max_velocity,
                "h": solver._mpm_model.voxel_size,
                "particle_flags": solver._mpm_model.particle_flags,
                "particle_environment": solver._particle_environment,
                "collider": solver._mpm_model.collider,
                "body_q": state_in.body_q,
                "body_qd": None,
                "body_q_prev": None,
                "x_start": self.x_start,
                "pos": state_out.particle_q,
                "vel": state_out.particle_qd,
                "vel_grad": state_out.mpm.particle_qd_grad,
                "masked_count": self.transfer_masked_count,
            },
            fields={"grid_vel": solver._scratchpad.velocity_field},
            temporary_store=solver.temporary_store,
        )

    def pushback(self, state_in, state_out, dt: float):
        """Swept wall push-back of every MPM particle against the colliders of its world."""
        with self._stage("pushback"):
            self._pushback(state_in, state_out, dt)

    def _pushback(self, state_in, state_out, dt: float):
        solver = self._solver
        mpm_model = solver._mpm_model
        split = (
            self.split_body.shape[0] > 0
            and mpm_model.collider_body_mass is not None
            and mpm_model.collider_body_inv_inertia is not None
            and self.body_com_end is not None
        )
        wp.launch(
            swept_wall_pushback,
            dim=state_out.particle_q.shape[0],
            inputs=[
                self.x_start,
                mpm_model.particle_flags,
                solver.model.particle_mass,
                mpm_model.particle_radius,
                solver._particle_environment,
                self.projection_mask if self.projection_enabled else None,
                mpm_model.collider,
                state_in.body_q,
                self._end_frames(state_in),
                self._reference_qd(state_in),
                self.body_com_end,
                mpm_model.collider_body_mass if split else None,
                dt,
                mpm_model.voxel_size,
            ],
            outputs=[
                state_out.particle_q,
                state_out.particle_qd,
                state_out.mpm.particle_qd_grad,
                self.body_wall_impulse,
                self.particle_wall_impulse,
                self.wall_contact_count,
                self.pushback_regime_counts,
                self.split_body if split else None,
                self.split_dv if split else None,
                self.contact_mass if split else None,
                self.contact_arm if split else None,
            ],
            device=self.device,
        )
        if split:
            wp.launch(
                split_dynamic_wall_response,
                dim=state_out.particle_q.shape[0],
                inputs=[
                    self.split_body,
                    self.split_dv,
                    solver.model.particle_mass,
                    state_out.particle_q,
                    mpm_model.collider_body_mass,
                    mpm_model.collider_body_inv_inertia,
                    self.body_com_end,
                    self.contact_mass,
                    self.contact_arm,
                ],
                outputs=[state_out.particle_qd, self.body_wall_impulse],
                device=self.device,
            )

    # -- density projection ---------------------------------------------------------------------------------------

    def _stage(self, name: str):
        """Per-stage timer of :attr:`profile` (synchronizes; a no-op when profiling is off or during capture)."""
        if self.profile is None or self.device.is_capturing:
            return contextlib.nullcontext()
        return _ProfileStage(self.profile, name, self.device)

    def _require_grid_buffers(self, grid):
        """Per-cell buffers (grow only), solver vectors and world layout; host allocations, outside graph capture."""
        cell_count = grid.cell_count()
        self._cell_count = cell_count
        solver = self._solver
        separate = solver._separate_worlds and solver._environment_count > 1
        world_count = solver._environment_count if separate else 1
        layout = world_count
        if cell_count <= self._cell_capacity and layout == self._layout:
            return
        capacity = max(cell_count, self._cell_capacity)
        tile = _DOT_TILE if self.device.is_cuda else 1
        with wp.ScopedDevice(self.device):
            if capacity > self._cell_capacity:
                self.masks = wp.zeros(capacity, dtype=wp.uint32)
                self.near_fluid = wp.zeros(capacity, dtype=int)
                self.near_scratch = wp.zeros(capacity, dtype=int)
                self.center_sdf = wp.zeros(capacity, dtype=float)
                self.alpha_fluid = wp.zeros(capacity, dtype=float)
                self.alpha_raw = wp.zeros(capacity, dtype=float)
                self.fluid_moment = wp.zeros(capacity, dtype=wp.vec3)
                self.capacity = wp.zeros(capacity, dtype=float)
                # Fixed-point accumulators of the cell sums above (deterministic atomics; see _FIXED_SCALE)
                self.alpha_fluid_fixed = wp.zeros(capacity, dtype=wp.int64)
                self.alpha_raw_fixed = wp.zeros(capacity, dtype=wp.int64)
                self.fluid_moment_fixed = wp.zeros((capacity, 3), dtype=wp.int64)
                self.capacity_fixed = wp.zeros(capacity, dtype=wp.int64)
                self.residual = wp.zeros(capacity, dtype=float)
                self.diagonal = wp.zeros(capacity, dtype=float)
                self.unknown = wp.zeros(capacity, dtype=int)
                self.cell_world = wp.full(capacity, -1, dtype=int)
                self.cell_cut = wp.zeros(capacity, dtype=int)
                self.face_beta = wp.zeros((capacity, 6), dtype=float)
                self.face_neighbor = wp.full((capacity, 6), -1, dtype=int)
                self.face_cut = wp.zeros((capacity, 6), dtype=int)
                self.face_displacement = wp.zeros((capacity, 6), dtype=float)
                self.rhs = wp.zeros(capacity, dtype=float)
                self.solution = wp.zeros(capacity, dtype=float)
                self.inverse_diagonal = wp.ones(capacity, dtype=float)
                self.cg_r = wp.zeros(capacity, dtype=float)
                self.cg_z = wp.zeros(capacity, dtype=float)
                self.cg_p = wp.zeros(capacity, dtype=float)
                self.cg_ap = wp.zeros(capacity, dtype=float)
                blocks = (capacity + tile - 1) // tile
                self.cg_partial_ab = wp.zeros(blocks, dtype=float)
                self.cg_partial_cd = wp.zeros(blocks, dtype=float)
                # Solver slots hold the unknown cells only, contiguous by world; radix sort keys and values hold
                # twice the sorted count
                self.slot_of_cell = wp.full(capacity, -1, dtype=int)
                self.cell_of_slot = wp.full(2 * capacity, -1, dtype=int)
                self.sort_keys = wp.zeros(2 * capacity, dtype=int)
                self.unknown_scan = wp.zeros(capacity, dtype=int)
                # Connected components of the unknowns (label = smallest cell index), per-component reductions
                self.component = wp.full(capacity, -1, dtype=int)
                self.component_dirichlet = wp.zeros(capacity, dtype=int)
                self.component_residual_sum = wp.zeros(capacity, dtype=float)
                self.component_residual_sum_fixed = wp.zeros(capacity, dtype=wp.int64)
                self.component_unknown_count = wp.zeros(capacity, dtype=int)
                self._cell_capacity = capacity
            self.world_dirichlet = wp.zeros(world_count, dtype=int)
            self.world_residual_sum = wp.zeros(world_count, dtype=float)
            self.world_unknown_count = wp.zeros(world_count, dtype=int)
            self.world_max_residual = wp.zeros(world_count, dtype=float)
            self.world_bound_sq = wp.zeros(world_count, dtype=float)
            self.world_bound_sq_fixed = wp.zeros(world_count, dtype=wp.int64)
            self.cg_rr = wp.zeros(world_count, dtype=float)
            self.cg_rz = wp.zeros(world_count, dtype=float)
            self.cg_rz_new = wp.zeros(world_count, dtype=float)
            self.cg_pap = wp.zeros(world_count, dtype=float)
            self.cg_unused = wp.zeros(world_count, dtype=float)
            # [cycles run, cycles started with a world above its tolerance]
            self.cg_iteration = wp.zeros(2, dtype=int)
            self.cg_condition = wp.zeros(1, dtype=int)
            self.component_changed = wp.zeros(1, dtype=int)
            self.batch_offsets = wp.zeros(world_count + 1, dtype=int)
        self._tile = tile
        self._world_count = world_count
        self._layout = layout
        self._cg_graph = None  # the captured loop holds the buffers
        self._component_graph = None

    def _grid_kernels(self, grid):
        """Grid kernels of this grid type, built once per grid name (rebuildable grids keep their name)."""
        if self._kernels is None or self._kernels[0] != grid.name:
            self._kernels = (
                grid.name,
                {
                    "volume": make_grid_volume_kernel(grid),
                    "deposit": make_fluid_deposit_kernels(grid),
                    "near": make_fluid_neighborhood_kernel(grid),
                    "masks": make_near_free_box_mask_kernel(grid),
                    "capacity": make_capacity_kernel(grid),
                    "faces": make_face_openness_kernel(grid),
                    "displacement": make_particle_displacement_kernel(grid),
                },
            )
        return self._kernels[1]

    def _dots(self, a, b, c, d, ab, cd):
        """Per-world dot products ``a.b`` and ``c.d`` into ``ab`` and ``cd``."""
        tile = self._tile
        if self._world_count == 1:
            wp.launch(
                block_dots,
                dim=(self.cg_partial_ab.shape[0], tile),
                inputs=[a, b, c, d, self.batch_offsets],
                outputs=[self.cg_partial_ab, self.cg_partial_cd],
                block_dim=tile,
                device=self.device,
            )
            wp.launch(
                sum_partials,
                dim=(1, tile),
                inputs=[self.cg_partial_ab, self.cg_partial_cd],
                outputs=[ab, cd],
                block_dim=tile,
                device=self.device,
            )
        else:
            wp.launch(
                world_dots,
                dim=(self._world_count, tile),
                inputs=[a, b, c, d, self.batch_offsets],
                outputs=[ab, cd],
                block_dim=tile,
                device=self.device,
            )

    def _matvec(self, x, z):
        """``z = A x``."""
        wp.launch(
            projection_matvec,
            dim=self._cell_capacity,
            inputs=[
                x,
                z,
                1.0,
                0.0,
                self.batch_offsets,
                self.cell_of_slot,
                self.slot_of_cell,
                self.unknown,
                self.face_beta,
                self.face_neighbor,
            ],
            outputs=[z],
            device=self.device,
        )

    def _precondition(self, r, z):
        """``z = D^-1 r``."""
        wp.launch(
            jacobi_matvec,
            dim=self._cell_capacity,
            inputs=[r, z, 1.0, 0.0, self.batch_offsets, self.inverse_diagonal],
            outputs=[z],
            device=self.device,
        )

    def _cg_condition(self):
        wp.launch(
            cg_condition,
            dim=1,
            inputs=[self.cg_rr, self.tolerance * self.tolerance, self.max_iterations],
            outputs=[self.cg_iteration, self.cg_condition],
            device=self.device,
        )

    def _components(self):
        """Connected components of the unknown cells over the open faces and their Dirichlet contact / residual sums.

        Min-label propagation until a sweep changes nothing: captured on CUDA as a conditional graph loop (no host
        synchronization), eager elsewhere. Launched over the cell capacity, like the CG (cells past the current grid
        hold no unknown), so the captured loop is reused across grid sizes."""
        capacity = self._cell_capacity
        device = self.device
        wp.launch(component_init, dim=capacity, inputs=[self.unknown], outputs=[self.component], device=device)

        def sweep():
            self.component_changed.zero_()
            wp.launch(
                component_propagate,
                dim=capacity,
                inputs=[self.unknown, self.face_beta, self.face_neighbor],
                outputs=[self.component, self.component_changed],
                device=device,
            )

        if device.is_cuda and wp.is_conditional_graph_supported():
            self.component_changed.fill_(1)
            if device.is_capturing:
                wp.capture_while(self.component_changed, sweep)
            else:
                if self._component_graph is None:
                    with wp.ScopedCapture(device=device) as capture:
                        wp.capture_while(self.component_changed, sweep)
                    self._component_graph = capture.graph
                wp.capture_launch(self._component_graph)
        else:
            while True:
                sweep()
                if int(self.component_changed.numpy()[0]) == 0:
                    break
        self.component_dirichlet.zero_()
        self.component_residual_sum_fixed.zero_()
        self.component_unknown_count.zero_()
        wp.launch(
            component_residuals,
            dim=capacity,
            inputs=[self.unknown, self.face_beta, self.face_neighbor, self.residual, self.component],
            outputs=[self.component_dirichlet, self.component_residual_sum_fixed, self.component_unknown_count],
            device=device,
        )
        wp.launch(
            fixed_to_float, dim=capacity, inputs=[self.component_residual_sum_fixed],
            outputs=[self.component_residual_sum], device=device,
        )

    def _solve(self):
        """Jacobi-preconditioned CG, one batch per world, from zero, to the absolute tolerance ``q`` per world.

        The per-world dot products read the current batch offsets (sparse layouts change every step). Captured, the
        iterations run in a conditional graph loop that stops when every world is converged; otherwise the
        ``max_iterations`` cycles run with the updates of converged worlds frozen. No allocation, no host sync.
        """
        atol_sq = self.tolerance * self.tolerance
        capacity = self._cell_capacity
        wp.copy(self.cg_r, self.rhs)
        self._precondition(self.cg_r, self.cg_z)
        wp.copy(self.cg_p, self.cg_z)
        self._dots(self.cg_r, self.cg_r, self.cg_r, self.cg_z, self.cg_rr, self.cg_rz)
        # Start counters at -1 with the condition set: the first evaluation counts nothing
        self.cg_iteration.fill_(-1)
        self.cg_condition.fill_(1)
        self._cg_condition()

        def cycle():
            self._matvec(self.cg_p, self.cg_ap)
            self._dots(self.cg_p, self.cg_ap, self.cg_p, self.cg_ap, self.cg_pap, self.cg_unused)
            wp.launch(
                cg_update_solution,
                dim=capacity,
                inputs=[self.batch_offsets, self.cg_rz, self.cg_pap, self.cg_rr, atol_sq, self.cg_p, self.cg_ap],
                outputs=[self.solution, self.cg_r],
                device=self.device,
            )
            self._precondition(self.cg_r, self.cg_z)
            self._dots(self.cg_r, self.cg_r, self.cg_r, self.cg_z, self.cg_rr, self.cg_rz_new)
            wp.launch(
                cg_update_direction,
                dim=capacity,
                inputs=[self.batch_offsets, self.cg_rz_new, self.cg_rz, self.cg_rr, atol_sq, self.cg_z],
                outputs=[self.cg_p],
                device=self.device,
            )
            wp.copy(self.cg_rz, self.cg_rz_new)
            self._cg_condition()

        if self.device.is_cuda and wp.is_conditional_graph_supported():
            if self.device.is_capturing:
                wp.capture_while(self.cg_condition, cycle)
            else:
                # Uncaptured steps replay the conditional loop captured once (it stops at convergence)
                if self._cg_graph is None:
                    with wp.ScopedCapture(device=self.device) as capture:
                        wp.capture_while(self.cg_condition, cycle)
                    self._cg_graph = capture.graph
                wp.capture_launch(self._cg_graph)
        else:
            for _ in range(self.max_iterations):
                cycle()

    def _phase_fractions(self, state_in, positions, scratch, settle: bool = True):
        """Cell fractions, face openness and over-density ``r`` of the IDP particles at ``positions``.

        With ``settle``, worlds whose over-density is already resolved are settled before the faces: the 2-norm
        ``sum_c max(0, alpha_f - capacity)^2`` over every fluid cell bounds the CG's initial residual (the unknowns
        are a subset of the fluid cells and the per-component zero-mean projection only shrinks it), so a world below
        the tolerance ``q`` would stop at iteration 0 with a zero solution and move no particle. Its cells leave the
        fluid neighbourhood (no faces, no unknowns), the rest of the step does nothing there, and its residuals are
        reported in the ``max_residual`` / ``sum_residual`` diagnostics directly; positions are unchanged bit for bit.
        """
        solver = self._solver
        mpm_model = solver._mpm_model
        device = self.device
        grid = scratch.grid
        h = mpm_model.voxel_size
        separate = solver._separate_worlds
        self._require_grid_buffers(grid)
        cell_count = self._cell_count
        collider = mpm_model.collider
        body_q_end = self._end_frames(state_in)
        environments = solver._particle_environment if separate else None
        geo_arg = grid.cell_arg_value(device)
        kernels = self._grid_kernels(grid)

        with self._stage("alpha_f"):
            if self._volume_source is not mpm_model.material_particle_volume:
                self._update_projection_volumes()
            fluid_deposit, same_side_deposit = kernels["deposit"]
            cap = self._cell_capacity
            self.alpha_raw_fixed.zero_()
            self.fluid_moment_fixed.zero_()
            self.alpha_fluid_fixed.zero_()
            particle_inputs = [geo_arg, positions, self.projection_volumes, mpm_model.material_particle_flags, environments]
            wp.launch(
                fluid_deposit,
                dim=positions.shape[0],
                inputs=[*particle_inputs, h],
                outputs=[self.alpha_raw_fixed, self.fluid_moment_fixed],
                device=device,
            )
            wp.launch(fixed_to_float, dim=cap, inputs=[self.alpha_raw_fixed], outputs=[self.alpha_raw], device=device)
            wp.launch(fixed_to_vec3, dim=cap, inputs=[self.fluid_moment_fixed], outputs=[self.fluid_moment], device=device)
            wp.launch(
                same_side_deposit,
                dim=positions.shape[0],
                inputs=[*particle_inputs, collider, body_q_end, h, self.alpha_raw, self.fluid_moment],
                outputs=[self.alpha_fluid_fixed],
                device=device,
            )
            wp.launch(fixed_to_float, dim=cap, inputs=[self.alpha_fluid_fixed], outputs=[self.alpha_fluid], device=device)
        with self._stage("near"):
            # Masks, capacities and faces are only read next to fluid: dilate the fluid cells along x, y, z
            passes = (
                ((0, None, self.near_fluid),)
                if isinstance(grid, fem.Nanogrid)
                else (
                    (0, None, self.near_fluid),
                    (1, self.near_fluid, self.near_scratch),
                    (2, self.near_scratch, self.near_fluid),
                )
            )
            for axis, source, dest in passes:
                wp.launch(
                    kernels["near"],
                    dim=cell_count,
                    inputs=[geo_arg, self.alpha_fluid, source, axis, separate, h],
                    outputs=[self.cell_world, dest],
                    device=device,
                )
        old_query_distance = collider.query_max_dist
        # Free half-box masks need distances up to the cell half-diagonal
        collider.query_max_dist = max(old_query_distance, h)
        try:
            collider_inputs = [collider, body_q_end, None, None, separate, h]
            with self._stage("masks"):
                wp.launch(
                    kernels["masks"],
                    dim=cell_count,
                    inputs=[geo_arg, self.near_fluid, *collider_inputs],
                    outputs=[self.masks, self.center_sdf],
                    device=device,
                )
            with self._stage("capacity"):
                self.capacity.zero_()
                self.capacity_fixed.zero_()
                # Certified terms first; the ray / unallocated terms only for cells still below their fluid fraction
                for stage in range(2):
                    wp.launch(
                        kernels["capacity"],
                        dim=(cell_count, 27),
                        inputs=[
                            geo_arg,
                            self.alpha_fluid,
                            self.alpha_raw,
                            self.fluid_moment,
                            self.masks,
                            self.center_sdf,
                            *collider_inputs,
                            stage,
                        ],
                        outputs=[self.capacity, self.capacity_fixed],
                        device=device,
                    )
                    wp.launch(
                        fixed_to_float, dim=self._cell_capacity, inputs=[self.capacity_fixed], outputs=[self.capacity],
                        device=device,
                    )
            if settle and self.projection_enabled:
                with self._stage("settle"):
                    self.world_bound_sq_fixed.zero_()
                    wp.launch(
                        world_residual_bound,
                        dim=cell_count,
                        inputs=[self.alpha_fluid, self.capacity, self.cell_world],
                        outputs=[self.world_bound_sq_fixed],
                        device=device,
                    )
                    wp.launch(
                        fixed_to_float, dim=self._world_count, inputs=[self.world_bound_sq_fixed],
                        outputs=[self.world_bound_sq], device=device,
                    )
                    wp.launch(
                        settle_resolved_worlds,
                        dim=cell_count,
                        inputs=[
                            self.alpha_fluid,
                            self.capacity,
                            self.cell_world,
                            self.world_bound_sq,
                            self.tolerance * self.tolerance,
                        ],
                        outputs=[self.near_fluid, self.max_residual, self.sum_residual],
                        device=device,
                    )
            with self._stage("faces"):
                wp.launch(
                    kernels["faces"],
                    dim=(cell_count, 6),
                    inputs=[
                        geo_arg,
                        self.near_fluid,
                        self.alpha_fluid,
                        self.alpha_raw,
                        self.fluid_moment,
                        self.masks,
                        self.center_sdf,
                        *collider_inputs,
                    ],
                    outputs=[self.face_beta, self.face_neighbor, self.face_cut],
                    device=device,
                )
                wp.launch(
                    symmetric_faces,
                    dim=cell_count,
                    inputs=[self.face_neighbor, self.face_cut],
                    outputs=[self.face_beta, self.cell_cut],
                    device=device,
                )
        finally:
            collider.query_max_dist = old_query_distance

        with self._stage("classify"):
            wp.launch(
                classify_cells,
                dim=cell_count,
                inputs=[self.alpha_fluid, self.cell_world, self.face_beta],
                outputs=[self.unknown],
                device=device,
            )
            if cell_count < self._cell_capacity:
                # Cells past a smaller grid keep no unknown from earlier steps (the solver reads the full buffers)
                self.unknown[cell_count : self._cell_capacity].zero_()
            self.world_dirichlet.zero_()
            self.world_residual_sum.zero_()
            self.world_unknown_count.zero_()
            self.world_max_residual.zero_()
            wp.launch(
                cell_residuals,
                dim=cell_count,
                inputs=[
                    self.alpha_fluid,
                    self.capacity,
                    self.cell_world,
                    self.unknown,
                    self.face_beta,
                    self.face_neighbor,
                ],
                outputs=[
                    self.residual,
                    self.diagonal,
                    self.world_dirichlet,
                    self.world_residual_sum,
                    self.world_unknown_count,
                    self.world_max_residual,
                    self.max_residual,
                    self.sum_residual,
                ],
                device=device,
            )

    def _compact_unknowns(self):
        """Solver slots: the unknown cells, contiguous by world (inclusive scan for one world, stable radix sort of
        the world keys otherwise); the other cells and slots are inactive."""
        cell_count = self._cell_count
        device = self.device
        self.batch_offsets.zero_()
        if cell_count == 0:
            return
        if self._world_count == 1:
            wp.utils.array_scan(self.unknown[:cell_count], self.unknown_scan[:cell_count], inclusive=True)
            wp.launch(
                compact_unknowns,
                dim=cell_count,
                inputs=[self.unknown, self.unknown_scan, cell_count],
                outputs=[self.slot_of_cell, self.cell_of_slot, self.batch_offsets],
                device=device,
            )
            return
        wp.launch(
            world_sort_keys,
            dim=cell_count,
            inputs=[self.cell_world, self.unknown, self._world_count],
            outputs=[self.sort_keys, self.cell_of_slot],
            device=device,
        )
        wp.utils.radix_sort_pairs(
            self.sort_keys, self.cell_of_slot, cell_count, end_bit=int(self._world_count).bit_length()
        )
        wp.launch(
            world_slots,
            dim=cell_count,
            inputs=[self.cell_of_slot],
            outputs=[self.slot_of_cell],
            device=device,
        )
        wp.launch(
            world_batch_offsets,
            dim=self._world_count + 1,
            inputs=[self.sort_keys, cell_count],
            outputs=[self.batch_offsets],
            device=device,
        )

    def project(self, state_in, state_out, scratch):
        """Phase fractions, IDP solve and position-only displacement of the IDP particles (frames at ``t_{n+1}``)."""
        solver = self._solver
        mpm_model = solver._mpm_model
        device = self.device
        h = mpm_model.voxel_size
        separate = solver._separate_worlds
        environments = solver._particle_environment if separate else None
        self._phase_fractions(state_in, state_out.particle_q, scratch)

        with self._stage("world_sort"):
            self._compact_unknowns()
        with self._stage("components"):
            self._components()
        with self._stage("assemble"):
            wp.launch(
                assemble_projection_system,
                dim=self._cell_capacity,
                inputs=[
                    self.batch_offsets,
                    self.cell_of_slot,
                    self._cell_count,
                    self.cell_world,
                    self.unknown,
                    self.residual,
                    self.diagonal,
                    self.component,
                    self.component_dirichlet,
                    self.component_residual_sum,
                    self.component_unknown_count,
                ],
                outputs=[self.rhs, self.inverse_diagonal, self.solution],
                device=device,
            )
        with self._stage("pcg"):
            self._solve()
        with self._stage("face_displacement"):
            wp.launch(
                face_displacements,
                dim=self._cell_count,
                inputs=[self.solution, self.slot_of_cell, self.unknown, self.face_beta, self.face_neighbor, h],
                outputs=[self.face_displacement],
                device=device,
            )
        with self._stage("displacement"):
            wp.launch(
                self._grid_kernels(scratch.grid)["displacement"],
                dim=state_out.particle_q.shape[0],
                inputs=[
                    scratch.grid.cell_arg_value(device),
                    mpm_model.material_particle_flags,
                    self.projection_mask,
                    environments,
                    state_out.particle_q,
                    h,
                    _MAX_DISPLACEMENT_CELLS * h,
                    self.face_displacement,
                ],
                outputs=[self.target, self.moved, self.clamped_count],
                device=device,
            )
        with self._stage("clip"):
            wp.launch(
                clip_displacements,
                dim=state_out.particle_q.shape[0],
                inputs=[
                    self.target,
                    self.moved,
                    mpm_model.particle_radius,
                    environments,
                    mpm_model.collider,
                    self._end_frames(state_in),
                ],
                outputs=[state_out.particle_q],
                device=device,
            )

    def measure_residual(self, state, scratch) -> np.ndarray:
        """Per-world maximum over-density ``max(0, alpha_f - capacity)`` of ``state`` (frames of the last step).

        A host diagnostic for tests and smoke runs: it synchronizes and is not graph capturable. It overwrites the
        ``max_residual`` / ``sum_residual`` diagnostics with the re-measured values.
        """
        self.max_residual.zero_()
        self.sum_residual.zero_()
        self._phase_fractions(state, state.particle_q, scratch, settle=False)
        return self.world_max_residual.numpy().copy()

    def _volume_array(self):
        """Liquid volume per particle: the rest volumes when given, else the native material volume."""
        if self.rest_volumes is not None:
            return self.rest_volumes
        return self._solver._mpm_model.material_particle_volume

    def _update_projection_volumes(self):
        mpm_model = self._solver._mpm_model
        wp.launch(
            masked_volumes,
            dim=self.projection_volumes.shape[0],
            inputs=[self._volume_array(), mpm_model.material_particle_volume, self.projection_mask],
            outputs=[self.projection_volumes],
            device=self.device,
        )
        # Inactive material particles keep no volume (as the native material volume)
        self._volume_source = mpm_model.material_particle_volume

    def exclude_from_volume_recovery(self, excluded: wp.array):
        """Mark the IDP particles in ``excluded`` (int per particle, nonzero = no native volume-recovery offset)."""
        wp.launch(
            merge_particle_masks,
            dim=excluded.shape[0],
            inputs=[self.projection_mask],
            outputs=[excluded],
            device=self.device,
        )

    # -- diagnostics ----------------------------------------------------------------------------------------------

    def diagnostics(self) -> dict:
        """Arrays of the last step, read without host synchronization.

        See :meth:`SolverImplicitMPM.density_projection_diagnostics`.
        """
        out = {
            "max_residual": self.max_residual,
            "sum_residual": self.sum_residual,
            "clamped_count": self.clamped_count,
            "wall_contact_count": self.wall_contact_count,
            "pushback_regime_counts": self.pushback_regime_counts,
            "transfer_masked_count": self.transfer_masked_count,
            "tolerance": self.tolerance,
            "max_iterations": self.max_iterations,
        }
        if self._cell_capacity > 0:
            out["world_max_residual"] = self.world_max_residual
            out["pcg_iterations"] = self.cg_iteration[1:2]
            out["pcg_residual_sq"] = self.cg_rr
            out["pcg_tolerance_sq"] = self.tolerance * self.tolerance
            out["cell_alpha_fluid"] = self.alpha_fluid
            out["cell_capacity"] = self.capacity  # evaluated in cells holding fluid, zero elsewhere
            out["cell_cut"] = self.cell_cut
            out["cell_count"] = self._cell_count
        return out


class _ProfileStage:
    """Synchronized wall time of one stage, accumulated in milliseconds into a dict."""

    def __init__(self, profile: dict, name: str, device):
        self.profile = profile
        self.name = name
        self.device = device

    def __enter__(self):
        wp.synchronize_device(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        wp.synchronize_device(self.device)
        self.profile[self.name] = self.profile.get(self.name, 0.0) + 1000.0 * (time.perf_counter() - self.start)
        return False
