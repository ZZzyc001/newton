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
    half boxes. The capacity uses the same quadrature over the free half boxes, the half-box points shifted onto the
    packed lattice next to static collider surfaces (:func:`density_measurement.free_kernel_shifted_midpoint_mass`,
    :func:`make_capacity_alignment_kernel`), hence a perfectly packed fluid reads ``alpha_f == capacity`` in every
    cell, wall cells included (static walls of zero collider thickness, see the alignment kernel). (The exact
    half-box integrals of :func:`density_measurement.free_kernel_mass` differ from the midpoint rule by ``f''/192``
    per half box, e.g. ``1/96`` in a cell next to a face-aligned wall: the midpoint rule is exact for the full lattice
    sum, the B-spline transform vanishing at every non-zero integer frequency, but not per half box. Reading the exact
    integral as capacity would compress every resting wall layer.) ``r = alpha_f - capacity`` in enclosed cells,
    ``r = max(0, alpha_f - capacity)`` elsewhere (:func:`_density_residual`).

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
from .density_measurement import free_kernel_shifted_midpoint_mass, make_grid_volume_kernel
from .segmented_sum import SegmentedSum, segment_bounds
from .rasterized_collisions import (
    _ALL_COLLIDER_WORLDS,
    _CLOSEST_POINT_NORMAL_EPSILON,
    _INFINITY,
    _SDF_SIGN_FROM_AVERAGE_NORMAL,
    Collider,
    collision_sdf,
    collision_sdf_skip_two_sided,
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

_BSPLINE_SUPPORT = wp.constant(1.5)
"""Half-width of the cell-centred quadratic B-spline support, in cells. A surface farther than this from a cell centre
along every axis truncates none of the cell's half-box weights; the cell's half-box lattice is then complete along
every axis and any uniform shift of it leaves the capacity at one."""

_HALF_BOX_HALF_WIDTH = wp.constant(0.25)
"""Half the half-box width, in cells: the distance a fluid packed against a surface keeps between the surface and its
first particle centres (half the seeding spacing ``h/2``, the particle radius of the lattice seeding)."""

_SUBFACE_FRACTION = wp.constant(0.25)
"""Each cell face is split into 2 x 2 half-box sub-faces."""

_MAX_DISPLACEMENT_CELLS = 0.5
"""User rule: an IDP step moves a particle by at most half a cell."""

_DOT_TILE = 256
"""Threads per reduction tile of the CG dot products (launch configuration)."""

#: Fixed-point overflow sums of the push-back impulses (a particle reaching more bodies or deformable faces in one step
#: than its register slots, see swept_wall_pushback): every float32 contribution is scaled by 2^32 (a power of two:
#: exact) and summed in int64, so the sum does not depend on the order of the integer atomics. Impulses [N s] stay far
#: below 2^31; contributions below 2^-32 round to the nearest multiple.
_FIXED_ONE = 4294967296.0
_FIXED_SCALE = wp.constant(_FIXED_ONE)


@wp.func
def _fixed(x: float):
    return wp.int64(wp.round(x * _FIXED_SCALE))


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
def _local_solid_thickness(mesh: wp.uint64, contact: wp.vec3, normal: wp.vec3, max_dist: float):
    """Thickness of the solid behind ``contact`` along ``-normal`` (collider frame), capped at ``max_dist``."""
    ray = wp.mesh_query_ray(mesh, contact - max_dist * normal, normal, max_dist)
    if ray.result:
        if wp.dot(wp.mesh_eval_face_normal(mesh, ray.face), normal) < 0.0:
            return wp.max(max_dist - ray.t, 0.0)
    return max_dist


@wp.func
def _sweep_tunnel(
    mesh: wp.uint64,
    collider: Collider,
    collider_id: int,
    start: wp.vec3,
    end: wp.vec3,
    radius: float,
):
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
                hit_pt = start + ray.t * direction
                eff_radius = radius
                if collider.collider_two_sided_thin:
                    if collider.collider_two_sided_thin[collider_id] != 0 and radius > 0.0:
                        if _local_solid_thickness(mesh, hit_pt, face_normal, 2.0 * radius) < 2.0 * radius:
                            eff_radius = 0.0
                p = hit_pt + (eff_radius + collider.material_thickness[material]) * face_normal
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
        offset = end - closest
        distance = wp.length(offset)
        outward = surface_normal
        if distance >= _CLOSEST_POINT_NORMAL_EPSILON:
            outward = offset * (sign / distance)
        eff_radius = radius
        if collider.collider_two_sided_thin:
            if collider.collider_two_sided_thin[collider_id] != 0 and radius > 0.0:
                if _local_solid_thickness(mesh, closest, outward, 2.0 * radius) < 2.0 * radius:
                    eff_radius = 0.0
        target = eff_radius + collider.material_thickness[closest_material]
        if sign < 0.0 or distance < target:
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
    near, p, _n1, _m1, _f1, _u1, _v1 = _sweep_proximity(mesh, winding, collider, collider_id, start, p, radius, min_reach)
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
            eff_radius = radius
            if collider.collider_two_sided_thin:
                if collider.collider_two_sided_thin[collider_id] != 0 and resolved_radius > 0.0:
                    if _local_solid_thickness(mesh, closest, outward, 2.0 * radius) < 2.0 * radius:
                        eff_radius = 0.0
            target = wp.where(subgrid, eff_radius, resolved_radius) + thickness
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
    """Whether the segment ``a -> b`` (world frame) crosses a collider surface of the world.

    Skips dynamic two-sided sub-grid colliders (``collider.collider_two_sided_thin``): their non-penetration is
    enforced directly on the exact mesh surface by swept push-back and displacement clipping, so Eulerian cell
    splitting and half-box capacity quadrature do not introduce +/-50% stair-step artifacts across a sub-grid sheet.
    """
    segment = b - a
    length = wp.length(segment)
    if length == 0.0:
        return False
    direction = segment / length
    begin, count, shared = _world_collider_range(environment, collider)
    for k in range(count):
        collider_id = _world_collider_id(collider, shared, begin, k)
        if collider.collider_two_sided_thin:
            if collider.collider_two_sided_thin[collider_id] != 0:
                continue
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
def _static_segment_crossing(
    a: wp.vec3, b: wp.vec3, environment: int, collider: Collider, body_q: wp.array[wp.transform]
):
    """First static collider surface of the world (no body, no vertices) crossed by the segment ``a -> b`` (world
    frame): ``(found, distance from a)``."""
    segment = b - a
    length = wp.length(segment)
    found = bool(False)
    best = length
    if length > 0.0:
        direction = segment / length
        begin, count, shared = _world_collider_range(environment, collider)
        for k in range(count):
            collider_id = _world_collider_id(collider, shared, begin, k)
            if collider.collider_body_index[collider_id] >= 0:
                continue
            if collider.collider_particle_offsets[collider_id + 1] > collider.collider_particle_offsets[collider_id]:
                continue
            ray = wp.mesh_query_ray(collider.collider_mesh[collider_id], a, direction, best)
            if ray.result:
                if ray.t <= best:
                    best = ray.t
                    found = True
    return found, best


@wp.func
def _moving_surface_near(
    x: wp.vec3, environment: int, collider: Collider, body_q: wp.array[wp.transform], max_dist: float
):
    """Whether the surface of a body collider or a deformable collider of the world lies within ``max_dist`` (plus its
    thickness) of ``x`` (unsigned). Static colliders (no body, no vertices) are ignored."""
    begin, count, shared = _world_collider_range(environment, collider)
    for k in range(count):
        collider_id = _world_collider_id(collider, shared, begin, k)
        body = collider.collider_body_index[collider_id]
        deformable = collider.collider_particle_offsets[collider_id + 1] > collider.collider_particle_offsets[collider_id]
        if body < 0 and not deformable:
            continue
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


_BODY_SLOTS = wp.constant(3)
"""Body impulse records per particle and step: two bodies booked by the push-back, the last slot for the mass-split
exchange of :func:`split_dynamic_wall_response`."""


@wp.func
def _book_body(
    body_0: int,
    impulse_0: wp.spatial_vector,
    body_1: int,
    impulse_1: wp.spatial_vector,
    body: int,
    impulse: wp.spatial_vector,
    body_overflow: wp.array2d[wp.int64],
    overflow_count: wp.array[int],
):
    """Add a push-back impulse to the particle's register slot of ``body`` (a third body goes to the fixed-point
    overflow sum)."""
    if body_0 == -1 or body_0 == body:
        return body, impulse_0 + impulse, body_1, impulse_1
    if body_1 == -1 or body_1 == body:
        return body_0, impulse_0, body, impulse_1 + impulse
    for k in range(6):
        wp.atomic_add(body_overflow, body, k, _fixed(impulse[k]))
    wp.atomic_add(overflow_count, 0, 1)
    return body_0, impulse_0, body_1, impulse_1


@wp.func
def _book_vertex_overflow(
    vertex_overflow: wp.array2d[wp.int64],
    overflow_count: wp.array[int],
    corners: wp.vec3i,
    w0: float,
    w1: float,
    w2: float,
    impulse: wp.vec3,
):
    """Barycentric impulse on a second deformable face of one particle and step: fixed-point overflow sum."""
    for c in range(3):
        w = wp.where(c == 0, w0, wp.where(c == 1, w1, w2))
        for k in range(3):
            wp.atomic_add(vertex_overflow, corners[c], k, _fixed(w * impulse[k]))
    wp.atomic_add(overflow_count, 0, 1)


@wp.kernel
def add_fixed_overflow_spatial(overflow: wp.array2d[wp.int64], out: wp.array[wp.spatial_vector]):
    i = wp.tid()
    s = wp.float64(_FIXED_SCALE)
    v = out[i]
    for k in range(6):
        v[k] = v[k] + float(wp.float64(overflow[i, k]) / s)
    out[i] = v


@wp.kernel
def add_fixed_overflow_vec3(overflow: wp.array2d[wp.int64], out: wp.array[wp.vec3]):
    i = wp.tid()
    s = wp.float64(_FIXED_SCALE)
    v = out[i]
    for k in range(3):
        v[k] = v[k] + float(wp.float64(overflow[i, k]) / s)
    out[i] = v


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
    body_record_key: wp.array[int],
    body_record_value: wp.array[wp.spatial_vector],
    vertex_record_key: wp.array[int],
    vertex_record_value: wp.array[wp.vec3],
    body_overflow: wp.array2d[wp.int64],
    vertex_overflow: wp.array2d[wp.int64],
    overflow_count: wp.array[int],
    wall_contact_count: wp.array[int],
    regime_counts: wp.array[int],
    split_body: wp.array[int],
    split_dv: wp.array[wp.vec3],
    split_contact: wp.array[wp.vec2],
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

    Impulses are booked without atomics (bit-identical sums): each particle accumulates its own corrections in
    registers, per body in ``_BODY_SLOTS - 1`` body slots and per face vertex for one deformable face, and writes
    them as records (``body_record_*``, ``vertex_record_*``) that :class:`SegmentedSum` adds per body / vertex in a
    fixed order. A particle reaching more bodies (or faces) in one step books the extra ones in the fixed-point
    ``*_overflow`` sums (integer, order-free; counted in ``overflow_count``).

    Dynamic bodies (``body_mass > 0``): ``body_qd`` is the body velocity the grid solve converged to (the native
    contact already moved the collider nodes with it, so the particles' G2P velocities are relative to it, see
    :meth:`PhaseFractionIDP.reference_body_velocity`). The velocity change of a particle touching a single dynamic body
    is not booked here: it is stored (``split_body``, ``split_dv``) with its contact mass and arm moment
    (``split_contact``, summed per body into the contact mass and arm) and booked by
    :func:`split_dynamic_wall_response` in the last body slot, scaled by the body's mass-splitting factor (positions
    keep the full standoff correction).
    """
    i = wp.tid()
    if body_record_key:
        for s in range(_BODY_SLOTS):
            body_record_key[i * _BODY_SLOTS + s] = -1
    if vertex_record_key:
        for c in range(3):
            vertex_record_key[i * 3 + c] = -1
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
    # Register accumulators of the booked impulses (see docstring)
    slot_body_0 = int(-1)
    slot_body_1 = int(-1)
    slot_impulse_0 = wp.spatial_vector()
    slot_impulse_1 = wp.spatial_vector()
    face_vertex = wp.vec3i(-1, -1, -1)
    face_impulse_0 = wp.vec3(0.0)
    face_impulse_1 = wp.vec3(0.0)
    face_impulse_2 = wp.vec3(0.0)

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
                            if vertex_record_key:
                                indices = wp.mesh_get(mesh).indices
                                corners = wp.vec3i(
                                    collider.collider_particle_ids[vertex_begin + indices[face * 3]],
                                    collider.collider_particle_ids[vertex_begin + indices[face * 3 + 1]],
                                    collider.collider_particle_ids[vertex_begin + indices[face * 3 + 2]],
                                )
                                w0 = bary_u
                                w1 = bary_v
                                w2 = 1.0 - bary_u - bary_v
                                if face_vertex[0] == -1:
                                    face_vertex = corners
                                if face_vertex == corners:
                                    face_impulse_0 += w0 * impulse
                                    face_impulse_1 += w1 * impulse
                                    face_impulse_2 += w2 * impulse
                                else:
                                    _book_vertex_overflow(vertex_overflow, overflow_count, corners, w0, w1, w2, impulse)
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
                                        if body_record_key:
                                            slot_body_0, slot_impulse_0, slot_body_1, slot_impulse_1 = _book_body(
                                                slot_body_0, slot_impulse_0, slot_body_1, slot_impulse_1, dyn_body,
                                                wp.spatial_vector(held, wp.cross(x - body_com_end[dyn_body], held)),
                                                body_overflow, overflow_count,
                                            )
                                        dyn_dv = wp.vec3(0.0)
                                        dyn_body = -2
                            if body_record_key and not deferred:
                                slot_body_0, slot_impulse_0, slot_body_1, slot_impulse_1 = _book_body(
                                    slot_body_0, slot_impulse_0, slot_body_1, slot_impulse_1, body,
                                    wp.spatial_vector(impulse, wp.cross(x - arm_origin, impulse)),
                                    body_overflow, overflow_count,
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
                split_contact[i] = wp.vec2(mass, mass * wp.dot(arm, arm))
    if body_record_key:
        if slot_body_0 >= 0:
            body_record_key[i * _BODY_SLOTS] = slot_body_0
            body_record_value[i * _BODY_SLOTS] = slot_impulse_0
        if slot_body_1 >= 0:
            body_record_key[i * _BODY_SLOTS + 1] = slot_body_1
            body_record_value[i * _BODY_SLOTS + 1] = slot_impulse_1
    if vertex_record_key:
        if face_vertex[0] >= 0:
            vertex_record_key[i * 3] = face_vertex[0]
            vertex_record_key[i * 3 + 1] = face_vertex[1]
            vertex_record_key[i * 3 + 2] = face_vertex[2]
            vertex_record_value[i * 3] = face_impulse_0
            vertex_record_value[i * 3 + 1] = face_impulse_1
            vertex_record_value[i * 3 + 2] = face_impulse_2


@wp.kernel
def split_dynamic_wall_response(
    split_body: wp.array[int],
    split_dv: wp.array[wp.vec3],
    particle_mass: wp.array[float],
    positions: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_com_end: wp.array[wp.vec3],
    contact_moments: wp.array[wp.vec2],
    velocities: wp.array[wp.vec3],
    body_record_key: wp.array[int],
    body_record_value: wp.array[wp.spatial_vector],
):
    """Book the push-back exchanges with dynamic bodies, scaled by the body's Jacobi mass-splitting factor.

    The push-back impulses act on the body after the MPM step (explicitly). A body error ``delta`` in the reference
    velocity shows up as an approach ``delta`` of every contact particle; the inelastic response sends back
    ``sum_p m_p (1/m_b + (r_p x d_p)^T I^-1 (r_p x d_p)) delta <= G delta`` with the bound
    ``G = M_c / m_b + A_c lambda_max(I^-1)`` (``M_c = sum_p m_p`` the contact mass, ``A_c = sum_p m_p |r_p x d_p|^2``
    its arm, ``d_p`` the direction of the particle's velocity change; ``contact_moments[b] = (M_c, A_c)``, fixed-order
    sums). Each exchange is scaled by ``s = 1 / (1 + G)``, so the loop gain ``s G = G / (1 + G)`` stays below one for any
    contact mass (the two-body inelastic law of the body against the contact layer, mass split over its particles).
    Particle and body take ``+-m_p s dv`` (momentum conserving, booked in the particle's last body record slot);
    positions keep the full standoff correction of the sweep.
    """
    i = wp.tid()
    b = split_body[i]
    if b < 0:
        return
    _q, eig = wp.eig3(body_inv_inertia[b])
    lam = wp.max(eig[0], wp.max(eig[1], eig[2]))
    moments = contact_moments[b]
    gain = moments[0] / body_mass[b] + moments[1] * wp.max(lam, 0.0)
    s = 1.0 / (1.0 + gain)
    dv = split_dv[i]
    velocities[i] = velocities[i] + (s - 1.0) * dv
    impulse = -particle_mass[i] * s * dv
    if body_record_key:
        slot = i * _BODY_SLOTS + _BODY_SLOTS - 1
        body_record_key[slot] = b
        body_record_value[slot] = wp.spatial_vector(impulse, wp.cross(positions[i] - body_com_end[b], impulse))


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
    sdf, _n, _v, _c, _m = collision_sdf_skip_two_sided(center, environment, collider, body_q, body_qd, body_q_prev, 1.0)
    mask = wp.uint32(0)
    if sdf > _HALF_BOX_REACH * h:
        mask = wp.uint32(255)
    elif sdf >= -_HALF_BOX_REACH * h:
        for k in range(8):
            q = wp.vec3(float(k // 4) - 0.5, float((k // 2) % 2) - 0.5, float(k % 2) - 0.5)
            phi, _normal, _velocity, _cid, _material = collision_sdf_skip_two_sided(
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


@wp.func
def _same_side_deposit(
    p: int,
    q: wp.vec3,
    reference: wp.vec3,
    positions: wp.array[wp.vec3],
    volumes: wp.array[float],
    environments: wp.array[int],
    surface_distance: wp.array[float],
    collider: Collider,
    body_q: wp.array[wp.transform],
    h: float,
):
    weight = quadratic_bspline(q[0]) * quadratic_bspline(q[1]) * quadratic_bspline(q[2])
    if weight <= 0.0:
        return 0.0
    x = positions[p]
    if wp.length(reference - x) > surface_distance[p]:
        collider_environment = int(_ALL_COLLIDER_WORLDS)
        if environments:
            collider_environment = environments[p]
        if _segment_blocked(x, reference, collider_environment, collider, body_q):
            return 0.0
    return weight * volumes[p] / (h * h * h)


def make_fluid_deposit_kernels(grid):
    """Same-side fluid fractions, gathered per cell (no atomics, bit-identical run to run).

    ``bin_particles`` keys every IDP particle by its containing cell (stable radix sort: each cell holds a contiguous
    slice of its particles in index order) and stores its lattice offset ``(x - x_c) / h``. Each cell then sums its 27
    neighbour slices in a fixed order (offset order, particle order), two passes:

    ``fluid_gather``: B-spline volume fraction and volume-weighted offset of every cell, from both sides of any wall
    (the reference point of :func:`_fluid_reference`). ``same_side_gather``: ``alpha_f``, the deposits of the particles
    that see the reference point of the cell without crossing a collider surface. A thin wall inside the stencil then
    splits the cell: the fluid beyond it is measured by the cells on its own side, as the capacity
    (:func:`make_capacity_kernel`) counts only the free half boxes seen from the same point, so a packed fluid still
    reads ``alpha_f == capacity``. Away from surfaces (no surface within twice the stencil reach of the particle,
    :func:`particle_surface_distance`) both passes agree.

    Particles whose containing cell is not allocated (a sparse grid allocated before the advection) are kept in a
    compact orphan list (index order) that the cells with an unallocated neighbour scan after their slices, so every
    deposit of the scatter formulation is gathered exactly once.
    """
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=grid.name)
    def bin_particles(
        geo: grid.CellArg,
        positions: wp.array[wp.vec3],
        volumes: wp.array[float],
        flags: wp.array[int],
        environments: wp.array[int],
        h: float,
        cell_capacity: int,
        keys: wp.array[int],
        index: wp.array[int],
        frac: wp.array[wp.vec3],
        orphan: wp.array[int],
    ):
        p = wp.tid()
        key = cell_capacity
        lost = int(0)
        if (flags[p] & newton.ParticleFlags.ACTIVE) != 0 and volumes[p] != 0.0:
            environment = int(0)
            if environments:
                environment = environments[p]
            x = positions[p]
            local_cell, center, found = containing_cell(geo, x, environment, h)
            if found:
                frac[p] = (x - center) / h
                cell = neighbor_cell(geo, local_cell, center, wp.vec3i(0), environment, h)
                if cell >= 0 and cell < cell_capacity:
                    key = cell
                else:
                    lost = 1
        keys[p] = key
        index[p] = p
        orphan[p] = lost

    @cache.dynamic_func(suffix=grid.name)
    def _orphan_offset(
        geo: grid.CellArg,
        local_cell: wp.vec3i,
        position: wp.vec3,
        environment: int,
        h: float,
    ):
        """Lattice offset of the cell (lattice ``local_cell``) from an orphan's containing cell, and whether it is in its
        27-stencil (sparse grids only: dense grids have no orphans)."""
        if wp.static(isinstance(grid, fem.Nanogrid)):
            local_p, _center_p, found = containing_cell(geo, position, environment, h)
            offset = local_cell - local_p
            inside = found and wp.abs(offset[0]) <= 1 and wp.abs(offset[1]) <= 1 and wp.abs(offset[2]) <= 1
            return offset, inside
        return wp.vec3i(0), False

    @cache.dynamic_kernel(suffix=grid.name)
    def fluid_gather(
        geo: grid.CellArg,
        cell_count: int,
        separate_worlds: bool,
        positions: wp.array[wp.vec3],
        volumes: wp.array[float],
        environments: wp.array[int],
        bin_index: wp.array[int],
        frac: wp.array[wp.vec3],
        cell_start: wp.array[int],
        cell_end: wp.array[int],
        orphans: wp.array[int],
        orphan_count: wp.array[int],
        h: float,
        alpha_raw: wp.array[float],
        moment: wp.array[wp.vec3],
    ):
        cell, lane = wp.tid()
        a = float(0.0)
        m = wp.vec3(0.0)
        valid = cell < cell_count
        if wp.static(isinstance(grid, fem.Nanogrid)):
            if valid:
                valid = cell < wp.volume_voxel_count(geo.cell_grid)
        boundary = int(0)
        environment = int(0)
        local_cell = wp.vec3i(0)
        if valid:
            sample = fem.make_free_sample(cell, wp.vec3(0.5))
            center = grid.cell_position(geo, sample)
            environment = wp.where(separate_worlds, grid.cell_environment_index(geo, sample), 0)
            local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
            k = lane
            while k < 27:
                offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
                relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
                source = neighbor_cell(geo, local_cell, containing_center, -offset, environment, h)
                if source < 0:
                    boundary = 1
                else:
                    for j in range(cell_start[source], cell_end[source]):
                        p = bin_index[j]
                        q = frac[p] - relative
                        weight = quadratic_bspline(q[0]) * quadratic_bspline(q[1]) * quadratic_bspline(q[2])
                        if weight > 0.0:
                            d = weight * volumes[p] / (h * h * h)
                            a += d
                            m += (d * h) * q
                k += wp.block_dim()
        # A neighbour slice outside the allocated grid: the lanes stride over the orphan list
        if wp.tile_extract(wp.tile_sum(wp.tile(boundary)), 0) > 0:
            j = lane
            while j < orphan_count[0]:
                p = orphans[j]
                env_p = int(0)
                if environments:
                    env_p = environments[p]
                if env_p == environment:
                    offset, inside = _orphan_offset(geo, local_cell, positions[p], environment, h)
                    if inside:
                        relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
                        q = frac[p] - relative
                        weight = quadratic_bspline(q[0]) * quadratic_bspline(q[1]) * quadratic_bspline(q[2])
                        if weight > 0.0:
                            d = weight * volumes[p] / (h * h * h)
                            a += d
                            m += (d * h) * q
                j += wp.block_dim()
        total_a = wp.tile_sum(wp.tile(a))
        total_m = wp.tile_sum(wp.tile(m, preserve_type=True))
        if lane == 0:
            alpha_raw[cell] = wp.tile_extract(total_a, 0)
            moment[cell] = wp.tile_extract(total_m, 0)

    @cache.dynamic_kernel(suffix=grid.name)
    def same_side_gather(
        geo: grid.CellArg,
        cell_count: int,
        separate_worlds: bool,
        positions: wp.array[wp.vec3],
        volumes: wp.array[float],
        environments: wp.array[int],
        bin_index: wp.array[int],
        frac: wp.array[wp.vec3],
        cell_start: wp.array[int],
        cell_end: wp.array[int],
        orphans: wp.array[int],
        orphan_count: wp.array[int],
        surface_distance: wp.array[float],
        collider: Collider,
        body_q: wp.array[wp.transform],
        h: float,
        alpha_raw: wp.array[float],
        moment: wp.array[wp.vec3],
        alpha_fluid: wp.array[float],
    ):
        cell, lane = wp.tid()
        a = float(0.0)
        valid = cell < cell_count
        if wp.static(isinstance(grid, fem.Nanogrid)):
            if valid:
                valid = cell < wp.volume_voxel_count(geo.cell_grid)
        boundary = int(0)
        environment = int(0)
        local_cell = wp.vec3i(0)
        reference = wp.vec3(0.0)
        if valid:
            sample = fem.make_free_sample(cell, wp.vec3(0.5))
            center = grid.cell_position(geo, sample)
            environment = wp.where(separate_worlds, grid.cell_environment_index(geo, sample), 0)
            local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
            reference = _fluid_reference(cell, center, alpha_raw, moment)
            k = lane
            while k < 27:
                offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
                relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
                source = neighbor_cell(geo, local_cell, containing_center, -offset, environment, h)
                if source < 0:
                    boundary = 1
                else:
                    for j in range(cell_start[source], cell_end[source]):
                        p = bin_index[j]
                        a += _same_side_deposit(
                            p, frac[p] - relative, reference, positions, volumes, environments, surface_distance,
                            collider, body_q, h,
                        )
                k += wp.block_dim()
        if wp.tile_extract(wp.tile_sum(wp.tile(boundary)), 0) > 0:
            j = lane
            while j < orphan_count[0]:
                p = orphans[j]
                env_p = int(0)
                if environments:
                    env_p = environments[p]
                if env_p == environment:
                    offset, inside = _orphan_offset(geo, local_cell, positions[p], environment, h)
                    if inside:
                        relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
                        a += _same_side_deposit(
                            p, frac[p] - relative, reference, positions, volumes, environments, surface_distance,
                            collider, body_q, h,
                        )
                j += wp.block_dim()
        total = wp.tile_sum(wp.tile(a))
        if lane == 0:
            alpha_fluid[cell] = wp.tile_extract(total, 0)

    return bin_particles, fluid_gather, same_side_gather


@wp.kernel
def particle_surface_distance(
    positions: wp.array[wp.vec3],
    volumes: wp.array[float],
    flags: wp.array[int],
    environments: wp.array[int],
    collider: Collider,
    body_q: wp.array[wp.transform],
    reach: float,
    surface_distance: wp.array[float],
):
    """Distance of each IDP particle to the nearest collider surface (up to ``reach``, the farthest reference point of
    its stencil): a segment from the particle shorter than it crosses no surface (no ray test)."""
    p = wp.tid()
    d = float(0.0)
    if (flags[p] & newton.ParticleFlags.ACTIVE) != 0 and volumes[p] != 0.0:
        collider_environment = int(_ALL_COLLIDER_WORLDS)
        if environments:
            collider_environment = environments[p]
        d = _surface_distance(positions[p], collider_environment, collider, body_q, reach)
    surface_distance[p] = d


@wp.kernel
def compact_orphans(orphan: wp.array[int], scan: wp.array[int], count: int, orphans: wp.array[int],
                    orphan_count: wp.array[int]):
    """Orphan particles (containing cell not allocated) in index order (inclusive scan of the flags)."""
    p = wp.tid()
    if orphan[p] != 0:
        orphans[scan[p] - 1] = p
    if p == count - 1:
        orphan_count[0] = scan[p]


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


def make_capacity_alignment_kernel(grid):
    """Per-axis shift (voxels, in ``(-1/4, 1/4]``) of the half-box points of each fluid cell's capacity quadrature.

    A fluid packed against a surface puts its particle centres a quarter cell (half the seeding spacing ``h/2``) from
    the surface and then every half cell; the half-box centres of the grid lie on the same ``h/2`` lattice, offset by
    the surface's position inside its half box. Along one axis, the free half boxes (centre outside every collider,
    the binary test of the masks) are exactly the lattice sites of the packed fluid moved by that offset: the half box
    nearest the surface on its free side has its centre at a distance ``t in [0, h/2)`` from the surface, its packed
    counterpart sits at ``h/4``, and no other site lies in between. Shifting every half-box point of the cell's
    27-neighbour stencil by ``t - h/4`` (away from the surface) makes the capacity quadrature the deposit of the packed
    fluid, so a resting fluid packed against an axis-aligned wall at any fractional cell offset reads
    ``alpha_f == capacity`` (the B-spline is separable: corners of two or three walls take one shift per axis).
    The packed sites are placed ``h/4`` from the raw collider surface (the ray below ignores the collider thickness),
    which is exact for zero-thickness static colliders and particles seeded at spacing ``h/2`` (radius ``h/4``), the
    runtime's static-shape default; a collider thickness, or a particle radius other than ``h/4``, moves the packed
    sites by the difference and leaves that part of the stair.

    Per axis the four half-box rows of the cell (its ``2 x 2`` cross-section) are scanned across the three cells
    along the axis (six half boxes each); the free/blocked transition nearest the cell centre sets the shift, the
    surface position along the row coming from a ray between the two half-box centres. An axis without a transition
    keeps no shift: its half-box rows are complete within the B-spline support. Cells with no surface within the
    support (:data:`_BSPLINE_SUPPORT`) keep the unshifted lattice. Only static collider surfaces set a shift (fluid rests
    packed against a static wall; against a moving body or a deformable collider the packing has no fixed offset and
    the half-box lattice stays unshifted). One thread per cell, no atomics.
    """
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_func(suffix=grid.name)
    def axis_mask(
        geo: grid.CellArg,
        local_cell: wp.vec3i,
        containing_center: wp.vec3,
        center: wp.vec3,
        offset: wp.vec3i,
        environment: int,
        collider_environment: int,
        masks: wp.array[wp.uint32],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        h: float,
    ):
        neighbor = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
        if neighbor >= 0 and neighbor < masks.shape[0]:
            return masks[neighbor]
        mask, _sdf = _free_half_boxes(
            center + h * wp.vec3(float(offset[0]), float(offset[1]), float(offset[2])),
            collider_environment,
            collider,
            body_q,
            body_qd,
            body_q_prev,
            h,
        )
        return mask

    @cache.dynamic_kernel(suffix=grid.name)
    def capacity_alignment(
        geo: grid.CellArg,
        alpha_fluid: wp.array[float],
        masks: wp.array[wp.uint32],
        center_sdf: wp.array[float],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        separate_worlds: bool,
        h: float,
        shift: wp.array[wp.vec3],
    ):
        cell = wp.tid()
        s = wp.vec3(0.0)
        # Distances saturate at the query distance (no surface found within it)
        if alpha_fluid[cell] > 0.0 and wp.min(center_sdf[cell], collider.query_max_dist) < _BSPLINE_SUPPORT * h:
            sample = fem.make_free_sample(cell, wp.vec3(0.5))
            center = grid.cell_position(geo, sample)
            environment = grid.cell_environment_index(geo, sample)
            collider_environment = wp.where(separate_worlds, environment, _ALL_COLLIDER_WORLDS)
            local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
            own = masks[cell]
            for axis in range(3):
                lower = axis_mask(
                    geo, local_cell, containing_center, center, _axis_offset(axis, -1), environment,
                    collider_environment, masks, collider, body_q, body_qd, body_q_prev, h,
                )
                upper = axis_mask(
                    geo, local_cell, containing_center, center, _axis_offset(axis, 1), environment,
                    collider_environment, masks, collider, body_q, body_qd, body_q_prev, h,
                )
                # Nearest transition so far, as the distance of its free half box from the centre (cells); half boxes of
                # the rows lie within 1.25 cells
                best = float(_BSPLINE_SUPPORT)
                value = float(0.0)
                for row in range(4):
                    previous = int(-1)
                    for i in range(6):
                        # Half box i of the row: cell offset i // 2 - 1 along the axis, half i % 2 of that cell
                        bits = _half_box_bits(axis, i % 2, row // 2, row % 2)
                        mask = wp.where(i < 2, lower, wp.where(i < 4, own, upper))
                        free = int((mask >> wp.uint32(_half_box_index(bits))) & wp.uint32(1))
                        if previous >= 0 and free != previous:
                            j_free = wp.where(free == 1, i, i - 1)
                            j_blocked = wp.where(free == 1, i - 1, i)
                            distance = wp.abs(0.5 * float(j_free) - 1.25)
                            if distance < best:
                                bits_free = _half_box_bits(axis, j_free % 2, row // 2, row % 2)
                                bits_blocked = _half_box_bits(axis, j_blocked % 2, row // 2, row % 2)
                                free_point = center + h * (
                                    float(j_free // 2 - 1) * _axis_unit(axis) + _half_box_offset(bits_free)
                                )
                                blocked_point = center + h * (
                                    float(j_blocked // 2 - 1) * _axis_unit(axis) + _half_box_offset(bits_blocked)
                                )
                                hit, t = _static_segment_crossing(
                                    free_point, blocked_point, collider_environment, collider, body_q
                                )
                                if hit:
                                    best = distance
                                    # Packed site h/4 from the surface, on the free side: away from the blocked box
                                    toward = wp.where(j_blocked > j_free, 1.0, -1.0)
                                    value = toward * (t / h - _HALF_BOX_HALF_WIDTH)
                        previous = free
                s[axis] = value
        shift[cell] = s

    return capacity_alignment


def make_capacity_kernel(grid):
    """``capacity = 1 - alpha_s`` of the cells holding fluid: midpoint quadrature of the cell B-spline over the free
    half boxes of the 27 neighbours, the half-box points shifted per axis by the lattice alignment
    (:func:`density_measurement.free_kernel_shifted_midpoint_mass`, :func:`make_capacity_alignment_kernel`), one
    block per cell (the lanes take the neighbours in a fixed stride, then a tile reduction: deterministic, no atomics).

    Two passes inside the block. The first adds the neighbours whose free masks are precomputed (allocated) and whose
    same-side view needs no ray (:func:`_same_side_certified`). The second adds the rest (masks of unallocated
    neighbours recomputed, same-side rays) only when the cell is still below its fluid fraction. A cell whose partial
    capacity already reaches ``alpha_f`` skips the second pass, so its stored capacity is a lower bound (the skipped
    terms are non-negative); a cell that ends below ``alpha_f`` skipped no term and has its full capacity.

    The skip is exact for the one-sided residual ``r = max(0, alpha_f - capacity)``: a skipped cell has ``r = 0``
    with the partial or the full capacity. It is not exact for the two-sided residual of an enclosed cell
    (:func:`_density_residual`, labelled after this kernel by :func:`make_enclosed_cell_kernels`): a skipped enclosed
    cell reads ``r = alpha_f - capacity <= 0`` from the partial sum, which under-reads its deficit by the skipped
    terms.
    """
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_func(suffix=grid.name)
    def capacity_term(
        geo: grid.CellArg,
        k: int,
        center: wp.vec3,
        environment: int,
        local_cell: wp.vec3i,
        containing_center: wp.vec3,
        reference: wp.vec3,
        masks: wp.array[wp.uint32],
        center_sdf: wp.array[float],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        separate_worlds: bool,
        h: float,
        shift: wp.vec3,
        second: bool,
    ):
        offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
        relative = wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
        neighbor = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
        collider_environment = wp.where(separate_worlds, environment, _ALL_COLLIDER_WORLDS)
        # Same side: only the free half boxes the cell's fluid reaches without crossing a (thin) wall
        mask = wp.uint32(0)
        neighbor_sdf = float(0.0)
        deferred = bool(True)
        if neighbor >= 0:
            mask = masks[neighbor]
            neighbor_sdf = center_sdf[neighbor]
            deferred = not _same_side_certified(
                mask, center + h * relative, neighbor_sdf, reference, collider.query_max_dist, h
            )
        if deferred != second:
            return 0.0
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
        if mask == wp.uint32(0):
            return 0.0
        return free_kernel_shifted_midpoint_mass(-relative, mask, shift)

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
        shift: wp.array[wp.vec3],
        capacity: wp.array[float],
    ):
        cell, lane = wp.tid()
        fluid = alpha_fluid[cell]
        if fluid <= 0.0:
            if lane == 0:
                capacity[cell] = 0.0
            return
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        center = grid.cell_position(geo, sample)
        environment = grid.cell_environment_index(geo, sample)
        local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
        reference = _fluid_reference(cell, center, alpha_raw, moment)
        lattice_shift = shift[cell]
        part = float(0.0)
        k = lane
        while k < 27:
            part += capacity_term(
                geo, k, center, environment, local_cell, containing_center, reference, masks, center_sdf, collider,
                body_q, body_qd, body_q_prev, separate_worlds, h, lattice_shift, False,
            )
            k += wp.block_dim()
        total = wp.tile_sum(wp.tile(part))
        if wp.tile_extract(total, 0) < fluid:
            rest = float(0.0)
            k = lane
            while k < 27:
                rest += capacity_term(
                    geo, k, center, environment, local_cell, containing_center, reference, masks, center_sdf, collider,
                    body_q, body_qd, body_q_prev, separate_worlds, h, lattice_shift, True,
                )
                k += wp.block_dim()
            total = total + wp.tile_sum(wp.tile(rest))
        wp.tile_store(capacity, total, offset=cell)

    return capacity_kernel


def make_enclosed_cell_kernels(grid):
    """Cells whose quadratic B-spline stencil lies inside the fluid or solids (see :func:`_density_residual`), two passes.

    ``interior_cells`` labels each cell: 1 when it holds fluid, no moving collider surface (body or deformable
    collider) reaches into it, and each of its six face neighbours is allocated and holds fluid or is solid (all its
    half boxes blocked): no face of the cell opens on air; 2 when the cell is solid; 0 otherwise. Static collider
    surfaces may cut interior cells: their capacity is aligned with the packed fluid
    (:func:`make_capacity_alignment_kernel`). ``enclosed_cells``: the cell is interior and every cell of its 27-stencil
    is interior or solid. The B-spline of an enclosed cell then covers only half boxes that a packed fluid fills or
    that are solid: a free surface inside the stencil (whose empty half boxes a packed fluid does not fill) makes the
    stencil reach a cell with a face on air. One thread per cell, no atomics.
    """
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=grid.name)
    def interior_cells(
        geo: grid.CellArg,
        alpha_fluid: wp.array[float],
        masks: wp.array[wp.uint32],
        center_sdf: wp.array[float],
        query_distance: float,
        collider: Collider,
        body_q: wp.array[wp.transform],
        separate_worlds: bool,
        cell_count: int,
        h: float,
        interior: wp.array[int],
    ):
        cell = wp.tid()
        interior[cell] = 0
        if cell >= cell_count:
            return
        if alpha_fluid[cell] <= 0.0:
            # Masks are evaluated in the fluid neighbourhood, so only next to fluid
            if masks[cell] == wp.uint32(0) and center_sdf[cell] < 0.0:
                interior[cell] = 2
            return
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        center = grid.cell_position(geo, sample)
        environment = grid.cell_environment_index(geo, sample)
        # Distances saturate at the query distance (at least the B-spline support, beyond the half diagonal)
        if wp.min(center_sdf[cell], query_distance) <= _HALF_CELL_DIAGONAL * h:
            collider_environment = wp.where(separate_worlds, environment, _ALL_COLLIDER_WORLDS)
            if _moving_surface_near(center, collider_environment, collider, body_q, _HALF_CELL_DIAGONAL * h):
                return
        local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
        for f in range(6):
            neighbor = neighbor_cell(
                geo, local_cell, containing_center, _axis_offset(f // 2, 2 * (f % 2) - 1), environment, h
            )
            if neighbor < 0 or neighbor >= cell_count:
                return
            if alpha_fluid[neighbor] <= 0.0 and masks[neighbor] != wp.uint32(0):
                return
        interior[cell] = 1

    @cache.dynamic_kernel(suffix=grid.name)
    def enclosed_cells(
        geo: grid.CellArg,
        interior: wp.array[int],
        cell_count: int,
        h: float,
        enclosed: wp.array[int],
    ):
        cell = wp.tid()
        enclosed[cell] = 0
        if cell >= cell_count or interior[cell] != 1:
            return
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        center = grid.cell_position(geo, sample)
        environment = grid.cell_environment_index(geo, sample)
        local_cell, containing_center, _found = containing_cell(geo, center, environment, h)
        for k in range(27):
            offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
            neighbor = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
            if neighbor < 0 or neighbor >= cell_count:
                return
            if interior[neighbor] == 0:
                return
        enclosed[cell] = 1

    return interior_cells, enclosed_cells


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


@wp.func
def _density_residual(fluid: float, capacity: float, enclosed: int):
    """Over-density of a cell: ``alpha_f - capacity`` in a cell enclosed by fluid (two-sided: a deficit is a void the
    surrounding fluid fills), ``max(0, alpha_f - capacity)`` elsewhere (a free-surface or wall cell below its capacity
    is not a void: its fluid need not reach the surface or the solid).

    Enclosed (:func:`make_enclosed_cell_kernels`): every cell of the 27-stencil holds fluid, has six face neighbours
    holding fluid and no collider surface reaching into it, so the cell's B-spline covers only half boxes a packed fluid
    fills: its capacity is one and a packed fluid reads one. There the projection moves fluid from over- to
    under-filled cells; one-sided, every excess of the bulk would leave through the free surface and lift the column
    while the voids it came from stay open.
    """
    r = fluid - capacity
    if enclosed == 0:
        r = wp.max(r, 0.0)
    return r


@wp.kernel
def cell_residuals(
    alpha_fluid: wp.array[float],
    capacity: wp.array[float],
    enclosed: wp.array[int],
    cell_world: wp.array[int],
    unknown: wp.array[int],
    face_beta: wp.array2d[float],
    residual: wp.array[float],
    diagonal: wp.array[float],
    world_max_residual: wp.array[float],
    max_residual: wp.array[float],
    reported: wp.array[float],
):
    """Over-density ``r`` (:func:`_density_residual`) and the operator diagonal of unknown cells; per-world maxima
    (order-free ``atomic_max``) and the reported over-density of the cell (summed by a fixed-order reduction, no float
    atomics)."""
    cell = wp.tid()
    residual[cell] = 0.0
    diagonal[cell] = 0.0
    if unknown[cell] == 0:
        return
    d = float(0.0)
    for f in range(6):
        beta = face_beta[cell, f]
        if beta > 0.0:
            d += beta
    r = _density_residual(alpha_fluid[cell], capacity[cell], enclosed[cell])
    residual[cell] = r
    diagonal[cell] = d
    reported[cell] = wp.max(r, 0.0)
    wp.atomic_max(world_max_residual, cell_world[cell], r)
    wp.atomic_max(max_residual, 0, r)


@wp.kernel
def world_residual_bound(
    alpha_fluid: wp.array[float],
    capacity: wp.array[float],
    enclosed: wp.array[int],
    cell_world: wp.array[int],
    keys: wp.array[int],
    values: wp.array[float],
):
    """Records of the per-world bound ``sum max(0, alpha_f - capacity)^2`` over the cells holding fluid (key: world, -1
    for no record); the bound of the CG's initial residual, summed by :class:`SegmentedSum`."""
    cell = wp.tid()
    world = cell_world[cell]
    key = int(-1)
    value = float(0.0)
    if world >= 0 and alpha_fluid[cell] > 0.0:
        r = _density_residual(alpha_fluid[cell], capacity[cell], enclosed[cell])
        if r != 0.0:
            key = world
            value = r * r
    keys[cell] = key
    values[cell] = value


@wp.kernel
def settle_resolved_worlds(
    alpha_fluid: wp.array[float],
    capacity: wp.array[float],
    enclosed: wp.array[int],
    cell_world: wp.array[int],
    world_bound_sq: wp.array[float],
    tolerance_sq: float,
    near: wp.array[int],
    max_residual: wp.array[float],
    reported: wp.array[float],
):
    """Cells of worlds within the tolerance leave the fluid neighbourhood (see ``PhaseFractionIDP._phase_fractions``)."""
    cell = wp.tid()
    world = cell_world[cell]
    if world < 0 or world_bound_sq[world] > tolerance_sq:
        return
    near[cell] = 0
    if alpha_fluid[cell] > 0.0:
        r = _density_residual(alpha_fluid[cell], capacity[cell], enclosed[cell])
        wp.atomic_max(max_residual, 0, r)
        reported[cell] = wp.max(r, 0.0)


@wp.kernel
def reported_residual_keys(reported: wp.array[float], keys: wp.array[int]):
    """Key 0 for the cells whose residual is reported in ``sum_residual`` (one-key fixed-order sum)."""
    cell = wp.tid()
    keys[cell] = wp.where(reported[cell] > 0.0, 0, -1)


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
    component: wp.array[int],
    component_dirichlet: wp.array[int],
    component_unknown_count: wp.array[int],
    component_keys: wp.array[int],
):
    """Per connected component (at its root cell): Dirichlet contact and unknown count (integer ``atomic_max`` /
    ``atomic_add``, exact and order-free), and the record key of the residual sum (root, -1 off the unknowns), summed by
    a fixed-order :class:`SegmentedSum`."""
    cell = wp.tid()
    component_keys[cell] = -1
    if unknown[cell] == 0:
        return
    root = component[cell]
    component_keys[cell] = root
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
    positions[p] = _clip_segment(
        positions[p], target[p], particle_radius[p], collider_environment, collider, body_q
    )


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
# Sub-grid two-sided dynamic thin bodies (pure P0)


def make_two_sided_thin_kernel(pic):
    """Flag dynamic rigid colliders that currently have liquid on both sides of a wall thinner than the collider node
    spacing.

    One thread per particle: active liquid particles within one cell outside a dynamic collider feature thinner than
    ``node_spacing`` probe the opposite side of that same wall using the step's binned ``pic`` cell-particle lists.
    Integer ``atomic_max`` only (zero float atomics, order-independent, CUDA-Graph safe).
    """
    domain = pic.domain
    grid = domain.geometry
    domain_indices = pic._use_domain_element_indices
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=f"twoside_{grid.name}_{domain.name}_{domain_indices}")
    def detect_two_sided_thin_colliders(
        geo: grid.CellArg,
        domain_arg: domain.ElementIndexArg,
        particle_offsets: wp.array[int],
        particle_indices: wp.array[int],
        positions: wp.array[wp.vec3],
        flags: wp.array[wp.int32],
        projection_mask: wp.array[int],
        environments: wp.array[int],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_mass: wp.array[float],
        separate_worlds: bool,
        h: float,
        node_spacing: float,
        two_sided_thin: wp.array[int],
    ):
        p = wp.tid()
        if (flags[p] & newton.ParticleFlags.ACTIVE) == 0:
            return
        if projection_mask:
            if projection_mask[p] == 0:
                return
        x_p = positions[p]
        env = int(0)
        if environments:
            env = environments[p]
        collider_env = wp.where(separate_worlds, env, _ALL_COLLIDER_WORLDS)
        begin, count, shared = _world_collider_range(collider_env, collider)
        for k in range(count):
            cid = _world_collider_id(collider, shared, begin, k)
            if two_sided_thin[cid] != 0:
                continue
            body = collider.collider_body_index[cid]
            if body < 0:
                continue
            if body_mass:
                if body_mass[body] <= 0.0:
                    continue
            X = body_q[body]
            X_inv = wp.transform_inverse(X)
            mesh = collider.collider_mesh[cid]
            winding = collider.collider_winding_number[cid] != 0
            x_loc = wp.transform_point(X_inv, x_p)
            reach = h + collider.collider_max_thickness[cid]
            found, cp, face_n, sign, face, _u, _v = _closest_surface(mesh, x_loc, reach, winding)
            if not found or sign <= 0.0:
                continue
            offset = x_loc - cp
            dist = wp.length(offset)
            if dist >= h:
                continue
            n_face = wp.mesh_eval_face_normal(mesh, face)
            indices = wp.mesh_get(mesh).indices
            points = wp.mesh_get(mesh).points
            c_face = (
                points[indices[face * 3 + 0]]
                + points[indices[face * 3 + 1]]
                + points[indices[face * 3 + 2]]
            ) / 3.0
            cp_in = cp + 1.0e-3 * (c_face - cp)
            mat = _face_material(collider, cid, face)
            t_local = _local_solid_thickness(mesh, cp_in, n_face, node_spacing)
            if t_local + 2.0 * collider.material_thickness[mat] >= node_spacing:
                continue
            c_w = wp.transform_point(X, cp)
            n_w = wp.normalize(wp.transform_vector(X, n_face))
            d0 = t_local + 0.1 * h
            d1 = t_local + 0.75 * h
            hit_opp = bool(False)
            for probe_idx in range(2):
                if hit_opp:
                    break
                x_opp = c_w - wp.where(probe_idx == 0, d0, d1) * n_w
                local_cell, cell_center, ok = containing_cell(geo, x_opp, env, h)
                if not ok:
                    continue
                cell = neighbor_cell(geo, local_cell, cell_center, wp.vec3i(0, 0, 0), env, h)
                qp_cell = cell
                if wp.static(domain_indices):
                    if cell >= 0:
                        qp_cell = domain.element_partition_index(domain_arg, cell)
                if qp_cell >= 0 and qp_cell + 1 < particle_offsets.shape[0]:
                    for entry in range(particle_offsets[qp_cell], particle_offsets[qp_cell + 1]):
                        q = particle_indices[entry]
                        if q < 0 or q == p:
                            continue
                        if (flags[q] & newton.ParticleFlags.ACTIVE) == 0:
                            continue
                        if projection_mask:
                            if projection_mask[q] == 0:
                                continue
                        dx = positions[q] - c_w
                        if wp.dot(dx, n_w) < -t_local and wp.length_sq(dx) < h * h:
                            wp.atomic_max(two_sided_thin, cid, 1)
                            hit_opp = True
                            break

    return detect_two_sided_thin_colliders


def make_subgrid_buoyancy_kernel(pic):
    """Ambient pressure-gradient (Froude-Krylov / Archimedes) impulse on two-sided sub-grid dynamic bodies.

    Evaluates the discrete cell momentum balance directly from the fluid particles in each containing cell:
    ``-dt * grad_h(p_c) = (1 / sum V_q) * sum_{q in c} m_q ((v_out[q] - v_start[q]) - dt * a_ext[q])``.
    Because velocity updates lie in the image of the discrete divergence/gradient operator, this cancels pure-P0
    pressure checkerboard modes while preserving exact Archimedes buoyancy in hydrostatic equilibrium, exact zero in
    free fall or zero gravity, and exact Galilean invariance. Integrates over each thin face's true sub-grid volume
    (``0.5 * A_f * t_eff``, ``t_eff < node_spacing``) into fixed-point ``int64`` ``body_overflow`` (zero float atomics,
    bitwise deterministic, CUDA-Graph safe).
    """
    domain = pic.domain
    grid = domain.geometry
    domain_indices = pic._use_domain_element_indices
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=f"subbuoy_{grid.name}_{domain.name}_{domain_indices}")
    def subgrid_pressure_buoyancy(
        geo: grid.CellArg,
        domain_arg: domain.ElementIndexArg,
        particle_offsets: wp.array[int],
        particle_indices: wp.array[int],
        flags: wp.array[int],
        projection_mask: wp.array[int],
        projection_volumes: wp.array[float],
        particle_mass: wp.array[float],
        particle_inv_mass: wp.array[float],
        particle_world: wp.array[int],
        v_start: wp.array[wp.vec3],
        v_out: wp.array[wp.vec3],
        particle_f: wp.array[wp.vec3],
        gravity: wp.array[wp.vec3],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        two_sided_thin: wp.array[int],
        dyn_face_collider: wp.array[int],
        dyn_face_local: wp.array[int],
        separate_worlds: bool,
        h: float,
        node_spacing: float,
        dt: float,
        body_overflow: wp.array2d[wp.int64],
    ):
        idx = wp.tid()
        cid = dyn_face_collider[idx]
        if two_sided_thin[cid] == 0:
            return
        body = collider.collider_body_index[cid]
        if body < 0:
            return
        mesh = collider.collider_mesh[cid]
        face = dyn_face_local[idx]
        indices = wp.mesh_get(mesh).indices
        points = wp.mesh_get(mesh).points
        v0_loc = points[indices[face * 3 + 0]]
        v1_loc = points[indices[face * 3 + 1]]
        v2_loc = points[indices[face * 3 + 2]]
        e1_loc = v1_loc - v0_loc
        e2_loc = v2_loc - v0_loc
        cross_loc = wp.cross(e1_loc, e2_loc)
        area2 = wp.length(cross_loc)
        if area2 <= 1.0e-12:
            return
        n_loc = cross_loc / area2
        cp_loc = (v0_loc + v1_loc + v2_loc) / 3.0
        t_local = _local_solid_thickness(mesh, cp_loc, n_loc, node_spacing)
        mat = _face_material(collider, cid, face)
        t_eff = t_local + 2.0 * collider.material_thickness[mat]
        if t_eff >= node_spacing or t_eff <= 0.0:
            return

        X = body_q[body]
        v0 = wp.transform_point(X, v0_loc)
        v1 = wp.transform_point(X, v1_loc)
        v2 = wp.transform_point(X, v2_loc)
        e1 = v1 - v0
        e2 = v2 - v0
        n_w = wp.normalize(wp.transform_vector(X, n_loc))
        com_loc = wp.vec3(0.0)
        if body_com:
            com_loc = body_com[body]
        com_w = wp.transform_point(X, com_loc)
        max_e = wp.max(wp.length(e1), wp.max(wp.length(e2), wp.length(v2 - v1)))
        n_sub = wp.clamp(int(wp.ceil(max_e / h)), 1, 6)
        sub_vol = 0.5 * (0.5 * area2 / float(n_sub * n_sub)) * t_eff
        env = int(0)
        if separate_worlds:
            w_id = collider.collider_world[cid]
            if w_id >= 0:
                env = w_id

        j_lin = wp.vec3(0.0)
        j_ang = wp.vec3(0.0)
        inv_n = 1.0 / float(n_sub)
        for ii in range(n_sub):
            for jj in range(n_sub - ii):
                for tri_half in range(2):
                    if tri_half == 1 and ii + jj + 1 >= n_sub:
                        continue
                    bu = (float(ii) + wp.where(tri_half == 0, 1.0 / 3.0, 2.0 / 3.0)) * inv_n
                    bv = (float(jj) + wp.where(tri_half == 0, 1.0 / 3.0, 2.0 / 3.0)) * inv_n
                    x_mid = v0 + bu * e1 + bv * e2 - (0.5 * t_local) * n_w
                    local_cell, cell_center, found = containing_cell(geo, x_mid, env, h)
                    if found:
                        c = neighbor_cell(geo, local_cell, cell_center, wp.vec3i(0, 0, 0), env, h)
                        qp_cell = c
                        if wp.static(domain_indices):
                            if c >= 0:
                                qp_cell = domain.element_partition_index(domain_arg, c)
                        if qp_cell >= 0 and qp_cell + 1 < particle_offsets.shape[0]:
                            sum_dp = wp.vec3(0.0)
                            sum_vol = float(0.0)
                            for entry in range(particle_offsets[qp_cell], particle_offsets[qp_cell + 1]):
                                q = particle_indices[entry]
                                if q < 0:
                                    continue
                                if (flags[q] & newton.ParticleFlags.ACTIVE) == 0:
                                    continue
                                if projection_mask:
                                    if projection_mask[q] == 0:
                                        continue
                                m_q = particle_mass[q]
                                if m_q <= 0.0:
                                    continue
                                accel = wp.vec3(0.0)
                                if gravity:
                                    w_q = int(0)
                                    if particle_world:
                                        w_q = particle_world[q]
                                    if w_q < 0 or w_q >= gravity.shape[0]:
                                        w_q = 0
                                    accel = gravity[w_q]
                                if particle_f:
                                    accel += particle_f[q] * particle_inv_mass[q]
                                sum_dp += m_q * ((v_out[q] - v_start[q]) - dt * accel)
                                sum_vol += projection_volumes[q]
                            if sum_vol > 0.0:
                                dj = (sub_vol / sum_vol) * sum_dp
                                j_lin += dj
                                j_ang += wp.cross(x_mid - com_w, dj)

        if wp.length_sq(j_lin) > 0.0 or wp.length_sq(j_ang) > 0.0:
            for k in range(3):
                wp.atomic_add(body_overflow, body, k, _fixed(j_lin[k]))
                wp.atomic_add(body_overflow, body, k + 3, _fixed(j_ang[k]))

    return subgrid_pressure_buoyancy


@wp.kernel
def apply_buoyancy_to_reference_motion(
    body_q: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_overflow: wp.array2d[wp.int64],
    dt: float,
    body_qd_ref: wp.array[wp.spatial_vector],
    body_q_end: wp.array[wp.transform],
    body_com_end: wp.array[wp.vec3],
):
    """Apply pre-contact sub-grid pressure-gradient impulse to the body's reference velocity and end frame.

    Ensures unilateral push-back acts on the buoyed net motion (gravity + ambient pressure gradient) rather than
    un-buoyed gravity alone, preventing buoyancy/contact double-counting while keeping non-thin bodies bit-exact.
    """
    b = wp.tid()
    qd = wp.spatial_vector()
    if body_qd_in:
        qd = body_qd_in[b]
    j0 = body_overflow[b, 0]
    j1 = body_overflow[b, 1]
    j2 = body_overflow[b, 2]
    j3 = body_overflow[b, 3]
    j4 = body_overflow[b, 4]
    j5 = body_overflow[b, 5]
    if (
        j0 == wp.int64(0)
        and j1 == wp.int64(0)
        and j2 == wp.int64(0)
        and j3 == wp.int64(0)
        and j4 == wp.int64(0)
        and j5 == wp.int64(0)
    ):
        body_qd_ref[b] = qd
        return
    m = body_mass[b]
    if m <= 0.0:
        body_qd_ref[b] = qd
        return
    inv_s = 1.0 / _FIXED_SCALE
    j_lin = wp.vec3(float(j0) * inv_s, float(j1) * inv_s, float(j2) * inv_s)
    j_ang = wp.vec3(float(j3) * inv_s, float(j4) * inv_s, float(j5) * inv_s)
    X_b = body_q[b]
    q0 = wp.transform_get_rotation(X_b)
    R = wp.quat_to_matrix(q0)
    v_c = wp.spatial_top(qd) + j_lin / m
    w = wp.spatial_bottom(qd) + R * (body_inv_inertia[b] * (wp.transpose(R) * j_ang))
    body_qd_ref[b] = wp.spatial_vector(v_c, w)
    com = wp.vec3(0.0)
    if body_com:
        com = body_com[b]
    x_c1 = wp.transform_point(X_b, com) + v_c * dt
    q1 = _quat_integrate(q0, w, dt)
    body_q_end[b] = wp.transform(x_c1 - wp.quat_rotate(q1, com), q1)
    body_com_end[b] = x_c1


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
            self.v_start = wp.zeros(particle_count, dtype=wp.vec3)
            self.body_q_end = wp.empty(body_count, dtype=wp.transform) if body_count > 0 else None
            self.body_com_end = wp.empty(body_count, dtype=wp.vec3) if body_count > 0 else None
            self.body_wall_impulse = (
                wp.zeros(body_count, dtype=wp.spatial_vector) if self.pushback_enabled and body_count > 0 else None
            )
            # Push-back impulse records (per particle, summed per body / vertex in a fixed order) and the fixed-point
            # overflow sums of particles reaching more bodies or faces in one step (see swept_wall_pushback)
            records = self.pushback_enabled and body_count > 0
            self.body_record_key = wp.full(particle_count * _BODY_SLOTS if records else 0, -1, dtype=int)
            self.body_record_value = wp.zeros(particle_count * _BODY_SLOTS if records else 0, dtype=wp.spatial_vector)
            self.body_overflow = wp.zeros((body_count if records else 0, 6), dtype=wp.int64)
            self.impulse_overflow_count = wp.zeros(1, dtype=int)
            self._body_sum = SegmentedSum(wp.spatial_vector, particle_count * _BODY_SLOTS, body_count) if records else None
            self.particle_wall_impulse = None
            self.vertex_record_key = None
            self.vertex_record_value = None
            self.vertex_overflow = None
            self._vertex_sum = None
            # Converged body velocity of the grid solve (push-back wall velocity and end frames)
            self.body_qd_ref = wp.zeros(body_count, dtype=wp.spatial_vector) if body_count > 0 else None
            self._rigid_dq = None
            self._qd_ref_valid = False
            # Mass-split exchanges with dynamic bodies (see split_dynamic_wall_response)
            split = self.pushback_enabled and body_count > 0
            self.split_body = wp.full(particle_count if split else 0, -1, dtype=int)
            self.split_dv = wp.zeros(particle_count if split else 0, dtype=wp.vec3)
            # Per split particle (m_p, m_p |r_p x d_p|^2), summed per body into (contact mass, contact arm)
            self.split_contact = wp.zeros(particle_count if split else 0, dtype=wp.vec2)
            self.contact_moments = wp.zeros(body_count if split else 0, dtype=wp.vec2)
            self._contact_sum = SegmentedSum(wp.vec2, particle_count, body_count) if split else None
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
            self.orphan_count = wp.zeros(1, dtype=int)
            self.bin_keys = wp.zeros(0, dtype=int)

        self.profile: dict | None = None
        """Set to a dict to accumulate synchronized per-stage wall times [ms] (eager steps only)."""

        self.collider_two_sided_thin: wp.array | None = None
        self._dyn_face_collider: wp.array | None = None
        self._dyn_face_local: wp.array | None = None
        self._dyn_face_count = 0
        self._has_dynamic_collider = False
        self._pic_kernels: dict = {}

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
        if self.projection_enabled:
            self._require_bin_buffers(particle_count)
        if self.pushback_enabled:
            self._require_particle_impulse()
        self.refresh_colliders()
        grid = getattr(solver._scratchpad, "grid", None)
        if self.projection_enabled and grid is not None:
            # Persistent grids (fixed, rebuildable sparse) keep these buffers; the first step can then be captured
            self._require_grid_buffers(grid)

    def refresh_colliders(self):
        """Allocate per-collider sub-grid thin-body buffers (host metadata read; call outside graph capture)."""
        mpm_model = self._solver._mpm_model
        collider = mpm_model.collider
        collider_count = int(collider.collider_mesh.shape[0]) if collider.collider_mesh is not None else 0
        body_ids = collider.collider_body_index.numpy() if collider_count > 0 else np.empty(0, dtype=np.int32)
        body_mass = (
            mpm_model.collider_body_mass.numpy()
            if mpm_model.collider_body_mass is not None and mpm_model.collider_body_mass.shape[0] > 0
            else None
        )
        dyn_cids = []
        dyn_face_cids = []
        dyn_face_locals = []
        meshes = getattr(mpm_model, "_collider_meshes", None)
        for cid in range(collider_count):
            bid = int(body_ids[cid])
            if bid >= 0 and (body_mass is None or (bid < len(body_mass) and float(body_mass[bid]) > 0.0)):
                dyn_cids.append(cid)
                if meshes is not None and cid < len(meshes) and meshes[cid] is not None:
                    n_faces = int(meshes[cid].indices.shape[0]) // 3
                    if n_faces > 0:
                        dyn_face_cids.append(np.full(n_faces, cid, dtype=np.int32))
                        dyn_face_locals.append(np.arange(n_faces, dtype=np.int32))
        self._has_dynamic_collider = len(dyn_cids) > 0
        with wp.ScopedDevice(self.device):
            self.collider_two_sided_thin = wp.zeros(max(1, collider_count), dtype=int)
            if dyn_face_cids:
                c_arr = np.concatenate(dyn_face_cids)
                f_arr = np.concatenate(dyn_face_locals)
                self._dyn_face_collider = wp.array(c_arr, dtype=int)
                self._dyn_face_local = wp.array(f_arr, dtype=int)
                self._dyn_face_count = int(len(c_arr))
            else:
                self._dyn_face_collider = None
                self._dyn_face_local = None
                self._dyn_face_count = 0
        collider.collider_two_sided_thin = self._active_two_sided_thin()

    def _active_two_sided_thin(self):
        if self.projection_enabled and self._has_dynamic_collider and self.collider_two_sided_thin is not None:
            return self.collider_two_sided_thin
        return None

    def _pic_kernel_bundle(self, pic):
        key = (pic.domain.geometry.name, pic.domain.name, pic._use_domain_element_indices)
        bundle = self._pic_kernels.get(key)
        if bundle is None:
            bundle = (
                make_two_sided_thin_kernel(pic),
                make_subgrid_buoyancy_kernel(pic),
            )
            self._pic_kernels[key] = bundle
        return bundle

    def detect_two_sided_thin(self, state_in, pic, scratch):
        """Flag dynamic rigid colliders immersed with liquid on both sides of a sub-node-spacing wall."""
        two_sided = self._active_two_sided_thin()
        if two_sided is None:
            return None
        two_sided.zero_()
        solver = self._solver
        mpm_model = solver._mpm_model
        h = mpm_model.voxel_size
        pos_field = getattr(scratch, "collider_position_field", None)
        degree = pos_field.degree if pos_field is not None and pos_field.degree > 0 else 1
        node_spacing = h / float(degree)
        detect_kernel, _buoy = self._pic_kernel_bundle(pic)
        separate = solver._separate_worlds and solver._environment_count > 1
        wp.launch(
            detect_kernel,
            dim=state_in.particle_q.shape[0],
            inputs=[
                pic.domain.geometry.cell_arg_value(self.device),
                pic.domain.element_index_arg_value(self.device),
                pic.cell_particle_offsets,
                pic.cell_particle_indices,
                state_in.particle_q,
                mpm_model.particle_flags,
                self.projection_mask,
                solver._particle_environment if separate else None,
                mpm_model.collider,
                state_in.body_q,
                mpm_model.collider_body_mass,
                separate,
                h,
                node_spacing,
            ],
            outputs=[two_sided],
            device=self.device,
        )
        return two_sided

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

    def _require_bin_buffers(self, particle_count: int):
        """Particles binned by containing cell for the gathered phase fractions (radix sort keys / values hold twice
        the particle count), their lattice offsets, surface distances and the orphan list (host allocation)."""
        with wp.ScopedDevice(self.device):
            self.bin_keys = wp.zeros(2 * particle_count, dtype=int)
            self.bin_index = wp.zeros(2 * particle_count, dtype=int)
            self.bin_frac = wp.zeros(particle_count, dtype=wp.vec3)
            self.bin_surface = wp.zeros(particle_count, dtype=float)
            self.orphan_flag = wp.zeros(particle_count, dtype=int)
            self.orphan_scan = wp.zeros(particle_count, dtype=int)
            self.orphan_list = wp.zeros(particle_count, dtype=int)

    def _require_particle_impulse(self):
        collider = self._solver._mpm_model.collider
        ids = collider.collider_particle_ids
        if ids is not None and ids.shape[0] > 0 and self.particle_wall_impulse is None:
            n = self._solver.model.particle_count
            with wp.ScopedDevice(self.device):
                self.particle_wall_impulse = wp.zeros(n, dtype=wp.vec3)
                self.vertex_record_key = wp.full(3 * n, -1, dtype=int)
                self.vertex_record_value = wp.zeros(3 * n, dtype=wp.vec3)
                self.vertex_overflow = wp.zeros((n, 3), dtype=wp.int64)
                self._vertex_sum = SegmentedSum(wp.vec3, 3 * n, n)

    # -- per step -------------------------------------------------------------------------------------------------

    def snapshot(self, state_in):
        """Positions and velocities at the start of the step (in-place stepping overwrites them during advection)."""
        wp.copy(self.x_start, state_in.particle_q)
        wp.copy(self.v_start, state_in.particle_qd)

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
                self.body_overflow.zero_()
            if self.particle_wall_impulse is not None:
                self.particle_wall_impulse.zero_()
                self.vertex_overflow.zero_()
            self.impulse_overflow_count.zero_()
            self.wall_contact_count.zero_()
            self.pushback_regime_counts.zero_()
            if self.split_body.shape[0] > 0:
                self.split_body.fill_(-1)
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

    def pushback(self, state_in, state_out, dt: float, scratch=None, pic=None):
        """Swept wall push-back of every MPM particle against the colliders of its world."""
        with self._stage("pushback"):
            self._pushback(state_in, state_out, dt, scratch, pic)

    def _pushback(self, state_in, state_out, dt: float, scratch=None, pic=None):
        solver = self._solver
        mpm_model = solver._mpm_model
        two_sided = self._active_two_sided_thin()
        qd_ref = self._reference_qd(state_in)
        if (
            two_sided is not None
            and self.body_wall_impulse is not None
            and self.body_qd_ref is not None
            and self.body_q_end is not None
            and self.body_com_end is not None
            and state_in.body_q is not None
            and mpm_model.collider_body_mass is not None
            and mpm_model.collider_body_inv_inertia is not None
            and self._dyn_face_count > 0
            and scratch is not None
            and pic is not None
            and dt > 0.0
        ):
            _detect, subgrid_pressure_buoyancy = self._pic_kernel_bundle(pic)
            h = mpm_model.voxel_size
            pos_field = getattr(scratch, "collider_position_field", None)
            degree = pos_field.degree if pos_field is not None and pos_field.degree > 0 else 1
            node_spacing = h / float(degree)
            separate = solver._separate_worlds and solver._environment_count > 1
            wp.launch(
                subgrid_pressure_buoyancy,
                dim=self._dyn_face_count,
                inputs=[
                    pic.domain.geometry.cell_arg_value(self.device),
                    pic.domain.element_index_arg_value(self.device),
                    pic.cell_particle_offsets,
                    pic.cell_particle_indices,
                    mpm_model.particle_flags,
                    self.projection_mask,
                    self.projection_volumes,
                    solver.model.particle_mass,
                    solver.model.particle_inv_mass,
                    solver.model.particle_world,
                    self.v_start,
                    state_out.particle_qd,
                    state_in.particle_f,
                    solver.model.gravity,
                    mpm_model.collider,
                    state_in.body_q,
                    mpm_model.collider.body_com,
                    two_sided,
                    self._dyn_face_collider,
                    self._dyn_face_local,
                    separate,
                    h,
                    node_spacing,
                    dt,
                ],
                outputs=[self.body_overflow],
                device=self.device,
            )
            wp.launch(
                apply_buoyancy_to_reference_motion,
                dim=self.body_qd_ref.shape[0],
                inputs=[
                    state_in.body_q,
                    qd_ref,
                    mpm_model.collider.body_com,
                    mpm_model.collider_body_mass,
                    mpm_model.collider_body_inv_inertia,
                    self.body_overflow,
                    dt,
                ],
                outputs=[self.body_qd_ref, self.body_q_end, self.body_com_end],
                device=self.device,
            )
            qd_ref = self.body_qd_ref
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
                qd_ref,
                self.body_com_end,
                mpm_model.collider_body_mass if split else None,
                dt,
                mpm_model.voxel_size,
            ],
            outputs=[
                state_out.particle_q,
                state_out.particle_qd,
                state_out.mpm.particle_qd_grad,
                self.body_record_key if self._body_sum is not None else None,
                self.body_record_value if self._body_sum is not None else None,
                self.vertex_record_key,
                self.vertex_record_value,
                self.body_overflow,
                self.vertex_overflow,
                self.impulse_overflow_count,
                self.wall_contact_count,
                self.pushback_regime_counts,
                self.split_body if split else None,
                self.split_dv if split else None,
                self.split_contact if split else None,
            ],
            device=self.device,
        )
        if split:
            # Contact mass and arm per body (fixed-order sums of the split particles)
            self._contact_sum.reduce(self.split_body, self.split_contact, self.contact_moments)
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
                    self.contact_moments,
                ],
                outputs=[state_out.particle_qd, self.body_record_key, self.body_record_value],
                device=self.device,
            )
        if self._body_sum is not None and self.body_wall_impulse is not None:
            self._body_sum.reduce(self.body_record_key, self.body_record_value, self.body_wall_impulse)
            wp.launch(
                add_fixed_overflow_spatial,
                dim=self.body_wall_impulse.shape[0],
                inputs=[self.body_overflow],
                outputs=[self.body_wall_impulse],
                device=self.device,
            )
        if self._vertex_sum is not None:
            self._vertex_sum.reduce(self.vertex_record_key, self.vertex_record_value, self.particle_wall_impulse)
            wp.launch(
                add_fixed_overflow_vec3,
                dim=self.particle_wall_impulse.shape[0],
                inputs=[self.vertex_overflow],
                outputs=[self.particle_wall_impulse],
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
                self.capacity_shift = wp.zeros(capacity, dtype=wp.vec3)
                self.interior = wp.zeros(capacity, dtype=int)
                self.enclosed = wp.zeros(capacity, dtype=int)
                # Particle slice of every cell (gathered phase fractions), records of the fixed-order cell sums
                self.cell_start = wp.zeros(capacity, dtype=int)
                self.cell_end = wp.zeros(capacity, dtype=int)
                self.cell_keys = wp.zeros(capacity, dtype=int)
                self.cell_values = wp.zeros(capacity, dtype=float)
                self.reported = wp.zeros(capacity, dtype=float)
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
                self.component_unknown_count = wp.zeros(capacity, dtype=int)
                self._cell_sum = SegmentedSum(float, capacity, capacity)
                self._cell_capacity = capacity
            self.world_max_residual = wp.zeros(world_count, dtype=float)
            self.world_bound_sq = wp.zeros(world_count, dtype=float)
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
        # Cell blocks (gathers, capacity): one lane per neighbour cell (a warp); CPU blocks are single threads
        self._capacity_tile = 32 if self.device.is_cuda else 1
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
                    "alignment": make_capacity_alignment_kernel(grid),
                    "enclosed": make_enclosed_cell_kernels(grid),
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
        self.component_unknown_count.zero_()
        wp.launch(
            component_residuals,
            dim=capacity,
            inputs=[self.unknown, self.face_beta, self.face_neighbor, self.component],
            outputs=[self.component_dirichlet, self.component_unknown_count, self.cell_keys],
            device=device,
        )
        # Residual sum of every component at its root: fixed-order keyed sum (no float atomics)
        self._cell_sum.reduce(self.cell_keys, self.residual, self.component_residual_sum, count=capacity)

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
            bin_particles, fluid_gather, same_side_gather = kernels["deposit"]
            cap = self._cell_capacity
            n_particles = positions.shape[0]
            flags = mpm_model.material_particle_flags
            if self.bin_keys.shape[0] < 2 * n_particles:
                self._require_bin_buffers(n_particles)
            # Bin the particles by containing cell: each cell's particles form one slice of the stable sort
            wp.launch(
                bin_particles,
                dim=n_particles,
                inputs=[geo_arg, positions, self.projection_volumes, flags, environments, h, cap],
                outputs=[self.bin_keys, self.bin_index, self.bin_frac, self.orphan_flag],
                device=device,
            )
            wp.utils.radix_sort_pairs(self.bin_keys, self.bin_index, n_particles, end_bit=int(cap).bit_length())
            self.cell_start.zero_()
            self.cell_end.zero_()
            wp.launch(
                segment_bounds,
                dim=n_particles,
                inputs=[self.bin_keys, n_particles, cap],
                outputs=[self.cell_start, self.cell_end],
                device=device,
            )
            wp.utils.array_scan(self.orphan_flag, self.orphan_scan, inclusive=True)
            wp.launch(
                compact_orphans,
                dim=n_particles,
                inputs=[self.orphan_flag, self.orphan_scan, n_particles],
                outputs=[self.orphan_list, self.orphan_count],
                device=device,
            )
            binned = [self.projection_volumes, environments, self.bin_index, self.bin_frac, self.cell_start,
                      self.cell_end, self.orphan_list, self.orphan_count]
            # One block per cell, lanes over the neighbour slices (the per-cell loops alone leave the GPU idle)
            wp.launch(
                fluid_gather,
                dim=(cap, self._capacity_tile),
                inputs=[geo_arg, cell_count, separate, positions, *binned, h],
                outputs=[self.alpha_raw, self.fluid_moment],
                block_dim=self._capacity_tile,
                device=device,
            )
            wp.launch(
                particle_surface_distance,
                dim=n_particles,
                inputs=[positions, self.projection_volumes, flags, environments, collider, body_q_end,
                        2.0 * _STENCIL_REACH * h],
                outputs=[self.bin_surface],
                device=device,
            )
            wp.launch(
                same_side_gather,
                dim=(cap, self._capacity_tile),
                inputs=[geo_arg, cell_count, separate, positions, *binned, self.bin_surface, collider, body_q_end, h,
                        self.alpha_raw, self.fluid_moment],
                outputs=[self.alpha_fluid],
                block_dim=self._capacity_tile,
                device=device,
            )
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
        # Free half-box masks need distances up to the cell half-diagonal, the capacity alignment up to the B-spline
        # support (surfaces farther than that from a cell centre truncate none of its weights)
        collider.query_max_dist = max(old_query_distance, float(_BSPLINE_SUPPORT) * h)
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
            with self._stage("alignment"):
                wp.launch(
                    kernels["alignment"],
                    dim=cell_count,
                    inputs=[geo_arg, self.alpha_fluid, self.masks, self.center_sdf, *collider_inputs],
                    outputs=[self.capacity_shift],
                    device=device,
                )
            with self._stage("capacity"):
                self.capacity.zero_()
                # One block per cell: certified terms first, the ray / unallocated terms only for cells still below
                # their fluid fraction (tile reductions, see make_capacity_kernel)
                wp.launch(
                    kernels["capacity"],
                    dim=(cell_count, self._capacity_tile),
                    inputs=[
                        geo_arg,
                        self.alpha_fluid,
                        self.alpha_raw,
                        self.fluid_moment,
                        self.masks,
                        self.center_sdf,
                        *collider_inputs,
                        self.capacity_shift,
                    ],
                    outputs=[self.capacity],
                    block_dim=self._capacity_tile,
                    device=device,
                )
            with self._stage("enclosed"):
                interior_cells, enclosed_cells = kernels["enclosed"]
                wp.launch(
                    interior_cells,
                    dim=cell_count,
                    inputs=[
                        geo_arg, self.alpha_fluid, self.masks, self.center_sdf, collider.query_max_dist, collider,
                        body_q_end, separate, cell_count, h,
                    ],
                    outputs=[self.interior],
                    device=device,
                )
                wp.launch(
                    enclosed_cells,
                    dim=cell_count,
                    inputs=[geo_arg, self.interior, cell_count, h],
                    outputs=[self.enclosed],
                    device=device,
                )
            self.reported.zero_()
            if settle and self.projection_enabled:
                with self._stage("settle"):
                    wp.launch(
                        world_residual_bound,
                        dim=cell_count,
                        inputs=[self.alpha_fluid, self.capacity, self.enclosed, self.cell_world],
                        outputs=[self.cell_keys, self.cell_values],
                        device=device,
                    )
                    self._cell_sum.reduce(self.cell_keys, self.cell_values, self.world_bound_sq, count=cell_count)
                    wp.launch(
                        settle_resolved_worlds,
                        dim=cell_count,
                        inputs=[
                            self.alpha_fluid,
                            self.capacity,
                            self.enclosed,
                            self.cell_world,
                            self.world_bound_sq,
                            self.tolerance * self.tolerance,
                        ],
                        outputs=[self.near_fluid, self.max_residual, self.reported],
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
            self.world_max_residual.zero_()
            wp.launch(
                cell_residuals,
                dim=cell_count,
                inputs=[
                    self.alpha_fluid,
                    self.capacity,
                    self.enclosed,
                    self.cell_world,
                    self.unknown,
                    self.face_beta,
                ],
                outputs=[
                    self.residual,
                    self.diagonal,
                    self.world_max_residual,
                    self.max_residual,
                    self.reported,
                ],
                device=device,
            )
            # Reported residual sum (diagnostics): one-key fixed-order sum
            wp.launch(reported_residual_keys, dim=cell_count, inputs=[self.reported], outputs=[self.cell_keys],
                      device=device)
            self._cell_sum.reduce(self.cell_keys, self.reported, self.sum_residual, count=cell_count)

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
            # Particles past their register slots (fixed-point overflow sums) / outside the allocated cells (orphans)
            "impulse_overflow_count": self.impulse_overflow_count,
            "orphan_count": self.orphan_count,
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
