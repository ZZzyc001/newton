# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSim v1.1 Step 2 (S2a) CPU tests: float64 NumPy twins of ``implicit_mpm/phase_fraction_idp.py`` (no Warp).

The twins follow the Warp kernels function by function (same names, same formulas, same branch order) so a reviewer
can compare them side by side; collider meshes are replaced by analytic oriented boxes whose ray / closest-point
queries stand in for ``wp.mesh_query_ray`` / ``wp.mesh_query_point`` (one box per collider mesh; the average-normal
sign uses the faces the closest point lies on). The sparse grid is a dense lattice with an ``exists`` mask
(``make_cell_locator`` semantics: missing cells read as -1).

Covered: lattice-packed phase-fraction consistency next to tilted and thin walls and deposit conservation; the
corrected Poisson sign (an over-dense cell spreads outward, div dx = +r); beta = 0 thin walls (zero flux, zero
displacement, no crossing after projection + clip); a push-back compression band is resolved with velocities
untouched; a resting column is not moved (round-off below the one-particle quantum); singular all-Neumann cavities
(zero-mean projection); swept push-back impulse balance under lift + shake + rotation (force and torque); a 1 mm
annular piston gap blocks 4 mm particles, inside points end at r_p, a 3 mm wall crossed in one step is caught;
unallocated neighbours are Dirichlet; the 0.5 h displacement bound; the default tolerance / iteration budget.
"""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

# Some BLAS builds flag spurious floating-point exceptions in small matmuls; results are checked explicitly
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def setUpModule():
    np.seterr(all="ignore")


# Mirrors of the Warp module constants
CLOSEST_POINT_NORMAL_EPSILON = 1.0e-3  # rasterized_collisions._CLOSEST_POINT_NORMAL_EPSILON
FREE_BOX_HALF_DIAGONAL = 0.866026  # density_measurement.free_box_mask literal
HALF_CELL_DIAGONAL = 0.5 * math.sqrt(3.0)  # phase_fraction_idp._HALF_CELL_DIAGONAL
HALF_BOX_REACH = 0.25 * math.sqrt(3.0)  # phase_fraction_idp._HALF_BOX_REACH
SUBFACE_FRACTION = 0.25  # phase_fraction_idp._SUBFACE_FRACTION
MAX_DISPLACEMENT_CELLS = 0.5  # phase_fraction_idp._MAX_DISPLACEMENT_CELLS
CORNER_PASSES = 3  # phase_fraction_idp._CORNER_PASSES
FLOAT32_EPSILON = 1.1920929e-07  # phase_fraction_idp._FLOAT32_EPSILON
INFINITY = 1.0e12


# ---------------------------------------------------------------------------------------------------------------------
# Quaternions (xyzw, Warp convention) and rigid frames


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_from_axis_angle(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    s = math.sin(0.5 * angle)
    return np.array([a[0] * s, a[1] * s, a[2] * s, math.cos(0.5 * angle)])


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Frame:
    """Rigid transform ``x -> R x + t`` (``wp.transform``)."""

    def __init__(self, t=(0.0, 0.0, 0.0), q=(0.0, 0.0, 0.0, 1.0)):
        self.t = np.asarray(t, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
        self.R = quat_to_matrix(self.q)

    def point(self, p):
        return self.R @ p + self.t

    def vector(self, v):
        return self.R @ v

    def inverse_point(self, p):
        return self.R.T @ (p - self.t)


IDENTITY = Frame()


def quat_integrate(q, w, dt):
    """``phase_fraction_idp._quat_integrate``."""
    dq = quat_mul(np.array([w[0], w[1], w[2], 0.0]), q)
    out = q + dq * (0.5 * dt)
    return out / np.linalg.norm(out)


def body_end_frame(X_b: Frame, v_c, w, com, dt):
    """``phase_fraction_idp.body_end_frames`` for one body: end frame and end COM."""
    x_c1 = X_b.point(com) + v_c * dt
    q1 = quat_integrate(X_b.q, w, dt)
    R1 = quat_to_matrix(q1)
    return Frame(x_c1 - R1 @ com, q1), x_c1


# ---------------------------------------------------------------------------------------------------------------------
# Analytic collider (stand-in for one collider mesh)


class Box:
    """Closed oriented box of one collider, in the collider (body) frame."""

    def __init__(self, center, half, q=(0.0, 0.0, 0.0, 1.0), *, body=-1, thickness=0.0, friction=0.0):
        self.c = np.asarray(center, dtype=np.float64)
        self.he = np.asarray(half, dtype=np.float64)
        self.Rb = quat_to_matrix(np.asarray(q, dtype=np.float64) / np.linalg.norm(q))
        self.body = body
        self.thickness = float(thickness)
        self.friction = float(friction)

    def ray(self, start, direction, max_t):
        """``wp.mesh_query_ray``: closest face hit at ``t < max_t``, with the outward normal of the hit face."""
        y0 = self.Rb.T @ (start - self.c)
        d = self.Rb.T @ direction
        t_near, t_far = -math.inf, math.inf
        near_axis = far_axis = -1
        for i in range(3):
            if d[i] == 0.0:
                if abs(y0[i]) > self.he[i]:
                    return False, 0.0, np.zeros(3)
                continue
            t1 = (-self.he[i] - y0[i]) / d[i]
            t2 = (self.he[i] - y0[i]) / d[i]
            lo, hi = min(t1, t2), max(t1, t2)
            if lo > t_near:
                t_near, near_axis = lo, i
            if hi < t_far:
                t_far, far_axis = hi, i
        if t_near > t_far:
            return False, 0.0, np.zeros(3)
        n = np.zeros(3)
        if t_near >= 0.0:
            t = t_near
            n[near_axis] = -math.copysign(1.0, d[near_axis])
        elif t_far >= 0.0:
            t = t_far
            n[far_axis] = math.copysign(1.0, d[far_axis])
        else:
            return False, 0.0, np.zeros(3)
        if t >= max_t:
            return False, 0.0, np.zeros(3)
        return True, t, self.Rb @ n

    def closest(self, x, max_dist=math.inf):
        """``_closest_surface``: closest point, average normal of the faces it lies on, sign of ``x``."""
        y = self.Rb.T @ (x - self.c)
        if np.any(np.abs(y) > self.he):
            cp = np.clip(y, -self.he, self.he)
        else:
            gaps = self.he - np.abs(y)
            i = int(np.argmin(gaps))
            cp = y.copy()
            cp[i] = math.copysign(self.he[i], y[i]) if y[i] != 0.0 else self.he[i]
        on_face = np.abs(cp) == self.he
        n = np.where(on_face, np.sign(cp), 0.0)
        n = n / np.linalg.norm(n)
        cp_w = self.c + self.Rb @ cp
        n_w = self.Rb @ n
        if np.linalg.norm(x - cp_w) >= max_dist:
            return False, cp_w, n_w, 1.0
        sign = 1.0 if np.dot(n_w, x - cp_w) > 0.0 else -1.0
        return True, cp_w, n_w, sign


def collision_sdf(x, placed):
    """``rasterized_collisions.collision_sdf`` distance: min over colliders of signed distance minus thickness."""
    best = INFINITY
    for box, X in placed:
        xl = X.inverse_point(x)
        _found, cp, _n, sign = box.closest(xl)
        best = min(best, np.linalg.norm(xl - cp) * sign - box.thickness)
    return best


# ---------------------------------------------------------------------------------------------------------------------
# Swept push-back (phase_fraction_idp._sweep_surface / swept_wall_pushback / _clip_segment)


def solve_coulomb_isotropic(mu, nor, u):
    """``contact_solver_kernels.solve_coulomb_isotropic``."""
    u = u.copy()
    u_n = float(np.dot(u, nor))
    if u_n < 0.0:
        u -= u_n * nor
        tau = float(np.dot(u, u))
        alpha = mu * u_n
        if tau <= alpha * alpha:
            u = np.zeros(3)
        else:
            u *= 1.0 + mu * u_n / math.sqrt(tau)
    return u


def sweep_tunnel(box: Box, start, end, radius):
    """``_sweep_tunnel``: (a) the segment enters the solid through a face; the end goes back in front of it."""
    corrected = False
    normal = np.zeros(3)
    p = end.copy()
    segment = end - start
    length = float(np.linalg.norm(segment))
    if length > 0.0:
        direction = segment / length
        hit, t, face_normal = box.ray(start, direction, length)
        if hit and np.dot(direction, face_normal) < 0.0:
            p = start + t * direction + (radius + box.thickness) * face_normal
            normal = face_normal
            corrected = True
    return corrected, p, normal


def sweep_proximity(box: Box, start, end, radius, query_distance):
    """``_sweep_proximity``: (b) the end goes to ``radius + thickness`` outside the closest surface."""
    corrected = False
    normal = np.zeros(3)
    p = end.copy()
    reach = max(radius + float(np.linalg.norm(end - start)), query_distance) + box.thickness
    found, closest, surface_normal, sign = box.closest(end, reach)
    if found:
        target = radius + box.thickness
        offset = end - closest
        distance = float(np.linalg.norm(offset))
        if sign < 0.0 or distance < target:
            outward = surface_normal
            if distance >= CLOSEST_POINT_NORMAL_EPSILON:
                outward = offset * (sign / distance)
            p = closest + target * outward
            normal = outward
            corrected = True
    return corrected, p, normal


def sweep_surface(box: Box, start, end, radius, query_distance):
    """``_sweep_surface``: (a) then (b), position only."""
    tunnelled, p, _n0 = sweep_tunnel(box, start, end, radius)
    near, p, _n1 = sweep_proximity(box, start, p, radius, query_distance)
    return tunnelled or near, p


def thin_solid(box: Box, contact, normal, cell):
    """``_thin_solid``: the solid behind the contact (along -normal) ends within one cell."""
    hit, _t, face_normal = box.ray(contact - cell * normal, normal, cell)
    return bool(hit and np.dot(face_normal, normal) < 0.0)


def narrow_gap(contact_world, normal_world, own_box, gap, placed):
    """``_narrow_gap``: a face of the own collider faces the contact within ``gap`` along the normal (ray), or another
    collider comes within ``gap`` of it (closest point); world frame."""
    for box, X in placed:
        local = X.inverse_point(contact_world)
        if box is own_box:
            direction = X.R.T @ normal_world
            hit, _t, face_normal = box.ray(local, direction, gap)
            if hit and np.dot(face_normal, direction) < 0.0:
                return True
        elif box.closest(local, gap)[0]:
            return True
    return False


def subgrid_contact(box: Box, contact, normal, X: Frame, cell, gap, placed):
    """``_subgrid_contact`` (collider frame ``X``)."""
    if thin_solid(box, contact, normal, cell):
        return True
    return narrow_gap(X.point(contact), X.vector(normal), box, gap, placed)


def sweep_proximity_regime(
    box: Box, start, end, radius, query_distance, X: Frame, cell, gap, placed, resolved_radius=0.0
):
    """``_sweep_proximity_regime``: (b) with the sub-grid target ``radius + thickness`` or the grid-resolved target
    ``resolved_radius + thickness`` (penetration removal only; ``resolved_radius`` = ``radius`` for density-projected
    particles, zero otherwise)."""
    corrected, subgrid = False, True
    normal = np.zeros(3)
    p = end.copy()
    reach = max(radius + float(np.linalg.norm(end - start)), query_distance) + box.thickness
    found, closest, surface_normal, sign = box.closest(end, reach)
    if found:
        offset = end - closest
        distance = float(np.linalg.norm(offset))
        if sign < 0.0 or distance < radius + box.thickness:
            outward = surface_normal
            if distance >= CLOSEST_POINT_NORMAL_EPSILON:
                outward = offset * (sign / distance)
            subgrid = subgrid_contact(box, closest, outward, X, cell, gap, placed)
            target = (radius if subgrid else resolved_radius) + box.thickness
            if sign < 0.0 or distance < target:
                p = closest + target * outward
                normal = outward
                corrected = True
    return corrected, p, normal, subgrid


def swept_wall_pushback(
    x_start,
    positions,
    velocities,
    vel_grads,
    masses,
    radii,
    boxes,
    body_q,
    body_q_end,
    body_qd,
    body_com_end,
    dt,
    query_distance,
    cell=None,
    projected=None,
):
    """``swept_wall_pushback`` (rigid and static colliders), in its two regimes.

    ``projected``: density-projected particles (the IDP mask), which keep ``r_p`` off thick walls too (grid-resolved
    standoff ``r_p + thickness``, still position only); the others go onto the offset surface. Returns the particle
    state, body impulses, one record per booking and the correction counts
    [tunnel, sub-grid proximity, grid-resolved penetration].
    """
    cell = H if cell is None else cell
    placed_end = [(box, body_q_end[box.body] if box.body >= 0 else IDENTITY) for box in boxes]
    counts = [0, 0, 0]
    x_out = positions.copy()
    v_out = velocities.copy()
    g_out = vel_grads.copy()
    body_impulse = {}
    records = []
    for i in range(x_out.shape[0]):
        if masses[i] == 0.0:
            continue
        x0 = x_start[i]
        x = x_out[i].copy()
        v = v_out[i].copy()
        vel_grad = g_out[i].copy()
        gap = 2.0 * radii[i] * (1.0 + 2.0 * FLOAT32_EPSILON)
        resolved_radius = radii[i] if projected is not None and projected[i] else 0.0
        for _sweep in range(CORNER_PASSES):
            moved = False
            for box in boxes:
                body = box.body
                X_s = body_q[body] if body >= 0 else IDENTITY
                X_e = body_q_end[body] if body >= 0 else IDENTITY
                start = X_s.inverse_point(x0)
                # (a) tunnelling, then (b) proximity: each correction is answered and booked on its own normal
                for stage in range(2):
                    end = X_e.inverse_point(x)
                    subgrid = True
                    if stage == 0:
                        corrected, p, normal = sweep_tunnel(box, start, end, radii[i])
                        if corrected:
                            entry = p - (radii[i] + box.thickness) * normal
                            if not subgrid_contact(box, entry, normal, X_e, cell, gap, placed_end):
                                # A crossing that does not leave the solid again is a grid-resolved penetration:
                                # removed back through its entry face onto the offset surface, position only
                                motion = (end - start) / np.linalg.norm(end - start)
                                back_length = float(np.linalg.norm(end - entry))
                                passed = False
                                if back_length > 0.0:
                                    hit, _t, exit_normal = box.ray(end, -motion, back_length)
                                    passed = bool(hit and np.dot(exit_normal, motion) > 0.0)
                                if not passed:
                                    p = entry + (resolved_radius + box.thickness) * normal
                                    subgrid = False
                    else:
                        corrected, p, normal, subgrid = sweep_proximity_regime(
                            box, start, end, radii[i], query_distance, X_e, cell, gap, placed_end, resolved_radius
                        )
                    if not corrected:
                        continue
                    moved = True
                    x = X_e.point(p)
                    if not subgrid:
                        # Grid-resolved: position only, the native contact carries the momentum exchange
                        counts[2] += 1
                        continue
                    counts[stage] += 1
                    normal = X_e.vector(normal)
                    wall_velocity = np.zeros(3)
                    arm_origin = np.zeros(3)
                    if body >= 0:
                        arm_origin = body_com_end[body]
                        wall_velocity = body_qd[body][:3] + np.cross(body_qd[body][3:], x - arm_origin)
                    relative = v - wall_velocity
                    dv = solve_coulomb_isotropic(box.friction, normal, relative) - relative
                    if np.dot(dv, dv) > 0.0:
                        v = v + dv
                        vel_grad = 0.5 * (vel_grad - vel_grad.T)
                        impulse = -masses[i] * dv
                        if body >= 0:
                            acc = body_impulse.setdefault(body, np.zeros(6))
                            acc[:3] += impulse
                            acc[3:] += np.cross(x - arm_origin, impulse)
                        records.append((i, body, x.copy(), masses[i] * dv, arm_origin.copy()))
            if not moved:
                break
        x_out[i], v_out[i], g_out[i] = x, v, vel_grad
    return x_out, v_out, g_out, body_impulse, records, counts


def clip_segment(start, end, radius, placed, query_distance):
    """``_clip_segment``: position-only clip against colliders in their end frames."""
    p = end.copy()
    for _sweep in range(CORNER_PASSES):
        moved = False
        for box, X in placed:
            corrected, p_local = sweep_surface(box, X.inverse_point(start), X.inverse_point(p), radius, query_distance)
            if corrected:
                p = X.point(p_local)
                moved = True
        if not moved:
            break
    return p


# ---------------------------------------------------------------------------------------------------------------------
# Grid (make_cell_locator semantics) and phase fractions


def quadratic_bspline(x):
    x = abs(x)
    if x < 0.5:
        return 0.75 - x * x
    if x < 1.5:
        return 0.5 * (1.5 - x) * (1.5 - x)
    return 0.0


class TwinGrid:
    """Cells of a lattice, some of them allocated (``exists``); missing cells read as -1 like sparse grids."""

    def __init__(self, origin, h, res, exists=None):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.h = float(h)
        self.res = np.asarray(res, dtype=int)
        self.count = int(np.prod(self.res))
        self.exists = np.ones(self.count, dtype=bool) if exists is None else np.asarray(exists, dtype=bool)

    def flat(self, ijk):
        i, j, k = (int(v) for v in ijk)
        if min(i, j, k) < 0 or i >= self.res[0] or j >= self.res[1] or k >= self.res[2]:
            return -1
        c = (i * self.res[1] + j) * self.res[2] + k
        return c if self.exists[c] else -1

    def ijk(self, c):
        k = c % self.res[2]
        j = (c // self.res[2]) % self.res[1]
        i = c // (self.res[1] * self.res[2])
        return np.array([i, j, k])

    def center(self, c):
        return self.origin + self.h * (self.ijk(c) + 0.5)

    def containing_cell(self, x):
        ijk = np.floor((x - self.origin) / self.h).astype(int)
        return ijk, self.origin + self.h * (ijk + 0.5)

    def neighbor(self, local_cell, offset):
        return self.flat(np.asarray(local_cell) + np.asarray(offset))

    def cells(self):
        return [c for c in range(self.count) if self.exists[c]]


def half_box_bits_of_index(k):
    return np.array([k // 4, (k // 2) % 2, k % 2])


def half_box_offset(bits):
    """``_half_box_offset``: half-box centre relative to its cell centre, in cells (+-1/4)."""
    return 0.5 * (np.asarray(bits, dtype=np.float64) - 0.5)


def free_box_mask(center, placed, h):
    """``density_measurement.free_box_mask``."""
    sdf = collision_sdf(center, placed)
    if sdf > FREE_BOX_HALF_DIAGONAL * h:
        return 255
    if sdf < -FREE_BOX_HALF_DIAGONAL * h:
        return 0
    mask = 0
    for k in range(8):
        q = half_box_bits_of_index(k) - 0.5
        if collision_sdf(center + 0.5 * h * q, placed) >= 0.0:
            mask |= 1 << k
    return mask


def free_half_boxes(center, placed, h):
    """``phase_fraction_idp._free_half_boxes``: the bits of ``free_box_mask`` with the early-out at the half-box reach."""
    sdf = collision_sdf(center, placed)
    if sdf > HALF_BOX_REACH * h:
        return 255
    if sdf < -HALF_BOX_REACH * h:
        return 0
    mask = 0
    for k in range(8):
        q = half_box_bits_of_index(k) - 0.5
        if collision_sdf(center + 0.5 * h * q, placed) >= 0.0:
            mask |= 1 << k
    return mask


def free_box_masks(grid, placed):
    masks = np.zeros(grid.count, dtype=np.int64)
    for c in grid.cells():
        masks[c] = free_half_boxes(grid.center(c), placed, grid.h)
    return masks


def grid_volume(grid, positions, volumes):
    """``density_measurement.make_grid_volume_kernel``: quadratic B-spline deposit, cell volume fractions."""
    h = grid.h
    out = np.zeros(grid.count)
    for p, x in enumerate(positions):
        vol = volumes[p]
        if vol == 0.0:
            continue
        local_cell, center = grid.containing_cell(x)
        for k in range(27):
            offset = np.array([k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1])
            q = (x - center) / h - offset
            weight = quadratic_bspline(q[0]) * quadratic_bspline(q[1]) * quadratic_bspline(q[2])
            if weight > 0.0:
                cell = grid.neighbor(local_cell, offset)
                if cell >= 0:
                    out[cell] += weight * vol / (h * h * h)
    return out


def free_kernel_midpoint_mass(offset, mask):
    """``density_measurement.free_kernel_midpoint_mass``."""
    mass = 0.0
    for k in range(8):
        if mask & (1 << k):
            center = np.where(half_box_bits_of_index(k) == 0, -0.5, 0.0) + 0.25
            mass += (
                0.125
                * quadratic_bspline(center[0] - offset[0])
                * quadratic_bspline(center[1] - offset[1])
                * quadratic_bspline(center[2] - offset[2])
            )
    return mass


def free_kernel_exact_mass(offset, mask):
    """``density_measurement.free_kernel_mass`` (grid kernel): exact B-spline integrals over the free half boxes."""

    def antiderivative(x):
        if x <= -1.5:
            return 0.0
        if x <= -0.5:
            return (x + 1.5) ** 3 / 6.0
        if x <= 0.5:
            return 1.0 / 6.0 + 0.75 * (x + 0.5) - (x**3 + 0.125) / 3.0
        if x <= 1.5:
            return 1.0 - (1.5 - x) ** 3 / 6.0
        return 1.0

    mass = 0.0
    for k in range(8):
        if mask & (1 << k):
            lo = np.where(half_box_bits_of_index(k) == 0, -0.5, 0.0)
            w = 1.0
            for d in range(3):
                w *= antiderivative(offset[d] - lo[d]) - antiderivative(offset[d] - lo[d] - 0.5)
            mass += w
    return mass


def grid_capacity(grid, masks, placed, mass_fn=free_kernel_midpoint_mass):
    """``phase_fraction_idp.make_capacity_kernel`` (or the exact variant of ``density_measurement``)."""
    h = grid.h
    out = np.zeros(grid.count)
    for c in grid.cells():
        center = grid.center(c)
        local_cell, _ = grid.containing_cell(center)
        mass = 0.0
        for k in range(27):
            offset = np.array([k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1])
            neighbor = grid.neighbor(local_cell, offset)
            if neighbor >= 0:
                mask = int(masks[neighbor])
            else:
                mask = free_half_boxes(center + h * offset, placed, h)
            mass += mass_fn(-offset.astype(np.float64), mask)
        out[c] = mass
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Face openness, classification, projection system (phase_fraction_idp kernels)


def axis_offset(axis, step):
    return np.array([step if axis == 0 else 0, step if axis == 1 else 0, step if axis == 2 else 0])


def half_box_bits(axis, along, tangent_0, tangent_1):
    """``_half_box_bits``."""
    t0 = (axis + 1) % 3
    return np.array([along if d == axis else (tangent_0 if d == t0 else tangent_1) for d in range(3)])


def half_box_index(bits):
    return int(bits[0] * 4 + bits[1] * 2 + bits[2])


def segment_blocked(a, b, placed):
    """``_segment_blocked``."""
    segment = b - a
    length = float(np.linalg.norm(segment))
    if length == 0.0:
        return False
    direction = segment / length
    for box, X in placed:
        hit, _t, _n = box.ray(X.inverse_point(a), X.R.T @ direction, length)
        if hit:
            return True
    return False


def face_openness(grid, masks, placed):
    """``make_face_openness_kernel`` followed by ``symmetric_faces``."""
    h = grid.h
    face_beta = np.zeros((grid.count, 6))
    face_neighbor = -np.ones((grid.count, 6), dtype=int)
    face_cut = np.zeros(grid.count, dtype=int)
    cell_world = -np.ones(grid.count, dtype=int)
    for cell in grid.cells():
        center = grid.center(cell)
        cell_world[cell] = 0
        local_cell, _ = grid.containing_cell(center)
        mask = int(masks[cell])
        far = collision_sdf(center, placed) > HALF_CELL_DIAGONAL * h
        cut_bits = 0
        for f in range(6):
            axis = f // 2
            positive = f % 2 == 0
            offset = axis_offset(axis, 1 if positive else -1)
            neighbor = grid.neighbor(local_cell, offset)
            face_neighbor[cell, f] = neighbor
            if positive or neighbor < 0:
                neighbor_center = center + h * offset
                neighbor_mask = int(masks[neighbor]) if neighbor >= 0 else free_half_boxes(neighbor_center, placed, h)
                open_count = 0
                for j in range(4):
                    own_bits = half_box_bits(axis, 1 if positive else 0, j // 2, j % 2)
                    other_bits = half_box_bits(axis, 0 if positive else 1, j // 2, j % 2)
                    if (mask >> half_box_index(own_bits)) & 1 and (neighbor_mask >> half_box_index(other_bits)) & 1:
                        if far:
                            open_count += 1
                        else:
                            own_point = center + h * half_box_offset(own_bits)
                            other_point = neighbor_center + h * half_box_offset(other_bits)
                            lower, upper = (own_point, other_point) if positive else (other_point, own_point)
                            if segment_blocked(lower, upper, placed):
                                cut_bits |= 1 << f
                            else:
                                open_count += 1
                face_beta[cell, f] = open_count * SUBFACE_FRACTION
        face_cut[cell] = cut_bits
    cell_cut = np.zeros(grid.count, dtype=int)
    for cell in grid.cells():
        cut = face_cut[cell]
        for axis in range(3):
            neighbor = face_neighbor[cell, 2 * axis + 1]
            if neighbor >= 0:
                face_beta[cell, 2 * axis + 1] = face_beta[neighbor, 2 * axis]
                if (face_cut[neighbor] >> (2 * axis)) & 1:
                    cut |= 1 << (2 * axis + 1)
        cell_cut[cell] = 1 if cut else 0
    return cell_world, face_beta, face_neighbor, cell_cut


def unknown_components(unknown, face_beta, face_neighbor):
    """``component_init`` / ``component_propagate`` / ``component_residuals``: connected components of the unknowns over the open faces
    (label = smallest cell index) and, per component root, whether it touches a Dirichlet face."""
    count = unknown.shape[0]
    label = np.where(unknown != 0, np.arange(count), -1)
    changed = True
    while changed:
        changed = False
        for c in np.nonzero(unknown)[0]:
            for f in range(6):
                n = face_neighbor[c, f]
                if face_beta[c, f] > 0.0 and n >= 0 and unknown[n] != 0 and label[n] < label[c]:
                    label[c] = label[n]
                    changed = True
    dirichlet = {}
    for c in np.nonzero(unknown)[0]:
        touches = any(
            face_beta[c, f] > 0.0 and (face_neighbor[c, f] < 0 or unknown[face_neighbor[c, f]] == 0) for f in range(6)
        )
        dirichlet[int(label[c])] = dirichlet.get(int(label[c]), False) or touches
    return label, dirichlet


def classify_and_residuals(alpha, capacity, cell_world, face_beta, face_neighbor):
    """``classify_cells`` + ``cell_residuals`` + ``assemble_projection_system`` (one world)."""
    count = alpha.shape[0]
    unknown = np.array(
        [1 if cell_world[c] >= 0 and alpha[c] > 0.0 and np.any(face_beta[c] > 0.0) else 0 for c in range(count)]
    )
    residual = np.zeros(count)
    diagonal = np.zeros(count)
    world_dirichlet = 0
    for c in range(count):
        if unknown[c] == 0:
            continue
        residual[c] = max(alpha[c] - capacity[c], 0.0)
        for f in range(6):
            beta = face_beta[c, f]
            if beta > 0.0:
                diagonal[c] += beta
                neighbor = face_neighbor[c, f]
                if neighbor < 0 or unknown[neighbor] == 0:
                    world_dirichlet = 1
    rhs = residual.copy()
    unknown_cells = unknown != 0
    # Zero mean on every connected component that touches no Dirichlet face (the kernel of the operator)
    component, component_dirichlet = unknown_components(unknown, face_beta, face_neighbor)
    for root, dirichlet in component_dirichlet.items():
        if not dirichlet:
            members = component == root
            rhs[members] -= residual[members].sum() / members.sum()
    inverse_diagonal = np.ones(count)
    inverse_diagonal[unknown_cells] = 1.0 / diagonal[unknown_cells]
    return unknown, residual, diagonal, world_dirichlet, rhs, inverse_diagonal


def projection_matvec(x, unknown, face_beta, face_neighbor):
    """``projection_matvec`` (alpha = 1, beta = 0)."""
    z = x.copy()
    for c in np.nonzero(unknown)[0]:
        ax = 0.0
        for f in range(6):
            beta = face_beta[c, f]
            if beta > 0.0:
                neighbor = face_neighbor[c, f]
                neighbor_value = x[neighbor] if neighbor >= 0 and unknown[neighbor] != 0 else 0.0
                ax += beta * (x[c] - neighbor_value)
        z[c] = ax
    return z


def projection_matrix(unknown, face_beta, face_neighbor):
    """Assembled ``projection_matvec`` (identity rows off the unknowns)."""
    n = unknown.shape[0]
    A = np.eye(n)
    for c in np.nonzero(unknown)[0]:
        A[c, c] = 0.0
        for f in range(6):
            beta = face_beta[c, f]
            if beta > 0.0:
                A[c, c] += beta
                neighbor = face_neighbor[c, f]
                if neighbor >= 0 and unknown[neighbor] != 0:
                    A[c, neighbor] -= beta
    return A


def jacobi_cg(matvec, b, inverse_diagonal, atol, maxiter):
    """``warp.optim.linear.cg`` with ``tol = 0``, ``check_every = 0`` (updates freeze once ``|r|^2 <= atol^2``)."""
    x = np.zeros_like(b)
    atol_sq = atol * atol
    r = b - matvec(x)
    z = inverse_diagonal * r
    p = z.copy()
    rz_new = float(r @ z)
    r_norm_sq = float(r @ r)
    iterations = 0
    for _ in range(maxiter):
        if r_norm_sq <= atol_sq:  # the captured loop stops; the eager loop keeps alpha = beta = 0
            break
        rz_old = rz_new
        Ap = matvec(p)
        alpha = rz_old / float(p @ Ap) if r_norm_sq > atol_sq else 0.0
        x = x + alpha * p
        r = r - alpha * Ap
        z = inverse_diagonal * r
        rz_new = float(r @ z)
        r_norm_sq = float(r @ r)
        beta = rz_new / rz_old if r_norm_sq > atol_sq else 0.0
        p = z + beta * p
        iterations += 1
    return x, r_norm_sq, iterations


def face_displacements(solution, unknown, face_beta, face_neighbor, h):
    """``face_displacements``: ``g = -beta h (phi_upper - phi_lower)`` along +e_a."""
    count = solution.shape[0]
    disp = np.zeros((count, 6))
    for c in range(count):
        phi = solution[c] if unknown[c] != 0 else 0.0
        for f in range(6):
            neighbor = face_neighbor[c, f]
            neighbor_phi = solution[neighbor] if neighbor >= 0 and unknown[neighbor] != 0 else 0.0
            gradient = neighbor_phi - phi if f % 2 == 0 else phi - neighbor_phi
            disp[c, f] = -face_beta[c, f] * h * gradient
    return disp


def face_value(grid, local_cell, offset, axis, displacement):
    """``face_value``: plus face of the cell at ``offset``, else minus face of the cell above, else zero."""
    cell = grid.neighbor(local_cell, offset)
    if cell >= 0:
        return displacement[cell, 2 * axis]
    upper = grid.neighbor(local_cell, offset + axis_offset(axis, 1))
    if upper >= 0:
        return displacement[upper, 2 * axis + 1]
    return 0.0


def particle_displacement(grid, positions, mask, radii, displacement, placed):
    query_distance = 0.0  # valid (pushed back) start points: no deep-inside search (clip_displacements)
    """``particle_displacement``: staggered trilinear interpolation, 0.5 h clamp, position-only clip."""
    h = grid.h
    out = positions.copy()
    raw = np.zeros_like(positions)
    clamped = 0
    for p, x in enumerate(positions):
        if mask[p] == 0:
            continue
        local_cell, center = grid.containing_cell(x)
        t = (x - center) / h
        dx = np.zeros(3)
        for axis in range(3):
            ta = t - 0.5 * axis_offset(axis, 1)
            base = np.floor(ta).astype(int)
            value = 0.0
            for k in range(8):
                corner = base + np.array([k // 4, (k // 2) % 2, k % 2])
                weight = 1.0
                for d in range(3):
                    weight *= max(1.0 - abs(ta[d] - corner[d]), 0.0)
                if weight > 0.0:
                    value += weight * face_value(grid, local_cell, corner, axis, displacement)
            dx[axis] = value
        raw[p] = dx
        length = float(np.linalg.norm(dx))
        if length == 0.0:
            continue
        max_displacement = MAX_DISPLACEMENT_CELLS * h
        if length > max_displacement:
            dx *= max_displacement / length
            clamped += 1
        out[p] = clip_segment(x, x + dx, radii[p], placed, query_distance)
    return out, raw, clamped


def phase_fractions(grid, positions, volumes, placed):
    masks = free_box_masks(grid, placed)
    alpha = grid_volume(grid, positions, volumes)
    capacity = grid_capacity(grid, masks, placed)
    return masks, alpha, capacity


def project(grid, positions, volumes, radii, placed, *, tolerance, max_iterations, direct=False):
    """``PhaseFractionIDP.project`` on one world: returns the new positions and every intermediate."""
    masks, alpha, capacity = phase_fractions(grid, positions, volumes, placed)
    cell_world, face_beta, face_neighbor, cell_cut = face_openness(grid, masks, placed)
    unknown, residual, diagonal, world_dirichlet, rhs, inverse_diagonal = classify_and_residuals(
        alpha, capacity, cell_world, face_beta, face_neighbor
    )

    def matvec(x):
        return projection_matvec(x, unknown, face_beta, face_neighbor)

    if direct:
        A = projection_matrix(unknown, face_beta, face_neighbor)
        solution = np.linalg.lstsq(A, rhs, rcond=None)[0]
        residual_sq, iterations = float(np.sum((A @ solution - rhs) ** 2)), -1
    else:
        solution, residual_sq, iterations = jacobi_cg(matvec, rhs, inverse_diagonal, tolerance, max_iterations)
    displacement = face_displacements(solution, unknown, face_beta, face_neighbor, grid.h)
    mask = (np.asarray(volumes) > 0.0).astype(int)
    new_positions, raw, clamped = particle_displacement(grid, positions, mask, radii, displacement, placed)
    return new_positions, {
        "masks": masks,
        "alpha": alpha,
        "capacity": capacity,
        "face_beta": face_beta,
        "face_neighbor": face_neighbor,
        "cell_cut": cell_cut,
        "unknown": unknown,
        "residual": residual,
        "diagonal": diagonal,
        "world_dirichlet": world_dirichlet,
        "rhs": rhs,
        "solution": solution,
        "residual_sq": residual_sq,
        "iterations": iterations,
        "displacement": displacement,
        "raw": raw,
        "clamped": clamped,
        "matvec": matvec,
    }


def projection_budget(positions, volumes, voxel_size):
    """``phase_fraction_idp.projection_budget`` (one world)."""
    selected = np.asarray(volumes) > 0.0
    q = float(np.min(np.asarray(volumes)[selected])) / voxel_size**3
    points = np.asarray(positions)[selected]
    extent = float(np.max(np.max(points, axis=0) - np.min(points, axis=0)))
    cells = max(extent / voxel_size, 1.0)
    reduction = math.log(2.0 / q)
    return q, (max(1, math.ceil(cells / math.pi * reduction)) if reduction > 0.0 else 1)


def lattice_points(grid, placed, region_lo, region_hi):
    """Half-box centres (spacing h/2) of the free half boxes of the cells with lattice index in [lo, hi)."""
    pts = []
    for c in grid.cells():
        ijk = grid.ijk(c)
        if np.any(ijk < region_lo) or np.any(ijk >= region_hi):
            continue
        center = grid.center(c)
        for k in range(8):
            x = center + grid.h * half_box_offset(half_box_bits_of_index(k))
            if collision_sdf(x, placed) >= 0.0:
                pts.append(x)
    return np.array(pts)


# ---------------------------------------------------------------------------------------------------------------------
# Tests

H = 0.02  # voxel size
R_P = 0.25 * H  # particle radius of lattice seeding at spacing h/2
V_P = (0.5 * H) ** 3  # particle volume 8 r^3
Q = V_P / H**3  # one-particle volume-fraction quantum (1/8)
QUERY = math.sqrt(3.0) * H


def static(*boxes):
    return [(box, IDENTITY) for box in boxes]


def wall_box(lo, hi, **kw):
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    return Box(0.5 * (lo + hi), 0.5 * (hi - lo), **kw)


class TestPhaseFractionConsistency(unittest.TestCase):
    def test_lattice_packed_fluid_reads_capacity_next_to_tilted_and_thin_walls(self):
        grid = TwinGrid((0.0, 0.0, 0.0), H, (10, 10, 10))
        tilted = Box((0.1, 0.1, 0.085), (0.03, 0.018, 0.022), quat_from_axis_angle((1.0, 1.0, 0.3), 0.5))
        slab = Box((0.1, 0.1, 0.1), (0.0015, 0.2, 0.2), quat_from_axis_angle((0.2, 1.0, 0.1), 0.35))
        placed = static(tilted, slab)
        pts = lattice_points(grid, placed, 2, 8)
        volumes = np.full(len(pts), V_P)
        masks, alpha, capacity = phase_fractions(grid, pts, volumes, placed)
        interior = [c for c in grid.cells() if np.all(grid.ijk(c) >= 3) and np.all(grid.ijk(c) < 7)]
        partial = [c for c in interior if masks[c] != 255 or capacity[c] < 1.0 - 1.0e-9]
        self.assertGreater(len(partial), 20, "the walls must cut many cells")
        err = max(abs(alpha[c] - capacity[c]) for c in interior)
        self.assertLess(err, 1.0e-6)
        # Total deposit conservation (every stencil inside the grid)
        self.assertAlmostEqual(alpha.sum() * H**3 / (len(pts) * V_P), 1.0, delta=1.0e-12)
        # Free cells hold exactly one (partition of unity on the half-cell lattice)
        inner = [c for c in grid.cells() if np.all(grid.ijk(c) >= 1) and np.all(grid.ijk(c) < 9)]
        free = [
            c
            for c in inner
            if all(
                masks[grid.neighbor(grid.ijk(c), np.array([k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1]))] == 255
                for k in range(27)
            )
        ]
        self.assertTrue(free)
        self.assertLess(max(abs(capacity[c] - 1.0) for c in free), 1.0e-12)
        # The exact half-box integrals do not match the lattice deposit at walls (f''/192 per half box)
        exact = grid_capacity(grid, masks, placed, mass_fn=free_kernel_exact_mass)
        self.assertGreater(max(abs(alpha[c] - exact[c]) for c in partial), 1.0e-3)

    def test_exact_capacity_misses_the_lattice_deposit_by_one_96th_at_a_face_wall(self):
        # Cell at the origin, solid beyond its +x face: the 27 neighbours with offset +1 along x are blocked
        totals = {}
        for name, mass_fn in (("midpoint", free_kernel_midpoint_mass), ("exact", free_kernel_exact_mass)):
            total = 0.0
            for k in range(27):
                offset = np.array([k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1])
                total += mass_fn(-offset.astype(np.float64), 0 if offset[0] == 1 else 255)
            totals[name] = total
        self.assertAlmostEqual(totals["midpoint"], 0.84375, delta=1.0e-14)  # the lattice deposit
        self.assertAlmostEqual(totals["midpoint"] - totals["exact"], 1.0 / 96.0, delta=1.0e-14)


class TestProjection(unittest.TestCase):
    def test_overdense_cell_spreads_outward(self):
        grid = TwinGrid((0.0, 0.0, 0.0), H, (8, 8, 8))
        pts = lattice_points(grid, [], 2, 6)
        rng = np.random.default_rng(1)
        center_cell = grid.flat((3, 3, 3))
        center = grid.center(center_cell)
        extra = center + (rng.random((8, 3)) - 0.5) * 0.6 * H
        pts = np.vstack([pts, extra])
        volumes = np.full(len(pts), V_P)
        new, d = project(grid, pts, volumes, np.full(len(pts), R_P), [], tolerance=Q, max_iterations=0, direct=True)
        self.assertGreater(d["rhs"][center_cell], 0.0)
        g = d["displacement"]
        self.assertTrue(np.all(g[center_cell, 0::2] > 0.0) and np.all(g[center_cell, 1::2] < 0.0))
        # Discrete divergence of the face displacement equals the over-density: div dx = +r
        for c in np.nonzero(d["unknown"])[0]:
            outward = g[c, 0::2].sum() - g[c, 1::2].sum()
            self.assertAlmostEqual(outward / H, d["rhs"][c], delta=1.0e-10)
        moved = new[-8:] - extra
        self.assertGreater(float(np.mean(np.sum(moved * (extra - center), axis=1))), 0.0)
        # Operator: assembled matrix == matvec, symmetric positive definite here (Dirichlet air)
        A = projection_matrix(d["unknown"], d["face_beta"], d["face_neighbor"])
        x = rng.normal(size=A.shape[0])
        np.testing.assert_allclose(A @ x, d["matvec"](x), atol=1.0e-13)
        np.testing.assert_allclose(A, A.T, atol=0.0)
        self.assertEqual(d["world_dirichlet"], 1)

    def test_thin_wall_closes_faces_and_is_never_crossed(self):
        grid = TwinGrid((0.0, 0.0, 0.0), H, (10, 6, 6))
        wall_x = 5 * H
        slab = wall_box((wall_x - 0.001, -1.0, -1.0), (wall_x + 0.001, 1.0, 1.0))
        placed = static(slab)
        pts = lattice_points(grid, placed, np.array([1, 1, 1]), np.array([9, 5, 5]))
        rng = np.random.default_rng(2)
        extra = np.column_stack(
            [
                rng.uniform(2 * H, 5 * H - 0.006, 120),
                rng.uniform(1.2 * H, 4.8 * H, 120),
                rng.uniform(1.2 * H, 4.8 * H, 120),
            ]
        )
        pts = np.vstack([pts, extra])
        volumes = np.full(len(pts), V_P)
        new, d = project(grid, pts, volumes, np.full(len(pts), R_P), placed, tolerance=Q, max_iterations=0, direct=True)
        wall_faces = [(c, 0) for c in grid.cells() if grid.ijk(c)[0] == 4]
        wall_faces += [(c, 1) for c in grid.cells() if grid.ijk(c)[0] == 5]
        self.assertTrue(all(d["face_beta"][c, f] == 0.0 for c, f in wall_faces))
        self.assertTrue(all(d["displacement"][c, f] == 0.0 for c, f in wall_faces))
        self.assertTrue(all(d["cell_cut"][c] == 1 for c, _f in wall_faces))
        self.assertGreater(float(np.max(np.linalg.norm(new - pts, axis=1))), 0.1 * H)
        side_before = np.sign(pts[:, 0] - wall_x)
        side_after = np.sign(new[:, 0] - wall_x)
        self.assertTrue(np.array_equal(side_before, side_after), "a particle crossed the thin wall")
        moved = np.any(new != pts, axis=1)
        gap = np.abs(new[moved, 0] - wall_x) - 0.001
        self.assertGreaterEqual(float(gap.min()), R_P - 1.0e-12)

    def test_pushback_compression_band_is_resolved_and_velocities_untouched(self):
        grid = TwinGrid((0.0, 0.0, 0.0), H, (8, 8, 7))
        floor = wall_box((-0.1, -0.1, -0.06), (0.3, 0.3, H))
        left = wall_box((-0.06, -0.1, -0.1), (H, 0.3, 0.3))
        placed = static(floor, left)
        pts = lattice_points(grid, placed, np.array([1, 1, 1]), np.array([6, 7, 5]))
        band = pts[:, 0] < H + 1.5 * H
        pts[band, 0] = H + R_P + 0.6 * (pts[band, 0] - H - R_P)
        rng = np.random.default_rng(3)
        velocities = rng.normal(size=pts.shape)
        vel_grads = rng.normal(size=(len(pts), 3, 3))
        v_ref, g_ref = velocities.copy(), vel_grads.copy()
        volumes = np.full(len(pts), V_P)
        new, d = project(grid, pts, volumes, np.full(len(pts), R_P), placed, tolerance=Q, max_iterations=200)
        before = float(d["residual"].max())
        _m, alpha, capacity = phase_fractions(grid, new, volumes, placed)
        after = float(np.max(np.maximum(alpha - capacity, 0.0)))
        # The pile-up exceeds one particle per cell; one projection brings it below the one-particle quantum
        self.assertGreater(before, Q)
        self.assertLess(after, Q)
        self.assertLess(after, 0.6 * before)
        self.assertTrue(np.array_equal(velocities, v_ref) and np.array_equal(vel_grads, g_ref))
        # Particles stay out of the walls by their radius
        self.assertGreaterEqual(float(new[:, 0].min()), H + R_P - 1.0e-12)
        self.assertGreaterEqual(float(new[:, 2].min()), H + R_P - 1.0e-12)

    def test_resting_column_is_not_moved(self):
        grid = TwinGrid((0.0, 0.0, 0.0), H, (8, 9, 7))
        walls = [
            wall_box((-0.1, -0.1, -0.06), (0.3, 0.3, H)),
            wall_box((-0.06, -0.1, -0.1), (H, 0.3, 0.3)),
            wall_box((6 * H, -0.1, -0.1), (0.3, 0.3, 0.3)),
            wall_box((-0.1, -0.06, -0.1), (0.3, H, 0.3)),
            wall_box((-0.1, 7 * H, -0.1), (0.3, 0.3, 0.3)),
            Box((0.07, 0.08, 0.045), (0.012, 0.009, 0.011), quat_from_axis_angle((0.4, 1.0, 0.2), 0.6)),
        ]
        placed = static(*walls)
        pts = lattice_points(grid, placed, np.array([1, 1, 1]), np.array([6, 7, 4]))
        volumes = np.full(len(pts), V_P)
        q, k = projection_budget(pts, volumes, H)
        new, d = project(grid, pts, volumes, np.full(len(pts), R_P), placed, tolerance=q, max_iterations=k)
        self.assertLess(float(d["residual"].max()), 1.0e-12)
        self.assertTrue(np.all(d["solution"] == 0.0))
        self.assertTrue(np.array_equal(new, pts), "a resting column must not move")

    def test_singular_cavity_zero_mean_projection(self):
        grid = TwinGrid((0.0, 0.0, 0.0), H, (6, 6, 6))
        lo, hi = H, 5 * H
        walls = [
            wall_box((-1, -1, -1), (lo, 1, 1)),
            wall_box((hi, -1, -1), (1, 1, 1)),
            wall_box((-1, -1, -1), (1, lo, 1)),
            wall_box((-1, hi, -1), (1, 1, 1)),
            wall_box((-1, -1, -1), (1, 1, lo)),
            wall_box((-1, -1, hi), (1, 1, 1)),
        ]
        placed = static(*walls)
        pts = lattice_points(grid, placed, 1, 5)
        rng = np.random.default_rng(6)
        extra = grid.center(grid.flat((2, 2, 2))) + (rng.random((6, 3)) - 0.5) * 0.5 * H
        pts = np.vstack([pts, extra])
        volumes = np.full(len(pts), V_P)
        new, d = project(grid, pts, volumes, np.full(len(pts), R_P), placed, tolerance=1.0e-10, max_iterations=400)
        unknown = d["unknown"] != 0
        self.assertEqual(d["world_dirichlet"], 0)
        self.assertGreater(float(d["residual"].sum()), 0.0)
        self.assertAlmostEqual(float(d["rhs"][unknown].sum()), 0.0, delta=1.0e-12)
        A = projection_matrix(d["unknown"], d["face_beta"], d["face_neighbor"])
        self.assertLess(float(np.linalg.norm(A @ d["solution"] - d["rhs"])), 1.0e-9)
        # Without the projection the system has no solution
        ls = np.linalg.lstsq(A, d["residual"], rcond=None)[0]
        self.assertGreater(float(np.linalg.norm(A @ ls - d["residual"])), 1.0e-6)
        self.assertGreaterEqual(float(new.min()), lo + R_P - 1.0e-12)
        self.assertLessEqual(float(new.max()), hi - R_P + 1.0e-12)

    def test_singular_pocket_in_open_world_is_projected_per_component(self):
        # A sealed all-Neumann pocket next to an open fluid region of the same world: the world touches Dirichlet
        # faces, but the pocket's block of the operator is singular. Its residual must be projected to zero mean over
        # the pocket (per connected component), else the system has no solution and CG grows without bound.
        grid = TwinGrid((0.0, 0.0, 0.0), H, (12, 6, 6))
        lo, hi, t = H, 5 * H, 0.5 * H
        walls = [
            wall_box((lo - t, lo - t, lo - t), (lo, hi + t, hi + t)),
            wall_box((hi, lo - t, lo - t), (hi + t, hi + t, hi + t)),
            wall_box((lo - t, lo - t, lo - t), (hi + t, lo, hi + t)),
            wall_box((lo - t, hi, lo - t), (hi + t, hi + t, hi + t)),
            wall_box((lo - t, lo - t, lo - t), (hi + t, hi + t, lo)),
            wall_box((lo - t, lo - t, hi), (hi + t, hi + t, hi + t)),
        ]
        placed = static(*walls)
        pocket = lattice_points(grid, placed, np.array([1, 1, 1]), np.array([5, 5, 5]))
        open_region = lattice_points(grid, placed, np.array([7, 1, 1]), np.array([11, 5, 5]))
        rng = np.random.default_rng(12)
        extra = np.vstack(
            [
                grid.center(grid.flat((2, 2, 2))) + (rng.random((6, 3)) - 0.5) * 0.5 * H,
                grid.center(grid.flat((9, 2, 2))) + (rng.random((6, 3)) - 0.5) * 0.5 * H,
            ]
        )
        pts = np.vstack([pocket, open_region, extra])
        volumes = np.full(len(pts), V_P)
        new, d = project(grid, pts, volumes, np.full(len(pts), R_P), placed, tolerance=1.0e-10, max_iterations=400)
        self.assertEqual(d["world_dirichlet"], 1)  # the world as a whole is not singular
        component, component_dirichlet = unknown_components(d["unknown"], d["face_beta"], d["face_neighbor"])
        pocket_root = component[grid.flat((2, 2, 2))]
        self.assertGreaterEqual(pocket_root, 0)
        self.assertFalse(component_dirichlet[int(pocket_root)])
        self.assertTrue(component_dirichlet[int(component[grid.flat((9, 2, 2))])])
        members = component == pocket_root
        self.assertGreater(float(d["residual"][members].sum()), 0.0)
        self.assertAlmostEqual(float(d["rhs"][members].sum()), 0.0, delta=1.0e-12)
        A = projection_matrix(d["unknown"], d["face_beta"], d["face_neighbor"])
        self.assertLess(float(np.linalg.norm(A @ d["solution"] - d["rhs"])), 1.0e-9)
        # The world-level rule alone leaves an inconsistent system
        ls = np.linalg.lstsq(A, d["residual"], rcond=None)[0]
        self.assertGreater(float(np.linalg.norm(A @ ls - d["residual"])), 1.0e-6)
        # Nothing leaves the pocket
        inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        self.assertTrue(
            np.all(np.all((new[inside] >= lo + R_P - 1.0e-12) & (new[inside] <= hi - R_P + 1.0e-12), axis=1))
        )

    def test_unallocated_neighbour_is_dirichlet(self):
        res = (6, 6, 6)
        grid_full = TwinGrid((0.0, 0.0, 0.0), H, res)
        pts = lattice_points(grid_full, [], 2, 4)
        rng = np.random.default_rng(9)
        pts = np.vstack([pts, grid_full.center(grid_full.flat((2, 2, 2))) + (rng.random((5, 3)) - 0.5) * 0.5 * H])
        # Sparse grid: the cells holding particles (as allocated from particle positions)
        exists = np.zeros(grid_full.count, dtype=bool)
        for x in pts:
            exists[grid_full.flat(np.floor(x / H).astype(int))] = True
        grid = TwinGrid((0.0, 0.0, 0.0), H, res, exists)
        volumes = np.full(len(pts), V_P)
        _new, d = project(grid, pts, volumes, np.full(len(pts), R_P), [], tolerance=Q, max_iterations=0, direct=True)
        c = grid.flat((2, 2, 2))
        self.assertEqual(d["face_neighbor"][c, 1], -1)  # -x neighbour not allocated
        self.assertEqual(d["face_beta"][c, 1], 1.0)
        self.assertEqual(d["world_dirichlet"], 1)
        np.testing.assert_array_equal(d["rhs"], d["residual"])  # no zero-mean shift
        self.assertAlmostEqual(d["diagonal"][c], float(d["face_beta"][c].sum()), delta=0.0)
        A = projection_matrix(d["unknown"], d["face_beta"], d["face_neighbor"])
        self.assertAlmostEqual(A[c, c], 6.0, delta=0.0)  # three Dirichlet faces (+= beta) and three unknown neighbours
        self.assertEqual(int(np.sum(A[c] != 0.0)), 4)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(A))), 0.0)  # nonsingular

    def test_displacement_bounded_by_half_a_cell(self):
        grid = TwinGrid((0.0, 0.0, 0.0), H, (6, 6, 6))
        pts = lattice_points(grid, [], 1, 5)
        rng = np.random.default_rng(10)
        pts = np.vstack([pts, grid.center(grid.flat((2, 2, 2))) + (rng.random((300, 3)) - 0.5) * 0.2 * H])
        volumes = np.full(len(pts), V_P)
        new, d = project(grid, pts, volumes, np.full(len(pts), R_P), [], tolerance=Q, max_iterations=0, direct=True)
        self.assertGreater(float(np.max(np.linalg.norm(d["raw"], axis=1))), 0.5 * H)
        step = np.linalg.norm(new - pts, axis=1)
        self.assertLessEqual(float(step.max()), 0.5 * H * (1.0 + 1.0e-12))
        self.assertAlmostEqual(float(step.max()), 0.5 * H, delta=1.0e-12)
        self.assertGreater(d["clamped"], 0)

    def test_default_budget(self):
        pts = np.array([[0.0, 0.0, 0.0], [10 * H, 2 * H, 3 * H]])
        q, k = projection_budget(pts, np.full(2, V_P), H)
        self.assertAlmostEqual(q, 0.125, delta=1.0e-15)
        self.assertEqual(k, math.ceil(10.0 / math.pi * math.log(16.0)))


def thin_open_box(body, *, wall=0.003, length=0.2, width=0.12, height=0.15, friction=0.3):
    hx, hy = 0.5 * length, 0.5 * width
    kw = {"body": body, "friction": friction}
    return [
        Box((0.0, 0.0, -0.5 * wall), (hx + wall, hy + wall, 0.5 * wall), **kw),
        Box((-(hx + 0.5 * wall), 0.0, 0.5 * height), (0.5 * wall, hy, 0.5 * height), **kw),
        Box((hx + 0.5 * wall, 0.0, 0.5 * height), (0.5 * wall, hy, 0.5 * height), **kw),
        Box((0.0, -(hy + 0.5 * wall), 0.5 * height), (hx + wall, 0.5 * wall, 0.5 * height), **kw),
        Box((0.0, hy + 0.5 * wall, 0.5 * height), (hx + wall, 0.5 * wall, 0.5 * height), **kw),
    ]


class TestSweptPushback(unittest.TestCase):
    def test_lift_shake_rotation_impulse_balance(self):
        rng = np.random.default_rng(7)
        length, width, height, radius = 0.2, 0.12, 0.15, 0.004
        boxes = thin_open_box(0, length=length, width=width, height=height)
        X0 = Frame((0.01, -0.02, 0.3), quat_from_axis_angle((0.3, 1.0, 0.2), 0.2))
        com = np.array([0.004, -0.003, 0.012])
        dt = 1.0 / 60.0
        t = 0.37
        omega = 2.0 * math.pi * 2.0  # 2 Hz shake on top of a 0.5 m/s lift
        v_c = np.array([0.08 * math.cos(omega * t), -0.05, 0.5 + 0.3 * math.sin(omega * t)])
        w = np.array([0.4, -0.7, 1.1])
        X1, x_c1 = body_end_frame(X0, v_c, w, com, dt)
        n = 1500
        local = np.column_stack(
            [
                rng.uniform(-0.5 * length + radius, 0.5 * length - radius, n),
                rng.uniform(-0.5 * width + radius, 0.5 * width - radius, n),
                rng.uniform(radius, height - radius, n),
            ]
        )
        x0 = np.array([X0.point(p) for p in local])
        x_c0 = X0.point(com)
        v = np.array([v_c + np.cross(w, p - x_c0) for p in x0]) + rng.normal(0.0, 0.8, (n, 3))
        x = x0 + v * dt
        masses = rng.uniform(0.5, 1.5, n) * 5.0e-4
        grads = rng.normal(size=(n, 3, 3))
        x_out, v_out, g_out, impulse, records, _counts = swept_wall_pushback(
            x0,
            x,
            v,
            grads,
            masses,
            np.full(n, radius),
            boxes,
            {0: X0},
            {0: X1},
            {0: np.concatenate([v_c, w])},
            {0: x_c1},
            dt,
            QUERY,
        )
        J = impulse[0]
        self.assertGreater(len(records), 100)
        momentum = (masses[:, None] * (v_out - v)).sum(axis=0)
        np.testing.assert_allclose(momentum + J[:3], 0.0, atol=1.0e-12 * np.abs(J[:3]).max())
        angular = np.sum([np.cross(xc - arm, mdv) for (_i, _b, xc, mdv, arm) in records], axis=0)
        np.testing.assert_allclose(angular + J[3:], 0.0, atol=1.0e-12 * np.abs(J[3:]).max())
        for _i, _b, _xc, _mdv, arm in records:
            np.testing.assert_allclose(arm, x_c1, atol=0.0)  # torques about the COM at t_{n+1}
        # Containment in the end frame below the rim, rigidified gradients of the corrected particles only
        local_end = np.array([X1.inverse_point(p) for p in x_out])
        below = local_end[:, 2] <= height - radius
        self.assertTrue(np.all(np.abs(local_end[below, 0]) <= 0.5 * length - radius + 1.0e-9))
        self.assertTrue(np.all(np.abs(local_end[below, 1]) <= 0.5 * width - radius + 1.0e-9))
        self.assertTrue(np.all(local_end[:, 2] >= radius - 1.0e-9))
        touched = sorted({i for (i, *_rest) in records})
        untouched = np.setdiff1d(np.arange(n), touched)
        self.assertTrue(np.array_equal(v_out[untouched], v[untouched]))
        self.assertTrue(np.array_equal(g_out[untouched], grads[untouched]))
        np.testing.assert_allclose(g_out[touched], -np.transpose(g_out[touched], (0, 2, 1)), atol=0.0)

    def test_annular_piston_gap_blocks_particles(self):
        a, gap, radius = 0.03, 0.001, 0.004
        bore = [
            wall_box((-a - 0.04, -1.0, -1.0), (-a, 1.0, 1.0)),
            wall_box((a, -1.0, -1.0), (a + 0.04, 1.0, 1.0)),
            wall_box((-1.0, -a - 0.04, -1.0), (1.0, -a, 1.0)),
            wall_box((-1.0, a, -1.0), (1.0, a + 0.04, 1.0)),
            wall_box((-1.0, -1.0, -0.04), (1.0, 1.0, 0.0)),
        ]
        piston = Box((0.0, 0.0, 0.02), (a - gap, a - gap, 0.02), body=0)  # bottom face at local z = 0
        boxes = [*bore, piston]
        X = Frame((0.0, 0.0, 0.09))
        v_p, w_p = np.array([0.0, 0.0, -0.3]), np.zeros(3)
        dt = 1.0 / 120.0
        rng = np.random.default_rng(8)
        s = 2.0 * radius
        g = np.arange(-a + radius, a - radius + 1.0e-12, s)
        z = np.arange(radius, 0.09 - radius + 1.0e-12, s)
        x = np.array([(i, j, k) for i in g for j in g for k in z])
        n = len(x)
        masses = np.full(n, 1000.0 * s**3)
        radii = np.full(n, radius)
        grads = np.zeros((n, 3, 3))
        v = np.column_stack([rng.normal(0.0, 0.3, n), rng.normal(0.0, 0.3, n), rng.uniform(0.0, 1.5, n)])
        totals = np.zeros(3, dtype=int)
        for _step in range(12):
            X1, x_c1 = body_end_frame(X, v_p, w_p, np.zeros(3), dt)
            x_out, v, grads, _imp, _records, counts = swept_wall_pushback(
                x,
                x + v * dt,
                v,
                grads,
                masses,
                radii,
                boxes,
                {0: X},
                {0: X1},
                {0: np.concatenate([v_p, w_p])},
                {0: x_c1},
                dt,
                QUERY,
            )
            totals += counts
            bottom = X1.t[2]
            # No particle centre past the piston face (thick: grid-resolved, centres may reach its surface)
            self.assertTrue(np.all(x_out[:, 2] <= bottom + 1.0e-9), "a particle leaked past the piston")
            self.assertTrue(np.all(np.abs(x_out[:, :2]) <= a + 1.0e-9))
            x, X = x_out, X1
            v[:, 2] += rng.uniform(0.0, 0.5, n)  # keep pushing toward the gap
        self.assertGreater(int(totals.sum()), 100)
        self.assertGreater(int(totals[2]), 0)  # the thick piston face is grid-resolved

    def test_annulus_and_thin_floor_stay_subgrid_with_radius(self):
        radius, a, gap = 0.004, 0.03, 0.001
        cell = H
        query = math.sqrt(3.0) * cell
        diameter = 2.0 * radius * (1.0 + 2.0 * FLOAT32_EPSILON)
        bore = wall_box((a, -1.0, -1.0), (a + 0.04, 1.0, 1.0))
        piston = wall_box((-a + gap, -0.05, 0.0), (a - gap, 0.05, 0.04))
        placed = static(bore, piston)
        # A point inside the 1 mm annulus, next to the bore wall: a facing surface within a particle diameter
        end = np.array([a - 0.0004, 0.0, 0.02])
        corrected, p, _normal, subgrid = sweep_proximity_regime(
            bore, end, end, radius, query, IDENTITY, cell, diameter, placed
        )
        self.assertTrue(corrected and subgrid)
        self.assertAlmostEqual(float(a - p[0]), radius, delta=1.0e-12)
        # The same bore wall with open fluid in front of it is grid-resolved: nothing to correct
        corrected, _p, _n, subgrid = sweep_proximity_regime(
            bore,
            end - np.array([0.0, 0.0, 0.05]),
            end - np.array([0.0, 0.0, 0.05]),
            radius,
            query,
            IDENTITY,
            cell,
            diameter,
            static(bore),
        )
        self.assertFalse(subgrid or corrected)
        # A 3 mm floor: particles within the radius are pushed to it and booked (sub-grid)
        floor = wall_box((-0.1, -0.1, -0.003), (0.1, 0.1, 0.0))
        x0 = np.array([[0.0, 0.0, 0.002], [0.01, 0.0, 0.0035]])
        v = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, -0.2]])
        x_out, v_out, _g, _imp, records, counts = swept_wall_pushback(
            x0,
            x0.copy(),
            v,
            np.zeros((2, 3, 3)),
            np.ones(2),
            np.full(2, radius),
            [floor],
            {},
            {},
            {},
            {},
            1.0 / 240.0,
            query,
        )
        np.testing.assert_allclose(x_out[:, 2], radius, atol=1.0e-12)
        np.testing.assert_allclose(v_out[:, 2], 0.0, atol=1.0e-12)
        self.assertEqual(len(records), 2)
        self.assertEqual(counts, [0, 2, 0])

    def test_ball_impacting_a_bed_is_grid_resolved(self):
        # A thick dynamic body (6 cm cube standing in for the ball) driven 6 mm per step into resting grains: the
        # grains it overruns end inside it (penetration, not tunnelling); the native grid contact is the only momentum
        # exchange, so the push-back books no impulse and touches no velocity or gradient. Grains (not density
        # projected) go onto the offset surface and those near it stay where they are; density-projected (liquid)
        # particles keep the radius, also position only
        for projected in (False, True):
            with self.subTest(projected=projected):
                self._ball_impact(projected)

    def _ball_impact(self, projected):
        radius, dt = 0.0025, 1.0 / 240.0
        ball = Box((0.0, 0.0, 0.0), (0.03, 0.03, 0.03), body=0, friction=0.5)
        X0 = Frame((0.0, 0.0, 0.032))
        v_ball = np.array([0.0, 0.0, -1.44])
        X1, x_c1 = body_end_frame(X0, v_ball, np.zeros(3), np.zeros(3), dt)
        g = np.arange(-0.04, 0.0401, 0.005)
        x0 = np.array([(i, j, k) for i in g for j in g for k in np.arange(-0.0225, 0.0, 0.005)])
        n = len(x0)
        rng = np.random.default_rng(12)
        v = rng.normal(0.0, 0.05, (n, 3))
        grads = rng.normal(size=(n, 3, 3))
        x_out, v_out, g_out, impulse, records, counts = swept_wall_pushback(
            x0,
            x0.copy(),
            v,
            grads,
            np.full(n, 1.0e-4),
            np.full(n, radius),
            [ball],
            {0: X0},
            {0: X1},
            {0: np.concatenate([v_ball, np.zeros(3)])},
            {0: x_c1},
            dt,
            math.sqrt(3.0) * H,
            projected=np.full(n, projected),
        )
        self.assertEqual(counts[0] + counts[1], 0)
        self.assertGreater(counts[2], 0)
        self.assertEqual(len(records), 0)
        self.assertNotIn(0, impulse)
        self.assertTrue(np.array_equal(v_out, v) and np.array_equal(g_out, grads))
        moved = np.any(x_out != x0, axis=1)
        self.assertTrue(np.any(moved))
        standoff = radius if projected else 0.0
        for p in x_out[moved]:
            _found, cp, _n, sign = ball.closest(X1.inverse_point(p))
            self.assertAlmostEqual(float(np.linalg.norm(X1.inverse_point(p) - cp)), standoff, delta=1.0e-12)
            if projected:
                self.assertEqual(sign, 1.0)
        untouched = ~moved
        self.assertTrue(np.array_equal(x_out[untouched], x0[untouched]))
        for p in x_out[untouched]:  # nothing left inside the standoff
            found, cp, _n, sign = ball.closest(X1.inverse_point(p))
            self.assertTrue(not found or (sign > 0.0 and float(np.linalg.norm(X1.inverse_point(p) - cp)) >= standoff))

    def test_end_on_a_thick_face_is_not_a_tunnel(self):
        # A resolved correction leaves the end on the surface; the corner passes re-sweep start -> end. An end on the
        # entry face, or a rounding error inside it, has not passed through: resolved, nothing booked
        radius, dt = 0.004, 1.0 / 240.0
        slab = Box((0.0, 0.0, -0.05), (0.1, 0.1, 0.05), body=0)
        X = Frame()
        start = np.array([[0.01, 0.0, 0.0002]])
        for end_z in (0.0, -1.0e-13, 1.0e-15, -0.001):
            end = np.array([[0.01, 0.0, end_z]])
            v = (end - start) / dt
            x_out, v_out, _g, impulse, records, counts = swept_wall_pushback(
                start,
                end,
                v,
                np.zeros((1, 3, 3)),
                np.ones(1),
                np.full(1, radius),
                [slab],
                {0: X},
                {0: X},
                {0: np.zeros(6)},
                {0: np.zeros(3)},
                dt,
                QUERY,
            )
            self.assertEqual(counts[0] + counts[1], 0, f"end z {end_z}")
            self.assertEqual(len(records), 0)
            self.assertNotIn(0, impulse)
            np.testing.assert_array_equal(v_out, v)
            self.assertLessEqual(abs(float(x_out[0, 2])), 1.0e-13)

    def test_tunnelling_through_any_solid_is_subgrid(self):
        radius, dt = 0.004, 1.0 / 60.0
        for thickness in (0.003, 0.03):  # a thin wall, and a thick slab crossed entirely in one step
            wall = wall_box((0.0, -1.0, -1.0), (thickness, 1.0, 1.0))
            x0 = np.array([[-radius - 0.001, 0.0, 0.0]])
            v = np.array([[(thickness + 2.0 * radius + 0.004) / dt, 0.0, 0.0]])
            x_out, v_out, _g, _imp, records, counts = swept_wall_pushback(
                x0,
                x0 + v * dt,
                v,
                np.zeros((1, 3, 3)),
                np.ones(1),
                np.full(1, radius),
                [wall],
                {},
                {},
                {},
                {},
                dt,
                math.sqrt(3.0) * H,
            )
            self.assertEqual(counts[0], 1, f"wall {thickness}")
            self.assertAlmostEqual(float(x_out[0, 0]), -radius, delta=1.0e-12)
            self.assertAlmostEqual(float(v_out[0, 0]), 0.0, delta=1.0e-12)
            self.assertEqual(len(records), 1)

    def test_inside_points_end_at_the_resolved_or_subgrid_standoff(self):
        radius = 0.004
        q = quat_from_axis_angle((1.0, 2.0, 3.0), 0.7)
        rng = np.random.default_rng(11)
        # A thin slab (8 mm < one cell): points near its large faces are sub-grid and end at the particle radius
        slab = Box((0.01, -0.02, 0.03), (0.05, 0.03, 0.004), q)
        local = rng.uniform(-1.0, 1.0, (200, 3)) * np.array([0.03, 0.01, slab.he[2] - 1.0e-4])
        x = np.array([slab.c + slab.Rb @ p for p in local])
        n = len(x)
        x_out, _v, _g, _imp, _rec, counts = swept_wall_pushback(
            x,
            x.copy(),
            np.zeros((n, 3)),
            np.zeros((n, 3, 3)),
            np.full(n, 1.0e-3),
            np.full(n, radius),
            [slab],
            {},
            {},
            {},
            {},
            1.0 / 60.0,
            QUERY,
        )
        self.assertGreaterEqual(counts[1], n)  # corrections (corner passes re-check)
        self.assertEqual(counts[0] + counts[2], 0)
        for p in x_out:
            _found, cp, _n, sign = slab.closest(p)
            self.assertEqual(sign, 1.0)
            self.assertAlmostEqual(float(np.linalg.norm(p - cp)), radius, delta=1.0e-12)
        # A thick box (4 cm): grid-resolved, inside points end on its surface (zero margin)
        box = Box((0.01, -0.02, 0.03), (0.05, 0.03, 0.02), q)
        local = rng.uniform(-1.0, 1.0, (400, 3)) * (box.he - 1.0e-4)
        depth = np.min(box.he - np.abs(local), axis=1)
        local = local[depth < 0.9 * QUERY]
        x = np.array([box.c + box.Rb @ p for p in local])
        n = len(x)
        x_out, _v, _g, _imp, _rec, counts = swept_wall_pushback(
            x,
            x.copy(),
            np.zeros((n, 3)),
            np.zeros((n, 3, 3)),
            np.full(n, 1.0e-3),
            np.full(n, radius),
            [box],
            {},
            {},
            {},
            {},
            1.0 / 60.0,
            QUERY,
        )
        self.assertGreaterEqual(counts[2], n)
        self.assertEqual(counts[0] + counts[1], 0)
        for p in x_out:
            _found, cp, _n, _sign = box.closest(p)
            self.assertLessEqual(float(np.linalg.norm(p - cp)), 1.0e-12)
        # Density-projected particles: still grid-resolved and position only, but at the particle radius
        x_out, v_out, g_out, imp, rec, counts = swept_wall_pushback(
            x,
            x.copy(),
            np.ones((n, 3)),
            np.ones((n, 3, 3)),
            np.full(n, 1.0e-3),
            np.full(n, radius),
            [box],
            {},
            {},
            {},
            {},
            1.0 / 60.0,
            QUERY,
            projected=np.ones(n, dtype=bool),
        )
        self.assertGreaterEqual(counts[2], n)
        self.assertEqual(counts[0] + counts[1], 0)
        self.assertEqual(len(rec), 0)
        self.assertEqual(imp, {})
        self.assertTrue(np.all(v_out == 1.0) and np.all(g_out == 1.0))
        for p in x_out:
            _found, cp, _n, sign = box.closest(p)
            self.assertEqual(sign, 1.0)
            self.assertAlmostEqual(float(np.linalg.norm(p - cp)), radius, delta=1.0e-12)

    def test_fast_crossing_of_a_thin_wall_is_caught(self):
        radius, thickness = 0.004, 0.003
        dt = 1.0 / 60.0
        speed = 3.0 * thickness / dt  # three wall thicknesses per step
        # Static wall, particle crossing it
        wall = wall_box((0.0, -1.0, -1.0), (thickness, 1.0, 1.0))
        x0 = np.array([[-radius - 0.001, 0.0, 0.0]])
        v = np.array([[speed, 0.0, 0.0]])
        x_out, v_out, _g, _imp, records, _counts = swept_wall_pushback(
            x0, x0 + v * dt, v, np.zeros((1, 3, 3)), np.ones(1), np.full(1, radius), [wall], {}, {}, {}, {}, dt, QUERY
        )
        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(float(x_out[0, 0]), -radius, delta=1.0e-12)
        self.assertAlmostEqual(float(v_out[0, 0]), 0.0, delta=1.0e-12)
        # Kinematic wall sweeping over a resting particle
        moving = wall_box((0.0, -1.0, -1.0), (thickness, 1.0, 1.0), body=0)
        X0 = Frame()
        v_w = np.array([-speed, 0.0, 0.0])
        X1, x_c1 = body_end_frame(X0, v_w, np.zeros(3), np.zeros(3), dt)
        x_out, v_out, _g, imp, _rec, _counts = swept_wall_pushback(
            x0,
            x0.copy(),
            np.zeros((1, 3)),
            np.zeros((1, 3, 3)),
            np.ones(1),
            np.full(1, radius),
            [moving],
            {0: X0},
            {0: X1},
            {0: np.concatenate([v_w, np.zeros(3)])},
            {0: x_c1},
            dt,
            QUERY,
        )
        self.assertAlmostEqual(float(x_out[0, 0]), X1.t[0] - radius, delta=1.0e-12)
        np.testing.assert_allclose(v_out[0], v_w, atol=1.0e-12)
        np.testing.assert_allclose(imp[0][:3], -v_w, atol=1.0e-12)  # unit mass: the wall is pushed back


# ---------------------------------------------------------------------------------------------------------------------
# Grid-level thin-wall closure (rasterized_collisions.close_thin_wall_contacts)

SMALL_ANGLE_EPS = 1.0e-4  # rasterized_collisions._SMALL_ANGLE_EPS


class RigidCollider:
    """One collider mesh (an analytic box) on a body: frame at the step start, COM velocity, angular velocity."""

    def __init__(self, box, frame=IDENTITY, v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), com=(0.0, 0.0, 0.0), rigid=False):
        self.box = box
        self.frame = frame
        self.v = np.asarray(v, dtype=np.float64)
        self.w = np.asarray(w, dtype=np.float64)
        self.com = np.asarray(com, dtype=np.float64)
        self.rigid = rigid


def rigid_point_velocity(collider: RigidCollider, closest_local, dt):
    """``collision_sdf`` body velocity at a body-frame point (forward mode, exponential map)."""
    if not collider.rigid:
        return np.zeros(3)
    com_offset_cur = collider.frame.R @ (closest_local - collider.com)
    ang_vel = float(np.linalg.norm(collider.w))
    angle_delta = ang_vel * dt
    if angle_delta > SMALL_ANGLE_EPS:
        R_delta = quat_to_matrix(quat_from_axis_angle(collider.w / ang_vel, angle_delta))
        return collider.v + (R_delta @ com_offset_cur - com_offset_cur) / dt
    return collider.v + np.cross(collider.w, com_offset_cur)


def placed_colliders(colliders):
    return [(c.box, c.frame) for c in colliders]


def close_thin_wall_contacts(nodes, colliders, h, dt):
    """``close_thin_wall_contacts`` on node positions; returns, per node, None or (collider, normal, velocity)."""
    placed = placed_colliders(colliders)
    out = []
    for x in nodes:
        sdf = collision_sdf(x, placed)
        if sdf <= 0.0 or sdf > h:
            out.append(None)
            continue
        best = None
        best_t = h
        for k, c in enumerate(colliders):
            x_local = c.frame.inverse_point(x)
            for f in range(6):
                axis, step = f // 2, (1.0 if f % 2 == 0 else -1.0)
                direction = np.zeros(3)
                direction[axis] = step
                hit, t, face_normal = c.box.ray(x_local, c.frame.R.T @ direction, h)
                if hit and t < best_t and collision_sdf(x + h * direction, placed) > 0.0:
                    best_t = t
                    best = (k, direction, x_local + t * (c.frame.R.T @ direction), face_normal)
        if best is None:
            out.append(None)
            continue
        k, direction, closest_local, face_normal = best
        c = colliders[k]
        normal = c.frame.R @ face_normal
        normal = normal / np.linalg.norm(normal)
        if np.dot(normal, direction) > 0.0:
            normal = -normal
        out.append((k, normal, rigid_point_velocity(c, closest_local, dt)))
    return out


def node_lattice(lo, count, h):
    g = [lo[d] + h * np.arange(count[d]) for d in range(3)]
    return np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)


class TestThinWallClosure(unittest.TestCase):
    def test_thin_floor_closes_both_node_layers_with_opposite_normals(self):
        floor = wall_box((-0.1, -0.1, 0.0085), (0.1, 0.1, 0.0115))  # 3 mm, between the layers z = 0 and z = h
        nodes = node_lattice((-0.04, -0.04, -H), (5, 5, 4), H)
        closed = close_thin_wall_contacts(nodes, [RigidCollider(floor)], H, 1.0 / 240.0)
        for n, x in enumerate(nodes):
            c = closed[n]
            if abs(x[2]) < 1.0e-12 or abs(x[2] - H) < 1.0e-12:
                self.assertIsNotNone(c, f"node {x} not closed")
                expected = -1.0 if x[2] < 0.5 * H else 1.0
                np.testing.assert_allclose(c[1], (0.0, 0.0, expected), atol=1.0e-12)
                np.testing.assert_allclose(c[2], 0.0, atol=0.0)
            else:
                self.assertIsNone(c, f"node {x} closed beyond one cell")

    def test_wall_with_an_inner_node_is_left_to_the_native_contact(self):
        wall = wall_box((0.012, -0.1, -0.1), (0.027, 0.1, 0.1))  # 15 mm, holds the node layer x = h
        nodes = node_lattice((-H, -0.02, -0.02), (5, 3, 3), H)
        placed = static(wall)
        inside = [x for x in nodes if collision_sdf(x, placed) <= 0.0]
        self.assertTrue(inside)
        self.assertTrue(all(c is None for c in close_thin_wall_contacts(nodes, [RigidCollider(wall)], H, 1.0 / 240.0)))

    def test_moving_thin_wall_gives_its_velocity(self):
        dt = 1.0 / 240.0
        frame = Frame((0.003, -0.002, 0.01), quat_from_axis_angle((0.2, 0.1, 1.0), 0.3))
        slab = wall_box((-0.1, -0.1, -0.0015), (0.1, 0.1, 0.0015))  # 3 mm, body frame
        body = RigidCollider(slab, frame, v=(0.3, -0.2, 0.5), w=(0.4, -0.6, 0.9), com=(0.01, 0.02, -0.005), rigid=True)
        nodes = node_lattice((-0.02, -0.02, 0.0), (3, 3, 2), H)
        closed = close_thin_wall_contacts(nodes, [body], H, dt)
        self.assertTrue(all(c is not None for c in closed))
        for n, x in enumerate(nodes):
            c = closed[n]
            # The crossing point lies on the slab face along the closing axis: v_c + w x r up to O(dt)
            local = frame.inverse_point(x)
            side = np.sign(local[2])
            r = frame.point(np.array([local[0], local[1], side * 0.0015])) - frame.point(body.com)
            approx = body.v + np.cross(body.w, r)
            self.assertLess(float(np.linalg.norm(c[2] - approx)), 0.05 * float(np.linalg.norm(approx)))
            self.assertGreater(float(np.dot(c[1], frame.R @ np.array([0.0, 0.0, side]))), 0.99)


if __name__ == "__main__":
    unittest.main()
