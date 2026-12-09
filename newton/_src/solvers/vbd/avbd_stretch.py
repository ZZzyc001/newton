# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""AVBD stretch duals of the plane-stress St. Venant-Kirchhoff cloth membrane (``SolverVBD(stretch_avbd=True)``).

Discrete mechanism (one triangle, three vertices). The SVK membrane energy of a triangle of rest area ``A`` is a sum of
three quadratic rows in its Green strain ``E = (F^T F - I) / 2`` (``F = [f0, f1]`` the 3x2 edge map). In the orthonormal
basis of symmetric 2x2 tensors the rows are

- ``e_a = (E00 + E11) / sqrt(2)`` (area change), stiffness ``K_a = 2 (mu + lambda)``,
- ``e_d = (E00 - E11) / sqrt(2)`` (normal-strain difference), stiffness ``K_d = 2 mu``,
- ``e_s = sqrt(2) E01`` (shear), stiffness ``K_d = 2 mu``,

and ``psi = A sum_i K_i e_i^2 / 2`` is exactly ``A (mu E:E + lambda tr(E)^2 / 2)`` (``mu = tri_ke``, ``lambda = tri_ka``, per
unit area). Each row carries an explicit dual ``lambda_i`` (a membrane stress, N/m) in the compliant augmented-Lagrangian
form of the solver's finite-stiffness rigid rows (``rigid_vbd_kernels._compliant_alm_coefficients`` /
``_alm_relaxed_ascent``) with the penalty equal to the row's material stiffness, ``rho_i = K_i``:

- force: row stress ``sigma_i = (K_i e_i + lambda_i) / 2`` (the mean of the current material stress and the carried
  dual), force ``-A sigma_i grad e_i``, Hessian ``A (K_i / 2) grad e_i grad e_i^T`` plus the PSD-clamped geometric term
  of ``sigma``;
- dual update after every particle sweep: ``lambda_i <- (lambda_i + K_i e_i) / 2``; warm start across steps (decayed by
  the solver's AVBD retention ``rigid_avbd_gamma``).

Fixed point: ``lambda_i = K_i e_i``, where ``sigma_i = K_i e_i``: the converged force is the SVK material force, so the duals
change the iteration, not the equilibrium. Why ``rho = K``: the update moves the dual half way to the current material
stress (it can never overshoot it) and the local vertex block carries half the stretch stiffness while the dual carries
the sheet's tension from sweep to sweep and step to step. A smaller penalty (a dual step bounded by the vertex inertia,
as for the particle-body contacts) leaves the dual unconverged within a step, so the bulk of a stiff membrane's force is
integrated explicitly across steps: measured unstable (chain twin of the full step, ``_chain_step_map`` in
``tests/test_v16_avbd_stretch.py``: step-map spectral radius 1.15 at 1 and at 10 sweeps for ``K dt^2 / m = 300`` with the
penalty at the row's inertial support; a 4-corner pinned membrane blew up within 3 s). With ``rho = K`` the twin is
stable (spectral radius below 1) for 1 to 30 sweeps and ``K dt^2 / m`` from 0.01 to 3000; compared with the plain solve
it decays more slowly at 1-2 sweeps (one sweep at 300: 0.9995 vs 0.9915), faster from 3 sweeps on stiff rows
(``K dt^2 / m >= 30``; 10 sweeps at 300: 0.859 vs 0.919), and never faster than the converged backward-Euler step: the
duals move an under-converged solve toward the implicit step and add no damping of their own.

Kernels are graph-capturable, write one record per thread (no float atomics) and never read device data on the host.
"""

from __future__ import annotations

import functools

import warp as wp

from ...utils.mesh import MeshAdjacencyData, get_vertex_adjacent_face_id_order, get_vertex_num_adjacent_faces
from .particle_vbd_kernels import _evaluate_svk_membrane_from_vertices, vbd_particle_is_fixed
from .rigid_vbd_kernels import _alm_relaxed_ascent, _compliant_alm_coefficients, _reset_world_selected

wp.set_module_options({"enable_backward": False})

__all__ = [
    "make_accumulate_svk_membrane",
    "stretch_avbd_dual_update",
    "stretch_avbd_reset",
    "stretch_avbd_retain",
    "svk_row_stiffness",
    "svk_strain_rows",
]

_INV_SQRT2 = wp.constant(0.7071067811865476)
"""1 / sqrt(2): normalization of the orthonormal basis (I, diag(1, -1), offdiag) / sqrt(2) of symmetric 2x2 tensors."""


@wp.func
def _corner_coefficients(order: int, tri_pose: wp.mat22):
    """``(d f0 / d x_v, d f1 / d x_v)`` of the triangle corner ``order`` (scalars: F is linear in the vertices)."""
    mask0 = float(order == 0)
    mask1 = float(order == 1)
    mask2 = float(order == 2)
    df0 = tri_pose[0, 0] * (mask1 - mask0) + tri_pose[1, 0] * (mask2 - mask0)
    df1 = tri_pose[0, 1] * (mask1 - mask0) + tri_pose[1, 1] * (mask2 - mask0)
    return df0, df1


@wp.func
def _edge_map(v0: int, v1: int, v2: int, pos: wp.array[wp.vec3], tri_pose: wp.mat22):
    x0 = pos[v0]
    x01 = pos[v1] - x0
    x02 = pos[v2] - x0
    f0 = x01 * tri_pose[0, 0] + x02 * tri_pose[1, 0]
    f1 = x01 * tri_pose[0, 1] + x02 * tri_pose[1, 1]
    return f0, f1


@wp.func
def svk_strain_rows(f0: wp.vec3, f1: wp.vec3) -> wp.vec3:
    """Green strain of the edge map in the orthonormal row basis: ``(e_a, e_d, e_s)``."""
    e00 = 0.5 * (wp.dot(f0, f0) - 1.0)
    e11 = 0.5 * (wp.dot(f1, f1) - 1.0)
    e01 = 0.5 * wp.dot(f0, f1)
    return wp.vec3((e00 + e11) * _INV_SQRT2, (e00 - e11) * _INV_SQRT2, 2.0 * e01 * _INV_SQRT2)


@wp.func
def svk_row_stiffness(mu: float, lmbd: float) -> wp.vec3:
    """Row stiffnesses ``(K_a, K_d, K_d) = (2 (mu + lambda), 2 mu, 2 mu)`` [N/m] of the SVK membrane."""
    return wp.vec3(2.0 * (mu + lmbd), 2.0 * mu, 2.0 * mu)


@wp.func
def _svk_membrane_dual_force_hessian(
    v0: int,
    v1: int,
    v2: int,
    order: int,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    tri_pose: wp.mat22,
    area: float,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
    lam: wp.vec3,
):
    """Force and Hessian of one SVK triangle on corner ``order`` with the row duals (see the module docstring).

    The metric-rate damping is the plain SVK membrane's (``particle_vbd_kernels._evaluate_svk_membrane_from_vertices``).
    """
    f0, f1 = _edge_map(v0, v1, v2, pos, tri_pose)
    e = svk_strain_rows(f0, f1)
    K = svk_row_stiffness(mu, lmbd)
    # Compliant rows at rho = K (s = 1/2, k = K / 2)
    s_a, k_a, _a_a = _compliant_alm_coefficients(K[0], K[0])
    s_d, k_d, _a_d = _compliant_alm_coefficients(K[1], K[1])
    s_s, k_s, _a_s = _compliant_alm_coefficients(K[2], K[2])
    sig_a = k_a * e[0] + s_a * lam[0]
    sig_d = k_d * e[1] + s_d * lam[1]
    sig_s = k_s * e[2] + s_s * lam[2]
    # Row stresses back in the (00, 11, 01) components of the second Piola-Kirchhoff stress
    S00 = (sig_a + sig_d) * _INV_SQRT2
    S11 = (sig_a - sig_d) * _INV_SQRT2
    S01 = sig_s * _INV_SQRT2

    df0, df1 = _corner_coefficients(order, tri_pose)
    d0 = df0 * f0
    d1 = df1 * f1
    ds = df0 * f1 + df1 * f0
    force = -(S00 * d0 + S11 * d1 + S01 * ds)

    # Row gradients (grad e_a, grad e_d, grad e_s) of this corner
    g_a = (d0 + d1) * _INV_SQRT2
    g_d = (d0 - d1) * _INV_SQRT2
    g_s = ds * _INV_SQRT2
    g_geom = wp.max(0.0, df0 * df0 * S00 + 2.0 * df0 * df1 * S01 + df1 * df1 * S11)
    hessian = k_a * wp.outer(g_a, g_a) + k_d * wp.outer(g_d, g_d) + k_s * wp.outer(g_s, g_s)
    hessian += g_geom * wp.identity(n=3, dtype=float)

    if damping > 0.0:
        inv_dt = 1.0 / dt
        a0, a1 = _edge_map(v0, v1, v2, pos_anchor, tri_pose)
        c00_rate = (wp.dot(f0, f0) - wp.dot(a0, a0)) * inv_dt
        c01_rate = (wp.dot(f0, f1) - wp.dot(a0, a1)) * inv_dt
        c11_rate = (wp.dot(f1, f1) - wp.dot(a1, a1)) * inv_dt
        dc00_dx = 2.0 * d0
        dc01_dx = ds
        dc11_dx = 2.0 * d1
        force += -damping * (c00_rate * dc00_dx + 2.0 * c01_rate * dc01_dx + c11_rate * dc11_dx)
        hessian += (
            damping
            * inv_dt
            * (wp.outer(dc00_dx, dc00_dx) + 2.0 * wp.outer(dc01_dx, dc01_dx) + wp.outer(dc11_dx, dc11_dx))
        )

    return force * area, hessian * area


@functools.cache
def make_accumulate_svk_membrane(stretch_duals: bool):
    """Per-color gather of the SVK membrane force / Hessian into the particle accumulators.

    One thread per particle of the color sums its incident triangles in adjacency order (fixed order, no atomics).
    ``stretch_duals=False`` evaluates the plain SVK membrane (the tiled kernel's function); ``True`` the dual rows.
    The elasticity kernel then runs with the membrane stiffness zeroed (bending, tets and the solve unchanged).
    """

    @wp.kernel(module="unique", enable_backward=False)
    def accumulate_svk_membrane(
        dt: float,
        particle_ids_in_color: wp.array[wp.int32],
        pos_prev: wp.array[wp.vec3],
        pos: wp.array[wp.vec3],
        mass: wp.array[float],
        particle_flags: wp.array[wp.int32],
        tri_indices: wp.array2d[wp.int32],
        tri_poses: wp.array[wp.mat22],
        tri_materials: wp.array2d[float],
        tri_areas: wp.array[float],
        particle_adjacency: MeshAdjacencyData,
        stretch_lambda: wp.array[wp.vec3],
        particle_forces: wp.array[wp.vec3],
        particle_hessians: wp.array[wp.mat33],
    ):
        p = particle_ids_in_color[wp.tid()]
        if vbd_particle_is_fixed(particle_flags[p], mass[p]):
            return
        f = wp.vec3(0.0)
        h = wp.mat33(0.0)
        for i in range(get_vertex_num_adjacent_faces(particle_adjacency, p)):
            tri, order = get_vertex_adjacent_face_id_order(particle_adjacency, p, i)
            mu = tri_materials[tri, 0]
            lmbd = tri_materials[tri, 1]
            if mu > 0.0 or lmbd > 0.0:
                if wp.static(stretch_duals):
                    f_t, h_t = _svk_membrane_dual_force_hessian(
                        tri_indices[tri, 0],
                        tri_indices[tri, 1],
                        tri_indices[tri, 2],
                        order,
                        pos,
                        pos_prev,
                        tri_poses[tri],
                        tri_areas[tri],
                        mu,
                        lmbd,
                        tri_materials[tri, 2],
                        dt,
                        stretch_lambda[tri],
                    )
                else:
                    f_t, h_t = _evaluate_svk_membrane_from_vertices(
                        tri_indices[tri, 0],
                        tri_indices[tri, 1],
                        tri_indices[tri, 2],
                        order,
                        pos,
                        pos_prev,
                        tri_poses[tri],
                        tri_areas[tri],
                        mu,
                        lmbd,
                        tri_materials[tri, 2],
                        dt,
                    )
                f += f_t
                h += h_t
        particle_forces[p] = particle_forces[p] + f
        particle_hessians[p] = particle_hessians[p] + h

    return accumulate_svk_membrane


@wp.kernel(enable_backward=False)
def stretch_avbd_retain(retention: float, stretch_lambda: wp.array[wp.vec3]):
    """Once per step: the warm start of every row dual (the previous step's final value, times the retention)."""
    t = wp.tid()
    stretch_lambda[t] = retention * stretch_lambda[t]


@wp.kernel(enable_backward=False)
def stretch_avbd_dual_update(
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    pos: wp.array[wp.vec3],
    stretch_lambda: wp.array[wp.vec3],
):
    """After a particle sweep: ``lambda_i <- (lambda_i + K_i e_i) / 2`` at the current iterate (one writer per triangle)."""
    t = wp.tid()
    mu = tri_materials[t, 0]
    lmbd = tri_materials[t, 1]
    if mu <= 0.0 and lmbd <= 0.0:
        return
    f0, f1 = _edge_map(tri_indices[t, 0], tri_indices[t, 1], tri_indices[t, 2], pos, tri_poses[t])
    e = svk_strain_rows(f0, f1)
    K = svk_row_stiffness(mu, lmbd)
    lam = stretch_lambda[t]
    stretch_lambda[t] = wp.vec3(
        _alm_relaxed_ascent(lam[0], e[0], K[0], K[0]),
        _alm_relaxed_ascent(lam[1], e[1], K[1], K[1]),
        _alm_relaxed_ascent(lam[2], e[2], K[2], K[2]),
    )


@wp.kernel(enable_backward=False)
def stretch_avbd_reset(
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
    tri_indices: wp.array2d[wp.int32],
    particle_world: wp.array[wp.int32],
    stretch_lambda: wp.array[wp.vec3],
):
    """Clear the stretch duals of the triangles in reset-selected worlds (a triangle's world is its first vertex's)."""
    t = wp.tid()
    if _reset_world_selected(particle_world[tri_indices[t, 0]], world_mask, reset_all, world_count):
        stretch_lambda[t] = wp.vec3(0.0)
