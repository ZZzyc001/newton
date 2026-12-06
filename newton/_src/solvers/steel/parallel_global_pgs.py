# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Degree-weighted parallel global-memory PGS solver for large free-body worlds in SolverSteel.

Replaces the 1-thread-per-world serial ``pgs_solve_mf_gs_cpu`` fallback on CUDA when static
shared memory exceeds ``_COLORED_STAGING_BYTES`` (e.g., several hundred densely packed rigid bodies per world).
Each active free-body constraint row executes on its own GPU thread with contact-degree
Jacobi damping for unconditional convergence and O(1) parallel depth per iteration.
"""

from __future__ import annotations

import warp as wp

from .friction import friction_pair_candidate
from .friction_patches import WARP_DETERMINISM_OFF, patch_normal_load
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel(enable_backward=False)
def stage_v_out_to_scratch_kernel(
    world_dof_indices: wp.array2d[int],
    v_out: wp.array[float],
    v_scratch: wp.array2d[float],
    dv_scratch: wp.array2d[float],
):
    world, d = wp.tid()
    gdof = world_dof_indices[world, d]
    if gdof >= 0:
        v_scratch[world, d] = v_out[gdof]
    else:
        v_scratch[world, d] = 0.0
    dv_scratch[world, d] = 0.0


@wp.kernel(enable_backward=False)
def flush_scratch_to_v_out_kernel(
    world_dof_indices: wp.array2d[int],
    v_scratch: wp.array2d[float],
    v_out: wp.array[float],
):
    world, d = wp.tid()
    gdof = world_dof_indices[world, d]
    if gdof >= 0:
        v_out[gdof] = v_scratch[world, d]


@wp.kernel(enable_backward=False)
def count_mf_body_degree_kernel(
    mf_contact_rows_end: wp.array[int],
    mf_constraint_count: wp.array[int],
    mf_row_type: wp.array2d[int],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    body_degree: wp.array2d[int],
):
    world, cur = wp.tid()
    m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
    if cur >= m_end:
        return
    if mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    da = mf_dof_a[world, cur]
    db = mf_dof_b[world, cur]
    if da >= 0:
        wp.atomic_add(body_degree, world, da // 6, 1)
    if db >= 0:
        wp.atomic_add(body_degree, world, db // 6, 1)


@wp.kernel(enable_backward=False)
def count_mf_overflow_body_degree_kernel(
    mf_contact_rows_end: wp.array[int],
    mf_constraint_count: wp.array[int],
    mf_row_type: wp.array2d[int],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    row_color: wp.array2d[int],
    body_degree: wp.array2d[int],
):
    """Count ONLY uncolored overflow contacts (``row_color < 0``) per body for tight Jacobi damping."""
    world, cur = wp.tid()
    m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
    if cur >= m_end or row_color[world, cur] >= 0:
        return
    if mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    da = mf_dof_a[world, cur]
    db = mf_dof_b[world, cur]
    if da >= 0:
        wp.atomic_add(body_degree, world, da // 6, 1)
    if db >= 0:
        wp.atomic_add(body_degree, world, db // 6, 1)


@wp.kernel(enable_backward=False)
def pgs_mf_parallel_contact_pass_kernel(
    mf_contact_rows_end: wp.array[int],
    mf_constraint_count: wp.array[int],
    mf_row_type: wp.array2d[int],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    mf_eff_mass_inv: wp.array2d[float],
    mf_rhs: wp.array2d[float],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_MiJt_a: wp.array3d[float],
    mf_MiJt_b: wp.array3d[float],
    mf_row_w: wp.array2d[float],
    body_degree: wp.array2d[int],
    omega: float,
    regularize: int,
    v_scratch: wp.array2d[float],
    mf_impulses: wp.array2d[float],
    dv_scratch: wp.array2d[float],
):
    """Parallel normal-contact PGS pass with contact-degree Jacobi relaxation."""
    world, cur = wp.tid()
    m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
    if cur >= m_end:
        return
    if mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    mf_diag = mf_eff_mass_inv[world, cur]
    if mf_diag <= 0.0:
        return

    da = mf_dof_a[world, cur]
    db = mf_dof_b[world, cur]
    jv = float(0.0)
    for k in range(6):
        if da >= 0:
            jv += mf_J_a[world, cur, k] * v_scratch[world, da + k]
        if db >= 0:
            jv += mf_J_b[world, cur, k] * v_scratch[world, db + k]

    residual = jv + mf_rhs[world, cur]
    old_imp = mf_impulses[world, cur]
    w_reg = float(1.0)
    if regularize != 0:
        w_reg = mf_row_w[world, cur]
    delta = -residual * mf_diag * w_reg - (1.0 - w_reg) * old_imp

    # Contact-degree damping ensures strict Jacobi-PGS stability in dense 3D piles
    deg_a = float(1.0)
    deg_b = float(0.0)
    if da >= 0:
        deg_a = float(wp.max(body_degree[world, da // 6], 1))
    if db >= 0:
        deg_b = float(wp.max(body_degree[world, db // 6], 1))
    denom_deg = wp.max(1.0, 0.5 * (deg_a + deg_b)) if db >= 0 else deg_a
    w_eff = omega / denom_deg

    new_imp = wp.max(old_imp + w_eff * delta, 0.0)
    d_imp = new_imp - old_imp
    mf_impulses[world, cur] = new_imp
    if d_imp != 0.0:
        for k in range(6):
            if da >= 0:
                wp.atomic_add(dv_scratch, world, da + k, mf_MiJt_a[world, cur, k] * d_imp)
            if db >= 0:
                wp.atomic_add(dv_scratch, world, db + k, mf_MiJt_b[world, cur, k] * d_imp)


@wp.kernel(enable_backward=False)
def pgs_mf_parallel_friction_pass_kernel(
    mf_contact_rows_end: wp.array[int],
    mf_constraint_count: wp.array[int],
    mf_row_type: wp.array2d[int],
    mf_row_parent: wp.array2d[int],
    mf_row_mu: wp.array2d[float],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    mf_eff_mass_inv: wp.array2d[float],
    mf_rhs: wp.array2d[float],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_MiJt_a: wp.array3d[float],
    mf_MiJt_b: wp.array3d[float],
    body_degree: wp.array2d[int],
    omega: float,
    active_friction: int,
    v_scratch: wp.array2d[float],
    mf_impulses: wp.array2d[float],
    dv_scratch: wp.array2d[float],
):
    """Parallel Coulomb friction-pair PGS pass with contact-degree Jacobi relaxation."""
    world, cur = wp.tid()
    m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
    if cur >= m_end:
        return
    if mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_FRICTION:
        return
    parent = mf_row_parent[world, cur]
    if cur != parent + 1:
        return
    sib = parent + 2
    if sib >= m_end:
        return
    if active_friction == 0:
        mf_impulses[world, cur] = 0.0
        mf_impulses[world, sib] = 0.0
        return

    radius = wp.max(mf_row_mu[world, cur] * patch_normal_load(mf_row_parent, mf_impulses, world, parent), 0.0)
    old_0 = mf_impulses[world, cur]
    old_1 = mf_impulses[world, sib]
    if radius == 0.0 and old_0 == 0.0 and old_1 == 0.0:
        return

    da = mf_dof_a[world, cur]
    db = mf_dof_b[world, cur]
    deg_a = float(1.0)
    deg_b = float(0.0)
    if da >= 0:
        deg_a = float(wp.max(body_degree[world, da // 6], 1))
    if db >= 0:
        deg_b = float(wp.max(body_degree[world, db // 6], 1))
    denom_deg = wp.max(1.0, 0.5 * (deg_a + deg_b)) if db >= 0 else deg_a
    w_eff = omega / denom_deg

    pair = wp.vec2(0.0)
    if radius > 0.0:
        r0 = mf_rhs[world, cur]
        r1 = mf_rhs[world, sib]
        cross = float(0.0)
        for k in range(6):
            if da >= 0:
                r0 += mf_J_a[world, cur, k] * v_scratch[world, da + k]
                r1 += mf_J_a[world, sib, k] * v_scratch[world, da + k]
                cross += mf_J_a[world, cur, k] * mf_MiJt_a[world, sib, k]
            if db >= 0:
                r0 += mf_J_b[world, cur, k] * v_scratch[world, db + k]
                r1 += mf_J_b[world, sib, k] * v_scratch[world, db + k]
                cross += mf_J_b[world, cur, k] * mf_MiJt_b[world, sib, k]
        inv0 = mf_eff_mass_inv[world, cur]
        inv1 = mf_eff_mass_inv[world, sib]
        d0 = (1.0 / inv0) if inv0 > 0.0 else 0.0
        d1 = (1.0 / inv1) if inv1 > 0.0 else 0.0
        pair = friction_pair_candidate(d0, cross, d1, wp.vec2(r0, r1), wp.vec2(old_0, old_1), radius, w_eff)

    mag = wp.length(pair)
    scale = (radius / mag) if (mag > radius and mag > 1.0e-12) else 1.0
    n0 = pair[0] * scale
    n1 = pair[1] * scale
    d0_imp = n0 - old_0
    d1_imp = n1 - old_1
    mf_impulses[world, cur] = n0
    mf_impulses[world, sib] = n1

    if d0_imp != 0.0 or d1_imp != 0.0:
        for k in range(6):
            if da >= 0:
                dv = mf_MiJt_a[world, cur, k] * d0_imp + mf_MiJt_a[world, sib, k] * d1_imp
                wp.atomic_add(dv_scratch, world, da + k, dv)
            if db >= 0:
                dv = mf_MiJt_b[world, cur, k] * d0_imp + mf_MiJt_b[world, sib, k] * d1_imp
                wp.atomic_add(dv_scratch, world, db + k, dv)


@wp.kernel(enable_backward=False)
def apply_dv_to_v_scratch_kernel(
    v_scratch: wp.array2d[float],
    dv_scratch: wp.array2d[float],
):
    world, d = wp.tid()
    v_scratch[world, d] = v_scratch[world, d] + dv_scratch[world, d]
    dv_scratch[world, d] = 0.0


@wp.kernel(enable_backward=False)
def pgs_mf_overflow_contact_pass_kernel(
    mf_contact_rows_end: wp.array[int],
    mf_constraint_count: wp.array[int],
    mf_row_type: wp.array2d[int],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    mf_eff_mass_inv: wp.array2d[float],
    mf_rhs: wp.array2d[float],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_MiJt_a: wp.array3d[float],
    mf_MiJt_b: wp.array3d[float],
    mf_row_w: wp.array2d[float],
    body_degree: wp.array2d[int],
    row_color: wp.array2d[int],
    omega: float,
    regularize: int,
    v_scratch: wp.array2d[float],
    mf_impulses: wp.array2d[float],
    dv_scratch: wp.array2d[float],
):
    """Degree-damped fallback normal pass ONLY for uncolored overflow rows (``row_color < 0``)."""
    world, cur = wp.tid()
    m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
    if cur >= m_end or row_color[world, cur] >= 0:
        return
    if mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    mf_diag = mf_eff_mass_inv[world, cur]
    if mf_diag <= 0.0:
        return

    da = mf_dof_a[world, cur]
    db = mf_dof_b[world, cur]
    jv = float(0.0)
    for k in range(6):
        if da >= 0:
            jv += mf_J_a[world, cur, k] * v_scratch[world, da + k]
        if db >= 0:
            jv += mf_J_b[world, cur, k] * v_scratch[world, db + k]

    residual = jv + mf_rhs[world, cur]
    old_imp = mf_impulses[world, cur]
    w_reg = mf_row_w[world, cur] if regularize != 0 else 1.0
    delta = -residual * mf_diag * w_reg - (1.0 - w_reg) * old_imp

    deg_a = float(wp.max(body_degree[world, da // 6], 1)) if da >= 0 else 1.0
    deg_b = float(wp.max(body_degree[world, db // 6], 1)) if db >= 0 else 0.0
    denom_deg = wp.max(1.0, 0.5 * (deg_a + deg_b)) if db >= 0 else deg_a
    w_eff = omega / denom_deg

    new_imp = wp.max(old_imp + w_eff * delta, 0.0)
    d_imp = new_imp - old_imp
    mf_impulses[world, cur] = new_imp
    if d_imp != 0.0:
        for k in range(6):
            if da >= 0:
                wp.atomic_add(dv_scratch, world, da + k, mf_MiJt_a[world, cur, k] * d_imp)
            if db >= 0:
                wp.atomic_add(dv_scratch, world, db + k, mf_MiJt_b[world, cur, k] * d_imp)


@wp.kernel(enable_backward=False)
def pgs_mf_overflow_friction_pass_kernel(
    mf_contact_rows_end: wp.array[int],
    mf_constraint_count: wp.array[int],
    mf_row_type: wp.array2d[int],
    mf_row_parent: wp.array2d[int],
    mf_row_mu: wp.array2d[float],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    mf_eff_mass_inv: wp.array2d[float],
    mf_rhs: wp.array2d[float],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_MiJt_a: wp.array3d[float],
    mf_MiJt_b: wp.array3d[float],
    body_degree: wp.array2d[int],
    row_color: wp.array2d[int],
    omega: float,
    active_friction: int,
    v_scratch: wp.array2d[float],
    mf_impulses: wp.array2d[float],
    dv_scratch: wp.array2d[float],
):
    """Degree-damped fallback friction pass ONLY for uncolored overflow parents (``row_color[parent] < 0``)."""
    world, cur = wp.tid()
    m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
    if cur >= m_end or mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_FRICTION:
        return
    parent = mf_row_parent[world, cur]
    if cur != parent + 1 or parent + 2 >= m_end or row_color[world, parent] >= 0:
        return
    sib = parent + 2
    if active_friction == 0:
        mf_impulses[world, cur] = 0.0
        mf_impulses[world, sib] = 0.0
        return

    radius = wp.max(mf_row_mu[world, cur] * patch_normal_load(mf_row_parent, mf_impulses, world, parent), 0.0)
    old_0 = mf_impulses[world, cur]
    old_1 = mf_impulses[world, sib]
    if radius == 0.0 and old_0 == 0.0 and old_1 == 0.0:
        return

    da = mf_dof_a[world, cur]
    db = mf_dof_b[world, cur]
    deg_a = float(wp.max(body_degree[world, da // 6], 1)) if da >= 0 else 1.0
    deg_b = float(wp.max(body_degree[world, db // 6], 1)) if db >= 0 else 0.0
    denom_deg = wp.max(1.0, 0.5 * (deg_a + deg_b)) if db >= 0 else deg_a
    w_eff = omega / denom_deg

    pair = wp.vec2(0.0)
    if radius > 0.0:
        r0 = mf_rhs[world, cur]
        r1 = mf_rhs[world, sib]
        cross = float(0.0)
        for k in range(6):
            if da >= 0:
                r0 += mf_J_a[world, cur, k] * v_scratch[world, da + k]
                r1 += mf_J_a[world, sib, k] * v_scratch[world, da + k]
                cross += mf_J_a[world, cur, k] * mf_MiJt_a[world, sib, k]
            if db >= 0:
                r0 += mf_J_b[world, cur, k] * v_scratch[world, db + k]
                r1 += mf_J_b[world, sib, k] * v_scratch[world, db + k]
                cross += mf_J_b[world, cur, k] * mf_MiJt_b[world, sib, k]
        inv0 = mf_eff_mass_inv[world, cur]
        inv1 = mf_eff_mass_inv[world, sib]
        d0 = (1.0 / inv0) if inv0 > 0.0 else 0.0
        d1 = (1.0 / inv1) if inv1 > 0.0 else 0.0
        pair = friction_pair_candidate(d0, cross, d1, wp.vec2(r0, r1), wp.vec2(old_0, old_1), radius, w_eff)

    mag = wp.length(pair)
    scale = (radius / mag) if (mag > radius and mag > 1.0e-12) else 1.0
    n0 = pair[0] * scale
    n1 = pair[1] * scale
    d0_imp = n0 - old_0
    d1_imp = n1 - old_1
    mf_impulses[world, cur] = n0
    mf_impulses[world, sib] = n1

    if d0_imp != 0.0 or d1_imp != 0.0:
        for k in range(6):
            if da >= 0:
                dv = mf_MiJt_a[world, cur, k] * d0_imp + mf_MiJt_a[world, sib, k] * d1_imp
                wp.atomic_add(dv_scratch, world, da + k, dv)
            if db >= 0:
                dv = mf_MiJt_b[world, cur, k] * d0_imp + mf_MiJt_b[world, sib, k] * d1_imp
                wp.atomic_add(dv_scratch, world, db + k, dv)
