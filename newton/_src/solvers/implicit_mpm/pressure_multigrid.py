# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Contact-aware multilevel pressure correction of the projected Gauss-Seidel rheology solve.

Why a correction (finite cells). The colored projected Gauss-Seidel sweeps of :func:`solve_rheology.solve_rheology`
update each cell's stress with the inverse of its unconstrained Delassus diagonal and leave the wall-normal motion this
creates to the contact pass that follows. Two kinds of pressure error survive many sweeps:

- Held wall cells. At a cell whose velocity nodes are held by colliders, the pressure step ``r / D`` moves the held
  nodes into the wall, the contacts cancel that motion, and the cell's compression changes only by the share of its
  curvature that the walls leave free: ``A^held_ii / D_ii`` of the residual per sweep. Light boundary nodes (sparsely
  filled sliver cells at walls) have inverse masses orders of magnitude larger than bulk nodes, so the sweeps stall on
  those cells. The fine operator applies each node's compliance-weighted contact projector ``P_v`` so held cells are
  scaled by the curvature the walls leave.
- Smooth pressure over long spans. Information moves about one cell per sweep, so smooth pressure error over ``d``
  cells from a free surface needs ``O(d^2)`` sweeps. The coarse levels (2 x 2 x 2 aggregates) carry it across the span
  in one cycle.

Exact compliance-weighted subgrid contact projector (finite-cell block Schur complement)
    In subgrid contact, each active non-separating contact ``c`` constrains a weighted combination of corner velocity
    nodes ``sum_u w_{cu} (n_c . v_u) >= 0`` with unsplit compliance ``w_c = sum_u w_{cu}^2 M_u^-1``; strictly open and
    separating contacts (``lambda_n <= -adhesion`` and ``n_c . (v_c - v_wall) > 0``) do not hold the cell and are
    excluded. Node ``v``'s compliance share of contact ``c`` is ``theta_{cv} = (w_{cv}^2 M_v^-1) / w_c in [0, 1]``,
    contributing the normal constraint ``theta_{cv} n_c n_c^T`` (leaving tangential motion unconstrained so flat wall
    slivers are never locked into zero-curvature pivots). Summing over active wall contacts touching ``v`` gives the
    symmetric positive semidefinite constraint tensor ``H_v``; reconstructing ``P_v = sum_k (1 - clamp(lambda_k, 0, 1))
    e_k e_k^T`` directly from its eigenpairs yields exact zero projections at 3-wall corners without floating-point
    cancellation:
    - Nodal contact: ``theta = 1``, exact ``I - n n^T`` (or ``I`` when open and separating).
    - Flat wall, 2-wall edge, 3-wall corner at uniform mass: exact rank 2, 1, 0 projector.
    - Mixed heavy/light subgrid contact: the heavy node gets ``theta << 1`` (remains free) while the light node gets
      ``theta ~ 1`` (held).
    Active cells whose held row sum collapses below ``1e-4`` of their unprojected diagonal (degenerate fully pinned
    wall corners) are excluded from the pressure unknown set rather than scaled by an artificially small pivot.

Dynamic rigid bodies (exact 6-DOF Schur coupling of pressed rigid nodes)
    A pressed rigid-body node ``v`` (``lambda_n > 0``, frictionless continuum) is projected by ``I - n_v n_v^T`` in the
    fine stencil and coupled to its body's 6-DOF motion ``dq_b = K_b^-1 w_b = (I + T_b)^-1 z_b`` inside the effective
    operator ``A_eff = A_held + Y^T C_b K_b^-1 C_b^T Y`` during the V-preconditioned conjugate gradient step.

Unknown set and Drucker-Prager / bilateral yield bounds
    For each active non-degenerate cell in an iterating environment, the feasible spherical-stress interval
    ``[p_min_eff, p_max_eff]`` at fixed deviatoric stress ``s_dev`` is computed from the yield parameters (exact
    bilateral bounds when ``mu == 0``, cone-tightened bounds when ``mu > 0``). A cell is an unknown unless
    ``p_max_eff <= p_min_eff`` (empty/zero-yield), its held stencil is degenerate (``l1 <= 0``), or its pressure is
    already at a bound and the residual pushes outward.

V-PCG direction + wall-guarded FISTA contact re-projection + exact coupled energy line search
    Coarse Galerkin stencils ``A_l = P^T A_(l-1) P`` are built once per solve on the non-degenerate active cells and
    reused across corrections with per-correction unknown-mask propagation and residual restriction. Each correction
    runs ``_VPCG_ITERS`` V-preconditioned conjugate gradient step on ``A_eff``, clamps the trial pressure increment to
    ``[p_min_eff - s_0, max(p_max_eff - s_0, 0)]``, applies it to stress and velocities, and runs fixed FISTA contact
    passes (extrapolating only contact-touched velocity nodes and active contacts, final pass unextrapolated so
    impulses remain in the Coulomb friction cone). Using the exact matrix-free coupled dual-energy identity along the
    convex segment ``(s_0 + t d, lam_0 + t dlam)``:

        L = -sum_v m_v (v_0 . dv) - sum_i (rhs_{i,0} + (C s_0)_{i,0}) d_i + sum_c cv_0 . dlam
        Q =  sum_v m_v |dv|^2     + sum_i d_i (C d)_{i,0}                 + sum_c (-dlam . dcv)

    committing ``t* = clamp(L / Q, 0, 1)`` per world preserves every linear velocity constraint, both yield and friction
    cones, and guarantees monotone non-increasing coupled dual energy (``dE_exact <= 0``) without bisection or host sync.
    Before the first sweep of a solve, the same FISTA contact re-projection reconciles warm-started impulses with
    warm-started stresses on the new step's grid, and an exact coupled dual-energy scale ``t_ws* = clamp(L_ws / Q_ws, 0, 1)``
    from the zero-stress free state guards against energy-raising mesh-transfer warm starts.

Determinism: zero float atomics, zero host synchronization, fixed-order per-world tile reductions and sorted segment
sums; captured and eager executions follow the exact same device decisions and arithmetic.
"""

import math
import weakref

import warp as wp
import warp.fem as fem

from .contact_solver_kernels import (
    EnvironmentGate,
    contact_viscous_drag,
    environment_stopped,
    is_contact_bilateral,
    solve_coulomb_isotropic,
    solve_coulomb_isotropic_bilateral,
    viscous_wall_shear,
)
from .rheology_solver_kernels import YieldParamVec, mat13, mat66, normal_yield_bounds, vec6
from .segmented_sum import DIRECT_SPAN, SegmentedSum

wp.set_module_options({"enable_backward": False})

__all__ = [
    "COARSEST_SWEEPS",
    "AggregationTopology",
    "PressureMultigrid",
    "cached_topology",
    "make_strain_node_coordinates_kernel",
    "pressure_multigrid_levels",
    "rayleigh_vcycle_on_levels",
    "strain_row_activity",
    "vcycle_on_levels",
]

_STENCIL_WIDTH = 3
_DOT_TILE = 256
"""Threads of the per-world tile reductions (fixed summation order)."""
_STENCIL = _STENCIL_WIDTH**3
_COARSE_KEY_BIAS = wp.constant(wp.int64(1 << 15))
"""Bias making cell coordinates non-negative before their 16 bits per axis enter the Morton code."""
_MORTON_AXIS_BITS = wp.constant(16)
_WORLD_SHIFT = wp.constant(wp.int64(48))
"""Bit position of the world index in the sort key: above the 3 x 16 Morton bits."""
_MORTON_MASK = wp.constant(wp.int64((1 << 48) - 1))
_KEY_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))
_vec_stencil = wp.types.vector(length=_STENCIL, dtype=wp.float32)
_ivec_stencil = wp.types.vector(length=_STENCIL, dtype=wp.int32)
_STEP_BISECTIONS = 4
"""Bisections of the legacy one-sided bracket helper (retained for unit-test parity)."""
_VPCG_ITERS = 1
"""Number of Rayleigh V-cycles per correction (stationary defect correction when > 1)."""
_CHEB_LO = 0.20
"""Lower spectral endpoint of the 2-stage Chebyshev smoother on ``D_l1^-1 A_l`` (upper endpoint 1.0)."""
_CHEB_W1 = wp.constant(float(1.0 / (0.5 * (_CHEB_LO + 1.0) + 0.5 * (1.0 - _CHEB_LO) * math.cos(math.pi / 4.0))))
_CHEB_W2 = wp.constant(float(1.0 / (0.5 * (_CHEB_LO + 1.0) - 0.5 * (1.0 - _CHEB_LO) * math.cos(math.pi / 4.0))))
_RAYLEIGH_MAX = wp.constant(3.0)
"""Upper safety bound on per-level Rayleigh prolongation scaling ``gamma_l``."""
_FISTA_CONTACT_PASSES = 24
"""FISTA-accelerated contact re-projection passes per correction and warmstart reconciliation."""
_SPHERICAL_COUPLING = wp.constant(2.0 / 3.0)
"""``(2 / sqrt(6)) * sqrt(2 / 3)``: spherical strain dof of ``outer(u, 2 b)`` times the spherical stress value."""
_STRESS_TO_VELOCITY = wp.constant(math.sqrt(2.0 / 3.0))
"""Spherical stress value per unit dof (``SymmetricTensorMapper``): a stress change ``x`` moves node ``v`` by
``inv_volume sqrt(2/3) sum_j b_jv x_j``."""
_DEGENERATE_ROW_RATIO = wp.constant(1.0e-4)
"""Held row-sum threshold relative to the unprojected diagonal below which a pinned cell is excluded from the coarse solve."""
COARSEST_SWEEPS = _STENCIL_WIDTH
"""Sweeps of the coarsest level: spans at most two cells per axis, lying within one 3 x 3 x 3 stencil."""

_NODE_FREE = wp.constant(0)
"""Velocity node without an active contact."""
_NODE_WALL = wp.constant(1)
"""Node held by static or kinematic colliders (one-sided)."""
_NODE_RIGID = wp.constant(2)
"""Node held by one pressing dynamic rigid body (one-sided, with the body's 6-DOF Schur term)."""
_NODE_SOFT = wp.constant(3)
"""Node at a finite-mass collider left free: separating rigid body, frictional continuum, deformable, or multi-body."""

_CURVATURE_WRITE = wp.constant(0)
_CURVATURE_BRACKET_FIRST = wp.constant(1)
_CURVATURE_BRACKET = wp.constant(2)

_MAX_LEVELS = 16
"""Hierarchy depth bound: the sort key holds 16 bits per axis, so 16 levels aggregate any representable extent."""
_ivec_levels = wp.types.vector(length=_MAX_LEVELS + 1, dtype=wp.int32)


def _compute_fista_betas(count: int) -> tuple[float, ...]:
    """Nesterov/FISTA extrapolation weights for ``count`` passes (last pass unextrapolated)."""
    betas = []
    t = 1.0
    for _ in range(max(0, int(count) - 1)):
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        betas.append((t - 1.0) / t_next)
        t = t_next
    return tuple(betas)


_FISTA_BETAS = _compute_fista_betas(_FISTA_CONTACT_PASSES)
_vec_fista = wp.types.vector(length=_FISTA_CONTACT_PASSES, dtype=wp.float32)
_FISTA_BETA_VEC = _vec_fista(*_FISTA_BETAS, 0.0)


@wp.kernel
def init_loop_range(start: int, stop: int, step: int, state: wp.array[int]):
    """Initialize device loop ``[idx, cond]`` for ``idx = start; while idx != stop: idx += step``."""
    state[0] = start
    state[1] = wp.where(start != stop, 1, 0)


@wp.kernel
def advance_loop_range(stop: int, step: int, state: wp.array[int]):
    """Advance device loop ``[idx, cond]`` by ``step`` and clear ``cond`` on reaching ``stop``."""
    nxt = state[0] + step
    state[0] = nxt
    state[1] = wp.where(nxt != stop, 1, 0)


def pressure_multigrid_levels(n_cells: float) -> int:
    """Levels of 2 x 2 x 2 aggregation down to one cell across a fluid extent of ``n_cells`` cells (0: off)."""
    n = float(n_cells)
    if not math.isfinite(n) or n < 2.0:
        return 0
    return int(math.ceil(math.log2(n))) + 1


@wp.func
def _slot(d: wp.vec3i):
    return (d[0] + 1) * 9 + (d[1] + 1) * 3 + (d[2] + 1)


@wp.func
def _morton_axis(u: wp.int64, axis: int):
    """Bits ``k`` of ``u`` moved to bit ``3 k + axis`` (one axis of the Morton code)."""
    code = wp.int64(0)
    for k in range(_MORTON_AXIS_BITS):
        code = code | (((u >> wp.int64(k)) & wp.int64(1)) << (wp.int64(3) * wp.int64(k) + wp.int64(axis)))
    return code


@wp.func
def _morton_key(world: int, c: wp.vec3i):
    """``(world, Morton(c))``: dropping the lowest ``3 l`` bits gives the key of the level-``l`` aggregate."""
    code = (
        _morton_axis(wp.int64(c[0]) + _COARSE_KEY_BIAS, 0)
        | _morton_axis(wp.int64(c[1]) + _COARSE_KEY_BIAS, 1)
        | _morton_axis(wp.int64(c[2]) + _COARSE_KEY_BIAS, 2)
    )
    return (wp.int64(world) << _WORLD_SHIFT) | code


@wp.func
def _level_key(key: wp.int64, level: int):
    """Key of the level-``level`` aggregate holding the fine cell of sort key ``key``."""
    world = key >> _WORLD_SHIFT
    code = (key & _MORTON_MASK) >> (wp.int64(3) * wp.int64(level))
    return (world << _WORLD_SHIFT) | code


@wp.func
def _rigid_row_body(j_offsets: wp.array[int], j_columns: wp.array[int], j_values: wp.array[wp.mat33], row: int):
    """Body of a rigidity-operator row coupling a rigid body (``[skew(com - x), I]`` at block columns ``2 b, 2 b + 1``),
    -1 for any other row (deformable vertices: up to three ``w I`` blocks)."""
    beg = j_offsets[row]
    end = j_offsets[row + 1]
    body = int(-1)
    if end - beg == 2:
        c0 = j_columns[beg]
        if c0 % 2 == 0 and j_columns[beg + 1] == c0 + 1:
            w = j_values[beg]
            e = j_values[beg + 1]
            skew = w[0, 0] == 0.0 and w[1, 1] == 0.0 and w[2, 2] == 0.0
            ident = e[0, 0] == 1.0 and e[1, 1] == 1.0 and e[2, 2] == 1.0
            if skew and ident:
                body = c0 / 2
    return body


@wp.func
def _find_block(offsets: wp.array[int], columns: wp.array[int], row: int, col: int):
    """Position of block ``(row, col)`` of a BSR matrix (columns sorted within a row), -1 if absent."""
    lo = offsets[row]
    hi = offsets[row + 1]
    while lo < hi:
        mid = (lo + hi) / 2
        if columns[mid] < col:
            lo = mid + 1
        else:
            hi = mid
    found = int(-1)
    if lo < offsets[row + 1]:
        if columns[lo] == col:
            found = lo
    return found


@wp.func
def _inverse6(m: wp.spatial_matrix):
    """Gauss-Jordan inverse with partial pivoting of a 6 x 6 matrix (``I + T_b``: eigenvalues >= 1, never singular)."""
    a = m
    inv = wp.spatial_matrix()
    for k in range(6):
        inv[k, k] = 1.0
    for col in range(6):
        p = col
        best = wp.abs(a[col, col])
        for r in range(col + 1, 6):
            if wp.abs(a[r, col]) > best:
                best = wp.abs(a[r, col])
                p = r
        if p != col:
            for k in range(6):
                t = a[col, k]
                a[col, k] = a[p, k]
                a[p, k] = t
                t2 = inv[col, k]
                inv[col, k] = inv[p, k]
                inv[p, k] = t2
        piv = a[col, col]
        if piv != 0.0:
            s = 1.0 / piv
            for k in range(6):
                a[col, k] = a[col, k] * s
                inv[col, k] = inv[col, k] * s
            for r in range(6):
                if r != col:
                    f = a[r, col]
                    if f != 0.0:
                        for k in range(6):
                            a[r, k] = a[r, k] - f * a[col, k]
                            inv[r, k] = inv[r, k] - f * inv[col, k]
    return inv


@wp.func
def _effective_pressure_bounds(yp: YieldParamVec, sig: vec6):
    """Feasible spherical-stress interval ``[p_min_eff, p_max_eff]`` at fixed deviatoric stress ``sig[1:6]``."""
    p_min, p_max = normal_yield_bounds(yp)
    s0 = sig[0]
    p_min_eff = p_min
    p_max_eff = p_max
    if p_max > 0.0 and yp[3] > 0.0:
        mu = yp[3] / p_max
        s_coh = wp.max(yp[2], 0.0)
        s_dev = wp.sqrt(
            sig[1] * sig[1]
            + sig[2] * sig[2]
            + sig[3] * sig[3]
            + sig[4] * sig[4]
            + sig[5] * sig[5]
        )
        excess = wp.max(0.0, s_dev - s_coh)
        if excess > 0.0:
            shift = excess / mu
            p_min_eff = wp.min(p_min + shift, s0)
            p_max_eff = wp.max(p_max - shift, s0)
    return p_min_eff, p_max_eff


@wp.kernel
def classify_contact_nodes(
    nodal: int,
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    transposed_values: wp.array[float],
    collider_friction: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    collider_impulse: wp.array[wp.vec3],
    strain_t_offsets: wp.array[int],
    strain_t_columns: wp.array[int],
    active: wp.array[int],
    yield_params: wp.array[YieldParamVec],
    contact_count: int,
    j_offsets: wp.array[int],
    j_columns: wp.array[int],
    j_values: wp.array[wp.mat33],
    ij_offsets: wp.array[int],
    ij_columns: wp.array[int],
    ij_values: wp.array[wp.mat33],
    node_normal: wp.array[wp.vec3],
    node_kind: wp.array[int],
    node_body: wp.array[int],
    node_c: wp.array[wp.spatial_vector],
    node_d: wp.array[wp.spatial_vector],
):
    """Contact class, normal and rigid-body coupling vectors of every velocity node."""
    v = wp.tid()
    beg = int(0)
    end = int(0)
    if nodal != 0:
        if v < collider_friction.shape[0]:
            beg = v
            end = v + 1
    else:
        beg = transposed_offsets[v]
        end = transposed_offsets[v + 1]
    n = wp.vec3(0.0)
    kind = int(_NODE_FREE)
    body = int(-1)
    other = int(0)
    wsum = float(0.0)
    pressed = float(0.0)
    w_ang = wp.mat33(0.0)
    m_ang = wp.mat33(0.0)
    m_lin = wp.mat33(0.0)
    for b in range(beg, end):
        c = b
        w = float(1.0)
        if nodal == 0:
            c = transposed_columns[b]
            w = transposed_values[b]
        if collider_friction[c] >= 0.0:
            nc = wp.normalize(collider_normals[c])
            n += w * nc
            if kind == _NODE_FREE:
                kind = _NODE_WALL
            if c < contact_count:
                if j_offsets[c + 1] > j_offsets[c]:
                    rb = _rigid_row_body(j_offsets, j_columns, j_values, c)
                    ok = rb >= 0
                    if ok and body >= 0:
                        ok = body == rb
                    pa = int(-1)
                    pl = int(-1)
                    if ok:
                        pa = _find_block(ij_offsets, ij_columns, 2 * rb, c)
                        pl = _find_block(ij_offsets, ij_columns, 2 * rb + 1, c)
                        ok = pa >= 0 and pl >= 0
                    if ok:
                        body = rb
                        wsum += w
                        pressed += w * wp.max(0.0, wp.dot(nc, collider_impulse[c]))
                        w_ang += w * j_values[j_offsets[c]]
                        m_ang += w * ij_values[pa]
                        m_lin += w * ij_values[pl]
                    else:
                        other = 1
    if body >= 0 and other == 0:
        for b in range(strain_t_offsets[v], strain_t_offsets[v + 1]):
            j = strain_t_columns[b]
            if active[j] != 0:
                if yield_params[j][3] > 0.0:
                    other = 1
    length = wp.length(n)
    nn = wp.vec3(0.0)
    if length > 0.0:
        nn = n / length
    cv = wp.spatial_vector()
    dv = wp.spatial_vector()
    if body >= 0 and other == 0 and pressed <= 0.0:
        other = 1
    if other != 0:
        kind = _NODE_SOFT
        body = -1
        nn = wp.vec3(0.0)
    elif body >= 0 and wsum > 0.0:
        kind = _NODE_RIGID
        inv_w = 1.0 / wsum
        cv = wp.spatial_vector(wp.transpose(w_ang * inv_w) @ nn, nn)
        dv = wp.spatial_vector((m_ang * inv_w) @ nn, (m_lin * inv_w) @ nn)
    node_normal[v] = nn
    node_kind[v] = kind
    node_body[v] = body
    node_c[v] = cv
    node_d[v] = dv


@wp.kernel
def compute_contact_unsplit_w(
    c_offsets: wp.array[int],
    c_columns: wp.array[int],
    c_values: wp.array[float],
    inv_volume: wp.array[float],
    velocity: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_bilateral: wp.array[wp.int8],
    collider_normals: wp.array[wp.vec3],
    collider_velocities: wp.array[wp.vec3],
    collider_impulse: wp.array[wp.vec3],
    w_unsplit: wp.array[float],
):
    """Per active non-separating subgrid contact ``c``: unsplit compliance ``w_c = sum_u w_{cu}^2 M_u^-1``."""
    c = wp.tid()
    w = float(0.0)
    if collider_friction[c] >= 0.0:
        vc = wp.vec3(0.0)
        for b in range(c_offsets[c], c_offsets[c + 1]):
            u = c_columns[b]
            val = c_values[b]
            w += val * val * inv_volume[u]
            if u < velocity.shape[0]:
                vc += val * velocity[u]
        bilateral = c < collider_bilateral.shape[0] and collider_bilateral[c] != wp.int8(0)
        if not bilateral and w > 0.0 and c < collider_normals.shape[0] and c < collider_impulse.shape[0]:
            nc = wp.normalize(collider_normals[c])
            ln = wp.dot(nc, collider_impulse[c])
            adh = float(0.0)
            if c < collider_adhesion.shape[0]:
                adh = collider_adhesion[c]
            cv = wp.vec3(0.0)
            if c < collider_velocities.shape[0]:
                cv = collider_velocities[c]
            gvn = wp.dot(nc, vc - cv)
            if ln <= -adh + 1.0e-12 and gvn > 1.0e-6:
                w = 0.0
    w_unsplit[c] = w


@wp.kernel
def build_node_projector(
    nodal: int,
    t_offsets: wp.array[int],
    t_columns: wp.array[int],
    t_values: wp.array[float],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_bilateral: wp.array[wp.int8],
    collider_normals: wp.array[wp.vec3],
    collider_velocities: wp.array[wp.vec3],
    collider_impulse: wp.array[wp.vec3],
    w_unsplit: wp.array[float],
    inv_volume: wp.array[float],
    velocity: wp.array[wp.vec3],
    node_kind: wp.array[int],
    node_normal: wp.array[wp.vec3],
    node_proj: wp.array[wp.mat33],
):
    """Normal-only compliance-weighted contact projector ``P_v = sum_k (1 - clamp(lambda_k(H_v), 0, 1)) e_k e_k^T``.

    For subgrid wall contacts, each active non-separating contact contributes ``theta_{cv} n_c n_c^T`` with
    ``theta_{cv} = (w_{cv}^2 M_v^-1) / w_c``; for nodal wall contacts, ``I - n_v n_v^T`` unless unilateral, strictly
    open and separating; for pressed rigid nodes, ``I - n_v n_v^T``; for free or soft nodes, ``I``.
    """
    v = wp.tid()
    P = wp.identity(n=3, dtype=float)
    kind = node_kind[v]
    if kind == _NODE_RIGID:
        n = node_normal[v]
        if wp.length_sq(n) > 0.0:
            P = P - wp.outer(n, n)
    elif kind == _NODE_WALL:
        if nodal != 0:
            if v < collider_friction.shape[0] and collider_friction[v] >= 0.0:
                nc = wp.normalize(collider_normals[v])
                bilateral = v < collider_bilateral.shape[0] and collider_bilateral[v] != wp.int8(0)
                open_sep = False
                if not bilateral and v < collider_impulse.shape[0] and v < velocity.shape[0]:
                    ln = wp.dot(nc, collider_impulse[v])
                    adh = float(0.0)
                    if v < collider_adhesion.shape[0]:
                        adh = collider_adhesion[v]
                    cv = wp.vec3(0.0)
                    if v < collider_velocities.shape[0]:
                        cv = collider_velocities[v]
                    gvn = wp.dot(nc, velocity[v] - cv)
                    open_sep = ln <= -adh + 1.0e-12 and gvn > 1.0e-6
                if not open_sep:
                    P = P - wp.outer(nc, nc)
        else:
            iv = inv_volume[v]
            H = wp.mat33(0.0)
            for b in range(t_offsets[v], t_offsets[v + 1]):
                c = t_columns[b]
                if collider_friction[c] >= 0.0:
                    wc = w_unsplit[c]
                    if wc > 0.0:
                        wcv = t_values[b]
                        theta = (wcv * wcv * iv) / wc
                        nc = wp.normalize(collider_normals[c])
                        H += theta * wp.outer(nc, nc)
            if H[0, 0] + H[1, 1] + H[2, 2] > 0.0:
                eigvecs, eigvals = wp.eig3(H)
                P = wp.mat33(0.0)
                for k in range(3):
                    w_free = 1.0 - wp.clamp(eigvals[k], 0.0, 1.0)
                    if w_free > 1.0e-5:
                        ek = wp.vec3(eigvecs[0, k], eigvecs[1, k], eigvecs[2, k])
                        P += w_free * wp.outer(ek, ek)
    node_proj[v] = P


@wp.kernel
def rigid_node_schur(
    node_kind: wp.array[int],
    inv_volume: wp.array[float],
    node_c: wp.array[wp.spatial_vector],
    node_d: wp.array[wp.spatial_vector],
    records: wp.array[wp.spatial_matrix],
):
    """Per rigid-contact node: ``mt_v d_v c_v^T`` (its share of ``T_b = Mt_b^-1 sum_v mt_v c_v c_v^T``)."""
    v = wp.tid()
    t = wp.spatial_matrix()
    if node_kind[v] == _NODE_RIGID:
        iv = inv_volume[v]
        if iv > 0.0:
            d = node_d[v]
            c = node_c[v]
            for i in range(6):
                for k in range(6):
                    t[i, k] = d[i] * c[k] / iv
    records[v] = t


@wp.kernel
def body_schur_inverse(t_body: wp.array[wp.spatial_matrix], kinv: wp.array[wp.spatial_matrix]):
    """``(I + T_b)^-1``, so that ``K_b^-1 w_b = (I + T_b)^-1 z_b``."""
    b = wp.tid()
    m = t_body[b]
    for k in range(6):
        m[k, k] = m[k, k] + 1.0
    kinv[b] = _inverse6(m)


@wp.kernel
def rigid_node_moments(
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    transposed_values: wp.array[mat13],
    active: wp.array[int],
    node_kind: wp.array[int],
    node_normal: wp.array[wp.vec3],
    node_d: wp.array[wp.spatial_vector],
    x: wp.array[float],
    records: wp.array[wp.spatial_matrix],
):
    """Per rigid-contact node: ``d_v y_v`` (``y_v = n_v . f_v``) stored in column 0 for per-body segment summation."""
    v = wp.tid()
    r = wp.spatial_matrix()
    if node_kind[v] == _NODE_RIGID:
        g = wp.vec3(0.0)
        for b in range(transposed_offsets[v], transposed_offsets[v + 1]):
            j = transposed_columns[b]
            if active[j] != 0:
                g += transposed_values[b] * x[j]
        y = _STRESS_TO_VELOCITY * wp.dot(node_normal[v], g)
        d = node_d[v]
        for k in range(6):
            r[k, 0] = y * d[k]
    records[v] = r


@wp.kernel
def body_response(kinv: wp.array[wp.spatial_matrix], z_body: wp.array[wp.spatial_matrix], dq: wp.array[wp.spatial_vector]):
    """Body velocity per unit step of the held system: ``dq_b = K_b^-1 w_b = (I + T_b)^-1 z_b``."""
    b = wp.tid()
    z = wp.spatial_vector()
    zb = z_body[b]
    for k in range(6):
        z[k] = zb[k, 0]
    dq[b] = kinv[b] @ z


@wp.kernel
def assemble_fine_stencil(
    strain_offsets: wp.array[int],
    strain_columns: wp.array[int],
    strain_values: wp.array[mat13],
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    transposed_values: wp.array[mat13],
    inv_volume: wp.array[float],
    node_proj: wp.array[wp.mat33],
    has_compliance: int,
    comp_offsets: wp.array[int],
    comp_columns: wp.array[int],
    comp_values: wp.array[mat66],
    node_ijk: wp.array[wp.vec3i],
    node_world: wp.array[int],
    active: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
):
    """Held spherical Delassus rows ``A_ij = (2/3) sum_v M_v^-1 b_jv . (P_v b_iv) + C_ij[0, 0]`` and fine L1 scaling.

    Cells whose held row sum drops to or below ``_DEGENERATE_ROW_RATIO`` times their unprojected diagonal (or whose
    held diagonal is non-positive) are zeroed with ``l1[i] = 0`` so they are excluded from the pressure unknown set.
    """
    i = wp.tid()
    for s in range(_STENCIL):
        stencil[i, s] = 0.0
        neighbor[i, s] = -1
    if active[i] == 0:
        l1[i] = 0.0
        return
    ijk_i = node_ijk[i]
    world_i = node_world[i]
    held = _vec_stencil(0.0)
    free_d = float(0.0)
    for b in range(strain_offsets[i], strain_offsets[i + 1]):
        v = strain_columns[b]
        bi = strain_values[b]
        pbi = node_proj[v] @ bi
        weight = _SPHERICAL_COUPLING * inv_volume[v]
        free_d += weight * wp.dot(bi, bi)
        for b2 in range(transposed_offsets[v], transposed_offsets[v + 1]):
            j = transposed_columns[b2]
            if active[j] == 0 or node_world[j] != world_i:
                continue
            d = node_ijk[j] - ijk_i
            if wp.abs(d[0]) > 1 or wp.abs(d[1]) > 1 or wp.abs(d[2]) > 1:
                continue
            bj = transposed_values[b2]
            s = _slot(d)
            held[s] = held[s] + weight * wp.dot(bj, pbi)
            neighbor[i, s] = j
    if has_compliance != 0:
        for b in range(comp_offsets[i], comp_offsets[i + 1]):
            j = comp_columns[b]
            if active[j] == 0 or node_world[j] != world_i:
                continue
            d = node_ijk[j] - ijk_i
            if wp.abs(d[0]) > 1 or wp.abs(d[1]) > 1 or wp.abs(d[2]) > 1:
                continue
            s = _slot(d)
            c00 = comp_values[b][0, 0]
            held[s] = held[s] + c00
            if s == 13:
                free_d += c00
            neighbor[i, s] = j
    sh = float(0.0)
    for s in range(_STENCIL):
        sh += wp.abs(held[s])
    if sh <= _DEGENERATE_ROW_RATIO * free_d or held[13] <= 0.0:
        for s in range(_STENCIL):
            stencil[i, s] = 0.0
            neighbor[i, s] = -1
        l1[i] = 0.0
    else:
        for s in range(_STENCIL):
            stencil[i, s] = held[s]
        l1[i] = sh


@wp.kernel
def topology_inputs_changed(
    n: int,
    ijk: wp.array[wp.vec3i],
    world: wp.array[int],
    active: wp.array[int],
    ijk_built: wp.array[wp.vec3i],
    world_built: wp.array[int],
    active_built: wp.array[int],
    n_built: wp.array[int],
    changed: wp.array[int],
):
    """Raise ``changed`` when the strain-node count or a node's activity, coordinates or world differ from those the
    aggregation was built from."""
    i = wp.tid()
    if i == 0 and n_built[0] != n:
        changed[0] = 1
    differs = active[i] != active_built[i]
    if not differs and active[i] != 0:
        c = ijk[i]
        p = ijk_built[i]
        differs = c[0] != p[0] or c[1] != p[1] or c[2] != p[2] or world[i] != world_built[i]
    if differs:
        changed[0] = 1


@wp.kernel
def record_topology_inputs(
    n: int,
    ijk: wp.array[wp.vec3i],
    world: wp.array[int],
    active: wp.array[int],
    ijk_built: wp.array[wp.vec3i],
    world_built: wp.array[int],
    active_built: wp.array[int],
    n_built: wp.array[int],
    changed: wp.array[int],
    rebuilds: wp.array[int],
):
    """Record the inputs of the aggregation just built, clear ``changed`` and increment ``rebuilds``."""
    i = wp.tid()
    ijk_built[i] = ijk[i]
    world_built[i] = world[i]
    active_built[i] = active[i]
    if i == 0:
        n_built[0] = n
        changed[0] = 0
        rebuilds[0] = rebuilds[0] + 1


@wp.kernel
def fine_sort_keys(
    count: int,
    level_count: int,
    offsets: _ivec_levels,
    ijk: wp.array[wp.vec3i],
    world: wp.array[int],
    active: wp.array[int],
    keys: wp.array[wp.int64],
    order: wp.array[int],
    parent: wp.array[int],
    level_counts: wp.array[int],
):
    """Sort key ``(world, Morton(ijk))`` of every active strain node (sentinel for unused capacity rows)."""
    i = wp.tid()
    order[i] = i
    key = _KEY_SENTINEL
    if i < count:
        if active[i] != 0:
            key = _morton_key(world[i], ijk[i])
    keys[i] = key
    for level in range(level_count):
        parent[offsets[level] + i] = -1
    if i < level_count:
        level_counts[i] = wp.where(i == 0, count, 0)


@wp.kernel
def level_heads(keys: wp.array[wp.int64], heads: wp.array2d[int]):
    """``heads[l - 1, k] = 1`` where sorted position ``k`` starts a level-``l`` aggregate."""
    k, li = wp.tid()
    level = li + 1
    h = int(0)
    key = keys[k]
    if key != _KEY_SENTINEL:
        if k == 0:
            h = 1
        elif _level_key(keys[k - 1], level) != _level_key(key, level):
            h = 1
    heads[li, k] = h


@wp.func
def _level_scan(scan: wp.array2d[int], li: int, k: int):
    s = scan[li, k]
    if li > 0:
        s -= scan[li - 1, scan.shape[1] - 1]
    return s


@wp.kernel
def assign_levels(
    keys: wp.array[wp.int64],
    order: wp.array[int],
    fine_count: int,
    level_count: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    heads: wp.array2d[int],
    scan: wp.array2d[int],
    fine_ijk: wp.array[wp.vec3i],
    fine_world: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    world: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    count: wp.array[int],
):
    """Assign aggregate indices, parent pointers, coarse coordinates, child ranges and level counts (zero atomics)."""
    k = wp.tid()
    key = keys[k]
    if key == _KEY_SENTINEL:
        return
    i = order[k]
    last = k + 1 == fine_count
    if not last:
        last = keys[k + 1] == _KEY_SENTINEL
    for li in range(level_count - 1):
        level = li + 1
        a = _level_scan(scan, li, k) - 1
        inside = a < caps[level]
        if level == 1:
            parent[offsets[0] + i] = wp.where(inside, a, -1)
        elif heads[li - 1, k] != 0:
            child = _level_scan(scan, li - 1, k) - 1
            if child < caps[level - 1]:
                parent[offsets[level - 1] + child] = wp.where(inside, a, -1)
        if inside:
            g = offsets[level] + a
            if heads[li, k] != 0:
                c = fine_ijk[i]
                ijk[g] = wp.vec3i(c[0] >> level, c[1] >> level, c[2] >> level)
                world[g] = fine_world[i]
                if level == 1:
                    child_begin[g] = k
                else:
                    child_begin[g] = _level_scan(scan, li - 1, k) - 1
            group_end = last
            if not group_end:
                group_end = heads[li, k + 1] != 0
            if group_end:
                if level == 1:
                    child_end[g] = k + 1
                else:
                    child_end[g] = _level_scan(scan, li - 1, k)
        if last:
            count[level] = wp.min(_level_scan(scan, li, k), caps[level])


@wp.func
def _galerkin_row(
    level: int,
    a: int,
    g: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
):
    """Pure-held truncated Galerkin coarse row ``A_l = P_t^T A_(l-1) P_t`` with ``l1[g] = sum_s |A_l[g, s]|``."""
    if a >= count[level]:
        return int(0)
    held = _vec_stencil(0.0)
    nbr = _ivec_stencil(-1)
    unknown = int(0)
    fine_off = offsets[level - 1]
    for c in range(child_begin[g], child_end[g]):
        i = int(c)
        exists = True
        if level == 1:
            i = order[c]
        elif c >= caps[level - 1]:
            exists = False
        if exists:
            gi = fine_off + i
            if mask[gi] != 0:
                unknown = int(1)
                for s in range(_STENCIL):
                    j = neighbor[gi, s]
                    if j >= 0:
                        if mask[fine_off + j] != 0:
                            p = parent[fine_off + j]
                            if p >= 0:
                                slot = _slot(ijk[offsets[level] + p] - ijk[g])
                                held[slot] = held[slot] + stencil[gi, s]
                                nbr[slot] = p
    sh = float(0.0)
    for s in range(_STENCIL):
        stencil[g, s] = held[s]
        neighbor[g, s] = nbr[s]
        sh += wp.abs(held[s])
    l1[g] = sh
    mask[g] = unknown
    return unknown


@wp.kernel
def galerkin_level(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
):
    """Coarse truncated Galerkin operator ``A_l = P_t^T A_(l-1) P_t`` on the held operator (fixed child gather order)."""
    a = wp.tid()
    _galerkin_row(
        level, a, offsets[level] + a, caps, offsets, count, child_begin, child_end, order, parent, ijk, mask,
        stencil, neighbor, l1,
    )


@wp.kernel
def jacobi_from_zero(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    l1: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    x_out: wp.array[float],
):
    """First L1-Jacobi sweep of a level from a zero iterate: ``x = b / l1`` on unknowns, zero on Dirichlet entries."""
    a = wp.tid()
    if a >= count[level]:
        return
    g = offsets[level] + a
    v = float(0.0)
    if mask[g] != 0 and l1[g] > 0.0:
        v = b[g] / l1[g]
    x_out[g] = v


@wp.kernel
def l1_jacobi(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    x_in: wp.array[float],
    x_out: wp.array[float],
):
    """``x_out = x_in + (b - A x_in) / l1`` on unknowns of a level; Dirichlet entries stay zero."""
    a = wp.tid()
    if a >= count[level]:
        return
    off = offsets[level]
    g = off + a
    v = float(0.0)
    if mask[g] != 0 and l1[g] > 0.0:
        ax = float(0.0)
        for s in range(_STENCIL):
            j = neighbor[g, s]
            if j >= 0:
                ax += stencil[g, s] * x_in[off + j]
        v = x_in[g] + (b[g] - ax) / l1[g]
    x_out[g] = v


@wp.func
def _restricted_residual(
    level: int,
    a: int,
    unknown: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    mask: wp.array[int],
    x_fine: wp.array[float],
    b: wp.array[float],
):
    """Sum of residuals ``b_i - (A x)_i`` of unknown children of aggregate ``a`` at ``level``."""
    g = offsets[level] + a
    fine_off = offsets[level - 1]
    r = float(0.0)
    if a < count[level]:
        if unknown != 0:
            for c in range(child_begin[g], child_end[g]):
                i = int(c)
                exists = True
                if level == 1:
                    i = order[c]
                elif c >= caps[level - 1]:
                    exists = False
                if exists:
                    gi = fine_off + i
                    if mask[gi] != 0:
                        ax = float(0.0)
                        for s in range(_STENCIL):
                            j = neighbor[gi, s]
                            if j >= 0:
                                ax += stencil[gi, s] * x_fine[fine_off + j]
                        r += b[gi] - ax
    return r


@wp.kernel
def restrict_residual(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    mask: wp.array[int],
    x_fine: wp.array[float],
    b: wp.array[float],
):
    """Coarse right-hand side of level ``level``: restricted residual over unknown children in sorted order."""
    a = wp.tid()
    g = offsets[level] + a
    b[g] = _restricted_residual(
        level, a, mask[g], caps, offsets, count, child_begin, child_end, order, stencil, neighbor, mask, x_fine, b,
    )


@wp.kernel
def coarse_descent(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    x: wp.array[float],
):
    """Downward V-cycle pass with Galerkin assembly: coarse operator, restricted residual, and first L1-Jacobi sweep."""
    a = wp.tid()
    g = offsets[level] + a
    unknown = _galerkin_row(
        level, a, g, caps, offsets, count, child_begin, child_end, order, parent, ijk, mask, stencil, neighbor, l1,
    )
    r = _restricted_residual(
        level, a, unknown, caps, offsets, count, child_begin, child_end, order, stencil, neighbor, mask, x, b,
    )
    b[g] = r
    v = float(0.0)
    if a < count[level]:
        if unknown != 0 and l1[g] > 0.0:
            v = r / l1[g]
    x[g] = v


@wp.func
def _static_galerkin_row(
    level: int,
    a: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    active_l0: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
):
    if a >= count[level]:
        return
    g = offsets[level] + a
    held = _vec_stencil(0.0)
    nbr = _ivec_stencil(-1)
    fine_off = offsets[level - 1]
    for c in range(child_begin[g], child_end[g]):
        i = int(c)
        exists = True
        if level == 1:
            i = order[c]
        elif c >= caps[level - 1]:
            exists = False
        if exists:
            gi = fine_off + i
            ok_i = l1[gi] > 0.0
            if level == 1:
                ok_i = ok_i and active_l0[i] != 0
            if ok_i:
                for s in range(_STENCIL):
                    j = neighbor[gi, s]
                    if j >= 0:
                        gj = fine_off + j
                        ok_j = l1[gj] > 0.0
                        if level == 1:
                            ok_j = ok_j and active_l0[j] != 0
                        if ok_j:
                            p = parent[gj]
                            if p >= 0:
                                slot = _slot(ijk[offsets[level] + p] - ijk[g])
                                held[slot] = held[slot] + stencil[gi, s]
                                nbr[slot] = p
    sh = float(0.0)
    for s in range(_STENCIL):
        stencil[g, s] = held[s]
        neighbor[g, s] = nbr[s]
        sh += wp.abs(held[s])
    l1[g] = sh


@wp.kernel
def static_galerkin_level(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    active_l0: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
):
    """Static coarse Galerkin operator ``A_l = P^T A_(l-1) P`` built once per solve over non-degenerate active cells."""
    _static_galerkin_row(
        level, wp.tid(), caps, offsets, count, child_begin, child_end, order, parent, ijk, active_l0,
        stencil, neighbor, l1,
    )


@wp.kernel
def static_galerkin_level_lv(
    lv_state: wp.array[int],
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    active_l0: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
):
    """Device-indexed variant of :func:`static_galerkin_level` for ``wp.capture_while`` coarse builds."""
    _static_galerkin_row(
        lv_state[0], wp.tid(), caps, offsets, count, child_begin, child_end, order, parent, ijk, active_l0,
        stencil, neighbor, l1,
    )


@wp.kernel
def coarse_mask_restrict_smooth(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    mask: wp.array[int],
    b: wp.array[float],
    x: wp.array[float],
):
    """Downward V-cycle pass with static coarse Galerkin stencils: propagate unknown mask, restrict residual, smooth."""
    a = wp.tid()
    g = offsets[level] + a
    unknown = int(0)
    if a < count[level]:
        fine_off = offsets[level - 1]
        for c in range(child_begin[g], child_end[g]):
            i = int(c)
            exists = True
            if level == 1:
                i = order[c]
            elif c >= caps[level - 1]:
                exists = False
            if exists and mask[fine_off + i] != 0:
                unknown = int(1)
    mask[g] = unknown
    r = _restricted_residual(
        level, a, unknown, caps, offsets, count, child_begin, child_end, order, stencil, neighbor, mask, x, b,
    )
    b[g] = r
    v = float(0.0)
    if a < count[level] and unknown != 0 and l1[g] > 0.0:
        v = r / l1[g]
    x[g] = v


@wp.kernel
def coarse_restrict_smooth(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    x: wp.array[float],
):
    """Downward V-cycle pass reusing existing coarse Galerkin operators (subsequent V-PCG iterations)."""
    a = wp.tid()
    g = offsets[level] + a
    unknown = mask[g]
    r = _restricted_residual(
        level, a, unknown, caps, offsets, count, child_begin, child_end, order, stencil, neighbor, mask, x, b,
    )
    b[g] = r
    v = float(0.0)
    if a < count[level]:
        if unknown != 0 and l1[g] > 0.0:
            v = r / l1[g]
    x[g] = v


@wp.kernel
def prolong_smooth(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    parent: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    x_pre: wp.array[float],
    x_coarse: wp.array[float],
    x_out: wp.array[float],
):
    """Truncated prolongation of the coarse correction plus one post-smoothing L1-Jacobi sweep on unknowns."""
    a = wp.tid()
    off = offsets[level]
    coarse_off = offsets[level + 1]
    g = off + a
    v = float(0.0)
    if a < count[level]:
        if mask[g] != 0 and l1[g] > 0.0:
            ax = float(0.0)
            for s in range(_STENCIL):
                j = neighbor[g, s]
                if j >= 0:
                    yj = x_pre[off + j]
                    pj = parent[off + j]
                    if pj >= 0 and mask[off + j] != 0:
                        yj += x_coarse[coarse_off + pj]
                    ax += stencil[g, s] * yj
            y = x_pre[g]
            p = parent[g]
            if p >= 0:
                y += x_coarse[coarse_off + p]
            v = y + (b[g] - ax) / l1[g]
    x_out[g] = v


@wp.kernel
def compute_masked_l1_and_cheb0(
    n: int,
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    mask: wp.array[int],
    b: wp.array[float],
    omega: float,
    l1_out: wp.array[float],
    x_out: wp.array[float],
):
    """Fine-level masked row L1 norm ``sum_{mask[j]!=0} |A_ij|`` fused with first Chebyshev pre-smooth from zero."""
    i = wp.tid()
    if i >= n:
        return
    sh = float(0.0)
    xv = float(0.0)
    if mask[i] != 0:
        for s in range(_STENCIL):
            j = neighbor[i, s]
            if j >= 0 and mask[j] != 0:
                sh += wp.abs(stencil[i, s])
        if sh > 0.0:
            xv = omega * b[i] / sh
    l1_out[i] = sh
    x_out[i] = xv


@wp.kernel
def cheb_from_zero(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    l1: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    omega: float,
    x_out: wp.array[float],
):
    """First weighted L1-Jacobi / Chebyshev sweep from zero on ``level`` (early exit on unused coarse slots)."""
    a = wp.tid()
    if a >= count[level]:
        return
    g = offsets[level] + a
    v = float(0.0)
    if mask[g] != 0 and l1[g] > 0.0:
        v = omega * b[g] / l1[g]
    x_out[g] = v


@wp.func
def _cheb_smooth_row(
    level: int,
    a: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    omega: float,
    x_in: wp.array[float],
    x_out: wp.array[float],
):
    if a < count[level]:
        off = offsets[level]
        g = off + a
        v = float(0.0)
        if mask[g] != 0 and l1[g] > 0.0:
            ax = float(0.0)
            for s in range(_STENCIL):
                j = neighbor[g, s]
                if j >= 0:
                    ax += stencil[g, s] * x_in[off + j]
            v = x_in[g] + omega * (b[g] - ax) / l1[g]
        x_out[g] = v


@wp.kernel
def cheb_smooth(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    omega: float,
    x_in: wp.array[float],
    x_out: wp.array[float],
):
    """Weighted L1-Jacobi / Chebyshev sweep ``x_out = x_in + omega * (b - A x_in) / l1`` on unknowns of ``level``."""
    _cheb_smooth_row(level, wp.tid(), offsets, count, stencil, neighbor, l1, b, mask, omega, x_in, x_out)


@wp.kernel
def cheb_smooth_lv(
    lv_state: wp.array[int],
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    omega: float,
    x_in: wp.array[float],
    x_out: wp.array[float],
):
    """Device-indexed variant of :func:`cheb_smooth` for ``wp.capture_while`` V-cycle loops."""
    _cheb_smooth_row(lv_state[0], wp.tid(), offsets, count, stencil, neighbor, l1, b, mask, omega, x_in, x_out)


@wp.func
def _level_residual_row(
    level: int,
    a: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    b: wp.array[float],
    mask: wp.array[int],
    x_in: wp.array[float],
    r_out: wp.array[float],
):
    if a < count[level]:
        off = offsets[level]
        g = off + a
        r = float(0.0)
        if mask[g] != 0:
            ax = float(0.0)
            for s in range(_STENCIL):
                j = neighbor[g, s]
                if j >= 0:
                    ax += stencil[g, s] * x_in[off + j]
            r = b[g] - ax
        r_out[g] = r


@wp.kernel
def compute_level_residual(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    b: wp.array[float],
    mask: wp.array[int],
    x_in: wp.array[float],
    r_out: wp.array[float],
):
    """Flat coalesced level residual ``r = b - A x`` on unknowns (zero on masked-out entries)."""
    _level_residual_row(level, wp.tid(), offsets, count, stencil, neighbor, b, mask, x_in, r_out)


@wp.kernel
def compute_level_residual_lv(
    lv_state: wp.array[int],
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    b: wp.array[float],
    mask: wp.array[int],
    x_in: wp.array[float],
    r_out: wp.array[float],
):
    """Device-indexed variant of :func:`compute_level_residual` for ``wp.capture_while`` V-cycle loops."""
    _level_residual_row(lv_state[0], wp.tid(), offsets, count, stencil, neighbor, b, mask, x_in, r_out)


@wp.func
def _coarse_galerkin_restrict_cheb0_row(
    level: int,
    a: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    r_fine: wp.array[float],
    omega: float,
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    x_out: wp.array[float],
):
    if a < count[level]:
        g = offsets[level] + a
        unknown = _galerkin_row(
            level, a, g, caps, offsets, count, child_begin, child_end, order, parent, ijk, mask, stencil, neighbor, l1,
        )
        rc = float(0.0)
        if unknown != 0:
            fine_off = offsets[level - 1]
            for c in range(child_begin[g], child_end[g]):
                i = int(c)
                exists = True
                if level == 1:
                    i = order[c]
                elif c >= caps[level - 1]:
                    exists = False
                if exists:
                    gi = fine_off + i
                    if mask[gi] != 0:
                        rc += r_fine[gi]
        b[g] = rc
        xv = float(0.0)
        if unknown != 0 and l1[g] > 0.0:
            xv = omega * rc / l1[g]
        x_out[g] = xv


@wp.kernel
def coarse_galerkin_restrict_cheb0(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    r_fine: wp.array[float],
    omega: float,
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    x_out: wp.array[float],
):
    """Fused coarse truncated Galerkin assembly, 8-read flat residual restriction, and first pre-smooth from zero."""
    _coarse_galerkin_restrict_cheb0_row(
        level, wp.tid(), caps, offsets, count, child_begin, child_end, order, parent, ijk,
        r_fine, omega, mask, stencil, neighbor, l1, b, x_out,
    )


@wp.kernel
def coarse_galerkin_restrict_cheb0_lv(
    lv_state: wp.array[int],
    levels: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    parent: wp.array[int],
    ijk: wp.array[wp.vec3i],
    r_fine: wp.array[float],
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    x_out: wp.array[float],
):
    """Device-indexed variant of :func:`coarse_galerkin_restrict_cheb0` targeting ``nxt = lv_state[0] + 1``."""
    nxt = lv_state[0] + 1
    omega = wp.where(nxt == levels - 1, 1.0, _CHEB_W1)
    _coarse_galerkin_restrict_cheb0_row(
        nxt, wp.tid(), caps, offsets, count, child_begin, child_end, order, parent, ijk,
        r_fine, omega, mask, stencil, neighbor, l1, b, x_out,
    )


@wp.kernel
def coarse_restrict_cheb0(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    mask: wp.array[int],
    l1: wp.array[float],
    r_fine: wp.array[float],
    omega: float,
    b: wp.array[float],
    x_out: wp.array[float],
):
    """8-read flat residual restriction reusing dynamic coarse Galerkin operators, fused with first sweep from zero."""
    a = wp.tid()
    if a >= count[level]:
        return
    g = offsets[level] + a
    unknown = mask[g]
    rc = float(0.0)
    if unknown != 0:
        fine_off = offsets[level - 1]
        for c in range(child_begin[g], child_end[g]):
            i = int(c)
            exists = True
            if level == 1:
                i = order[c]
            elif c >= caps[level - 1]:
                exists = False
            if exists:
                gi = fine_off + i
                if mask[gi] != 0:
                    rc += r_fine[gi]
    b[g] = rc
    xv = float(0.0)
    if unknown != 0 and l1[g] > 0.0:
        xv = omega * rc / l1[g]
    x_out[g] = xv


@wp.func
def _coarse_mask_restrict_cheb0_row(
    level: int,
    a: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    l1: wp.array[float],
    r_fine: wp.array[float],
    omega: float,
    mask: wp.array[int],
    b: wp.array[float],
    x_out: wp.array[float],
):
    if a < count[level]:
        g = offsets[level] + a
        fine_off = offsets[level - 1]
        unknown = int(0)
        rc = float(0.0)
        for c in range(child_begin[g], child_end[g]):
            i = int(c)
            exists = True
            if level == 1:
                i = order[c]
            elif c >= caps[level - 1]:
                exists = False
            if exists:
                gi = fine_off + i
                if mask[gi] != 0:
                    unknown = int(1)
                    rc += r_fine[gi]
        mask[g] = unknown
        b[g] = rc
        xv = float(0.0)
        if unknown != 0 and l1[g] > 0.0:
            xv = omega * rc / l1[g]
        x_out[g] = xv


@wp.kernel
def coarse_mask_restrict_cheb0(
    level: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    l1: wp.array[float],
    r_fine: wp.array[float],
    omega: float,
    mask: wp.array[int],
    b: wp.array[float],
    x_out: wp.array[float],
):
    """Static-Galerkin downward pass: propagate mask, restrict residual in 8 flat reads, and run first sweep from zero."""
    _coarse_mask_restrict_cheb0_row(
        level, wp.tid(), caps, offsets, count, child_begin, child_end, order, l1, r_fine, omega, mask, b, x_out,
    )


@wp.kernel
def coarse_mask_restrict_cheb0_lv(
    lv_state: wp.array[int],
    levels: int,
    caps: _ivec_levels,
    offsets: _ivec_levels,
    count: wp.array[int],
    child_begin: wp.array[int],
    child_end: wp.array[int],
    order: wp.array[int],
    l1: wp.array[float],
    r_fine: wp.array[float],
    mask: wp.array[int],
    b: wp.array[float],
    x_out: wp.array[float],
):
    """Device-indexed variant of :func:`coarse_mask_restrict_cheb0` targeting ``nxt = lv_state[0] + 1``."""
    nxt = lv_state[0] + 1
    omega = wp.where(nxt == levels - 1, 1.0, _CHEB_W1)
    _coarse_mask_restrict_cheb0_row(
        nxt, wp.tid(), caps, offsets, count, child_begin, child_end, order, l1, r_fine, omega, mask, b, x_out,
    )


@wp.func
def _prolong_l1_smooth_row(
    level: int,
    a: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    parent: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    mask: wp.array[int],
    x_coarse: wp.array[float],
    s_out: wp.array[float],
):
    if a < count[level]:
        off = offsets[level]
        coarse_off = offsets[level + 1]
        g = off + a
        sv = float(0.0)
        if mask[g] != 0 and l1[g] > 0.0:
            p = parent[g]
            qi = float(0.0)
            if p >= 0:
                qi = x_coarse[coarse_off + p]
            aq = float(0.0)
            for s in range(_STENCIL):
                j = neighbor[g, s]
                if j >= 0 and mask[off + j] != 0:
                    pj = parent[off + j]
                    if pj >= 0:
                        aq += stencil[g, s] * x_coarse[coarse_off + pj]
            sv = qi - aq / l1[g]
        s_out[a] = sv


@wp.kernel
def prolong_l1_smooth(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    parent: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    mask: wp.array[int],
    x_coarse: wp.array[float],
    s_out: wp.array[float],
):
    """First strictly sign-preserving L1-smoothed prolongation sweep ``s_out = (I - D_l1^-1 A) P_t x_coarse``."""
    _prolong_l1_smooth_row(level, wp.tid(), offsets, count, parent, stencil, neighbor, l1, mask, x_coarse, s_out)


@wp.kernel
def prolong_l1_smooth_lv(
    lv_state: wp.array[int],
    offsets: _ivec_levels,
    count: wp.array[int],
    parent: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    mask: wp.array[int],
    x_coarse: wp.array[float],
    s_out: wp.array[float],
):
    """Device-indexed variant of :func:`prolong_l1_smooth` for ``wp.capture_while`` V-cycle loops."""
    _prolong_l1_smooth_row(lv_state[0], wp.tid(), offsets, count, parent, stencil, neighbor, l1, mask, x_coarse, s_out)


@wp.func
def _l1_smooth_zero_rhs_row(
    level: int,
    a: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    mask: wp.array[int],
    s_in: wp.array[float],
    s_out: wp.array[float],
):
    if a < count[level]:
        off = offsets[level]
        g = off + a
        sv = float(0.0)
        if mask[g] != 0 and l1[g] > 0.0:
            asv = float(0.0)
            for s in range(_STENCIL):
                j = neighbor[g, s]
                if j >= 0:
                    asv += stencil[g, s] * s_in[j]
            sv = s_in[a] - asv / l1[g]
        s_out[a] = sv


@wp.kernel
def l1_smooth_zero_rhs(
    level: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    mask: wp.array[int],
    s_in: wp.array[float],
    s_out: wp.array[float],
):
    """Second strictly sign-preserving L1 prolongation smooth ``s_out = (I - D_l1^-1 A) s_in``."""
    _l1_smooth_zero_rhs_row(level, wp.tid(), offsets, count, stencil, neighbor, l1, mask, s_in, s_out)


@wp.kernel
def l1_smooth_zero_rhs_lv(
    lv_state: wp.array[int],
    offsets: _ivec_levels,
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    mask: wp.array[int],
    s_in: wp.array[float],
    s_out: wp.array[float],
):
    """Device-indexed variant of :func:`l1_smooth_zero_rhs` for ``wp.capture_while`` V-cycle loops."""
    _l1_smooth_zero_rhs_row(lv_state[0], wp.tid(), offsets, count, stencil, neighbor, l1, mask, s_in, s_out)


@wp.kernel
def level_as_and_rayleigh_tiles(
    level: int,
    blocks: int,
    single_world: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    node_world_l0: wp.array[int],
    coarse_world: wp.array[int],
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    s_in: wp.array[float],
    r_pre: wp.array[float],
    as_out: wp.array[float],
    partial: wp.array[wp.float64],
    gam_out: wp.array[float],
):
    """Fused ``as_out = A s_in`` and deterministic float64 per-world Rayleigh ``gam = clamp(s.r_pre / s.As, 0, 3)``."""
    w, kb, t = wp.tid()
    off = offsets[level]
    n_lv = count[level]
    s_num = wp.float64(0.0)
    s_den = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    a = kb * wp.block_dim() + t
    while a < n_lv:
        g = off + a
        mine = single_world != 0
        if not mine:
            wi = node_world_l0[a] if level == 0 else coarse_world[g]
            mine = wi == w
        if mine:
            val = float(0.0)
            if mask[g] != 0:
                for s in range(_STENCIL):
                    j = neighbor[g, s]
                    if j >= 0:
                        val += stencil[g, s] * s_in[j]
            as_out[a] = val
            sa = wp.float64(s_in[a])
            s_num += sa * wp.float64(r_pre[g])
            s_den += sa * wp.float64(val)
        a += stride
    t_num = wp.tile_sum(wp.tile(s_num))
    t_den = wp.tile_sum(wp.tile(s_den))
    if t == 0:
        if blocks == 1:
            num = t_num[0]
            den = t_den[0]
            gam = float(1.0)
            if den > wp.float64(1.0e-30):
                gam = float(wp.clamp(num / den, wp.float64(0.0), wp.float64(_RAYLEIGH_MAX)))
            gam_out[w] = gam
        else:
            base = (w * blocks + kb) * 2
            partial[base] = t_num[0]
            partial[base + 1] = t_den[0]


@wp.kernel
def level_as_and_rayleigh_tiles_lv(
    lv_state: wp.array[int],
    blocks: int,
    single_world: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    node_world_l0: wp.array[int],
    coarse_world: wp.array[int],
    mask: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    s_in: wp.array[float],
    r_pre: wp.array[float],
    as_out: wp.array[float],
    partial: wp.array[wp.float64],
    gam_out: wp.array[float],
):
    """Device-indexed variant of :func:`level_as_and_rayleigh_tiles` for ``wp.capture_while`` coarse loops."""
    w, kb, t = wp.tid()
    level = lv_state[0]
    off = offsets[level]
    n_lv = count[level]
    s_num = wp.float64(0.0)
    s_den = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    a = kb * wp.block_dim() + t
    while a < n_lv:
        g = off + a
        mine = single_world != 0
        if not mine:
            wi = node_world_l0[a] if level == 0 else coarse_world[g]
            mine = wi == w
        if mine:
            val = float(0.0)
            if mask[g] != 0:
                for s in range(_STENCIL):
                    j = neighbor[g, s]
                    if j >= 0:
                        val += stencil[g, s] * s_in[j]
            as_out[a] = val
            sa = wp.float64(s_in[a])
            s_num += sa * wp.float64(r_pre[g])
            s_den += sa * wp.float64(val)
        a += stride
    t_num = wp.tile_sum(wp.tile(s_num))
    t_den = wp.tile_sum(wp.tile(s_den))
    if t == 0:
        if blocks == 1:
            num = t_num[0]
            den = t_den[0]
            gam = float(1.0)
            if den > wp.float64(1.0e-30):
                gam = float(wp.clamp(num / den, wp.float64(0.0), wp.float64(_RAYLEIGH_MAX)))
            gam_out[w] = gam
        else:
            base = (w * blocks + kb) * 2
            partial[base] = t_num[0]
            partial[base + 1] = t_den[0]


@wp.kernel
def world_finalize_rayleigh(
    blocks: int,
    partial: wp.array[wp.float64],
    gam_out: wp.array[float],
):
    """Finalize deterministic per-world float64 Rayleigh scaling ``gam = clamp(num / den, 0, 3)``."""
    w = wp.tid()
    num = wp.float64(0.0)
    den = wp.float64(0.0)
    for kb in range(blocks):
        base = (w * blocks + kb) * 2
        num += partial[base]
        den += partial[base + 1]
    gam = float(1.0)
    if den > wp.float64(1.0e-30):
        gam = float(wp.clamp(num / den, wp.float64(0.0), wp.float64(_RAYLEIGH_MAX)))
    gam_out[w] = gam


@wp.func
def _rayleigh_and_cheb_post1_row(
    level: int,
    a: int,
    single_world: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    node_world_l0: wp.array[int],
    coarse_world: wp.array[int],
    l1: wp.array[float],
    mask: wp.array[int],
    gam: wp.array[float],
    s_in: wp.array[float],
    r_pre: wp.array[float],
    as_in: wp.array[float],
    omega: float,
    x_io: wp.array[float],
):
    if a < count[level]:
        off = offsets[level]
        g = off + a
        v = float(0.0)
        if mask[g] != 0 and l1[g] > 0.0:
            gw = float(1.0)
            if single_world != 0:
                gw = gam[0]
            else:
                wi = node_world_l0[a] if level == 0 else coarse_world[g]
                if wi >= 0 and wi < gam.shape[0]:
                    gw = gam[wi]
            x_mid = x_io[g] + gw * s_in[a]
            r_mid = r_pre[g] - gw * as_in[a]
            v = x_mid + omega * r_mid / l1[g]
        x_io[g] = v


@wp.kernel
def rayleigh_and_cheb_post1(
    level: int,
    single_world: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    node_world_l0: wp.array[int],
    coarse_world: wp.array[int],
    l1: wp.array[float],
    mask: wp.array[int],
    gam: wp.array[float],
    s_in: wp.array[float],
    r_pre: wp.array[float],
    as_in: wp.array[float],
    omega: float,
    x_io: wp.array[float],
):
    """Pointwise Rayleigh combine fused with 1st Chebyshev post-smooth reusing ``r_mid = r_pre - gam * As``."""
    _rayleigh_and_cheb_post1_row(
        level, wp.tid(), single_world, offsets, count, node_world_l0, coarse_world, l1, mask, gam,
        s_in, r_pre, as_in, omega, x_io,
    )


@wp.kernel
def rayleigh_and_cheb_post1_lv(
    lv_state: wp.array[int],
    single_world: int,
    offsets: _ivec_levels,
    count: wp.array[int],
    node_world_l0: wp.array[int],
    coarse_world: wp.array[int],
    l1: wp.array[float],
    mask: wp.array[int],
    gam: wp.array[float],
    s_in: wp.array[float],
    r_pre: wp.array[float],
    as_in: wp.array[float],
    omega: float,
    x_io: wp.array[float],
):
    """Device-indexed variant of :func:`rayleigh_and_cheb_post1` for ``wp.capture_while`` coarse loops."""
    _rayleigh_and_cheb_post1_row(
        lv_state[0], wp.tid(), single_world, offsets, count, node_world_l0, coarse_world, l1, mask, gam,
        s_in, r_pre, as_in, omega, x_io,
    )


@wp.kernel
def rayleigh_scale_rigid_e(
    mask: wp.array[int],
    world: wp.array[int],
    rz: wp.array[wp.float64],
    pap: wp.array[wp.float64],
    p: wp.array[float],
    e: wp.array[float],
):
    """Exact ``A_eff`` Rayleigh scaling ``e = clamp(rz / pap, 0, 3) * p`` when dynamic rigid bodies are coupled."""
    i = wp.tid()
    if mask[i] == 0:
        e[i] = 0.0
        return
    w = world[i]
    a = float(1.0)
    if w >= 0 and w < rz.shape[0]:
        papw = pap[w]
        if papw > wp.float64(1.0e-30):
            a = float(wp.clamp(rz[w] / papw, wp.float64(0.0), wp.float64(_RAYLEIGH_MAX)))
    e[i] = a * p[i]


@wp.kernel
def add_masked_vector(
    n: int,
    mask: wp.array[int],
    dx: wp.array[float],
    e_io: wp.array[float],
):
    """Accumulate ``e += dx`` on masked unknowns (zero on masked-out entries)."""
    i = wp.tid()
    if i >= n:
        return
    if mask[i] != 0:
        e_io[i] = e_io[i] + dx[i]
    else:
        e_io[i] = 0.0


@wp.kernel
def pressure_residual(
    strain_offsets: wp.array[int],
    strain_columns: wp.array[int],
    strain_values: wp.array[mat13],
    velocity: wp.array[wp.vec3],
    strain_rhs: wp.array[vec6],
    has_compliance: int,
    comp_offsets: wp.array[int],
    comp_columns: wp.array[int],
    comp_values: wp.array[mat66],
    active: wp.array[int],
    world: wp.array[int],
    status: wp.array[int],
    stress: wp.array[vec6],
    yield_params: wp.array[YieldParamVec],
    l1: wp.array[float],
    work_threshold: float,
    residual: wp.array[float],
    unknown: wp.array[int],
    has_work: wp.array[int],
):
    """Spherical strain residual ``r = -(rhs_0 + (B v)_0 + (C s)_0)`` and active unknown mask.

    A cell is an unknown while active, non-degenerate (``l1[i] > 0`` when ``l1`` is non-empty), in an iterating
    environment, with a non-degenerate feasible spherical stress interval ``[p_min_eff, p_max_eff]`` and residual not
    blocked against an active bound. When ``has_work`` is provided, raises ``has_work[0] = 1`` if any unknown cell has
    ``|r| >= work_threshold`` (or ``work_threshold <= 0``).
    """
    i = wp.tid()
    r = float(0.0)
    in_set = int(0)
    if active[i] != 0:
        piv_ok = True
        if l1.shape[0] > 0:
            piv_ok = l1[i] > 0.0
        gated = False
        if status.shape[0] > 0:
            w = world[i]
            if w >= 0 and w < status.shape[0]:
                gated = status[w] != 0
        if piv_ok and not gated:
            u = strain_rhs[i][0]
            for b in range(strain_offsets[i], strain_offsets[i + 1]):
                u += _STRESS_TO_VELOCITY * wp.dot(strain_values[b], velocity[strain_columns[b]])
            if has_compliance != 0:
                for b in range(comp_offsets[i], comp_offsets[i + 1]):
                    u += (comp_values[b] @ stress[comp_columns[b]])[0]
            sig = stress[i]
            s0 = sig[0]
            p_min_eff, p_max_eff = _effective_pressure_bounds(yield_params[i], sig)
            rr = -u
            blocked = (
                (p_max_eff <= p_min_eff)
                or (s0 >= p_max_eff and rr >= 0.0)
                or (s0 <= p_min_eff and rr <= 0.0)
            )
            if not blocked:
                r = rr
                in_set = 1
                if has_work.shape[0] > 0:
                    if work_threshold <= 0.0 or wp.abs(rr) >= work_threshold:
                        has_work[0] = 1
    residual[i] = r
    unknown[i] = in_set


@wp.func
def _world_rows(world_offsets: wp.array[int], ranged: int, w: int):
    beg = int(0)
    end = world_offsets[1]
    if ranged != 0:
        beg = world_offsets[w]
        end = world_offsets[w + 1]
    return beg, end


@wp.kernel
def world_finalize_f64(
    blocks: int,
    partial: wp.array[wp.float64],
    out0: wp.array[wp.float64],
    out1: wp.array[wp.float64],
):
    """Per world: add block partials (2 float64 components) in deterministic block order."""
    w = wp.tid()
    s0 = wp.float64(0.0)
    s1 = wp.float64(0.0)
    for kb in range(blocks):
        base = (w * blocks + kb) * 2
        s0 += partial[base]
        s1 += partial[base + 1]
    if out0.shape[0] > 0:
        out0[w] = s0
    if out1.shape[0] > 0:
        out1[w] = s1


@wp.kernel
def remove_closed_constant_mode_masked(
    mask: wp.array[int],
    world: wp.array[int],
    total: wp.array[float],
    count: wp.array[float],
    dirichlet: wp.array[float],
    rigid: wp.array[float],
    x: wp.array[float],
    b_copy: wp.array[float],
):
    """Project out the constant null mode on unknown cells of closed static cavities, optionally copying into ``b``."""
    i = wp.tid()
    val = float(0.0)
    if mask[i] != 0:
        val = x[i]
        w = world[i]
        if w >= 0 and w < total.shape[0]:
            if dirichlet[w] == 0.0 and count[w] > 0.0 and rigid[w] == 0.0:
                val = val - total[w] / count[w]
                x[i] = val
    if b_copy.shape[0] > 0:
        b_copy[i] = val


@wp.kernel
def cg_init_p_and_rz_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    mask: wp.array[int],
    world: wp.array[int],
    r: wp.array[float],
    z: wp.array[float],
    p: wp.array[float],
    e: wp.array[float],
    partial: wp.array[wp.float64],
    rz: wp.array[wp.float64],
):
    """Initialize PCG direction ``p = mask * z``, zero ``e``, and compute ``rz[w] = r . p`` in float64."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    acc = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if world[i] == w:
            pv = wp.where(mask[i] != 0, z[i], 0.0)
            p[i] = pv
            e[i] = 0.0
            acc += wp.float64(r[i]) * wp.float64(pv)
        i += stride
    tot = wp.tile_sum(wp.tile(acc))
    if t == 0:
        if blocks == 1:
            rz[w] = tot[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tot[0]
            partial[base + 1] = wp.float64(0.0)


@wp.kernel
def cg_ap_and_pap_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    mask: wp.array[int],
    world: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    p: wp.array[float],
    ap: wp.array[float],
    partial: wp.array[wp.float64],
    pap: wp.array[wp.float64],
):
    """Compute ``ap = A_held p`` on masked unknowns and reduce ``pap[w] = p . ap`` in float64."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    acc = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if world[i] == w:
            val = float(0.0)
            if mask[i] != 0:
                for s in range(_STENCIL):
                    j = neighbor[i, s]
                    if j >= 0 and mask[j] != 0:
                        val += stencil[i, s] * p[j]
            ap[i] = val
            acc += wp.float64(p[i]) * wp.float64(val)
        i += stride
    tot = wp.tile_sum(wp.tile(acc))
    if t == 0:
        if blocks == 1:
            pap[w] = tot[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tot[0]
            partial[base + 1] = wp.float64(0.0)


@wp.kernel
def cg_ap_rigid_and_pap_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    mask: wp.array[int],
    world: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    strain_offsets: wp.array[int],
    strain_columns: wp.array[int],
    strain_values: wp.array[mat13],
    node_kind: wp.array[int],
    node_normal: wp.array[wp.vec3],
    node_body: wp.array[int],
    node_c: wp.array[wp.spatial_vector],
    body_dq: wp.array[wp.spatial_vector],
    p: wp.array[float],
    ap: wp.array[float],
    partial: wp.array[wp.float64],
    pap: wp.array[wp.float64],
):
    """Compute ``ap = A_eff p = (A_held + Schur_rigid) p`` on masked unknowns and reduce ``pap[w] = p . ap``."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    acc = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if world[i] == w:
            val = float(0.0)
            if mask[i] != 0:
                for s in range(_STENCIL):
                    j = neighbor[i, s]
                    if j >= 0 and mask[j] != 0:
                        val += stencil[i, s] * p[j]
                for b in range(strain_offsets[i], strain_offsets[i + 1]):
                    v = strain_columns[b]
                    if node_kind[v] == _NODE_RIGID:
                        sv = wp.dot(node_c[v], body_dq[node_body[v]])
                        val += _STRESS_TO_VELOCITY * wp.dot(strain_values[b], node_normal[v]) * sv
            ap[i] = val
            acc += wp.float64(p[i]) * wp.float64(val)
        i += stride
    tot = wp.tile_sum(wp.tile(acc))
    if t == 0:
        if blocks == 1:
            pap[w] = tot[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tot[0]
            partial[base + 1] = wp.float64(0.0)


@wp.kernel
def cg_update_er(
    mask: wp.array[int],
    world: wp.array[int],
    rz: wp.array[wp.float64],
    pap: wp.array[wp.float64],
    p: wp.array[float],
    ap: wp.array[float],
    update_r: int,
    e: wp.array[float],
    r: wp.array[float],
    b_out: wp.array[float],
):
    """Update ``e += alpha p`` and optionally ``r -= alpha ap`` (copying ``r`` to ``b_out`` for the next V-cycle)."""
    i = wp.tid()
    if mask[i] == 0:
        if update_r != 0:
            b_out[i] = 0.0
        return
    w = world[i]
    a = float(0.0)
    if w >= 0 and w < rz.shape[0]:
        rzw = rz[w]
        papw = pap[w]
        if rzw > wp.float64(0.0) and papw > wp.float64(0.0):
            a = float(rzw / papw)
    e[i] = e[i] + a * p[i]
    if update_r != 0:
        rn = r[i] - a * ap[i]
        r[i] = rn
        b_out[i] = rn


@wp.kernel
def world_masked_dot_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    mask: wp.array[int],
    world: wp.array[int],
    a: wp.array[float],
    b: wp.array[float],
    partial: wp.array[wp.float64],
    out: wp.array[wp.float64],
):
    """Per-world masked inner product ``sum_{mask[i]!=0} a[i] * b[i]`` in float64."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    acc = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if world[i] == w and mask[i] != 0:
            acc += wp.float64(a[i]) * wp.float64(b[i])
        i += stride
    tot = wp.tile_sum(wp.tile(acc))
    if t == 0:
        if blocks == 1:
            out[w] = tot[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tot[0]
            partial[base + 1] = wp.float64(0.0)


@wp.kernel
def cg_update_p(
    mask: wp.array[int],
    world: wp.array[int],
    rz_old: wp.array[wp.float64],
    rz_new: wp.array[wp.float64],
    z: wp.array[float],
    p: wp.array[float],
):
    """Update PCG search direction ``p = z + (rz_new / rz_old) p`` on masked unknowns (zero if no descent)."""
    i = wp.tid()
    if mask[i] == 0:
        p[i] = 0.0
        return
    w = world[i]
    pv = float(0.0)
    if w >= 0 and w < rz_old.shape[0]:
        rn = rz_new[w]
        ro = rz_old[w]
        if rn > wp.float64(0.0) and ro > wp.float64(0.0):
            pv = z[i] + float(rn / ro) * p[i]
    p[i] = pv


@wp.kernel
def clamp_and_apply_trial_pressure(
    active: wp.array[int],
    mask: wp.array[int],
    e: wp.array[float],
    yield_params: wp.array[YieldParamVec],
    stress: wp.array[vec6],
    s0_saved: wp.array[float],
    d_trial: wp.array[float],
    delta_stress: wp.array[vec6],
):
    """Save current spherical stress, clamp ``e`` to feasible bounds, apply trial delta to stress and ``delta_stress``."""
    i = wp.tid()
    sig = stress[i]
    s0 = sig[0]
    s0_saved[i] = s0
    d = float(0.0)
    if active[i] != 0 and mask[i] != 0:
        p_min_eff, p_max_eff = _effective_pressure_bounds(yield_params[i], sig)
        d = wp.clamp(e[i], p_min_eff - s0, wp.max(p_max_eff - s0, 0.0))
        sig[0] = s0 + d
        stress[i] = sig
    d_trial[i] = d
    delta_stress[i] = vec6(d, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def save_fista_prev(
    only_contact_vel: int,
    node_kind: wp.array[int],
    collider_friction: wp.array[float],
    vel: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    cv: wp.array[wp.vec3],
    vel_prev: wp.array[wp.vec3],
    lam_prev: wp.array[wp.vec3],
    cv_prev: wp.array[wp.vec3],
):
    """Save pre-FISTA velocities (contact nodes only when ``only_contact_vel != 0``), active impulses and collider velocities."""
    i = wp.tid()
    if i < vel.shape[0]:
        if only_contact_vel == 0 or node_kind[i] != _NODE_FREE:
            vel_prev[i] = vel[i]
    if i < lam.shape[0] and i < collider_friction.shape[0] and collider_friction[i] >= 0.0:
        lam_prev[i] = lam[i]
    if i < cv.shape[0]:
        cv_prev[i] = cv[i]


@wp.kernel
def save_coupled_state(
    collider_friction: wp.array[float],
    vel: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    cv: wp.array[wp.vec3],
    vel_0: wp.array[wp.vec3],
    lam_0: wp.array[wp.vec3],
    cv_0: wp.array[wp.vec3],
):
    """Save pre-correction velocities, active contact impulses and (when rigid) collider velocities in one launch."""
    i = wp.tid()
    if i < vel.shape[0]:
        vel_0[i] = vel[i]
    if i < lam.shape[0] and i < collider_friction.shape[0] and collider_friction[i] >= 0.0:
        lam_0[i] = lam[i]
    if i < cv.shape[0]:
        cv_0[i] = cv[i]


@wp.kernel
def fista_contact_extrapolate(
    beta: float,
    only_contact_vel: int,
    node_kind: wp.array[int],
    vel_gate: EnvironmentGate,
    col_gate: EnvironmentGate,
    vel: wp.array[wp.vec3],
    vel_prev: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    lam_prev: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    cv: wp.array[wp.vec3],
    cv_prev: wp.array[wp.vec3],
):
    """FISTA extrapolation on contact-touched velocity nodes, active contact impulses and collider velocities."""
    i = wp.tid()
    if i < vel.shape[0]:
        if (only_contact_vel == 0 or node_kind[i] != _NODE_FREE) and not environment_stopped(vel_gate, i):
            v = vel[i]
            vel[i] = v + beta * (v - vel_prev[i])
            vel_prev[i] = v
    if i < lam.shape[0] or i < cv.shape[0]:
        if not environment_stopped(col_gate, i):
            if i < lam.shape[0] and i < collider_friction.shape[0] and collider_friction[i] >= 0.0:
                l = lam[i]
                lam[i] = l + beta * (l - lam_prev[i])
                lam_prev[i] = l
            if i < cv.shape[0]:
                c = cv[i]
                cv[i] = c + beta * (c - cv_prev[i])
                cv_prev[i] = c


@wp.kernel
def fista_contact_extrapolate_indexed(
    fista_state: wp.array[int],
    only_contact_vel: int,
    node_kind: wp.array[int],
    vel_gate: EnvironmentGate,
    col_gate: EnvironmentGate,
    vel: wp.array[wp.vec3],
    vel_prev: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    lam_prev: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    cv: wp.array[wp.vec3],
    cv_prev: wp.array[wp.vec3],
):
    """Device-indexed FISTA extrapolation for ``wp.capture_while`` (no-op on the final unextrapolated pass)."""
    k = fista_state[0]
    if k >= _FISTA_CONTACT_PASSES - 1:
        return
    beta = _FISTA_BETA_VEC[k]
    i = wp.tid()
    if i < vel.shape[0]:
        if (only_contact_vel == 0 or node_kind[i] != _NODE_FREE) and not environment_stopped(vel_gate, i):
            v = vel[i]
            vel[i] = v + beta * (v - vel_prev[i])
            vel_prev[i] = v
    if i < lam.shape[0] or i < cv.shape[0]:
        if not environment_stopped(col_gate, i):
            if i < lam.shape[0] and i < collider_friction.shape[0] and collider_friction[i] >= 0.0:
                l = lam[i]
                lam[i] = l + beta * (l - lam_prev[i])
                lam_prev[i] = l
            if i < cv.shape[0]:
                c = cv[i]
                cv[i] = c + beta * (c - cv_prev[i])
                cv_prev[i] = c


@wp.kernel
def save_fista_prev_compact(
    col_stride: int,
    vel_stride: int,
    active_contacts: wp.array[int],
    active_col_count: wp.array[int],
    active_vels: wp.array[int],
    active_vel_count: wp.array[int],
    vel: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    vel_prev: wp.array[wp.vec3],
    lam_prev: wp.array[wp.vec3],
):
    """Save pre-FISTA velocities and impulses on active subgrid contact nodes/rows only."""
    tid = wp.tid()
    if tid < vel_stride:
        n_v = active_vel_count[0]
        k = tid
        while k < n_v:
            u = active_vels[k]
            vel_prev[u] = vel[u]
            k += vel_stride
    if tid < col_stride:
        n_c = active_col_count[0]
        k = tid
        while k < n_c:
            c = active_contacts[k]
            lam_prev[c] = lam[c]
            k += col_stride


@wp.kernel
def save_coupled_state_compact(
    col_stride: int,
    active_contacts: wp.array[int],
    active_col_count: wp.array[int],
    vel: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    vel_0: wp.array[wp.vec3],
    lam_0: wp.array[wp.vec3],
):
    """Save pre-correction velocities and active contact impulses (non-rigid subgrid compact path)."""
    tid = wp.tid()
    if tid < vel.shape[0]:
        vel_0[tid] = vel[tid]
    if tid < col_stride:
        n_c = active_col_count[0]
        k = tid
        while k < n_c:
            c = active_contacts[k]
            lam_0[c] = lam[c]
            k += col_stride


@wp.func
def _fista_subgrid_solve_lam_step(
    tid: int,
    stride: int,
    extrap: int,
    beta: float,
    active_contacts: wp.array[int],
    active_col_count: wp.array[int],
    col_gate: EnvironmentGate,
    velocity: wp.array[wp.vec3],
    c_offsets: wp.array[int],
    c_columns: wp.array[int],
    c_values: wp.array[float],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_viscous_drag: wp.array[float],
    collider_bilateral: wp.array[wp.int8],
    collider_normals: wp.array[wp.vec3],
    collider_delassus_diagonal: wp.array[float],
    collider_velocities: wp.array[wp.vec3],
    impulse: wp.array[wp.vec3],
    impulse_prev: wp.array[wp.vec3],
    delta_impulse: wp.array[wp.vec3],
):
    n_act = active_col_count[0]
    k = tid
    while k < n_act:
        i = active_contacts[k]
        if environment_stopped(col_gate, i):
            delta_impulse[i] = wp.vec3(0.0)
        else:
            w = collider_delassus_diagonal[i]
            friction_coeff = collider_friction[i]
            l_new = impulse[i]
            if w > 0.0 and friction_coeff >= 0.0:
                beg = c_offsets[i]
                end = c_offsets[i + 1]
                u0 = -collider_velocities[i]
                for b in range(beg, end):
                    u_i = c_columns[b]
                    u0 += c_values[b] * velocity[u_i]
                n = collider_normals[i]
                if is_contact_bilateral(collider_bilateral, i):
                    u = solve_coulomb_isotropic_bilateral(friction_coeff, n, u0 - l_new * w)
                else:
                    u = solve_coulomb_isotropic(friction_coeff, n, u0 - (l_new + collider_adhesion[i] * n) * w)
                u = viscous_wall_shear(u, n, w, contact_viscous_drag(collider_viscous_drag, i))
                delta_lambda = (u - u0) / w
                l_new = l_new + delta_lambda
                delta_impulse[i] = delta_lambda
            if extrap != 0 and friction_coeff >= 0.0:
                impulse[i] = l_new + beta * (l_new - impulse_prev[i])
                impulse_prev[i] = l_new
            else:
                impulse[i] = l_new
        k += stride


@wp.kernel
def fista_subgrid_solve_lam_compact(
    stride: int,
    extrap: int,
    beta: float,
    active_contacts: wp.array[int],
    active_col_count: wp.array[int],
    col_gate: EnvironmentGate,
    velocity: wp.array[wp.vec3],
    c_offsets: wp.array[int],
    c_columns: wp.array[int],
    c_values: wp.array[float],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_viscous_drag: wp.array[float],
    collider_bilateral: wp.array[wp.int8],
    collider_normals: wp.array[wp.vec3],
    collider_delassus_diagonal: wp.array[float],
    collider_velocities: wp.array[wp.vec3],
    impulse: wp.array[wp.vec3],
    impulse_prev: wp.array[wp.vec3],
    delta_impulse: wp.array[wp.vec3],
):
    """Fused compact subgrid contact solve + FISTA impulse extrapolation (bitwise equal to unfused pass)."""
    _fista_subgrid_solve_lam_step(
        wp.tid(), stride, extrap, beta, active_contacts, active_col_count, col_gate, velocity,
        c_offsets, c_columns, c_values, collider_friction, collider_adhesion, collider_viscous_drag,
        collider_bilateral, collider_normals, collider_delassus_diagonal, collider_velocities,
        impulse, impulse_prev, delta_impulse,
    )


@wp.kernel
def fista_subgrid_solve_lam_compact_indexed(
    fista_state: wp.array[int],
    stride: int,
    active_contacts: wp.array[int],
    active_col_count: wp.array[int],
    col_gate: EnvironmentGate,
    velocity: wp.array[wp.vec3],
    c_offsets: wp.array[int],
    c_columns: wp.array[int],
    c_values: wp.array[float],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_viscous_drag: wp.array[float],
    collider_bilateral: wp.array[wp.int8],
    collider_normals: wp.array[wp.vec3],
    collider_delassus_diagonal: wp.array[float],
    collider_velocities: wp.array[wp.vec3],
    impulse: wp.array[wp.vec3],
    impulse_prev: wp.array[wp.vec3],
    delta_impulse: wp.array[wp.vec3],
):
    """Device-indexed fused compact subgrid contact solve + FISTA impulse extrapolation for ``wp.capture_while``."""
    k_pass = fista_state[0]
    extrap = wp.where(k_pass < _FISTA_CONTACT_PASSES - 1, 1, 0)
    beta = _FISTA_BETA_VEC[k_pass]
    _fista_subgrid_solve_lam_step(
        wp.tid(), stride, extrap, beta, active_contacts, active_col_count, col_gate, velocity,
        c_offsets, c_columns, c_values, collider_friction, collider_adhesion, collider_viscous_drag,
        collider_bilateral, collider_normals, collider_delassus_diagonal, collider_velocities,
        impulse, impulse_prev, delta_impulse,
    )


@wp.func
def _fista_subgrid_apply_vel_step(
    tid: int,
    stride: int,
    extrap: int,
    beta: float,
    active_vels: wp.array[int],
    active_vel_count: wp.array[int],
    vel_gate: EnvironmentGate,
    tr_offsets: wp.array[int],
    tr_columns: wp.array[int],
    tr_values: wp.array[float],
    collider_friction: wp.array[float],
    inv_mass: wp.array[float],
    delta_impulse: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    velocities_prev: wp.array[wp.vec3],
):
    n_act = active_vel_count[0]
    k = tid
    while k < n_act:
        u_i = active_vels[k]
        beg = tr_offsets[u_i]
        end = tr_offsets[u_i + 1]
        delta_f = wp.vec3(0.0)
        for b in range(beg, end):
            c = tr_columns[b]
            if collider_friction[c] >= 0.0:
                delta_f += tr_values[b] * delta_impulse[c]
        v_new = velocities[u_i] + inv_mass[u_i] * delta_f
        if extrap != 0 and not environment_stopped(vel_gate, u_i):
            velocities[u_i] = v_new + beta * (v_new - velocities_prev[u_i])
            velocities_prev[u_i] = v_new
        else:
            velocities[u_i] = v_new
        k += stride


@wp.kernel
def fista_subgrid_apply_vel_compact(
    stride: int,
    extrap: int,
    beta: float,
    active_vels: wp.array[int],
    active_vel_count: wp.array[int],
    vel_gate: EnvironmentGate,
    tr_offsets: wp.array[int],
    tr_columns: wp.array[int],
    tr_values: wp.array[float],
    collider_friction: wp.array[float],
    inv_mass: wp.array[float],
    delta_impulse: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    velocities_prev: wp.array[wp.vec3],
):
    """Fused compact subgrid impulse scatter + FISTA velocity extrapolation (bitwise equal to unfused pass)."""
    _fista_subgrid_apply_vel_step(
        wp.tid(), stride, extrap, beta, active_vels, active_vel_count, vel_gate,
        tr_offsets, tr_columns, tr_values, collider_friction, inv_mass,
        delta_impulse, velocities, velocities_prev,
    )


@wp.kernel
def fista_subgrid_apply_vel_compact_indexed(
    fista_state: wp.array[int],
    stride: int,
    active_vels: wp.array[int],
    active_vel_count: wp.array[int],
    vel_gate: EnvironmentGate,
    tr_offsets: wp.array[int],
    tr_columns: wp.array[int],
    tr_values: wp.array[float],
    collider_friction: wp.array[float],
    inv_mass: wp.array[float],
    delta_impulse: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    velocities_prev: wp.array[wp.vec3],
):
    """Device-indexed fused compact subgrid impulse scatter + FISTA velocity extrapolation for ``wp.capture_while``."""
    k_pass = fista_state[0]
    extrap = wp.where(k_pass < _FISTA_CONTACT_PASSES - 1, 1, 0)
    beta = _FISTA_BETA_VEC[k_pass]
    _fista_subgrid_apply_vel_step(
        wp.tid(), stride, extrap, beta, active_vels, active_vel_count, vel_gate,
        tr_offsets, tr_columns, tr_values, collider_friction, inv_mass,
        delta_impulse, velocities, velocities_prev,
    )


@wp.kernel
def contact_node_world(
    nodal: int,
    single_world: int,
    c_offsets: wp.array[int],
    c_columns: wp.array[int],
    vel_world: wp.array[int],
    col_world: wp.array[int],
):
    """World of each contact row: 0 for single-world solves, else world of its velocity node(s)."""
    c = wp.tid()
    if single_world != 0:
        col_world[c] = 0
        return
    w = int(-1)
    if nodal != 0:
        if c < vel_world.shape[0]:
            w = vel_world[c]
    else:
        for b in range(c_offsets[c], c_offsets[c + 1]):
            if w < 0:
                u = c_columns[b]
                if u < vel_world.shape[0]:
                    w = vel_world[u]
    col_world[c] = w


@wp.kernel
def world_vel_lq_tiles(
    blocks: int,
    vel_offsets: wp.array[int],
    ranged: int,
    single_world: int,
    n_vel: int,
    vel_world: wp.array[int],
    inv_volume: wp.array[float],
    vel0: wp.array[wp.vec3],
    vel1: wp.array[wp.vec3],
    partial: wp.array[wp.float64],
    out_L: wp.array[wp.float64],
    out_Q: wp.array[wp.float64],
):
    """Velocity contribution to exact coupled dual energy: ``L_v = -sum m (v0 . dv)``, ``Q_v = sum m |dv|^2``."""
    w, kb, t = wp.tid()
    beg = int(0)
    end = n_vel
    if ranged != 0:
        beg = vel_offsets[w]
        end = vel_offsets[w + 1]
    sL = wp.float64(0.0)
    sQ = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    v = beg + kb * wp.block_dim() + t
    while v < end:
        mine = single_world != 0 or ranged != 0
        if not mine:
            mine = vel_world[v] == w
        if mine:
            iv = inv_volume[v]
            if iv > 0.0:
                m = wp.float64(1.0) / wp.float64(iv)
                v0 = vel0[v]
                v1 = vel1[v]
                dx = wp.float64(v1[0]) - wp.float64(v0[0])
                dy = wp.float64(v1[1]) - wp.float64(v0[1])
                dz = wp.float64(v1[2]) - wp.float64(v0[2])
                sL -= m * (wp.float64(v0[0]) * dx + wp.float64(v0[1]) * dy + wp.float64(v0[2]) * dz)
                sQ += m * (dx * dx + dy * dy + dz * dz)
        v += stride
    tL = wp.tile_sum(wp.tile(sL))
    tQ = wp.tile_sum(wp.tile(sQ))
    if t == 0:
        if blocks == 1:
            out_L[w] = tL[0]
            out_Q[w] = tQ[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tL[0]
            partial[base + 1] = tQ[0]


@wp.kernel
def world_strain_lq_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    active: wp.array[int],
    world: wp.array[int],
    strain_rhs: wp.array[vec6],
    has_compliance: int,
    comp_offsets: wp.array[int],
    comp_columns: wp.array[int],
    comp_values: wp.array[mat66],
    stress_cur: wp.array[vec6],
    s0_saved: wp.array[float],
    d_trial: wp.array[float],
    partial: wp.array[wp.float64],
    out_L: wp.array[wp.float64],
    out_Q: wp.array[wp.float64],
):
    """Strain/compliance contribution to exact coupled dual energy: ``L_s = -(rhs + C s0)_0 . d``, ``Q_s = d . C_00 d``."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    sL = wp.float64(0.0)
    sQ = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if active[i] != 0 and world[i] == w:
            di = wp.float64(d_trial[i])
            if di != wp.float64(0.0):
                lin = wp.float64(strain_rhs[i][0])
                quad = wp.float64(0.0)
                if has_compliance != 0:
                    for b in range(comp_offsets[i], comp_offsets[i + 1]):
                        j = comp_columns[b]
                        blk = comp_values[b]
                        sj = stress_cur[j]
                        sj[0] = s0_saved[j]
                        lin += wp.float64((blk @ sj)[0])
                        quad += wp.float64(blk[0, 0]) * wp.float64(d_trial[j])
                sL -= lin * di
                sQ += di * quad
        i += stride
    tL = wp.tile_sum(wp.tile(sL))
    tQ = wp.tile_sum(wp.tile(sQ))
    if t == 0:
        if blocks == 1:
            out_L[w] = tL[0]
            out_Q[w] = tQ[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tL[0]
            partial[base + 1] = tQ[0]


@wp.kernel
def world_contact_lq_tiles(
    blocks: int,
    col_offsets: wp.array[int],
    ranged: int,
    single_world: int,
    n_col: int,
    col_world: wp.array[int],
    collider_friction: wp.array[float],
    has_rigidity: int,
    lam0: wp.array[wp.vec3],
    lam1: wp.array[wp.vec3],
    cv0: wp.array[wp.vec3],
    cv1: wp.array[wp.vec3],
    partial: wp.array[wp.float64],
    out_L: wp.array[wp.float64],
    out_Q: wp.array[wp.float64],
):
    """Contact/rigid contribution to exact coupled dual energy: ``L_c = sum cv0 . dlam``, ``Q_c = sum (-dlam . dcv)``."""
    w, kb, t = wp.tid()
    beg = int(0)
    end = n_col
    if ranged != 0:
        beg = col_offsets[w]
        end = col_offsets[w + 1]
    sL = wp.float64(0.0)
    sQ = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    c = beg + kb * wp.block_dim() + t
    while c < end:
        mine = single_world != 0 or ranged != 0
        if not mine:
            mine = col_world[c] == w
        if mine and collider_friction[c] >= 0.0:
            l0 = lam0[c]
            l1 = lam1[c]
            dlx = wp.float64(l1[0]) - wp.float64(l0[0])
            dly = wp.float64(l1[1]) - wp.float64(l0[1])
            dlz = wp.float64(l1[2]) - wp.float64(l0[2])
            if c < cv0.shape[0]:
                v0 = cv0[c]
                sL += wp.float64(v0[0]) * dlx + wp.float64(v0[1]) * dly + wp.float64(v0[2]) * dlz
                if has_rigidity != 0 and c < cv1.shape[0]:
                    v1 = cv1[c]
                    dcx = wp.float64(v1[0]) - wp.float64(v0[0])
                    dcy = wp.float64(v1[1]) - wp.float64(v0[1])
                    dcz = wp.float64(v1[2]) - wp.float64(v0[2])
                    sQ -= dlx * dcx + dly * dcy + dlz * dcz
        c += stride
    tL = wp.tile_sum(wp.tile(sL))
    tQ = wp.tile_sum(wp.tile(sQ))
    if t == 0:
        if blocks == 1:
            out_L[w] = tL[0]
            out_Q[w] = tQ[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tL[0]
            partial[base + 1] = tQ[0]


@wp.kernel
def world_contact_lq_compact_tiles(
    blocks: int,
    col_offsets: wp.array[int],
    ranged: int,
    single_world: int,
    active_contacts: wp.array[int],
    active_col_count: wp.array[int],
    col_world: wp.array[int],
    lam0: wp.array[wp.vec3],
    lam1: wp.array[wp.vec3],
    cv0: wp.array[wp.vec3],
    partial: wp.array[wp.float64],
    out_L: wp.array[wp.float64],
    out_Q: wp.array[wp.float64],
):
    """Active-contact compacted dual-energy reduction ``L_c = sum cv0 . dlam`` (non-rigid, Q_c = 0)."""
    w, kb, t = wp.tid()
    n_act = active_col_count[0]
    sL = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    k = kb * wp.block_dim() + t
    while k < n_act:
        c = active_contacts[k]
        mine = single_world != 0
        if not mine:
            if ranged != 0:
                mine = c >= col_offsets[w] and c < col_offsets[w + 1]
            else:
                mine = col_world[c] == w
        if mine and c < cv0.shape[0]:
            l0 = lam0[c]
            l1 = lam1[c]
            v0 = cv0[c]
            dlx = wp.float64(l1[0]) - wp.float64(l0[0])
            dly = wp.float64(l1[1]) - wp.float64(l0[1])
            dlz = wp.float64(l1[2]) - wp.float64(l0[2])
            sL += wp.float64(v0[0]) * dlx + wp.float64(v0[1]) * dly + wp.float64(v0[2]) * dlz
        k += stride
    tL = wp.tile_sum(wp.tile(sL))
    if t == 0:
        if blocks == 1:
            out_L[w] = tL[0]
            out_Q[w] = wp.float64(0.0)
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tL[0]
            partial[base + 1] = wp.float64(0.0)


@wp.kernel
def compute_coupled_step_scale(
    L_v: wp.array[wp.float64],
    Q_v: wp.array[wp.float64],
    L_s: wp.array[wp.float64],
    Q_s: wp.array[wp.float64],
    L_c: wp.array[wp.float64],
    Q_c: wp.array[wp.float64],
    t_star: wp.array[float],
):
    """Optimal monotone convex-blend weight ``t* = clamp(L / Q, 0, 1)`` per world."""
    w = wp.tid()
    L = L_v[w] + L_s[w] + L_c[w]
    Q = Q_v[w] + Q_s[w] + wp.max(wp.float64(0.0), Q_c[w])
    t = float(0.0)
    if L > wp.float64(0.0) and Q > wp.float64(0.0):
        t = wp.clamp(float(L / Q), 0.0, 1.0)
    t_star[w] = t


@wp.kernel
def compute_warmstart_step_scale(
    L_v: wp.array[wp.float64],
    Q_v: wp.array[wp.float64],
    L_s: wp.array[wp.float64],
    Q_s: wp.array[wp.float64],
    L_c: wp.array[wp.float64],
    Q_c: wp.array[wp.float64],
    t_ws: wp.array[float],
):
    """Warmstart dual-energy guard: keep ``t = 1`` if ``E(1) <= E(0)`` (``2 L >= Q``), else ``clamp(L / Q, 0, 1)``."""
    w = wp.tid()
    L = L_v[w] + L_s[w] + L_c[w]
    Q = Q_v[w] + Q_s[w] + wp.max(wp.float64(0.0), Q_c[w])
    t = float(1.0)
    if Q > wp.float64(0.0) and wp.float64(2.0) * L < Q:
        if L > wp.float64(0.0):
            t = wp.clamp(float(L / Q), 0.0, 1.0)
        else:
            t = 0.0
    t_ws[w] = t


@wp.kernel
def world_spherical_residual_sq_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    single_world: int,
    n_strain: int,
    world: wp.array[int],
    status: wp.array[int],
    delta_stress: wp.array[vec6],
    delassus_diagonal: wp.array[vec6],
    stress: wp.array[vec6],
    yield_params: wp.array[YieldParamVec],
    partial: wp.array[wp.float64],
    out_sph_sq: wp.array[wp.float64],
):
    """Per-world squared free-interior spherical strain residual ``sum_{free i} (D_0 * ds_0)^2`` in float64.

    Restricts the sum to cells strictly inside their feasible spherical interval ``(p_min_eff, p_max_eff)`` at the
    current deviatoric stress so cells pinned on a frictional yield cone (whose ``ds_0`` is coupled to ``s_dev`` by
    the cone projection rather than free pressure) do not falsely trigger spherical-only preconditioning.
    """
    w, kb, t = wp.tid()
    beg = int(0)
    end = n_strain
    if ranged != 0:
        beg = world_offsets[w]
        end = world_offsets[w + 1]
    acc = wp.float64(0.0)
    gated = False
    if status.shape[0] > 0 and w < status.shape[0]:
        gated = status[w] != 0
    if not gated:
        check_cone = stress.shape[0] > 0 and yield_params.shape[0] > 0
        stride = blocks * wp.block_dim()
        i = beg + kb * wp.block_dim() + t
        while i < end:
            if single_world != 0 or ranged != 0 or world[i] == w:
                free = True
                if check_cone:
                    sig = stress[i]
                    s0 = sig[0]
                    p_min_eff, p_max_eff = _effective_pressure_bounds(yield_params[i], sig)
                    tol = 1.0e-5 * wp.abs(s0)
                    free = (s0 - p_min_eff > tol) and (p_max_eff - s0 > tol)
                if free:
                    rs = wp.float64(delassus_diagonal[i][0]) * wp.float64(delta_stress[i][0])
                    acc += rs * rs
            i += stride
    tot = wp.tile_sum(wp.tile(acc))
    if t == 0:
        if blocks == 1:
            out_sph_sq[w] = tot[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tot[0]
            partial[base + 1] = wp.float64(0.0)


@wp.kernel
def gate_spherical_dominance(
    world_count: int,
    status: wp.array[int],
    sph_sq: wp.array[wp.float64],
    total_residual: wp.array2d[float],
    has_work: wp.array[int],
):
    """Keep ``has_work[0] = 1`` only when the spherical subspace carries at least half the squared residual."""
    if has_work[0] == 0:
        return
    dom = int(0)
    n_res = total_residual.shape[1]
    if n_res >= world_count:
        for w in range(world_count):
            gated = False
            if status.shape[0] > 0 and w < status.shape[0]:
                gated = status[w] != 0
            if not gated:
                rtot = wp.float64(total_residual[0, w])
                if wp.float64(2.0) * sph_sq[w] >= rtot and sph_sq[w] > wp.float64(0.0):
                    dom = 1
    elif n_res == 1:
        sum_sph = wp.float64(0.0)
        for w in range(world_count):
            gated = False
            if status.shape[0] > 0 and w < status.shape[0]:
                gated = status[w] != 0
            if not gated:
                sum_sph += sph_sq[w]
        rtot = wp.float64(total_residual[0, 0])
        if wp.float64(2.0) * sum_sph >= rtot and sum_sph > wp.float64(0.0):
            dom = 1
    has_work[0] = dom


@wp.kernel
def gate_spherical_dominance_cond(
    condition: wp.array[int],
    world_count: int,
    status: wp.array[int],
    sph_sq: wp.array[wp.float64],
    total_residual: wp.array2d[float],
    sph_dominant: wp.array[int],
):
    """Set ``sph_dominant[0] = 1`` iff iterating and any active world has ``2 ||r_sph||^2 >= ||r||^2``."""
    if condition[0] == 0:
        sph_dominant[0] = 0
        return
    dom = int(0)
    n_res = total_residual.shape[1]
    if n_res >= world_count:
        for w in range(world_count):
            gated = False
            if status.shape[0] > 0 and w < status.shape[0]:
                gated = status[w] != 0
            if not gated:
                rtot = wp.float64(total_residual[0, w])
                if wp.float64(2.0) * sph_sq[w] >= rtot and sph_sq[w] > wp.float64(0.0):
                    dom = 1
    elif n_res == 1:
        sum_sph = wp.float64(0.0)
        for w in range(world_count):
            gated = False
            if status.shape[0] > 0 and w < status.shape[0]:
                gated = status[w] != 0
            if not gated:
                sum_sph += sph_sq[w]
        rtot = wp.float64(total_residual[0, 0])
        if wp.float64(2.0) * sum_sph >= rtot and sum_sph > wp.float64(0.0):
            dom = 1
    sph_dominant[0] = dom


@wp.kernel
def world_warmstart_strain_lq_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    active: wp.array[int],
    world: wp.array[int],
    strain_rhs: wp.array[vec6],
    has_compliance: int,
    comp_offsets: wp.array[int],
    comp_columns: wp.array[int],
    comp_values: wp.array[mat66],
    stress: wp.array[vec6],
    partial: wp.array[wp.float64],
    out_L: wp.array[wp.float64],
    out_Q: wp.array[wp.float64],
):
    """Full 6-component strain/compliance contribution to warmstart dual energy: ``L_s = -rhs . s``, ``Q_s = s . C s``."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    sL = wp.float64(0.0)
    sQ = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if active[i] != 0 and world[i] == w:
            si = stress[i]
            ri = strain_rhs[i]
            dot_rs = wp.float64(0.0)
            for k in range(6):
                dot_rs += wp.float64(ri[k]) * wp.float64(si[k])
            sL -= dot_rs
            if has_compliance != 0:
                cs = vec6(0.0)
                for b in range(comp_offsets[i], comp_offsets[i + 1]):
                    cs += comp_values[b] @ stress[comp_columns[b]]
                dot_sc = wp.float64(0.0)
                for k in range(6):
                    dot_sc += wp.float64(si[k]) * wp.float64(cs[k])
                sQ += dot_sc
        i += stride
    tL = wp.tile_sum(wp.tile(sL))
    tQ = wp.tile_sum(wp.tile(sQ))
    if t == 0:
        if blocks == 1:
            out_L[w] = tL[0]
            out_Q[w] = tQ[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tL[0]
            partial[base + 1] = tQ[0]


@wp.kernel
def world_warmstart_contact_lq_tiles(
    blocks: int,
    col_offsets: wp.array[int],
    ranged: int,
    single_world: int,
    n_col: int,
    col_world: wp.array[int],
    collider_friction: wp.array[float],
    has_rigidity: int,
    lam: wp.array[wp.vec3],
    cv_free: wp.array[wp.vec3],
    cv_ws: wp.array[wp.vec3],
    partial: wp.array[wp.float64],
    out_L: wp.array[wp.float64],
    out_Q: wp.array[wp.float64],
):
    """Contact/rigid contribution to warmstart dual energy from ``lam_0 = 0``: ``L_c = cv_free . lam``, ``Q_c = -lam . dcv``."""
    w, kb, t = wp.tid()
    beg = int(0)
    end = n_col
    if ranged != 0:
        beg = col_offsets[w]
        end = col_offsets[w + 1]
    sL = wp.float64(0.0)
    sQ = wp.float64(0.0)
    stride = blocks * wp.block_dim()
    c = beg + kb * wp.block_dim() + t
    while c < end:
        mine = single_world != 0 or ranged != 0
        if not mine:
            mine = col_world[c] == w
        if mine and collider_friction[c] >= 0.0:
            lc = lam[c]
            lx = wp.float64(lc[0])
            ly = wp.float64(lc[1])
            lz = wp.float64(lc[2])
            if c < cv_free.shape[0]:
                v0 = cv_free[c]
                sL += wp.float64(v0[0]) * lx + wp.float64(v0[1]) * ly + wp.float64(v0[2]) * lz
                if has_rigidity != 0 and c < cv_ws.shape[0]:
                    v1 = cv_ws[c]
                    dcx = wp.float64(v1[0]) - wp.float64(v0[0])
                    dcy = wp.float64(v1[1]) - wp.float64(v0[1])
                    dcz = wp.float64(v1[2]) - wp.float64(v0[2])
                    sQ -= lx * dcx + ly * dcy + lz * dcz
        c += stride
    tL = wp.tile_sum(wp.tile(sL))
    tQ = wp.tile_sum(wp.tile(sQ))
    if t == 0:
        if blocks == 1:
            out_L[w] = tL[0]
            out_Q[w] = tQ[0]
        else:
            base = (w * blocks + kb) * 2
            partial[base] = tL[0]
            partial[base + 1] = tQ[0]


@wp.kernel
def scale_warmstart_state(
    single_world: int,
    active: wp.array[int],
    node_world: wp.array[int],
    vel_world: wp.array[int],
    col_world: wp.array[int],
    collider_friction: wp.array[float],
    has_rigidity: int,
    t_ws: wp.array[float],
    vel_free: wp.array[wp.vec3],
    cv_free: wp.array[wp.vec3],
    stress: wp.array[vec6],
    vel: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    cv: wp.array[wp.vec3],
):
    """Convex-scale warm-started state toward ``(0, vel_free, 0, cv_free)`` by per-world ``t_ws[w] in [0, 1]``."""
    i = wp.tid()
    nw = t_ws.shape[0]
    if i < stress.shape[0] and active[i] != 0:
        w = wp.where(single_world != 0, 0, node_world[i])
        if w >= 0 and w < nw:
            t = t_ws[w]
            if t < 1.0:
                stress[i] = t * stress[i]
    if i < vel.shape[0]:
        w = wp.where(single_world != 0, 0, vel_world[i])
        if w >= 0 and w < nw:
            t = t_ws[w]
            if t < 1.0:
                v0 = vel_free[i]
                vel[i] = v0 + t * (vel[i] - v0)
    if i < lam.shape[0]:
        w = wp.where(single_world != 0, 0, col_world[i])
        if w >= 0 and w < nw:
            t = t_ws[w]
            if t < 1.0:
                if collider_friction[i] >= 0.0:
                    lam[i] = t * lam[i]
                if has_rigidity != 0 and i < cv.shape[0]:
                    c0 = cv_free[i]
                    cv[i] = c0 + t * (cv[i] - c0)


@wp.kernel
def blend_coupled_state(
    single_world: int,
    active: wp.array[int],
    node_world: wp.array[int],
    vel_world: wp.array[int],
    col_world: wp.array[int],
    vel_gate: EnvironmentGate,
    col_gate: EnvironmentGate,
    collider_friction: wp.array[float],
    has_rigidity: int,
    t_star: wp.array[float],
    s0_saved: wp.array[float],
    d_trial: wp.array[float],
    vel0: wp.array[wp.vec3],
    lam0: wp.array[wp.vec3],
    cv0: wp.array[wp.vec3],
    stress: wp.array[vec6],
    vel: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
    cv: wp.array[wp.vec3],
):
    """Convex-blend ``x = x0 + t*[w] * (x1 - x0)`` across stress, velocity, contact impulse and collider velocity."""
    i = wp.tid()
    nw = t_star.shape[0]
    if i < stress.shape[0] and active[i] != 0:
        w = wp.where(single_world != 0, 0, node_world[i])
        if w >= 0 and w < nw:
            t = t_star[w]
            if t < 1.0 and d_trial[i] != 0.0:
                sig = stress[i]
                sig[0] = s0_saved[i] + t * d_trial[i]
                stress[i] = sig
    if i < vel.shape[0]:
        if not environment_stopped(vel_gate, i):
            w = wp.where(single_world != 0, 0, vel_world[i])
            if w >= 0 and w < nw:
                t = t_star[w]
                if t < 1.0:
                    v0 = vel0[i]
                    vel[i] = v0 + t * (vel[i] - v0)
    if i < lam.shape[0]:
        if not environment_stopped(col_gate, i):
            w = wp.where(single_world != 0, 0, col_world[i])
            if w >= 0 and w < nw:
                t = t_star[w]
                if t < 1.0:
                    if collider_friction[i] >= 0.0:
                        l0 = lam0[i]
                        lam[i] = l0 + t * (lam[i] - l0)
                    if has_rigidity != 0 and i < cv.shape[0]:
                        c0 = cv0[i]
                        cv[i] = c0 + t * (cv[i] - c0)


@wp.kernel
def blend_coupled_state_compact(
    col_stride: int,
    active_contacts: wp.array[int],
    active_col_count: wp.array[int],
    single_world: int,
    active: wp.array[int],
    node_world: wp.array[int],
    vel_world: wp.array[int],
    col_world: wp.array[int],
    vel_gate: EnvironmentGate,
    col_gate: EnvironmentGate,
    t_star: wp.array[float],
    s0_saved: wp.array[float],
    d_trial: wp.array[float],
    vel0: wp.array[wp.vec3],
    lam0: wp.array[wp.vec3],
    stress: wp.array[vec6],
    vel: wp.array[wp.vec3],
    lam: wp.array[wp.vec3],
):
    """Active-contact compacted convex blend ``x = x0 + t*[w] * (x1 - x0)`` (non-rigid subgrid path)."""
    i = wp.tid()
    nw = t_star.shape[0]
    if i < stress.shape[0] and active[i] != 0:
        w = wp.where(single_world != 0, 0, node_world[i])
        if w >= 0 and w < nw:
            t = t_star[w]
            if t < 1.0 and d_trial[i] != 0.0:
                sig = stress[i]
                sig[0] = s0_saved[i] + t * d_trial[i]
                stress[i] = sig
    if i < vel.shape[0]:
        if not environment_stopped(vel_gate, i):
            w = wp.where(single_world != 0, 0, vel_world[i])
            if w >= 0 and w < nw:
                t = t_star[w]
                if t < 1.0:
                    v0 = vel0[i]
                    vel[i] = v0 + t * (vel[i] - v0)
    if i < col_stride:
        n_act = active_col_count[0]
        k = i
        while k < n_act:
            c = active_contacts[k]
            if not environment_stopped(col_gate, c):
                w = wp.where(single_world != 0, 0, col_world[c])
                if w >= 0 and w < nw:
                    t = t_star[w]
                    if t < 1.0:
                        l0 = lam0[c]
                        lam[c] = l0 + t * (lam[c] - l0)
            k += col_stride


@wp.kernel
def strain_row_activity(strain_offsets: wp.array[int], active: wp.array[int]):
    """Active strain nodes: non-empty strain-matrix rows of a fixed-capacity strain partition."""
    i = wp.tid()
    active[i] = wp.where(strain_offsets[i + 1] > strain_offsets[i], 1, 0)


def make_strain_node_coordinates_kernel(grid):
    """Integer cell coordinates and world of every P0 strain node."""

    @fem.cache.dynamic_kernel(suffix=grid.name)
    def strain_node_coordinates(
        geo: grid.CellArg,
        space_node_indices: wp.array[int],
        active: wp.array[int],
        h: float,
        separate_worlds: bool,
        node_ijk: wp.array[wp.vec3i],
        node_world: wp.array[int],
    ):
        tau = wp.tid()
        if active[tau] == 0:
            node_ijk[tau] = wp.vec3i(0)
            node_world[tau] = -1
            return
        cell = space_node_indices[tau]
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        q = grid.cell_position(geo, sample) / h
        ref = grid.cell_position(geo, fem.make_free_sample(0, wp.vec3(0.5))) / h
        c = wp.vec3i(0)
        for a in range(3):
            c[a] = int(wp.floor(q[a] - (ref[a] - wp.floor(ref[a])) + 0.5))
        node_ijk[tau] = c
        world = int(0)
        if separate_worlds:
            world = wp.max(grid.cell_environment_index(geo, sample), 0)
        node_world[tau] = world

    return strain_node_coordinates


@wp.kernel
def velocity_node_world(
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    active: wp.array[int],
    node_world: wp.array[int],
    strain_count: int,
    strain_range: wp.array[int],
    world: wp.array[int],
):
    """World of a velocity node: world of its first active strain node (-1 without one)."""
    v = wp.tid()
    if v == 0 and strain_range.shape[0] == 2:
        strain_range[0] = 0
        strain_range[1] = strain_count
    w = int(-1)
    for b in range(transposed_offsets[v], transposed_offsets[v + 1]):
        j = transposed_columns[b]
        if w < 0:
            if active[j] != 0:
                w = node_world[j]
    world[v] = w


@wp.kernel
def world_rigid_nodes(
    blocks: int,
    vel_offsets: wp.array[int],
    ranged: int,
    node_count: int,
    vel_world: wp.array[int],
    node_kind: wp.array[int],
    partial: wp.array[float],
    rigid: wp.array[float],
    unit_step: wp.array[float],
):
    """Per world: count of velocity nodes on a movable boundary (held rigid or soft finite-mass collider)."""
    w, kb, t = wp.tid()
    beg = int(0)
    end = node_count
    if ranged != 0:
        beg = vel_offsets[w]
        end = vel_offsets[w + 1]
    c = float(0.0)
    stride = blocks * wp.block_dim()
    v = beg + kb * wp.block_dim() + t
    while v < end:
        if ranged != 0 or vel_world[v] == w:
            if node_kind[v] >= _NODE_RIGID:
                c += 1.0
        v += stride
    tc = wp.tile_sum(wp.tile(c))
    if t == 0:
        if kb == 0:
            unit_step[w] = 1.0
        if blocks == 1:
            rigid[w] = tc[0]
        else:
            base = (w * blocks + kb) * 3
            partial[base] = tc[0]
            partial[base + 1] = 0.0
            partial[base + 2] = 0.0


# -- legacy one-sided bracket / feasible helpers (retained for unit-test parity) -------------------------------------


_FINALIZE_SUMS = wp.constant(0)
_FINALIZE_BILATERAL = wp.constant(1)


@wp.func
def _bilateral_step(re: float, eae: float):
    a = float(0.0)
    if eae > 0.0 and re > 0.0:
        a = re / eae
    return a


@wp.kernel
def world_sums_finalize(
    mode: int,
    blocks: int,
    partial: wp.array[float],
    out0: wp.array[float],
    out1: wp.array[float],
    out2: wp.array[float],
):
    """Per world: add block partials (three float32 components) in block order."""
    w = wp.tid()
    s0 = float(0.0)
    s1 = float(0.0)
    s2 = float(0.0)
    for kb in range(blocks):
        base = (w * blocks + kb) * 3
        s0 += partial[base]
        s1 += partial[base + 1]
        s2 += partial[base + 2]
    if out0.shape[0] > 0:
        out0[w] = s0
    if out1.shape[0] > 0:
        out1[w] = s1
    if mode == _FINALIZE_BILATERAL:
        out2[w] = _bilateral_step(s0, s1)
    elif out2.shape[0] > 0:
        out2[w] = s2


@wp.kernel
def world_mode_stats(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    active: wp.array[int],
    world: wp.array[int],
    unknown: wp.array[int],
    stencil: wp.array2d[float],
    l1: wp.array[float],
    x: wp.array[float],
    partial: wp.array[float],
    total: wp.array[float],
    count: wp.array[float],
    dirichlet: wp.array[float],
):
    """Per world: sum of ``x``, active count, and anchored (Dirichlet or open-boundary row-sum) node count."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    s = float(0.0)
    c = float(0.0)
    d = float(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if active[i] != 0 and world[i] == w and l1[i] > 0.0:
            s += x[i]
            c += 1.0
            if unknown[i] == 0:
                d += 1.0
            else:
                row_sum = float(0.0)
                for slot in range(_STENCIL):
                    row_sum += stencil[i, slot]
                if wp.abs(row_sum) > 1.0e-3 * l1[i]:
                    d += 1.0
        i += stride
    ts = wp.tile_sum(wp.tile(s))
    tc = wp.tile_sum(wp.tile(c))
    td = wp.tile_sum(wp.tile(d))
    if t == 0:
        if blocks == 1:
            total[w] = ts[0]
            count[w] = tc[0]
            dirichlet[w] = td[0]
        else:
            base = (w * blocks + kb) * 3
            partial[base] = ts[0]
            partial[base + 1] = tc[0]
            partial[base + 2] = td[0]


@wp.kernel
def remove_closed_constant_mode(
    active: wp.array[int],
    world: wp.array[int],
    total: wp.array[float],
    count: wp.array[float],
    dirichlet: wp.array[float],
    rigid: wp.array[float],
    x: wp.array[float],
):
    """Remove constant mode from ``x`` on closed static cavities."""
    i = wp.tid()
    if active[i] == 0:
        return
    w = world[i]
    if w < 0 or w >= total.shape[0]:
        return
    if dirichlet[w] == 0.0 and count[w] > 0.0 and rigid[w] == 0.0:
        x[i] = x[i] - total[w] / count[w]


@wp.kernel
def feasible_step_tiles(
    blocks: int,
    world_offsets: wp.array[int],
    ranged: int,
    active: wp.array[int],
    world: wp.array[int],
    x: wp.array[float],
    alpha: wp.array[float],
    stress: wp.array[vec6],
    yield_params: wp.array[YieldParamVec],
    r: wp.array[float],
    step: wp.array[float],
    partial: wp.array[float],
    rd: wp.array[float],
):
    """Clamp candidate step ``alpha x`` to each node's normal yield bounds and reduce ``r . step`` per world."""
    w, kb, t = wp.tid()
    beg, end = _world_rows(world_offsets, ranged, w)
    a = alpha[w]
    srd = float(0.0)
    stride = blocks * wp.block_dim()
    i = beg + kb * wp.block_dim() + t
    while i < end:
        if world[i] == w:
            d = float(0.0)
            if active[i] != 0 and a > 0.0:
                p_min, p_max = normal_yield_bounds(yield_params[i])
                s = stress[i][0]
                d = wp.clamp(a * x[i], p_min - s, wp.max(p_max - s, 0.0))
            step[i] = d
            srd += r[i] * d
        i += stride
    trd = wp.tile_sum(wp.tile(srd))
    if t == 0:
        if blocks == 1:
            rd[w] = trd[0]
        else:
            base = (w * blocks + kb) * 3
            partial[base] = trd[0]
            partial[base + 1] = 0.0
            partial[base + 2] = 0.0


@wp.func
def _node_curvature(
    v: int,
    t: float,
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    transposed_values: wp.array[mat13],
    active: wp.array[int],
    inv_volume: wp.array[float],
    normal: wp.array[wp.vec3],
    node_kind: wp.array[int],
    node_body: wp.array[int],
    node_c: wp.array[wp.spatial_vector],
    body_dq: wp.array[wp.spatial_vector],
    capacity: wp.array[float],
    x: wp.array[float],
):
    g = wp.vec3(0.0)
    for b in range(transposed_offsets[v], transposed_offsets[v + 1]):
        j = transposed_columns[b]
        if active[j] != 0:
            g += transposed_values[b] * x[j]
    n = normal[v]
    gn = wp.dot(n, g)
    iv = inv_volume[v]
    pull = _STRESS_TO_VELOCITY * gn
    body_term = float(0.0)
    if node_kind[v] == _NODE_RIGID:
        s = wp.dot(node_c[v], body_dq[node_body[v]])
        if iv > 0.0:
            pull -= s / iv
        body_term = _STRESS_TO_VELOCITY * gn * s
    held = pull <= 0.0
    if not held:
        held = t * pull <= capacity[v]
    out = _SPHERICAL_COUPLING * iv * wp.dot(g, g)
    if held:
        p = g - n * gn
        out = _SPHERICAL_COUPLING * iv * wp.dot(p, p) + body_term
    return out


@wp.func
def _bracket_update(mode: int, r: float, step: float, cw: float, low: float, high: float):
    lo = low
    hi = high
    nxt = float(0.0)
    if r <= 0.0 or step <= 0.0:
        lo = 0.0
        hi = 0.0
    else:
        safe = step * cw <= r
        if mode == _CURVATURE_BRACKET_FIRST:
            hi = step
            lo = step
            if not safe:
                lo = r / cw
        elif safe:
            lo = step
        else:
            hi = step
        nxt = 0.5 * (lo + hi)
    return lo, hi, nxt


@wp.kernel
def curvature_tiles(
    mode: int,
    blocks: int,
    vel_offsets: wp.array[int],
    ranged: int,
    node_count: int,
    vel_world: wp.array[int],
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    transposed_values: wp.array[mat13],
    active: wp.array[int],
    inv_volume: wp.array[float],
    normal: wp.array[wp.vec3],
    node_kind: wp.array[int],
    node_body: wp.array[int],
    node_c: wp.array[wp.spatial_vector],
    body_dq: wp.array[wp.spatial_vector],
    capacity: wp.array[float],
    x: wp.array[float],
    re: wp.array[float],
    partial: wp.array[float],
    curvature: wp.array[float],
    low: wp.array[float],
    high: wp.array[float],
    alpha: wp.array[float],
):
    w, kb, tid = wp.tid()
    beg = int(0)
    end = node_count
    if ranged != 0:
        beg = vel_offsets[w]
        end = vel_offsets[w + 1]
    step = alpha[w]
    acc = float(0.0)
    stride = blocks * wp.block_dim()
    v = beg + kb * wp.block_dim() + tid
    while v < end:
        mine = ranged != 0
        if not mine:
            mine = vel_world[v] == w
        if mine:
            acc += _node_curvature(
                v, step, transposed_offsets, transposed_columns, transposed_values, active, inv_volume, normal,
                node_kind, node_body, node_c, body_dq, capacity, x,
            )
        v += stride
    total = wp.tile_sum(wp.tile(acc))
    if tid == 0:
        if blocks == 1:
            cw = total[0]
            curvature[w] = cw
            if mode != _CURVATURE_WRITE:
                lo, hi, nxt = _bracket_update(mode, re[w], step, cw, low[w], high[w])
                low[w] = lo
                high[w] = hi
                alpha[w] = nxt
        else:
            partial[w * blocks + kb] = total[0]


@wp.kernel
def curvature_finalize(
    mode: int,
    blocks: int,
    partial: wp.array[float],
    re: wp.array[float],
    curvature: wp.array[float],
    low: wp.array[float],
    high: wp.array[float],
    alpha: wp.array[float],
):
    w = wp.tid()
    cw = float(0.0)
    for kb in range(blocks):
        cw += partial[w * blocks + kb]
    curvature[w] = cw
    if mode != _CURVATURE_WRITE:
        lo, hi, nxt = _bracket_update(mode, re[w], alpha[w], cw, low[w], high[w])
        low[w] = lo
        high[w] = hi
        alpha[w] = nxt


# -- prefix scan for aggregation topology ----------------------------------------------------------------------------


@wp.kernel
def chunk_totals(values: wp.array[int], count: int, chunk: int, totals: wp.array[int]):
    """Sum of each chunk of ``chunk`` consecutive entries (one thread per chunk)."""
    c = wp.tid()
    beg = c * chunk
    end = wp.min(beg + chunk, count)
    s = int(0)
    for i in range(beg, end):
        s += values[i]
    totals[c] = s


@wp.kernel
def chunk_offsets(totals: wp.array[int], chunks: int, offsets: wp.array[int]):
    """Exclusive prefix of the chunk totals (one thread, in chunk order)."""
    s = int(0)
    for c in range(chunks):
        offsets[c] = s
        s += totals[c]


@wp.kernel
def chunk_inclusive_scan(values: wp.array[int], count: int, chunk: int, offsets: wp.array[int], out: wp.array[int]):
    """Inclusive prefix of every entry: chunk offset plus running sum inside the chunk."""
    c = wp.tid()
    beg = c * chunk
    end = wp.min(beg + chunk, count)
    s = offsets[c]
    for i in range(beg, end):
        s += values[i]
        out[i] = s


class AggregationTopology:
    """Topology layer of the hierarchy: (world, Morton) 2 x 2 x 2 aggregation cached across solves."""

    def __init__(self, capacity: int, levels: int, device=None):
        self.capacity = max(1, int(capacity))
        self.levels = max(2, min(_MAX_LEVELS, int(levels)))
        self.device = wp.get_device(device)
        c = self.capacity
        caps = [c] * self.levels
        offs = [0]
        for cap in caps:
            offs.append(offs[-1] + cap)
        self.caps = caps
        self.offs = offs
        total = offs[-1]
        self.total = total
        self.caps_vec = _ivec_levels(*(caps + [0] * (_MAX_LEVELS + 1 - len(caps))))
        self.offs_vec = _ivec_levels(*(offs[: _MAX_LEVELS + 1] + [total] * (_MAX_LEVELS + 1 - len(offs))))
        dev = self.device
        self.keys = wp.empty(2 * c, dtype=wp.int64, device=dev)
        self.order = wp.empty(2 * c, dtype=int, device=dev)
        self.heads = wp.empty((self.levels - 1, c), dtype=int, device=dev)
        self.scan = wp.empty((self.levels - 1, c), dtype=int, device=dev)
        self.parent = wp.full(total, -1, dtype=int, device=dev)
        self.ijk = wp.zeros(total, dtype=wp.vec3i, device=dev)
        self.world = wp.zeros(total, dtype=int, device=dev)
        self.child_begin = wp.zeros(total, dtype=int, device=dev)
        self.child_end = wp.zeros(total, dtype=int, device=dev)
        self.count = wp.zeros(self.levels, dtype=int, device=dev)
        heads_total = (self.levels - 1) * c
        self.scan_chunk = max(1, int(math.ceil(math.sqrt(heads_total))))
        self.scan_chunks = max(1, (heads_total + self.scan_chunk - 1) // self.scan_chunk)
        self.chunk_totals = wp.zeros(self.scan_chunks, dtype=int, device=dev)
        self.chunk_offsets = wp.zeros(self.scan_chunks, dtype=int, device=dev)
        self.ijk_built = wp.zeros(c, dtype=wp.vec3i, device=dev)
        self.world_built = wp.zeros(c, dtype=int, device=dev)
        self.active_built = wp.zeros(c, dtype=int, device=dev)
        self.n_built = wp.full(1, -1, dtype=int, device=dev)
        self.changed = wp.zeros(1, dtype=int, device=dev)
        self.rebuilds = wp.zeros(1, dtype=int, device=dev)

    def galerkin_args(self):
        return [self.caps_vec, self.offs_vec, self.count, self.child_begin, self.child_end, self.order, self.parent, self.ijk]

    def restrict_args(self):
        return [self.caps_vec, self.offs_vec, self.count, self.child_begin, self.child_end, self.order]

    def detect(self, ijk: wp.array, world: wp.array, active: wp.array):
        n = int(ijk.shape[0])
        wp.launch(
            topology_inputs_changed,
            dim=n,
            inputs=[n, ijk, world, active, self.ijk_built, self.world_built, self.active_built, self.n_built],
            outputs=[self.changed],
            device=self.device,
        )

    def rebuild(self, ijk: wp.array, world: wp.array, active: wp.array):
        n = int(ijk.shape[0])
        c, dev = self.capacity, self.device
        if n > c:
            raise ValueError(f"{n} strain nodes exceed the topology capacity {c}")
        wp.launch(
            fine_sort_keys, dim=c, inputs=[n, self.levels, self.offs_vec, ijk, world, active],
            outputs=[self.keys, self.order, self.parent, self.count], device=dev,
        )
        wp.utils.radix_sort_pairs(self.keys, self.order, c)
        wp.launch(level_heads, dim=(c, self.levels - 1), inputs=[self.keys], outputs=[self.heads], device=dev)
        heads, scan = self.heads.flatten(), self.scan.flatten()
        m = heads.shape[0]
        wp.launch(
            chunk_totals, dim=self.scan_chunks, inputs=[heads, m, self.scan_chunk], outputs=[self.chunk_totals],
            device=dev,
        )
        wp.launch(
            chunk_offsets, dim=1, inputs=[self.chunk_totals, self.scan_chunks], outputs=[self.chunk_offsets],
            device=dev,
        )
        wp.launch(
            chunk_inclusive_scan, dim=self.scan_chunks, inputs=[heads, m, self.scan_chunk, self.chunk_offsets],
            outputs=[scan], device=dev,
        )
        wp.launch(
            assign_levels,
            dim=c,
            inputs=[self.keys, self.order, c, self.levels, self.caps_vec, self.offs_vec, self.heads, self.scan, ijk, world],
            outputs=[self.parent, self.ijk, self.world, self.child_begin, self.child_end, self.count],
            device=dev,
        )
        wp.launch(
            record_topology_inputs, dim=n, inputs=[n, ijk, world, active],
            outputs=[self.ijk_built, self.world_built, self.active_built, self.n_built, self.changed, self.rebuilds],
            device=dev,
        )

    def ensure(self, ijk: wp.array, world: wp.array, active: wp.array):
        self.detect(ijk, world, active)
        wp.capture_if(self.changed, lambda: self.rebuild(ijk, world, active))


_TOPOLOGY_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def cached_topology(owner, n: int, levels: int, device=None) -> AggregationTopology:
    """Aggregation topology kept across solves for ``owner``."""
    device = wp.get_device(device)
    levels = max(2, min(_MAX_LEVELS, int(levels)))
    capacity = 1 << max(0, int(n) - 1).bit_length()
    if owner is None:
        return AggregationTopology(capacity, levels, device)
    topo = _TOPOLOGY_CACHE.get(owner)
    if topo is None or topo.capacity < int(n) or topo.levels != levels or topo.device != device:
        topo = AggregationTopology(
            max(capacity, topo.capacity if topo is not None and topo.levels == levels else 0),
            levels,
            device,
        )
        _TOPOLOGY_CACHE[owner] = topo
    return topo


def vcycle_on_levels(
    topo,
    stencil,
    neighbor,
    l1,
    b,
    mask,
    x0,
    x1,
    device=None,
    rebuild_coarse: bool = True,
    static_coarse: bool = False,
):
    """One pure-held V(1,1) cycle on the truncated hierarchy.

    When ``static_coarse`` is True, reuses pre-built coarse Galerkin operators (``static_galerkin_level``) while
    propagating the current unknown mask upward and restricting residuals; otherwise ``rebuild_coarse`` controls
    whether ``coarse_descent`` rebuilds truncated coarse operators or ``coarse_restrict_smooth`` reuses them.
    """
    device = topo.device if device is None else wp.get_device(device)
    levels = topo.levels

    def cycle(level):
        common = [level, topo.offs_vec, topo.count]
        if level == 0:
            wp.launch(jacobi_from_zero, dim=topo.caps[0], inputs=[*common, l1, b, mask], outputs=[x0], device=device)
        if level == levels - 1:
            src, dst = x0, x1
            for _ in range(COARSEST_SWEEPS - 1):
                wp.launch(
                    l1_jacobi, dim=topo.caps[level], inputs=[*common, stencil, neighbor, l1, b, mask, src],
                    outputs=[dst], device=device,
                )
                src, dst = dst, src
            return src
        if static_coarse:
            wp.launch(
                coarse_mask_restrict_smooth, dim=topo.caps[level + 1],
                inputs=[level + 1, *topo.restrict_args(), stencil, neighbor, l1],
                outputs=[mask, b, x0], device=device,
            )
        elif rebuild_coarse:
            wp.launch(
                coarse_descent, dim=topo.caps[level + 1], inputs=[level + 1, *topo.galerkin_args()],
                outputs=[mask, stencil, neighbor, l1, b, x0], device=device,
            )
        else:
            wp.launch(
                coarse_restrict_smooth, dim=topo.caps[level + 1],
                inputs=[level + 1, *topo.restrict_args(), mask, stencil, neighbor, l1],
                outputs=[b, x0], device=device,
            )
        coarse = cycle(level + 1)
        wp.launch(
            prolong_smooth, dim=topo.caps[level],
            inputs=[*common, topo.parent, stencil, neighbor, l1, b, mask, x0, coarse], outputs=[x1], device=device,
        )
        return x1

    return cycle(0)


def rayleigh_vcycle_on_levels(
    topo,
    n_fine: int,
    stencil,
    neighbor,
    l1_cyc,
    b,
    mask,
    x0,
    x1,
    r_pre,
    s0,
    s1,
    node_world_l0,
    world_count: int,
    strain_blocks: int,
    dot_tile: int,
    partial_f64,
    gam,
    device=None,
    rebuild_coarse: bool = True,
    static_coarse: bool = False,
    l1_coarse=None,
    lv_state=None,
    smooth_prol: int = 2,
):
    """One Rayleigh-scaled Chebyshev-2 smoothed-prolongation V-cycle on the masked hierarchy.

    When ``static_coarse`` is True, reuses pre-built coarse Galerkin operators (``static_galerkin_level``) with
    ``l1_coarse`` on levels ``>= 1`` while computing the exact masked fine L1 norm ``l1_cyc`` on level 0; under
    CUDA graph capture (``device.is_capturing`` with ``lv_state``), coarse descent and ascent run in device
    ``wp.capture_while`` loops so graph node count is independent of hierarchy depth.
    """
    device = topo.device if device is None else wp.get_device(device)
    levels = topo.levels
    single_world = int(world_count == 1)
    dim0 = int(n_fine)

    if static_coarse or (lv_state is not None and rebuild_coarse):
        l1_c = (l1_cyc if l1_coarse is None else l1_coarse) if static_coarse else l1_cyc
        dim_c = min(dim0, topo.caps[1])
        blocks_c = max(1, strain_blocks >> 3)
        s_use = s1 if smooth_prol >= 2 else s0
        as_buf = s0 if smooth_prol >= 2 else s1

        # Level 0 downward
        wp.launch(
            compute_masked_l1_and_cheb0,
            dim=dim0,
            inputs=[dim0, stencil[0:dim0], neighbor[0:dim0], mask[0:dim0], b[0:dim0], _CHEB_W1],
            outputs=[l1_cyc[0:dim0], x1[0:dim0]],
            device=device,
        )
        wp.launch(
            cheb_smooth,
            dim=dim0,
            inputs=[0, topo.offs_vec, topo.count, stencil, neighbor, l1_cyc, b, mask, _CHEB_W2, x1],
            outputs=[x0],
            device=device,
        )
        wp.launch(
            compute_level_residual,
            dim=dim0,
            inputs=[0, topo.offs_vec, topo.count, stencil, neighbor, b, mask, x0],
            outputs=[r_pre],
            device=device,
        )
        omega_1 = 1.0 if levels == 2 else _CHEB_W1
        if static_coarse:
            wp.launch(
                coarse_mask_restrict_cheb0,
                dim=dim_c,
                inputs=[1, *topo.restrict_args(), l1_c, r_pre, omega_1],
                outputs=[mask, b, x1],
                device=device,
            )
        else:
            wp.launch(
                coarse_galerkin_restrict_cheb0,
                dim=dim_c,
                inputs=[1, *topo.galerkin_args(), r_pre, omega_1],
                outputs=[mask, stencil, neighbor, l1_c, b, x1],
                device=device,
            )

        # Intermediate coarse levels downward: lv = 1 .. levels - 2
        if levels > 2:
            if device.is_capturing and lv_state is not None:
                wp.launch(init_loop_range, dim=1, inputs=[1, levels - 1, 1], outputs=[lv_state], device=device)

                def down_body():
                    wp.launch(
                        cheb_smooth_lv,
                        dim=dim_c,
                        inputs=[lv_state, topo.offs_vec, topo.count, stencil, neighbor, l1_c, b, mask, _CHEB_W2, x1],
                        outputs=[x0],
                        device=device,
                    )
                    wp.launch(
                        compute_level_residual_lv,
                        dim=dim_c,
                        inputs=[lv_state, topo.offs_vec, topo.count, stencil, neighbor, b, mask, x0],
                        outputs=[r_pre],
                        device=device,
                    )
                    if static_coarse:
                        wp.launch(
                            coarse_mask_restrict_cheb0_lv,
                            dim=dim_c,
                            inputs=[lv_state, levels, *topo.restrict_args(), l1_c, r_pre],
                            outputs=[mask, b, x1],
                            device=device,
                        )
                    else:
                        wp.launch(
                            coarse_galerkin_restrict_cheb0_lv,
                            dim=dim_c,
                            inputs=[lv_state, levels, *topo.galerkin_args(), r_pre],
                            outputs=[mask, stencil, neighbor, l1_c, b, x1],
                            device=device,
                        )
                    wp.launch(advance_loop_range, dim=1, inputs=[levels - 1, 1], outputs=[lv_state], device=device)

                wp.capture_while(lv_state[1:2], down_body)
            else:
                for lv in range(1, levels - 1):
                    wp.launch(
                        cheb_smooth,
                        dim=dim_c,
                        inputs=[lv, topo.offs_vec, topo.count, stencil, neighbor, l1_c, b, mask, _CHEB_W2, x1],
                        outputs=[x0],
                        device=device,
                    )
                    wp.launch(
                        compute_level_residual,
                        dim=dim_c,
                        inputs=[lv, topo.offs_vec, topo.count, stencil, neighbor, b, mask, x0],
                        outputs=[r_pre],
                        device=device,
                    )
                    omega_nxt = 1.0 if (lv + 1) == levels - 1 else _CHEB_W1
                    if static_coarse:
                        wp.launch(
                            coarse_mask_restrict_cheb0,
                            dim=dim_c,
                            inputs=[lv + 1, *topo.restrict_args(), l1_c, r_pre, omega_nxt],
                            outputs=[mask, b, x1],
                            device=device,
                        )
                    else:
                        wp.launch(
                            coarse_galerkin_restrict_cheb0,
                            dim=dim_c,
                            inputs=[lv + 1, *topo.galerkin_args(), r_pre, omega_nxt],
                            outputs=[mask, stencil, neighbor, l1_c, b, x1],
                            device=device,
                        )

        # Coarsest level (lv = levels - 1): first sweep already landed in x1; run COARSEST_SWEEPS - 1 more (odd -> x1)
        coarsest_lv = levels - 1
        src, dst = x1, x0
        for _ in range(COARSEST_SWEEPS - 1):
            wp.launch(
                l1_jacobi,
                dim=dim_c,
                inputs=[coarsest_lv, topo.offs_vec, topo.count, stencil, neighbor, l1_c, b, mask, src],
                outputs=[dst],
                device=device,
            )
            src, dst = dst, src
        if src is not x1:
            wp.copy(x1[topo.offs[coarsest_lv] : topo.offs[coarsest_lv] + dim_c], src[topo.offs[coarsest_lv] : topo.offs[coarsest_lv] + dim_c])

        # Intermediate coarse levels upward: lv = levels - 2 .. 1
        if levels > 2:
            if device.is_capturing and lv_state is not None:
                wp.launch(init_loop_range, dim=1, inputs=[levels - 2, 0, -1], outputs=[lv_state], device=device)

                def up_body():
                    wp.launch(
                        prolong_l1_smooth_lv,
                        dim=dim_c,
                        inputs=[lv_state, topo.offs_vec, topo.count, topo.parent, stencil, neighbor, l1_c, mask, x1],
                        outputs=[s0],
                        device=device,
                    )
                    if smooth_prol >= 2:
                        wp.launch(
                            l1_smooth_zero_rhs_lv,
                            dim=dim_c,
                            inputs=[lv_state, topo.offs_vec, topo.count, stencil, neighbor, l1_c, mask, s0],
                            outputs=[s1],
                            device=device,
                        )
                    wp.launch(
                        level_as_and_rayleigh_tiles_lv,
                        dim=(world_count, blocks_c, dot_tile),
                        inputs=[
                            lv_state, blocks_c, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                            mask, stencil, neighbor, s_use, r_pre,
                        ],
                        outputs=[as_buf, partial_f64, gam],
                        block_dim=dot_tile,
                        device=device,
                    )
                    if blocks_c > 1:
                        wp.launch(
                            world_finalize_rayleigh,
                            dim=world_count,
                            inputs=[blocks_c, partial_f64],
                            outputs=[gam],
                            device=device,
                        )
                    wp.launch(
                        rayleigh_and_cheb_post1_lv,
                        dim=dim_c,
                        inputs=[
                            lv_state, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                            l1_c, mask, gam, s_use, r_pre, as_buf, _CHEB_W2,
                        ],
                        outputs=[x0],
                        device=device,
                    )
                    wp.launch(
                        cheb_smooth_lv,
                        dim=dim_c,
                        inputs=[lv_state, topo.offs_vec, topo.count, stencil, neighbor, l1_c, b, mask, _CHEB_W1, x0],
                        outputs=[x1],
                        device=device,
                    )
                    wp.launch(advance_loop_range, dim=1, inputs=[0, -1], outputs=[lv_state], device=device)

                wp.capture_while(lv_state[1:2], up_body)
            else:
                for lv in range(levels - 2, 0, -1):
                    wp.launch(
                        prolong_l1_smooth,
                        dim=dim_c,
                        inputs=[lv, topo.offs_vec, topo.count, topo.parent, stencil, neighbor, l1_c, mask, x1],
                        outputs=[s0],
                        device=device,
                    )
                    if smooth_prol >= 2:
                        wp.launch(
                            l1_smooth_zero_rhs,
                            dim=dim_c,
                            inputs=[lv, topo.offs_vec, topo.count, stencil, neighbor, l1_c, mask, s0],
                            outputs=[s1],
                            device=device,
                        )
                    wp.launch(
                        level_as_and_rayleigh_tiles,
                        dim=(world_count, blocks_c, dot_tile),
                        inputs=[
                            lv, blocks_c, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                            mask, stencil, neighbor, s_use, r_pre,
                        ],
                        outputs=[as_buf, partial_f64, gam],
                        block_dim=dot_tile,
                        device=device,
                    )
                    if blocks_c > 1:
                        wp.launch(
                            world_finalize_rayleigh,
                            dim=world_count,
                            inputs=[blocks_c, partial_f64],
                            outputs=[gam],
                            device=device,
                        )
                    wp.launch(
                        rayleigh_and_cheb_post1,
                        dim=dim_c,
                        inputs=[
                            lv, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                            l1_c, mask, gam, s_use, r_pre, as_buf, _CHEB_W2,
                        ],
                        outputs=[x0],
                        device=device,
                    )
                    wp.launch(
                        cheb_smooth,
                        dim=dim_c,
                        inputs=[lv, topo.offs_vec, topo.count, stencil, neighbor, l1_c, b, mask, _CHEB_W1, x0],
                        outputs=[x1],
                        device=device,
                    )

        # Level 0 upward
        wp.launch(
            prolong_l1_smooth,
            dim=dim0,
            inputs=[0, topo.offs_vec, topo.count, topo.parent, stencil, neighbor, l1_cyc, mask, x1],
            outputs=[s0],
            device=device,
        )
        if smooth_prol >= 2:
            wp.launch(
                l1_smooth_zero_rhs,
                dim=dim0,
                inputs=[0, topo.offs_vec, topo.count, stencil, neighbor, l1_cyc, mask, s0],
                outputs=[s1],
                device=device,
            )
        wp.launch(
            level_as_and_rayleigh_tiles,
            dim=(world_count, strain_blocks, dot_tile),
            inputs=[
                0, strain_blocks, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                mask, stencil, neighbor, s_use, r_pre,
            ],
            outputs=[as_buf, partial_f64, gam],
            block_dim=dot_tile,
            device=device,
        )
        if strain_blocks > 1:
            wp.launch(
                world_finalize_rayleigh,
                dim=world_count,
                inputs=[strain_blocks, partial_f64],
                outputs=[gam],
                device=device,
            )
        wp.launch(
            rayleigh_and_cheb_post1,
            dim=dim0,
            inputs=[
                0, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                l1_cyc, mask, gam, s_use, r_pre, as_buf, _CHEB_W2,
            ],
            outputs=[x0],
            device=device,
        )
        wp.launch(
            cheb_smooth,
            dim=dim0,
            inputs=[0, topo.offs_vec, topo.count, stencil, neighbor, l1_cyc, b, mask, _CHEB_W1, x0],
            outputs=[x1],
            device=device,
        )
        return x1

    def cycle(level):
        common = [level, topo.offs_vec, topo.count]
        dim_lv = dim0 if level == 0 else topo.caps[level]
        if level == 0:
            if rebuild_coarse:
                wp.launch(
                    compute_masked_l1_and_cheb0,
                    dim=dim0,
                    inputs=[dim0, stencil[0:dim0], neighbor[0:dim0], mask[0:dim0], b[0:dim0], _CHEB_W1],
                    outputs=[l1_cyc[0:dim0], x1[0:dim0]],
                    device=device,
                )
            else:
                wp.launch(
                    cheb_from_zero,
                    dim=dim0,
                    inputs=[*common, l1_cyc, b, mask, _CHEB_W1],
                    outputs=[x1],
                    device=device,
                )
        if level == levels - 1:
            src, dst = x0, x1
            for _ in range(COARSEST_SWEEPS - 1):
                wp.launch(
                    l1_jacobi,
                    dim=dim_lv,
                    inputs=[*common, stencil, neighbor, l1_cyc, b, mask, src],
                    outputs=[dst],
                    device=device,
                )
                src, dst = dst, src
            return src
        wp.launch(
            cheb_smooth,
            dim=dim_lv,
            inputs=[*common, stencil, neighbor, l1_cyc, b, mask, _CHEB_W2, x1],
            outputs=[x0],
            device=device,
        )
        wp.launch(
            compute_level_residual,
            dim=dim_lv,
            inputs=[*common, stencil, neighbor, b, mask, x0],
            outputs=[r_pre],
            device=device,
        )
        nxt = level + 1
        nxt_is_coarsest = nxt == levels - 1
        omega_nxt = 1.0 if nxt_is_coarsest else _CHEB_W1
        x_nxt_first = x0 if nxt_is_coarsest else x1
        if rebuild_coarse:
            wp.launch(
                coarse_galerkin_restrict_cheb0,
                dim=topo.caps[nxt],
                inputs=[nxt, *topo.galerkin_args(), r_pre, omega_nxt],
                outputs=[mask, stencil, neighbor, l1_cyc, b, x_nxt_first],
                device=device,
            )
        else:
            wp.launch(
                coarse_restrict_cheb0,
                dim=topo.caps[nxt],
                inputs=[nxt, *topo.restrict_args(), mask, l1_cyc, r_pre, omega_nxt],
                outputs=[b, x_nxt_first],
                device=device,
            )
        coarse = cycle(nxt)
        wp.launch(
            prolong_l1_smooth,
            dim=dim_lv,
            inputs=[*common, topo.parent, stencil, neighbor, l1_cyc, mask, coarse],
            outputs=[s0],
            device=device,
        )
        wp.launch(
            l1_smooth_zero_rhs,
            dim=dim_lv,
            inputs=[*common, stencil, neighbor, l1_cyc, mask, s0],
            outputs=[s1],
            device=device,
        )
        blocks_lv = strain_blocks if level == 0 else max(1, strain_blocks >> min(3 * level, 16))
        wp.launch(
            level_as_and_rayleigh_tiles,
            dim=(world_count, blocks_lv, dot_tile),
            inputs=[
                level, blocks_lv, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                mask, stencil, neighbor, s1, r_pre,
            ],
            outputs=[s0, partial_f64, gam],
            block_dim=dot_tile,
            device=device,
        )
        if blocks_lv > 1:
            wp.launch(
                world_finalize_rayleigh,
                dim=world_count,
                inputs=[blocks_lv, partial_f64],
                outputs=[gam],
                device=device,
            )
        wp.launch(
            rayleigh_and_cheb_post1,
            dim=dim_lv,
            inputs=[
                level, single_world, topo.offs_vec, topo.count, node_world_l0, topo.world,
                l1_cyc, mask, gam, s1, r_pre, s0, _CHEB_W2,
            ],
            outputs=[x0],
            device=device,
        )
        wp.launch(
            cheb_smooth,
            dim=dim_lv,
            inputs=[*common, stencil, neighbor, l1_cyc, b, mask, _CHEB_W1, x0],
            outputs=[x1],
            device=device,
        )
        return x1

    return cycle(0)


class PressureMultigrid:
    """Contact-aware multilevel pressure correction with compliance-weighted projection, V-PCG, and FISTA step."""

    def __init__(
        self,
        delassus_operator,
        collision,
        node_ijk: wp.array,
        node_world: wp.array,
        world_count: int,
        levels: int,
        temporary_store=None,
        active: wp.array | None = None,
        environment_status: wp.array | None = None,
        velocity_offsets: wp.array | None = None,
        topology: AggregationTopology | None = None,
        contact_solver=None,
        environment_gates=None,
    ):
        self.op = delassus_operator
        self.rheology = delassus_operator.rheology
        self.momentum = delassus_operator.momentum
        self.collision = collision
        self.contact_solver = contact_solver
        self.device = self.momentum.velocity.device
        self.world_count = max(1, int(world_count))
        self.single_world = int(self.world_count == 1)
        self.node_ijk = node_ijk
        self.node_world = node_world
        self._temps = []
        n = int(self.rheology.stress.shape[0])
        n_vel = int(self.momentum.velocity.shape[0])
        n_col = int(collision.collider_impulse.shape[0])
        self.n = n
        self.n_vel = n_vel
        self.n_col = n_col
        device = self.device

        def borrow(shape, dtype):
            t = fem.borrow_temporary(temporary_store, shape=shape, dtype=dtype, device=device)
            self._temps.append(t)
            return t

        if topology is None:
            topology = AggregationTopology(n, levels, device)
        if topology.capacity < n:
            raise ValueError(f"topology capacity {topology.capacity} is below the strain node count {n}")
        self.topology = topology
        self.levels = topology.levels
        total = topology.total

        self._no_int = wp.empty(0, dtype=int, device=device)
        self._no_int8 = wp.empty(0, dtype=wp.int8, device=device)
        self._no_float = wp.empty(0, dtype=float, device=device)
        self._no_f64 = wp.empty(0, dtype=wp.float64, device=device)
        self._no_vec3 = wp.empty(0, dtype=wp.vec3, device=device)
        self._no_mat = wp.empty(0, dtype=wp.mat33, device=device)
        self._no_mat66 = wp.empty(0, dtype=mat66, device=device)

        if environment_gates is not None:
            self.vel_gate = environment_gates.velocity
            self.col_gate = environment_gates.collider
        else:
            vel_gate = EnvironmentGate()
            vel_gate.offsets = velocity_offsets if velocity_offsets is not None else self._no_int
            vel_gate.status = environment_status if environment_status is not None else self._no_int
            col_gate = EnvironmentGate()
            col_gate.offsets = (
                collision.collider_environment_offsets if collision.collider_environment_offsets is not None else self._no_int
            )
            col_gate.status = environment_status if environment_status is not None else self._no_int
            self.vel_gate = vel_gate
            self.col_gate = col_gate

        # Velocity nodes: contact class, normal, compliance projector, rigid coupling, world
        self.normals = borrow(n_vel, wp.vec3)
        self.node_kind = borrow(n_vel, int)
        self.node_body = borrow(n_vel, int)
        self.node_c = borrow(n_vel, wp.spatial_vector)
        self.node_d = borrow(n_vel, wp.spatial_vector)
        self.node_proj = borrow(n_vel, wp.mat33)
        self.vel_world = borrow(n_vel, int)
        self.col_world = borrow(n_col, int) if n_col > 0 else self._no_int
        self._contact_mode = 0
        if collision.collider_mat.nnz > 0:
            self._contact_mode = 2
        elif n_col == n_vel and n_col > 0:
            self._contact_mode = 1
        self.w_unsplit = borrow(n_col, float) if (self._contact_mode == 2 and n_col > 0) else self._no_float

        self.has_compliance = int(self.rheology.compliance_mat.nnz > 0)

        # Dynamic rigid bodies (6-DOF Schur coupling)
        self.has_rigidity = collision.rigidity_operator is not None
        self.body_count = 1
        if self.has_rigidity:
            jac = collision.rigidity_operator[0]
            self.body_count = max(1, (int(jac.ncol) + 1) // 2)
            self.t_records = borrow(n_vel, wp.spatial_matrix)
            self.t_body = borrow(self.body_count, wp.spatial_matrix)
            self.kinv = borrow(self.body_count, wp.spatial_matrix)
            self.z_body = borrow(self.body_count, wp.spatial_matrix)
            self._body_sum = SegmentedSum(wp.spatial_matrix, n_vel, self.body_count, device=device)
        self.body_dq = borrow(self.body_count, wp.spatial_vector)

        # Pure-held numeric level arrays (no free_stencil array needed)
        self.stencil = borrow((total, _STENCIL), float)
        self.neighbor = borrow((total, _STENCIL), int)
        self.l1 = borrow(total, float)
        self.l1_cyc = borrow(total, float)
        self.x0 = borrow(total, float)
        self.x1 = borrow(total, float)
        self.r_pre = borrow(total, float)
        self.s0 = borrow(topology.caps[0], float)
        self.s1 = borrow(topology.caps[0], float)
        self.gam = borrow(self.world_count, float)
        self.b = borrow(total, float)
        self.mask = borrow(total, int)
        self.assembled = borrow(1, int)
        self.assembled.zero_()
        self.has_work = borrow(1, int)
        self.has_work.zero_()
        self.sph_dominant = borrow(1, int)
        self.sph_dominant.fill_(1)

        if active is None:
            active = borrow(n, int)
            self._derive_active = True
        else:
            self._derive_active = False
        self.active = active
        self.environment_status = environment_status

        # Per-world ranges & tile reduction blocking
        offsets = self.rheology.strain_environment_offsets
        self.world_ranged = int(offsets is not None and int(offsets.shape[0]) == self.world_count + 1)
        self.world_offsets = offsets if self.world_ranged else borrow(2, int)
        self.vel_ranged = int(velocity_offsets is not None and int(velocity_offsets.shape[0]) == self.world_count + 1)
        self.vel_offsets = velocity_offsets if self.vel_ranged else self._no_int
        c_offs = collision.collider_environment_offsets
        self.col_ranged = int(c_offs is not None and int(c_offs.shape[0]) == self.world_count + 1)
        self.col_offsets = c_offs if self.col_ranged else self._no_int
        self.dot_tile = _DOT_TILE if wp.get_device(device).is_cuda else 1
        rows_per_block = self.dot_tile * DIRECT_SPAN
        self.strain_blocks = max(1, n // rows_per_block)
        self.vel_blocks = max(1, n_vel // rows_per_block)
        self.col_blocks = max(1, n_col // rows_per_block)
        self.col_blocks_compact = max(1, ((n_col + 3) // 4) // rows_per_block)
        max_blocks = max(self.strain_blocks, self.vel_blocks, self.col_blocks)
        self.partial = borrow(self.world_count * max_blocks * 3, float)
        self.partial_f64 = borrow(self.world_count * max_blocks * 2, wp.float64)

        # V-PCG vectors & per-world float64 scalars
        self.cg_r = borrow(n, float)
        self.cg_p = borrow(n, float)
        self.cg_ap = borrow(n, float)
        self.cg_e = borrow(n, float)
        self.rz_a = borrow(self.world_count, wp.float64)
        self.rz_b = borrow(self.world_count, wp.float64)
        self.pap = borrow(self.world_count, wp.float64)

        # Coupled trial step & FISTA contact scratch
        self.s0_saved = borrow(n, float)
        self.d_trial = borrow(n, float)
        self.delta_stress = borrow(n, vec6)
        self.vel_0 = borrow(n_vel, wp.vec3)
        self.fista_vel_prev = borrow(n_vel, wp.vec3)
        if n_col > 0:
            self.lam_0 = borrow(n_col, wp.vec3)
            self.fista_lam_prev = borrow(n_col, wp.vec3)
        else:
            self.lam_0 = self._no_vec3
            self.fista_lam_prev = self._no_vec3
        if self.has_rigidity and n_col > 0:
            self.cv_0 = borrow(n_col, wp.vec3)
            self.fista_cv_prev = borrow(n_col, wp.vec3)
        else:
            self.cv_0 = self._no_vec3
            self.fista_cv_prev = self._no_vec3

        self.L_v = borrow(self.world_count, wp.float64)
        self.Q_v = borrow(self.world_count, wp.float64)
        self.L_s = borrow(self.world_count, wp.float64)
        self.Q_s = borrow(self.world_count, wp.float64)
        self.L_c = borrow(self.world_count, wp.float64)
        self.Q_c = borrow(self.world_count, wp.float64)
        self.t_star = borrow(self.world_count, float)

        self.unit_step = borrow(self.world_count, float)
        self.unit_step.fill_(1.0)
        self.mode_total = borrow(self.world_count, float)
        self.mode_count = borrow(self.world_count, float)
        self.mode_dirichlet = borrow(self.world_count, float)
        self.world_rigid = borrow(self.world_count, float)
        self.world_rigid.zero_()
        self.fista_state = borrow(2, int)
        self.vcycle_lv_state = borrow(2, int)
        self._prepared = False

    # -- setup -----------------------------------------------------------------------------------------------------

    def prepare(self):
        """Host-side preparation before the solve loop: ensure transposed strain matrix, activity and world maps exist."""
        device = self.device
        self.op.require_strain_mat_transpose()
        if self._derive_active:
            wp.launch(
                strain_row_activity,
                dim=self.n,
                inputs=[self.rheology.strain_mat.offsets],
                outputs=[self.active],
                device=device,
            )
        transposed = self.rheology.transposed_strain_mat
        strain_range = self._no_int if self.world_ranged else self.world_offsets
        wp.launch(
            velocity_node_world,
            dim=self.n_vel,
            inputs=[transposed.offsets, transposed.columns, self.active, self.node_world, self.n],
            outputs=[strain_range, self.vel_world],
            device=device,
        )
        if self.n_col > 0:
            nodal = int(self._contact_mode != 2)
            if self._contact_mode == 2:
                cm = self.collision.collider_mat
                c_off, c_col = cm.offsets, cm.columns
            else:
                c_off, c_col = self._no_int, self._no_int
            wp.launch(
                contact_node_world,
                dim=self.n_col,
                inputs=[nodal, self.single_world, c_off, c_col, self.vel_world],
                outputs=[self.col_world],
                device=device,
            )
        self._prepared = True

    def _can_solve_contacts(self, contact_solver) -> bool:
        return (
            contact_solver is not None
            and self.n_col > 0
            and getattr(contact_solver, "solve_collider_launch", None) is not None
        )

    def _can_use_compact_subgrid(self, contact_solver) -> bool:
        return (
            self._contact_mode == 2
            and not self.has_rigidity
            and contact_solver is not None
            and getattr(contact_solver, "active_contacts", None) is not None
            and getattr(contact_solver, "active_vels", None) is not None
        )

    def _run_fista_contacts(self, contact_solver, only_contact_vel: bool = False):
        """Run fixed FISTA-accelerated contact passes (final pass unextrapolated so impulses lie in friction cone)."""
        coll = self.collision
        vel = self.momentum.velocity
        lam = coll.collider_impulse
        if self._can_use_compact_subgrid(contact_solver):
            ac = contact_solver.active_contacts
            ac_cnt = contact_solver.active_col_count
            c_stride = contact_solver.active_col_stride
            av = contact_solver.active_vels
            av_cnt = contact_solver.active_vel_count
            v_stride = contact_solver.active_vel_stride
            cm = coll.collider_mat
            tc = coll.transposed_collider_mat
            wp.launch(
                save_fista_prev_compact,
                dim=max(c_stride, v_stride),
                inputs=[c_stride, v_stride, ac, ac_cnt, av, av_cnt, vel, lam],
                outputs=[self.fista_vel_prev, self.fista_lam_prev],
                device=self.device,
            )
            solve_tail = [
                ac, ac_cnt, self.col_gate, vel, cm.offsets, cm.columns, cm.values,
                coll.collider_friction, coll.collider_adhesion, coll.collider_viscous_drag,
                coll.collider_bilateral, coll.collider_normals,
                contact_solver.collider_delassus_diagonal, coll.collider_velocities,
                lam, self.fista_lam_prev, contact_solver.delta_impulse,
            ]
            apply_tail = [
                av, av_cnt, self.vel_gate, tc.offsets, tc.columns, tc.values,
                coll.collider_friction, self.momentum.inv_volume,
                contact_solver.delta_impulse, vel, self.fista_vel_prev,
            ]
            if self.device.is_capturing:
                wp.launch(
                    init_loop_range, dim=1, inputs=[0, _FISTA_CONTACT_PASSES, 1],
                    outputs=[self.fista_state], device=self.device,
                )

                def fista_body_compact():
                    wp.launch(
                        fista_subgrid_solve_lam_compact_indexed,
                        dim=c_stride,
                        inputs=[self.fista_state, c_stride, *solve_tail],
                        device=self.device,
                    )
                    wp.launch(
                        fista_subgrid_apply_vel_compact_indexed,
                        dim=v_stride,
                        inputs=[self.fista_state, v_stride, *apply_tail],
                        device=self.device,
                    )
                    wp.launch(
                        advance_loop_range, dim=1, inputs=[_FISTA_CONTACT_PASSES, 1],
                        outputs=[self.fista_state], device=self.device,
                    )

                wp.capture_while(self.fista_state[1:2], fista_body_compact)
            else:
                for k in range(_FISTA_CONTACT_PASSES):
                    extrap = int(k < len(_FISTA_BETAS))
                    beta = _FISTA_BETAS[k] if extrap else 0.0
                    wp.launch(
                        fista_subgrid_solve_lam_compact,
                        dim=c_stride,
                        inputs=[c_stride, extrap, beta, *solve_tail],
                        device=self.device,
                    )
                    wp.launch(
                        fista_subgrid_apply_vel_compact,
                        dim=v_stride,
                        inputs=[v_stride, extrap, beta, *apply_tail],
                        device=self.device,
                    )
            return

        has_rig = self.has_rigidity and self.n_col > 0
        cv = coll.collider_velocities if has_rig else self._no_vec3
        cv_prev = self.fista_cv_prev if has_rig else self._no_vec3
        only_c = int(only_contact_vel)
        extrap_dim = max(self.n_vel, self.n_col)
        wp.launch(
            save_fista_prev,
            dim=extrap_dim,
            inputs=[only_c, self.node_kind, coll.collider_friction, vel, lam, cv],
            outputs=[self.fista_vel_prev, self.fista_lam_prev, cv_prev],
            device=self.device,
        )
        if self.device.is_capturing:
            wp.launch(init_loop_range, dim=1, inputs=[0, _FISTA_CONTACT_PASSES, 1], outputs=[self.fista_state], device=self.device)

            def fista_body():
                contact_solver.solve()
                wp.launch(
                    fista_contact_extrapolate_indexed,
                    dim=extrap_dim,
                    inputs=[
                        self.fista_state,
                        only_c,
                        self.node_kind,
                        self.vel_gate,
                        self.col_gate,
                        vel,
                        self.fista_vel_prev,
                        lam,
                        self.fista_lam_prev,
                        coll.collider_friction,
                        cv,
                        cv_prev,
                    ],
                    device=self.device,
                )
                wp.launch(advance_loop_range, dim=1, inputs=[_FISTA_CONTACT_PASSES, 1], outputs=[self.fista_state], device=self.device)

            wp.capture_while(self.fista_state[1:2], fista_body)
        else:
            for k in range(_FISTA_CONTACT_PASSES):
                contact_solver.solve()
                if k < len(_FISTA_BETAS):
                    wp.launch(
                        fista_contact_extrapolate,
                        dim=extrap_dim,
                        inputs=[
                            _FISTA_BETAS[k],
                            only_c,
                            self.node_kind,
                            self.vel_gate,
                            self.col_gate,
                            vel,
                            self.fista_vel_prev,
                            lam,
                            self.fista_lam_prev,
                            coll.collider_friction,
                            cv,
                            cv_prev,
                        ],
                        device=self.device,
                    )

    def reproject_warmstart(self, contact_solver=None, vel_free=None, cv_free=None):
        """Reconcile warm-started contact impulses with stresses on the new grid and guard warmstart dual energy."""
        cs = self.contact_solver if contact_solver is None else contact_solver
        if self._can_solve_contacts(cs):
            self._run_fista_contacts(cs, only_contact_vel=False)
        if vel_free is None:
            return
        device = self.device
        rheology = self.rheology
        coll = self.collision
        vel = self.momentum.velocity
        lam = coll.collider_impulse
        has_rig = int(self.has_rigidity and self.n_col > 0 and cv_free is not None)

        vb = self.vel_blocks
        wp.launch(
            world_vel_lq_tiles,
            dim=(self.world_count, vb, self.dot_tile),
            inputs=[
                vb, self.vel_offsets, self.vel_ranged, self.single_world, self.n_vel, self.vel_world,
                self.momentum.inv_volume, vel_free, vel,
            ],
            outputs=[self.partial_f64, self.L_v, self.Q_v],
            block_dim=self.dot_tile,
            device=device,
        )
        if vb > 1:
            wp.launch(
                world_finalize_f64, dim=self.world_count, inputs=[vb, self.partial_f64],
                outputs=[self.L_v, self.Q_v], device=device,
            )

        sb = self.strain_blocks
        if self.has_compliance:
            comp = rheology.compliance_mat
            comp_args = [1, comp.offsets, comp.columns, comp.values]
        else:
            comp_args = [0, self._no_int, self._no_int, self._no_mat66]
        wp.launch(
            world_warmstart_strain_lq_tiles,
            dim=(self.world_count, sb, self.dot_tile),
            inputs=[
                sb, self.world_offsets, self.world_ranged, self.active, self.node_world,
                rheology.elastic_strain_delta, *comp_args, rheology.stress,
            ],
            outputs=[self.partial_f64, self.L_s, self.Q_s],
            block_dim=self.dot_tile,
            device=device,
        )
        if sb > 1:
            wp.launch(
                world_finalize_f64, dim=self.world_count, inputs=[sb, self.partial_f64],
                outputs=[self.L_s, self.Q_s], device=device,
            )

        if self.n_col > 0:
            cb = self.col_blocks
            cv0_arr = cv_free if has_rig else coll.collider_velocities
            cv1_arr = coll.collider_velocities if has_rig else self._no_vec3
            wp.launch(
                world_warmstart_contact_lq_tiles,
                dim=(self.world_count, cb, self.dot_tile),
                inputs=[
                    cb, self.col_offsets, self.col_ranged, self.single_world, self.n_col, self.col_world,
                    coll.collider_friction, has_rig, lam, cv0_arr, cv1_arr,
                ],
                outputs=[self.partial_f64, self.L_c, self.Q_c],
                block_dim=self.dot_tile,
                device=device,
            )
            if cb > 1:
                wp.launch(
                    world_finalize_f64, dim=self.world_count, inputs=[cb, self.partial_f64],
                    outputs=[self.L_c, self.Q_c], device=device,
                )
        else:
            self.L_c.zero_()
            self.Q_c.zero_()

        wp.launch(
            compute_warmstart_step_scale, dim=self.world_count,
            inputs=[self.L_v, self.Q_v, self.L_s, self.Q_s, self.L_c, self.Q_c],
            outputs=[self.t_star], device=device,
        )

        cv_arr = coll.collider_velocities if has_rig else self._no_vec3
        cv0_scale = cv_free if has_rig else self._no_vec3
        scale_dim = max(self.n, self.n_vel, self.n_col)
        wp.launch(
            scale_warmstart_state,
            dim=scale_dim,
            inputs=[
                self.single_world, self.active, self.node_world, self.vel_world, self.col_world,
                coll.collider_friction, has_rig, self.t_star, vel_free, cv0_scale,
            ],
            outputs=[rheology.stress, vel, lam, cv_arr],
            device=device,
        )

    def assemble(self):
        """Numeric layer (device only): contact classification, compliance projector, rigid Schur, fine held stencil."""
        device = self.device
        n, n_vel = self.n, self.n_vel
        collision = self.collision
        strain = self.rheology.strain_mat
        transposed = self.rheology.transposed_strain_mat
        if self._derive_active:
            wp.launch(strain_row_activity, dim=n, inputs=[strain.offsets], outputs=[self.active], device=device)

        nodal = int(self._contact_mode != 2)
        if self._contact_mode == 2:
            tc = collision.transposed_collider_mat
            t_off, t_col, t_val = tc.offsets, tc.columns, tc.values
        else:
            t_off, t_col, t_val = self._no_int, self._no_int, self._no_float
        if self.has_rigidity:
            jac, ijtm = collision.rigidity_operator[0], collision.rigidity_operator[1]
            contact_count = int(jac.nrow)
            j_args = [jac.offsets, jac.columns, jac.values, ijtm.offsets, ijtm.columns, ijtm.values]
        else:
            contact_count = 0
            j_args = [self._no_int, self._no_int, self._no_mat, self._no_int, self._no_int, self._no_mat]
        if self._contact_mode == 0:
            self.normals.zero_()
            self.node_kind.zero_()
            self.node_body.fill_(-1)
        else:
            wp.launch(
                classify_contact_nodes,
                dim=n_vel,
                inputs=[
                    nodal, t_off, t_col, t_val, collision.collider_friction, collision.collider_normals,
                    collision.collider_impulse, transposed.offsets, transposed.columns, self.active,
                    self.rheology.yield_params, contact_count, *j_args,
                ],
                outputs=[self.normals, self.node_kind, self.node_body, self.node_c, self.node_d],
                device=device,
            )
        adh = collision.collider_adhesion if collision.collider_adhesion is not None else self._no_float
        bilat = getattr(collision, "collider_bilateral", None)
        bilat = bilat if bilat is not None else self._no_int8
        cv_arr = collision.collider_velocities if collision.collider_velocities is not None else self._no_vec3
        if self._contact_mode == 2 and self.n_col > 0:
            cm = collision.collider_mat
            wp.launch(
                compute_contact_unsplit_w,
                dim=self.n_col,
                inputs=[
                    cm.offsets, cm.columns, cm.values, self.momentum.inv_volume, self.momentum.velocity,
                    collision.collider_friction, adh, bilat, collision.collider_normals, cv_arr,
                    collision.collider_impulse,
                ],
                outputs=[self.w_unsplit],
                device=device,
            )
        wp.launch(
            build_node_projector,
            dim=n_vel,
            inputs=[
                nodal, t_off, t_col, t_val, collision.collider_friction, adh, bilat, collision.collider_normals,
                cv_arr, collision.collider_impulse, self.w_unsplit, self.momentum.inv_volume,
                self.momentum.velocity, self.node_kind, self.normals,
            ],
            outputs=[self.node_proj],
            device=device,
        )
        if self.has_rigidity:
            wp.launch(
                rigid_node_schur, dim=n_vel,
                inputs=[self.node_kind, self.momentum.inv_volume, self.node_c, self.node_d],
                outputs=[self.t_records], device=device,
            )
            self._body_sum.prepare(self.node_body, self.body_count, n_vel)
            self._body_sum.reduce_prepared(self.t_records, self.t_body)
            wp.launch(body_schur_inverse, dim=self.body_count, inputs=[self.t_body], outputs=[self.kinv], device=device)

        if self.has_compliance:
            comp = self.rheology.compliance_mat
            comp_args = [1, comp.offsets, comp.columns, comp.values]
        else:
            comp_args = [0, self._no_int, self._no_int, self._no_mat66]

        wp.launch(
            assemble_fine_stencil,
            dim=n,
            inputs=[
                strain.offsets,
                strain.columns,
                strain.values.view(dtype=mat13),
                transposed.offsets,
                transposed.columns,
                transposed.values.view(dtype=mat13),
                self.momentum.inv_volume,
                self.node_proj,
                *comp_args,
                self.node_ijk,
                self.node_world,
                self.active,
            ],
            outputs=[self.stencil[0:n], self.neighbor[0:n], self.l1[0:n]],
            device=device,
        )

        if not self._prepared:
            strain_range = self._no_int if self.world_ranged else self.world_offsets
            wp.launch(
                velocity_node_world, dim=n_vel,
                inputs=[transposed.offsets, transposed.columns, self.active, self.node_world, n],
                outputs=[strain_range, self.vel_world], device=device,
            )
            if self.n_col > 0:
                if self._contact_mode == 2:
                    cm = collision.collider_mat
                    c_off, c_col = cm.offsets, cm.columns
                else:
                    c_off, c_col = self._no_int, self._no_int
                wp.launch(
                    contact_node_world, dim=self.n_col,
                    inputs=[nodal, self.single_world, c_off, c_col, self.vel_world],
                    outputs=[self.col_world], device=device,
                )
        if self.has_rigidity:
            blocks = self.vel_blocks
            wp.launch(
                world_rigid_nodes, dim=(self.world_count, blocks, self.dot_tile),
                inputs=[blocks, self.vel_offsets, self.vel_ranged, n_vel, self.vel_world, self.node_kind],
                outputs=[self.partial, self.world_rigid, self.unit_step], block_dim=self.dot_tile, device=device,
            )
            if blocks > 1:
                wp.launch(
                    world_sums_finalize, dim=self.world_count, inputs=[_FINALIZE_SUMS, blocks, self.partial],
                    outputs=[self.world_rigid, self._no_float, self._no_float], device=device,
                )
        self.topology.detect(self.node_ijk, self.node_world, self.active)
        self.assembled.fill_(1)

    def rebuild_topology(self):
        """Rebuild the aggregation when :meth:`assemble` found cells changed."""
        self.topology.rebuild(self.node_ijk, self.node_world, self.active)

    def build_coarse_galerkin(self):
        """Build static coarse Galerkin operators ``A_l = P^T A_(l-1) P`` once per solve after topology is current."""
        if self.n <= 0:
            return
        topo = self.topology
        dim_c = min(self.n, topo.caps[1])
        if self.device.is_capturing:
            wp.launch(init_loop_range, dim=1, inputs=[1, self.levels, 1], outputs=[self.vcycle_lv_state], device=self.device)

            def galerkin_body():
                wp.launch(
                    static_galerkin_level_lv,
                    dim=dim_c,
                    inputs=[self.vcycle_lv_state, *topo.galerkin_args(), self.active],
                    outputs=[self.stencil, self.neighbor, self.l1],
                    device=self.device,
                )
                wp.launch(advance_loop_range, dim=1, inputs=[self.levels, 1], outputs=[self.vcycle_lv_state], device=self.device)

            wp.capture_while(self.vcycle_lv_state[1:2], galerkin_body)
        else:
            for lv in range(1, self.levels):
                wp.launch(
                    static_galerkin_level,
                    dim=dim_c,
                    inputs=[lv, *topo.galerkin_args(), self.active],
                    outputs=[self.stencil, self.neighbor, self.l1],
                    device=self.device,
                )

    # -- correction ------------------------------------------------------------------------------------------------

    def _body_response(self, x):
        """Rigid-body velocities per unit step of the held system along ``x``."""
        if not self.has_rigidity:
            return
        transposed = self.rheology.transposed_strain_mat
        wp.launch(
            rigid_node_moments,
            dim=self.n_vel,
            inputs=[
                transposed.offsets, transposed.columns, transposed.values.view(dtype=mat13), self.active,
                self.node_kind, self.normals, self.node_d, x,
            ],
            outputs=[self.t_records],
            device=self.device,
        )
        self._body_sum.reduce_prepared(self.t_records, self.z_body)
        wp.launch(
            body_response, dim=self.body_count, inputs=[self.kinv, self.z_body], outputs=[self.body_dq],
            device=self.device,
        )

    def _pressure_residual(self, work_threshold: float = 0.0, track_work: bool = False, filter_l1: bool = True):
        """Residual ``r = -(rhs_0 + (B v)_0 + (C s)_0)`` on unknowns and fine mask."""
        n = self.n
        rheology = self.rheology
        strain = rheology.strain_mat
        status = self.environment_status if self.environment_status is not None else self._no_int
        if self.has_compliance:
            comp = rheology.compliance_mat
            comp_args = [1, comp.offsets, comp.columns, comp.values]
        else:
            comp_args = [0, self._no_int, self._no_int, self._no_mat66]
        if track_work:
            self.has_work.zero_()
            work_out = self.has_work
        else:
            work_out = self._no_int
        l1_arg = self.l1[0:n] if filter_l1 else self._no_float
        wp.launch(
            pressure_residual,
            dim=n,
            inputs=[
                strain.offsets, strain.columns, strain.values.view(dtype=mat13), self.momentum.velocity,
                rheology.elastic_strain_delta, *comp_args, self.active, self.node_world, status,
                rheology.stress, rheology.yield_params, l1_arg, float(work_threshold),
            ],
            outputs=[self.cg_r, self.mask[0:n], work_out],
            device=self.device,
        )

    def check_pressure_residual(
        self,
        tolerance: float,
        delta_stress: wp.array | None = None,
        total_residual: wp.array | None = None,
    ):
        """Device work test: active unblocked spherical unknowns and (when provided) spherical residual dominance.

        Because the 6-DOF strain residual decomposes orthogonally into spherical and deviatoric parts
        ``||r||_2^2 = ||r_sph||_2^2 + ||r_dev||_2^2``, firing the spherical preconditioner is gated on
        ``||r_sph||_2^2 >= ||r_dev||_2^2`` (``2 ||r_sph||_2^2 >= ||r||_2^2``) so deviatoric-dominated
        sweeps keep uninterrupted momentum.
        """
        self._pressure_residual(work_threshold=tolerance, track_work=True, filter_l1=False)
        if delta_stress is None or total_residual is None:
            return
        device = self.device
        sb = self.strain_blocks
        status = self.environment_status if self.environment_status is not None else self._no_int
        wp.launch(
            world_spherical_residual_sq_tiles,
            dim=(self.world_count, sb, self.dot_tile),
            inputs=[
                sb, self.world_offsets, self.world_ranged, self.single_world, self.n,
                self.node_world, status, delta_stress, self.op.delassus_diagonal,
                self.rheology.stress, self.rheology.yield_params,
            ],
            outputs=[self.partial_f64, self.L_s],
            block_dim=self.dot_tile,
            device=device,
        )
        if sb > 1:
            wp.launch(
                world_finalize_f64,
                dim=self.world_count,
                inputs=[sb, self.partial_f64],
                outputs=[self.L_s, self._no_f64],
                device=device,
            )
        wp.launch(
            gate_spherical_dominance,
            dim=1,
            inputs=[self.world_count, status, self.L_s, total_residual],
            outputs=[self.has_work],
            device=device,
        )

    def check_spherical_dominance(
        self,
        delta_stress: wp.array,
        total_residual: wp.array,
        condition: wp.array,
    ):
        """Update ``self.sph_dominant[0]`` on device: 1 iff iterating and free-interior spherical residual >= 50% of ``||r||^2``."""
        device = self.device
        sb = self.strain_blocks
        status = self.environment_status if self.environment_status is not None else self._no_int
        wp.launch(
            world_spherical_residual_sq_tiles,
            dim=(self.world_count, sb, self.dot_tile),
            inputs=[
                sb, self.world_offsets, self.world_ranged, self.single_world, self.n,
                self.node_world, status, delta_stress, self.op.delassus_diagonal,
                self.rheology.stress, self.rheology.yield_params,
            ],
            outputs=[self.partial_f64, self.L_s],
            block_dim=self.dot_tile,
            device=device,
        )
        if sb > 1:
            wp.launch(
                world_finalize_f64,
                dim=self.world_count,
                inputs=[sb, self.partial_f64],
                outputs=[self.L_s, self._no_f64],
                device=device,
            )
        wp.launch(
            gate_spherical_dominance_cond,
            dim=1,
            inputs=[condition, self.world_count, status, self.L_s, total_residual],
            outputs=[self.sph_dominant],
            device=device,
        )

    def _remove_closed_mode(self, x, b_copy):
        """Remove constant null mode on closed static cavities and optionally copy masked vector into ``b_copy``."""
        device = self.device
        n = self.n
        sb = self.strain_blocks
        unknown = self.mask[0:n]
        wp.launch(
            world_mode_stats,
            dim=(self.world_count, sb, self.dot_tile),
            inputs=[
                sb, self.world_offsets, self.world_ranged, self.active, self.node_world, unknown,
                self.stencil[0:n], self.l1[0:n], x,
            ],
            outputs=[self.partial, self.mode_total, self.mode_count, self.mode_dirichlet],
            block_dim=self.dot_tile,
            device=device,
        )
        if sb > 1:
            wp.launch(
                world_sums_finalize, dim=self.world_count, inputs=[_FINALIZE_SUMS, sb, self.partial],
                outputs=[self.mode_total, self.mode_count, self.mode_dirichlet], device=device,
            )
        wp.launch(
            remove_closed_constant_mode_masked,
            dim=n,
            inputs=[unknown, self.node_world, self.mode_total, self.mode_count, self.mode_dirichlet, self.world_rigid],
            outputs=[x, b_copy],
            device=device,
        )

    def _apply_A_eff_and_pap(self):
        """Compute ``cg_ap = A_eff cg_p`` and per-world ``pap = cg_p . cg_ap`` in float64."""
        device = self.device
        n = self.n
        sb = self.strain_blocks
        unknown = self.mask[0:n]
        if self.has_rigidity:
            self._body_response(self.cg_p)
            strain = self.rheology.strain_mat
            wp.launch(
                cg_ap_rigid_and_pap_tiles,
                dim=(self.world_count, sb, self.dot_tile),
                inputs=[
                    sb, self.world_offsets, self.world_ranged, unknown, self.node_world,
                    self.stencil[0:n], self.neighbor[0:n],
                    strain.offsets, strain.columns, strain.values.view(dtype=mat13),
                    self.node_kind, self.normals, self.node_body, self.node_c, self.body_dq, self.cg_p,
                ],
                outputs=[self.cg_ap, self.partial_f64, self.pap],
                block_dim=self.dot_tile,
                device=device,
            )
        else:
            wp.launch(
                cg_ap_and_pap_tiles,
                dim=(self.world_count, sb, self.dot_tile),
                inputs=[
                    sb, self.world_offsets, self.world_ranged, unknown, self.node_world,
                    self.stencil[0:n], self.neighbor[0:n], self.cg_p,
                ],
                outputs=[self.cg_ap, self.partial_f64, self.pap],
                block_dim=self.dot_tile,
                device=device,
            )
        if sb > 1:
            wp.launch(
                world_finalize_f64, dim=self.world_count, inputs=[sb, self.partial_f64],
                outputs=[self.pap, self._no_f64], device=device,
            )

    def _vpcg_direction(self):
        """Compute pressure correction direction via ``_VPCG_ITERS`` Rayleigh V-cycles + outer ``A_eff`` Rayleigh step."""
        device = self.device
        n = self.n
        sb = self.strain_blocks
        unknown = self.mask[0:n]
        self._remove_closed_mode(self.cg_r, self.b[0:n])

        if _VPCG_ITERS <= 1:
            z_full = rayleigh_vcycle_on_levels(
                self.topology, n, self.stencil, self.neighbor, self.l1_cyc, self.b, self.mask,
                self.x0, self.x1, self.r_pre, self.s0, self.s1, self.node_world,
                self.world_count, sb, self.dot_tile, self.partial_f64, self.gam,
                device=device, rebuild_coarse=False, static_coarse=True, l1_coarse=self.l1,
                lv_state=self.vcycle_lv_state,
            )
            z = z_full[0:n]
        else:
            self.cg_e.zero_()
            for it in range(_VPCG_ITERS):
                z_full = rayleigh_vcycle_on_levels(
                    self.topology, n, self.stencil, self.neighbor, self.l1_cyc, self.b, self.mask,
                    self.x0, self.x1, self.r_pre, self.s0, self.s1, self.node_world,
                    self.world_count, sb, self.dot_tile, self.partial_f64, self.gam,
                    device=device, rebuild_coarse=False, static_coarse=True, l1_coarse=self.l1,
                    lv_state=self.vcycle_lv_state,
                )
                wp.launch(
                    add_masked_vector, dim=n,
                    inputs=[n, unknown, z_full[0:n]], outputs=[self.cg_e], device=device,
                )
                if it + 1 < _VPCG_ITERS:
                    wp.launch(
                        compute_level_residual, dim=n,
                        inputs=[
                            0, self.topology.offs_vec, self.topology.count, self.stencil, self.neighbor,
                            self.cg_r, self.mask, self.cg_e,
                        ],
                        outputs=[self.b], device=device,
                    )
            z = self.cg_e

        # Exact outer A_eff Rayleigh scaling e = clamp((r . z) / (z . A_eff z), 0, 3) * z
        # eliminates conservative D_l1 post-smoother under-scaling uniformly for rigid and non-rigid solves.
        scratch_e = self.cg_e if _VPCG_ITERS <= 1 else self.x0[0:n]
        wp.launch(
            cg_init_p_and_rz_tiles,
            dim=(self.world_count, sb, self.dot_tile),
            inputs=[sb, self.world_offsets, self.world_ranged, unknown, self.node_world, self.cg_r, z],
            outputs=[self.cg_p, scratch_e, self.partial_f64, self.rz_a],
            block_dim=self.dot_tile,
            device=device,
        )
        if sb > 1:
            wp.launch(
                world_finalize_f64, dim=self.world_count, inputs=[sb, self.partial_f64],
                outputs=[self.rz_a, self._no_f64], device=device,
            )
        self._apply_A_eff_and_pap()
        wp.launch(
            rayleigh_scale_rigid_e, dim=n,
            inputs=[unknown, self.node_world, self.rz_a, self.pap, self.cg_p],
            outputs=[self.cg_e], device=device,
        )

        self._remove_closed_mode(self.cg_e, self._no_float)

    def _coupled_step(self, contact_solver):
        """Clamp direction, apply pressure delta, FISTA contact re-project, and commit exact monotone ``t*``."""
        device = self.device
        n = self.n
        rheology = self.rheology
        coll = self.collision
        vel = self.momentum.velocity
        lam = coll.collider_impulse
        has_rig = int(self.has_rigidity and self.n_col > 0)

        # Save pre-step state (vel_0, active lam_0, rigid cv_0) in a single launch
        compact_sub = self._can_use_compact_subgrid(contact_solver)
        if compact_sub:
            ac = contact_solver.active_contacts
            ac_cnt = contact_solver.active_col_count
            c_stride = contact_solver.active_col_stride
            wp.launch(
                save_coupled_state_compact,
                dim=max(self.n_vel, c_stride),
                inputs=[c_stride, ac, ac_cnt, vel, lam],
                outputs=[self.vel_0, self.lam_0],
                device=device,
            )
        else:
            cv_src = coll.collider_velocities if has_rig else self._no_vec3
            cv_dst = self.cv_0 if has_rig else self._no_vec3
            save_dim = max(self.n_vel, self.n_col)
            wp.launch(
                save_coupled_state,
                dim=save_dim,
                inputs=[coll.collider_friction, vel, lam, cv_src],
                outputs=[self.vel_0, self.lam_0, cv_dst],
                device=device,
            )

        # Save s0, clamp direction to feasible cone, apply trial pressure delta
        wp.launch(
            clamp_and_apply_trial_pressure,
            dim=n,
            inputs=[self.active, self.mask[0:n], self.cg_e, rheology.yield_params],
            outputs=[rheology.stress, self.s0_saved, self.d_trial, self.delta_stress],
            device=device,
        )
        self.op.apply_stress_delta(self.delta_stress, vel)

        # Wall- and active-contact-guarded FISTA contact re-projection (impulses stay inside Coulomb friction cone)
        if self._can_solve_contacts(contact_solver):
            self._run_fista_contacts(contact_solver, only_contact_vel=True)

        # Matrix-free exact coupled dual energy quadratic: dE(t) = -L t + 0.5 Q t^2 (in float64 per world)
        vb = self.vel_blocks
        wp.launch(
            world_vel_lq_tiles,
            dim=(self.world_count, vb, self.dot_tile),
            inputs=[
                vb, self.vel_offsets, self.vel_ranged, self.single_world, self.n_vel, self.vel_world,
                self.momentum.inv_volume, self.vel_0, vel,
            ],
            outputs=[self.partial_f64, self.L_v, self.Q_v],
            block_dim=self.dot_tile,
            device=device,
        )
        if vb > 1:
            wp.launch(
                world_finalize_f64, dim=self.world_count, inputs=[vb, self.partial_f64],
                outputs=[self.L_v, self.Q_v], device=device,
            )

        sb = self.strain_blocks
        if self.has_compliance:
            comp = rheology.compliance_mat
            comp_args = [1, comp.offsets, comp.columns, comp.values]
        else:
            comp_args = [0, self._no_int, self._no_int, self._no_mat66]
        wp.launch(
            world_strain_lq_tiles,
            dim=(self.world_count, sb, self.dot_tile),
            inputs=[
                sb, self.world_offsets, self.world_ranged, self.active, self.node_world,
                rheology.elastic_strain_delta, *comp_args, rheology.stress, self.s0_saved, self.d_trial,
            ],
            outputs=[self.partial_f64, self.L_s, self.Q_s],
            block_dim=self.dot_tile,
            device=device,
        )
        if sb > 1:
            wp.launch(
                world_finalize_f64, dim=self.world_count, inputs=[sb, self.partial_f64],
                outputs=[self.L_s, self.Q_s], device=device,
            )

        if self.n_col > 0:
            if compact_sub:
                cb = self.col_blocks_compact
                wp.launch(
                    world_contact_lq_compact_tiles,
                    dim=(self.world_count, cb, self.dot_tile),
                    inputs=[
                        cb, self.col_offsets, self.col_ranged, self.single_world,
                        ac, ac_cnt, self.col_world, self.lam_0, lam, coll.collider_velocities,
                    ],
                    outputs=[self.partial_f64, self.L_c, self.Q_c],
                    block_dim=self.dot_tile,
                    device=device,
                )
                if cb > 1:
                    wp.launch(
                        world_finalize_f64, dim=self.world_count, inputs=[cb, self.partial_f64],
                        outputs=[self.L_c, self.Q_c], device=device,
                    )
            else:
                cb = self.col_blocks
                cv0_arr = self.cv_0 if has_rig else coll.collider_velocities
                cv1_arr = coll.collider_velocities if has_rig else self._no_vec3
                wp.launch(
                    world_contact_lq_tiles,
                    dim=(self.world_count, cb, self.dot_tile),
                    inputs=[
                        cb, self.col_offsets, self.col_ranged, self.single_world, self.n_col, self.col_world,
                        coll.collider_friction, has_rig, self.lam_0, lam, cv0_arr, cv1_arr,
                    ],
                    outputs=[self.partial_f64, self.L_c, self.Q_c],
                    block_dim=self.dot_tile,
                    device=device,
                )
                if cb > 1:
                    wp.launch(
                        world_finalize_f64, dim=self.world_count, inputs=[cb, self.partial_f64],
                        outputs=[self.L_c, self.Q_c], device=device,
                    )
        else:
            self.L_c.zero_()
            self.Q_c.zero_()

        wp.launch(
            compute_coupled_step_scale, dim=self.world_count,
            inputs=[self.L_v, self.Q_v, self.L_s, self.Q_s, self.L_c, self.Q_c],
            outputs=[self.t_star], device=device,
        )

        # Convex blend to exact monotone step t* in [0, 1]
        if compact_sub:
            wp.launch(
                blend_coupled_state_compact,
                dim=max(n, self.n_vel, c_stride),
                inputs=[
                    c_stride, ac, ac_cnt, self.single_world, self.active, self.node_world, self.vel_world,
                    self.col_world, self.vel_gate, self.col_gate, self.t_star, self.s0_saved, self.d_trial,
                    self.vel_0, self.lam_0,
                ],
                outputs=[rheology.stress, vel, lam],
                device=device,
            )
        else:
            cv_arr = coll.collider_velocities if has_rig else self._no_vec3
            cv0_blend = self.cv_0 if has_rig else self._no_vec3
            blend_dim = max(n, self.n_vel, self.n_col)
            wp.launch(
                blend_coupled_state,
                dim=blend_dim,
                inputs=[
                    self.single_world, self.active, self.node_world, self.vel_world, self.col_world,
                    self.vel_gate, self.col_gate, coll.collider_friction, has_rig, self.t_star,
                    self.s0_saved, self.d_trial, self.vel_0, self.lam_0, cv0_blend,
                ],
                outputs=[rheology.stress, vel, lam, cv_arr],
                device=device,
            )

    def correct(self, contact_solver=None):
        """One contact-reprojected V-PCG pressure correction (between batches of sweeps; after :meth:`assemble`)."""
        cs = self.contact_solver if contact_solver is None else contact_solver
        if self._can_solve_contacts(cs):
            cs.solve()
        self._pressure_residual()
        self._vpcg_direction()
        self._coupled_step(cs)

    def release(self):
        for t in self._temps:
            t.release()
        self._temps = []
