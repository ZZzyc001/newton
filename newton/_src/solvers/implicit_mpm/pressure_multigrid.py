# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Contact-aware pressure coarse-space correction for the colored Gauss-Seidel rheology solve (V-cycle).

The nonlinear Gauss-Seidel sweeps of :func:``solve_rheology.solve_rheology`` contract the smooth pressure modes of a
liquid or granular column by about ``1 - (pi / n)^2`` per sweep on an ``n``-cell domain, so large scenes stop at their
iteration cap with the hydrostatic load unresolved (v1.2 GPU probe: every step of the 50k / 150k / 500k scenes hit the
cap, the 50k one even at eight times the cap). This module removes those modes on a hierarchy of aggregated cells after
every batch of sweeps, at every scale (no scale threshold), so the sweeps only have to resolve local modes and the
active set (unilateral pressure, yield, friction, contacts).

Fine operator (assembled every step from the solver's own data, no host synchronization)
    The pressure block of the Delassus operator: for P0 strain nodes (one per cell) and Q1 velocity nodes, the
    spherical stress dof ``s`` (dof 0 of :class:``warp.fem.SymmetricTensorMapper``, ``value = s sqrt(2/3) I``) moves velocity
    node ``v`` by ``M_v^-1 s sqrt(2/3) b_iv`` and the spherical strain dof of node ``j`` reads ``(2 / sqrt(6)) b_jv . u_v``, so
    ``A_ij = (2/3) sum_v M_v^-1 b_jv . P_v b_iv`` (``b``: the strain-matrix blocks, ``M_v^-1``: the inverse node volume
    mass). At a velocity node in collider contact ``P_v = I - n n^T`` removes the wall-normal motion: walls are Neumann for
    the pressure (the floor carries the hydrostatic load). Free surfaces need no special treatment: the light surface
    nodes make the operator stiff there (Dirichlet-like). The stencil is the 27-cell neighbourhood (cells sharing a
    velocity node); neighbours are found through the strain matrix and its transpose.

Coarse levels
    Cells are aggregated 2 x 2 x 2 by their integer coordinates (``ijk >> 1``, per world), with sync-free radix-sorted
    keys; the coarse operator is the exact Galerkin product ``P^T A P`` (piecewise-constant aggregation), again a 27-cell
    stencil. The number of levels follows the fluid extent in cells (``ceil(log2 n)``, set by the builder).

Correction (in the middle of every batch of sweeps: sweeps, V-cycle, sweeps)
    Residual of the active pressure constraints ``r_i = -u_i`` (``u``: spherical strain rate of the current velocity plus
    the strain right-hand side) at nodes holding pressure or compressing (``s_i > 0`` or ``u_i < 0``), zero elsewhere
    (separating free-surface cells). Those cells are Dirichlet nodes of the correction at the fine level (zero
    correction, no equation: masked smoother, residual and prolongation). With a zero residual but free unknowns they
    act as a lid on the free surface, and the step adds pressure there and raises the true dual energy (v1.3 R2: a
    sloshing tank damped from 1.18 Hz to 0.14-0.84 Hz). The masked correction is a descent direction of the projected problem.
    The first sweeps resolve the wall contacts the residual is measured on (a correction before any sweep pressurizes
    against wall-normal velocities the contact impulses remove: a double count that pumps energy); the last sweeps
    restore the active set, so a solve always ends on projected Gauss-Seidel sweeps. One V(1,1) cycle with one
    L1-Jacobi sweep per level (``x += (b - A x) / sum_j |A_ij|``, convergent for any SPD stencil without a damping
    parameter) and the coarsest level iterated over its extent; the correction ``e`` is scaled by the energy-optimal
    step ``alpha = r.e / e.A e`` per world (exact for the linearised problem) and applied to the stress and, through
    ``B^T``, to the velocities.

Applies to P0 strain with incompressible materials (no compliant particles): there the pressure is a constraint.

Fixed-capacity strain partitions (``max_active_cell_count``): only rows with a non-empty strain row are active (the
others carry no cell and undefined data); every kernel tests the activity mask, so unused rows never enter the
residual, the aggregation or the per-world dot products.

Determinism: no float atomics. The coarse operator and residual are gathered per aggregate over its children in the
radix-sorted order, the contact normals per velocity node through the transposed contact matrix, and the per-world dot
products are fixed-order tile reductions, so repeated runs give identical corrections.
"""

import math

import warp as wp
import warp.fem as fem
import warp.sparse as wps

from .rheology_solver_kernels import mat13, vec6

wp.set_module_options({"enable_backward": False})

__all__ = ["PressureMultigrid", "make_strain_node_coordinates_kernel", "pressure_multigrid_levels", "strain_row_activity"]

_STENCIL_WIDTH = 3
_DOT_TILE = 256
"""Threads of the per-world dot-product tile reduction (one block per world; fixed summation order)."""
_STENCIL = _STENCIL_WIDTH**3
_COARSE_KEY_BIAS = wp.constant(wp.int64(1 << 15))
_KEY_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))
_vec_stencil = wp.types.vector(length=_STENCIL, dtype=wp.float32)
_ivec_stencil = wp.types.vector(length=_STENCIL, dtype=wp.int32)
_SPHERICAL_COUPLING = wp.constant(2.0 / 3.0)
"""``(2 / sqrt(6)) * sqrt(2 / 3)``: spherical strain dof of ``outer(u, 2 b)`` times the spherical stress value."""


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
def _pack_key(world: int, c: wp.vec3i):
    return (
        (wp.int64(world) << wp.int64(48))
        | ((wp.int64(c[0]) + _COARSE_KEY_BIAS) << wp.int64(32))
        | ((wp.int64(c[1]) + _COARSE_KEY_BIAS) << wp.int64(16))
        | (wp.int64(c[2]) + _COARSE_KEY_BIAS)
    )


@wp.kernel
def contact_normals_nodal(
    collider_friction: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    node_normal: wp.array[wp.vec3],
):
    """Collider node = velocity node: the contact normal where the contact is active."""
    i = wp.tid()
    n = wp.vec3(0.0)
    if collider_friction[i] >= 0.0:
        n = wp.normalize(collider_normals[i])
    node_normal[i] = n


@wp.kernel
def contact_normals_subgrid_gather(
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    transposed_values: wp.array[float],
    collider_friction: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    node_normal: wp.array[wp.vec3],
):
    """Sub-grid contacts: weighted active contact normals gathered per velocity node (fixed order) and normalized."""
    v = wp.tid()
    n = wp.vec3(0.0)
    for b in range(transposed_offsets[v], transposed_offsets[v + 1]):
        c = transposed_columns[b]
        if collider_friction[c] >= 0.0:
            n += transposed_values[b] * wp.normalize(collider_normals[c])
    length = wp.length(n)
    node_normal[v] = wp.where(length > 0.0, n / length, wp.vec3(0.0))


@wp.kernel
def assemble_fine_stencil(
    strain_offsets: wp.array[int],
    strain_columns: wp.array[int],
    strain_values: wp.array[mat13],
    transposed_offsets: wp.array[int],
    transposed_columns: wp.array[int],
    transposed_values: wp.array[mat13],
    inv_volume: wp.array[float],
    node_normal: wp.array[wp.vec3],
    node_ijk: wp.array[wp.vec3i],
    node_world: wp.array[int],
    active: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
):
    """Contact-projected spherical Delassus rows ``A_ij = (2/3) sum_v M_v^-1 b_jv . P_v b_iv`` of strain node ``i``.

    Only active strain nodes (non-empty strain rows) are assembled; the other rows of the fixed-capacity strain
    partition are cleared (their coordinates, worlds and strain data are not defined)."""
    i = wp.tid()
    for s in range(_STENCIL):
        stencil[i, s] = 0.0
        neighbor[i, s] = -1
    if active[i] == 0:
        return
    ijk_i = node_ijk[i]
    world_i = node_world[i]
    for b in range(strain_offsets[i], strain_offsets[i + 1]):
        v = strain_columns[b]
        bi = strain_values[b]
        n = node_normal[v]
        pbi = bi - n * wp.dot(n, bi)
        weight = _SPHERICAL_COUPLING * inv_volume[v]
        for b2 in range(transposed_offsets[v], transposed_offsets[v + 1]):
            j = transposed_columns[b2]
            if active[j] == 0 or node_world[j] != world_i:
                continue
            d = node_ijk[j] - ijk_i
            if wp.abs(d[0]) > 1 or wp.abs(d[1]) > 1 or wp.abs(d[2]) > 1:
                continue
            bj = transposed_values[b2]
            s = _slot(d)
            stencil[i, s] = stencil[i, s] + weight * wp.dot(bj, pbi)
            neighbor[i, s] = j


@wp.kernel
def coarse_keys(
    count: wp.array[int],
    ijk: wp.array[wp.vec3i],
    world: wp.array[int],
    active: wp.array[int],
    keys: wp.array[wp.int64],
    order: wp.array[int],
):
    """Aggregate key ``(world, ijk >> 1)`` of every node of a level (sentinel past the level's count and, on the fine
    level, for inactive strain nodes: ``active`` is empty on coarse levels)."""
    i = wp.tid()
    order[i] = i
    valid = i < count[0]
    if valid and active.shape[0] > 0:
        valid = active[i] != 0
    if valid:
        c = wp.vec3i(ijk[i][0] >> 1, ijk[i][1] >> 1, ijk[i][2] >> 1)
        keys[i] = _pack_key(world[i], c)
    else:
        keys[i] = _KEY_SENTINEL


@wp.kernel
def aggregate_heads(sorted_keys: wp.array[wp.int64], count: int, heads: wp.array[int]):
    k = wp.tid()
    head = int(0)
    if k < count and sorted_keys[k] != _KEY_SENTINEL:
        if k == 0:
            head = 1
        elif sorted_keys[k] != sorted_keys[k - 1]:
            head = 1
    heads[k] = head


@wp.kernel
def assign_aggregates(
    sorted_keys: wp.array[wp.int64],
    order: wp.array[int],
    heads_scan: wp.array[int],
    fine_count: int,
    fine_ijk: wp.array[wp.vec3i],
    fine_world: wp.array[int],
    coarse_capacity: int,
    parent: wp.array[int],
    coarse_ijk: wp.array[wp.vec3i],
    coarse_world: wp.array[int],
    coarse_count: wp.array[int],
):
    """Parent aggregate of every node (``-1`` past the coarse capacity) and the aggregates' coordinates."""
    k = wp.tid()
    if k >= fine_count or sorted_keys[k] == _KEY_SENTINEL:
        return
    i = order[k]
    aggregate = heads_scan[k] - 1
    if aggregate >= coarse_capacity:
        parent[i] = -1
        return
    parent[i] = aggregate
    c = fine_ijk[i]
    coarse_ijk[aggregate] = wp.vec3i(c[0] >> 1, c[1] >> 1, c[2] >> 1)
    coarse_world[aggregate] = fine_world[i]
    wp.atomic_max(coarse_count, 0, aggregate + 1)


@wp.kernel
def aggregate_child_start(
    sorted_keys: wp.array[wp.int64], count: int, heads_scan: wp.array[int], heads: wp.array[int], start: wp.array[int]
):
    """First sorted position of every aggregate's children (the sorted keys keep each aggregate contiguous)."""
    k = wp.tid()
    if k < count and heads[k] != 0:
        aggregate = heads_scan[k] - 1
        if aggregate < start.shape[0]:  # aggregates past the coarse capacity are left out (no parent)
            start[aggregate] = k


@wp.kernel
def galerkin_gather(
    coarse_count: wp.array[int],
    fine_count: int,
    sorted_keys: wp.array[wp.int64],
    child_start: wp.array[int],
    order: wp.array[int],
    heads_scan: wp.array[int],
    fine_stencil: wp.array2d[float],
    fine_neighbor: wp.array2d[int],
    parent: wp.array[int],
    coarse_ijk: wp.array[wp.vec3i],
    coarse_stencil: wp.array2d[float],
    coarse_neighbor: wp.array2d[int],
):
    """``A_c[I, J] = sum_{i in I, j in J} A[i, j]`` gathered by coarse row over its children in the sorted order: the
    same exact Galerkin product as a scatter, but each sum has one fixed order (deterministic)."""
    I = wp.tid()
    acc = _vec_stencil(0.0)
    nbr = _ivec_stencil(-1)
    if I < coarse_count[0]:
        k = child_start[I]
        while k < fine_count:
            # (Warp evaluates both operands of ``and``: the bound is tested alone before reading the arrays)
            if sorted_keys[k] == _KEY_SENTINEL:
                break
            if heads_scan[k] - 1 != I:
                break
            i = order[k]
            for s in range(_STENCIL):
                a = fine_stencil[i, s]
                j = fine_neighbor[i, s]
                if a != 0.0 and j >= 0:
                    J = parent[j]
                    if J >= 0:
                        slot = _slot(coarse_ijk[J] - coarse_ijk[I])
                        acc[slot] = acc[slot] + a
                        nbr[slot] = J
            k += 1
    for s in range(_STENCIL):
        coarse_stencil[I, s] = acc[s]
        coarse_neighbor[I, s] = nbr[s]


@wp.kernel
def restrict_gather(
    coarse_count: wp.array[int],
    fine_count: int,
    sorted_keys: wp.array[wp.int64],
    child_start: wp.array[int],
    order: wp.array[int],
    heads_scan: wp.array[int],
    fine: wp.array[float],
    coarse: wp.array[float],
):
    """Coarse residual = sum of its children's residuals, in the sorted child order (deterministic)."""
    I = wp.tid()
    if I >= coarse_count[0]:
        coarse[I] = 0.0
        return
    acc = float(0.0)
    k = child_start[I]
    while k < fine_count:
        if sorted_keys[k] == _KEY_SENTINEL:
            break
        if heads_scan[k] - 1 != I:
            break
        acc += fine[order[k]]
        k += 1
    coarse[I] = acc


@wp.kernel
def world_dots_tiled(
    world_offsets: wp.array[int],
    ranged: int,
    active: wp.array[int],
    world: wp.array[int],
    r: wp.array[float],
    e: wp.array[float],
    ae: wp.array[float],
    re: wp.array[float],
    eae: wp.array[float],
):
    """Per-world ``r.e`` and ``e.A e`` over the active nodes of each world: one block per world, fixed strided
    partial sums then a tile reduction (deterministic, no atomics). ``ranged``: the world's rows are the contiguous
    range ``world_offsets[w:w + 2]``; otherwise every row ``[0, world_offsets[1])`` is scanned for its world."""
    w, t = wp.tid()
    beg = int(0)
    end = world_offsets[1]
    if ranged != 0:
        beg = world_offsets[w]
        end = world_offsets[w + 1]
    sre = float(0.0)
    seae = float(0.0)
    i = beg + t
    while i < end:
        if active[i] != 0 and world[i] == w:
            sre += r[i] * e[i]
            seae += e[i] * ae[i]
        i += wp.block_dim()
    tre = wp.tile_sum(wp.tile(sre))
    teae = wp.tile_sum(wp.tile(seae))
    if t == 0:
        re[w] = tre[0]
        eae[w] = teae[0]


@wp.kernel
def l1_scaling(count: wp.array[int], stencil: wp.array2d[float], l1: wp.array[float]):
    i = wp.tid()
    s = float(0.0)
    if i < count[0]:
        for k in range(_STENCIL):
            s += wp.abs(stencil[i, k])
    l1[i] = s


@wp.kernel
def pressure_residual(
    active: wp.array[int],
    strain: wp.array[vec6],
    stress: wp.array[vec6],
    residual: wp.array[float],
    pressure_set: wp.array[int],
):
    """``r = -u`` (spherical strain rate) where the pressure is active or the cell compresses (the pressure set), zero
    elsewhere and on the inactive rows of the capacity. Cells outside the set (separating, zero pressure) are Dirichlet
    nodes of the correction: their pressure stays zero and their strain rate is free."""
    i = wp.tid()
    r = float(0.0)
    in_set = int(0)
    if active[i] != 0:
        u = strain[i][0]
        if stress[i][0] > 0.0 or u < 0.0:
            r = -u
            in_set = 1
    residual[i] = r
    pressure_set[i] = in_set


@wp.kernel
def stencil_residual(
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    x: wp.array[float],
    b: wp.array[float],
    mask: wp.array[int],
    out: wp.array[float],
):
    """``out = b - A x``; zero at Dirichlet nodes (``mask[i] == 0``; an empty mask has none)."""
    i = wp.tid()
    if i >= count[0]:
        out[i] = 0.0
        return
    if mask.shape[0] > 0:
        if mask[i] == 0:
            out[i] = 0.0
            return
    ax = float(0.0)
    for s in range(_STENCIL):
        j = neighbor[i, s]
        if j >= 0:
            ax += stencil[i, s] * x[j]
    out[i] = b[i] - ax


@wp.kernel
def l1_jacobi(
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    l1: wp.array[float],
    b: wp.array[float],
    x_in: wp.array[float],
    mask: wp.array[int],
    x_out: wp.array[float],
):
    """``x_out = x_in + (b - A x_in) / sum_j |A_ij|``; Dirichlet nodes (``mask[i] == 0``) stay zero."""
    i = wp.tid()
    if i >= count[0] or l1[i] <= 0.0:
        x_out[i] = 0.0
        return
    if mask.shape[0] > 0:
        if mask[i] == 0:
            x_out[i] = 0.0
            return
    ax = float(0.0)
    for s in range(_STENCIL):
        j = neighbor[i, s]
        if j >= 0:
            ax += stencil[i, s] * x_in[j]
    x_out[i] = x_in[i] + (b[i] - ax) / l1[i]


@wp.kernel
def prolong_add(
    count: wp.array[int], parent: wp.array[int], coarse: wp.array[float], mask: wp.array[int], fine: wp.array[float]
):
    i = wp.tid()
    if i >= count[0]:
        return
    if mask.shape[0] > 0:
        if mask[i] == 0:
            return
    p = parent[i]
    if p >= 0:
        fine[i] = fine[i] + coarse[p]


@wp.kernel
def scaled_stress_correction(
    active: wp.array[int],
    world: wp.array[int],
    e: wp.array[float],
    re: wp.array[float],
    eae: wp.array[float],
    stress: wp.array[vec6],
    delta: wp.array[vec6],
):
    """``delta_0 = alpha_w e`` with ``alpha_w = r.e / e.A e`` of the node's world (no step on a non-positive curvature).

    Inactive rows of the capacity get a zero delta and keep their stress."""
    i = wp.tid()
    d = vec6(0.0)
    if active[i] != 0:
        w = world[i]
        if w >= 0 and w < re.shape[0]:
            if eae[w] > 0.0 and re[w] > 0.0:
                d[0] = (re[w] / eae[w]) * e[i]
        stress[i] = stress[i] + d
    delta[i] = d


@wp.kernel
def stencil_apply(
    count: wp.array[int],
    stencil: wp.array2d[float],
    neighbor: wp.array2d[int],
    x: wp.array[float],
    out: wp.array[float],
):
    i = wp.tid()
    if i >= count[0]:
        out[i] = 0.0
        return
    ax = float(0.0)
    for s in range(_STENCIL):
        j = neighbor[i, s]
        if j >= 0:
            ax += stencil[i, s] * x[j]
    out[i] = ax


@wp.kernel
def strain_row_activity(strain_offsets: wp.array[int], active: wp.array[int]):
    """Active strain nodes: a non-empty strain-matrix row (the strain partition has a fixed capacity, and its unused
    rows (no cell, undefined coordinates) assemble to nothing)."""
    i = wp.tid()
    active[i] = wp.where(strain_offsets[i + 1] > strain_offsets[i], 1, 0)


def make_strain_node_coordinates_kernel(grid):
    """Integer cell coordinates (``floor(centre / h + 1/2)``, consistent within a grid) and world of every P0 strain node."""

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
            # Unused rows of the strain capacity: no cell (never aggregated, never corrected)
            node_ijk[tau] = wp.vec3i(0)
            node_world[tau] = -1
            return
        cell = space_node_indices[tau]
        sample = fem.make_free_sample(cell, wp.vec3(0.5))
        q = grid.cell_position(geo, sample) / h + wp.vec3(0.5)
        node_ijk[tau] = wp.vec3i(int(wp.floor(q[0])), int(wp.floor(q[1])), int(wp.floor(q[2])))
        world = int(0)
        if separate_worlds:
            world = wp.max(grid.cell_environment_index(geo, sample), 0)
        node_world[tau] = world

    return strain_node_coordinates


class PressureMultigrid:
    """Aggregation hierarchy of the contact-projected pressure operator and its V-cycle correction (see module doc).

    Built once per rheology solve (before the iterations, from the current strain matrix, masses and contacts);
    :meth:`correct` is called after each batch of Gauss-Seidel sweeps. Every array is sized on the host from the strain
    node count (coarse level ``l`` holds at most ``ceil(N / 2^l)`` aggregates; overflow aggregates are left out of
    the correction), every count lives on the device: no host synchronization, graph capturable.
    """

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
    ):
        self.op = delassus_operator
        self.rheology = delassus_operator.rheology
        self.momentum = delassus_operator.momentum
        self.device = self.momentum.velocity.device
        self.world_count = max(1, int(world_count))
        self.levels = max(1, int(levels))
        self._temps = []
        n = int(self.rheology.stress.shape[0])
        self.n = n
        device = self.device

        def borrow(shape, dtype):
            t = fem.borrow_temporary(temporary_store, shape=shape, dtype=dtype, device=device)
            self._temps.append(t)
            return t

        self.op.require_strain_mat_transpose()
        n_vel = int(self.momentum.velocity.shape[0])
        normals = borrow(n_vel, wp.vec3)
        normals.zero_()
        if collision.collider_mat.nnz > 0:
            # The sub-grid contact solver built the transpose (velocity node -> contacts) before this hierarchy
            transposed = collision.transposed_collider_mat
            wp.launch(
                contact_normals_subgrid_gather,
                dim=n_vel,
                inputs=[
                    transposed.offsets,
                    transposed.columns,
                    transposed.values,
                    collision.collider_friction,
                    collision.collider_normals,
                ],
                outputs=[normals],
                device=device,
            )
        elif collision.collider_impulse.shape[0] == n_vel:
            wp.launch(
                contact_normals_nodal,
                dim=n_vel,
                inputs=[collision.collider_friction, collision.collider_normals],
                outputs=[normals],
                device=device,
            )

        caps = [n]
        for _level in range(1, self.levels):
            caps.append(max(1, (caps[-1] + 1) // 2))
        self.caps = caps
        self.stencil = [borrow((c, _STENCIL), float) for c in caps]
        self.neighbor = [borrow((c, _STENCIL), int) for c in caps]
        self.l1 = [borrow(c, float) for c in caps]
        self.x = [borrow(c, float) for c in caps]
        self.x_tmp = [borrow(c, float) for c in caps]
        self.b = [borrow(c, float) for c in caps]
        self.res = [borrow(c, float) for c in caps]
        self.ijk = [node_ijk] + [borrow(c, wp.vec3i) for c in caps[1:]]
        self.world = [node_world] + [borrow(c, int) for c in caps[1:]]
        self.parent = [borrow(c, int) for c in caps[:-1]]
        self.count = [borrow(1, int) for _ in caps]
        self.count[0].fill_(n)
        # Fine-level activity: rows of the fixed-capacity strain partition that carry a strain row (device, no sync)
        if active is None:
            active = borrow(n, int)
            wp.launch(strain_row_activity, dim=n, inputs=[self.rheology.strain_mat.offsets], outputs=[active], device=device)
        self.active = active
        self._no_mask = wp.empty(0, dtype=int, device=device)

        strain = self.rheology.strain_mat
        transposed = self.rheology.transposed_strain_mat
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
                normals,
                node_ijk,
                node_world,
                self.active,
            ],
            outputs=[self.stencil[0], self.neighbor[0]],
            device=device,
        )
        # Per fine level: sorted keys / order, aggregate scan and child start (deterministic gathers)
        self.sorted_keys, self.sorted_order, self.heads_scan, self.child_start = [], [], [], []
        for level in range(1, self.levels):
            fine_cap = caps[level - 1]
            keys = borrow(2 * fine_cap, wp.int64)
            order = borrow(2 * fine_cap, int)
            heads = borrow(fine_cap, int)
            scan = borrow(fine_cap, int)
            start = borrow(caps[level], int)
            wp.launch(
                coarse_keys,
                dim=fine_cap,
                inputs=[
                    self.count[level - 1],
                    self.ijk[level - 1],
                    self.world[level - 1],
                    self.active if level == 1 else self._no_mask,
                ],
                outputs=[keys, order],
                device=device,
            )
            wp.utils.radix_sort_pairs(keys, order, fine_cap)
            wp.launch(aggregate_heads, dim=fine_cap, inputs=[keys, fine_cap], outputs=[heads], device=device)
            wp.utils.array_scan(heads, scan, inclusive=True)
            self.count[level].zero_()
            self.parent[level - 1].fill_(-1)
            wp.launch(
                assign_aggregates,
                dim=fine_cap,
                inputs=[keys, order, scan, fine_cap, self.ijk[level - 1], self.world[level - 1], caps[level]],
                outputs=[self.parent[level - 1], self.ijk[level], self.world[level], self.count[level]],
                device=device,
            )
            start.fill_(fine_cap)
            wp.launch(aggregate_child_start, dim=fine_cap, inputs=[keys, fine_cap, scan, heads], outputs=[start], device=device)
            self.sorted_keys.append(keys)
            self.sorted_order.append(order)
            self.heads_scan.append(scan)
            self.child_start.append(start)
            wp.launch(
                galerkin_gather,
                dim=caps[level],
                inputs=[
                    self.count[level],
                    fine_cap,
                    keys,
                    start,
                    order,
                    scan,
                    self.stencil[level - 1],
                    self.neighbor[level - 1],
                    self.parent[level - 1],
                    self.ijk[level],
                ],
                outputs=[self.stencil[level], self.neighbor[level]],
                device=device,
            )
        for level in range(self.levels):
            wp.launch(
                l1_scaling,
                dim=caps[level],
                inputs=[self.count[level], self.stencil[level]],
                outputs=[self.l1[level]],
                device=device,
            )
        # Contiguous node range of every world (environment-first strain partitions), for the tiled dot products
        offsets = self.rheology.strain_environment_offsets
        self.world_ranged = int(offsets is not None and int(offsets.shape[0]) == self.world_count + 1)
        if self.world_ranged:
            self.world_offsets = offsets
        else:
            # [0, n] written on the device (no host data copy: the hierarchy may be built inside a captured graph)
            self.world_offsets = borrow(2, int)
            self.world_offsets.zero_()
            self.world_offsets[1:].fill_(n)
        self.dot_tile = _DOT_TILE if wp.get_device(device).is_cuda else 1
        self.strain_now = borrow(n, vec6)
        self.delta_stress = borrow(n, vec6)
        self.ae = borrow(n, float)
        self.pressure_set = borrow(n, int)
        self.re = borrow(self.world_count, float)
        self.eae = borrow(self.world_count, float)
        # The coarsest level spans at most two cells per axis of the fluid extent (levels = ceil(log2 n) + 1), i.e. it
        # lies within one 3 x 3 x 3 stencil: every sweep couples all its cells; it is swept the stencil width (3) times.
        self.coarsest_sweeps = _STENCIL_WIDTH

    def _mask(self, level: int):
        """Dirichlet mask of a level: the fine level's pressure set; the coarse levels have none."""
        return self.pressure_set if level == 0 else self._no_mask

    def _smooth(self, level: int, sweeps: int):
        x, tmp = self.x[level], self.x_tmp[level]
        for _ in range(sweeps):
            wp.launch(
                l1_jacobi,
                dim=self.caps[level],
                inputs=[
                    self.count[level],
                    self.stencil[level],
                    self.neighbor[level],
                    self.l1[level],
                    self.b[level],
                    x,
                    self._mask(level),
                ],
                outputs=[tmp],
                device=self.device,
            )
            wp.copy(x, tmp)

    def _vcycle(self, level: int):
        self.x[level].zero_()
        if level == self.levels - 1:
            self._smooth(level, self.coarsest_sweeps)
            return
        self._smooth(level, 1)
        wp.launch(
            stencil_residual,
            dim=self.caps[level],
            inputs=[
                self.count[level],
                self.stencil[level],
                self.neighbor[level],
                self.x[level],
                self.b[level],
                self._mask(level),
            ],
            outputs=[self.res[level]],
            device=self.device,
        )
        wp.launch(
            restrict_gather,
            dim=self.caps[level + 1],
            inputs=[
                self.count[level + 1],
                self.caps[level],
                self.sorted_keys[level],
                self.child_start[level],
                self.sorted_order[level],
                self.heads_scan[level],
                self.res[level],
            ],
            outputs=[self.b[level + 1]],
            device=self.device,
        )
        self._vcycle(level + 1)
        wp.launch(
            prolong_add,
            dim=self.caps[level],
            inputs=[self.count[level], self.parent[level], self.x[level + 1], self._mask(level)],
            outputs=[self.x[level]],
            device=self.device,
        )
        self._smooth(level, 1)

    def correct(self):
        """One V-cycle correction of the spherical stress and the velocities (call between sweep batches)."""
        device = self.device
        rheology = self.rheology
        self.op.apply_velocity_delta(
            self.momentum.velocity, rheology.elastic_strain_delta, self.strain_now, alpha=1.0, beta=1.0
        )
        wp.launch(
            pressure_residual,
            dim=self.n,
            inputs=[self.active, self.strain_now, rheology.stress],
            outputs=[self.b[0], self.pressure_set],
            device=device,
        )
        self._vcycle(0)
        wp.launch(
            stencil_apply,
            dim=self.n,
            inputs=[self.count[0], self.stencil[0], self.neighbor[0], self.x[0]],
            outputs=[self.ae],
            device=device,
        )
        wp.launch(
            world_dots_tiled,
            dim=(self.world_count, self.dot_tile),
            inputs=[self.world_offsets, self.world_ranged, self.active, self.world[0], self.b[0], self.x[0], self.ae],
            outputs=[self.re, self.eae],
            block_dim=self.dot_tile,
            device=device,
        )
        wp.launch(
            scaled_stress_correction,
            dim=self.n,
            inputs=[self.active, self.world[0], self.x[0], self.re, self.eae],
            outputs=[rheology.stress, self.delta_stress],
            device=device,
        )
        self.op.apply_stress_delta(self.delta_stress, self.momentum.velocity)

    def release(self):
        for t in self._temps:
            t.release()
        self._temps = []
