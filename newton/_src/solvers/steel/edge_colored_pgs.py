# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact-graph Edge-Colored Parallel Gauss-Seidel & Per-World Deterministic Contact Sorting.

Replaces degree-damped global Jacobi with conflict-free omega=1.0 Gauss-Seidel passes on
large rigid-body worlds:
  1. Active contact edges ``(body_a, body_b)`` are edge-colored so no two contacts of the
     same color share a dynamic body -> plain non-atomic in-place velocity updates at ``omega=1.0``.
  2. Zero-contact bodies are skipped completely (O(1) sparse overhead, zero scaling cliff).
  3. Per-world deterministic contact ordering guarantees cross-world isolation and bit-exact
     reproducibility independent of narrow-phase thread scheduling.
  4. Optional (opt-in, off by default) projected Nesterov momentum with gradient restart on the colored
     rows, the global-memory counterpart of ``SolverSteel(nesterov_momentum=True)``'s shared-memory sweep
     (:func:`colored_pgs_reference` is its NumPy mirror).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "MOMENTUM_DOT_CHUNK_ROWS",
    "colored_pgs_reference",
    "deterministic_contact_order_cpu",
    "edge_color_contacts_cpu",
    "get_edge_colored_pgs_kernels",
    "verify_edge_coloring_cpu",
]

# Rows one thread folds into a partial of a world's momentum-restart dot product (a fixed split keeps the sum
# order, hence the restart decision, independent of thread scheduling).
MOMENTUM_DOT_CHUNK_ROWS = 256


def deterministic_contact_order_cpu(
    world_ids: np.ndarray,
    body_a: np.ndarray,
    body_b: np.ndarray,
    positions: np.ndarray,
    *,
    pos_quantum_m: float = 1.0e-5,
) -> np.ndarray:
    """Return canonical permutation sorting contacts by ``(world, min_body, max_body, quantized_pos)``.

    Ensures strict per-world isolation and run-to-run bit determinism regardless of
    broad-phase / narrow-phase parallel emission order.
    """
    n = len(world_ids)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    ba = np.asarray(body_a, dtype=np.int64)
    bb = np.asarray(body_b, dtype=np.int64)
    b_lo = np.minimum(ba, bb)
    b_hi = np.maximum(ba, bb)
    inv_q = 1.0 / max(float(pos_quantum_m), 1.0e-12)
    qpos = np.rint(np.asarray(positions, dtype=np.float64) * inv_q).astype(np.int64)
    # lexsort sorts by last key first
    keys = (qpos[:, 2], qpos[:, 1], qpos[:, 0], b_hi, b_lo, np.asarray(world_ids, dtype=np.int64))
    return np.lexsort(keys).astype(np.int32)


def edge_color_contacts_cpu(
    body_a: np.ndarray,
    body_b: np.ndarray,
    *,
    max_colors: int = 32,
) -> tuple[np.ndarray, int]:
    """Greedy edge-coloring of active contact pairs ``(body_a, body_b)``.

    Static/ground endpoints (``body < 0``) do not create contention because static bodies have
    zero inverse mass and never write to velocity scratch buffers.

    Returns ``(colors, num_colors)`` where rows with ``colors[i] == -1`` overflowed ``max_colors``
    and should be handled by a degree-damped fallback pass.
    """
    ba = np.asarray(body_a, dtype=np.int32)
    bb = np.asarray(body_b, dtype=np.int32)
    n = len(ba)
    colors = np.full(n, -1, dtype=np.int32)
    if n == 0:
        return colors, 0

    max_b = max(int(ba.max()), int(bb.max()), 0) + 1
    used_mask = np.zeros(max_b, dtype=np.uint64)
    cap = min(int(max_colors), 63)
    num_colors = 0

    for i in range(n):
        a = int(ba[i])
        b = int(bb[i])
        forbidden = np.uint64(0)
        if a >= 0:
            forbidden |= used_mask[a]
        if b >= 0 and b != a:
            forbidden |= used_mask[b]
        chosen = -1
        for c in range(cap):
            bit = np.uint64(1) << np.uint64(c)
            if (forbidden & bit) == 0:
                chosen = c
                if a >= 0:
                    used_mask[a] |= bit
                if b >= 0 and b != a:
                    used_mask[b] |= bit
                break
        colors[i] = chosen
        if chosen + 1 > num_colors:
            num_colors = chosen + 1

    return colors, num_colors


def verify_edge_coloring_cpu(body_a: np.ndarray, body_b: np.ndarray, colors: np.ndarray) -> bool:
    """Verify that no two colored contact edges of the same color share a dynamic body ``>= 0``."""
    seen_per_color: dict[int, set[int]] = {}
    for a, b, c in zip(body_a, body_b, colors):
        ci = int(c)
        if ci < 0:
            continue
        s = seen_per_color.setdefault(ci, set())
        ai, bi = int(a), int(b)
        if ai >= 0:
            if ai in s:
                return False
            s.add(ai)
        if bi >= 0 and bi != ai:
            if bi in s:
                return False
            s.add(bi)
    return True


def colored_pgs_reference(
    delassus: np.ndarray,
    rhs: np.ndarray,
    colors: np.ndarray,
    iterations: int,
    *,
    momentum: bool = False,
    impulses: np.ndarray | None = None,
    restart_iteration: int = -1,
) -> np.ndarray:
    """NumPy mirror of the edge-colored sweep of normal contact rows, with the opt-in Nesterov momentum.

    Solves ``lam >= 0, w = A lam + rhs >= 0, lam w = 0`` by projected Gauss-Seidel over the color classes in
    ascending order (rows of one class share no dynamic body, so ``A[i, j] = 0`` inside a class and the class is
    updated at once, as the conflict-free parallel pass does); rows with color ``-1`` are not swept here.

    With ``momentum``, every sweep after the first starts from the projected extrapolation
    ``y = max(lam + beta_k (lam - lam_prev), 0)``, ``beta_k = (k - 1) / (k + 2)`` (0 for ``k <= 1``), where ``k``
    counts the sweeps since the last restart: ``k`` returns to 0 when the previous sweep's correction opposed its
    extrapolation (``(lam - y_prev) . (y_prev - lam_prev) < 0``, O'Donoghue-Candes gradient restart) and at
    ``restart_iteration`` (the sweep friction switches on). Only colored rows are extrapolated.

    Returns:
        Impulses before the first sweep and after each sweep, shape ``(iterations + 1, n)``.
    """
    a = np.asarray(delassus, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    col = np.asarray(colors, dtype=np.int64)
    n = len(b)
    lam = np.zeros(n) if impulses is None else np.asarray(impulses, dtype=np.float64).copy()
    diag = np.diag(a)
    prev = lam.copy()
    ext = np.zeros(n)
    k = 0
    colored = col >= 0
    hist = [lam.copy()]
    for it in range(int(iterations)):
        if momentum and it > 0:
            dot = float(np.sum((lam - prev - ext) * ext))
            k = 0 if (dot < 0.0 or it == int(restart_iteration)) else k + 1
            beta = (k - 1.0) / (k + 2.0) if k > 1 else 0.0
            y = np.where(colored, np.maximum(lam + beta * (lam - prev), 0.0), lam)
            prev = lam.copy()
            ext = y - lam
            lam = y
        for c in sorted({int(x) for x in col[colored]}):
            idx = np.flatnonzero(col == c)
            with np.errstate(all="ignore"):
                res = a[idx] @ lam + b[idx]
            lam[idx] = np.maximum(lam[idx] - res / diag[idx], 0.0)
        hist.append(lam.copy())
    return np.asarray(hist)


_EC_PGS_KERNELS = None


def get_edge_colored_pgs_kernels():
    """Return Warp GPU kernels for Jones-Plassmann parallel edge coloring and omega=1.0 GS."""
    global _EC_PGS_KERNELS
    if _EC_PGS_KERNELS is not None:
        return _EC_PGS_KERNELS

    import warp as wp

    # Postponed annotations are resolved in module globals by Warp; expose the lazily imported module there.
    globals()["wp"] = wp

    from .friction import friction_pair_candidate
    from .friction_patches import patch_normal_load
    from .kernels import PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION

    @wp.func
    def _jp_edge_priority(cur: int, color_id: int) -> int:
        """Deterministic 30-bit unsigned hash priority breaking monotone index chains in Jones-Plassmann."""
        x = wp.uint32(cur + 1) * wp.uint32(747796405) + wp.uint32(color_id + 1) * wp.uint32(2891336453)
        x = ((x >> wp.uint32(16)) ^ x) * wp.uint32(277803737)
        x = (x >> wp.uint32(16)) ^ x
        return int(x & wp.uint32(0x3FFFFFFF)) + 1

    @wp.kernel(enable_backward=False)
    def init_edge_colors_kernel(row_color: wp.array2d[int]):
        world, cur = wp.tid()
        row_color[world, cur] = -1

    @wp.kernel(enable_backward=False)
    def jp_claim_body_winner_kernel(
        mf_contact_rows_end: wp.array[int],
        mf_constraint_count: wp.array[int],
        mf_row_type: wp.array2d[int],
        mf_dof_a: wp.array2d[int],
        mf_dof_b: wp.array2d[int],
        color_id: int,
        row_color: wp.array2d[int],
        body_winner: wp.array2d[int],
    ):
        """Phase 1 of parallel independent-set edge coloring: uncolored edges bid with hashed priority."""
        world, cur = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        if cur >= m_end or row_color[world, cur] >= 0:
            return
        if mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_CONTACT:
            return
        prio = _jp_edge_priority(cur, color_id)
        da = mf_dof_a[world, cur]
        db = mf_dof_b[world, cur]
        if da >= 0:
            wp.atomic_max(body_winner, world, da // 6, prio)
        if db >= 0:
            wp.atomic_max(body_winner, world, db // 6, prio)

    @wp.kernel(enable_backward=False)
    def jp_commit_color_kernel(
        mf_contact_rows_end: wp.array[int],
        mf_constraint_count: wp.array[int],
        mf_row_type: wp.array2d[int],
        mf_dof_a: wp.array2d[int],
        mf_dof_b: wp.array2d[int],
        color_id: int,
        body_winner: wp.array2d[int],
        row_color: wp.array2d[int],
        colored_count: wp.array[int],
    ):
        """Phase 2: edge wins ``color_id`` iff its hashed priority won every dynamic endpoint."""
        world, cur = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        if cur >= m_end or row_color[world, cur] >= 0:
            return
        if mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_CONTACT:
            return
        prio = _jp_edge_priority(cur, color_id)
        da = mf_dof_a[world, cur]
        db = mf_dof_b[world, cur]
        ok = True
        if da >= 0 and body_winner[world, da // 6] != prio:
            ok = False
        if db >= 0 and body_winner[world, db // 6] != prio:
            ok = False
        if ok:
            row_color[world, cur] = color_id
            wp.atomic_add(colored_count, 0, 1)

    @wp.kernel(enable_backward=False)
    def pgs_mf_edge_colored_contact_pass_kernel(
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
        row_color: wp.array2d[int],
        target_color: int,
        omega: float,
        regularize: int,
        v_scratch: wp.array2d[float],
        mf_impulses: wp.array2d[float],
    ):
        """Conflict-free in-place omega=1.0 parallel Gauss-Seidel normal pass (ZERO atomicAdd)."""
        world, cur = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        if cur >= m_end or row_color[world, cur] != target_color:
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
        new_imp = wp.max(old_imp + omega * delta, 0.0)
        d_imp = new_imp - old_imp
        mf_impulses[world, cur] = new_imp

        # Safe non-atomic in-place velocity update (edge coloring guarantees disjoint dynamic bodies)
        if d_imp != 0.0:
            for k in range(6):
                if da >= 0:
                    v_scratch[world, da + k] = v_scratch[world, da + k] + mf_MiJt_a[world, cur, k] * d_imp
                if db >= 0:
                    v_scratch[world, db + k] = v_scratch[world, db + k] + mf_MiJt_b[world, cur, k] * d_imp

    @wp.kernel(enable_backward=False)
    def pgs_mf_edge_colored_friction_pass_kernel(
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
        row_color: wp.array2d[int],
        target_color: int,
        omega: float,
        active_friction: int,
        v_scratch: wp.array2d[float],
        mf_impulses: wp.array2d[float],
    ):
        """Conflict-free in-place omega=1.0 parallel Gauss-Seidel friction-pair pass (ZERO atomicAdd)."""
        world, cur = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        if cur >= m_end or mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_FRICTION:
            return
        parent = mf_row_parent[world, cur]
        if cur != parent + 1 or parent + 2 >= m_end:
            return
        if row_color[world, parent] != target_color:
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
            pair = friction_pair_candidate(d0, cross, d1, wp.vec2(r0, r1), wp.vec2(old_0, old_1), radius, omega)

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
                    v_scratch[world, da + k] = (
                        v_scratch[world, da + k]
                        + mf_MiJt_a[world, cur, k] * d0_imp
                        + mf_MiJt_a[world, sib, k] * d1_imp
                    )
                if db >= 0:
                    v_scratch[world, db + k] = (
                        v_scratch[world, db + k]
                        + mf_MiJt_b[world, cur, k] * d0_imp
                        + mf_MiJt_b[world, sib, k] * d1_imp
                    )

    @wp.func
    def _momentum_friction_head(
        m_end: int,
        mf_row_type: wp.array2d[int],
        mf_row_parent: wp.array2d[int],
        row_color: wp.array2d[int],
        world: int,
        row: int,
    ) -> int:
        """Head row (``parent + 1``) of the colored friction pair the friction pass sweeps with ``row`` (-1: none)."""
        if row < 0 or row >= m_end:
            return -1
        if mf_row_type[world, row] != PGS_CONSTRAINT_TYPE_FRICTION:
            return -1
        parent = mf_row_parent[world, row]
        head = parent + 1
        if parent < 0 or parent + 2 >= m_end:
            return -1
        if row != head and row != parent + 2:
            return -1
        if row_color[world, parent] < 0:
            return -1
        if mf_row_type[world, head] != PGS_CONSTRAINT_TYPE_FRICTION or mf_row_parent[world, head] != parent:
            return -1
        return head

    @wp.kernel(enable_backward=False)
    def momentum_init_kernel(
        mf_impulses: wp.array2d[float],
        mom_prev: wp.array2d[float],
        mom_ext: wp.array2d[float],
        mom_k: wp.array[int],
    ):
        """Momentum history at the start of a solve: no previous sweep, no extrapolation."""
        world, cur = wp.tid()
        mom_prev[world, cur] = mf_impulses[world, cur]
        mom_ext[world, cur] = 0.0
        if cur == 0:
            mom_k[world] = 0

    @wp.kernel(enable_backward=False)
    def momentum_dot_partial_kernel(
        mf_contact_rows_end: wp.array[int],
        mf_constraint_count: wp.array[int],
        mf_impulses: wp.array2d[float],
        mom_prev: wp.array2d[float],
        mom_ext: wp.array2d[float],
        chunk_rows: int,
        partial: wp.array2d[float],
    ):
        """Partial of (last sweep's correction) . (its extrapolation) over a fixed chunk of a world's rows."""
        world, chunk = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        start = chunk * chunk_rows
        end = wp.min(start + chunk_rows, m_end)
        acc = float(0.0)
        for row in range(start, end):
            e = mom_ext[world, row]
            acc += (mf_impulses[world, row] - mom_prev[world, row] - e) * e
        partial[world, chunk] = acc

    @wp.kernel(enable_backward=False)
    def momentum_restart_kernel(
        partial: wp.array2d[float],
        chunk_count: int,
        force_restart: int,
        mom_k: wp.array[int],
        mom_beta: wp.array[float],
    ):
        """Gradient restart and the momentum coefficient beta_k = (k - 1) / (k + 2) of a world's next sweep."""
        world = wp.tid()
        acc = float(0.0)
        for chunk in range(chunk_count):
            acc += partial[world, chunk]
        k = mom_k[world] + 1
        if acc < 0.0 or force_restart != 0:
            k = 0
        mom_k[world] = k
        beta = float(0.0)
        if k > 1:
            beta = float(k - 1) / float(k + 2)
        mom_beta[world] = beta

    @wp.kernel(enable_backward=False)
    def momentum_extrapolate_normal_kernel(
        mf_contact_rows_end: wp.array[int],
        mf_constraint_count: wp.array[int],
        mf_row_type: wp.array2d[int],
        mf_row_parent: wp.array2d[int],
        row_color: wp.array2d[int],
        mom_beta: wp.array[float],
        mf_impulses: wp.array2d[float],
        mom_prev: wp.array2d[float],
        mom_ext: wp.array2d[float],
    ):
        """Extrapolate colored normal rows, projected onto lam >= 0; rows outside the momentum keep their impulse."""
        world, cur = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        if cur >= m_end:
            return
        lam = mf_impulses[world, cur]
        if mf_row_type[world, cur] == PGS_CONSTRAINT_TYPE_CONTACT and row_color[world, cur] >= 0:
            y = wp.max(lam + mom_beta[world] * (lam - mom_prev[world, cur]), 0.0)
            mom_prev[world, cur] = lam
            mom_ext[world, cur] = y - lam
            mf_impulses[world, cur] = y
        elif _momentum_friction_head(m_end, mf_row_type, mf_row_parent, row_color, world, cur) < 0:
            mom_prev[world, cur] = lam
            mom_ext[world, cur] = 0.0

    @wp.kernel(enable_backward=False)
    def momentum_extrapolate_friction_kernel(
        mf_contact_rows_end: wp.array[int],
        mf_constraint_count: wp.array[int],
        mf_row_type: wp.array2d[int],
        mf_row_parent: wp.array2d[int],
        mf_row_mu: wp.array2d[float],
        row_color: wp.array2d[int],
        mom_beta: wp.array[float],
        mf_impulses: wp.array2d[float],
        mom_prev: wp.array2d[float],
        mom_ext: wp.array2d[float],
    ):
        """Extrapolate colored friction pairs, projected onto the cone of the extrapolated normal load."""
        world, cur = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        if _momentum_friction_head(m_end, mf_row_type, mf_row_parent, row_color, world, cur) != cur:
            return
        parent = mf_row_parent[world, cur]
        sib = parent + 2
        beta = mom_beta[world]
        lam0 = mf_impulses[world, cur]
        lam1 = mf_impulses[world, sib]
        y0 = lam0 + beta * (lam0 - mom_prev[world, cur])
        y1 = lam1 + beta * (lam1 - mom_prev[world, sib])
        radius = wp.max(mf_row_mu[world, cur] * patch_normal_load(mf_row_parent, mf_impulses, world, parent), 0.0)
        mag = wp.sqrt(y0 * y0 + y1 * y1)
        if mag > radius and mag > 1.0e-12:
            scale = radius / mag
            y0 = y0 * scale
            y1 = y1 * scale
        mom_prev[world, cur] = lam0
        mom_prev[world, sib] = lam1
        mom_ext[world, cur] = y0 - lam0
        mom_ext[world, sib] = y1 - lam1
        mf_impulses[world, cur] = y0
        mf_impulses[world, sib] = y1

    @wp.kernel(enable_backward=False)
    def momentum_apply_kernel(
        mf_contact_rows_end: wp.array[int],
        mf_constraint_count: wp.array[int],
        mf_row_type: wp.array2d[int],
        mf_row_parent: wp.array2d[int],
        row_color: wp.array2d[int],
        target_color: int,
        atomic: int,
        mf_dof_a: wp.array2d[int],
        mf_dof_b: wp.array2d[int],
        mf_MiJt_a: wp.array3d[float],
        mf_MiJt_b: wp.array3d[float],
        mom_ext: wp.array2d[float],
        v_scratch: wp.array2d[float],
    ):
        """Apply a contact's extrapolation (normal row and its friction pair) to the velocity through each row's
        response. Per color class (``atomic == 0``) the update is in place and conflict-free (deterministic);
        ``atomic != 0`` applies every class in one launch with atomic adds."""
        world, cur = wp.tid()
        m_end = wp.min(mf_contact_rows_end[world], mf_constraint_count[world])
        if cur >= m_end or mf_row_type[world, cur] != PGS_CONSTRAINT_TYPE_CONTACT:
            return
        color = row_color[world, cur]
        if color < 0:
            return
        if atomic == 0 and color != target_color:
            return
        head = int(-1)
        if _momentum_friction_head(m_end, mf_row_type, mf_row_parent, row_color, world, cur + 1) == cur + 1:
            if mf_row_parent[world, cur + 1] == cur:
                head = cur + 1
        e0 = mom_ext[world, cur]
        e1 = float(0.0)
        e2 = float(0.0)
        if head >= 0:
            e1 = mom_ext[world, head]
            e2 = mom_ext[world, head + 1]
        if e0 == 0.0 and e1 == 0.0 and e2 == 0.0:
            return
        da = mf_dof_a[world, cur]
        db = mf_dof_b[world, cur]
        for k in range(6):
            dva = mf_MiJt_a[world, cur, k] * e0
            dvb = mf_MiJt_b[world, cur, k] * e0
            if head >= 0:
                dva += mf_MiJt_a[world, head, k] * e1 + mf_MiJt_a[world, head + 1, k] * e2
                dvb += mf_MiJt_b[world, head, k] * e1 + mf_MiJt_b[world, head + 1, k] * e2
            if da >= 0:
                if atomic != 0:
                    wp.atomic_add(v_scratch, world, da + k, dva)
                else:
                    v_scratch[world, da + k] = v_scratch[world, da + k] + dva
            if db >= 0:
                if atomic != 0:
                    wp.atomic_add(v_scratch, world, db + k, dvb)
                else:
                    v_scratch[world, db + k] = v_scratch[world, db + k] + dvb

    _EC_PGS_KERNELS = {
        "init_colors": init_edge_colors_kernel,
        "jp_claim": jp_claim_body_winner_kernel,
        "jp_commit": jp_commit_color_kernel,
        "contact_pass": pgs_mf_edge_colored_contact_pass_kernel,
        "friction_pass": pgs_mf_edge_colored_friction_pass_kernel,
        "momentum_init": momentum_init_kernel,
        "momentum_dot_partial": momentum_dot_partial_kernel,
        "momentum_restart": momentum_restart_kernel,
        "momentum_extrapolate_normal": momentum_extrapolate_normal_kernel,
        "momentum_extrapolate_friction": momentum_extrapolate_friction_kernel,
        "momentum_apply": momentum_apply_kernel,
    }
    return _EC_PGS_KERNELS


class EdgeColoredParallelPGS:
    """Reusable GPU workspace for Jones-Plassmann Edge-Colored omega=1.0 Parallel GS.

    Colors up to ``max_colors`` independent sets of active contacts directly on GPU; each
    color executes conflict-free in-place ``omega=1.0`` Gauss-Seidel passes with ZERO
    ``atomicAdd``. Any residual high-degree overflow contacts (``row_color < 0``) can be
    swept by a degree-damped fallback pass so dense stacks never stall and sparse scenes
    retain O(1) cost.
    """

    def __init__(
        self,
        world_count: int,
        max_mf_rows: int,
        max_bodies: int,
        *,
        max_colors: int = 8,
        device: object = "cuda:0",
        momentum: bool = False,
        deterministic: bool = True,
    ) -> None:
        """Allocate the coloring workspace.

        Args:
            momentum: Opt in to projected Nesterov momentum with gradient restart on the colored rows
                (:meth:`momentum_begin` / :meth:`momentum_extrapolate`); allocates the per-world sweep history.
                ``False`` (default) keeps the plain sweep.
            deterministic: Apply the momentum's velocity change one color class at a time in place (reproducible
                run to run); ``False`` applies it in one launch with atomic adds.
        """
        import warp as wp

        self.world_count = int(world_count)
        self.max_mf_rows = int(max_mf_rows)
        self.max_bodies = max(1, int(max_bodies))
        self.max_colors = max(1, int(max_colors))
        self.device = device
        self.k = get_edge_colored_pgs_kernels()

        self.row_color = wp.full((self.world_count, self.max_mf_rows), -1, dtype=int, device=device)
        self.body_winner = wp.zeros((self.world_count, self.max_bodies), dtype=int, device=device)
        self.colored_count = wp.zeros(1, dtype=int, device=device)

        self.momentum = bool(momentum)
        self.deterministic = bool(deterministic)
        if self.momentum:
            shape = (self.world_count, self.max_mf_rows)
            self.mom_prev = wp.zeros(shape, dtype=float, device=device)
            self.mom_ext = wp.zeros(shape, dtype=float, device=device)
            self.mom_k = wp.zeros(self.world_count, dtype=int, device=device)
            self.mom_beta = wp.zeros(self.world_count, dtype=float, device=device)
            self.mom_chunks = max(1, -(-self.max_mf_rows // MOMENTUM_DOT_CHUNK_ROWS))
            self.mom_partial = wp.zeros((self.world_count, self.mom_chunks), dtype=float, device=device)

    def momentum_begin(self, mf_impulses: object) -> None:
        """Start a solve's momentum history from the current impulses (no-op without ``momentum``)."""
        if not self.momentum:
            return
        import warp as wp

        wp.launch(
            self.k["momentum_init"],
            dim=(self.world_count, self.max_mf_rows),
            inputs=[mf_impulses, self.mom_prev, self.mom_ext, self.mom_k],
            device=self.device,
        )

    def momentum_extrapolate(
        self,
        *,
        force_restart: bool,
        mf_contact_rows_end: object,
        mf_constraint_count: object,
        mf_row_type: object,
        mf_row_parent: object,
        mf_row_mu: object,
        mf_dof_a: object,
        mf_dof_b: object,
        mf_MiJt_a: object,
        mf_MiJt_b: object,
        v_scratch: object,
        mf_impulses: object,
    ) -> None:
        """Move the impulses (and ``v_scratch``) to the next sweep's projected Nesterov start point.

        Call before every sweep after the first of a solve (after :meth:`color_active_contacts` and
        :meth:`momentum_begin`). Per world: restart (``k = 0``) when the last sweep's correction opposed its
        extrapolation or ``force_restart`` (friction switching on), else ``k += 1``; colored normal rows move to
        ``max(lam + beta_k (lam - lam_prev), 0)`` and their friction pairs to the extrapolation clamped to the cone of
        the extrapolated normal load, ``beta_k = (k - 1) / (k + 2)``. Overflow rows (no color) keep their impulses.
        No-op without ``momentum``.
        """
        if not self.momentum:
            return
        import warp as wp

        rows = (self.world_count, self.max_mf_rows)
        wp.launch(
            self.k["momentum_dot_partial"],
            dim=(self.world_count, self.mom_chunks),
            inputs=[
                mf_contact_rows_end,
                mf_constraint_count,
                mf_impulses,
                self.mom_prev,
                self.mom_ext,
                MOMENTUM_DOT_CHUNK_ROWS,
                self.mom_partial,
            ],
            device=self.device,
        )
        wp.launch(
            self.k["momentum_restart"],
            dim=self.world_count,
            inputs=[self.mom_partial, self.mom_chunks, int(bool(force_restart)), self.mom_k, self.mom_beta],
            device=self.device,
        )
        wp.launch(
            self.k["momentum_extrapolate_normal"],
            dim=rows,
            inputs=[
                mf_contact_rows_end,
                mf_constraint_count,
                mf_row_type,
                mf_row_parent,
                self.row_color,
                self.mom_beta,
                mf_impulses,
                self.mom_prev,
                self.mom_ext,
            ],
            device=self.device,
        )
        wp.launch(
            self.k["momentum_extrapolate_friction"],
            dim=rows,
            inputs=[
                mf_contact_rows_end,
                mf_constraint_count,
                mf_row_type,
                mf_row_parent,
                mf_row_mu,
                self.row_color,
                self.mom_beta,
                mf_impulses,
                self.mom_prev,
                self.mom_ext,
            ],
            device=self.device,
        )
        passes = range(self.max_colors) if self.deterministic else (-1,)
        for color in passes:
            wp.launch(
                self.k["momentum_apply"],
                dim=rows,
                inputs=[
                    mf_contact_rows_end,
                    mf_constraint_count,
                    mf_row_type,
                    mf_row_parent,
                    self.row_color,
                    int(color),
                    int(not self.deterministic),
                    mf_dof_a,
                    mf_dof_b,
                    mf_MiJt_a,
                    mf_MiJt_b,
                    self.mom_ext,
                    v_scratch,
                ],
                device=self.device,
            )

    def color_active_contacts(
        self,
        mf_contact_rows_end: object,
        mf_constraint_count: object,
        mf_row_type: object,
        mf_dof_a: object,
        mf_dof_b: object,
    ) -> None:
        """Partition active contact edges into ``max_colors`` conflict-free color classes on GPU."""
        import warp as wp

        dim = (self.world_count, self.max_mf_rows)
        wp.launch(self.k["init_colors"], dim=dim, inputs=[self.row_color], device=self.device)
        self.colored_count.zero_()
        for c in range(self.max_colors):
            self.body_winner.zero_()
            wp.launch(
                self.k["jp_claim"],
                dim=dim,
                inputs=[
                    mf_contact_rows_end,
                    mf_constraint_count,
                    mf_row_type,
                    mf_dof_a,
                    mf_dof_b,
                    c,
                    self.row_color,
                    self.body_winner,
                ],
                device=self.device,
            )
            wp.launch(
                self.k["jp_commit"],
                dim=dim,
                inputs=[
                    mf_contact_rows_end,
                    mf_constraint_count,
                    mf_row_type,
                    mf_dof_a,
                    mf_dof_b,
                    c,
                    self.body_winner,
                    self.row_color,
                    self.colored_count,
                ],
                device=self.device,
            )

    def sweep_colored(
        self,
        *,
        mf_contact_rows_end: object,
        mf_constraint_count: object,
        mf_row_type: object,
        mf_row_parent: object,
        mf_row_mu: object,
        mf_dof_a: object,
        mf_dof_b: object,
        mf_eff_mass_inv: object,
        mf_rhs: object,
        mf_J_a: object,
        mf_J_b: object,
        mf_MiJt_a: object,
        mf_MiJt_b: object,
        mf_row_w: object,
        omega: float,
        regularize: int,
        active_friction: int,
        v_scratch: object,
        mf_impulses: object,
    ) -> None:
        """Execute one full conflict-free omega=1.0 Gauss-Seidel sweep across all color classes."""
        import warp as wp

        dim = (self.world_count, self.max_mf_rows)
        for c in range(self.max_colors):
            wp.launch(
                self.k["contact_pass"],
                dim=dim,
                inputs=[
                    mf_contact_rows_end,
                    mf_constraint_count,
                    mf_row_type,
                    mf_dof_a,
                    mf_dof_b,
                    mf_eff_mass_inv,
                    mf_rhs,
                    mf_J_a,
                    mf_J_b,
                    mf_MiJt_a,
                    mf_MiJt_b,
                    mf_row_w,
                    self.row_color,
                    c,
                    omega,
                    regularize,
                    v_scratch,
                    mf_impulses,
                ],
                device=self.device,
            )
            wp.launch(
                self.k["friction_pass"],
                dim=dim,
                inputs=[
                    mf_contact_rows_end,
                    mf_constraint_count,
                    mf_row_type,
                    mf_row_parent,
                    mf_row_mu,
                    mf_dof_a,
                    mf_dof_b,
                    mf_eff_mass_inv,
                    mf_rhs,
                    mf_J_a,
                    mf_J_b,
                    mf_MiJt_a,
                    mf_MiJt_b,
                    self.row_color,
                    c,
                    omega,
                    active_friction,
                    v_scratch,
                    mf_impulses,
                ],
                device=self.device,
            )
