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
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "deterministic_contact_order_cpu",
    "edge_color_contacts_cpu",
    "verify_edge_coloring_cpu",
    "get_edge_colored_pgs_kernels",
]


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


_EC_PGS_KERNELS = None


def get_edge_colored_pgs_kernels():
    """Return Warp GPU kernels for Jones-Plassmann parallel edge coloring and omega=1.0 GS."""
    global _EC_PGS_KERNELS
    if _EC_PGS_KERNELS is not None:
        return _EC_PGS_KERNELS

    import warp as wp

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

    _EC_PGS_KERNELS = {
        "init_colors": init_edge_colors_kernel,
        "jp_claim": jp_claim_body_winner_kernel,
        "jp_commit": jp_commit_color_kernel,
        "contact_pass": pgs_mf_edge_colored_contact_pass_kernel,
        "friction_pass": pgs_mf_edge_colored_friction_pass_kernel,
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
    ) -> None:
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
