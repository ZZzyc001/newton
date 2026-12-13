# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Connectivity-based Multilevel Additive Schwarz (MAS) GPU preconditioner (Stiff-GIPC).

Builds a hierarchy of vertex clusters directly from element connectivity (tet meshes,
triangle cloth meshes, or arbitrary graphs) and assembles exact Galerkin intra-cluster
SPD blocks at every level without sparse R*A*P matrix products. Each cluster block is
factored in parallel via Cholesky on GPU; the coarsest level is a single global cluster
providing exact coarse-grid correction for low-frequency bending / cantilever modes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np


MAX_CLUSTER_SIZE = 8
MAX_BLOCK_DIM = MAX_CLUSTER_SIZE * 3  # 24x24 SPD blocks per cluster


@dataclass
class MASLevelCPU:
    """Topology metadata for one level of the MAS hierarchy (computed once at setup)."""

    num_nodes: int
    num_clusters: int
    cluster_size: int  # max nodes per cluster at this level (<= MAX_CLUSTER_SIZE)
    node_to_cluster: np.ndarray  # (num_nodes,) int32
    node_to_slot: np.ndarray  # (num_nodes,) int32 in [0, cluster_size)
    fine_to_node: np.ndarray  # (num_fine_verts,) int32 mapping level-0 vert -> node at this level
    fine_to_cluster: np.ndarray  # (num_fine_verts,) int32 mapping level-0 vert -> cluster at this level
    fine_to_slot: np.ndarray  # (num_fine_verts,) int32 mapping level-0 vert -> local slot in cluster
    node_to_parent: np.ndarray  # (num_nodes,) int32 == node_to_cluster (next level node id)


def build_mas_hierarchy_cpu(
    num_verts: int,
    edges: Sequence[tuple[int, int]] | np.ndarray,
    *,
    max_cluster_size: int = MAX_CLUSTER_SIZE,
    max_levels: int = 6,
) -> list[MASLevelCPU]:
    """Build multilevel connectivity clusters via BFS greedy aggregation.

    Guarantees that the coarsest level fits inside a single cluster (<= max_cluster_size)
    whenever ``max_levels`` is sufficient, providing exact global coarse-grid correction.
    """
    max_c = max(2, min(MAX_CLUSTER_SIZE, int(max_cluster_size)))
    adj: list[list[int]] = [[] for _ in range(num_verts)]
    for u, v in edges:
        ui, vi = int(u), int(v)
        if ui != vi and 0 <= ui < num_verts and 0 <= vi < num_verts:
            adj[ui].append(vi)
            adj[vi].append(ui)
    # Deduplicate adjacency lists for deterministic traversal
    adj = [sorted(set(nbrs)) for nbrs in adj]

    levels: list[MASLevelCPU] = []
    fine_to_node = np.arange(num_verts, dtype=np.int32)
    cur_n = num_verts
    cur_adj = adj

    for _lvl in range(max_levels):
        if cur_n <= max_c:
            # Coarsest level: single global cluster -> exact coarse-grid Cholesky!
            n2c = np.zeros(cur_n, dtype=np.int32)
            n2s = np.arange(cur_n, dtype=np.int32)
            c_size = cur_n
            num_clusters = 1
        else:
            n2c = np.full(cur_n, -1, dtype=np.int32)
            n2s = np.zeros(cur_n, dtype=np.int32)
            cid = 0
            for seed in range(cur_n):
                if n2c[seed] >= 0:
                    continue
                q: deque[int] = deque([seed])
                n2c[seed] = cid
                n2s[seed] = 0
                cnt = 1
                while q and cnt < max_c:
                    u = q.popleft()
                    for w in cur_adj[u]:
                        if n2c[w] < 0 and cnt < max_c:
                            n2c[w] = cid
                            n2s[w] = cnt
                            cnt += 1
                            q.append(w)
                cid += 1
            num_clusters = cid
            c_size = max_c

        f2c = n2c[fine_to_node].astype(np.int32)
        f2s = n2s[fine_to_node].astype(np.int32)
        levels.append(
            MASLevelCPU(
                num_nodes=cur_n,
                num_clusters=num_clusters,
                cluster_size=c_size,
                node_to_cluster=n2c,
                node_to_slot=n2s,
                fine_to_node=fine_to_node.copy(),
                fine_to_cluster=f2c,
                fine_to_slot=f2s,
                node_to_parent=n2c.copy(),
            )
        )
        if num_clusters == 1:
            break

        # Build coarse adjacency graph on supernodes [0, num_clusters)
        next_adj_sets: list[set[int]] = [set() for _ in range(num_clusters)]
        for u in range(cur_n):
            cu = int(n2c[u])
            for w in cur_adj[u]:
                cw = int(n2c[w])
                if cu != cw:
                    next_adj_sets[cu].add(cw)
                    next_adj_sets[cw].add(cu)
        cur_adj = [sorted(s) for s in next_adj_sets]
        fine_to_node = f2c
        cur_n = num_clusters

    return levels


def edges_from_tets(tets: np.ndarray) -> np.ndarray:
    """Extract unique undirected edges from a ``(N_tet, 4)`` int32 array."""
    t = np.asarray(tets, dtype=np.int32).reshape(-1, 4)
    pairs = np.concatenate(
        [t[:, [0, 1]], t[:, [0, 2]], t[:, [0, 3]], t[:, [1, 2]], t[:, [1, 3]], t[:, [2, 3]]],
        axis=0,
    )
    return pairs


def edges_from_tris(tris: np.ndarray) -> np.ndarray:
    """Extract unique undirected edges from a ``(N_tri, 3)`` int32 array."""
    t = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    return np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=0)


# ---------------------------------------------------------------------------
# Lazy Warp GPU kernels & MASPreconditionerGPU
# ---------------------------------------------------------------------------

_MAS_KERNELS = None


def _get_mas_kernels():
    global _MAS_KERNELS
    if _MAS_KERNELS is not None:
        return _MAS_KERNELS

    import warp as wp

    @wp.kernel
    def _add_fine_diag_to_level_blocks_kernel(
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        pinned: wp.array[int],
        diag_blk: wp.array[wp.mat33],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        """Accumulate fine-level nodal 3x3 blocks (inertia + OGC) into cluster block diagonal."""
        i = wp.tid()
        if pinned[i] != 0:
            return
        c = fine_to_cluster[i]
        s = fine_to_slot[i]
        D = diag_blk[i]
        base = c * (block_dim * block_dim)
        r0 = s * 3
        for a in range(3):
            for b in range(3):
                wp.atomic_add(level_blocks, base + (r0 + a) * block_dim + (r0 + b), D[a, b])

    @wp.kernel
    def _factorize_cluster_cholesky_kernel(
        num_clusters: int,
        block_dim: int,
        reg_eps: float,
        blocks: wp.array[float],
    ):
        """In-place Cholesky factorization L L^T = A for each cluster block (dim <= 24)."""
        c = wp.tid()
        if c >= num_clusters:
            return
        base = c * (block_dim * block_dim)
        # Ensure empty/pinned slots have 1.0 on diagonal so Cholesky is always nonsingular
        for i in range(block_dim):
            d_idx = base + i * block_dim + i
            if blocks[d_idx] <= 1.0e-12:
                blocks[d_idx] = 1.0
            else:
                blocks[d_idx] = blocks[d_idx] + reg_eps

        for i in range(block_dim):
            for j in range(i + 1):
                s = blocks[base + i * block_dim + j]
                for k in range(j):
                    s = s - blocks[base + i * block_dim + k] * blocks[base + j * block_dim + k]
                if i == j:
                    blocks[base + i * block_dim + j] = wp.sqrt(wp.max(s, 1.0e-12))
                else:
                    blocks[base + i * block_dim + j] = s / blocks[base + j * block_dim + j]

    @wp.kernel
    def _restrict_fine_to_level_rhs_kernel(
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        pinned: wp.array[int],
        r_fine: wp.array[wp.vec3],
        block_dim: int,
        rhs_level: wp.array[float],
    ):
        """Restrict fine residual r_fine to level cluster RHS: r_c = R_l * r_fine."""
        i = wp.tid()
        if pinned[i] != 0:
            return
        c = fine_to_cluster[i]
        s = fine_to_slot[i]
        rv = r_fine[i]
        base = c * block_dim + s * 3
        wp.atomic_add(rhs_level, base + 0, rv[0])
        wp.atomic_add(rhs_level, base + 1, rv[1])
        wp.atomic_add(rhs_level, base + 2, rv[2])

    @wp.kernel
    def _solve_cluster_cholesky_kernel(
        num_clusters: int,
        block_dim: int,
        L_blocks: wp.array[float],
        rhs: wp.array[float],
        sol: wp.array[float],
    ):
        """Forward & backward triangular solve L L^T x = b per cluster."""
        c = wp.tid()
        if c >= num_clusters:
            return
        b_base = c * (block_dim * block_dim)
        v_base = c * block_dim
        # Forward substitution L y = rhs
        for i in range(block_dim):
            s = rhs[v_base + i]
            for k in range(i):
                s = s - L_blocks[b_base + i * block_dim + k] * sol[v_base + k]
            sol[v_base + i] = s / L_blocks[b_base + i * block_dim + i]
        # Backward substitution L^T x = y
        for i_rev in range(block_dim):
            i = block_dim - 1 - i_rev
            s = sol[v_base + i]
            for k in range(i + 1, block_dim):
                s = s - L_blocks[b_base + k * block_dim + i] * sol[v_base + k]
            sol[v_base + i] = s / L_blocks[b_base + i * block_dim + i]

    @wp.kernel
    def _prolongate_level_to_fine_kernel(
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        pinned: wp.array[int],
        block_dim: int,
        sol_level: wp.array[float],
        z_fine: wp.array[wp.vec3],
    ):
        """Additive prolongation z_fine += P_l * sol_level."""
        i = wp.tid()
        if pinned[i] != 0:
            return
        c = fine_to_cluster[i]
        s = fine_to_slot[i]
        base = c * block_dim + s * 3
        z_fine[i] = z_fine[i] + wp.vec3(sol_level[base + 0], sol_level[base + 1], sol_level[base + 2])

    @wp.kernel
    def _gather_bsr_to_level_blocks_kernel(
        bsr_blocks: wp.array[wp.mat33],
        map_ptr: wp.array[int],
        map_idx: wp.array[int],
        cluster_size: int,
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        """Gather intra-cluster 3x3 blocks from the static BSR matrix (zero float atomics)."""
        c, sa, sb = wp.tid()
        slot = (c * cluster_size + sa) * cluster_size + sb
        p0 = map_ptr[slot]
        p1 = map_ptr[slot + 1]
        acc = wp.mat33(0.0)
        for k in range(p0, p1):
            acc = acc + bsr_blocks[map_idx[k]]
        base = c * (block_dim * block_dim)
        r0 = sa * 3
        c0 = sb * 3
        for r in range(3):
            for col in range(3):
                level_blocks[base + (r0 + r) * block_dim + (c0 + col)] = acc[r, col]

    vec24f = wp.types.vector(length=MAX_BLOCK_DIM, dtype=float)

    @wp.kernel
    def _restrict_and_solve_batch_kernel(
        num_clusters: int,
        block_dim: int,
        sol_off: int,
        is_fine: int,
        write_sum: int,
        child_ptr: wp.array[int],
        child_id: wp.array[int],
        child_slot: wp.array[int],
        pinned: wp.array[int],
        L_blocks: wp.array[float],
        R_in: wp.array2d[wp.vec3],
        col_active: wp.array[int],
        R_out_sum: wp.array2d[wp.vec3],
        sol_all_batch: wp.array2d[float],
    ):
        """Hierarchical O(1)-degree zero-atomic tree restrict + register-local triangular Cholesky solve."""
        col, c = wp.tid()
        if col_active[col] == 0 or c >= num_clusters:
            return
        xv = vec24f(0.0)
        tot = wp.vec3(0.0)
        p0 = child_ptr[c]
        p1 = child_ptr[c + 1]
        for k in range(p0, p1):
            cid = child_id[k]
            if is_fine == 0 or pinned[cid] == 0:
                s = child_slot[k] * 3
                rv = R_in[col, cid]
                xv[s + 0] = xv[s + 0] + rv[0]
                xv[s + 1] = xv[s + 1] + rv[1]
                xv[s + 2] = xv[s + 2] + rv[2]
                tot = tot + rv
        if write_sum != 0:
            R_out_sum[col, c] = tot
        b_base = c * (block_dim * block_dim)
        for i in range(block_dim):
            s_val = xv[i]
            for k in range(i):
                s_val = s_val - L_blocks[b_base + i * block_dim + k] * xv[k]
            xv[i] = s_val / L_blocks[b_base + i * block_dim + i]
        for i_rev in range(block_dim):
            i = block_dim - 1 - i_rev
            s_val = xv[i]
            for k in range(i + 1, block_dim):
                s_val = s_val - L_blocks[b_base + k * block_dim + i] * xv[k]
            xv[i] = s_val / L_blocks[b_base + i * block_dim + i]
        v_base = sol_off + c * block_dim
        for i in range(block_dim):
            sol_all_batch[col, v_base + i] = xv[i]

    @wp.kernel
    def _prolongate_all_levels_batch_kernel(
        num_levels: int,
        all_f2c: wp.array2d[int],
        all_f2s: wp.array2d[int],
        level_sol_off: wp.array[int],
        level_bdim: wp.array[int],
        pinned: wp.array[int],
        sol_all_batch: wp.array2d[float],
        col_active: wp.array[int],
        Z_batch: wp.array2d[wp.vec3],
    ):
        """Fused multi-level additive prolongation for ``m`` RHS columns (overwrites ``Z_batch``; zero atomics)."""
        col, i = wp.tid()
        if col_active[col] == 0:
            return
        if pinned[i] != 0:
            Z_batch[col, i] = wp.vec3(0.0)
            return
        acc = wp.vec3(0.0)
        for lv in range(num_levels):
            c = all_f2c[lv, i]
            s = all_f2s[lv, i]
            base = level_sol_off[lv] + c * level_bdim[lv] + s * 3
            acc = acc + wp.vec3(
                sol_all_batch[col, base + 0],
                sol_all_batch[col, base + 1],
                sol_all_batch[col, base + 2],
            )
        Z_batch[col, i] = acc

    _MAS_KERNELS = {
        "add_fine_diag": _add_fine_diag_to_level_blocks_kernel,
        "factorize": _factorize_cluster_cholesky_kernel,
        "restrict": _restrict_fine_to_level_rhs_kernel,
        "solve": _solve_cluster_cholesky_kernel,
        "prolongate": _prolongate_level_to_fine_kernel,
        "gather_bsr": _gather_bsr_to_level_blocks_kernel,
        "restrict_solve_batch": _restrict_and_solve_batch_kernel,
        "prolongate_all_batch": _prolongate_all_levels_batch_kernel,
    }
    return _MAS_KERNELS


class MASPreconditionerGPU:
    """GPU Multilevel Additive Schwarz preconditioner backed by Warp arrays."""

    def __init__(
        self,
        levels_cpu: list[MASLevelCPU],
        device: str | object = "cuda:0",
    ) -> None:
        import warp as wp

        self.device = device
        self.kernels = _get_mas_kernels()
        self.num_levels = len(levels_cpu)
        self.levels_cpu = levels_cpu
        self.num_verts = len(levels_cpu[0].fine_to_cluster) if levels_cpu else 0

        self.fine_to_cluster_wp: list[wp.array] = []
        self.fine_to_slot_wp: list[wp.array] = []
        self.block_dims: list[int] = []
        self.cluster_sizes: list[int] = []
        self.num_clusters: list[int] = []
        self.blocks_wp: list[wp.array] = []
        self.rhs_wp: list[wp.array] = []
        self.sol_wp: list[wp.array] = []
        self.cluster_v_ptr_wp: list[wp.array] = []
        self.cluster_v_id_wp: list[wp.array] = []
        self.cluster_v_slot_wp: list[wp.array] = []
        self._level_sol_offsets: list[int] = []
        self._bsr_map_ptr_wp: list[wp.array] | None = None
        self._bsr_map_idx_wp: list[wp.array] | None = None
        self._sol_all_batch_wp = None
        self._sum_buf_a_wp = None
        self._sum_buf_b_wp = None
        self._batch_m: int = 0

        sol_off = 0
        all_f2c_list = []
        all_f2s_list = []
        for lv in levels_cpu:
            cs = int(lv.cluster_size)
            bdim = cs * 3
            nc = int(lv.num_clusters)
            self.fine_to_cluster_wp.append(wp.array(lv.fine_to_cluster, dtype=int, device=device))
            self.fine_to_slot_wp.append(wp.array(lv.fine_to_slot, dtype=int, device=device))
            self.block_dims.append(bdim)
            self.cluster_sizes.append(cs)
            self.num_clusters.append(nc)
            self.blocks_wp.append(wp.zeros(nc * bdim * bdim, dtype=float, device=device))
            self.rhs_wp.append(wp.zeros(nc * bdim, dtype=float, device=device))
            self.sol_wp.append(wp.zeros(nc * bdim, dtype=float, device=device))
            self._level_sol_offsets.append(sol_off)
            sol_off += nc * bdim
            all_f2c_list.append(np.asarray(lv.fine_to_cluster, dtype=np.int32))
            all_f2s_list.append(np.asarray(lv.fine_to_slot, dtype=np.int32))
            # Static cluster -> immediate child nodes CSR (degree <= MAX_CLUSTER_SIZE = 8 at every level)
            n2c = np.asarray(lv.node_to_cluster, dtype=np.int32)
            n2s = np.asarray(lv.node_to_slot, dtype=np.int32)
            order = np.argsort(n2c, kind="stable").astype(np.int32)
            counts = np.bincount(n2c, minlength=nc).astype(np.int32)
            ptr = np.zeros(nc + 1, dtype=np.int32)
            np.cumsum(counts, out=ptr[1:])
            slots = n2s[order]
            if len(order) == 0:
                order = np.zeros(1, dtype=np.int32)
                slots = np.zeros(1, dtype=np.int32)
            self.cluster_v_ptr_wp.append(wp.array(ptr, dtype=int, device=device))
            self.cluster_v_id_wp.append(wp.array(order, dtype=int, device=device))
            self.cluster_v_slot_wp.append(wp.array(slots, dtype=int, device=device))

        self._total_sol_len = max(1, sol_off)
        self._max_num_clusters = max(1, max(self.num_clusters) if self.num_clusters else 1)
        if self.num_levels > 0 and self.num_verts > 0:
            self._all_f2c_wp = wp.array(np.stack(all_f2c_list, axis=0), dtype=int, device=device)
            self._all_f2s_wp = wp.array(np.stack(all_f2s_list, axis=0), dtype=int, device=device)
            self._level_sol_off_wp = wp.array(np.asarray(self._level_sol_offsets, dtype=np.int32), dtype=int, device=device)
            self._level_bdim_wp = wp.array(np.asarray(self.block_dims, dtype=np.int32), dtype=int, device=device)
        else:
            self._all_f2c_wp = None
            self._all_f2s_wp = None
            self._level_sol_off_wp = None
            self._level_bdim_wp = None

    def bind_bsr(self, row_ptr_np: np.ndarray, col_idx_np: np.ndarray) -> None:
        """Precompute static BSR -> MAS intra-cluster gather maps for zero-atomic MAS assembly."""
        import warp as wp

        rp = np.asarray(row_ptr_np, dtype=np.int32)
        ci = np.asarray(col_idx_np, dtype=np.int32)
        nv = len(rp) - 1
        nnz = len(ci)
        rows = np.repeat(np.arange(nv, dtype=np.int32), np.diff(rp))
        self._bsr_map_ptr_wp = []
        self._bsr_map_idx_wp = []
        for lv in self.levels_cpu:
            nc = int(lv.num_clusters)
            cs = int(lv.cluster_size)
            f2c = np.asarray(lv.fine_to_cluster, dtype=np.int32)
            f2s = np.asarray(lv.fine_to_slot, dtype=np.int32)
            if nnz > 0:
                cu = f2c[rows]
                cw = f2c[ci]
                mask = cu == cw
                p_in = np.nonzero(mask)[0].astype(np.int32)
                slot = (cu[mask] * cs + f2s[rows[mask]]) * cs + f2s[ci[mask]]
                order = np.argsort(slot, kind="stable")
                p_sorted = p_in[order]
                counts = np.bincount(slot[order], minlength=nc * cs * cs).astype(np.int32)
            else:
                p_sorted = np.zeros(0, dtype=np.int32)
                counts = np.zeros(nc * cs * cs, dtype=np.int32)
            ptr = np.zeros(nc * cs * cs + 1, dtype=np.int32)
            np.cumsum(counts, out=ptr[1:])
            if len(p_sorted) == 0:
                p_sorted = np.zeros(1, dtype=np.int32)
            self._bsr_map_ptr_wp.append(wp.array(ptr, dtype=int, device=self.device))
            self._bsr_map_idx_wp.append(wp.array(p_sorted, dtype=int, device=self.device))

    def ensure_batch(self, m: int) -> None:
        """Pre-allocate batched level solution & tree-sum buffers for ``m`` RHS columns (outside capture)."""
        import warp as wp

        m_i = max(1, int(m))
        if self._sol_all_batch_wp is not None and self._batch_m >= m_i:
            return
        self._sol_all_batch_wp = wp.zeros((m_i, self._total_sol_len), dtype=float, device=self.device)
        self._sum_buf_a_wp = wp.zeros((m_i, self._max_num_clusters), dtype=wp.vec3, device=self.device)
        self._sum_buf_b_wp = wp.zeros((m_i, self._max_num_clusters), dtype=wp.vec3, device=self.device)
        self._batch_m = m_i

    def assemble_from_bsr(self, bsr_blocks: object) -> None:
        """Assemble all MAS cluster blocks directly from the BSR matrix ``A_blk`` (zero float atomics)."""
        import warp as wp

        assert self._bsr_map_ptr_wp is not None and self._bsr_map_idx_wp is not None
        for lv_i in range(self.num_levels):
            cs = self.cluster_sizes[lv_i]
            wp.launch(
                self.kernels["gather_bsr"],
                dim=(self.num_clusters[lv_i], cs, cs),
                inputs=[
                    bsr_blocks,
                    self._bsr_map_ptr_wp[lv_i],
                    self._bsr_map_idx_wp[lv_i],
                    cs,
                    self.block_dims[lv_i],
                    self.blocks_wp[lv_i],
                ],
                device=self.device,
            )

    def factorize(self, reg_eps: float = 1.0e-7) -> None:
        """In-place Cholesky factorization of all assembled cluster blocks at every level."""
        import warp as wp

        for lv_i in range(self.num_levels):
            wp.launch(
                self.kernels["factorize"],
                dim=self.num_clusters[lv_i],
                inputs=[
                    self.num_clusters[lv_i],
                    self.block_dims[lv_i],
                    float(reg_eps),
                    self.blocks_wp[lv_i],
                ],
                device=self.device,
            )

    def apply_batch(self, pinned: object, R_batch: object, Z_batch: object, col_active: object, m: int) -> None:
        """Compute ``Z_batch[col] = M_MAS^{-1} R_batch[col]`` for ``m`` RHS columns (tree-fused, zero float atomics)."""
        import warp as wp

        m_i = int(m)
        if self._sol_all_batch_wp is None or self._batch_m < m_i:
            self.ensure_batch(m_i)
        r_cur = R_batch
        for lv_i in range(self.num_levels):
            has_next = 1 if (lv_i + 1 < self.num_levels) else 0
            r_next = self._sum_buf_a_wp if (lv_i % 2 == 0) else self._sum_buf_b_wp
            wp.launch(
                self.kernels["restrict_solve_batch"],
                dim=(m_i, self.num_clusters[lv_i]),
                inputs=[
                    self.num_clusters[lv_i],
                    self.block_dims[lv_i],
                    self._level_sol_offsets[lv_i],
                    1 if lv_i == 0 else 0,
                    has_next,
                    self.cluster_v_ptr_wp[lv_i],
                    self.cluster_v_id_wp[lv_i],
                    self.cluster_v_slot_wp[lv_i],
                    pinned,
                    self.blocks_wp[lv_i],
                    r_cur,
                    col_active,
                    r_next,
                    self._sol_all_batch_wp,
                ],
                device=self.device,
            )
            r_cur = r_next
        if self.num_levels > 0 and self.num_verts > 0:
            wp.launch(
                self.kernels["prolongate_all_batch"],
                dim=(m_i, self.num_verts),
                inputs=[
                    self.num_levels,
                    self._all_f2c_wp,
                    self._all_f2s_wp,
                    self._level_sol_off_wp,
                    self._level_bdim_wp,
                    pinned,
                    self._sol_all_batch_wp,
                    col_active,
                    Z_batch,
                ],
                device=self.device,
            )

    def zero_blocks(self) -> None:
        for blk in self.blocks_wp:
            blk.zero_()

    def add_nodal_diagonals_and_factorize(
        self,
        pinned: object,
        nodal_diag_blk: object,
        reg_eps: float = 1.0e-7,
    ) -> None:
        """Add fine-level nodal 3x3 diagonals (inertia + OGC) to all levels and factorize."""
        import warp as wp

        for lv_i in range(self.num_levels):
            wp.launch(
                self.kernels["add_fine_diag"],
                dim=self.num_verts,
                inputs=[
                    self.fine_to_cluster_wp[lv_i],
                    self.fine_to_slot_wp[lv_i],
                    pinned,
                    nodal_diag_blk,
                    self.block_dims[lv_i],
                    self.blocks_wp[lv_i],
                ],
                device=self.device,
            )
            wp.launch(
                self.kernels["factorize"],
                dim=self.num_clusters[lv_i],
                inputs=[
                    self.num_clusters[lv_i],
                    self.block_dims[lv_i],
                    float(reg_eps),
                    self.blocks_wp[lv_i],
                ],
                device=self.device,
            )

    def apply(self, pinned: object, r_fine: object, z_fine: object) -> None:
        """Compute ``z_fine = M_MAS^{-1} r_fine`` via additive Schwarz across all levels."""
        import warp as wp

        z_fine.zero_()
        for lv_i in range(self.num_levels):
            self.rhs_wp[lv_i].zero_()
            wp.launch(
                self.kernels["restrict"],
                dim=self.num_verts,
                inputs=[
                    self.fine_to_cluster_wp[lv_i],
                    self.fine_to_slot_wp[lv_i],
                    pinned,
                    r_fine,
                    self.block_dims[lv_i],
                    self.rhs_wp[lv_i],
                ],
                device=self.device,
            )
            wp.launch(
                self.kernels["solve"],
                dim=self.num_clusters[lv_i],
                inputs=[
                    self.num_clusters[lv_i],
                    self.block_dims[lv_i],
                    self.blocks_wp[lv_i],
                    self.rhs_wp[lv_i],
                    self.sol_wp[lv_i],
                ],
                device=self.device,
            )
            wp.launch(
                self.kernels["prolongate"],
                dim=self.num_verts,
                inputs=[
                    self.fine_to_cluster_wp[lv_i],
                    self.fine_to_slot_wp[lv_i],
                    pinned,
                    self.block_dims[lv_i],
                    self.sol_wp[lv_i],
                    z_fine,
                ],
                device=self.device,
            )
