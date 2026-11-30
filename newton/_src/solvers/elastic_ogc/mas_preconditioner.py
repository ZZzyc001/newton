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

    _MAS_KERNELS = {
        "add_fine_diag": _add_fine_diag_to_level_blocks_kernel,
        "factorize": _factorize_cluster_cholesky_kernel,
        "restrict": _restrict_fine_to_level_rhs_kernel,
        "solve": _solve_cluster_cholesky_kernel,
        "prolongate": _prolongate_level_to_fine_kernel,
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
        self.num_clusters: list[int] = []
        self.blocks_wp: list[wp.array] = []
        self.rhs_wp: list[wp.array] = []
        self.sol_wp: list[wp.array] = []

        for lv in levels_cpu:
            bdim = lv.cluster_size * 3
            nc = lv.num_clusters
            self.fine_to_cluster_wp.append(wp.array(lv.fine_to_cluster, dtype=int, device=device))
            self.fine_to_slot_wp.append(wp.array(lv.fine_to_slot, dtype=int, device=device))
            self.block_dims.append(bdim)
            self.num_clusters.append(nc)
            self.blocks_wp.append(wp.zeros(nc * bdim * bdim, dtype=float, device=device))
            self.rhs_wp.append(wp.zeros(nc * bdim, dtype=float, device=device))
            self.sol_wp.append(wp.zeros(nc * bdim, dtype=float, device=device))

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
