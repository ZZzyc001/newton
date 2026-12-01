# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Principal-axis aligned 3D Morton (BVH-aligned) geometric clustering for ElasticOGC / SA-AMG.

Replaces unweighted topological BFS clustering with geometry-aligned spatial partitioning so
slender beams, thin shells, and anisotropic meshes form compact, well-conditioned clusters
invariant to world orientation.
"""

from __future__ import annotations

import numpy as np

from .mas_preconditioner import MASLevelCPU

__all__ = [
    "morton3d_codes_cpu",
    "build_geometric_morton_hierarchy_cpu",
]


def _expand_bits_10(v: np.ndarray) -> np.ndarray:
    """Interleave lowest 10 bits of each integer with 2 zero bits between each bit."""
    x = np.asarray(v, dtype=np.uint32) & np.uint32(0x3FF)
    x = (x | (x << np.uint32(16))) & np.uint32(0x030000FF)
    x = (x | (x << np.uint32(8))) & np.uint32(0x0300F00F)
    x = (x | (x << np.uint32(4))) & np.uint32(0x030C30C3)
    x = (x | (x << np.uint32(2))) & np.uint32(0x09249249)
    return x


def morton3d_codes_cpu(points: np.ndarray, *, pca_align: bool = True) -> np.ndarray:
    """Compute rotation-invariant 30-bit 3D Morton Z-order codes for point cloud ``(N, 3)``."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(0, dtype=np.uint32)
    centered = pts - pts.mean(axis=0, keepdims=True)
    if pca_align and len(pts) >= 3:
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Order principal axes descending so dominant elongation aligns with axis 0
        order = np.argsort(eigvals)[::-1]
        centered = centered @ eigvecs[:, order]

    lo = centered.min(axis=0)
    hi = centered.max(axis=0)
    # Isotropic scaling preserves physical aspect ratio so slender beams & thin shells
    # partition into compact physical cross-sections rather than stretched Z-curve jumps
    max_span = max(float(np.max(hi - lo)), 1.0e-12)
    u = np.clip((centered - lo) / max_span, 0.0, 1.0)
    q = np.minimum((u * 1023.0).astype(np.uint32), np.uint32(1023))
    return (_expand_bits_10(q[:, 0]) << np.uint32(2)) | (_expand_bits_10(q[:, 1]) << np.uint32(1)) | _expand_bits_10(q[:, 2])


def build_geometric_morton_hierarchy_cpu(
    verts0: np.ndarray,
    *,
    max_cluster_size: int = 8,
    max_levels: int = 6,
    pca_align: bool = True,
) -> list[MASLevelCPU]:
    """Build a BVH-aligned multilevel cluster hierarchy via PCA + 3D Morton sorting.

    Produces the exact ``list[MASLevelCPU]`` representation consumed by ``MASPreconditionerGPU``
    and ``GPUCoarseSpace`` while guaranteeing geometrically compact clusters along principal axes.
    """
    pts = np.asarray(verts0, dtype=np.float64)
    n_verts = len(pts)
    if n_verts == 0:
        return []

    levels: list[MASLevelCPU] = []
    cur_pts = pts.copy()
    fine_to_cur = np.arange(n_verts, dtype=np.int32)
    k = max(2, int(max_cluster_size))

    for _lv in range(max_levels):
        n_cur = len(cur_pts)
        codes = morton3d_codes_cpu(cur_pts, pca_align=pca_align)
        # Lexicographic tie-break on original index for strict determinism
        order = np.lexsort((np.arange(n_cur, dtype=np.int32), codes))

        num_clusters = (n_cur + k - 1) // k
        cur_to_cluster = np.empty(n_cur, dtype=np.int32)
        cur_to_slot = np.empty(n_cur, dtype=np.int32)
        cluster_sizes = np.zeros(num_clusters, dtype=np.int32)
        next_pts = np.zeros((num_clusters, 3), dtype=np.float64)

        for rank, node in enumerate(order):
            c = rank // k
            slot = rank - c * k
            cur_to_cluster[node] = c
            cur_to_slot[node] = slot
            cluster_sizes[c] += 1
            next_pts[c] += cur_pts[node]

        next_pts /= np.maximum(cluster_sizes[:, None], 1)

        # Map original fine vertices to this level's node, cluster & slot
        fine_to_node = fine_to_cur.copy()
        fine_to_cluster = cur_to_cluster[fine_to_cur]
        fine_to_slot = cur_to_slot[fine_to_cur]
        levels.append(
            MASLevelCPU(
                num_nodes=int(n_cur),
                num_clusters=int(num_clusters),
                cluster_size=int(min(k, int(cluster_sizes.max()))),
                node_to_cluster=cur_to_cluster.astype(np.int32),
                node_to_slot=cur_to_slot.astype(np.int32),
                fine_to_node=fine_to_node.astype(np.int32),
                fine_to_cluster=fine_to_cluster.astype(np.int32),
                fine_to_slot=fine_to_slot.astype(np.int32),
                node_to_parent=cur_to_cluster.astype(np.int32),
            )
        )
        fine_to_cur = fine_to_cluster
        cur_pts = next_pts
        if num_clusters <= 1:
            break

    return levels
