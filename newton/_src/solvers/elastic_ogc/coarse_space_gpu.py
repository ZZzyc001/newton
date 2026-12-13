# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""100% GPU-resident coarse space (RBM / Smoothed-Aggregation AMG) for SolverElasticOGC.

Eliminates all CPU-GPU host synchronizations during Galerkin coarse matrix assembly
(``A_c = P^T A P``), Cholesky factorization, and PCG coarse-grid correction, enabling
full CUDA Graph capture of MAS + Coarse-Grid PCG.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

__all__ = [
    "GPUCoarseSpace",
    "build_rbm_basis_cpu",
]


def build_rbm_basis_cpu(
    verts0: np.ndarray,
    fine_to_cluster: np.ndarray,
    num_clusters: int,
    pinned: np.ndarray,
) -> np.ndarray | None:
    """Build orthonormalized 6-DOF rigid-body-mode basis ``P`` of shape ``(k_cols, N, 3)``."""
    v0 = np.asarray(verts0, dtype=np.float64)
    f2c = np.asarray(fine_to_cluster, dtype=np.int32)
    pin = np.asarray(pinned, dtype=np.int32)
    n_verts = len(v0)
    nc = int(num_clusters)
    n_rbm = nc * 6
    P = np.zeros((n_rbm, n_verts, 3), dtype=np.float64)

    for c in range(nc):
        idx = np.where((f2c == c) & (pin == 0))[0]
        if len(idx) == 0:
            continue
        com = v0[idx].mean(axis=0)
        rel = v0[idx] - com
        col0 = c * 6
        # 3 translation modes
        P[col0 + 0, idx, 0] = 1.0
        P[col0 + 1, idx, 1] = 1.0
        P[col0 + 2, idx, 2] = 1.0
        # 3 rotation modes: e_k x (x - com)
        P[col0 + 3, idx, 1] = -rel[:, 2]
        P[col0 + 3, idx, 2] = rel[:, 1]
        P[col0 + 4, idx, 0] = rel[:, 2]
        P[col0 + 4, idx, 2] = -rel[:, 0]
        P[col0 + 5, idx, 0] = -rel[:, 1]
        P[col0 + 5, idx, 1] = rel[:, 0]

    norms = np.linalg.norm(P.reshape(n_rbm, -1), axis=1)
    keep = norms > 1.0e-8
    if not np.any(keep):
        return None
    P_kept = P[keep] / norms[keep, None, None]
    return P_kept.astype(np.float32)


_COARSE_KERNELS = None
_TILE_CHOL_CACHE: dict[int, tuple[Any, Any, Any]] = {}
COARSE_REDUCE_BLOCK = 64
COARSE_PAD_BLOCK = 64


def _get_tile_chol_kernels(k_pad: int):
    """Lazily compile in-place shared-memory tiled Cholesky kernels for bucket size ``k_pad``."""
    cached = _TILE_CHOL_CACHE.get(k_pad)
    if cached is not None:
        return cached
    import warp as wp

    TK = wp.constant(int(k_pad))

    @wp.kernel(enable_backward=False)
    def chol_factor_tile_kernel(
        A_pad: wp.array2d[float],
        L_pad: wp.array2d[float],
    ):
        tA = wp.tile_load(A_pad, shape=(TK, TK))
        wp.tile_cholesky_inplace(tA)
        wp.tile_store(L_pad, tA)

    @wp.kernel(enable_backward=False)
    def chol_solve_tile_m1_kernel(
        L_pad: wp.array2d[float],
        B_pad: wp.array2d[float],
        X_pad: wp.array2d[float],
    ):
        tL = wp.tile_load(L_pad, shape=(TK, TK))
        tB = wp.tile_load(B_pad, shape=(TK, 1))
        wp.tile_cholesky_solve_inplace(tL, tB)
        wp.tile_store(X_pad, tB)

    @wp.kernel(enable_backward=False)
    def chol_solve_tile_m8_kernel(
        L_pad: wp.array2d[float],
        B_pad: wp.array2d[float],
        X_pad: wp.array2d[float],
    ):
        tL = wp.tile_load(L_pad, shape=(TK, TK))
        tB = wp.tile_load(B_pad, shape=(TK, 8))
        wp.tile_cholesky_solve_inplace(tL, tB)
        wp.tile_store(X_pad, tB)

    res = (chol_factor_tile_kernel, chol_solve_tile_m1_kernel, chol_solve_tile_m8_kernel)
    _TILE_CHOL_CACHE[k_pad] = res
    return res


def _get_coarse_kernels():
    global _COARSE_KERNELS
    if _COARSE_KERNELS is not None:
        return _COARSE_KERNELS

    import warp as wp

    @wp.kernel(enable_backward=False)
    def extract_basis_col_kernel(
        P: wp.array2d[wp.vec3],
        col_idx: int,
        out_vec: wp.array[wp.vec3],
    ):
        v = wp.tid()
        out_vec[v] = P[col_idx, v]

    @wp.kernel(enable_backward=False)
    def accumulate_galerkin_col_kernel(
        P: wp.array2d[wp.vec3],
        ap_col: wp.array[wp.vec3],
        col_j: int,
        A_c: wp.array2d[float],
    ):
        """Accumulate A_c[i, col_j] = sum_v dot(P[i, v], ap_col[v]) on GPU."""
        i, v = wp.tid()
        val = wp.dot(P[i, v], ap_col[v])
        if val != 0.0:
            wp.atomic_add(A_c, i, col_j, val)

    @wp.kernel(enable_backward=False)
    def cholesky_factor_coarse_kernel(
        k_cols: int,
        reg_rel: float,
        A_c: wp.array2d[float],
        L_c: wp.array2d[float],
    ):
        """Symmetrize, regularize, and Cholesky-factorize small SPD coarse matrix on GPU."""
        tid = wp.tid()
        if tid != 0:
            return
        max_diag = float(1.0)
        for i in range(k_cols):
            d = A_c[i, i]
            if d > max_diag:
                max_diag = d
        reg = reg_rel * max_diag

        for i in range(k_cols):
            for j in range(k_cols):
                L_c[i, j] = 0.0

        for i in range(k_cols):
            for j in range(i + 1):
                s = 0.5 * (A_c[i, j] + A_c[j, i])
                if i == j:
                    s += reg
                for m in range(j):
                    s -= L_c[i, m] * L_c[j, m]
                if i == j:
                    L_c[i, i] = wp.sqrt(wp.max(s, 1.0e-12 * max_diag))
                else:
                    L_c[i, j] = s / L_c[j, j]

    @wp.kernel(enable_backward=False)
    def restrict_coarse_kernel(
        P: wp.array2d[wp.vec3],
        r: wp.array[wp.vec3],
        rhs_c: wp.array[float],
    ):
        j, v = wp.tid()
        val = wp.dot(P[j, v], r[v])
        if val != 0.0:
            wp.atomic_add(rhs_c, j, val)

    @wp.kernel(enable_backward=False)
    def cholesky_solve_coarse_kernel(
        k_cols: int,
        L_c: wp.array2d[float],
        rhs_c: wp.array[float],
        y_c: wp.array[float],
        u_c: wp.array[float],
    ):
        """Solve L_c * y_c = rhs_c and L_c^T * u_c = y_c on GPU (zero host sync)."""
        tid = wp.tid()
        if tid != 0:
            return
        # Forward substitution
        for i in range(k_cols):
            s = rhs_c[i]
            for j in range(i):
                s -= L_c[i, j] * y_c[j]
            diag = L_c[i, i]
            y_c[i] = (s / diag) if diag > 1.0e-18 else 0.0
        # Backward substitution
        for rev in range(k_cols):
            i = k_cols - 1 - rev
            s = y_c[i]
            for j in range(i + 1, k_cols):
                s -= L_c[j, i] * u_c[j]
            diag = L_c[i, i]
            u_c[i] = (s / diag) if diag > 1.0e-18 else 0.0

    @wp.kernel(enable_backward=False)
    def prolongate_add_coarse_kernel(
        P: wp.array2d[wp.vec3],
        u_c: wp.array[float],
        k_cols: int,
        z: wp.array[wp.vec3],
    ):
        """Add coarse-grid correction z[v] += sum_j u_c[j] * P[j, v] with zero atomics."""
        v = wp.tid()
        acc = z[v]
        for j in range(k_cols):
            acc = acc + u_c[j] * P[j, v]
        z[v] = acc

    @wp.kernel(enable_backward=False)
    def extract_mas_level0_diag_kernel(
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level0_blocks: wp.array[float],
        nodal_diag: wp.array[wp.mat33],
        pinned: wp.array[int],
        out_diag: wp.array[wp.vec3],
    ):
        """Extract true system diagonal diag(A) (elastic + inertia + OGC) before Cholesky overwrite."""
        v = wp.tid()
        if pinned[v] != 0:
            out_diag[v] = wp.vec3(1.0, 1.0, 1.0)
            return
        c = fine_to_cluster[v]
        s = fine_to_slot[v]
        base = c * (block_dim * block_dim)
        r0 = s * 3
        nd = nodal_diag[v]
        d0 = level0_blocks[base + (r0 + 0) * block_dim + (r0 + 0)] + nd[0, 0]
        d1 = level0_blocks[base + (r0 + 1) * block_dim + (r0 + 1)] + nd[1, 1]
        d2 = level0_blocks[base + (r0 + 2) * block_dim + (r0 + 2)] + nd[2, 2]
        out_diag[v] = wp.vec3(wp.max(d0, 1.0e-12), wp.max(d1, 1.0e-12), wp.max(d2, 1.0e-12))

    @wp.kernel(enable_backward=False)
    def smooth_prolongator_col_kernel(
        P_tent: wp.array2d[wp.vec3],
        ap_col: wp.array[wp.vec3],
        sys_diag: wp.array[wp.vec3],
        pinned: wp.array[int],
        col_j: int,
        omega: float,
        P_smooth: wp.array2d[wp.vec3],
    ):
        """1-step damped Jacobi prolongation smoothing: P_SA[:, j] = P[:, j] - omega * diag(A)^{-1} (A P[:, j])."""
        v = wp.tid()
        if pinned[v] != 0:
            P_smooth[col_j, v] = wp.vec3(0.0)
            return
        D = sys_diag[v]
        ap = ap_col[v]
        dinv_ap = wp.vec3(ap[0] / wp.max(D[0], 1.0e-12), ap[1] / wp.max(D[1], 1.0e-12), ap[2] / wp.max(D[2], 1.0e-12))
        P_smooth[col_j, v] = P_tent[col_j, v] - omega * dinv_ap

    @wp.kernel(enable_backward=False)
    def smooth_prolongator_all_kernel(
        P_tent: wp.array2d[wp.vec3],
        AP: wp.array2d[wp.vec3],
        sys_diag: wp.array[wp.vec3],
        pinned: wp.array[int],
        omega: float,
        P_smooth: wp.array2d[wp.vec3],
    ):
        """1-step damped Jacobi prolongation smoothing for all ``k_cols`` columns in one launch."""
        j, v = wp.tid()
        if pinned[v] != 0:
            P_smooth[j, v] = wp.vec3(0.0)
            return
        D = sys_diag[v]
        ap = AP[j, v]
        dinv_ap = wp.vec3(ap[0] / wp.max(D[0], 1.0e-12), ap[1] / wp.max(D[1], 1.0e-12), ap[2] / wp.max(D[2], 1.0e-12))
        P_smooth[j, v] = P_tent[j, v] - omega * dinv_ap

    @wp.kernel(enable_backward=False)
    def galerkin_sparse_tile_kernel(
        P: wp.array2d[wp.vec3],
        AP: wp.array2d[wp.vec3],
        pair_i: wp.array[int],
        pair_j: wp.array[int],
        pair_v_ptr: wp.array[int],
        pair_v_idx: wp.array[int],
        A_c: wp.array2d[float],
    ):
        """Tiled parallel sparse Galerkin product ``A_c[i, j] = sum_{v in S_i cap S_AP_j} P[i,v].AP[j,v]`` (zero atomics)."""
        p, lane = wp.tid()
        i = pair_i[p]
        j = pair_j[p]
        p0 = pair_v_ptr[p]
        p1 = pair_v_ptr[p + 1]
        acc = float(0.0)
        idx = p0 + lane
        while idx < p1:
            v = pair_v_idx[idx]
            acc = acc + wp.dot(P[i, v], AP[j, v])
            idx += wp.block_dim()
        s = wp.tile_sum(wp.tile(acc))
        if lane == 0:
            val = s[0]
            A_c[i, j] = val
            if i != j:
                A_c[j, i] = val

    @wp.kernel(enable_backward=False)
    def coarse_max_diag_tile_kernel(
        k_cols: int,
        A_c: wp.array2d[float],
        dmax_out: wp.array[float],
    ):
        """Block-wide max diagonal ``max(1.0, max_i A_c[i, i])`` into ``dmax_out[0]`` (zero atomics)."""
        _blk, lane = wp.tid()
        d = float(1.0)
        i = lane
        while i < k_cols:
            d = wp.max(d, A_c[i, i])
            i += wp.block_dim()
        m = wp.tile_max(wp.tile(d))
        if lane == 0:
            dmax_out[0] = m[0]

    @wp.kernel(enable_backward=False)
    def fill_coarse_pad_kernel(
        k_cols: int,
        reg_rel: float,
        A_c: wp.array2d[float],
        dmax_in: wp.array[float],
        A_c_pad: wp.array2d[float],
    ):
        """Parallel symmetrize + regularize + identity-pad ``A_c`` into ``(k_pad, k_pad)`` (zero atomics)."""
        r, c = wp.tid()
        if r < k_cols and c < k_cols:
            dmax = dmax_in[0]
            val = 0.5 * (A_c[r, c] + A_c[c, r])
            if r == c:
                val = wp.max(val + reg_rel * dmax, 1.0e-12 * dmax)
            A_c_pad[r, c] = val
        else:
            A_c_pad[r, c] = 1.0 if r == c else 0.0

    @wp.kernel(enable_backward=False)
    def restrict_coarse_batch_tile_kernel(
        P: wp.array2d[wp.vec3],
        R_batch: wp.array2d[wp.vec3],
        col_active: wp.array[int],
        k_cols: int,
        col_v_ptr: wp.array[int],
        col_v_idx: wp.array[int],
        rhs_c_T: wp.array2d[float],
    ):
        """Tiled parallel sparse coarse restriction ``rhs_c_T[j, col] = sum_{v in S_j} P[j,v].R[col,v]`` (zero atomics)."""
        blk, lane = wp.tid()
        col = blk // k_cols
        j = blk - col * k_cols
        acc = float(0.0)
        if col_active[col] != 0:
            p0 = col_v_ptr[j]
            p1 = col_v_ptr[j + 1]
            idx = p0 + lane
            while idx < p1:
                v = col_v_idx[idx]
                acc = acc + wp.dot(P[j, v], R_batch[col, v])
                idx += wp.block_dim()
        s = wp.tile_sum(wp.tile(acc))
        if lane == 0:
            rhs_c_T[j, col] = s[0] if col_active[col] != 0 else 0.0

    @wp.kernel(enable_backward=False)
    def cholesky_solve_coarse_batch_T_kernel(
        k_cols: int,
        L_c: wp.array2d[float],
        rhs_c_T: wp.array2d[float],
        col_active: wp.array[int],
        y_c_T: wp.array2d[float],
        u_c_T: wp.array2d[float],
    ):
        """Fallback per-RHS Cholesky triangular solve on transposed ``(k_cols, m)`` buffers."""
        col = wp.tid()
        if col_active[col] == 0:
            return
        for i in range(k_cols):
            s = rhs_c_T[i, col]
            for j in range(i):
                s = s - L_c[i, j] * y_c_T[j, col]
            diag = L_c[i, i]
            y_c_T[i, col] = (s / diag) if diag > 1.0e-18 else 0.0
        for rev in range(k_cols):
            i = k_cols - 1 - rev
            s = y_c_T[i, col]
            for j in range(i + 1, k_cols):
                s = s - L_c[j, i] * u_c_T[j, col]
            diag = L_c[i, i]
            u_c_T[i, col] = (s / diag) if diag > 1.0e-18 else 0.0

    @wp.kernel(enable_backward=False)
    def prolongate_add_coarse_sparse_batch_kernel(
        P: wp.array2d[wp.vec3],
        u_c_T: wp.array2d[float],
        col_active: wp.array[int],
        v_col_ptr: wp.array[int],
        v_col_idx: wp.array[int],
        Z_batch: wp.array2d[wp.vec3],
    ):
        """Sparse batched coarse prolongation ``Z[col, v] += sum_{j in cols(v)} u_c_T[j, col] * P[j, v]`` (zero atomics)."""
        col, v = wp.tid()
        if col_active[col] == 0:
            return
        acc = Z_batch[col, v]
        p0 = v_col_ptr[v]
        p1 = v_col_ptr[v + 1]
        for idx in range(p0, p1):
            j = v_col_idx[idx]
            acc = acc + u_c_T[j, col] * P[j, v]
        Z_batch[col, v] = acc

    _COARSE_KERNELS = {
        "extract": extract_basis_col_kernel,
        "accum_galerkin": accumulate_galerkin_col_kernel,
        "chol_factor": cholesky_factor_coarse_kernel,
        "restrict": restrict_coarse_kernel,
        "chol_solve": cholesky_solve_coarse_kernel,
        "prolongate_add": prolongate_add_coarse_kernel,
        "extract_diag": extract_mas_level0_diag_kernel,
        "smooth_col": smooth_prolongator_col_kernel,
        "smooth_all": smooth_prolongator_all_kernel,
        "galerkin_sparse_tile": galerkin_sparse_tile_kernel,
        "max_diag_tile": coarse_max_diag_tile_kernel,
        "fill_pad": fill_coarse_pad_kernel,
        "restrict_batch_tile": restrict_coarse_batch_tile_kernel,
        "chol_solve_batch_T": cholesky_solve_coarse_batch_T_kernel,
        "prolongate_add_sparse_batch": prolongate_add_coarse_sparse_batch_kernel,
    }
    return _COARSE_KERNELS


class GPUCoarseSpace:
    """Zero-sync GPU coarse-grid solver (RBM or Smoothed-Aggregation AMG).

    All buffers live permanently on ``device``, making ``apply_add`` 100% compatible with
    CUDA Graph capture (zero host-device transfers).
    """

    def __init__(self, P_tent_np: np.ndarray, device: Any = None, reg_rel: float = 1.0e-7) -> None:
        import warp as wp

        P_arr = np.asarray(P_tent_np, dtype=np.float32)
        if P_arr.ndim != 3 or P_arr.shape[2] != 3:
            raise ValueError(f"Expected P_tent_np shape (k_cols, N, 3), got {P_arr.shape}")
        self.k_cols = int(P_arr.shape[0])
        self.num_verts = int(P_arr.shape[1])
        self.device = device
        self.reg_rel = float(reg_rel)
        self.kernels = _get_coarse_kernels()

        self.P_tent_wp = wp.array(P_arr, dtype=wp.vec3, device=device)
        self.P_wp = wp.clone(self.P_tent_wp)
        self.A_c_wp = wp.zeros((self.k_cols, self.k_cols), dtype=float, device=device)
        self.L_c_wp = wp.zeros((self.k_cols, self.k_cols), dtype=float, device=device)
        self.rhs_c_wp = wp.zeros(self.k_cols, dtype=float, device=device)
        self.y_c_wp = wp.zeros(self.k_cols, dtype=float, device=device)
        self.u_c_wp = wp.zeros(self.k_cols, dtype=float, device=device)
        self._col_buf = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._ap_buf = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._AP_batch_wp = wp.zeros((self.k_cols, self.num_verts), dtype=wp.vec3, device=device)
        self._all_ones_k_wp = wp.ones(self.k_cols, dtype=int, device=device)
        self._sys_diag_buf = wp.ones(self.num_verts, dtype=wp.vec3, device=device)
        self._rhs_c_batch_wp = None
        self._y_c_batch_wp = None
        self._u_c_batch_wp = None
        self._batch_m: int = 0
        self._batch_m_alloc: int = 0
        self._p_smoothed: bool = False

        # Tiled shared-memory Cholesky bucket (<= 96 fits in 48 KB static shared memory with in-place tile ops)
        if self.k_cols <= 32:
            self._k_pad = 32
        elif self.k_cols <= 64:
            self._k_pad = 64
        elif self.k_cols <= 96:
            self._k_pad = 96
        else:
            self._k_pad = 0
        if self._k_pad > 0:
            self._dmax_wp = wp.ones(1, dtype=float, device=device)
            self._A_c_pad_wp = wp.zeros((self._k_pad, self._k_pad), dtype=float, device=device)
            self._L_c_pad_wp = wp.zeros((self._k_pad, self._k_pad), dtype=float, device=device)
            self._tile_chol_kernels = _get_tile_chol_kernels(self._k_pad)
        else:
            self._dmax_wp = None
            self._A_c_pad_wp = None
            self._L_c_pad_wp = None
            self._tile_chol_kernels = None

        # Precompute tentative & dense static sparsity tables for zero-atomic tiled coarse ops
        self._p_tent_supp: list[np.ndarray] = [
            np.nonzero(np.linalg.norm(P_arr[j], axis=1) > 0.0)[0].astype(np.int32)
            for j in range(self.k_cols)
        ]
        all_v = np.arange(self.num_verts, dtype=np.int32)
        self._dense_tables = self._build_support_tables(
            [all_v for _ in range(self.k_cols)],
            [all_v for _ in range(self.k_cols)],
        )
        self._tent_tables = self._build_support_tables(
            self._p_tent_supp,
            [all_v for _ in range(self.k_cols)],
        )
        self._smooth_tables: dict[str, Any] | None = None

        self.factorizations: int = 0
        self.reuses: int = 0

    def _build_support_tables(
        self,
        supp_p: list[np.ndarray],
        supp_ap: list[np.ndarray],
    ) -> dict[str, Any]:
        """Build static CSR tables for ``P`` columns, vertex transpose, and overlapping Galerkin pairs."""
        import warp as wp

        nv = self.num_verts
        kc = self.k_cols
        col_ptr = np.zeros(kc + 1, dtype=np.int32)
        col_idx_parts = []
        v_cols: list[list[int]] = [[] for _ in range(nv)]
        for j in range(kc):
            vs = np.asarray(supp_p[j], dtype=np.int32)
            col_ptr[j + 1] = col_ptr[j] + len(vs)
            col_idx_parts.append(vs)
            for v in vs:
                v_cols[int(v)].append(j)
        col_idx = np.concatenate(col_idx_parts) if col_idx_parts and col_ptr[-1] > 0 else np.zeros(1, dtype=np.int32)

        v_ptr = np.zeros(nv + 1, dtype=np.int32)
        v_idx_parts = []
        for v in range(nv):
            cs = np.asarray(v_cols[v], dtype=np.int32)
            v_ptr[v + 1] = v_ptr[v] + len(cs)
            if len(cs) > 0:
                v_idx_parts.append(cs)
        v_idx = np.concatenate(v_idx_parts) if v_idx_parts else np.zeros(1, dtype=np.int32)

        pair_i_list: list[int] = []
        pair_j_list: list[int] = []
        pair_ptr_list: list[int] = [0]
        pair_idx_parts: list[np.ndarray] = []
        for i in range(kc):
            si = supp_p[i]
            if len(si) == 0:
                continue
            for j in range(i + 1):
                saj = supp_ap[j]
                if len(saj) == 0:
                    continue
                inter = np.intersect1d(si, saj, assume_unique=True)
                if len(inter) > 0:
                    pair_i_list.append(i)
                    pair_j_list.append(j)
                    pair_idx_parts.append(inter.astype(np.int32))
                    pair_ptr_list.append(pair_ptr_list[-1] + len(inter))
        num_pairs = len(pair_i_list)
        if num_pairs == 0:
            pair_i_np = np.zeros(1, dtype=np.int32)
            pair_j_np = np.zeros(1, dtype=np.int32)
            pair_ptr_np = np.zeros(2, dtype=np.int32)
            pair_idx_np = np.zeros(1, dtype=np.int32)
        else:
            pair_i_np = np.asarray(pair_i_list, dtype=np.int32)
            pair_j_np = np.asarray(pair_j_list, dtype=np.int32)
            pair_ptr_np = np.asarray(pair_ptr_list, dtype=np.int32)
            pair_idx_np = np.concatenate(pair_idx_parts)

        return {
            "col_v_ptr": wp.array(col_ptr, dtype=int, device=self.device),
            "col_v_idx": wp.array(col_idx, dtype=int, device=self.device),
            "v_col_ptr": wp.array(v_ptr, dtype=int, device=self.device),
            "v_col_idx": wp.array(v_idx, dtype=int, device=self.device),
            "num_pairs": num_pairs,
            "pair_i": wp.array(pair_i_np, dtype=int, device=self.device),
            "pair_j": wp.array(pair_j_np, dtype=int, device=self.device),
            "pair_v_ptr": wp.array(pair_ptr_np, dtype=int, device=self.device),
            "pair_v_idx": wp.array(pair_idx_np, dtype=int, device=self.device),
        }

    def bind_sparsity(self, bsr_row_ptr_np: np.ndarray, bsr_col_idx_np: np.ndarray, *, has_dynamic_offdiag: bool = False) -> None:
        """Bind exact static BSR-graph support for unsmoothed & 1-step SA-AMG smoothed prolongators."""
        rp = np.asarray(bsr_row_ptr_np, dtype=np.int32)
        ci = np.asarray(bsr_col_idx_np, dtype=np.int32)
        nv = self.num_verts

        def _expand_1ring(vs: np.ndarray) -> np.ndarray:
            if len(vs) == 0:
                return vs
            mark = np.zeros(nv, dtype=bool)
            mark[vs] = True
            for v in vs:
                mark[ci[rp[v]:rp[v + 1]]] = True
            return np.nonzero(mark)[0].astype(np.int32)

        if has_dynamic_offdiag:
            # Self-contact couples arbitrary pairs dynamically: keep exact dense support when smoothed
            self._smooth_tables = None
            return
        ring1 = [_expand_1ring(s) for s in self._p_tent_supp]
        ring2 = [_expand_1ring(s) for s in ring1]
        self._tent_tables = self._build_support_tables(self._p_tent_supp, ring1)
        self._smooth_tables = self._build_support_tables(ring1, ring2)

    def _active_tables(self) -> dict[str, Any]:
        if not self._p_smoothed:
            return self._tent_tables
        if self._smooth_tables is not None:
            return self._smooth_tables
        return self._dense_tables

    def _factorize_Ac(self) -> None:
        """Symmetrize, regularize, and Cholesky-factorize ``A_c`` (shared-memory tiled for ``k_cols <= 96``)."""
        import warp as wp

        if self._k_pad > 0 and self._tile_chol_kernels is not None:
            wp.launch_tiled(
                self.kernels["max_diag_tile"],
                dim=[1],
                inputs=[self.k_cols, self.A_c_wp, self._dmax_wp],
                block_dim=COARSE_PAD_BLOCK,
                device=self.device,
            )
            wp.launch(
                self.kernels["fill_pad"],
                dim=(self._k_pad, self._k_pad),
                inputs=[self.k_cols, self.reg_rel, self.A_c_wp, self._dmax_wp, self._A_c_pad_wp],
                device=self.device,
            )
            wp.launch_tiled(
                self._tile_chol_kernels[0],
                dim=[1],
                inputs=[self._A_c_pad_wp, self._L_c_pad_wp],
                block_dim=COARSE_PAD_BLOCK,
                device=self.device,
            )
        else:
            wp.launch(
                self.kernels["chol_factor"],
                dim=1,
                inputs=[self.k_cols, self.reg_rel, self.A_c_wp, self.L_c_wp],
                device=self.device,
            )

    def ensure_batch(self, m: int) -> None:
        """Pre-allocate transposed ``(k_alloc, m_alloc)`` coarse solve buffers for ``m`` RHS columns."""
        import warp as wp

        m_i = max(1, int(m))
        if self._k_pad > 0:
            m_alloc = 1 if m_i == 1 else (8 if m_i <= 8 else m_i)
            k_alloc = self._k_pad
        else:
            m_alloc = m_i
            k_alloc = self.k_cols
        if self._rhs_c_batch_wp is not None and self._batch_m >= m_i and self._batch_m_alloc >= m_alloc:
            return
        self._rhs_c_batch_wp = wp.zeros((k_alloc, m_alloc), dtype=float, device=self.device)
        self._y_c_batch_wp = wp.zeros((k_alloc, m_alloc), dtype=float, device=self.device)
        self._u_c_batch_wp = wp.zeros((k_alloc, m_alloc), dtype=float, device=self.device)
        self._batch_m = m_i
        self._batch_m_alloc = m_alloc

    def assemble_and_factorize_batch(
        self,
        matvec_batch_fn: Callable[[Any, Any, Any, int], None],
        *,
        smooth_omega: float = 0.0,
        sys_diag: Any | None = None,
        pinned: Any | None = None,
    ) -> None:
        """Batched zero-atomic sparse Galerkin coarse assembly ``A_c = P^T A P`` and tiled Cholesky factorization."""
        import warp as wp

        if smooth_omega > 0.0 and sys_diag is not None and pinned is not None:
            matvec_batch_fn(self.P_tent_wp, self._AP_batch_wp, self._all_ones_k_wp, self.k_cols)
            wp.launch(
                self.kernels["smooth_all"],
                dim=(self.k_cols, self.num_verts),
                inputs=[self.P_tent_wp, self._AP_batch_wp, sys_diag, pinned, float(smooth_omega), self.P_wp],
                device=self.device,
            )
            self._p_smoothed = True
        elif self._p_smoothed:
            wp.copy(self.P_wp, self.P_tent_wp)
            self._p_smoothed = False

        matvec_batch_fn(self.P_wp, self._AP_batch_wp, self._all_ones_k_wp, self.k_cols)
        tbl = self._active_tables()
        self.A_c_wp.zero_()
        if tbl["num_pairs"] > 0:
            wp.launch_tiled(
                self.kernels["galerkin_sparse_tile"],
                dim=[tbl["num_pairs"]],
                inputs=[
                    self.P_wp,
                    self._AP_batch_wp,
                    tbl["pair_i"],
                    tbl["pair_j"],
                    tbl["pair_v_ptr"],
                    tbl["pair_v_idx"],
                    self.A_c_wp,
                ],
                block_dim=COARSE_REDUCE_BLOCK,
                device=self.device,
            )
        self._factorize_Ac()
        self.factorizations += 1

    def apply_add_batch(self, R_batch: Any, Z_batch: Any, col_active: Any, m: int) -> None:
        """Apply ``Z[col] += P A_c^{-1} P^T R[col]`` for ``m`` RHS columns (sparse tiled, zero float atomics)."""
        import warp as wp

        m_i = int(m)
        if self._rhs_c_batch_wp is None or self._batch_m < m_i:
            self.ensure_batch(m_i)
        tbl = self._active_tables()
        wp.launch_tiled(
            self.kernels["restrict_batch_tile"],
            dim=[m_i * self.k_cols],
            inputs=[
                self.P_wp,
                R_batch,
                col_active,
                self.k_cols,
                tbl["col_v_ptr"],
                tbl["col_v_idx"],
                self._rhs_c_batch_wp,
            ],
            block_dim=COARSE_REDUCE_BLOCK,
            device=self.device,
        )
        if self._k_pad > 0 and self._tile_chol_kernels is not None and self._batch_m_alloc in (1, 8):
            k_solve = self._tile_chol_kernels[1] if self._batch_m_alloc == 1 else self._tile_chol_kernels[2]
            wp.launch_tiled(
                k_solve,
                dim=[1],
                inputs=[self._L_c_pad_wp, self._rhs_c_batch_wp, self._u_c_batch_wp],
                block_dim=COARSE_PAD_BLOCK,
                device=self.device,
            )
        else:
            L_use = self._L_c_pad_wp if self._k_pad > 0 else self.L_c_wp
            wp.launch(
                self.kernels["chol_solve_batch_T"],
                dim=m_i,
                inputs=[self.k_cols, L_use, self._rhs_c_batch_wp, col_active, self._y_c_batch_wp, self._u_c_batch_wp],
                device=self.device,
            )
        wp.launch(
            self.kernels["prolongate_add_sparse_batch"],
            dim=(m_i, self.num_verts),
            inputs=[self.P_wp, self._u_c_batch_wp, col_active, tbl["v_col_ptr"], tbl["v_col_idx"], Z_batch],
            device=self.device,
        )

    def assemble_and_factorize(
        self,
        matvec_fn: Callable[[Any, Any, float], None],
        inv_h2: float,
        *,
        smooth_omega: float = 0.0,
        sys_diag: Any | None = None,
        pinned: Any | None = None,
    ) -> None:
        """Assemble ``A_c = P^T A P`` and Cholesky-factorize completely on GPU.

        When ``smooth_omega > 0`` and ``sys_diag`` (true ``diag(A)``) + ``pinned`` are provided,
        builds the 1-step Smoothed Aggregation prolongator ``P_SA = (I - omega D^{-1} A) P_tent``
        on GPU prior to Galerkin assembly (SA-AMG).
        """
        import warp as wp

        if smooth_omega > 0.0 and sys_diag is not None and pinned is not None:
            for j in range(self.k_cols):
                wp.launch(
                    self.kernels["extract"],
                    dim=self.num_verts,
                    inputs=[self.P_tent_wp, j, self._col_buf],
                    device=self.device,
                )
                matvec_fn(self._col_buf, self._ap_buf, inv_h2)
                wp.launch(
                    self.kernels["smooth_col"],
                    dim=self.num_verts,
                    inputs=[
                        self.P_tent_wp,
                        self._ap_buf,
                        sys_diag,
                        pinned,
                        j,
                        float(smooth_omega),
                        self.P_wp,
                    ],
                    device=self.device,
                )
            self._p_smoothed = True
        else:
            wp.copy(self.P_wp, self.P_tent_wp)
            self._p_smoothed = False

        self.A_c_wp.zero_()
        for j in range(self.k_cols):
            wp.launch(
                self.kernels["extract"],
                dim=self.num_verts,
                inputs=[self.P_wp, j, self._col_buf],
                device=self.device,
            )
            matvec_fn(self._col_buf, self._ap_buf, inv_h2)
            wp.launch(
                self.kernels["accum_galerkin"],
                dim=(self.k_cols, self.num_verts),
                inputs=[self.P_wp, self._ap_buf, j, self.A_c_wp],
                device=self.device,
            )

        self._factorize_Ac()
        self.factorizations += 1

    def apply_add(self, r_wp: Any, z_wp: Any) -> None:
        """Apply ``z += P (A_c)^{-1} P^T r`` completely on GPU (100% CUDA-Graph safe)."""
        import warp as wp

        self.rhs_c_wp.zero_()
        wp.launch(
            self.kernels["restrict"],
            dim=(self.k_cols, self.num_verts),
            inputs=[self.P_wp, r_wp, self.rhs_c_wp],
            device=self.device,
        )
        L_use = self._L_c_pad_wp if self._k_pad > 0 else self.L_c_wp
        wp.launch(
            self.kernels["chol_solve"],
            dim=1,
            inputs=[self.k_cols, L_use, self.rhs_c_wp, self.y_c_wp, self.u_c_wp],
            device=self.device,
        )
        wp.launch(
            self.kernels["prolongate_add"],
            dim=self.num_verts,
            inputs=[self.P_wp, self.u_c_wp, self.k_cols, z_wp],
            device=self.device,
        )
