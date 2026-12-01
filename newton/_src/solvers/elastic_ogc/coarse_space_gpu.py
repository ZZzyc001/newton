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

    _COARSE_KERNELS = {
        "extract": extract_basis_col_kernel,
        "accum_galerkin": accumulate_galerkin_col_kernel,
        "chol_factor": cholesky_factor_coarse_kernel,
        "restrict": restrict_coarse_kernel,
        "chol_solve": cholesky_solve_coarse_kernel,
        "prolongate_add": prolongate_add_coarse_kernel,
        "extract_diag": extract_mas_level0_diag_kernel,
        "smooth_col": smooth_prolongator_col_kernel,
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
        self._sys_diag_buf = wp.ones(self.num_verts, dtype=wp.vec3, device=device)

        self.factorizations: int = 0
        self.reuses: int = 0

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
        else:
            wp.copy(self.P_wp, self.P_tent_wp)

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

        wp.launch(
            self.kernels["chol_factor"],
            dim=1,
            inputs=[self.k_cols, self.reg_rel, self.A_c_wp, self.L_c_wp],
            device=self.device,
        )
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
        wp.launch(
            self.kernels["chol_solve"],
            dim=1,
            inputs=[self.k_cols, self.L_c_wp, self.rhs_c_wp, self.y_c_wp, self.u_c_wp],
            device=self.device,
        )
        wp.launch(
            self.kernels["prolongate_add"],
            dim=self.num_verts,
            inputs=[self.P_wp, self.u_c_wp, self.k_cols, z_wp],
            device=self.device,
        )
