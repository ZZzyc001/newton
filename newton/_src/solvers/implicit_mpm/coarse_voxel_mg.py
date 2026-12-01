# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native NanoVDB / Coarse-Voxel 2-Level V-Cycle PCG/CR Preconditioner for MPM & Fluid Solvers.

Exploits the natural ``1^3 -> 2^3`` voxel block hierarchy directly via bitwise coordinate
shifts ``(i >> 1, j >> 1, k >> 1)`` — zero auxiliary mesh topology, zero ``atomicAdd`` in
restriction/prolongation/smoothing, and GPU-resident Krylov scalars.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "CoarseVoxelMGConfig",
    "CoarseVoxelMGTelemetry",
    "CoarseVoxelPCG",
    "solve_coarse_voxel_pcg_cpu",
]


@dataclass
class CoarseVoxelMGConfig:
    """Configuration for Coarse-Voxel 2-Level V-Cycle PCG/CR solver."""

    max_iters: int = 40
    rel_tol: float = 1.0e-5
    pre_smooth_iters: int = 2
    post_smooth_iters: int = 2
    coarse_iters: int = 12
    omega_smooth: float = 1.0
    use_vcycle: bool = True


@dataclass
class CoarseVoxelMGTelemetry:
    """Convergence diagnostics emitted for Layer 4 RuntimeGovernor."""

    iterations: int = 0
    initial_residual: float = 0.0
    final_residual: float = 0.0
    contraction_rate: float = 0.0  # geometric mean per-iter residual reduction rho_k


def _apply_a_cpu(
    x: np.ndarray,
    active: np.ndarray,
    alpha: float,
    beta: float,
    inv_dx2: float,
) -> np.ndarray:
    """Apply active-voxel 7-point SPD Helmholtz/Poisson operator ``(alpha I - beta * Lap) x``."""
    out = np.zeros_like(x)
    c = beta * inv_dx2
    # Pad active & x by 1 for vectorized 6-neighbor stencil
    ap = np.pad(active, 1, constant_values=False)
    xp = np.pad(x, 1, constant_values=0.0)
    # Count active neighbors (Homogeneous Neumann on inactive solid/air walls, Dirichlet on exterior boundary)
    n_xm = ap[:-2, 1:-1, 1:-1]
    n_xp = ap[2:, 1:-1, 1:-1]
    n_ym = ap[1:-1, :-2, 1:-1]
    n_yp = ap[1:-1, 2:, 1:-1]
    n_zm = ap[1:-1, 1:-1, :-2]
    n_zp = ap[1:-1, 1:-1, 2:]
    # Dirichlet zero at outer domain walls (or non-active air face) gives strictly SPD operator
    diag = alpha + 6.0 * c
    neigh = (
        np.where(n_xm, xp[:-2, 1:-1, 1:-1], 0.0)
        + np.where(n_xp, xp[2:, 1:-1, 1:-1], 0.0)
        + np.where(n_ym, xp[1:-1, :-2, 1:-1], 0.0)
        + np.where(n_yp, xp[1:-1, 2:, 1:-1], 0.0)
        + np.where(n_zm, xp[1:-1, 1:-1, :-2], 0.0)
        + np.where(n_zp, xp[1:-1, 1:-1, 2:], 0.0)
    )
    out[active] = diag * x[active] - c * neigh[active]
    return out


def _rb_gs_cpu(
    x: np.ndarray,
    b: np.ndarray,
    active: np.ndarray,
    alpha: float,
    beta: float,
    inv_dx2: float,
    iters: int,
    omega: float = 1.0,
) -> np.ndarray:
    """Red-Black Colored Gauss-Seidel smoother on 3D voxel grid (reference CPU mirror)."""
    nx, ny, nz = x.shape
    c = beta * inv_dx2
    inv_diag = 1.0 / max(alpha + 6.0 * c, 1.0e-15)
    grid = np.indices((nx, ny, nz))
    parity = (grid[0] + grid[1] + grid[2]) & 1
    out = x.copy()
    for _ in range(iters):
        for color in (0, 1):
            mask = active & (parity == color)
            xp = np.pad(out, 1, constant_values=0.0)
            ap = np.pad(active, 1, constant_values=False)
            neigh = (
                np.where(ap[:-2, 1:-1, 1:-1], xp[:-2, 1:-1, 1:-1], 0.0)
                + np.where(ap[2:, 1:-1, 1:-1], xp[2:, 1:-1, 1:-1], 0.0)
                + np.where(ap[1:-1, :-2, 1:-1], xp[1:-1, :-2, 1:-1], 0.0)
                + np.where(ap[1:-1, 2:, 1:-1], xp[1:-1, 2:, 1:-1], 0.0)
                + np.where(ap[1:-1, 1:-1, :-2], xp[1:-1, 1:-1, :-2], 0.0)
                + np.where(ap[1:-1, 1:-1, 2:], xp[1:-1, 1:-1, 2:], 0.0)
            )
            upd = (b + c * neigh) * inv_diag
            out[mask] = (1.0 - omega) * out[mask] + omega * upd[mask]
    return out


def solve_coarse_voxel_pcg_cpu(
    b: np.ndarray,
    active: np.ndarray,
    *,
    dx: float = 0.05,
    alpha: float = 1.0e-3,
    beta: float = 1.0,
    config: CoarseVoxelMGConfig | None = None,
) -> tuple[np.ndarray, CoarseVoxelMGTelemetry]:
    """Reference CPU implementation of 2-Level Coarse-Voxel V-Cycle PCG.

    Demonstrates bitwise ``(i>>1, j>>1, k>>1)`` Galerkin restriction/prolongation directly
    on the voxel grid hierarchy with zero auxiliary mesh structures.
    """
    cfg = config or CoarseVoxelMGConfig()
    b64 = np.where(active, np.asarray(b, dtype=np.float64), 0.0)
    act = np.asarray(active, dtype=bool)
    nx, ny, nz = b64.shape
    inv_dx2 = 1.0 / (float(dx) * float(dx))

    # Build coarse 2^3 active mask via bitwise coarsening (pad to even dims)
    px = nx % 2
    py = ny % 2
    pz = nz % 2
    act_p = np.pad(act, ((0, px), (0, py), (0, pz)), constant_values=False)
    cnx, cny, cnz = act_p.shape[0] // 2, act_p.shape[1] // 2, act_p.shape[2] // 2
    act_c = act_p.reshape(cnx, 2, cny, 2, cnz, 2).any(axis=(1, 3, 5))
    inv_cdx2 = 1.0 / ((2.0 * float(dx)) ** 2)

    def _precond(r: np.ndarray) -> np.ndarray:
        if not cfg.use_vcycle:
            # Diagonal Jacobi baseline for direct comparison
            return np.where(act, r / max(alpha + 6.0 * beta * inv_dx2, 1.0e-15), 0.0)
        # 1. Pre-smooth (Red-Black GS)
        z = _rb_gs_cpu(np.zeros_like(r), r, act, alpha, beta, inv_dx2, cfg.pre_smooth_iters, cfg.omega_smooth)
        # 2. Residual & bitwise 2x2x2 restriction (sum = R = P^T for constant prolongation -> SPD!)
        res = np.where(act, r - _apply_a_cpu(z, act, alpha, beta, inv_dx2), 0.0)
        res_p = np.pad(res, ((0, px), (0, py), (0, pz)), constant_values=0.0)
        r_c = res_p.reshape(cnx, 2, cny, 2, cnz, 2).sum(axis=(1, 3, 5))
        # Galerkin scaling: P^T (alpha I - beta Lap_h) P has diagonal ~ 8*alpha + 24*beta/dx^2
        # which matches 8 * (alpha I - 0.5 * beta * Lap_{2h}) -> exact energy equivalence!
        e_c = _rb_gs_cpu(
            np.zeros_like(r_c),
            r_c / 8.0,
            act_c,
            alpha,
            beta * 2.0,
            inv_cdx2,
            cfg.coarse_iters,
            cfg.omega_smooth,
        )
        # 3. Bitwise constant prolongation (exact transpose of 2x2x2 sum restriction)
        e_f = np.repeat(np.repeat(np.repeat(e_c, 2, axis=0), 2, axis=1), 2, axis=2)[:nx, :ny, :nz]
        z = np.where(act, z + e_f, 0.0)
        # 4. Post-smooth (Red-Black GS)
        z = _rb_gs_cpu(z, r, act, alpha, beta, inv_dx2, cfg.post_smooth_iters, cfg.omega_smooth)
        return np.where(act, z, 0.0)

    x = np.zeros_like(b64)
    r = b64.copy()
    r0 = float(np.linalg.norm(r))
    tel = CoarseVoxelMGTelemetry(initial_residual=r0, final_residual=r0)
    if r0 < 1.0e-15:
        return x, tel

    z = _precond(r)
    p = z.copy()
    rz_old = float(np.sum(r * z))
    tol = cfg.rel_tol * r0

    for it in range(1, cfg.max_iters + 1):
        Ap = _apply_a_cpu(p, act, alpha, beta, inv_dx2)
        pAp = float(np.sum(p * Ap))
        if pAp <= 1.0e-30:
            break
        step = rz_old / pAp
        x += step * p
        r -= step * Ap
        rn = float(np.linalg.norm(r))
        tel.iterations = it
        tel.final_residual = rn
        if rn <= tol:
            break
        z = _precond(r)
        rz_new = float(np.sum(r * z))
        p = z + (rz_new / max(rz_old, 1.0e-30)) * p
        rz_old = rz_new

    if tel.iterations > 0 and r0 > 0.0:
        tel.contraction_rate = float((max(tel.final_residual, 1.0e-30) / r0) ** (1.0 / tel.iterations))
    return x, tel


_MG_KERNELS = None


def _get_mg_kernels():
    global _MG_KERNELS
    if _MG_KERNELS is not None:
        return _MG_KERNELS

    import warp as wp

    @wp.func
    def _idx3(i: int, j: int, k: int, ny: int, nz: int) -> int:
        return (i * ny + j) * nz + k

    @wp.kernel(enable_backward=False)
    def apply_helmholtz_3d_kernel(
        x: wp.array[float],
        active: wp.array[wp.int32],
        nx: int,
        ny: int,
        nz: int,
        alpha: float,
        c_face: float,
        out: wp.array[float],
    ):
        i, j, k = wp.tid()
        idx = _idx3(i, j, k, ny, nz)
        if active[idx] == 0:
            out[idx] = 0.0
            return
        s = float(0.0)
        if i > 0:
            n = _idx3(i - 1, j, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if i + 1 < nx:
            n = _idx3(i + 1, j, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if j > 0:
            n = _idx3(i, j - 1, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if j + 1 < ny:
            n = _idx3(i, j + 1, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if k > 0:
            n = _idx3(i, j, k - 1, ny, nz)
            if active[n] != 0:
                s += x[n]
        if k + 1 < nz:
            n = _idx3(i, j, k + 1, ny, nz)
            if active[n] != 0:
                s += x[n]
        out[idx] = (alpha + 6.0 * c_face) * x[idx] - c_face * s

    @wp.kernel(enable_backward=False)
    def rb_gs_3d_kernel(
        b: wp.array[float],
        active: wp.array[wp.int32],
        nx: int,
        ny: int,
        nz: int,
        alpha: float,
        c_face: float,
        color: int,
        omega: float,
        x: wp.array[float],
    ):
        """Conflict-free Red-Black Gauss-Seidel pass on 3D voxel grid (ZERO atomicAdd)."""
        i, j, k = wp.tid()
        if ((i + j + k) & 1) != color:
            return
        idx = _idx3(i, j, k, ny, nz)
        if active[idx] == 0:
            x[idx] = 0.0
            return
        s = float(0.0)
        if i > 0:
            n = _idx3(i - 1, j, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if i + 1 < nx:
            n = _idx3(i + 1, j, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if j > 0:
            n = _idx3(i, j - 1, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if j + 1 < ny:
            n = _idx3(i, j + 1, k, ny, nz)
            if active[n] != 0:
                s += x[n]
        if k > 0:
            n = _idx3(i, j, k - 1, ny, nz)
            if active[n] != 0:
                s += x[n]
        if k + 1 < nz:
            n = _idx3(i, j, k + 1, ny, nz)
            if active[n] != 0:
                s += x[n]
        inv_diag = 1.0 / wp.max(alpha + 6.0 * c_face, 1.0e-15)
        upd = (b[idx] + c_face * s) * inv_diag
        x[idx] = (1.0 - omega) * x[idx] + omega * upd

    @wp.kernel(enable_backward=False)
    def restrict_2x2x2_gather_kernel(
        r_fine: wp.array[float],
        z_fine: wp.array[float],
        active_fine: wp.array[wp.int32],
        nx: int,
        ny: int,
        nz: int,
        cny: int,
        cnz: int,
        alpha: float,
        c_face: float,
        r_coarse: wp.array[float],
        active_coarse: wp.array[wp.int32],
    ):
        """Bitwise 2x2x2 residual computation + restriction via pure gather (ZERO atomicAdd)."""
        ci, cj, ck = wp.tid()
        cidx = _idx3(ci, cj, ck, cny, cnz)
        acc = float(0.0)
        any_act = int(0)
        i0 = ci << 1
        j0 = cj << 1
        k0 = ck << 1
        for di in range(2):
            fi = i0 + di
            if fi >= nx:
                continue
            for dj in range(2):
                fj = j0 + dj
                if fj >= ny:
                    continue
                for dk in range(2):
                    fk = k0 + dk
                    if fk >= nz:
                        continue
                    fidx = _idx3(fi, fj, fk, ny, nz)
                    if active_fine[fidx] == 0:
                        continue
                    any_act = 1
                    s = float(0.0)
                    if fi > 0 and active_fine[_idx3(fi - 1, fj, fk, ny, nz)] != 0:
                        s += z_fine[_idx3(fi - 1, fj, fk, ny, nz)]
                    if fi + 1 < nx and active_fine[_idx3(fi + 1, fj, fk, ny, nz)] != 0:
                        s += z_fine[_idx3(fi + 1, fj, fk, ny, nz)]
                    if fj > 0 and active_fine[_idx3(fi, fj - 1, fk, ny, nz)] != 0:
                        s += z_fine[_idx3(fi, fj - 1, fk, ny, nz)]
                    if fj + 1 < ny and active_fine[_idx3(fi, fj + 1, fk, ny, nz)] != 0:
                        s += z_fine[_idx3(fi, fj + 1, fk, ny, nz)]
                    if fk > 0 and active_fine[_idx3(fi, fj, fk - 1, ny, nz)] != 0:
                        s += z_fine[_idx3(fi, fj, fk - 1, ny, nz)]
                    if fk + 1 < nz and active_fine[_idx3(fi, fj, fk + 1, ny, nz)] != 0:
                        s += z_fine[_idx3(fi, fj, fk + 1, ny, nz)]
                    Az = (alpha + 6.0 * c_face) * z_fine[fidx] - c_face * s
                    acc += r_fine[fidx] - Az
        active_coarse[cidx] = any_act
        r_coarse[cidx] = acc * 0.125

    @wp.kernel(enable_backward=False)
    def prolongate_2x2x2_add_kernel(
        e_coarse: wp.array[float],
        active_fine: wp.array[wp.int32],
        ny: int,
        nz: int,
        cny: int,
        cnz: int,
        z_fine: wp.array[float],
    ):
        """Bitwise ``(i>>1, j>>1, k>>1)`` constant Galerkin prolongation (ZERO atomicAdd)."""
        i, j, k = wp.tid()
        fidx = _idx3(i, j, k, ny, nz)
        if active_fine[fidx] == 0:
            return
        cidx = _idx3(i >> 1, j >> 1, k >> 1, cny, cnz)
        z_fine[fidx] = z_fine[fidx] + e_coarse[cidx]

    @wp.kernel(enable_backward=False)
    def dot_f32_kernel(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
        i = wp.tid()
        v = a[i] * b[i]
        if v != 0.0:
            wp.atomic_add(out, 0, v)

    @wp.kernel(enable_backward=False)
    def pcg_alpha_f32_kernel(
        x: wp.array[float],
        r: wp.array[float],
        p: wp.array[float],
        Ap: wp.array[float],
        rz_old: wp.array[float],
        pAp: wp.array[float],
    ):
        i = wp.tid()
        denom = pAp[0]
        a = (rz_old[0] / denom) if denom > 1.0e-28 else 0.0
        x[i] = x[i] + a * p[i]
        r[i] = r[i] - a * Ap[i]

    @wp.kernel(enable_backward=False)
    def pcg_beta_f32_kernel(
        p: wp.array[float],
        z: wp.array[float],
        rz_old: wp.array[float],
        rz_new: wp.array[float],
    ):
        i = wp.tid()
        denom = rz_old[0]
        b = (rz_new[0] / denom) if denom > 1.0e-28 else 0.0
        p[i] = z[i] + b * p[i]

    @wp.kernel(enable_backward=False)
    def copy_scalar_f32_kernel(dst: wp.array[float], src: wp.array[float]):
        tid = wp.tid()
        if tid == 0:
            dst[0] = src[0]

    @wp.kernel(enable_backward=False)
    def diag_jacobi_3d_kernel(
        r: wp.array[float],
        active: wp.array[wp.int32],
        inv_diag: float,
        z: wp.array[float],
    ):
        i = wp.tid()
        z[i] = (r[i] * inv_diag) if active[i] != 0 else 0.0

    _MG_KERNELS = {
        "apply_a": apply_helmholtz_3d_kernel,
        "rb_gs": rb_gs_3d_kernel,
        "restrict": restrict_2x2x2_gather_kernel,
        "prolongate": prolongate_2x2x2_add_kernel,
        "dot": dot_f32_kernel,
        "alpha": pcg_alpha_f32_kernel,
        "beta": pcg_beta_f32_kernel,
        "swap": copy_scalar_f32_kernel,
        "jacobi": diag_jacobi_3d_kernel,
    }
    return _MG_KERNELS


class CoarseVoxelPCG:
    """GPU 2-Level Coarse-Voxel V-Cycle PCG solver with zero-sync inner loop."""

    def __init__(
        self,
        grid_dims: tuple[int, int, int],
        *,
        device: Any = "cuda:0",
        config: CoarseVoxelMGConfig | None = None,
    ) -> None:
        import warp as wp

        self.nx, self.ny, self.nz = int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2])
        self.cnx = (self.nx + 1) // 2
        self.cny = (self.ny + 1) // 2
        self.cnz = (self.nz + 1) // 2
        self.n_fine = self.nx * self.ny * self.nz
        self.n_coarse = self.cnx * self.cny * self.cnz
        self.device = device
        self.config = config or CoarseVoxelMGConfig()
        self.k = _get_mg_kernels()

        self.r_wp = wp.zeros(self.n_fine, dtype=float, device=device)
        self.z_wp = wp.zeros(self.n_fine, dtype=float, device=device)
        self.p_wp = wp.zeros(self.n_fine, dtype=float, device=device)
        self.Ap_wp = wp.zeros(self.n_fine, dtype=float, device=device)
        self.r_c_wp = wp.zeros(self.n_coarse, dtype=float, device=device)
        self.e_c_wp = wp.zeros(self.n_coarse, dtype=float, device=device)
        self.act_c_wp = wp.zeros(self.n_coarse, dtype=wp.int32, device=device)
        self._rz_old = wp.zeros(1, dtype=float, device=device)
        self._pAp = wp.zeros(1, dtype=float, device=device)
        self._rz_new = wp.zeros(1, dtype=float, device=device)

    def _apply_vcycle(
        self,
        r_wp: Any,
        active_wp: Any,
        alpha: float,
        c_face: float,
        c_face_coarse: float,
        z_wp: Any,
    ) -> None:
        import warp as wp

        if not self.config.use_vcycle:
            inv_d = 1.0 / max(alpha + 6.0 * c_face, 1.0e-15)
            wp.launch(self.k["jacobi"], dim=self.n_fine, inputs=[r_wp, active_wp, inv_d, z_wp], device=self.device)
            return

        z_wp.zero_()
        # 1. Pre-smooth
        for _ in range(self.config.pre_smooth_iters):
            for color in (0, 1):
                wp.launch(
                    self.k["rb_gs"],
                    dim=(self.nx, self.ny, self.nz),
                    inputs=[r_wp, active_wp, self.nx, self.ny, self.nz, alpha, c_face, color, self.config.omega_smooth, z_wp],
                    device=self.device,
                )
        # 2. Bitwise 2x2x2 residual + gather restriction
        wp.launch(
            self.k["restrict"],
            dim=(self.cnx, self.cny, self.cnz),
            inputs=[r_wp, z_wp, active_wp, self.nx, self.ny, self.nz, self.cny, self.cnz, alpha, c_face, self.r_c_wp, self.act_c_wp],
            device=self.device,
        )
        # 3. Coarse grid Red-Black GS solve
        self.e_c_wp.zero_()
        for _ in range(self.config.coarse_iters):
            for color in (0, 1):
                wp.launch(
                    self.k["rb_gs"],
                    dim=(self.cnx, self.cny, self.cnz),
                    inputs=[self.r_c_wp, self.act_c_wp, self.cnx, self.cny, self.cnz, alpha, c_face_coarse, color, self.config.omega_smooth, self.e_c_wp],
                    device=self.device,
                )
        # 4. Bitwise prolongation
        wp.launch(
            self.k["prolongate"],
            dim=(self.nx, self.ny, self.nz),
            inputs=[self.e_c_wp, active_wp, self.ny, self.nz, self.cny, self.cnz, z_wp],
            device=self.device,
        )
        # 5. Post-smooth
        for _ in range(self.config.post_smooth_iters):
            for color in (0, 1):
                wp.launch(
                    self.k["rb_gs"],
                    dim=(self.nx, self.ny, self.nz),
                    inputs=[r_wp, active_wp, self.nx, self.ny, self.nz, alpha, c_face, color, self.config.omega_smooth, z_wp],
                    device=self.device,
                )

    def solve(
        self,
        b_wp: Any,
        active_wp: Any,
        x_wp: Any,
        *,
        dx: float,
        alpha: float = 1.0e-3,
        beta: float = 1.0,
        iters: int | None = None,
    ) -> CoarseVoxelMGTelemetry:
        """Run fixed-iteration zero-sync GPU 2-Level V-Cycle PCG and return residual telemetry."""
        import warp as wp

        n_it = int(iters if iters is not None else self.config.max_iters)
        c_face = float(beta) / (float(dx) * float(dx))
        c_face_coarse = (2.0 * float(beta)) / ((2.0 * float(dx)) ** 2)

        x_wp.zero_()
        wp.copy(self.r_wp, b_wp)
        self._rz_old.zero_()
        wp.launch(self.k["dot"], dim=self.n_fine, inputs=[self.r_wp, self.r_wp, self._rz_old], device=self.device)
        r0 = float(np.sqrt(max(0.0, float(self._rz_old.numpy()[0]))))

        self._apply_vcycle(self.r_wp, active_wp, alpha, c_face, c_face_coarse, self.z_wp)
        wp.copy(self.p_wp, self.z_wp)
        self._rz_old.zero_()
        wp.launch(self.k["dot"], dim=self.n_fine, inputs=[self.r_wp, self.z_wp, self._rz_old], device=self.device)

        for _ in range(n_it):
            wp.launch(
                self.k["apply_a"],
                dim=(self.nx, self.ny, self.nz),
                inputs=[self.p_wp, active_wp, self.nx, self.ny, self.nz, alpha, c_face, self.Ap_wp],
                device=self.device,
            )
            self._pAp.zero_()
            wp.launch(self.k["dot"], dim=self.n_fine, inputs=[self.p_wp, self.Ap_wp, self._pAp], device=self.device)
            wp.launch(
                self.k["alpha"],
                dim=self.n_fine,
                inputs=[x_wp, self.r_wp, self.p_wp, self.Ap_wp, self._rz_old, self._pAp],
                device=self.device,
            )
            self._apply_vcycle(self.r_wp, active_wp, alpha, c_face, c_face_coarse, self.z_wp)
            self._rz_new.zero_()
            wp.launch(self.k["dot"], dim=self.n_fine, inputs=[self.r_wp, self.z_wp, self._rz_new], device=self.device)
            wp.launch(
                self.k["beta"],
                dim=self.n_fine,
                inputs=[self.p_wp, self.z_wp, self._rz_old, self._rz_new],
                device=self.device,
            )
            wp.launch(self.k["swap"], dim=1, inputs=[self._rz_old, self._rz_new], device=self.device)

        self._rz_new.zero_()
        wp.launch(self.k["dot"], dim=self.n_fine, inputs=[self.r_wp, self.r_wp, self._rz_new], device=self.device)
        rn = float(np.sqrt(max(0.0, float(self._rz_new.numpy()[0]))))
        rho = float((max(rn, 1.0e-30) / max(r0, 1.0e-30)) ** (1.0 / max(1, n_it))) if r0 > 0.0 else 0.0
        return CoarseVoxelMGTelemetry(
            iterations=n_it,
            initial_residual=r0,
            final_residual=rn,
            contraction_rate=rho,
        )
