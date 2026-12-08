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
    "CoarseVoxelDelassusPreconditioner",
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


_DELASSUS_CV_KERNELS = None


def _get_delassus_cv_kernels():
    global _DELASSUS_CV_KERNELS
    if _DELASSUS_CV_KERNELS is not None:
        return _DELASSUS_CV_KERNELS

    import warp as wp
    from .rheology_solver_kernels import vec6

    # Capture ``wp`` and ``vec6`` at module scope so PEP-563 annotation eval never fails in inner kernels
    globals()["wp"] = wp
    globals()["vec6"] = vec6

    @wp.func
    def _cidx3(i: int, j: int, k: int, cny: int, cnz: int) -> int:
        return (i * cny + j) * cnz + k

    @wp.kernel(enable_backward=False)
    def ijk_bounds_kernel(
        cell_ijk: wp.array[wp.vec3i],
        n_cells: int,
        out_min: wp.array[wp.int32],
        out_max: wp.array[wp.int32],
    ):
        i = wp.tid()
        if i >= n_cells:
            return
        c = cell_ijk[i]
        wp.atomic_min(out_min, 0, c[0])
        wp.atomic_min(out_min, 1, c[1])
        wp.atomic_min(out_min, 2, c[2])
        wp.atomic_max(out_max, 0, c[0])
        wp.atomic_max(out_max, 1, c[1])
        wp.atomic_max(out_max, 2, c[2])

    @wp.kernel(enable_backward=False)
    def build_coarse_delassus_map_kernel(
        cell_ijk: wp.array[wp.vec3i],
        n_cells: int,
        nodes_per_cell: int,
        ci_min: int,
        cj_min: int,
        ck_min: int,
        cnx: int,
        cny: int,
        cnz: int,
        delassus_diagonal: wp.array[vec6],
        delassus_scale: wp.array[float],
        environment_offsets: wp.array[int],
        fine_to_coarse: wp.array[wp.int32],
        coarse_count: wp.array[wp.int32],
    ):
        """Map active balanced interior NanoVDB strain nodes to 2x2x2 coarse blocks via bitwise shift.

        Dimensionless physics-invariant filter using the solver's inertial Delassus scale
        ``s_del = dt^2 / (rho * dx^2)``:
        - Excludes empty halo cells (``D_0 <= 0.05 * s_del``, i.e. near-regularization floor)
          so prolongation never injects spurious stress into empty cached halo cells.
        - Excludes extreme low-mass surface outlier cells (``D_0 >= 25.0 * s_del``) that would
          otherwise inflate ``cond(A_c)`` by 10^4x while Jacobi already preconditions them well.
        """
        tau_i = wp.tid()
        cell_id = tau_i // nodes_per_cell
        if cell_id >= n_cells:
            fine_to_coarse[tau_i] = -1
            return
        env = int(0)
        if environment_offsets.shape[0] > 0:
            env = wp.clamp(wp.lower_bound(environment_offsets, tau_i + 1) - 1, 0, delassus_scale.shape[0] - 1)
        scale = delassus_scale[env]
        d0 = delassus_diagonal[tau_i][0]
        if scale <= 0.0 or d0 <= 0.05 * scale or d0 >= 25.0 * scale:
            fine_to_coarse[tau_i] = -1
            return
        ijk = cell_ijk[cell_id]
        ci = (ijk[0] >> 1) - ci_min
        cj = (ijk[1] >> 1) - cj_min
        ck = (ijk[2] >> 1) - ck_min
        if ci < 0 or ci >= cnx or cj < 0 or cj >= cny or ck < 0 or ck >= cnz:
            fine_to_coarse[tau_i] = -1
            return
        cidx = _cidx3(ci, cj, ck, cny, cnz)
        fine_to_coarse[tau_i] = cidx
        wp.atomic_add(coarse_count, cidx, 1)

    @wp.kernel(enable_backward=False)
    def fill_probe_color27_kernel(
        fine_to_coarse: wp.array[wp.int32],
        cny: int,
        cnz: int,
        probe_cx: int,
        probe_cy: int,
        probe_cz: int,
        x_probe: wp.array[vec6],
    ):
        """Set vec6[0] = 1.0 on all fine nodes whose coarse block matches 27-color (px, py, pz)."""
        tau_i = wp.tid()
        cidx = fine_to_coarse[tau_i]
        v = vec6(0.0)
        if cidx >= 0:
            ci = cidx // (cny * cnz)
            rem = cidx - ci * (cny * cnz)
            cj = rem // cnz
            ck = rem - cj * cnz
            if (ci % 3) == probe_cx and (cj % 3) == probe_cy and (ck % 3) == probe_cz:
                v[0] = 1.0
        x_probe[tau_i] = v

    @wp.kernel(enable_backward=False)
    def store_galerkin_probe_27_kernel(
        r_coarse_probe: wp.array[float],
        coarse_count: wp.array[wp.int32],
        cnx: int,
        cny: int,
        cnz: int,
        probe_cx: int,
        probe_cy: int,
        probe_cz: int,
        A_c_stencil: wp.array2d[float],
    ):
        """Store exact Galerkin entry A_c[b, slot] from 27-color probed matrix-vector product."""
        ci, cj, ck = wp.tid()
        cidx = _cidx3(ci, cj, ck, cny, cnz)
        if coarse_count[cidx] <= 0:
            return
        # Find unique offset (di, dj, dk) in {-1, 0, +1}^3 whose neighbor has mod-3 color (probe_cx, probe_cy, probe_cz)
        di = (probe_cx - (ci % 3) + 4) % 3 - 1
        dj = (probe_cy - (cj % 3) + 4) % 3 - 1
        dk = (probe_cz - (ck % 3) + 4) % 3 - 1
        ni = ci + di
        nj = cj + dj
        nk = ck + dk
        slot = ((di + 1) * 3 + (dj + 1)) * 3 + (dk + 1)
        if ni >= 0 and ni < cnx and nj >= 0 and nj < cny and nk >= 0 and nk < cnz:
            nidx = _cidx3(ni, nj, nk, cny, cnz)
            if coarse_count[nidx] > 0:
                A_c_stencil[cidx, slot] = r_coarse_probe[cidx]
            else:
                A_c_stencil[cidx, slot] = 0.0
        else:
            A_c_stencil[cidx, slot] = 0.0

    @wp.kernel(enable_backward=False)
    def restrict_vec6_pressure_kernel(
        x: wp.array[vec6],
        block_start: wp.array[int],
        block_end: wp.array[int],
        sorted_fine: wp.array[int],
        r_coarse: wp.array[float],
    ):
        """Restrict fine hydrostatic pressure residual (vec6[0]) to 2x2x2 coarse NanoVDB blocks: each block sums its fine
        nodes in the order of the stable sort of the block map, done once per map (fixed order, no float atomics:
        bit-identical; a block holds at most 8 cells' strain nodes)."""
        cidx = wp.tid()
        acc = float(0.0)
        for i in range(block_start[cidx], block_end[cidx]):
            acc += x[sorted_fine[i]][0]
        r_coarse[cidx] = acc

    @wp.kernel(enable_backward=False)
    def compute_l1_scale_27pt_kernel(
        coarse_count: wp.array[wp.int32],
        A_c_stencil: wp.array2d[float],
        l1_scale: wp.array[float],
    ):
        """Compute exact Gershgorin L1 row norm s_i = sum_j |A_c[i, j]| guaranteeing 0 <= S_c^-1 A_c <= 1."""
        cidx = wp.tid()
        if coarse_count[cidx] <= 0 or A_c_stencil[cidx, 13] <= 1.0e-18:
            l1_scale[cidx] = 0.0
            return
        s = float(0.0)
        for slot in range(27):
            s += wp.abs(A_c_stencil[cidx, slot])
        l1_scale[cidx] = s

    @wp.kernel(enable_backward=False)
    def cheb_init_kernel(
        r_coarse: wp.array[float],
        l1_scale: wp.array[float],
        omega: float,
        e_out: wp.array[float],
    ):
        """First Chebyshev step from e_0 = 0: e_1 = omega * S_c^-1 r_c (zero stencil reads)."""
        cidx = wp.tid()
        s = l1_scale[cidx]
        e_out[cidx] = (omega * r_coarse[cidx] / s) if s > 1.0e-18 else 0.0

    @wp.kernel(enable_backward=False)
    def cheb_step_27pt_kernel(
        r_coarse: wp.array[float],
        l1_scale: wp.array[float],
        A_c_stencil: wp.array2d[float],
        e_in: wp.array[float],
        cnx: int,
        cny: int,
        cnz: int,
        omega: float,
        e_out: wp.array[float],
    ):
        """Coalesced 100%-occupancy Chebyshev polynomial step e_out = e_in + omega * S_c^-1 (r - A_c e_in)."""
        ci, cj, ck = wp.tid()
        cidx = _cidx3(ci, cj, ck, cny, cnz)
        s = l1_scale[cidx]
        if s <= 1.0e-18:
            e_out[cidx] = 0.0
            return
        Ae = float(0.0)
        for di in range(-1, 2):
            ni = ci + di
            if ni < 0 or ni >= cnx:
                continue
            for dj in range(-1, 2):
                nj = cj + dj
                if nj < 0 or nj >= cny:
                    continue
                for dk in range(-1, 2):
                    nk = ck + dk
                    if nk < 0 or nk >= cnz:
                        continue
                    slot = ((di + 1) * 3 + (dj + 1)) * 3 + (dk + 1)
                    a_ij = A_c_stencil[cidx, slot]
                    if a_ij != 0.0:
                        nidx = _cidx3(ni, nj, nk, cny, cnz)
                        Ae += a_ij * e_in[nidx]
        e_out[cidx] = e_in[cidx] + omega * (r_coarse[cidx] - Ae) / s

    @wp.kernel(enable_backward=False)
    def prolongate_vec6_pressure_add_kernel(
        fine_to_coarse: wp.array[wp.int32],
        e_coarse: wp.array[float],
        scale: float,
        z: wp.array[vec6],
    ):
        """Transpose prolongation adding coarse pressure correction to vec6[0] (ZERO atomicAdd)."""
        tau_i = wp.tid()
        cidx = fine_to_coarse[tau_i]
        if cidx >= 0:
            ec = e_coarse[cidx]
            if ec != 0.0:
                cur = z[tau_i]
                cur[0] = cur[0] + scale * ec
                z[tau_i] = cur

    _DELASSUS_CV_KERNELS = {
        "bounds": ijk_bounds_kernel,
        "build_map": build_coarse_delassus_map_kernel,
        "fill_probe": fill_probe_color27_kernel,
        "store_probe": store_galerkin_probe_27_kernel,
        "l1_scale": compute_l1_scale_27pt_kernel,
        "restrict": restrict_vec6_pressure_kernel,
        "cheb_init": cheb_init_kernel,
        "cheb_step": cheb_step_27pt_kernel,
        "prolongate": prolongate_vec6_pressure_add_kernel,
    }
    return _DELASSUS_CV_KERNELS


class CoarseVoxelDelassusPreconditioner:
    """Exact-Galerkin SPD 2-Level NanoVDB Coarse-Voxel Preconditioner for SolverImplicitMPM.

    Extracts the EXACT 27-point Galerkin coarse hydrostatic operator ``A_c = P^T (B M^{-1} B^T + C) P``
    directly on native ``2x2x2`` balanced interior NanoVDB voxel blocks via 27-color probing
    (zero approximation, dimensionless inertial-scale mask excluding empty halo and outlier
    surface cells), then applies a 100%-occupancy coalesced SPD L1-Chebyshev polynomial smoother
    (using the exact Gershgorin bound ``0 <= S_c^{-1/2} A_c S_c^{-1/2} <= I``) inside
    ``wp.optim.linear.cr`` / ``cg`` (100% CUDA-Graph safe, zero host syncs during solve).
    """

    def __init__(
        self,
        cell_ijk: Any,
        n_strain: int,
        nodes_per_cell: int,
        matvec_fn: Any,
        delassus_diagonal: Any,
        delassus_scale: Any,
        *,
        environment_offsets: Any = None,
        coarse_weight: float = 0.8,
        coarse_iters: int = 1,
        temporary_store: Any = None,
        device: Any = None,
        max_coarse_voxels: int = 500_000,
    ) -> None:
        import warp as wp
        import warp.fem as fem
        from .rheology_solver_kernels import vec6

        self.active = False
        self.device = device
        self.n_strain = int(n_strain)
        self.coarse_weight = float(coarse_weight)
        self.coarse_iters = max(1, int(coarse_iters))
        self._temps: list[Any] = []

        if (
            cell_ijk is None
            or delassus_diagonal is None
            or delassus_scale is None
            or self.n_strain <= 0
            or device is None
            or device.is_capturing
        ):
            return
        n_cells = int(cell_ijk.shape[0])
        if n_cells < 8:
            return

        self.k = _get_delassus_cv_kernels()
        npc = max(1, int(nodes_per_cell))

        min_dev = wp.array(np.array([2**30, 2**30, 2**30], dtype=np.int32), dtype=wp.int32, device=device)
        max_dev = wp.array(np.array([-(2**30), -(2**30), -(2**30)], dtype=np.int32), dtype=wp.int32, device=device)
        wp.launch(self.k["bounds"], dim=n_cells, inputs=[cell_ijk, n_cells, min_dev, max_dev], device=device)
        ijk_min = min_dev.numpy()
        ijk_max = max_dev.numpy()

        ci_min, cj_min, ck_min = int(ijk_min[0]) >> 1, int(ijk_min[1]) >> 1, int(ijk_min[2]) >> 1
        ci_max, cj_max, ck_max = int(ijk_max[0]) >> 1, int(ijk_max[1]) >> 1, int(ijk_max[2]) >> 1
        self.cnx = ci_max - ci_min + 1
        self.cny = cj_max - cj_min + 1
        self.cnz = ck_max - ck_min + 1
        n_coarse = self.cnx * self.cny * self.cnz
        if n_coarse < 2 or n_coarse > int(max_coarse_voxels):
            return

        def _alloc(shape, dtype):
            if temporary_store is not None:
                arr = fem.borrow_temporary(temporary_store, shape=shape, dtype=dtype, device=device)
                self._temps.append(arr)
                return arr
            return wp.zeros(shape, dtype=dtype, device=device)

        self.n_coarse = n_coarse
        self.fine_to_coarse = _alloc(self.n_strain, wp.int32)
        self.coarse_count = _alloc(n_coarse, wp.int32)
        self.A_c_stencil = _alloc((n_coarse, 27), float)
        self.l1_scale = _alloc(n_coarse, float)
        self.r_coarse = _alloc(n_coarse, float)
        self.e_coarse = _alloc(n_coarse, float)
        self.e_coarse_tmp = _alloc(n_coarse, float)

        env_off = (
            environment_offsets
            if environment_offsets is not None
            else wp.zeros(0, dtype=int, device=device)
        )
        self.coarse_count.zero_()
        self.A_c_stencil.zero_()
        wp.launch(
            self.k["build_map"],
            dim=self.n_strain,
            inputs=[
                cell_ijk,
                n_cells,
                npc,
                ci_min,
                cj_min,
                ck_min,
                self.cnx,
                self.cny,
                self.cnz,
                delassus_diagonal,
                delassus_scale,
                env_off,
                self.fine_to_coarse,
                self.coarse_count,
            ],
            device=device,
        )

        # Restriction P^T: fixed-order per-block sums over the fine nodes, sorted once per map (deterministic)
        from .segmented_sum import SegmentedSum

        self._restrict_sum = SegmentedSum(float, self.n_strain, n_coarse, device=device)
        self._restrict_sum.prepare(self.fine_to_coarse, n_coarse, self.n_strain)

        # Extract EXACT 27-point Galerkin coarse matrix A_c = P^T A P in 27 parallel probes!
        probe_temps: list[Any] = []

        def _alloc_probe(shape, dtype):
            if temporary_store is not None:
                arr = fem.borrow_temporary(temporary_store, shape=shape, dtype=dtype, device=device)
                probe_temps.append(arr)
                return arr
            return wp.zeros(shape, dtype=dtype, device=device)

        try:
            x_probe = _alloc_probe(self.n_strain, vec6)
            y_zero = _alloc_probe(self.n_strain, vec6)
            y_probe = _alloc_probe(self.n_strain, vec6)
            y_zero.zero_()
            for px in range(3):
                for py in range(3):
                    for pz in range(3):
                        wp.launch(
                            self.k["fill_probe"],
                            dim=self.n_strain,
                            inputs=[self.fine_to_coarse, self.cny, self.cnz, px, py, pz, x_probe],
                            device=device,
                        )
                        matvec_fn(x_probe, y_zero, y_probe, 1.0, 0.0)
                        self._restrict(y_probe)
                        wp.launch(
                            self.k["store_probe"],
                            dim=(self.cnx, self.cny, self.cnz),
                            inputs=[
                                self.r_coarse,
                                self.coarse_count,
                                self.cnx,
                                self.cny,
                                self.cnz,
                                px,
                                py,
                                pz,
                                self.A_c_stencil,
                            ],
                            device=device,
                        )
        finally:
            for t in probe_temps:
                t.release()

        wp.launch(
            self.k["l1_scale"],
            dim=n_coarse,
            inputs=[self.coarse_count, self.A_c_stencil, self.l1_scale],
            device=device,
        )

        # Precompute SPD Chebyshev polynomial steps on [a, b] = [0.04, 1.0] (strictly SPD for all 0 < S_c^-1 A_c <= 1)
        deg = max(2, 2 + 2 * self.coarse_iters)
        lo, hi = 0.04, 1.0
        roots = [0.5 * (hi + lo) + 0.5 * (hi - lo) * float(np.cos((2 * m + 1) * np.pi / (2 * deg))) for m in range(deg)]
        # Interleave outer-inner roots to minimize intermediate FP32 amplification
        ordered: list[float] = []
        i_l, i_r = 0, deg - 1
        while i_l <= i_r:
            ordered.append(roots[i_l])
            if i_l != i_r:
                ordered.append(roots[i_r])
            i_l += 1
            i_r -= 1
        self._cheb_omegas = [1.0 / r for r in ordered]
        self.active = True

    def apply_precond(
        self,
        delassus_diagonal: Any,
        delassus_rotation: Any,
        x: Any,
        y: Any,
        z: Any,
        alpha: float,
        beta: float,
    ) -> None:
        """Apply ``z = alpha * (W_jac + w_c P M_Cheb(A_c) P^T) x + beta * y`` (ZERO host syncs)."""
        import warp as wp
        from .rheology_solver_kernels import jacobi_preconditioner

        wp.launch(
            kernel=jacobi_preconditioner,
            dim=self.n_strain,
            inputs=[delassus_diagonal, delassus_rotation, x, y, z, alpha, beta],
            device=self.device,
        )
        if not self.active or self.coarse_weight <= 0.0:
            return

        self._restrict(x)
        # Coalesced 100%-occupancy SPD Chebyshev polynomial smoother on S_c^-1 A_c in (0, 1]
        e_cur = self.e_coarse
        e_nxt = self.e_coarse_tmp
        wp.launch(
            self.k["cheb_init"],
            dim=self.n_coarse,
            inputs=[self.r_coarse, self.l1_scale, self._cheb_omegas[0], e_cur],
            device=self.device,
        )
        for omega in self._cheb_omegas[1:]:
            wp.launch(
                self.k["cheb_step"],
                dim=(self.cnx, self.cny, self.cnz),
                inputs=[
                    self.r_coarse,
                    self.l1_scale,
                    self.A_c_stencil,
                    e_cur,
                    self.cnx,
                    self.cny,
                    self.cnz,
                    omega,
                    e_nxt,
                ],
                device=self.device,
            )
            e_cur, e_nxt = e_nxt, e_cur
        wp.launch(
            self.k["prolongate"],
            dim=self.n_strain,
            inputs=[self.fine_to_coarse, e_cur, float(alpha) * self.coarse_weight, z],
            device=self.device,
        )

    def _restrict(self, x: Any) -> None:
        """``r_coarse = P^T x[:, 0]`` (fixed-order sum over the sorted fine nodes of each coarse block, one launch)."""
        import warp as wp

        s = self._restrict_sum
        wp.launch(
            self.k["restrict"],
            dim=self.n_coarse,
            inputs=[x, s.start, s.end, s.sort_index],
            outputs=[self.r_coarse],
            device=self.device,
        )

    def release(self) -> None:
        for t in self._temps:
            t.release()
        self._temps.clear()
        self.active = False
