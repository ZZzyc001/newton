# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""OGC (Offset Geometric Contact, Chen/Macklin et al., SIGGRAPH 2025) local safety bubbles.

Provides:
  - Smooth C^2 cubic barrier energy, gradient, and SPD Hessian for contact offset d_hat
  - Per-vertex local trust-region safety radius r_i = gamma * max(d_i, d_min)
  - Local displacement clamping (||dx_i|| <= r_i) requiring ZERO global CCD line search
  - Hotspot ratio telemetry eta = max_i (||dx_i|| / r_i) for multi-rate SolverCoupledN
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OGCContactConfig:
    """Configuration for Offset Geometric Contact local safety bubbles."""

    enabled: bool = True
    floor_z: float = 0.0
    d_hat: float = 0.005  # contact activation offset [m]
    stiffness: float = 5000.0  # cubic barrier stiffness [N]
    safety_gamma: float = 0.45  # trust-region fraction of clearance (0 < gamma < 0.5)
    min_clearance: float = 1.0e-4  # floor clamp for safety radius [m]


def eval_ogc_cubic_barrier_cpu(d: float, d_hat: float, stiffness: float) -> tuple[float, float, float]:
    """Pure-Python C^2 cubic OGC barrier (energy, dE/dd, d2E/dd2) for unit testing."""
    if d >= d_hat:
        return 0.0, 0.0, 0.0
    s = (d_hat - d) / d_hat
    energy = (stiffness * d_hat / 3.0) * (s ** 3)
    grad = -stiffness * (s ** 2)
    hess = (2.0 * stiffness / d_hat) * s
    return energy, grad, hess


_OGC_KERNELS = None


def get_ogc_kernels():
    global _OGC_KERNELS
    if _OGC_KERNELS is not None:
        return _OGC_KERNELS

    import warp as wp

    @wp.kernel
    def add_inertia_and_ogc_floor_kernel(
        x: wp.array[wp.vec3],
        x_tilde: wp.array[wp.vec3],
        mass: wp.array[float],
        pinned: wp.array[int],
        f_ext: wp.array[wp.vec3],
        inv_h2: float,
        use_floor: int,
        floor_z: float,
        d_hat: float,
        k_ogc: float,
        gamma: float,
        min_clear: float,
        grad: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
        safety_r: wp.array[float],
    ):
        """Add backward-Euler inertia, external forces, and OGC C^2 floor barrier."""
        i = wp.tid()
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        if pinned[i] != 0:
            grad[i] = wp.vec3(0.0)
            nodal_diag[i] = wp.mat33(0.0)
            safety_r[i] = 0.0
            return

        mi = mass[i]
        g = grad[i] + (mi * inv_h2) * (x[i] - x_tilde[i]) - f_ext[i]
        D = (mi * inv_h2) * I3

        r_safe = 1.0e6
        if use_floor != 0:
            d = x[i][2] - floor_z
            r_safe = gamma * wp.max(d, min_clear)
            if d < d_hat:
                s = (d_hat - d) / d_hat
                g = g + wp.vec3(0.0, 0.0, -k_ogc * s * s)
                D = D + wp.mat33(
                    0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0,
                    0.0, 0.0, (2.0 * k_ogc * s) / d_hat,
                )

        grad[i] = g
        nodal_diag[i] = D
        safety_r[i] = r_safe

    @wp.kernel
    def matvec_inertia_and_ogc_floor_kernel(
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        mass: wp.array[float],
        pinned: wp.array[int],
        inv_h2: float,
        use_floor: int,
        floor_z: float,
        d_hat: float,
        k_ogc: float,
        Av: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            Av[i] = wp.vec3(0.0)
            return
        res = Av[i] + (mass[i] * inv_h2) * v[i]
        if use_floor != 0:
            d = x[i][2] - floor_z
            if d < d_hat:
                s = (d_hat - d) / d_hat
                res = res + wp.vec3(0.0, 0.0, ((2.0 * k_ogc * s) / d_hat) * v[i][2])
        Av[i] = res

    @wp.kernel
    def ogc_clamped_update_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        pinned: wp.array[int],
        safety_r: wp.array[float],
        alpha: float,
        out_hotspot_ratio: wp.array[float],
    ):
        """Apply Newton step clamped to each vertex's local OGC safety bubble r_i."""
        i = wp.tid()
        if pinned[i] != 0:
            return
        step = alpha * dx[i]
        nrm = wp.length(step)
        rmax = safety_r[i]
        if rmax < 1.0e5 and rmax > 1.0e-12:
            wp.atomic_max(out_hotspot_ratio, 0, nrm / rmax)
        if nrm > rmax and nrm > 1.0e-12:
            step = step * (rmax / nrm)
        x[i] = x[i] + step

    _OGC_KERNELS = {
        "add_inertia_ogc": add_inertia_and_ogc_floor_kernel,
        "matvec_inertia_ogc": matvec_inertia_and_ogc_floor_kernel,
        "clamped_update": ogc_clamped_update_kernel,
    }
    return _OGC_KERNELS
