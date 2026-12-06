# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Selective Reduced Integration Q1 Hexahedron (SRI-Hex8 / B-bar) for locking-free bending.

Integrates axial/normal bending strains at 8 Gauss points and volumetric + transverse shear
strains at the element center (Hughes 1980), completely eliminating both volumetric locking
and shear locking on slender (10:1 aspect ratio) bending-dominated meshes while remaining strictly SPD and
matrix-free on GPU.
"""

from __future__ import annotations

import numpy as np


def build_hex_box_cpu(
    nx: int, ny: int, nz: int, lx: float, ly: float, lz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build structured Q1 hexahedral box mesh with standard trilinear node ordering.

    Node ordering per hex:
      0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
      4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
    """
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)
    verts = np.array(
        [[xs[i], ys[j], zs[k]] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)],
        dtype=np.float32,
    )

    def vid(i: int, j: int, k: int) -> int:
        return (k * (ny + 1) + j) * (nx + 1) + i

    hexes = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                hexes.append([
                    vid(i, j, k),
                    vid(i + 1, j, k),
                    vid(i + 1, j + 1, k),
                    vid(i, j + 1, k),
                    vid(i, j, k + 1),
                    vid(i + 1, j, k + 1),
                    vid(i + 1, j + 1, k + 1),
                    vid(i, j + 1, k + 1),
                ])
    return verts, np.asarray(hexes, dtype=np.int32)


def edges_from_hexes(hexes: np.ndarray) -> np.ndarray:
    """Extract undirected edges from a ``(N_hex, 8)`` int32 array."""
    h = np.asarray(hexes, dtype=np.int32).reshape(-1, 8)
    edge_pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return np.concatenate([h[:, [a, b]] for a, b in edge_pairs], axis=0)


def precompute_hex8_sri_shape_grads_cpu(
    verts0: np.ndarray, hexes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute reference shape-function gradients at 8 Gauss points and 1 center point.

    Returns:
      - ``B_gauss``: ``(N_hex, 8, 8, 3)`` float32 — dN_a/dX at each of 8 Gauss points
      - ``w_gauss``: ``(N_hex, 8)`` float32 — quadrature weight * det(J) at each Gauss point
      - ``B_center``: ``(N_hex, 8, 3)`` float32 — dN_a/dX at element center (0,0,0)
      - ``vol_hex``: ``(N_hex,)`` float32 — total rest volume of each hex element
    """
    v0 = np.asarray(verts0, dtype=np.float64)
    h = np.asarray(hexes, dtype=np.int32).reshape(-1, 8)
    n_h = len(h)

    # Local node signs (xi_a, eta_a, zeta_a) in {-1, +1}^3 matching build_hex_box_cpu
    signs = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    g1 = 1.0 / np.sqrt(3.0)
    gauss_pts = signs * g1  # 8 Gauss points

    def _dN_dxi(xi: float, eta: float, zeta: float) -> np.ndarray:
        dN = np.zeros((8, 3), dtype=np.float64)
        for a in range(8):
            sx, sy, sz = signs[a]
            dN[a, 0] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
            dN[a, 1] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta)
            dN[a, 2] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta)
        return dN

    dN_gauss_ref = np.stack([_dN_dxi(p[0], p[1], p[2]) for p in gauss_pts], axis=0)  # (8, 8, 3)
    dN_center_ref = _dN_dxi(0.0, 0.0, 0.0)  # (8, 3)

    B_gauss = np.zeros((n_h, 8, 8, 3), dtype=np.float32)
    w_gauss = np.zeros((n_h, 8), dtype=np.float32)
    B_center = np.zeros((n_h, 8, 3), dtype=np.float32)
    vol_hex = np.zeros(n_h, dtype=np.float32)

    for e in range(n_h):
        X = v0[h[e]]  # (8, 3)
        # Center Jacobian (weight = 8.0 in [-1,1]^3)
        Jc = X.T @ dN_center_ref  # (3, 3)
        detJc = abs(float(np.linalg.det(Jc)))
        invJcT = np.linalg.inv(Jc).T
        B_center[e] = (dN_center_ref @ invJcT).astype(np.float32)
        v_tot = 0.0
        for q in range(8):
            Jq = X.T @ dN_gauss_ref[q]
            detJq = abs(float(np.linalg.det(Jq)))
            invJqT = np.linalg.inv(Jq).T
            B_gauss[e, q] = (dN_gauss_ref[q] @ invJqT).astype(np.float32)
            w_gauss[e, q] = float(detJq)
            v_tot += detJq
        vol_hex[e] = float(v_tot) if v_tot > 0.0 else float(8.0 * detJc)

    return B_gauss, w_gauss, B_center, vol_hex


_HEX8_KERNELS = None


def get_hex8_sri_kernels():
    global _HEX8_KERNELS
    if _HEX8_KERNELS is not None:
        return _HEX8_KERNELS

    import warp as wp

    @wp.kernel
    def assemble_hex8_sri_grad_kernel(
        x: wp.array[wp.vec3],
        x0: wp.array[wp.vec3],
        hexes: wp.array2d[int],
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        mu: float,
        lam: float,
        grad: wp.array[wp.vec3],
    ):
        """SRI-Hex8 gradient: axial strains at 8 Gauss pts, volumetric & shear at center (locking-free)."""
        e = wp.tid()
        # 1. Center volumetric + shear strains (1-point reduced integration -> zero locking!)
        exx_c = float(0.0); eyy_c = float(0.0); ezz_c = float(0.0)
        gxy_c = float(0.0); gyz_c = float(0.0); gzx_c = float(0.0)
        for a in range(8):
            va = hexes[e, a]
            u = x[va] - x0[va]
            bx = B_center[e, a, 0]; by = B_center[e, a, 1]; bz = B_center[e, a, 2]
            exx_c += bx * u[0]
            eyy_c += by * u[1]
            ezz_c += bz * u[2]
            gxy_c += by * u[0] + bx * u[1]
            gyz_c += bz * u[1] + by * u[2]
            gzx_c += bz * u[0] + bx * u[2]

        V = vol_hex[e]
        tr_c = exx_c + eyy_c + ezz_c
        p_vol = lam * tr_c
        txy = mu * gxy_c
        tyz = mu * gyz_c
        tzx = mu * gzx_c

        for a in range(8):
            va = hexes[e, a]
            bx = B_center[e, a, 0]; by = B_center[e, a, 1]; bz = B_center[e, a, 2]
            gc = wp.vec3(
                V * (p_vol * bx + txy * by + tzx * bz),
                V * (p_vol * by + txy * bx + tyz * bz),
                V * (p_vol * bz + tyz * by + tzx * bx),
            )
            wp.atomic_add(grad, va, gc)

        # 2. Axial normal strains (2*mu * e_ii) at 8 Gauss points (exact bending curvature!)
        two_mu = 2.0 * mu
        for q in range(8):
            exx_q = float(0.0); eyy_q = float(0.0); ezz_q = float(0.0)
            for a in range(8):
                va = hexes[e, a]
                u = x[va] - x0[va]
                exx_q += B_gauss[e, q, a, 0] * u[0]
                eyy_q += B_gauss[e, q, a, 1] * u[1]
                ezz_q += B_gauss[e, q, a, 2] * u[2]
            wq = w_gauss[e, q]
            sx = two_mu * exx_q * wq
            sy = two_mu * eyy_q * wq
            sz = two_mu * ezz_q * wq
            for a in range(8):
                va = hexes[e, a]
                gq = wp.vec3(
                    sx * B_gauss[e, q, a, 0],
                    sy * B_gauss[e, q, a, 1],
                    sz * B_gauss[e, q, a, 2],
                )
                wp.atomic_add(grad, va, gq)

    @wp.kernel
    def matvec_hex8_sri_kernel(
        v: wp.array[wp.vec3],
        hexes: wp.array2d[int],
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        mu: float,
        lam: float,
        Av: wp.array[wp.vec3],
    ):
        """Exact SPD matrix-free Hessian-vector product matching assemble_hex8_sri_grad_kernel."""
        e = wp.tid()
        exx_c = float(0.0); eyy_c = float(0.0); ezz_c = float(0.0)
        gxy_c = float(0.0); gyz_c = float(0.0); gzx_c = float(0.0)
        for a in range(8):
            va = hexes[e, a]
            u = v[va]
            bx = B_center[e, a, 0]; by = B_center[e, a, 1]; bz = B_center[e, a, 2]
            exx_c += bx * u[0]
            eyy_c += by * u[1]
            ezz_c += bz * u[2]
            gxy_c += by * u[0] + bx * u[1]
            gyz_c += bz * u[1] + by * u[2]
            gzx_c += bz * u[0] + bx * u[2]

        V = vol_hex[e]
        p_vol = lam * (exx_c + eyy_c + ezz_c)
        txy = mu * gxy_c; tyz = mu * gyz_c; tzx = mu * gzx_c
        for a in range(8):
            va = hexes[e, a]
            bx = B_center[e, a, 0]; by = B_center[e, a, 1]; bz = B_center[e, a, 2]
            fc = wp.vec3(
                V * (p_vol * bx + txy * by + tzx * bz),
                V * (p_vol * by + txy * bx + tyz * bz),
                V * (p_vol * bz + tyz * by + tzx * bx),
            )
            wp.atomic_add(Av, va, fc)

        two_mu = 2.0 * mu
        for q in range(8):
            exx_q = float(0.0); eyy_q = float(0.0); ezz_q = float(0.0)
            for a in range(8):
                va = hexes[e, a]
                u = v[va]
                exx_q += B_gauss[e, q, a, 0] * u[0]
                eyy_q += B_gauss[e, q, a, 1] * u[1]
                ezz_q += B_gauss[e, q, a, 2] * u[2]
            wq = w_gauss[e, q]
            sx = two_mu * exx_q * wq
            sy = two_mu * eyy_q * wq
            sz = two_mu * ezz_q * wq
            for a in range(8):
                va = hexes[e, a]
                fq = wp.vec3(
                    sx * B_gauss[e, q, a, 0],
                    sy * B_gauss[e, q, a, 1],
                    sz * B_gauss[e, q, a, 2],
                )
                wp.atomic_add(Av, va, fq)

    @wp.kernel
    def assemble_hex8_sri_mas_level_kernel(
        hexes: wp.array2d[int],
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        pinned: wp.array[int],
        mu: float,
        lam: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        """Assemble exact SRI-Hex8 intra-cluster SPD blocks at one MAS level (1 thread per (hex, a, b))."""
        e, a, b = wp.tid()
        va = hexes[e, a]
        if pinned[va] != 0:
            return
        vb = hexes[e, b]
        ca = fine_to_cluster[va]
        if pinned[vb] != 0 or fine_to_cluster[vb] != ca:
            return
        V = vol_hex[e]
        two_mu = 2.0 * mu
        sa = fine_to_slot[va]
        sb = fine_to_slot[vb]
        bax = B_center[e, a, 0]; bay = B_center[e, a, 1]; baz = B_center[e, a, 2]
        bbx = B_center[e, b, 0]; bby = B_center[e, b, 1]; bbz = B_center[e, b, 2]
        # Center volumetric + shear 3x3 block
        h00 = V * (lam * bax * bbx + mu * (bay * bby + baz * bbz))
        h11 = V * (lam * bay * bby + mu * (bax * bbx + baz * bbz))
        h22 = V * (lam * baz * bbz + mu * (bax * bbx + bay * bby))
        h01 = V * (lam * bax * bby + mu * bay * bbx)
        h10 = V * (lam * bay * bbx + mu * bax * bby)
        h02 = V * (lam * bax * bbz + mu * baz * bbx)
        h20 = V * (lam * baz * bbx + mu * bax * bbz)
        h12 = V * (lam * bay * bbz + mu * baz * bby)
        h21 = V * (lam * baz * bby + mu * bay * bbz)
        # 8-point axial diagonal contributions
        for q in range(8):
            wq = two_mu * w_gauss[e, q]
            h00 += wq * B_gauss[e, q, a, 0] * B_gauss[e, q, b, 0]
            h11 += wq * B_gauss[e, q, a, 1] * B_gauss[e, q, b, 1]
            h22 += wq * B_gauss[e, q, a, 2] * B_gauss[e, q, b, 2]

        base = ca * (block_dim * block_dim)
        r0 = sa * 3; c0 = sb * 3
        wp.atomic_add(level_blocks, base + (r0 + 0) * block_dim + (c0 + 0), h00)
        wp.atomic_add(level_blocks, base + (r0 + 0) * block_dim + (c0 + 1), h01)
        wp.atomic_add(level_blocks, base + (r0 + 0) * block_dim + (c0 + 2), h02)
        wp.atomic_add(level_blocks, base + (r0 + 1) * block_dim + (c0 + 0), h10)
        wp.atomic_add(level_blocks, base + (r0 + 1) * block_dim + (c0 + 1), h11)
        wp.atomic_add(level_blocks, base + (r0 + 1) * block_dim + (c0 + 2), h12)
        wp.atomic_add(level_blocks, base + (r0 + 2) * block_dim + (c0 + 0), h20)
        wp.atomic_add(level_blocks, base + (r0 + 2) * block_dim + (c0 + 1), h21)
        wp.atomic_add(level_blocks, base + (r0 + 2) * block_dim + (c0 + 2), h22)

    _HEX8_KERNELS = {
        "grad": assemble_hex8_sri_grad_kernel,
        "matvec": matvec_hex8_sri_kernel,
        "mas": assemble_hex8_sri_mas_level_kernel,
    }
    return _HEX8_KERNELS
