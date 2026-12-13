# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Selective Reduced Integration Q1 Hexahedron (SRI-Hex8 / B-bar) for locking-free bending.

Integrates axial/normal bending strains at 8 Gauss points and volumetric + transverse shear
strains at the element center (Hughes 1980), completely eliminating both volumetric locking
and shear locking on slender (10:1 aspect ratio) bending-dominated meshes while remaining strictly SPD and
matrix-free on GPU.

Two formulations share the split: the legacy small-strain element (``u = x - x0``, exact linear) and the
geometrically exact total-Lagrangian element (Green strain ``E = (F^T F - I) / 2``, 2nd Piola-Kirchhoff stress,
PSD-clamped geometric stiffness), which is rotation invariant and agrees with the small-strain element to
first order in ``|grad u|``.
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


#: Neighbours of each hex corner along its three edges (local xi, eta, zeta directions), ordered so every corner edge
#: triple is right-handed for the node ordering of :func:`build_hex_box_cpu` (mirrored by the device guard).
HEX_CORNER_EDGES = ((1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7), (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3))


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
        Jc = X.T @ dN_center_ref  # (3, 3): J_ij = dX_i / dxi_j
        detJc = abs(float(np.linalg.det(Jc)))
        # dN/dX = J^-T dN/dxi, i.e. row-wise dN (8, 3) @ J^-1 (exact for rotated / sheared elements too)
        B_center[e] = (dN_center_ref @ np.linalg.inv(Jc)).astype(np.float32)
        v_tot = 0.0
        for q in range(8):
            Jq = X.T @ dN_gauss_ref[q]
            detJq = abs(float(np.linalg.det(Jq)))
            B_gauss[e, q] = (dN_gauss_ref[q] @ np.linalg.inv(Jq)).astype(np.float32)
            w_gauss[e, q] = float(detJq)
            v_tot += detJq
        vol_hex[e] = float(v_tot) if v_tot > 0.0 else float(8.0 * detJc)

    return B_gauss, w_gauss, B_center, vol_hex


def precompute_hex8_frames_cpu(
    verts0: np.ndarray, hexes: np.ndarray, B_gauss: np.ndarray, B_center: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Element frames for the total-Lagrangian SRI split: ``R_e`` = polar factor of the center Jacobian
    (natural axes of the reference element) and the shape gradients expressed in that frame (``R_e^T B``).

    The SRI split integrates normal strains at Gauss points and shear at the center *in the element axes*;
    splitting in global axes would admit spurious (hourglass) modes for hexes whose reference geometry is
    rotated. Axis-aligned hexes get ``R_e = I`` and unchanged gradients.
    """
    v0 = np.asarray(verts0, dtype=np.float64)
    h = np.asarray(hexes, dtype=np.int32).reshape(-1, 8)
    signs = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float64)
    dN_c = 0.125 * signs  # dN_a / dxi at the element center
    R = np.zeros((len(h), 3, 3), dtype=np.float64)
    for e in range(len(h)):
        J = v0[h[e]].T @ dN_c  # dX / dxi
        U, _s, Vt = np.linalg.svd(J)
        Re = U @ Vt
        if np.linalg.det(Re) < 0.0:
            U[:, -1] = -U[:, -1]
            Re = U @ Vt
        R[e] = Re
    Bg = np.einsum("eqak,ekj->eqaj", np.asarray(B_gauss, dtype=np.float64), R)
    Bc = np.einsum("eak,ekj->eaj", np.asarray(B_center, dtype=np.float64), R)
    return R.astype(np.float32), Bg.astype(np.float32), Bc.astype(np.float32)


def _psd_sym3(S: np.ndarray) -> np.ndarray:
    """Project a symmetric 3x3 matrix onto the PSD cone (eigenvalues clamped at zero)."""
    w, Q = np.linalg.eigh(0.5 * (S + S.T))
    return (Q * np.maximum(w, 0.0)) @ Q.T


def _tl_point_terms(F: np.ndarray, mu: float, lam: float, gauss: bool):
    """2nd Piola-Kirchhoff stress of one SRI integration point (normal part at Gauss points, volumetric +
    shear part at the center) and the material operator ``dS(dE)``."""
    E = 0.5 * (F.T @ F - np.eye(3))
    if gauss:
        S = np.diag(2.0 * mu * np.diag(E))
        energy = mu * float(np.sum(np.diag(E) ** 2))

        def dS(dE):
            return np.diag(2.0 * mu * np.diag(dE))

    else:
        off = E - np.diag(np.diag(E))
        S = lam * np.trace(E) * np.eye(3) + 2.0 * mu * off
        energy = 0.5 * lam * float(np.trace(E)) ** 2 + mu * float(np.sum(off * off))

        def dS(dE):
            doff = dE - np.diag(np.diag(dE))
            return lam * np.trace(dE) * np.eye(3) + 2.0 * mu * doff

    return E, S, energy, dS


def eval_hex8_tl_cpu(
    x: np.ndarray,
    X: np.ndarray,
    B_gauss: np.ndarray,
    w_gauss: np.ndarray,
    B_center: np.ndarray,
    vol: float,
    mu: float,
    lam: float,
    R: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """NumPy twin of the total-Lagrangian SRI-Hex8 kernels for one element.

    ``F = I + sum_a u_a (x) B_a``, ``E = (F^T F - I) / 2``. Normal Green strains are integrated at the 8 Gauss
    points (``W_q = mu sum_i E_ii^2``), volumetric + shear strains at the center
    (``W_c = lam/2 (tr E)^2 + 2 mu sum_{i<j} E_ij^2``): the same split as the small-strain element, to which
    it reduces to first order in ``|grad u|``. Returns ``(energy, grad[8, 3], tangent[24, 24])`` where the
    tangent is the PSD Gauss-Newton form ``dF S+ + F C:sym(F^T dF)`` used by the GPU mat-vec / MAS kernels.
    With an element frame ``R`` (:func:`precompute_hex8_frames_cpu`) the split is taken in the element axes:
    ``F~ = R + sum_a u_a (x) R^T B_a`` (pass the global ``B``; they are rotated here).
    """
    x = np.asarray(x, dtype=np.float64).reshape(8, 3)
    X = np.asarray(X, dtype=np.float64).reshape(8, 3)
    u = x - X
    Rm = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
    energy = 0.0
    grad = np.zeros((8, 3), dtype=np.float64)
    H = np.zeros((24, 24), dtype=np.float64)
    pts = [(np.asarray(B_gauss[q], dtype=np.float64) @ Rm, float(w_gauss[q]), True) for q in range(8)]
    pts.append((np.asarray(B_center, dtype=np.float64) @ Rm, float(vol), False))
    for B, w, gauss in pts:
        F = Rm + u.T @ B
        _E, S, e_pt, dS = _tl_point_terms(F, mu, lam, gauss)
        energy += w * e_pt
        P = F @ S
        grad += w * (B @ P.T)
        Sp = _psd_sym3(S)
        for b in range(8):
            for m in range(3):
                dF = np.zeros((3, 3))
                dF[m, :] = B[b]
                dE = 0.5 * (F.T @ dF + dF.T @ F)
                dP = dF @ Sp + F @ dS(dE)
                H[:, 3 * b + m] += w * (B @ dP.T).reshape(-1)
    return float(energy), grad, H


def eval_hex8_small_strain_cpu(
    x: np.ndarray,
    X: np.ndarray,
    B_gauss: np.ndarray,
    w_gauss: np.ndarray,
    B_center: np.ndarray,
    vol: float,
    mu: float,
    lam: float,
) -> tuple[float, np.ndarray]:
    """NumPy twin of the legacy small-strain SRI-Hex8 kernels (energy, grad[8, 3]) for comparisons."""
    u = np.asarray(x, dtype=np.float64).reshape(8, 3) - np.asarray(X, dtype=np.float64).reshape(8, 3)
    energy = 0.0
    grad = np.zeros((8, 3))
    for q in range(8):
        B = np.asarray(B_gauss[q], dtype=np.float64)
        eps = np.diag(u.T @ B)
        energy += float(w_gauss[q]) * mu * float(np.sum(eps ** 2))
        grad += float(w_gauss[q]) * B * (2.0 * mu * eps)[None, :]
    Bc = np.asarray(B_center, dtype=np.float64)
    Gu = u.T @ Bc
    eps_c = 0.5 * (Gu + Gu.T)
    off = eps_c - np.diag(np.diag(eps_c))
    energy += float(vol) * (0.5 * lam * float(np.trace(eps_c)) ** 2 + mu * float(np.sum(off * off)))
    sig = lam * np.trace(eps_c) * np.eye(3) + 2.0 * mu * off
    grad += float(vol) * (Bc @ sig)
    return float(energy), grad


_HEX8_KERNELS = None


def get_hex8_sri_kernels():
    global _HEX8_KERNELS
    if _HEX8_KERNELS is not None:
        return _HEX8_KERNELS

    import warp as wp

    # With postponed annotations Warp resolves parameter types from the function globals + closure:
    # bind wp module-wide so functions whose body does not reference wp still resolve their annotations.
    globals()["wp"] = wp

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


    @wp.func
    def _cof3(A: wp.mat33) -> wp.mat33:
        c0 = wp.vec3(A[0, 0], A[1, 0], A[2, 0])
        c1 = wp.vec3(A[0, 1], A[1, 1], A[2, 1])
        c2 = wp.vec3(A[0, 2], A[1, 2], A[2, 2])
        r0 = wp.cross(c1, c2)
        r1 = wp.cross(c2, c0)
        r2 = wp.cross(c0, c1)
        return wp.mat33(r0[0], r1[0], r2[0], r0[1], r1[1], r2[1], r0[2], r1[2], r2[2])

    @wp.func
    def _ddot3(A: wp.mat33, B: wp.mat33) -> float:
        s = float(0.0)
        for i in range(3):
            for j in range(3):
                s += A[i, j] * B[i, j]
        return s

    @wp.func
    def _cubic_eval(c0: float, d1: float, d2: float, d3: float, a: float) -> float:
        return c0 + a * (d1 + a * (d2 + a * d3))

    @wp.func
    def inversion_step_fraction_func(F: wp.mat33, G: wp.mat33, s: float) -> float:
        """Device twin of ``ogc_physics.inversion_step_fraction`` (float32 bisection, 24 halvings)."""
        d0 = wp.determinant(F)
        if d0 <= 0.0:
            return 1.0
        d1 = _ddot3(_cof3(F), G)
        d2 = _ddot3(F, _cof3(G))
        d3 = wp.determinant(G)
        c0 = d0 * (1.0 - s)
        qa = 3.0 * d3
        qb = 2.0 * d2
        qc = d1
        r0 = float(2.0)
        r1 = float(2.0)
        if qa != 0.0:
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0:
                sq = wp.sqrt(disc)
                ra = (-qb - sq) / (2.0 * qa)
                rb = (-qb + sq) / (2.0 * qa)
                r0 = wp.min(ra, rb)
                r1 = wp.max(ra, rb)
        elif qb != 0.0:
            r0 = -qc / qb
        lo = float(0.0)
        result = float(1.0)
        found = int(0)
        for seg in range(3):
            hi = float(1.0)
            if seg == 0:
                hi = r0
            elif seg == 1:
                hi = r1
            if found == 0 and hi > lo and hi <= 1.0:
                if _cubic_eval(c0, d1, d2, d3, hi) < 0.0:
                    a_lo = lo
                    a_hi = hi
                    for _it in range(24):
                        mid = 0.5 * (a_lo + a_hi)
                        if _cubic_eval(c0, d1, d2, d3, mid) >= 0.0:
                            a_lo = mid
                        else:
                            a_hi = mid
                    result = a_lo
                    found = 1
                else:
                    lo = hi
        return result

    # ------------------------------------------------------------------
    # Total-Lagrangian SRI-Hex8 (geometrically exact; per-element materials)
    # ------------------------------------------------------------------

    @wp.func
    def _tl_F(x: wp.array[wp.vec3], x0: wp.array[wp.vec3], hexes: wp.array2d[int], B: wp.array4d[float],
              Bc: wp.array3d[float], R_e: wp.array[wp.mat33], e: int, q: int) -> wp.mat33:
        """Element-frame deformation gradient ``R_e + sum u (x) B~`` at Gauss point ``q < 8`` or the center (``q == 8``)."""
        F = R_e[e]
        for a in range(8):
            va = hexes[e, a]
            u = x[va] - x0[va]
            b = wp.vec3(0.0)
            if q < 8:
                b = wp.vec3(B[e, q, a, 0], B[e, q, a, 1], B[e, q, a, 2])
            else:
                b = wp.vec3(Bc[e, a, 0], Bc[e, a, 1], Bc[e, a, 2])
            F = F + wp.outer(u, b)
        return F

    @wp.func
    def _tl_B(B: wp.array4d[float], Bc: wp.array3d[float], e: int, q: int, a: int) -> wp.vec3:
        if q < 8:
            return wp.vec3(B[e, q, a, 0], B[e, q, a, 1], B[e, q, a, 2])
        return wp.vec3(Bc[e, a, 0], Bc[e, a, 1], Bc[e, a, 2])

    @wp.func
    def _tl_S(F: wp.mat33, mu: float, lam: float, q: int) -> wp.mat33:
        """SRI split 2nd PK stress: normal part at Gauss points, volumetric + shear part at the center."""
        E = 0.5 * (wp.transpose(F) * F - wp.identity(n=3, dtype=float))
        if q < 8:
            return wp.diag(wp.vec3(2.0 * mu * E[0, 0], 2.0 * mu * E[1, 1], 2.0 * mu * E[2, 2]))
        tr = E[0, 0] + E[1, 1] + E[2, 2]
        S = (2.0 * mu) * E
        S[0, 0] = lam * tr
        S[1, 1] = lam * tr
        S[2, 2] = lam * tr
        return S

    @wp.func
    def _tl_dS(dE: wp.mat33, mu: float, lam: float, q: int) -> wp.mat33:
        if q < 8:
            return wp.diag(wp.vec3(2.0 * mu * dE[0, 0], 2.0 * mu * dE[1, 1], 2.0 * mu * dE[2, 2]))
        tr = dE[0, 0] + dE[1, 1] + dE[2, 2]
        S = (2.0 * mu) * dE
        S[0, 0] = lam * tr
        S[1, 1] = lam * tr
        S[2, 2] = lam * tr
        return S

    @wp.func
    def _psd3(S: wp.mat33) -> wp.mat33:
        """PSD projection of a symmetric 3x3 matrix (eigenvalues clamped at zero)."""
        Q, d = wp.eig3(S)
        return Q * wp.diag(wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))) * wp.transpose(Q)

    @wp.func
    def _tl_weight(w_gauss: wp.array2d[float], vol_hex: wp.array[float], e: int, q: int) -> float:
        if q < 8:
            return w_gauss[e, q]
        return vol_hex[e]

    @wp.kernel
    def assemble_hex8_tl_grad_kernel(
        x: wp.array[wp.vec3],
        x0: wp.array[wp.vec3],
        hexes: wp.array2d[int],
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        R_e: wp.array[wp.mat33],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        grad: wp.array[wp.vec3],
    ):
        """Total-Lagrangian SRI-Hex8 internal force ``f_a = sum_pts w F S B_a`` (evaluated at ``x``)."""
        e = wp.tid()
        mu = mu_e[e]
        lam = lam_e[e]
        for q in range(9):
            F = _tl_F(x, x0, hexes, B_gauss, B_center, R_e, e, q)
            P = _tl_weight(w_gauss, vol_hex, e, q) * (F * _tl_S(F, mu, lam, q))
            for a in range(8):
                wp.atomic_add(grad, hexes[e, a], P * _tl_B(B_gauss, B_center, e, q, a))

    @wp.kernel
    def matvec_hex8_tl_kernel(
        x: wp.array[wp.vec3],
        x0: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        hexes: wp.array2d[int],
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        R_e: wp.array[wp.mat33],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        beta_e: wp.array[float],
        a0: float,
        a1: float,
        Av: wp.array[wp.vec3],
    ):
        """PSD tangent product ``(a0 + a1 beta_e) (dF S+ + F C:sym(F^T dF)) B`` of the TL SRI-Hex8 element."""
        e = wp.tid()
        scale = a0 + a1 * beta_e[e]
        if scale == 0.0:
            return
        mu = mu_e[e]
        lam = lam_e[e]
        for q in range(9):
            F = _tl_F(x, x0, hexes, B_gauss, B_center, R_e, e, q)
            dF = wp.mat33(0.0)
            for a in range(8):
                dF = dF + wp.outer(v[hexes[e, a]], _tl_B(B_gauss, B_center, e, q, a))
            S = _tl_S(F, mu, lam, q)
            Sp = wp.mat33(0.0)
            if q == 8:
                Sp = _psd3(S)
            else:
                Sp = wp.diag(wp.vec3(wp.max(S[0, 0], 0.0), wp.max(S[1, 1], 0.0), wp.max(S[2, 2], 0.0)))
            FtdF = wp.transpose(F) * dF
            dE = 0.5 * (FtdF + wp.transpose(FtdF))
            dP = (scale * _tl_weight(w_gauss, vol_hex, e, q)) * (dF * Sp + F * _tl_dS(dE, mu, lam, q))
            for a in range(8):
                wp.atomic_add(Av, hexes[e, a], dP * _tl_B(B_gauss, B_center, e, q, a))

    @wp.kernel
    def assemble_hex8_tl_mas_level_kernel(
        x: wp.array[wp.vec3],
        x0: wp.array[wp.vec3],
        hexes: wp.array2d[int],
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        R_e: wp.array[wp.mat33],
        pinned: wp.array[int],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        beta_e: wp.array[float],
        a0: float,
        a1: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        """Exact intra-cluster 3x3 blocks of the TL SRI-Hex8 PSD tangent (1 thread per (hex, a, b))."""
        e, a, b = wp.tid()
        va = hexes[e, a]
        if pinned[va] != 0:
            return
        vb = hexes[e, b]
        ca = fine_to_cluster[va]
        if pinned[vb] != 0 or fine_to_cluster[vb] != ca:
            return
        scale = a0 + a1 * beta_e[e]
        mu = mu_e[e]
        lam = lam_e[e]
        Hab = wp.mat33(0.0)
        for q in range(9):
            F = _tl_F(x, x0, hexes, B_gauss, B_center, R_e, e, q)
            S = _tl_S(F, mu, lam, q)
            ba = _tl_B(B_gauss, B_center, e, q, a)
            bb = _tl_B(B_gauss, B_center, e, q, b)
            Dab = wp.diag(wp.vec3(ba[0] * bb[0], ba[1] * bb[1], ba[2] * bb[2]))
            w = _tl_weight(w_gauss, vol_hex, e, q)
            Sp = wp.mat33(0.0)
            Hm = wp.mat33(0.0)
            if q < 8:
                Sp = wp.diag(wp.vec3(wp.max(S[0, 0], 0.0), wp.max(S[1, 1], 0.0), wp.max(S[2, 2], 0.0)))
                Hm = (2.0 * mu) * (F * Dab * wp.transpose(F))
            else:
                Sp = _psd3(S)
                ga = F * ba
                gb = F * bb
                Hm = lam * wp.outer(ga, gb) + mu * (
                    wp.dot(ba, bb) * (F * wp.transpose(F)) + wp.outer(gb, ga) - 2.0 * (F * Dab * wp.transpose(F))
                )
            Hab = Hab + w * (Hm + wp.dot(ba, Sp * bb) * wp.identity(n=3, dtype=float))
        Hab = scale * Hab
        sa = fine_to_slot[va]
        sb = fine_to_slot[vb]
        base = ca * (block_dim * block_dim)
        for r in range(3):
            for col in range(3):
                wp.atomic_add(level_blocks, base + (sa * 3 + r) * block_dim + (sb * 3 + col), Hab[r, col])

    @wp.kernel
    def hex8_tl_gauss_state_kernel(
        x: wp.array[wp.vec3],
        x0: wp.array[wp.vec3],
        hexes: wp.array2d[int],
        B_gauss: wp.array4d[float],
        B_center: wp.array3d[float],
        R_e: wp.array[wp.mat33],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        F_gp: wp.array2d[wp.mat33],
        Sp_gp: wp.array2d[wp.mat33],
    ):
        """Precompute deformation gradient ``F`` and PSD stress ``Sp`` once per ``(hex, q)`` (zero atomics)."""
        e, q = wp.tid()
        mu = mu_e[e]
        lam = lam_e[e]
        F = _tl_F(x, x0, hexes, B_gauss, B_center, R_e, e, q)
        S = _tl_S(F, mu, lam, q)
        F_gp[e, q] = F
        if q < 8:
            Sp_gp[e, q] = wp.diag(wp.vec3(wp.max(S[0, 0], 0.0), wp.max(S[1, 1], 0.0), wp.max(S[2, 2], 0.0)))
        else:
            Sp_gp[e, q] = _psd3(S)

    @wp.kernel
    def hex8_tl_elem_hess_kernel(
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        beta_e: wp.array[float],
        F_gp: wp.array2d[wp.mat33],
        Sp_gp: wp.array2d[wp.mat33],
        a0: float,
        a1: float,
        hex_H: wp.array3d[wp.mat33],
    ):
        """Per-element 8x8 blocks of the TL SRI-Hex8 PSD tangent using cached ``(F_gp, Sp_gp)`` (zero atomics)."""
        e, a, b = wp.tid()
        scale = a0 + a1 * beta_e[e]
        mu = mu_e[e]
        lam = lam_e[e]
        Hab = wp.mat33(0.0)
        for q in range(8):
            F = F_gp[e, q]
            Sp = Sp_gp[e, q]
            ba = wp.vec3(B_gauss[e, q, a, 0], B_gauss[e, q, a, 1], B_gauss[e, q, a, 2])
            bb = wp.vec3(B_gauss[e, q, b, 0], B_gauss[e, q, b, 1], B_gauss[e, q, b, 2])
            Dab = wp.diag(wp.vec3(ba[0] * bb[0], ba[1] * bb[1], ba[2] * bb[2]))
            w = w_gauss[e, q]
            Hm = (2.0 * mu) * (F * Dab * wp.transpose(F))
            Hab = Hab + w * (Hm + wp.dot(ba, Sp * bb) * wp.identity(n=3, dtype=float))
        # Center quadrature point (q == 8)
        Fc = F_gp[e, 8]
        Spc = Sp_gp[e, 8]
        bac = wp.vec3(B_center[e, a, 0], B_center[e, a, 1], B_center[e, a, 2])
        bbc = wp.vec3(B_center[e, b, 0], B_center[e, b, 1], B_center[e, b, 2])
        Dabc = wp.diag(wp.vec3(bac[0] * bbc[0], bac[1] * bbc[1], bac[2] * bbc[2]))
        ga = Fc * bac
        gb = Fc * bbc
        Hmc = lam * wp.outer(ga, gb) + mu * (
            wp.dot(bac, bbc) * (Fc * wp.transpose(Fc)) + wp.outer(gb, ga) - 2.0 * (Fc * Dabc * wp.transpose(Fc))
        )
        Hab = Hab + vol_hex[e] * (Hmc + wp.dot(bac, Spc * bbc) * wp.identity(n=3, dtype=float))
        hex_H[e, a, b] = scale * Hab

    @wp.kernel
    def hex8_sri_elem_hess_kernel(
        B_gauss: wp.array4d[float],
        w_gauss: wp.array2d[float],
        B_center: wp.array3d[float],
        vol_hex: wp.array[float],
        mu: float,
        lam: float,
        hex_H: wp.array3d[wp.mat33],
    ):
        """Per-element 8x8 blocks of the small-strain SRI-Hex8 SPD tangent (zero float atomics)."""
        e, a, b = wp.tid()
        V = vol_hex[e]
        two_mu = 2.0 * mu
        bax = B_center[e, a, 0]; bay = B_center[e, a, 1]; baz = B_center[e, a, 2]
        bbx = B_center[e, b, 0]; bby = B_center[e, b, 1]; bbz = B_center[e, b, 2]
        h00 = V * (lam * bax * bbx + mu * (bay * bby + baz * bbz))
        h11 = V * (lam * bay * bby + mu * (bax * bbx + baz * bbz))
        h22 = V * (lam * baz * bbz + mu * (bax * bbx + bay * bby))
        h01 = V * (lam * bax * bby + mu * bay * bbx)
        h10 = V * (lam * bay * bbx + mu * bax * bby)
        h02 = V * (lam * bax * bbz + mu * baz * bbx)
        h20 = V * (lam * baz * bbx + mu * bax * bbz)
        h12 = V * (lam * bay * bbz + mu * baz * bby)
        h21 = V * (lam * baz * bby + mu * bay * bbz)
        for q in range(8):
            wq = two_mu * w_gauss[e, q]
            h00 += wq * B_gauss[e, q, a, 0] * B_gauss[e, q, b, 0]
            h11 += wq * B_gauss[e, q, a, 1] * B_gauss[e, q, b, 1]
            h22 += wq * B_gauss[e, q, a, 2] * B_gauss[e, q, b, 2]
        hex_H[e, a, b] = wp.mat33(h00, h01, h02, h10, h11, h12, h20, h21, h22)

    @wp.func
    def _hex_corner_nb(c: int) -> wp.vec3i:
        """Neighbours of hex corner ``c`` along its three edges (device copy of ``HEX_CORNER_EDGES``): right-handed
        for the standard trilinear node ordering of :func:`build_hex_box_cpu`."""
        if c == 0:
            return wp.vec3i(1, 3, 4)
        if c == 1:
            return wp.vec3i(2, 0, 5)
        if c == 2:
            return wp.vec3i(3, 1, 6)
        if c == 3:
            return wp.vec3i(0, 2, 7)
        if c == 4:
            return wp.vec3i(7, 5, 0)
        if c == 5:
            return wp.vec3i(4, 6, 1)
        if c == 6:
            return wp.vec3i(5, 7, 2)
        return wp.vec3i(6, 4, 3)

    @wp.func
    def _edge_mat(p: wp.array[wp.vec3], hexes: wp.array2d[int], e: int, c: int, nb: wp.vec3i) -> wp.mat33:
        o = p[hexes[e, c]]
        d1 = p[hexes[e, nb[0]]] - o
        d2 = p[hexes[e, nb[1]]] - o
        d3 = p[hexes[e, nb[2]]] - o
        return wp.mat33(d1[0], d2[0], d3[0], d1[1], d2[1], d3[1], d1[2], d2[2], d3[2])

    @wp.kernel
    def hex8_inversion_guard_kernel(
        x: wp.array[wp.vec3],
        x0: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        alpha_in: wp.array[float],
        hexes: wp.array2d[int],
        B_center: wp.array3d[float],
        s_det: float,
        mode: int,
        beta_out: wp.array[float],
        g_out: wp.array[float],
    ):
        """Per-element fraction of the actual (per-vertex limited) step ``alpha_a dx_a`` keeping the Jacobian
        determinant above ``s`` times its current value at the center and at all 8 corners: min into the vertices
        (``mode 0``) or one global fraction. The trilinear Jacobian is not constant: the center alone misses the
        corner (hourglass-type) folds an impact drives, through which interior nodes then cross the boundary.
        Corner Jacobians are edge-triple matrices (oriented by their rest sign; the scale cancels in the fraction)."""
        e = wp.tid()
        F = wp.identity(n=3, dtype=float)
        G = wp.mat33(0.0)
        for a in range(8):
            va = hexes[e, a]
            b = wp.vec3(B_center[e, a, 0], B_center[e, a, 1], B_center[e, a, 2])
            F = F + wp.outer(x[va] - x0[va], b)
            G = G + wp.outer(alpha_in[va] * dx[va], b)
        beta = inversion_step_fraction_func(F, G, s_det)
        for c in range(8):
            nb = _hex_corner_nb(c)
            sgn = float(1.0)
            if wp.determinant(_edge_mat(x0, hexes, e, c, nb)) < 0.0:
                sgn = -1.0
            Ec = sgn * _edge_mat(x, hexes, e, c, nb)
            s0 = alpha_in[hexes[e, c]] * dx[hexes[e, c]]
            g1 = alpha_in[hexes[e, nb[0]]] * dx[hexes[e, nb[0]]] - s0
            g2 = alpha_in[hexes[e, nb[1]]] * dx[hexes[e, nb[1]]] - s0
            g3 = alpha_in[hexes[e, nb[2]]] * dx[hexes[e, nb[2]]] - s0
            Gc = sgn * wp.mat33(g1[0], g2[0], g3[0], g1[1], g2[1], g3[1], g1[2], g2[2], g3[2])
            beta = wp.min(beta, inversion_step_fraction_func(Ec, Gc, s_det))
        if beta < 1.0:
            if mode == 0:
                for a in range(8):
                    wp.atomic_min(beta_out, hexes[e, a], beta)
            else:
                wp.atomic_min(g_out, 0, beta)

    _HEX8_KERNELS = {
        "grad": assemble_hex8_sri_grad_kernel,
        "matvec": matvec_hex8_sri_kernel,
        "mas": assemble_hex8_sri_mas_level_kernel,
        "tl_grad": assemble_hex8_tl_grad_kernel,
        "tl_matvec": matvec_hex8_tl_kernel,
        "tl_mas": assemble_hex8_tl_mas_level_kernel,
        "tl_gauss_state": hex8_tl_gauss_state_kernel,
        "tl_elem_hess": hex8_tl_elem_hess_kernel,
        "sri_elem_hess": hex8_sri_elem_hess_kernel,
        "inversion_guard": hex8_inversion_guard_kernel,
        "inversion_step_fraction_func": inversion_step_fraction_func,
    }
    return _HEX8_KERNELS
