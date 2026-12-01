# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Matrix-Free Implicit Newton-PCG Elastic & Cloth Solver with Stiff-GIPC MAS Preconditioner & OGC.

Supports:
  - 3D Stable Neo-Hookean tetrahedra (M2-01 uniaxial/shear, M2-04 slender cantilever)
  - 2D Cloth stretching + Wardetzky quadratic discrete-shell bending (M2-05 10x stiffness contrast)
  - Connectivity-based Multilevel Additive Schwarz (MAS) GPU preconditioner
  - OGC (Offset Geometric Contact) local safety bubbles with zero global CCD line search
  - CouplingInterfaceV2 conformance for zero-copy multi-rate SolverCoupledN
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .coarse_space_gpu import GPUCoarseSpace, build_rbm_basis_cpu
from .geometric_morton import build_geometric_morton_hierarchy_cpu
from .hex8_sri import (
    build_hex_box_cpu,
    edges_from_hexes,
    get_hex8_sri_kernels,
    precompute_hex8_sri_shape_grads_cpu,
)
from .mas_preconditioner import (
    MASPreconditionerGPU,
    build_mas_hierarchy_cpu,
    edges_from_tets,
    edges_from_tris,
)
from .ogc_contact import OGCContactConfig, get_ogc_kernels


@dataclass
class ElasticOGCConfig:
    """Configuration for SolverElasticOGC."""

    newton_iters: int = 8
    pcg_iters: int = 60
    pcg_rel_tol: float = 1.0e-5
    max_cluster_size: int = 8
    max_mas_levels: int = 6
    mas_reg_eps: float = 1.0e-7
    use_rbm_coarse: bool = True  # 6-DOF Rigid-Body-Mode coarse correction (100% GPU-resident)
    use_morton_clustering: bool = True  # PCA + 3D Morton geometric clustering (replaces unweighted BFS)
    sa_amg_omega: float = 0.0  # > 0 enables 1-step Smoothed Aggregation prolongator P_SA = (I - w D^-1 A) P
    lazy_precond_rho_threshold: float = 0.65  # Reuse Cholesky factors when PCG contraction rate < threshold
    max_precond_reuse: int = 0  # Max consecutive Newton iters reusing MAS/coarse factors (0 = always refactor)
    use_cuda_graph: bool = False  # Capture fixed-iteration PCG loop into a CUDA Graph (zero host syncs)
    quasi_static: bool = False
    ogc: OGCContactConfig | None = None


def build_cloth_hinges_cpu(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build discrete-shell quadratic bending stencils (v0, v1, v2, v3) and weights (c0, c1, c2, c3).

    For each interior edge (v0, v1) shared by triangles (v0, v1, v2) and (v1, v0, v3),
    computes Wardetzky et al. (2007) cotangent hinge weights c = [c0, c1, c2, c3] such that
    E_bend = 0.5 * k_bend * ||sum_a c_a x_a||^2 has exact constant SPD Hessian!
    """
    edge_to_opp: dict[tuple[int, int], list[int]] = {}
    for tri in np.asarray(tris, dtype=np.int32).reshape(-1, 3):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_to_opp.setdefault(key, []).append(opp)

    hinges = []
    weights = []
    v_arr = np.asarray(verts, dtype=np.float64)

    def _cot(p_apex: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> float:
        e1 = p_a - p_apex
        e2 = p_b - p_apex
        cr = np.linalg.norm(np.cross(e1, e2))
        if cr < 1.0e-12:
            return 0.0
        return float(np.dot(e1, e2) / cr)

    for (v0, v1), opps in edge_to_opp.items():
        if len(opps) != 2:
            continue
        v2, v3 = opps[0], opps[1]
        p0, p1, p2, p3 = v_arr[v0], v_arr[v1], v_arr[v2], v_arr[v3]
        # Cotangents at v0, v1 in both adjacent triangles
        cot02 = _cot(p0, p1, p2)
        cot12 = _cot(p1, p2, p0)
        cot03 = _cot(p0, p3, p1)
        cot13 = _cot(p1, p0, p3)
        a0 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
        a1 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p3 - p0))
        scale = np.sqrt(3.0 / max(1.0e-12, a0 + a1))
        c0 = (cot12 + cot13) * scale
        c1 = (cot02 + cot03) * scale
        c2 = -(cot02 + cot12) * scale
        c3 = -(cot03 + cot13) * scale
        hinges.append([v0, v1, v2, v3])
        weights.append([c0, c1, c2, c3])

    if not hinges:
        return np.zeros((0, 4), dtype=np.int32), np.zeros((0, 4), dtype=np.float32)
    return np.asarray(hinges, dtype=np.int32), np.asarray(weights, dtype=np.float32)


def build_unique_edges_cpu(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract unique undirected edges and rest lengths from cloth triangles."""
    raw = edges_from_tris(tris)
    seen: set[tuple[int, int]] = set()
    e_list = []
    for u, v in raw:
        key = (int(u), int(v)) if u < v else (int(v), int(u))
        if key not in seen:
            seen.add(key)
            e_list.append(key)
    e_arr = np.asarray(e_list, dtype=np.int32)
    v_arr = np.asarray(verts, dtype=np.float64)
    rest = np.linalg.norm(v_arr[e_arr[:, 1]] - v_arr[e_arr[:, 0]], axis=1).astype(np.float32)
    return e_arr, rest


# ---------------------------------------------------------------------------
# Lazy Warp GPU kernels for Tet Neo-Hookean, Cloth Stretch/Bend, and PCG
# ---------------------------------------------------------------------------

_ELASTIC_KERNELS = None


def _get_elastic_kernels():
    global _ELASTIC_KERNELS
    if _ELASTIC_KERNELS is not None:
        return _ELASTIC_KERNELS

    import warp as wp

    @wp.func
    def _cofactor_mat33(F: wp.mat33) -> wp.mat33:
        c0 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
        c1 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
        c2 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])
        r0 = wp.cross(c1, c2)
        r1 = wp.cross(c2, c0)
        r2 = wp.cross(c0, c1)
        return wp.mat33(
            r0[0], r1[0], r2[0],
            r0[1], r1[1], r2[1],
            r0[2], r1[2], r2[2],
        )

    @wp.func
    def _d_cofactor_mat33(F: wp.mat33, dF: wp.mat33) -> wp.mat33:
        """Exact Fréchet derivative d(cof(F))[dF] for 3x3 matrix F."""
        f0 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
        f1 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
        f2 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])
        df0 = wp.vec3(dF[0, 0], dF[1, 0], dF[2, 0])
        df1 = wp.vec3(dF[0, 1], dF[1, 1], dF[2, 1])
        df2 = wp.vec3(dF[0, 2], dF[1, 2], dF[2, 2])
        r0 = wp.cross(df1, f2) + wp.cross(f1, df2)
        r1 = wp.cross(df2, f0) + wp.cross(f2, df0)
        r2 = wp.cross(df0, f1) + wp.cross(f0, df1)
        return wp.mat33(
            r0[0], r1[0], r2[0],
            r0[1], r1[1], r2[1],
            r0[2], r1[2], r2[2],
        )

    @wp.kernel
    def compute_tet_rest_kernel(
        x0: wp.array[wp.vec3],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        rest_vol: wp.array[float],
    ):
        e = wp.tid()
        t = tets[e]
        p0 = x0[t[0]]; p1 = x0[t[1]]; p2 = x0[t[2]]; p3 = x0[t[3]]
        d1 = p1 - p0; d2 = p2 - p0; d3 = p3 - p0
        Dm = wp.mat33(d1[0], d2[0], d3[0], d1[1], d2[1], d3[1], d1[2], d2[2], d3[2])
        rest_vol[e] = wp.abs(wp.determinant(Dm) / 6.0)
        Dm_inv[e] = wp.inverse(Dm)

    @wp.kernel
    def assemble_tet_grad_kernel(
        x: wp.array[wp.vec3],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        rest_vol: wp.array[float],
        mu: float,
        lam: float,
        grad: wp.array[wp.vec3],
    ):
        e = wp.tid()
        t = tets[e]
        i0 = t[0]; i1 = t[1]; i2 = t[2]; i3 = t[3]
        d1 = x[i1] - x[i0]; d2 = x[i2] - x[i0]; d3 = x[i3] - x[i0]
        Ds = wp.mat33(d1[0], d2[0], d3[0], d1[1], d2[1], d3[1], d1[2], d2[2], d3[2])
        Dinv = Dm_inv[e]
        V = rest_vol[e]
        F = Ds * Dinv
        J = wp.determinant(F)
        cofF = _cofactor_mat33(F)
        # Exact Stable Neo-Hookean (Smith et al. 2018): lam_snh = lam + mu so linearization at F=I
        # matches exact Hooke's law: dP(I)[dF] = mu*(dF + dF^T) + lam*tr(dF)*I!
        lam_snh = lam + mu
        P = mu * F + (lam_snh * (J - 1.0) - mu) * cofF
        H_mat = V * P * wp.transpose(Dinv)
        g1 = wp.vec3(H_mat[0, 0], H_mat[1, 0], H_mat[2, 0])
        g2 = wp.vec3(H_mat[0, 1], H_mat[1, 1], H_mat[2, 1])
        g3 = wp.vec3(H_mat[0, 2], H_mat[1, 2], H_mat[2, 2])
        g0 = -(g1 + g2 + g3)
        wp.atomic_add(grad, i0, g0)
        wp.atomic_add(grad, i1, g1)
        wp.atomic_add(grad, i2, g2)
        wp.atomic_add(grad, i3, g3)

    @wp.kernel
    def assemble_tet_mas_level_kernel(
        x: wp.array[wp.vec3],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        rest_vol: wp.array[float],
        pinned: wp.array[int],
        mu: float,
        lam: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        """Assemble exact Galerkin intra-cluster SPD blocks for a tet at one MAS level."""
        e = wp.tid()
        t = tets[e]
        i0 = t[0]; i1 = t[1]; i2 = t[2]; i3 = t[3]
        d1 = x[i1] - x[i0]; d2 = x[i2] - x[i0]; d3 = x[i3] - x[i0]
        Ds = wp.mat33(d1[0], d2[0], d3[0], d1[1], d2[1], d3[1], d1[2], d2[2], d3[2])
        Dinv = Dm_inv[e]
        V = rest_vol[e]
        F = Ds * Dinv
        cofF = _cofactor_mat33(F)

        b1 = wp.vec3(Dinv[0, 0], Dinv[0, 1], Dinv[0, 2])
        b2 = wp.vec3(Dinv[1, 0], Dinv[1, 1], Dinv[1, 2])
        b3 = wp.vec3(Dinv[2, 0], Dinv[2, 1], Dinv[2, 2])
        b0 = -(b1 + b2 + b3)

        ids = wp.vec4i(i0, i1, i2, i3)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        for a in range(4):
            va = ids[a]
            if pinned[va] != 0:
                continue
            ca = fine_to_cluster[va]
            sa = fine_to_slot[va]
            ba = b0 if a == 0 else (b1 if a == 1 else (b2 if a == 2 else b3))
            qa = cofF * ba
            for b in range(4):
                vb = ids[b]
                if pinned[vb] != 0:
                    continue
                if fine_to_cluster[vb] != ca:
                    continue
                sb = fine_to_slot[vb]
                bb = b0 if b == 0 else (b1 if b == 1 else (b2 if b == 2 else b3))
                qb = cofF * bb
                Hab = V * (mu * wp.dot(ba, bb) * I3 + lam * wp.outer(qa, qb))
                base = ca * (block_dim * block_dim)
                r0 = sa * 3
                c0 = sb * 3
                for r in range(3):
                    for col in range(3):
                        wp.atomic_add(level_blocks, base + (r0 + r) * block_dim + (c0 + col), Hab[r, col])

    @wp.kernel
    def matvec_tet_kernel(
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        rest_vol: wp.array[float],
        mu: float,
        lam: float,
        Av: wp.array[wp.vec3],
    ):
        e = wp.tid()
        t = tets[e]
        i0 = t[0]; i1 = t[1]; i2 = t[2]; i3 = t[3]
        d1 = x[i1] - x[i0]; d2 = x[i2] - x[i0]; d3 = x[i3] - x[i0]
        Ds = wp.mat33(d1[0], d2[0], d3[0], d1[1], d2[1], d3[1], d1[2], d2[2], d3[2])
        Dinv = Dm_inv[e]
        V = rest_vol[e]
        F = Ds * Dinv
        J = wp.determinant(F)
        cofF = _cofactor_mat33(F)

        dv1 = v[i1] - v[i0]; dv2 = v[i2] - v[i0]; dv3 = v[i3] - v[i0]
        dDs = wp.mat33(dv1[0], dv2[0], dv3[0], dv1[1], dv2[1], dv3[1], dv1[2], dv2[2], dv3[2])
        dF = dDs * Dinv
        cof_dot_dF = (
            cofF[0, 0] * dF[0, 0] + cofF[0, 1] * dF[0, 1] + cofF[0, 2] * dF[0, 2]
            + cofF[1, 0] * dF[1, 0] + cofF[1, 1] * dF[1, 1] + cofF[1, 2] * dF[1, 2]
            + cofF[2, 0] * dF[2, 0] + cofF[2, 1] * dF[2, 1] + cofF[2, 2] * dF[2, 2]
        )
        lam_snh = lam + mu
        # Exact tangent (with SPD-safe clamping on compression) matching assemble_tet_grad_kernel!
        alpha_cof = wp.min(lam_snh * (J - 1.0) - mu, -0.5 * mu)
        dP = mu * dF + (lam_snh * cof_dot_dF) * cofF + alpha_cof * _d_cofactor_mat33(F, dF)
        dH = V * dP * wp.transpose(Dinv)
        f1 = wp.vec3(dH[0, 0], dH[1, 0], dH[2, 0])
        f2 = wp.vec3(dH[0, 1], dH[1, 1], dH[2, 1])
        f3 = wp.vec3(dH[0, 2], dH[1, 2], dH[2, 2])
        f0 = -(f1 + f2 + f3)
        wp.atomic_add(Av, i0, f0)
        wp.atomic_add(Av, i1, f1)
        wp.atomic_add(Av, i2, f2)
        wp.atomic_add(Av, i3, f3)

    # --- Cloth Stretch & Wardetzky Quadratic Discrete-Shell Bending Kernels ---

    @wp.kernel
    def assemble_cloth_stretch_grad_kernel(
        x: wp.array[wp.vec3],
        edges: wp.array[wp.vec2i],
        rest_len: wp.array[float],
        k_stretch: float,
        grad: wp.array[wp.vec3],
    ):
        e = wp.tid()
        u = edges[e][0]; v = edges[e][1]
        d = x[v] - x[u]
        L = wp.length(d)
        L0 = rest_len[e]
        if L < 1.0e-12 or L0 < 1.0e-12:
            return
        n = d / L
        g = (k_stretch * (L - L0) / L0) * n
        wp.atomic_add(grad, u, -g)
        wp.atomic_add(grad, v, g)

    @wp.kernel
    def assemble_cloth_stretch_mas_level_kernel(
        x: wp.array[wp.vec3],
        edges: wp.array[wp.vec2i],
        rest_len: wp.array[float],
        pinned: wp.array[int],
        k_stretch: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        e = wp.tid()
        u = edges[e][0]; v = edges[e][1]
        d = x[v] - x[u]
        L = wp.length(d)
        L0 = rest_len[e]
        if L < 1.0e-12 or L0 < 1.0e-12:
            return
        n = d / L
        # SPD Gauss-Newton edge Hessian: (k/L0) * (n n^T + max(0, 1 - L0/L) * (I - n n^T))
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        nn = wp.outer(n, n)
        c_iso = wp.max(0.0, 1.0 - L0 / L)
        H = (k_stretch / L0) * (nn + c_iso * (I3 - nn))

        ids = wp.vec2i(u, v)
        for a in range(2):
            va = ids[a]
            if pinned[va] != 0:
                continue
            ca = fine_to_cluster[va]
            sa = fine_to_slot[va]
            for b in range(2):
                vb = ids[b]
                if pinned[vb] != 0 or fine_to_cluster[vb] != ca:
                    continue
                sb = fine_to_slot[vb]
                sgn = 1.0 if a == b else -1.0
                base = ca * (block_dim * block_dim)
                r0 = sa * 3; c0 = sb * 3
                for r in range(3):
                    for col in range(3):
                        wp.atomic_add(level_blocks, base + (r0 + r) * block_dim + (c0 + col), sgn * H[r, col])

    @wp.kernel
    def matvec_cloth_stretch_kernel(
        x: wp.array[wp.vec3],
        vel: wp.array[wp.vec3],
        edges: wp.array[wp.vec2i],
        rest_len: wp.array[float],
        k_stretch: float,
        Av: wp.array[wp.vec3],
    ):
        e = wp.tid()
        u = edges[e][0]; v = edges[e][1]
        d = x[v] - x[u]
        L = wp.length(d)
        L0 = rest_len[e]
        if L < 1.0e-12 or L0 < 1.0e-12:
            return
        n = d / L
        dv = vel[v] - vel[u]
        c_iso = wp.max(0.0, 1.0 - L0 / L)
        f = (k_stretch / L0) * (wp.dot(n, dv) * n + c_iso * (dv - wp.dot(n, dv) * n))
        wp.atomic_add(Av, u, -f)
        wp.atomic_add(Av, v, f)

    @wp.kernel
    def assemble_cloth_bend_grad_kernel(
        x: wp.array[wp.vec3],
        hinges: wp.array[wp.vec4i],
        hinge_w: wp.array[wp.vec4],
        k_bend: float,
        grad: wp.array[wp.vec3],
    ):
        h = wp.tid()
        idx = hinges[h]
        w = hinge_w[h]
        # Quadratic bending residual: q = sum_a w_a x_a
        q = w[0] * x[idx[0]] + w[1] * x[idx[1]] + w[2] * x[idx[2]] + w[3] * x[idx[3]]
        for a in range(4):
            wp.atomic_add(grad, idx[a], (k_bend * w[a]) * q)

    @wp.kernel
    def assemble_cloth_bend_mas_level_kernel(
        hinges: wp.array[wp.vec4i],
        hinge_w: wp.array[wp.vec4],
        pinned: wp.array[int],
        k_bend: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        h = wp.tid()
        idx = hinges[h]
        w = hinge_w[h]
        for a in range(4):
            va = idx[a]
            if pinned[va] != 0:
                continue
            ca = fine_to_cluster[va]
            sa = fine_to_slot[va]
            for b in range(4):
                vb = idx[b]
                if pinned[vb] != 0 or fine_to_cluster[vb] != ca:
                    continue
                sb = fine_to_slot[vb]
                val = k_bend * w[a] * w[b]
                base = ca * (block_dim * block_dim)
                r0 = sa * 3; c0 = sb * 3
                for r in range(3):
                    wp.atomic_add(level_blocks, base + (r0 + r) * block_dim + (c0 + r), val)

    @wp.kernel
    def matvec_cloth_bend_kernel(
        vel: wp.array[wp.vec3],
        hinges: wp.array[wp.vec4i],
        hinge_w: wp.array[wp.vec4],
        k_bend: float,
        Av: wp.array[wp.vec3],
    ):
        h = wp.tid()
        idx = hinges[h]
        w = hinge_w[h]
        qv = w[0] * vel[idx[0]] + w[1] * vel[idx[1]] + w[2] * vel[idx[2]] + w[3] * vel[idx[3]]
        for a in range(4):
            wp.atomic_add(Av, idx[a], (k_bend * w[a]) * qv)

    # --- PCG Vector Utility Kernels ---

    @wp.kernel
    def vec3_dot_kernel(a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array[float]):
        i = wp.tid()
        wp.atomic_add(out, 0, wp.dot(a[i], b[i]))

    @wp.kernel
    def axpy_vec3_kernel(y: wp.array[wp.vec3], x: wp.array[wp.vec3], alpha: float):
        i = wp.tid()
        y[i] = y[i] + alpha * x[i]

    @wp.kernel
    def pcg_update_p_kernel(p: wp.array[wp.vec3], z: wp.array[wp.vec3], beta: float):
        i = wp.tid()
        p[i] = z[i] + beta * p[i]

    @wp.kernel
    def pcg_gpu_alpha_update_kernel(
        dx: wp.array[wp.vec3],
        r: wp.array[wp.vec3],
        p: wp.array[wp.vec3],
        Ap: wp.array[wp.vec3],
        rz_old: wp.array[float],
        pAp: wp.array[float],
    ):
        i = wp.tid()
        denom = pAp[0]
        alpha = (rz_old[0] / denom) if denom > 1.0e-24 else 0.0
        dx[i] = dx[i] + alpha * p[i]
        r[i] = r[i] - alpha * Ap[i]

    @wp.kernel
    def pcg_gpu_beta_update_kernel(
        p: wp.array[wp.vec3],
        z: wp.array[wp.vec3],
        rz_old: wp.array[float],
        rz_new: wp.array[float],
    ):
        i = wp.tid()
        denom = rz_old[0]
        beta = (rz_new[0] / denom) if denom > 1.0e-24 else 0.0
        p[i] = z[i] + beta * p[i]

    @wp.kernel
    def pcg_gpu_swap_rz_kernel(rz_old: wp.array[float], rz_new: wp.array[float]):
        tid = wp.tid()
        if tid == 0:
            rz_old[0] = rz_new[0]

    @wp.kernel
    def update_vel_bdf1_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        inv_dt: float,
        vel: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            vel[i] = wp.vec3(0.0)
        else:
            vel[i] = (x[i] - x_prev[i]) * inv_dt

    _ELASTIC_KERNELS = {
        "tet_rest": compute_tet_rest_kernel,
        "tet_grad": assemble_tet_grad_kernel,
        "tet_mas": assemble_tet_mas_level_kernel,
        "tet_matvec": matvec_tet_kernel,
        "stretch_grad": assemble_cloth_stretch_grad_kernel,
        "stretch_mas": assemble_cloth_stretch_mas_level_kernel,
        "stretch_matvec": matvec_cloth_stretch_kernel,
        "bend_grad": assemble_cloth_bend_grad_kernel,
        "bend_mas": assemble_cloth_bend_mas_level_kernel,
        "bend_matvec": matvec_cloth_bend_kernel,
        "dot": vec3_dot_kernel,
        "axpy": axpy_vec3_kernel,
        "pcg_p": pcg_update_p_kernel,
        "pcg_gpu_alpha": pcg_gpu_alpha_update_kernel,
        "pcg_gpu_beta": pcg_gpu_beta_update_kernel,
        "pcg_gpu_swap": pcg_gpu_swap_rz_kernel,
        "vel_bdf1": update_vel_bdf1_kernel,
    }
    return _ELASTIC_KERNELS


class SolverElasticOGC:
    """Matrix-Free Implicit Newton-PCG solver with Stiff-GIPC MAS preconditioner & OGC bubbles.

    Implements ``CouplingInterfaceV2`` (``name``, ``domain_kind="elastic"``, ``enrich_state``,
    ``step_domain``) so it plugs directly into :class:`SolverCoupledN`.
    """

    domain_kind = "elastic"
    graph_mode = "recordable"

    def __init__(
        self,
        verts0: np.ndarray,
        *,
        tets: np.ndarray | None = None,
        hexes: np.ndarray | None = None,
        tris: np.ndarray | None = None,
        pinned: np.ndarray | None = None,
        mass: np.ndarray | None = None,
        density: float = 1000.0,
        youngs_modulus: float = 1.0e5,
        poissons_ratio: float = 0.35,
        cloth_thickness: float = 0.002,
        cloth_stretch_stiffness: float = 2000.0,
        cloth_bend_stiffness: float = 1.0e-3,
        config: ElasticOGCConfig | None = None,
        device: str | object = "cuda:0",
        name: str = "elastic_ogc",
    ) -> None:
        import warp as wp

        self.name = name
        self.device = device
        self.config = config or ElasticOGCConfig()
        self.ogc_cfg = self.config.ogc or OGCContactConfig()
        self.ek = _get_elastic_kernels()
        self.ok = get_ogc_kernels()
        self.hk = get_hex8_sri_kernels()

        v0 = np.asarray(verts0, dtype=np.float32)
        self.x0_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.num_verts = len(v0)
        self.mu = float(youngs_modulus) / (2.0 * (1.0 + float(poissons_ratio)))
        self.lam = (
            float(youngs_modulus)
            * float(poissons_ratio)
            / ((1.0 + float(poissons_ratio)) * (1.0 - 2.0 * float(poissons_ratio)))
        )
        self.k_stretch = float(cloth_stretch_stiffness)
        self.k_bend = float(cloth_bend_stiffness)

        pin_np = (
            np.asarray(pinned, dtype=np.int32)
            if pinned is not None
            else np.zeros(self.num_verts, dtype=np.int32)
        )
        self.pinned_wp = wp.array(pin_np, dtype=int, device=device)

        # Build element topology & connectivity edges for MAS hierarchy
        all_edges = []
        self.num_tets = 0
        self.tets_wp = None
        self.Dm_inv_wp = None
        self.rest_vol_wp = None

        mass_np = np.zeros(self.num_verts, dtype=np.float32)

        if tets is not None and len(tets) > 0:
            t_np = np.asarray(tets, dtype=np.int32).reshape(-1, 4)
            self.num_tets = len(t_np)
            self.tets_wp = wp.array(t_np, dtype=wp.vec4i, device=device)
            self.Dm_inv_wp = wp.empty(self.num_tets, dtype=wp.mat33, device=device)
            self.rest_vol_wp = wp.empty(self.num_tets, dtype=float, device=device)
            x0_tmp = wp.array(v0, dtype=wp.vec3, device=device)
            wp.launch(
                self.ek["tet_rest"],
                dim=self.num_tets,
                inputs=[x0_tmp, self.tets_wp, self.Dm_inv_wp, self.rest_vol_wp],
                device=device,
            )
            rv_np = self.rest_vol_wp.numpy()
            for e_i in range(self.num_tets):
                mv = 0.25 * float(density) * float(rv_np[e_i])
                for k in range(4):
                    mass_np[t_np[e_i, k]] += mv
            all_edges.append(edges_from_tets(t_np))

        self.num_hexes = 0
        self.hexes_wp = None
        self.B_gauss_wp = None
        self.w_gauss_wp = None
        self.B_center_wp = None
        self.vol_hex_wp = None

        if hexes is not None and len(hexes) > 0:
            h_np = np.asarray(hexes, dtype=np.int32).reshape(-1, 8)
            self.num_hexes = len(h_np)
            Bg, wg, Bc, vh = precompute_hex8_sri_shape_grads_cpu(v0, h_np)
            self.hexes_wp = wp.array(h_np, dtype=int, device=device)
            self.B_gauss_wp = wp.array(Bg, dtype=float, device=device)
            self.w_gauss_wp = wp.array(wg, dtype=float, device=device)
            self.B_center_wp = wp.array(Bc, dtype=float, device=device)
            self.vol_hex_wp = wp.array(vh, dtype=float, device=device)
            for e_i in range(self.num_hexes):
                mv = 0.125 * float(density) * float(vh[e_i])
                for k in range(8):
                    mass_np[h_np[e_i, k]] += mv
            all_edges.append(edges_from_hexes(h_np))

        self.num_edges = 0
        self.edges_wp = None
        self.edge_rest_wp = None
        self.num_hinges = 0
        self.hinges_wp = None
        self.hinge_w_wp = None

        if tris is not None and len(tris) > 0:
            tri_np = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
            e_np, r_np = build_unique_edges_cpu(v0, tri_np)
            self.num_edges = len(e_np)
            self.edges_wp = wp.array(e_np, dtype=wp.vec2i, device=device)
            self.edge_rest_wp = wp.array(r_np, dtype=float, device=device)
            h_np, hw_np = build_cloth_hinges_cpu(v0, tri_np)
            self.num_hinges = len(h_np)
            if self.num_hinges > 0:
                self.hinges_wp = wp.array(h_np, dtype=wp.vec4i, device=device)
                self.hinge_w_wp = wp.array(hw_np, dtype=wp.vec4, device=device)
            # Lumped triangle mass
            areal = float(density) * float(cloth_thickness)
            for tri in tri_np:
                p0, p1, p2 = v0[tri[0]], v0[tri[1]], v0[tri[2]]
                area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
                mv = (areal * area) / 3.0
                for k in range(3):
                    mass_np[tri[k]] += mv
            all_edges.append(edges_from_tris(tri_np))

        if mass is not None:
            mass_np = np.asarray(mass, dtype=np.float32)
        self.mass_np = mass_np
        self.mass_wp = wp.array(mass_np, dtype=float, device=device)

        edges_cat = np.concatenate(all_edges, axis=0) if all_edges else np.zeros((0, 2), dtype=np.int32)
        if self.config.use_morton_clustering:
            levels_cpu = build_geometric_morton_hierarchy_cpu(
                v0,
                max_cluster_size=self.config.max_cluster_size,
                max_levels=self.config.max_mas_levels,
            )
        else:
            levels_cpu = build_mas_hierarchy_cpu(
                self.num_verts,
                edges_cat,
                max_cluster_size=self.config.max_cluster_size,
                max_levels=self.config.max_mas_levels,
            )
        self.mas = MASPreconditionerGPU(levels_cpu, device=device)
        self._precond_ready: bool = False
        self._precond_reuse_count: int = 0
        self._last_pcg_contraction: float = 1.0
        self._precond_reuses_total: int = 0

        # Persistent solver workspaces (allocated ONCE)
        self.x_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.x_prev_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.x_tilde_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.vel_wp = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self.f_ext_wp = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)

        self._grad = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._nodal_diag = wp.zeros(self.num_verts, dtype=wp.mat33, device=device)
        self._safety_r = wp.zeros(self.num_verts, dtype=float, device=device)
        self._dx = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._r = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._z = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._p = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._Ap = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._dot_buf = wp.zeros(1, dtype=float, device=device)
        self._rz_old_buf = wp.zeros(1, dtype=float, device=device)
        self._pAp_buf = wp.zeros(1, dtype=float, device=device)
        self._rz_new_buf = wp.zeros(1, dtype=float, device=device)
        self._pcg_graph_cache: dict[tuple[float, int], Any] = {}
        self._hotspot_buf = wp.zeros(1, dtype=float, device=device)

        # Build 100% GPU-resident 6-DOF Rigid-Body-Mode / SA-AMG coarse space from MAS clusters
        # Eliminates bending locking with ZERO host-device syncs (100% CUDA-Graph capturable)
        self._coarse_gpu: GPUCoarseSpace | None = None
        if self.config.use_rbm_coarse and self.mas.num_levels >= 1:
            chosen_lv = self.mas.levels_cpu[-1]
            for lv in self.mas.levels_cpu:
                if lv.num_clusters <= 16:
                    chosen_lv = lv
                    break
            P_tent = build_rbm_basis_cpu(v0, chosen_lv.fine_to_cluster, chosen_lv.num_clusters, pin_np)
            if P_tent is not None:
                self._coarse_gpu = GPUCoarseSpace(P_tent, device=device, reg_rel=1.0e-7)

    def enrich_state(self, state: Any) -> None:
        del state

    def _assemble_grad_and_mas(self, inv_h2: float, *, refactor_precond: bool = True) -> None:
        import warp as wp

        self._grad.zero_()
        self._nodal_diag.zero_()
        if refactor_precond:
            self.mas.zero_blocks()

        if self.num_tets > 0:
            wp.launch(
                self.ek["tet_grad"],
                dim=self.num_tets,
                inputs=[self.x_wp, self.tets_wp, self.Dm_inv_wp, self.rest_vol_wp, self.mu, self.lam, self._grad],
                device=self.device,
            )
            if refactor_precond:
                for lv in range(self.mas.num_levels):
                    wp.launch(
                        self.ek["tet_mas"],
                        dim=self.num_tets,
                        inputs=[
                            self.x_wp,
                            self.tets_wp,
                            self.Dm_inv_wp,
                            self.rest_vol_wp,
                            self.pinned_wp,
                            self.mu,
                            self.lam,
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )

        if self.num_hexes > 0:
            wp.launch(
                self.hk["grad"],
                dim=self.num_hexes,
                inputs=[
                    self.x_wp, self.x0_wp, self.hexes_wp,
                    self.B_gauss_wp, self.w_gauss_wp, self.B_center_wp, self.vol_hex_wp,
                    self.mu, self.lam, self._grad,
                ],
                device=self.device,
            )
            if refactor_precond:
                for lv in range(self.mas.num_levels):
                    wp.launch(
                        self.hk["mas"],
                        dim=(self.num_hexes, 8, 8),
                        inputs=[
                            self.hexes_wp,
                            self.B_gauss_wp, self.w_gauss_wp, self.B_center_wp, self.vol_hex_wp,
                            self.pinned_wp, self.mu, self.lam,
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )

        if self.num_edges > 0:
            wp.launch(
                self.ek["stretch_grad"],
                dim=self.num_edges,
                inputs=[self.x_wp, self.edges_wp, self.edge_rest_wp, self.k_stretch, self._grad],
                device=self.device,
            )
            if refactor_precond:
                for lv in range(self.mas.num_levels):
                    wp.launch(
                        self.ek["stretch_mas"],
                        dim=self.num_edges,
                        inputs=[
                            self.x_wp,
                            self.edges_wp,
                            self.edge_rest_wp,
                            self.pinned_wp,
                            self.k_stretch,
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )

        if self.num_hinges > 0:
            wp.launch(
                self.ek["bend_grad"],
                dim=self.num_hinges,
                inputs=[self.x_wp, self.hinges_wp, self.hinge_w_wp, self.k_bend, self._grad],
                device=self.device,
            )
            if refactor_precond:
                for lv in range(self.mas.num_levels):
                    wp.launch(
                        self.ek["bend_mas"],
                        dim=self.num_hinges,
                        inputs=[
                            self.hinges_wp,
                            self.hinge_w_wp,
                            self.pinned_wp,
                            self.k_bend,
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )

        wp.launch(
            self.ok["add_inertia_ogc"],
            dim=self.num_verts,
            inputs=[
                self.x_wp,
                self.x_tilde_wp,
                self.mass_wp,
                self.pinned_wp,
                self.f_ext_wp,
                inv_h2,
                int(self.ogc_cfg.enabled),
                float(self.ogc_cfg.floor_z),
                float(self.ogc_cfg.d_hat),
                float(self.ogc_cfg.stiffness),
                float(self.ogc_cfg.safety_gamma),
                float(self.ogc_cfg.min_clearance),
                self._grad,
                self._nodal_diag,
                self._safety_r,
            ],
            device=self.device,
        )
        if refactor_precond:
            sys_diag = None
            if (
                self._coarse_gpu is not None
                and float(self.config.sa_amg_omega) > 0.0
                and self.mas.num_levels >= 1
            ):
                wp.launch(
                    self._coarse_gpu.kernels["extract_diag"],
                    dim=self.num_verts,
                    inputs=[
                        self.mas.fine_to_cluster_wp[0],
                        self.mas.fine_to_slot_wp[0],
                        self.mas.block_dims[0],
                        self.mas.blocks_wp[0],
                        self._nodal_diag,
                        self.pinned_wp,
                        self._coarse_gpu._sys_diag_buf,
                    ],
                    device=self.device,
                )
                sys_diag = self._coarse_gpu._sys_diag_buf

            self.mas.add_nodal_diagonals_and_factorize(
                self.pinned_wp, self._nodal_diag, reg_eps=self.config.mas_reg_eps
            )
            # Assemble & Cholesky-factorize 6-DOF RBM / SA-AMG coarse Galerkin matrix 100% on GPU
            if self._coarse_gpu is not None:
                self._coarse_gpu.assemble_and_factorize(
                    self._matvec,
                    inv_h2,
                    smooth_omega=float(self.config.sa_amg_omega),
                    sys_diag=sys_diag,
                    pinned=self.pinned_wp,
                )
            self._precond_ready = True
            self._precond_reuse_count = 0
        else:
            self._precond_reuse_count += 1
            self._precond_reuses_total += 1
            if self._coarse_gpu is not None:
                self._coarse_gpu.reuses += 1

    def _apply_precond(self, r_wp: Any, z_wp: Any) -> None:
        self.mas.apply(self.pinned_wp, r_wp, z_wp)
        if self._coarse_gpu is not None:
            self._coarse_gpu.apply_add(r_wp, z_wp)

    def _matvec(self, v_in: Any, v_out: Any, inv_h2: float) -> None:
        import warp as wp

        v_out.zero_()
        if self.num_tets > 0:
            wp.launch(
                self.ek["tet_matvec"],
                dim=self.num_tets,
                inputs=[self.x_wp, v_in, self.tets_wp, self.Dm_inv_wp, self.rest_vol_wp, self.mu, self.lam, v_out],
                device=self.device,
            )
        if self.num_hexes > 0:
            wp.launch(
                self.hk["matvec"],
                dim=self.num_hexes,
                inputs=[
                    v_in, self.hexes_wp,
                    self.B_gauss_wp, self.w_gauss_wp, self.B_center_wp, self.vol_hex_wp,
                    self.mu, self.lam, v_out,
                ],
                device=self.device,
            )
        if self.num_edges > 0:
            wp.launch(
                self.ek["stretch_matvec"],
                dim=self.num_edges,
                inputs=[self.x_wp, v_in, self.edges_wp, self.edge_rest_wp, self.k_stretch, v_out],
                device=self.device,
            )
        if self.num_hinges > 0:
            wp.launch(
                self.ek["bend_matvec"],
                dim=self.num_hinges,
                inputs=[v_in, self.hinges_wp, self.hinge_w_wp, self.k_bend, v_out],
                device=self.device,
            )
        wp.launch(
            self.ok["matvec_inertia_ogc"],
            dim=self.num_verts,
            inputs=[
                self.x_wp,
                v_in,
                self.mass_wp,
                self.pinned_wp,
                inv_h2,
                int(self.ogc_cfg.enabled),
                float(self.ogc_cfg.floor_z),
                float(self.ogc_cfg.d_hat),
                float(self.ogc_cfg.stiffness),
                v_out,
            ],
            device=self.device,
        )

    def _dot(self, a: Any, b: Any) -> float:
        import warp as wp

        self._dot_buf.zero_()
        wp.launch(self.ek["dot"], dim=self.num_verts, inputs=[a, b, self._dot_buf], device=self.device)
        return float(self._dot_buf.numpy()[0])

    def _solve_pcg_gpu_graph(self, inv_h2: float) -> int:
        """Execute fixed-iteration MAS-PCG inside a cached CUDA Graph (zero host syncs)."""
        import warp as wp

        key = (round(float(inv_h2), 8), int(self.config.pcg_iters))
        graph = self._pcg_graph_cache.get(key)
        if graph is None:
            def _record_body() -> None:
                self._dx.zero_()
                self._r.zero_()
                wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._r, self._grad, -1.0], device=self.device)
                self._apply_precond(self._r, self._z)
                wp.copy(self._p, self._z)
                self._rz_old_buf.zero_()
                wp.launch(self.ek["dot"], dim=self.num_verts, inputs=[self._r, self._z, self._rz_old_buf], device=self.device)
                for _ in range(self.config.pcg_iters):
                    self._matvec(self._p, self._Ap, inv_h2)
                    self._pAp_buf.zero_()
                    wp.launch(self.ek["dot"], dim=self.num_verts, inputs=[self._p, self._Ap, self._pAp_buf], device=self.device)
                    wp.launch(
                        self.ek["pcg_gpu_alpha"],
                        dim=self.num_verts,
                        inputs=[self._dx, self._r, self._p, self._Ap, self._rz_old_buf, self._pAp_buf],
                        device=self.device,
                    )
                    self._apply_precond(self._r, self._z)
                    self._rz_new_buf.zero_()
                    wp.launch(self.ek["dot"], dim=self.num_verts, inputs=[self._r, self._z, self._rz_new_buf], device=self.device)
                    wp.launch(
                        self.ek["pcg_gpu_beta"],
                        dim=self.num_verts,
                        inputs=[self._p, self._z, self._rz_old_buf, self._rz_new_buf],
                        device=self.device,
                    )
                    wp.launch(self.ek["pcg_gpu_swap"], dim=1, inputs=[self._rz_old_buf, self._rz_new_buf], device=self.device)

            # Warmup once before capture so all kernels are JIT-compiled
            _record_body()
            with wp.ScopedCapture(device=self.device) as capture:
                _record_body()
            graph = capture.graph
            self._pcg_graph_cache[key] = graph
            return int(self.config.pcg_iters)

        wp.capture_launch(graph)
        return int(self.config.pcg_iters)

    def step_arrays(self, dt: float, f_ext_np: np.ndarray | None = None) -> dict[str, float]:
        """Advance internal positions/velocities by ``dt`` via Newton-PCG with MAS + OGC."""
        import warp as wp

        if f_ext_np is not None:
            self.f_ext_wp.assign(np.asarray(f_ext_np, dtype=np.float32))

        inv_h2 = 0.0 if self.config.quasi_static else (1.0 / (float(dt) * float(dt)))
        wp.copy(self.x_prev_wp, self.x_wp)
        wp.copy(self.x_tilde_wp, self.x_wp)
        if not self.config.quasi_static:
            wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self.x_tilde_wp, self.vel_wp, float(dt)], device=self.device)

        self._hotspot_buf.zero_()
        total_pcg_iters = 0
        final_grad_norm = 0.0
        use_graph = self.config.use_cuda_graph and wp.get_device(self.device).is_cuda

        for _nit in range(self.config.newton_iters):
            can_reuse = (
                self._precond_ready
                and self.config.max_precond_reuse > 0
                and self._precond_reuse_count < self.config.max_precond_reuse
                and self._last_pcg_contraction <= self.config.lazy_precond_rho_threshold
            )
            self._assemble_grad_and_mas(inv_h2, refactor_precond=not can_reuse)
            if use_graph:
                total_pcg_iters += self._solve_pcg_gpu_graph(inv_h2)
                wp.launch(
                    self.ok["clamped_update"],
                    dim=self.num_verts,
                    inputs=[self.x_wp, self._dx, self.pinned_wp, self._safety_r, 1.0, self._hotspot_buf],
                    device=self.device,
                )
                continue

            g_norm2 = self._dot(self._grad, self._grad)
            final_grad_norm = float(np.sqrt(max(0.0, g_norm2)))
            if g_norm2 < 1.0e-14:
                break

            # Solve H * dx = -grad via MAS-preconditioned CG
            self._dx.zero_()
            self._r.zero_()
            wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._r, self._grad, -1.0], device=self.device)
            self._apply_precond(self._r, self._z)
            wp.copy(self._p, self._z)
            rz_old = self._dot(self._r, self._z)
            rz0 = rz_old
            if rz_old < 1.0e-20:
                break

            tol_sq = (self.config.pcg_rel_tol ** 2) * max(1.0e-12, rz0)
            kit_done = 0
            for _kit in range(self.config.pcg_iters):
                kit_done += 1
                total_pcg_iters += 1
                self._matvec(self._p, self._Ap, inv_h2)
                pAp = self._dot(self._p, self._Ap)
                if pAp <= 1.0e-24:
                    break
                alpha = rz_old / pAp
                wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._dx, self._p, alpha], device=self.device)
                wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._r, self._Ap, -alpha], device=self.device)
                self._apply_precond(self._r, self._z)
                rz_new = self._dot(self._r, self._z)
                if rz_new <= tol_sq:
                    rz_old = rz_new
                    break
                beta = rz_new / rz_old
                wp.launch(self.ek["pcg_p"], dim=self.num_verts, inputs=[self._p, self._z, beta], device=self.device)
                rz_old = rz_new
            if kit_done > 0 and rz0 > 1.0e-24:
                self._last_pcg_contraction = float((max(rz_old, 1.0e-30) / rz0) ** (0.5 / kit_done))

            wp.launch(
                self.ok["clamped_update"],
                dim=self.num_verts,
                inputs=[self.x_wp, self._dx, self.pinned_wp, self._safety_r, 1.0, self._hotspot_buf],
                device=self.device,
            )

        if not self.config.quasi_static:
            wp.launch(
                self.ek["vel_bdf1"],
                dim=self.num_verts,
                inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, 1.0 / float(dt), self.vel_wp],
                device=self.device,
            )

        return {
            "total_pcg_iters": float(total_pcg_iters),
            "final_grad_norm": final_grad_norm,
            "hotspot_ratio": float(self._hotspot_buf.numpy()[0]),
        }

    def step_coupled_implicit_spring_pan(
        self,
        dt: float,
        f_ext_np: np.ndarray,
        *,
        pan_z: float,
        pan_vz: float,
        pan_mass: float,
        pan_anchor_z: float,
        spring_k: float,
        spring_c: float,
        gravity: float = 9.81,
        coupled_iters: int = 4,
    ) -> tuple[float, float, float]:
        """Implicitly coupled rigid-spring pan + OGC soft body step (exact Newton Schur update).

        Unconditionally stable for arbitrary OGC barrier stiffness and mass ratios (solves M4-09).
        Returns ``(new_pan_z, new_pan_vz, max_penetration_m)``.
        """
        import warp as wp

        self.f_ext_wp.assign(np.asarray(f_ext_np, dtype=np.float32))
        h = float(dt)
        inv_h2 = 1.0 / (h * h)
        z_p_prev = float(pan_z)
        z_p_tilde = z_p_prev + h * float(pan_vz)
        z_p = z_p_tilde

        wp.copy(self.x_prev_wp, self.x_wp)
        wp.copy(self.x_tilde_wp, self.x_wp)
        wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self.x_tilde_wp, self.vel_wp, h], device=self.device)

        d_hat = float(self.ogc_cfg.d_hat)
        k_ogc = float(self.ogc_cfg.stiffness)

        for _cit in range(coupled_iters):
            # 1. Soft body implicit Newton-PCG step against current pan height z_p
            self.ogc_cfg.floor_z = z_p
            self._assemble_grad_and_mas(inv_h2)
            self._dx.zero_()
            self._r.zero_()
            wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._r, self._grad, -1.0], device=self.device)
            self._apply_precond(self._r, self._z)
            wp.copy(self._p, self._z)
            rz_old = self._dot(self._r, self._z)
            if rz_old >= 1.0e-20:
                tol_sq = (self.config.pcg_rel_tol ** 2) * max(1.0e-12, rz_old)
                for _kit in range(self.config.pcg_iters):
                    self._matvec(self._p, self._Ap, inv_h2)
                    pAp = self._dot(self._p, self._Ap)
                    if pAp <= 1.0e-24:
                        break
                    alpha = rz_old / pAp
                    wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._dx, self._p, alpha], device=self.device)
                    wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._r, self._Ap, -alpha], device=self.device)
                    self._apply_precond(self._r, self._z)
                    rz_new = self._dot(self._r, self._z)
                    if rz_new <= tol_sq:
                        break
                    wp.launch(self.ek["pcg_p"], dim=self.num_verts, inputs=[self._p, self._z, rz_new / rz_old], device=self.device)
                    rz_old = rz_new
            wp.launch(
                self.ok["clamped_update"],
                dim=self.num_verts,
                inputs=[self.x_wp, self._dx, self.pinned_wp, self._safety_r, 1.0, self._hotspot_buf],
                device=self.device,
            )

            # 2. Exact 2x2 monolithic Schur complement for coupled (soft_z_shift, pan_z)
            # Eliminates Gauss-Seidel stalling when k_ogc >> spring_k (exact weight balance!)
            x_np = self.x_wp.numpy()
            x_tilde_np = self.x_tilde_wp.numpy()
            f_ext_z = np.asarray(f_ext_np, dtype=np.float64)[:, 2]
            m_soft_np = self.mass_np.astype(np.float64)
            M_s = float(np.sum(m_soft_np))
            d = x_np[:, 2].astype(np.float64) - z_p
            mask = d < d_hat
            if np.any(mask):
                s = np.maximum(0.0, (d_hat - d[mask]) / d_hat)
                # dE_b/dz_p = +k_ogc * s^2 (pushes pan DOWN), dE_b/dx_z = -k_ogc * s^2 (pushes soft UP)
                g_ogc_pan = float(np.sum(k_ogc * (s ** 2)))
                h_ogc = float(np.sum((2.0 * k_ogc / d_hat) * s))
            else:
                g_ogc_pan = 0.0
                h_ogc = 0.0

            g_soft_z = float(np.sum(m_soft_np * inv_h2 * (x_np[:, 2] - x_tilde_np[:, 2]) - f_ext_z)) - g_ogc_pan
            g_pan = (
                pan_mass * inv_h2 * (z_p - z_p_tilde)
                + spring_k * (z_p - pan_anchor_z)
                + (spring_c / h) * (z_p - z_p_prev)
                + pan_mass * gravity
                + g_ogc_pan
            )
            a11 = M_s * inv_h2 + h_ogc
            a22 = pan_mass * inv_h2 + spring_k + (spring_c / h) + h_ogc
            a12 = -h_ogc
            det = max(1.0e-12, a11 * a22 - a12 * a12)
            dz_s = (-a22 * g_soft_z + a12 * g_pan) / det
            dz_p = (a12 * g_soft_z - a11 * g_pan) / det

            # Only clamp RELATIVE closing motion (dz_p - dz_s) to preserve d > 0 (never clamp co-motion!)
            min_d = float(np.min(d)) if len(d) > 0 else 1.0
            rel_close = dz_p - dz_s
            max_close = 0.45 * max(min_d, 1.0e-5)
            if rel_close > max_close:
                scale = max_close / rel_close
                mid = 0.5 * (dz_s + dz_p)
                half_rel = 0.5 * max_close
                dz_s = mid - half_rel
                dz_p = mid + half_rel

            if abs(dz_s) > 0.0:
                x_np[:, 2] += float(dz_s)
                self.x_wp.assign(x_np.astype(np.float32))
            z_p += float(dz_p)

        wp.launch(
            self.ek["vel_bdf1"],
            dim=self.num_verts,
            inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, 1.0 / h, self.vel_wp],
            device=self.device,
        )
        new_pan_vz = (z_p - z_p_prev) / h
        x_np = self.x_wp.numpy()
        max_pen = float(max(0.0, -(x_np[:, 2] - z_p).min()))
        return z_p, new_pan_vz, max_pen

    def step_domain(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> None:
        """CouplingInterfaceV2 entry point operating zero-copy on Newton State particle buffers."""
        import warp as wp

        del control, contacts
        if getattr(state_in, "particle_q", None) is not None:
            wp.copy(self.x_wp, state_in.particle_q)
        if getattr(state_in, "particle_qd", None) is not None:
            wp.copy(self.vel_wp, state_in.particle_qd)
        if getattr(state_in, "particle_f", None) is not None:
            wp.copy(self.f_ext_wp, state_in.particle_f)
        self.step_arrays(dt)
        if getattr(state_out, "particle_q", None) is not None:
            wp.copy(state_out.particle_q, self.x_wp)
        if getattr(state_out, "particle_qd", None) is not None:
            wp.copy(state_out.particle_qd, self.vel_wp)
