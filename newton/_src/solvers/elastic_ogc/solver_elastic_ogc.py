# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Matrix-Free Implicit Newton-PCG Elastic & Cloth Solver with Stiff-GIPC MAS Preconditioner & OGC.

Supports:
  - 3D Stable Neo-Hookean tetrahedra (large-strain uniaxial/shear and soft volumetric solids)
  - 3D Selective Reduced Integration Hexahedra (SRI-Hex8 / B-bar, locking-free bending)
  - 2D Continuum Plane-Stress St. Venant-Kirchhoff (SVK) triangle membrane + Wardetzky
    quadratic discrete-shell bending (or legacy edge-spring stretching)
  - 1st-order BDF1 and 2nd-order energy-preserving Newmark-beta (beta=1/4, gamma=1/2)
    with momentum-conserving stiffness-proportional Rayleigh damping (beta_k * K_el * v)
  - Connectivity/Morton Multilevel Additive Schwarz (MAS) + GPU 6-DOF RBM/SA-AMG coarse space
  - OGC (Offset Geometric Contact) floor, oriented box obstacles, mollified friction, and
    unified 4-node VF + EE cloth self-contact safety bubbles (zero global CCD line search)
  - Tier C monolithic Schur coupling of a spring-mounted rigid carrier with OGC elastic bodies
  - ``SolverBase`` subclass with ``SolverElasticOGC.from_model(model, ...)`` construction,
    CouplingInterfaceV2 conformance and standard Newton ``step(state_in, state_out, ...)``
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

try:
    from ..solver import SolverBase
except ImportError:  # pragma: no cover - exercised only by warp-free CPU loading of the numpy helpers
    # ``..solver`` imports warp and the full ``newton`` package. CPU unit tests load this module by file
    # path (outside the ``newton`` package, without warp) to reach the pure-numpy helpers; this stand-in
    # keeps that working. Inside the real package the genuine ``SolverBase`` is always used.
    class SolverBase:  # type: ignore[no-redef]
        """Warp-free stand-in for :class:`newton.solvers.SolverBase` (file-path loading only)."""

        def __init__(self, model: Any, **_kwargs: Any) -> None:
            self.model = model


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
    integrator: str = "bdf1"  # "bdf1" or "newmark" (beta=1/4, gamma=1/2)
    rayleigh_stiffness_beta: float = 0.0  # Momentum-conserving stiffness-proportional damping [s]
    use_svk_cloth: bool = False  # True -> exact 2D plane-stress SVK triangles; False -> legacy edge springs
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)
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


def precompute_tri_svk_rest_cpu(verts0: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute 2x2 rest inverse edge matrices ``Dm_inv`` and rest areas ``A0`` for 2D SVK triangles."""
    v0 = np.asarray(verts0, dtype=np.float64)
    t_arr = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    n_t = len(t_arr)
    dm_inv = np.zeros((n_t, 2, 2), dtype=np.float32)
    areas = np.zeros(n_t, dtype=np.float32)
    for i in range(n_t):
        p0, p1, p2 = v0[t_arr[i, 0]], v0[t_arr[i, 1]], v0[t_arr[i, 2]]
        e1 = p1 - p0
        e2 = p2 - p0
        l1 = float(np.linalg.norm(e1))
        if l1 < 1.0e-12:
            continue
        u1 = e1 / l1
        proj = float(np.dot(e2, u1))
        e2_perp = e2 - proj * u1
        l2_perp = float(np.linalg.norm(e2_perp))
        if l2_perp < 1.0e-12:
            continue
        areas[i] = float(0.5 * l1 * l2_perp)
        # Dm = [[l1, proj], [0, l2_perp]] -> Dm^-1 = [[1/l1, -proj/(l1*l2_perp)], [0, 1/l2_perp]]
        dm_inv[i, 0, 0] = float(1.0 / l1)
        dm_inv[i, 0, 1] = float(-proj / (l1 * l2_perp))
        dm_inv[i, 1, 0] = 0.0
        dm_inv[i, 1, 1] = float(1.0 / l2_perp)
    return dm_inv, areas


def eval_tri_svk_plane_stress_cpu(
    x0: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    X2: np.ndarray,
    youngs_modulus: float,
    poissons_ratio: float,
    thickness: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Pure-CPU 2D plane-stress St. Venant-Kirchhoff triangle (energy, grad[3,3], spd_hess[9,9])."""
    verts_ref = np.stack([X0, X1, X2], axis=0).astype(np.float64)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    dm_inv_all, areas_all = precompute_tri_svk_rest_cpu(verts_ref, tris)
    a = float(dm_inv_all[0, 0, 0])
    b = float(dm_inv_all[0, 0, 1])
    c = float(dm_inv_all[0, 1, 0])
    d = float(dm_inv_all[0, 1, 1])
    area = float(areas_all[0])
    vol = float(thickness) * area

    mu_2d = float(youngs_modulus) / (2.0 * (1.0 + float(poissons_ratio)))
    lam_ps = float(youngs_modulus) * float(poissons_ratio) / max(1.0e-9, 1.0 - float(poissons_ratio) ** 2)

    e1 = np.asarray(x1, dtype=np.float64) - np.asarray(x0, dtype=np.float64)
    e2 = np.asarray(x2, dtype=np.float64) - np.asarray(x0, dtype=np.float64)
    f1 = a * e1 + c * e2
    f2 = b * e1 + d * e2
    E00 = 0.5 * (float(np.dot(f1, f1)) - 1.0)
    E11 = 0.5 * (float(np.dot(f2, f2)) - 1.0)
    E01 = 0.5 * float(np.dot(f1, f2))
    trE = E00 + E11
    energy = vol * (mu_2d * (E00 * E00 + E11 * E11 + 2.0 * E01 * E01) + 0.5 * lam_ps * trE * trE)

    S00 = 2.0 * mu_2d * E00 + lam_ps * trE
    S11 = 2.0 * mu_2d * E11 + lam_ps * trE
    S01 = 2.0 * mu_2d * E01
    p1 = S00 * f1 + S01 * f2
    p2 = S01 * f1 + S11 * f2
    g1 = vol * (a * p1 + b * p2)
    g2 = vol * (c * p1 + d * p2)
    g0 = -(g1 + g2)
    grad = np.stack([g0, g1, g2], axis=0)

    # Exact SPD-projected 2x2 geometric stress S^+
    trS = S00 + S11
    diffS = S00 - S11
    rad = float(np.sqrt(diffS * diffS + 4.0 * S01 * S01))
    ev1 = 0.5 * (trS + rad)
    ev2 = 0.5 * (trS - rad)
    if ev2 >= 0.0:
        Sp00, Sp11, Sp01 = S00, S11, S01
    elif ev1 <= 0.0:
        Sp00, Sp11, Sp01 = 0.0, 0.0, 0.0
    else:
        inv_r = 1.0 / max(rad, 1.0e-20)
        Sp00 = ev1 * 0.5 * (diffS + rad) * inv_r
        Sp11 = ev1 * 0.5 * (rad - diffS) * inv_r
        Sp01 = ev1 * S01 * inv_r

    bs = [(-(a + c), -(b + d)), (a, b), (c, d)]
    H = np.zeros((9, 9), dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    c_diag = lam_ps + 2.0 * mu_2d
    for ia in range(3):
        ba0, ba1 = bs[ia]
        qa = ba0 * f2 + ba1 * f1
        for ib in range(3):
            bb0, bb1 = bs[ib]
            qb = bb0 * f2 + bb1 * f1
            Hab = vol * (
                c_diag * (ba0 * bb0 * np.outer(f1, f1) + ba1 * bb1 * np.outer(f2, f2))
                + lam_ps * (ba0 * bb1 * np.outer(f1, f2) + ba1 * bb0 * np.outer(f2, f1))
                + mu_2d * np.outer(qa, qb)
                + (ba0 * (Sp00 * bb0 + Sp01 * bb1) + ba1 * (Sp01 * bb0 + Sp11 * bb1)) * I3
            )
            H[3 * ia : 3 * ia + 3, 3 * ib : 3 * ib + 3] = Hab
    return float(energy), grad, H


# ---------------------------------------------------------------------------
# Lazy Warp GPU kernels for Tet SNH, 2D SVK Cloth, Edge/Bend Cloth, Newmark & PCG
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

    @wp.func
    def _spd_project_sym22(s00: float, s11: float, s01: float) -> wp.vec3:
        """Closed-form SPD projection S^+ of symmetric 2x2 matrix [[s00, s01], [s01, s11]]."""
        tr = s00 + s11
        diff = s00 - s11
        rad = wp.sqrt(diff * diff + 4.0 * s01 * s01)
        ev1 = 0.5 * (tr + rad)
        ev2 = 0.5 * (tr - rad)
        if ev2 >= 0.0:
            return wp.vec3(s00, s11, s01)
        if ev1 <= 0.0:
            return wp.vec3(0.0, 0.0, 0.0)
        inv_r = 1.0 / wp.max(rad, 1.0e-18)
        return wp.vec3(
            ev1 * 0.5 * (diff + rad) * inv_r,
            ev1 * 0.5 * (rad - diff) * inv_r,
            ev1 * s01 * inv_r,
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

    # --- 2D Continuum Plane-Stress St. Venant-Kirchhoff Triangle Membrane Kernels ---

    @wp.kernel
    def assemble_tri_svk_grad_kernel(
        x: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        dm_inv: wp.array[wp.mat22],
        rest_area: wp.array[float],
        thickness: float,
        mu_2d: float,
        lam_ps: float,
        grad: wp.array[wp.vec3],
    ):
        e = wp.tid()
        tri = tris[e]
        i0 = tri[0]; i1 = tri[1]; i2 = tri[2]
        vol = thickness * rest_area[e]
        if vol <= 1.0e-18:
            return
        Dinv = dm_inv[e]
        a = Dinv[0, 0]; b = Dinv[0, 1]; c = Dinv[1, 0]; d = Dinv[1, 1]
        e1 = x[i1] - x[i0]; e2 = x[i2] - x[i0]
        f1 = a * e1 + c * e2
        f2 = b * e1 + d * e2
        E00 = 0.5 * (wp.dot(f1, f1) - 1.0)
        E11 = 0.5 * (wp.dot(f2, f2) - 1.0)
        E01 = 0.5 * wp.dot(f1, f2)
        trE = E00 + E11
        S00 = 2.0 * mu_2d * E00 + lam_ps * trE
        S11 = 2.0 * mu_2d * E11 + lam_ps * trE
        S01 = 2.0 * mu_2d * E01
        p1 = S00 * f1 + S01 * f2
        p2 = S01 * f1 + S11 * f2
        g1 = vol * (a * p1 + b * p2)
        g2 = vol * (c * p1 + d * p2)
        g0 = -(g1 + g2)
        wp.atomic_add(grad, i0, g0)
        wp.atomic_add(grad, i1, g1)
        wp.atomic_add(grad, i2, g2)

    @wp.kernel
    def assemble_tri_svk_mas_level_kernel(
        x: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        dm_inv: wp.array[wp.mat22],
        rest_area: wp.array[float],
        pinned: wp.array[int],
        thickness: float,
        mu_2d: float,
        lam_ps: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        e = wp.tid()
        tri = tris[e]
        i0 = tri[0]; i1 = tri[1]; i2 = tri[2]
        vol = thickness * rest_area[e]
        if vol <= 1.0e-18:
            return
        Dinv = dm_inv[e]
        a = Dinv[0, 0]; b = Dinv[0, 1]; c = Dinv[1, 0]; d = Dinv[1, 1]
        e1 = x[i1] - x[i0]; e2 = x[i2] - x[i0]
        f1 = a * e1 + c * e2
        f2 = b * e1 + d * e2
        E00 = 0.5 * (wp.dot(f1, f1) - 1.0)
        E11 = 0.5 * (wp.dot(f2, f2) - 1.0)
        E01 = 0.5 * wp.dot(f1, f2)
        trE = E00 + E11
        S00 = 2.0 * mu_2d * E00 + lam_ps * trE
        S11 = 2.0 * mu_2d * E11 + lam_ps * trE
        S01 = 2.0 * mu_2d * E01
        Sp = _spd_project_sym22(S00, S11, S01)
        Sp00 = Sp[0]; Sp11 = Sp[1]; Sp01 = Sp[2]

        f1f1 = wp.outer(f1, f1)
        f2f2 = wp.outer(f2, f2)
        f1f2 = wp.outer(f1, f2)
        f2f1 = wp.outer(f2, f1)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        c_diag = lam_ps + 2.0 * mu_2d

        b0 = wp.vec2(-(a + c), -(b + d))
        b1 = wp.vec2(a, b)
        b2 = wp.vec2(c, d)
        ids = wp.vec3i(i0, i1, i2)

        for ia in range(3):
            va = ids[ia]
            if pinned[va] != 0:
                continue
            ca = fine_to_cluster[va]
            sa = fine_to_slot[va]
            ba = b0 if ia == 0 else (b1 if ia == 1 else b2)
            qa = ba[0] * f2 + ba[1] * f1
            for ib in range(3):
                vb = ids[ib]
                if pinned[vb] != 0 or fine_to_cluster[vb] != ca:
                    continue
                sb = fine_to_slot[vb]
                bb = b0 if ib == 0 else (b1 if ib == 1 else b2)
                qb = bb[0] * f2 + bb[1] * f1
                g_sc = ba[0] * (Sp00 * bb[0] + Sp01 * bb[1]) + ba[1] * (Sp01 * bb[0] + Sp11 * bb[1])
                Hab = vol * (
                    c_diag * (ba[0] * bb[0] * f1f1 + ba[1] * bb[1] * f2f2)
                    + lam_ps * (ba[0] * bb[1] * f1f2 + ba[1] * bb[0] * f2f1)
                    + mu_2d * wp.outer(qa, qb)
                    + g_sc * I3
                )
                base = ca * (block_dim * block_dim)
                r0 = sa * 3; c0 = sb * 3
                for r in range(3):
                    for col in range(3):
                        wp.atomic_add(level_blocks, base + (r0 + r) * block_dim + (c0 + col), Hab[r, col])

    @wp.kernel
    def matvec_tri_svk_kernel(
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        dm_inv: wp.array[wp.mat22],
        rest_area: wp.array[float],
        thickness: float,
        mu_2d: float,
        lam_ps: float,
        Av: wp.array[wp.vec3],
    ):
        e = wp.tid()
        tri = tris[e]
        i0 = tri[0]; i1 = tri[1]; i2 = tri[2]
        vol = thickness * rest_area[e]
        if vol <= 1.0e-18:
            return
        Dinv = dm_inv[e]
        a = Dinv[0, 0]; b = Dinv[0, 1]; c = Dinv[1, 0]; d = Dinv[1, 1]
        e1 = x[i1] - x[i0]; e2 = x[i2] - x[i0]
        f1 = a * e1 + c * e2
        f2 = b * e1 + d * e2
        E00 = 0.5 * (wp.dot(f1, f1) - 1.0)
        E11 = 0.5 * (wp.dot(f2, f2) - 1.0)
        E01 = 0.5 * wp.dot(f1, f2)
        trE = E00 + E11
        S00 = 2.0 * mu_2d * E00 + lam_ps * trE
        S11 = 2.0 * mu_2d * E11 + lam_ps * trE
        S01 = 2.0 * mu_2d * E01
        Sp = _spd_project_sym22(S00, S11, S01)
        Sp00 = Sp[0]; Sp11 = Sp[1]; Sp01 = Sp[2]

        de1 = v[i1] - v[i0]; de2 = v[i2] - v[i0]
        df1 = a * de1 + c * de2
        df2 = b * de1 + d * de2
        dE00 = wp.dot(f1, df1)
        dE11 = wp.dot(f2, df2)
        dE01 = 0.5 * (wp.dot(f1, df2) + wp.dot(f2, df1))
        dtrE = dE00 + dE11
        dS00 = 2.0 * mu_2d * dE00 + lam_ps * dtrE
        dS11 = 2.0 * mu_2d * dE11 + lam_ps * dtrE
        dS01 = 2.0 * mu_2d * dE01

        dp1 = dS00 * f1 + dS01 * f2 + Sp00 * df1 + Sp01 * df2
        dp2 = dS01 * f1 + dS11 * f2 + Sp01 * df1 + Sp11 * df2
        av1 = vol * (a * dp1 + b * dp2)
        av2 = vol * (c * dp1 + d * dp2)
        av0 = -(av1 + av2)
        wp.atomic_add(Av, i0, av0)
        wp.atomic_add(Av, i1, av1)
        wp.atomic_add(Av, i2, av2)

    # --- Legacy Cloth Edge-Spring Stretch & Wardetzky Quadratic Discrete-Shell Bending Kernels ---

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

    # --- Time-Integration, Gravity, Box Obstacle Sync & PCG Kernels ---

    @wp.kernel
    def add_gravity_force_kernel(
        mass: wp.array[float],
        pinned: wp.array[int],
        gx: float,
        gy: float,
        gz: float,
        f_ext: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            f_ext[i] = wp.vec3(0.0)
            return
        m = mass[i]
        f_ext[i] = f_ext[i] + wp.vec3(m * gx, m * gy, m * gz)

    @wp.kernel
    def sync_box_obstacles_from_bodies_kernel(
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        box_body_idx: wp.array[int],
        box_pos: wp.array[wp.vec3],
        box_quat: wp.array[wp.quat],
        box_vel: wp.array[wp.vec3],
    ):
        b = wp.tid()
        bi = box_body_idx[b]
        if bi < 0:
            return
        xf = body_q[bi]
        qd = body_qd[bi]
        box_pos[b] = wp.transform_get_translation(xf)
        box_quat[b] = wp.transform_get_rotation(xf)
        box_vel[b] = wp.vec3(qd[0], qd[1], qd[2])

    @wp.kernel
    def compute_x_tilde_newmark_kernel(
        x_prev: wp.array[wp.vec3],
        vel: wp.array[wp.vec3],
        acc: wp.array[wp.vec3],
        h: float,
        x_tilde: wp.array[wp.vec3],
    ):
        i = wp.tid()
        x_tilde[i] = x_prev[i] + h * vel[i] + (0.25 * h * h) * acc[i]

    @wp.kernel
    def compute_v_trial_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        vel_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        c_v: float,
        v_prev_coeff: float,
        v_trial: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            v_trial[i] = wp.vec3(0.0)
        else:
            v_trial[i] = c_v * (x[i] - x_prev[i]) - v_prev_coeff * vel_prev[i]

    @wp.kernel
    def update_vel_acc_newmark_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        x_tilde: wp.array[wp.vec3],
        pinned: wp.array[int],
        c_v: float,
        c_m: float,
        vel: wp.array[wp.vec3],
        acc: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            vel[i] = wp.vec3(0.0)
            acc[i] = wp.vec3(0.0)
        else:
            vel[i] = c_v * (x[i] - x_prev[i]) - vel[i]
            acc[i] = c_m * (x[i] - x_tilde[i])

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
        "tri_svk_grad": assemble_tri_svk_grad_kernel,
        "tri_svk_mas": assemble_tri_svk_mas_level_kernel,
        "tri_svk_matvec": matvec_tri_svk_kernel,
        "stretch_grad": assemble_cloth_stretch_grad_kernel,
        "stretch_mas": assemble_cloth_stretch_mas_level_kernel,
        "stretch_matvec": matvec_cloth_stretch_kernel,
        "bend_grad": assemble_cloth_bend_grad_kernel,
        "bend_mas": assemble_cloth_bend_mas_level_kernel,
        "bend_matvec": matvec_cloth_bend_kernel,
        "add_gravity": add_gravity_force_kernel,
        "sync_boxes": sync_box_obstacles_from_bodies_kernel,
        "x_tilde_newmark": compute_x_tilde_newmark_kernel,
        "v_trial": compute_v_trial_kernel,
        "vel_acc_newmark": update_vel_acc_newmark_kernel,
        "dot": vec3_dot_kernel,
        "axpy": axpy_vec3_kernel,
        "pcg_p": pcg_update_p_kernel,
        "pcg_gpu_alpha": pcg_gpu_alpha_update_kernel,
        "pcg_gpu_beta": pcg_gpu_beta_update_kernel,
        "pcg_gpu_swap": pcg_gpu_swap_rz_kernel,
        "vel_bdf1": update_vel_bdf1_kernel,
    }
    return _ELASTIC_KERNELS


def _model_elements_in_range(indices: Any, nodes_per_elem: int, start: int, end: int) -> np.ndarray | None:
    """Return elements of a model index array lying fully in ``[start, end)``, re-indexed to local ids.

    Elements that reference any vertex outside the range are dropped. Returns ``None`` when the array is
    missing or no element lies inside the range.
    """
    if indices is None:
        return None
    arr = indices.numpy() if hasattr(indices, "numpy") else indices
    arr = np.asarray(arr, dtype=np.int32).reshape(-1, nodes_per_elem)
    if len(arr) == 0:
        return None
    inside = np.all((arr >= start) & (arr < end), axis=1)
    local = arr[inside] - np.int32(start)
    if len(local) == 0:
        return None
    return local.astype(np.int32)


class SolverElasticOGC(SolverBase):
    """Matrix-Free Implicit Newton-PCG solver with Stiff-GIPC MAS preconditioner & OGC bubbles.

    Implements ``CouplingInterfaceV2`` (``name``, ``domain_kind="elastic"``, ``graph_mode="recordable"``,
    ``enrich_state``, ``step_domain``) and standard Newton
    ``step(state_in, state_out, control, contacts, dt)``.

    Two construction paths build identical solver state:

    - raw arrays, ``SolverElasticOGC(verts0, tets=..., ...)``: no :class:`newton.Model` is bound
      (``self.model is None``) and ``SolverBase.__init__`` is not called;
    - :meth:`from_model`: reads rest positions, masses, pinning and default topology of a particle
      range from a :class:`newton.Model`, then calls the raw constructor with ``model=model``,
      which runs ``SolverBase.__init__(self, model)``.
    """

    name: str = "elastic_ogc"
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
        model: Any | None = None,
    ) -> None:
        import warp as wp

        if model is not None:
            SolverBase.__init__(self, model)
        else:
            # Raw-array construction binds no Model, so SolverBase.__init__ (which validates collision
            # pipelines against a Model) is skipped; set the attributes inherited SolverBase helpers read.
            self.model = None
            self.collision_pipeline = None
            self._pipeline_contacts = None
            self._module_options = {}
            self._applied_module_options_revision = -1
            slot_enum = getattr(SolverBase, "CollisionSlot", None)
            if slot_enum is not None:
                self._collision_frequency = dict.fromkeys(slot_enum, 1)
                self._collision_frequency_type = dict.fromkeys(slot_enum, SolverBase.CollisionFrequencyType.AUTO)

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
        self.youngs_modulus = float(youngs_modulus)
        self.poissons_ratio = float(poissons_ratio)
        self.cloth_thickness = float(cloth_thickness)
        self.mu = float(youngs_modulus) / (2.0 * (1.0 + float(poissons_ratio)))
        self.lam = (
            float(youngs_modulus)
            * float(poissons_ratio)
            / ((1.0 + float(poissons_ratio)) * (1.0 - 2.0 * float(poissons_ratio)))
        )
        # Plane-stress Lame parameters for 2D SVK cloth membrane
        self.mu_2d = self.mu
        self.lam_ps = float(youngs_modulus) * float(poissons_ratio) / max(
            1.0e-9, 1.0 - float(poissons_ratio) ** 2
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

        self.num_tris = 0
        self.tris_wp = None
        self.tri_dm_inv_wp = None
        self.tri_rest_area_wp = None
        self.num_edges = 0
        self.edges_wp = None
        self.edge_rest_wp = None
        self.num_hinges = 0
        self.hinges_wp = None
        self.hinge_w_wp = None

        if tris is not None and len(tris) > 0:
            tri_np = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
            self.num_tris = len(tri_np)
            self.tris_wp = wp.array(tri_np, dtype=wp.vec3i, device=device)
            dm_inv_np, area_np = precompute_tri_svk_rest_cpu(v0, tri_np)
            self.tri_dm_inv_wp = wp.array(dm_inv_np, dtype=wp.mat22, device=device)
            self.tri_rest_area_wp = wp.array(area_np, dtype=float, device=device)

            e_np, r_np = build_unique_edges_cpu(v0, tri_np)
            self.num_edges = len(e_np)
            self.edges_wp = wp.array(e_np, dtype=wp.vec2i, device=device)
            self.edge_rest_wp = wp.array(r_np, dtype=float, device=device)
            h_np, hw_np = build_cloth_hinges_cpu(v0, tri_np)
            self.num_hinges = len(h_np)
            if self.num_hinges > 0:
                self.hinges_wp = wp.array(h_np, dtype=wp.vec4i, device=device)
                self.hinge_w_wp = wp.array(hw_np, dtype=wp.vec4, device=device)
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
        self._precond_cm: float = -1.0
        self._precond_cv: float = -1.0
        self._cur_c_v: float = 0.0

        # Persistent solver workspaces (allocated ONCE)
        self.x_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.x_prev_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.x_tilde_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.vel_wp = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self.acc_wp = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self.f_ext_wp = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)

        self._grad = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._v_trial = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
        self._damp_grad = wp.zeros(self.num_verts, dtype=wp.vec3, device=device)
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
        self._pcg_graph_cache: dict[tuple[float, float, int], Any] = {}
        self._hotspot_buf = wp.zeros(1, dtype=float, device=device)
        self._floor_z_wp = wp.array(np.array([float(self.ogc_cfg.floor_z)], dtype=np.float32), dtype=float, device=device)

        # Optional rigid box obstacles (static or kinematic, synced from state_in.body_q/qd)
        self.n_box_obstacles: int = 0
        self._box_body_idx_wp = None
        self._box_pos_wp = None
        self._box_quat_wp = None
        self._box_vel_wp = None
        self._box_he_wp = None

        # Optional cloth VF + EE self-contact stencil buffers
        self._sc_max_pairs = int(max(1, self.ogc_cfg.self_contact_max_pairs))
        self._sc_count = None
        self._sc_ids = None
        self._sc_w = None
        if self.ogc_cfg.self_contact_enabled and self.num_tris > 0:
            self._sc_count = wp.zeros(1, dtype=int, device=device)
            self._sc_ids = wp.zeros(self._sc_max_pairs, dtype=wp.vec4i, device=device)
            self._sc_w = wp.zeros(self._sc_max_pairs, dtype=wp.vec4, device=device)

        # Optional Tier C monolithic Schur spring-mounted rigid carrier configuration
        self._spring_pan_cfg: dict[str, Any] | None = None

        # 100% GPU-resident 6-DOF Rigid-Body-Mode / SA-AMG coarse space from MAS clusters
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

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        particle_range: tuple[int, int],
        tets: np.ndarray | None = None,
        hexes: np.ndarray | None = None,
        tris: np.ndarray | None = None,
        pinned: np.ndarray | None = None,
        youngs_modulus: float,
        poissons_ratio: float,
        density: float,
        cloth_thickness: float = 0.002,
        cloth_stretch_stiffness: float = 2000.0,
        cloth_bend_stiffness: float = 1.0e-3,
        config: ElasticOGCConfig | None = None,
        device: str | object | None = None,
        name: str = "elastic_ogc",
        use_model_mass: bool = True,
    ) -> SolverElasticOGC:
        """Build the solver for the model particles ``[start, end)`` given by ``particle_range``.

        Equivalent to calling the raw constructor with
        ``verts0 = model.particle_q.numpy()[start:end]`` and ``mass = model.particle_mass.numpy()[start:end]``
        (both cast to float32) and ``model=model``, so both paths produce identical internal state.

        Args:
            model: ``newton.Model`` holding the elastic particles.
            particle_range: Global particle index range ``(start, end)`` owned by this solver.
            tets, hexes, tris: Element connectivity in *local* vertex ids (0 = particle ``start``).
                When all three are ``None``, topology is read from the model: ``model.tet_indices``
                elements fully inside the range (re-indexed locally) when there are any, otherwise
                ``model.tri_indices`` elements fully inside the range. Surface triangles that the model
                builder adds around tetrahedral meshes are therefore not used as cloth elements. Hexahedra
                are never stored on the model and must be passed explicitly. When any of the three is
                given, the others are treated as absent.
            pinned: Per-vertex 0/1 pin flags of length ``end - start`` (same convention as the raw
                constructor). Defaults to ``(mass <= 0.0)`` over the range, i.e. zero-mass particles.
            youngs_modulus, poissons_ratio, density, cloth_thickness, cloth_stretch_stiffness,
                cloth_bend_stiffness, config, name: Forwarded unchanged to the raw constructor.
            device: Device for solver buffers. Defaults to ``model.device``.
            use_model_mass: When ``True`` (default), pass the model particle masses of the range as
                ``mass``. When ``False``, pass ``mass=None`` so the solver lumps element masses from
                ``density`` (the pinning default still uses the model masses).
        """
        start, end = int(particle_range[0]), int(particle_range[1])
        q_all = model.particle_q.numpy()
        if not (0 <= start <= end <= len(q_all)):
            raise ValueError(f"particle_range {particle_range!r} is outside [0, {len(q_all)}]")
        verts0 = np.asarray(q_all[start:end]).astype(np.float32)
        mass_np = np.asarray(model.particle_mass.numpy()[start:end]).astype(np.float32)
        if pinned is None:
            pinned = (mass_np <= 0.0).astype(np.int32)
        if tets is None and hexes is None and tris is None:
            tets = _model_elements_in_range(getattr(model, "tet_indices", None), 4, start, end)
            if tets is None:
                tris = _model_elements_in_range(getattr(model, "tri_indices", None), 3, start, end)
        return cls(
            verts0,
            tets=tets,
            hexes=hexes,
            tris=tris,
            pinned=pinned,
            mass=mass_np if use_model_mass else None,
            density=density,
            youngs_modulus=youngs_modulus,
            poissons_ratio=poissons_ratio,
            cloth_thickness=cloth_thickness,
            cloth_stretch_stiffness=cloth_stretch_stiffness,
            cloth_bend_stiffness=cloth_bend_stiffness,
            config=config,
            device=model.device if device is None else device,
            name=name,
            model=model,
        )

    @property
    def device(self) -> Any:
        """Device the solver buffers live on, exactly as passed at construction.

        Overrides ``SolverBase.device`` (which reads ``self.model.device``) so the raw-array path
        works without a model; :meth:`from_model` defaults it to ``model.device``.
        """
        return self._device

    @device.setter
    def device(self, value: Any) -> None:
        self._device = value

    def reset(self) -> None:
        """Reset transient integrator state (accelerations & preconditioner cache) for replays."""
        import warp as wp

        wp.copy(self.x_wp, self.x0_wp)
        wp.copy(self.x_prev_wp, self.x0_wp)
        self.vel_wp.zero_()
        self.acc_wp.zero_()
        self._precond_ready = False
        self._precond_reuse_count = 0

    def set_box_obstacles(
        self,
        box_pos_np: np.ndarray,
        box_quat_xyzw_np: np.ndarray,
        box_he_np: np.ndarray,
        *,
        box_body_idx_np: np.ndarray | None = None,
        box_vel_np: np.ndarray | None = None,
    ) -> None:
        """Register static or kinematic oriented rigid boxes as OGC contact obstacles."""
        import warp as wp

        pos = np.asarray(box_pos_np, dtype=np.float32).reshape(-1, 3)
        n = len(pos)
        if n == 0:
            self.n_box_obstacles = 0
            return
        quat = np.asarray(box_quat_xyzw_np, dtype=np.float32).reshape(n, 4)
        he = np.asarray(box_he_np, dtype=np.float32).reshape(n, 3)
        vel = (
            np.asarray(box_vel_np, dtype=np.float32).reshape(n, 3)
            if box_vel_np is not None
            else np.zeros((n, 3), dtype=np.float32)
        )
        bidx = (
            np.asarray(box_body_idx_np, dtype=np.int32).reshape(n)
            if box_body_idx_np is not None
            else np.full(n, -1, dtype=np.int32)
        )
        self.n_box_obstacles = n
        self._box_pos_wp = wp.array(pos, dtype=wp.vec3, device=self.device)
        self._box_quat_wp = wp.array(quat, dtype=wp.quat, device=self.device)
        self._box_vel_wp = wp.array(vel, dtype=wp.vec3, device=self.device)
        self._box_he_wp = wp.array(he, dtype=wp.vec3, device=self.device)
        self._box_body_idx_wp = wp.array(bidx, dtype=int, device=self.device)

    def configure_spring_pan(
        self,
        *,
        pan_body_idx: int,
        pan_mass: float,
        pan_anchor_z: float,
        pan_top_offset_z: float,
        spring_k: float,
        spring_c: float,
        pan_center_xy: tuple[float, float] = (0.0, 0.0),
        pan_half_extents_xy: tuple[float, float] | None = None,
        gravity: float = 9.81,
        coupled_iters: int = 4,
    ) -> None:
        """Enable Tier C monolithic Schur coupling of a spring-mounted rigid carrier inside ``step()``.

        The carrier is rigid body ``pan_body_idx`` moving vertically on a linear spring; its top face
        (``pan_top_offset_z`` above the body origin) is the OGC contact surface for the elastic vertices.
        The name and keyword names are kept for existing callers;
        :meth:`configure_spring_mounted_carrier` is the same call with neutral argument names.
        """
        self._spring_pan_cfg = {
            "pan_body_idx": int(pan_body_idx),
            "pan_mass": float(pan_mass),
            "pan_anchor_z": float(pan_anchor_z),
            "pan_top_offset_z": float(pan_top_offset_z),
            "spring_k": float(spring_k),
            "spring_c": float(spring_c),
            "pan_center_xy": (float(pan_center_xy[0]), float(pan_center_xy[1])),
            "pan_half_extents_xy": (
                (float(pan_half_extents_xy[0]), float(pan_half_extents_xy[1]))
                if pan_half_extents_xy is not None
                else None
            ),
            "gravity": float(gravity),
            "coupled_iters": int(coupled_iters),
        }

    def configure_spring_mounted_carrier(
        self,
        *,
        carrier_body_idx: int,
        carrier_mass: float,
        spring_anchor_z: float,
        contact_top_offset_z: float,
        spring_k: float,
        spring_c: float,
        carrier_center_xy: tuple[float, float] = (0.0, 0.0),
        carrier_half_extents_xy: tuple[float, float] | None = None,
        gravity: float = 9.81,
        coupled_iters: int = 4,
    ) -> None:
        """Neutral-name alias of :meth:`configure_spring_pan` (identical behaviour and stored state).

        Forwards every argument unchanged, so callers and call-recording wrappers of
        :meth:`configure_spring_pan` observe the same values.
        """
        self.configure_spring_pan(
            pan_body_idx=carrier_body_idx,
            pan_mass=carrier_mass,
            pan_anchor_z=spring_anchor_z,
            pan_top_offset_z=contact_top_offset_z,
            spring_k=spring_k,
            spring_c=spring_c,
            pan_center_xy=carrier_center_xy,
            pan_half_extents_xy=carrier_half_extents_xy,
            gravity=gravity,
            coupled_iters=coupled_iters,
        )

    def enrich_state(self, state: Any) -> None:
        del state

    def _is_constant_linear_system(self) -> bool:
        """True when elasticity is exact linear (SRI-Hex8 only) and no nonlinear contacts are active."""
        return bool(
            self.num_hexes > 0
            and self.num_tets == 0
            and self.num_tris == 0
            and not self.ogc_cfg.enabled
            and self.n_box_obstacles == 0
            and not self.ogc_cfg.self_contact_enabled
        )

    def _elastic_matvec(self, v_in: Any, v_out: Any, stiff_scale: float) -> None:
        """Accumulate purely elastic tangent ``stiff_scale * K_el * v_in`` into ``v_out``."""
        import warp as wp

        if stiff_scale == 0.0:
            return
        if self.num_tets > 0:
            wp.launch(
                self.ek["tet_matvec"],
                dim=self.num_tets,
                inputs=[
                    self.x_wp,
                    v_in,
                    self.tets_wp,
                    self.Dm_inv_wp,
                    self.rest_vol_wp,
                    self.mu * stiff_scale,
                    self.lam * stiff_scale,
                    v_out,
                ],
                device=self.device,
            )
        if self.num_hexes > 0:
            wp.launch(
                self.hk["matvec"],
                dim=self.num_hexes,
                inputs=[
                    v_in,
                    self.hexes_wp,
                    self.B_gauss_wp,
                    self.w_gauss_wp,
                    self.B_center_wp,
                    self.vol_hex_wp,
                    self.mu * stiff_scale,
                    self.lam * stiff_scale,
                    v_out,
                ],
                device=self.device,
            )
        if self.config.use_svk_cloth and self.num_tris > 0:
            wp.launch(
                self.ek["tri_svk_matvec"],
                dim=self.num_tris,
                inputs=[
                    self.x_wp,
                    v_in,
                    self.tris_wp,
                    self.tri_dm_inv_wp,
                    self.tri_rest_area_wp,
                    self.cloth_thickness,
                    self.mu_2d * stiff_scale,
                    self.lam_ps * stiff_scale,
                    v_out,
                ],
                device=self.device,
            )
        elif self.num_edges > 0:
            wp.launch(
                self.ek["stretch_matvec"],
                dim=self.num_edges,
                inputs=[
                    self.x_wp,
                    v_in,
                    self.edges_wp,
                    self.edge_rest_wp,
                    self.k_stretch * stiff_scale,
                    v_out,
                ],
                device=self.device,
            )
        if self.num_hinges > 0:
            wp.launch(
                self.ek["bend_matvec"],
                dim=self.num_hinges,
                inputs=[v_in, self.hinges_wp, self.hinge_w_wp, self.k_bend * stiff_scale, v_out],
                device=self.device,
            )

    def _assemble_grad_and_mas(
        self,
        c_m: float,
        *,
        c_v: float = 0.0,
        v_prev_coeff: float = 0.0,
        refactor_precond: bool = True,
    ) -> None:
        import warp as wp

        self._cur_c_v = float(c_v)
        beta_k = float(self.config.rayleigh_stiffness_beta)
        stiff_scale = 1.0 + beta_k * float(c_v)

        self._grad.zero_()
        self._nodal_diag.zero_()
        if refactor_precond:
            self.mas.zero_blocks()

        # 1. Elastic internal force gradients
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
                            self.mu * stiff_scale,
                            self.lam * stiff_scale,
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
                    self.x_wp,
                    self.x0_wp,
                    self.hexes_wp,
                    self.B_gauss_wp,
                    self.w_gauss_wp,
                    self.B_center_wp,
                    self.vol_hex_wp,
                    self.mu,
                    self.lam,
                    self._grad,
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
                            self.B_gauss_wp,
                            self.w_gauss_wp,
                            self.B_center_wp,
                            self.vol_hex_wp,
                            self.pinned_wp,
                            self.mu * stiff_scale,
                            self.lam * stiff_scale,
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )

        if self.config.use_svk_cloth and self.num_tris > 0:
            wp.launch(
                self.ek["tri_svk_grad"],
                dim=self.num_tris,
                inputs=[
                    self.x_wp,
                    self.tris_wp,
                    self.tri_dm_inv_wp,
                    self.tri_rest_area_wp,
                    self.cloth_thickness,
                    self.mu_2d,
                    self.lam_ps,
                    self._grad,
                ],
                device=self.device,
            )
            if refactor_precond:
                for lv in range(self.mas.num_levels):
                    wp.launch(
                        self.ek["tri_svk_mas"],
                        dim=self.num_tris,
                        inputs=[
                            self.x_wp,
                            self.tris_wp,
                            self.tri_dm_inv_wp,
                            self.tri_rest_area_wp,
                            self.pinned_wp,
                            self.cloth_thickness,
                            self.mu_2d * stiff_scale,
                            self.lam_ps * stiff_scale,
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )
        elif self.num_edges > 0:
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
                            self.k_stretch * stiff_scale,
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
                            self.k_bend * stiff_scale,
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )

        # 2. Momentum-conserving stiffness-proportional Rayleigh damping (beta_k * K_el * v_trial)
        if beta_k > 0.0 and c_v > 0.0:
            wp.launch(
                self.ek["v_trial"],
                dim=self.num_verts,
                inputs=[
                    self.x_wp,
                    self.x_prev_wp,
                    self.vel_wp,
                    self.pinned_wp,
                    float(c_v),
                    float(v_prev_coeff),
                    self._v_trial,
                ],
                device=self.device,
            )
            self._damp_grad.zero_()
            self._elastic_matvec(self._v_trial, self._damp_grad, beta_k)
            wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self._grad, self._damp_grad, 1.0], device=self.device)

        # 3. Inertia + external forces + OGC floor barrier (initializes nodal_diag & safety_r)
        wp.launch(
            self.ok["add_inertia_ogc"],
            dim=self.num_verts,
            inputs=[
                self.x_wp,
                self.x_tilde_wp,
                self.mass_wp,
                self.pinned_wp,
                self.f_ext_wp,
                float(c_m),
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

        # 4. Optional floor mollified Coulomb friction
        if self.ogc_cfg.enabled and float(self.ogc_cfg.friction_mu) > 0.0 and c_v > 0.0:
            wp.launch(
                self.ok["add_floor_friction"],
                dim=self.num_verts,
                inputs=[
                    self.x_wp,
                    self.x_prev_wp,
                    self.pinned_wp,
                    float(self.ogc_cfg.floor_z),
                    float(self.ogc_cfg.d_hat),
                    float(self.ogc_cfg.stiffness),
                    float(self.ogc_cfg.friction_mu),
                    float(self.ogc_cfg.friction_eps_v),
                    float(c_v),
                    self._grad,
                    self._nodal_diag,
                ],
                device=self.device,
            )

        # 5. Optional oriented box obstacle OGC barrier + friction
        if self.n_box_obstacles > 0:
            wp.launch(
                self.ok["add_box_ogc"],
                dim=self.num_verts,
                inputs=[
                    self.x_wp,
                    self.x_prev_wp,
                    self.pinned_wp,
                    self._box_pos_wp,
                    self._box_quat_wp,
                    self._box_vel_wp,
                    self._box_he_wp,
                    int(self.n_box_obstacles),
                    float(self.ogc_cfg.box_d_hat),
                    float(self.ogc_cfg.box_stiffness),
                    float(self.ogc_cfg.friction_mu),
                    float(self.ogc_cfg.friction_eps_v),
                    float(c_v),
                    float(self.ogc_cfg.safety_gamma),
                    float(self.ogc_cfg.min_clearance),
                    self._grad,
                    self._nodal_diag,
                    self._safety_r,
                ],
                device=self.device,
            )

        # 6. Optional unified 4-node VF + EE cloth self-contact OGC stencils
        if self.ogc_cfg.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None:
            self._sc_count.zero_()
            d_hat_sc = float(self.ogc_cfg.self_contact_d_hat)
            r_broad = 4.0 * d_hat_sc
            wp.launch(
                self.ok["build_vf_self"],
                dim=(self.num_verts, self.num_tris),
                inputs=[
                    self.x_wp,
                    self.tris_wp,
                    r_broad,
                    d_hat_sc,
                    float(self.ogc_cfg.safety_gamma),
                    float(self.ogc_cfg.min_clearance),
                    self._sc_max_pairs,
                    self._sc_count,
                    self._sc_ids,
                    self._sc_w,
                    self._safety_r,
                ],
                device=self.device,
            )
            if self.num_edges > 0 and self.edges_wp is not None:
                wp.launch(
                    self.ok["build_ee_self"],
                    dim=(self.num_edges, self.num_edges),
                    inputs=[
                        self.x_wp,
                        self.edges_wp,
                        r_broad,
                        d_hat_sc,
                        float(self.ogc_cfg.safety_gamma),
                        float(self.ogc_cfg.min_clearance),
                        self._sc_max_pairs,
                        self._sc_count,
                        self._sc_ids,
                        self._sc_w,
                        self._safety_r,
                    ],
                    device=self.device,
                )
            wp.launch(
                self.ok["stencil4_grad"],
                dim=self._sc_max_pairs,
                inputs=[
                    self.x_wp,
                    self.x_prev_wp,
                    self.pinned_wp,
                    self._sc_count,
                    self._sc_max_pairs,
                    self._sc_ids,
                    self._sc_w,
                    d_hat_sc,
                    float(self.ogc_cfg.self_contact_stiffness),
                    float(self.ogc_cfg.friction_mu),
                    float(self.ogc_cfg.friction_eps_v),
                    float(c_v),
                    self._grad,
                    self._nodal_diag,
                ],
                device=self.device,
            )
            if refactor_precond:
                for lv in range(self.mas.num_levels):
                    wp.launch(
                        self.ok["stencil4_mas"],
                        dim=self._sc_max_pairs,
                        inputs=[
                            self.x_wp,
                            self.x_prev_wp,
                            self.pinned_wp,
                            self._sc_count,
                            self._sc_max_pairs,
                            self._sc_ids,
                            self._sc_w,
                            d_hat_sc,
                            float(self.ogc_cfg.self_contact_stiffness),
                            self.mas.fine_to_cluster_wp[lv],
                            self.mas.fine_to_slot_wp[lv],
                            self.mas.block_dims[lv],
                            self.mas.blocks_wp[lv],
                        ],
                        device=self.device,
                    )

        # Sync dynamic floor_z into 1-element GPU buffer for CUDA-Graph-safe matvec
        wp.launch(
            self.ok["set_scalar"],
            dim=1,
            inputs=[self._floor_z_wp, float(self.ogc_cfg.floor_z)],
            device=self.device,
        )

        # 7. Factorize MAS blocks & GPU 6-DOF RBM/SA-AMG coarse space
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
            if self._coarse_gpu is not None:
                self._coarse_gpu.assemble_and_factorize(
                    self._matvec,
                    float(c_m),
                    smooth_omega=float(self.config.sa_amg_omega),
                    sys_diag=sys_diag,
                    pinned=self.pinned_wp,
                )
            self._precond_ready = True
            self._precond_reuse_count = 0
            self._precond_cm = float(c_m)
            self._precond_cv = float(c_v)
        else:
            self._precond_reuse_count += 1
            self._precond_reuses_total += 1
            if self._coarse_gpu is not None:
                self._coarse_gpu.reuses += 1

    def _apply_precond(self, r_wp: Any, z_wp: Any) -> None:
        self.mas.apply(self.pinned_wp, r_wp, z_wp)
        if self._coarse_gpu is not None:
            self._coarse_gpu.apply_add(r_wp, z_wp)

    def _matvec(self, v_in: Any, v_out: Any, c_m: float) -> None:
        import warp as wp

        c_v = self._cur_c_v
        stiff_scale = 1.0 + float(self.config.rayleigh_stiffness_beta) * c_v
        v_out.zero_()
        self._elastic_matvec(v_in, v_out, stiff_scale)

        if self.ogc_cfg.enabled and float(self.ogc_cfg.friction_mu) > 0.0 and c_v > 0.0:
            wp.launch(
                self.ok["matvec_floor_friction"],
                dim=self.num_verts,
                inputs=[
                    self.x_wp,
                    self.x_prev_wp,
                    v_in,
                    self.pinned_wp,
                    float(self.ogc_cfg.floor_z),
                    float(self.ogc_cfg.d_hat),
                    float(self.ogc_cfg.stiffness),
                    float(self.ogc_cfg.friction_mu),
                    float(self.ogc_cfg.friction_eps_v),
                    float(c_v),
                    v_out,
                ],
                device=self.device,
            )

        if self.n_box_obstacles > 0:
            wp.launch(
                self.ok["matvec_box_ogc"],
                dim=self.num_verts,
                inputs=[
                    self.x_wp,
                    self.x_prev_wp,
                    v_in,
                    self.pinned_wp,
                    self._box_pos_wp,
                    self._box_quat_wp,
                    self._box_vel_wp,
                    self._box_he_wp,
                    int(self.n_box_obstacles),
                    float(self.ogc_cfg.box_d_hat),
                    float(self.ogc_cfg.box_stiffness),
                    float(self.ogc_cfg.friction_mu),
                    float(self.ogc_cfg.friction_eps_v),
                    float(c_v),
                    v_out,
                ],
                device=self.device,
            )

        if self.ogc_cfg.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None:
            wp.launch(
                self.ok["stencil4_matvec"],
                dim=self._sc_max_pairs,
                inputs=[
                    self.x_wp,
                    self.x_prev_wp,
                    v_in,
                    self.pinned_wp,
                    self._sc_count,
                    self._sc_max_pairs,
                    self._sc_ids,
                    self._sc_w,
                    float(self.ogc_cfg.self_contact_d_hat),
                    float(self.ogc_cfg.self_contact_stiffness),
                    float(self.ogc_cfg.friction_mu),
                    float(self.ogc_cfg.friction_eps_v),
                    float(c_v),
                    v_out,
                ],
                device=self.device,
            )

        wp.launch(
            self.ok["matvec_inertia_ogc_arr"],
            dim=self.num_verts,
            inputs=[
                self.x_wp,
                v_in,
                self.mass_wp,
                self.pinned_wp,
                float(c_m),
                int(self.ogc_cfg.enabled),
                self._floor_z_wp,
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

    def _solve_pcg_gpu_graph(self, c_m: float) -> int:
        """Execute fixed-iteration MAS-PCG inside a cached CUDA Graph (zero host syncs)."""
        import warp as wp

        key = (round(float(c_m), 8), round(float(self._cur_c_v), 8), int(self.config.pcg_iters))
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
                    self._matvec(self._p, self._Ap, c_m)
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

        h = float(dt)
        use_newmark = (not self.config.quasi_static) and (str(self.config.integrator).lower() == "newmark")
        if self.config.quasi_static:
            c_m = 0.0
            c_v = 0.0
            v_prev_coeff = 0.0
        elif use_newmark:
            c_m = 4.0 / (h * h)
            c_v = 2.0 / h
            v_prev_coeff = 1.0
        else:
            c_m = 1.0 / (h * h)
            c_v = 1.0 / h
            v_prev_coeff = 0.0

        wp.copy(self.x_prev_wp, self.x_wp)
        if self.config.quasi_static:
            wp.copy(self.x_tilde_wp, self.x_wp)
        elif use_newmark:
            wp.launch(
                self.ek["x_tilde_newmark"],
                dim=self.num_verts,
                inputs=[self.x_prev_wp, self.vel_wp, self.acc_wp, h, self.x_tilde_wp],
                device=self.device,
            )
        else:
            wp.copy(self.x_tilde_wp, self.x_wp)
            wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self.x_tilde_wp, self.vel_wp, h], device=self.device)

        self._hotspot_buf.zero_()
        total_pcg_iters = 0
        final_grad_norm = 0.0
        const_lin = self._is_constant_linear_system()
        eff_newton_iters = 1 if const_lin else int(self.config.newton_iters)
        use_graph = self.config.use_cuda_graph and wp.get_device(self.device).is_cuda

        for _nit in range(eff_newton_iters):
            same_coeffs = (
                abs(self._precond_cm - c_m) <= 1.0e-9 * max(1.0, abs(c_m))
                and abs(self._precond_cv - c_v) <= 1.0e-9 * max(1.0, abs(c_v))
            )
            if const_lin and self._precond_ready and same_coeffs:
                can_reuse = True
            elif use_graph:
                # For graphed nonlinear contact-free solves, refactor on iter 0 of each step
                # and reuse across inner Newton iterations (up to max_precond_reuse).
                can_reuse = (
                    self._precond_ready
                    and same_coeffs
                    and (_nit > 0)
                    and not self.ogc_cfg.enabled
                    and not self.ogc_cfg.self_contact_enabled
                    and self.n_box_obstacles == 0
                    and self.config.max_precond_reuse > 0
                    and self._precond_reuse_count < self.config.max_precond_reuse
                )
            else:
                can_reuse = (
                    self._precond_ready
                    and same_coeffs
                    and not self.ogc_cfg.self_contact_enabled
                    and self.n_box_obstacles == 0
                    and self.config.max_precond_reuse > 0
                    and self._precond_reuse_count < self.config.max_precond_reuse
                    and self._last_pcg_contraction <= self.config.lazy_precond_rho_threshold
                )
            self._assemble_grad_and_mas(
                c_m, c_v=c_v, v_prev_coeff=v_prev_coeff, refactor_precond=not can_reuse
            )
            if use_graph:
                total_pcg_iters += self._solve_pcg_gpu_graph(c_m)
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
                self._matvec(self._p, self._Ap, c_m)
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
            if use_newmark:
                wp.launch(
                    self.ek["vel_acc_newmark"],
                    dim=self.num_verts,
                    inputs=[self.x_wp, self.x_prev_wp, self.x_tilde_wp, self.pinned_wp, c_v, c_m, self.vel_wp, self.acc_wp],
                    device=self.device,
                )
            else:
                wp.launch(
                    self.ek["vel_bdf1"],
                    dim=self.num_verts,
                    inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, 1.0 / h, self.vel_wp],
                    device=self.device,
                )

        hotspot = 0.0 if use_graph else float(self._hotspot_buf.numpy()[0])
        return {
            "total_pcg_iters": float(total_pcg_iters),
            "final_grad_norm": final_grad_norm,
            "hotspot_ratio": hotspot,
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
        pan_top_offset_z: float = 0.0,
        pan_center_xy: tuple[float, float] = (0.0, 0.0),
        pan_half_extents_xy: tuple[float, float] | None = None,
        gravity: float = 9.81,
        coupled_iters: int = 4,
    ) -> tuple[float, float, float]:
        """Implicitly coupled spring-mounted rigid carrier + OGC soft body step (Tier C monolithic Schur).

        Unconditionally stable for arbitrary OGC barrier stiffness and mass ratios.
        ``pan_z`` is the carrier body COM height; the OGC contact surface lies at
        ``pan_z + pan_top_offset_z``. Returns ``(new_carrier_z, new_carrier_vz, max_penetration_m)``.
        """
        import warp as wp

        self.f_ext_wp.assign(np.asarray(f_ext_np, dtype=np.float32))
        h = float(dt)
        inv_h2 = 1.0 / (h * h)
        inv_h = 1.0 / h
        z_p_prev = float(pan_z)
        z_p_tilde = z_p_prev + h * float(pan_vz)
        z_p = z_p_tilde
        top_off = float(pan_top_offset_z)

        wp.copy(self.x_prev_wp, self.x_wp)
        wp.copy(self.x_tilde_wp, self.x_wp)
        wp.launch(self.ek["axpy"], dim=self.num_verts, inputs=[self.x_tilde_wp, self.vel_wp, h], device=self.device)

        d_hat = float(self.ogc_cfg.d_hat)
        k_ogc = float(self.ogc_cfg.stiffness)
        f_ext_z = np.asarray(f_ext_np, dtype=np.float64)[:, 2]
        m_soft_np = self.mass_np.astype(np.float64)
        M_s = float(np.sum(m_soft_np))

        use_graph = self.config.use_cuda_graph and wp.get_device(self.device).is_cuda
        for _cit in range(coupled_iters):
            # 1. Soft body implicit Newton-PCG step against current carrier top surface (z_p + top_off)
            self.ogc_cfg.floor_z = z_p + top_off
            self._assemble_grad_and_mas(inv_h2, c_v=inv_h, v_prev_coeff=0.0, refactor_precond=True)
            if use_graph:
                self._solve_pcg_gpu_graph(inv_h2)
            else:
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

            # 2. Exact 2x2 monolithic Schur complement for coupled (soft_z_shift, carrier_z)
            x_np = self.x_wp.numpy()
            x_tilde_np = self.x_tilde_wp.numpy()
            z_surf = z_p + top_off
            d = x_np[:, 2].astype(np.float64) - z_surf
            mask = d < d_hat
            if pan_half_extents_xy is not None:
                hx_p, hy_p = float(pan_half_extents_xy[0]), float(pan_half_extents_xy[1])
                cx_p, cy_p = float(pan_center_xy[0]), float(pan_center_xy[1])
                mask = mask & (np.abs(x_np[:, 0] - cx_p) <= hx_p + d_hat) & (np.abs(x_np[:, 1] - cy_p) <= hy_p + d_hat)
            if np.any(mask):
                s = np.maximum(0.0, (d_hat - d[mask]) / d_hat)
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

            min_d = float(np.min(d)) if len(d) > 0 else 1.0
            rel_close = dz_p - dz_s
            max_close = 0.45 * max(min_d, 1.0e-5)
            if rel_close > max_close:
                mid = 0.5 * (dz_s + dz_p)
                half_rel = 0.5 * max_close
                dz_s = mid - half_rel
                dz_p = mid + half_rel

            if abs(dz_s) > 0.0:
                x_np[:, 2] += float(dz_s)
                self.x_wp.assign(x_np.astype(np.float32))
            z_p += float(dz_p)

        self.ogc_cfg.floor_z = z_p + top_off
        wp.launch(
            self.ek["vel_bdf1"],
            dim=self.num_verts,
            inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, inv_h, self.vel_wp],
            device=self.device,
        )
        new_pan_vz = (z_p - z_p_prev) / h
        x_np = self.x_wp.numpy()
        max_pen = float(max(0.0, -(x_np[:, 2] - (z_p + top_off)).min()))
        return z_p, new_pan_vz, max_pen

    def step(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> None:
        """Standard Newton solver step operating on ``newton.State`` buffers."""
        import warp as wp

        del control, contacts
        if getattr(state_in, "particle_q", None) is not None and len(state_in.particle_q) == self.num_verts:
            wp.copy(self.x_wp, state_in.particle_q)
        if getattr(state_in, "particle_qd", None) is not None and len(state_in.particle_qd) == self.num_verts:
            wp.copy(self.vel_wp, state_in.particle_qd)
        if getattr(state_in, "particle_f", None) is not None and len(state_in.particle_f) == self.num_verts:
            wp.copy(self.f_ext_wp, state_in.particle_f)
        else:
            self.f_ext_wp.zero_()

        gx, gy, gz = self.config.gravity
        if gx != 0.0 or gy != 0.0 or gz != 0.0:
            wp.launch(
                self.ek["add_gravity"],
                dim=self.num_verts,
                inputs=[self.mass_wp, self.pinned_wp, float(gx), float(gy), float(gz), self.f_ext_wp],
                device=self.device,
            )

        # Sync live kinematic box obstacle poses/velocities on GPU
        if (
            self.n_box_obstacles > 0
            and getattr(state_in, "body_q", None) is not None
            and getattr(state_in, "body_qd", None) is not None
            and len(state_in.body_q) > 0
        ):
            wp.launch(
                self.ek["sync_boxes"],
                dim=self.n_box_obstacles,
                inputs=[
                    state_in.body_q,
                    state_in.body_qd,
                    self._box_body_idx_wp,
                    self._box_pos_wp,
                    self._box_quat_wp,
                    self._box_vel_wp,
                ],
                device=self.device,
            )

        # Copy rigid body states forward before any Tier C carrier update
        if (
            getattr(state_in, "body_q", None) is not None
            and getattr(state_out, "body_q", None) is not None
            and len(state_in.body_q) > 0
        ):
            wp.copy(state_out.body_q, state_in.body_q)
        if (
            getattr(state_in, "body_qd", None) is not None
            and getattr(state_out, "body_qd", None) is not None
            and len(state_in.body_qd) > 0
        ):
            wp.copy(state_out.body_qd, state_in.body_qd)

        if self._spring_pan_cfg is not None:
            scfg = self._spring_pan_cfg
            bidx = int(scfg["pan_body_idx"])
            bq_np = state_in.body_q.numpy().copy()
            bqd_np = state_in.body_qd.numpy().copy()
            f_ext_np = self.f_ext_wp.numpy()
            new_z, new_vz, _max_pen = self.step_coupled_implicit_spring_pan(
                dt,
                f_ext_np,
                pan_z=float(bq_np[bidx, 2]),
                pan_vz=float(bqd_np[bidx, 2]),
                pan_mass=scfg["pan_mass"],
                pan_anchor_z=scfg["pan_anchor_z"],
                spring_k=scfg["spring_k"],
                spring_c=scfg["spring_c"],
                pan_top_offset_z=scfg["pan_top_offset_z"],
                pan_center_xy=(float(bq_np[bidx, 0]), float(bq_np[bidx, 1])),
                pan_half_extents_xy=scfg["pan_half_extents_xy"],
                gravity=scfg["gravity"],
                coupled_iters=scfg["coupled_iters"],
            )
            bq_np[bidx, 2] = np.float32(new_z)
            bqd_np[bidx, 2] = np.float32(new_vz)
            state_out.body_q.assign(bq_np)
            state_out.body_qd.assign(bqd_np)
        else:
            self.step_arrays(dt)

        if getattr(state_out, "particle_q", None) is not None and len(state_out.particle_q) == self.num_verts:
            wp.copy(state_out.particle_q, self.x_wp)
        if getattr(state_out, "particle_qd", None) is not None and len(state_out.particle_qd) == self.num_verts:
            wp.copy(state_out.particle_qd, self.vel_wp)

    def step_domain(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> None:
        """CouplingInterfaceV2 entry point operating zero-copy on Newton State particle buffers."""
        self.step(state_in, state_out, control, contacts, dt)
