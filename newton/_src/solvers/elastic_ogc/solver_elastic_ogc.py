# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Matrix-Free Implicit Newton-PCG Elastic & Cloth Solver with Stiff-GIPC MAS Preconditioner & OGC.

Supports:
  - 3D Stable Neo-Hookean tetrahedra (large-strain uniaxial/shear and soft volumetric solids)
  - 3D Selective Reduced Integration Hexahedra (SRI-Hex8 / B-bar, locking-free bending), small-strain or
    geometrically exact total-Lagrangian
  - 2D Continuum Plane-Stress St. Venant-Kirchhoff (SVK) triangle membrane + Wardetzky
    quadratic discrete-shell bending (or legacy edge-spring stretching)
  - BDF1, average-acceleration Newmark and generalized-alpha (incremental-potential form) time integration
    with momentum-conserving stiffness-proportional Rayleigh damping (per-element beta_k * K_el * v)
  - Connectivity/Morton Multilevel Additive Schwarz (MAS) + GPU 6-DOF RBM/SA-AMG coarse space
  - OGC (Offset Geometric Contact) against an obstacle table (half-spaces of any normal, oriented boxes,
    spheres, capsules; static, kinematic or rigid-block driven), offset cloth surfaces, lagged mollified
    friction, unified 4-node VF + EE self-contact safety bubbles and a per-element inversion guard
  - GPU monolithic local Schur coupling with a rigid joint forest (free / compliant prismatic / revolute /
    fixed joints; ``rigid_block.py``)
  - 100% GPU-resident Newton-PCG: device residual convergence masks, conditional CUDA graphs
    (``wp.capture_if`` / ``wp.capture_while``) or masked fixed-length graphs, zero host syncs per step
  - ``SolverBase`` subclass with ``SolverElasticOGC.from_model(model, ...)`` construction,
    CouplingInterfaceV2 conformance and standard Newton ``step(state_in, state_out, ...)``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .coarse_space_gpu import GPUCoarseSpace, build_rbm_basis_cpu
from .geometric_morton import build_geometric_morton_hierarchy_cpu
from .hex8_sri import (  # noqa: F401
    build_hex_box_cpu,
    edges_from_hexes,
    get_hex8_sri_kernels,
    precompute_hex8_frames_cpu,
    precompute_hex8_sri_shape_grads_cpu,
)
from .mas_preconditioner import (
    MASPreconditionerGPU,
    build_mas_hierarchy_cpu,
    edges_from_tets,
    edges_from_tris,
)
from .ogc_contact import OBS_BOX, OBS_HALF_SPACE, OGCContactConfig, get_ogc_kernels
from .ogc_physics import boundary_vertices, integrator_coefficients, pow2_ceil
from .rigid_block import RigidBlockBody, RigidBlockGPU, build_rigid_block_spec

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
    """Configuration for SolverElasticOGC.

    ``newton_iters`` is the captured Newton template length ``K`` (an upper bound: iterations past device-side
    convergence are skipped by conditional graph nodes or masked); ``pcg_iters`` caps each PCG solve
    (``0`` = measured during the first, eager steps and rounded up to a power of two). ``newton_tol`` is the
    relative residual tolerance (``r_k <= tol max(r_0, r_ref)``; ``0`` runs all ``K`` iterations). ``pcg_rel_tol``
    is the PCG forcing term used when ``newton_tol == 0`` (otherwise ``eta_k = min(sqrt(tol), r_k / r_0)``).
    """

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
    integrator: str = "bdf1"  # "bdf1", "newmark" (beta=1/4, gamma=1/2) or "gen_alpha"
    rho_inf: float = 1.0  # generalized-alpha high-frequency spectral radius
    rayleigh_stiffness_beta: float = 0.0  # Momentum-conserving stiffness-proportional damping [s]
    use_svk_cloth: bool = False  # True -> exact 2D plane-stress SVK triangles; False -> legacy edge springs
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ogc: OGCContactConfig | None = None
    newton_tol: float = 0.0  # device-side Newton convergence tolerance (0 = fixed K iterations)
    newton_templates: tuple[int, ...] = ()  # captured-graph Newton lengths the governor escalates through
    hex_formulation: str = "small_strain"  # "small_strain" (legacy linear) or "total_lagrangian"
    inversion_guard: float = 0.0  # keep det F(x + a dx) >= inversion_guard * det F(x) (0 disables)
    precond_policy: str = "per_iteration"  # "per_iteration" or "frozen" (factor once per step size)
    use_conditional_graph: bool | None = None  # None = wp.is_conditional_graph_supported()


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
# Lazy Warp GPU kernels: Tet SNH, 2D SVK cloth, edge/bend cloth, integrators, device PCG / Newton control
# ---------------------------------------------------------------------------

_ELASTIC_KERNELS = None
LS_TILE_BLOCK_DIM = 256
LS_MAX_ITERS = 5


def _get_elastic_kernels():
    global _ELASTIC_KERNELS
    if _ELASTIC_KERNELS is not None:
        return _ELASTIC_KERNELS

    import warp as wp

    # With postponed annotations Warp resolves parameter types from the function globals + closure:
    # bind wp module-wide so functions whose body does not reference wp still resolve their annotations.
    globals()["wp"] = wp

    inversion_step_fraction_func = get_hex8_sri_kernels()["inversion_step_fraction_func"]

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

    @wp.func
    def _tet_F(x: wp.array[wp.vec3], t: wp.vec4i, Dinv: wp.mat33) -> wp.mat33:
        d1 = x[t[1]] - x[t[0]]
        d2 = x[t[2]] - x[t[0]]
        d3 = x[t[3]] - x[t[0]]
        Ds = wp.mat33(d1[0], d2[0], d3[0], d1[1], d2[1], d3[1], d1[2], d2[2], d3[2])
        return Ds * Dinv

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
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        grad: wp.array[wp.vec3],
    ):
        e = wp.tid()
        t = tets[e]
        Dinv = Dm_inv[e]
        V = rest_vol[e]
        mu = mu_e[e]
        F = _tet_F(x, t, Dinv)
        J = wp.determinant(F)
        cofF = _cofactor_mat33(F)
        lam_snh = lam_e[e] + mu
        P = mu * F + (lam_snh * (J - 1.0) - mu) * cofF
        H_mat = V * P * wp.transpose(Dinv)
        g1 = wp.vec3(H_mat[0, 0], H_mat[1, 0], H_mat[2, 0])
        g2 = wp.vec3(H_mat[0, 1], H_mat[1, 1], H_mat[2, 1])
        g3 = wp.vec3(H_mat[0, 2], H_mat[1, 2], H_mat[2, 2])
        wp.atomic_add(grad, t[0], -(g1 + g2 + g3))
        wp.atomic_add(grad, t[1], g1)
        wp.atomic_add(grad, t[2], g2)
        wp.atomic_add(grad, t[3], g3)

    @wp.kernel
    def assemble_tet_mas_level_kernel(
        x: wp.array[wp.vec3],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        rest_vol: wp.array[float],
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
        """Assemble exact Galerkin intra-cluster SPD blocks for a tet at one MAS level."""
        e = wp.tid()
        t = tets[e]
        scale = a0 + a1 * beta_e[e]
        mu = scale * mu_e[e]
        lam = scale * lam_e[e]
        Dinv = Dm_inv[e]
        V = rest_vol[e]
        F = _tet_F(x, t, Dinv)
        cofF = _cofactor_mat33(F)

        b1 = wp.vec3(Dinv[0, 0], Dinv[0, 1], Dinv[0, 2])
        b2 = wp.vec3(Dinv[1, 0], Dinv[1, 1], Dinv[1, 2])
        b3 = wp.vec3(Dinv[2, 0], Dinv[2, 1], Dinv[2, 2])
        b0 = -(b1 + b2 + b3)
        I3 = wp.identity(n=3, dtype=float)

        for a in range(4):
            va = t[a]
            if pinned[va] != 0:
                continue
            ca = fine_to_cluster[va]
            sa = fine_to_slot[va]
            ba = b0 if a == 0 else (b1 if a == 1 else (b2 if a == 2 else b3))
            qa = cofF * ba
            for b in range(4):
                vb = t[b]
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

    @wp.func
    def _psd_sym3(A: wp.mat33) -> wp.mat33:
        """PSD projection of a symmetric 3x3 matrix (eigenvalues clamped at zero)."""
        Q, d = wp.eig3(A)
        return Q * wp.diag(wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))) * wp.transpose(Q)

    @wp.kernel
    def tet_snh_eigen_kernel(
        x: wp.array[wp.vec3],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        out_U: wp.array[wp.mat33],
        out_V: wp.array[wp.mat33],
        out_twist: wp.array[wp.vec3],
        out_flip: wp.array[wp.vec3],
        out_scale: wp.array[wp.mat33],
    ):
        """Analytic eigensystem of the stable Neo-Hookean Hessian ``d2 Psi / dF2`` (Smith et al. 2018/2019), clamped to
        its PSD part. With the rotation-variant SVD ``F = U diag(s) V^T`` and ``a = lam_snh (J - 1) - mu``, the 9x9
        Hessian is block diagonal in ``D = U^T dF V``: twist (skew pair i,j) ``mu + a s_k``, flip (symmetric pair)
        ``mu - a s_k`` and the 3x3 scaling block ``mu I + lam_snh g g^T + a M(s)`` on ``diag(D)`` (``g`` = cofactor
        singular values, ``M`` = off-diagonal ``s_k``). Compression makes ``a s_k < -mu`` (negative twist modes): the
        clamped tangent keeps PCG and the coarse Cholesky on an SPD operator."""
        e = wp.tid()
        F = _tet_F(x, tets[e], Dm_inv[e])
        U, s, V = wp.svd3(F)
        flip = wp.diag(wp.vec3(1.0, 1.0, -1.0))
        if wp.determinant(U) < 0.0:
            U = U * flip
            s = wp.vec3(s[0], s[1], -s[2])
        if wp.determinant(V) < 0.0:
            V = V * flip
            s = wp.vec3(s[0], s[1], -s[2])
        mu = mu_e[e]
        lam_snh = lam_e[e] + mu
        a = lam_snh * (s[0] * s[1] * s[2] - 1.0) - mu
        out_U[e] = U
        out_V[e] = V
        out_twist[e] = wp.vec3(wp.max(mu + a * s[0], 0.0), wp.max(mu + a * s[1], 0.0), wp.max(mu + a * s[2], 0.0))
        out_flip[e] = wp.vec3(wp.max(mu - a * s[0], 0.0), wp.max(mu - a * s[1], 0.0), wp.max(mu - a * s[2], 0.0))
        g = wp.vec3(s[1] * s[2], s[0] * s[2], s[0] * s[1])
        M = wp.mat33(0.0, s[2], s[1], s[2], 0.0, s[0], s[1], s[0], 0.0)
        out_scale[e] = _psd_sym3(mu * wp.identity(n=3, dtype=float) + lam_snh * wp.outer(g, g) + a * M)

    @wp.func
    def _snh_psd_apply(dF: wp.mat33, U: wp.mat33, V: wp.mat33, tw: wp.vec3, fl: wp.vec3, As: wp.mat33) -> wp.mat33:
        """``H+ : dF`` from the clamped eigensystem (pair (i, j) is opposite to axis k)."""
        D = wp.transpose(U) * dF * V
        sc = As * wp.vec3(D[0, 0], D[1, 1], D[2, 2])
        t01 = 0.5 * (D[0, 1] - D[1, 0])
        f01 = 0.5 * (D[0, 1] + D[1, 0])
        t12 = 0.5 * (D[1, 2] - D[2, 1])
        f12 = 0.5 * (D[1, 2] + D[2, 1])
        t02 = 0.5 * (D[0, 2] - D[2, 0])
        f02 = 0.5 * (D[0, 2] + D[2, 0])
        O = wp.mat33(
            sc[0], tw[2] * t01 + fl[2] * f01, tw[1] * t02 + fl[1] * f02,
            -tw[2] * t01 + fl[2] * f01, sc[1], tw[0] * t12 + fl[0] * f12,
            -tw[1] * t02 + fl[1] * f02, -tw[0] * t12 + fl[0] * f12, sc[2],
        )
        return U * O * wp.transpose(V)

    @wp.kernel
    def matvec_tet_kernel(
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        rest_vol: wp.array[float],
        beta_e: wp.array[float],
        eig_U: wp.array[wp.mat33],
        eig_V: wp.array[wp.mat33],
        eig_twist: wp.array[wp.vec3],
        eig_flip: wp.array[wp.vec3],
        eig_scale: wp.array[wp.mat33],
        a0: float,
        a1: float,
        Av: wp.array[wp.vec3],
    ):
        """``(a0 + a1 beta_e) K+_e v`` with the PSD-projected stable Neo-Hookean tangent of :func:`tet_snh_eigen_kernel`
        (evaluated at the same state ``x``); the stiffness-proportional damping operator is the same PSD tangent, so
        it can never feed energy back under compression."""
        e = wp.tid()
        scale = a0 + a1 * beta_e[e]
        if scale == 0.0:
            return
        t = tets[e]
        Dinv = Dm_inv[e]
        V = rest_vol[e]
        dv1 = v[t[1]] - v[t[0]]; dv2 = v[t[2]] - v[t[0]]; dv3 = v[t[3]] - v[t[0]]
        dDs = wp.mat33(dv1[0], dv2[0], dv3[0], dv1[1], dv2[1], dv3[1], dv1[2], dv2[2], dv3[2])
        dF = dDs * Dinv
        dP = scale * _snh_psd_apply(dF, eig_U[e], eig_V[e], eig_twist[e], eig_flip[e], eig_scale[e])
        dH = V * dP * wp.transpose(Dinv)
        f1 = wp.vec3(dH[0, 0], dH[1, 0], dH[2, 0])
        f2 = wp.vec3(dH[0, 1], dH[1, 1], dH[2, 1])
        f3 = wp.vec3(dH[0, 2], dH[1, 2], dH[2, 2])
        wp.atomic_add(Av, t[0], -(f1 + f2 + f3))
        wp.atomic_add(Av, t[1], f1)
        wp.atomic_add(Av, t[2], f2)
        wp.atomic_add(Av, t[3], f3)

    @wp.kernel
    def tet_inversion_guard_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        alpha_in: wp.array[float],
        tets: wp.array[wp.vec4i],
        Dm_inv: wp.array[wp.mat33],
        s_det: float,
        mode: int,
        beta_out: wp.array[float],
        g_out: wp.array[float],
    ):
        """Per-tet fraction of the actual (per-vertex limited) step ``alpha_a dx_a`` keeping
        ``det F(x + beta s) >= s_det det F(x)``: min into the tet's vertices (``mode 0``) or into one global
        fraction (``mode 1``, exact for every tet since all vertices then share it)."""
        e = wp.tid()
        t = tets[e]
        Dinv = Dm_inv[e]
        F = _tet_F(x, t, Dinv)
        s0 = alpha_in[t[0]] * dx[t[0]]
        d1 = alpha_in[t[1]] * dx[t[1]] - s0
        d2 = alpha_in[t[2]] * dx[t[2]] - s0
        d3 = alpha_in[t[3]] * dx[t[3]] - s0
        G = wp.mat33(d1[0], d2[0], d3[0], d1[1], d2[1], d3[1], d1[2], d2[2], d3[2]) * Dinv
        beta = inversion_step_fraction_func(F, G, s_det)
        if beta < 1.0:
            if mode == 0:
                for a in range(4):
                    wp.atomic_min(beta_out, t[a], beta)
            else:
                wp.atomic_min(g_out, 0, beta)

    @wp.kernel
    def precond_sanitize_kernel(r: wp.array[wp.vec3], nodal_diag: wp.array[wp.mat33], pinned: wp.array[int],
                                z: wp.array[wp.vec3]):
        """Where the MAS / coarse correction is not finite (a degenerate block factorization under extreme
        contact stiffness), fall back to the nodal (Jacobi) inverse so PCG keeps a usable descent direction."""
        i = wp.tid()
        if pinned[i] != 0:
            z[i] = wp.vec3(0.0)
            return
        zi = z[i]
        if wp.isfinite(zi[0]) and wp.isfinite(zi[1]) and wp.isfinite(zi[2]):
            return
        D = nodal_diag[i]
        d = (D[0, 0] + D[1, 1] + D[2, 2]) / 3.0
        if d > 0.0 and wp.isfinite(d):
            z[i] = r[i] / d
        else:
            z[i] = wp.vec3(0.0)

    @wp.kernel
    def fold_step_clamp_kernel(dx: wp.array[wp.vec3], safety_r: wp.array[float], pinned: wp.array[int],
                               alpha_v: wp.array[float]):
        """Fold the isotropic safety-bubble clamp into the per-vertex step fraction."""
        i = wp.tid()
        if pinned[i] != 0:
            return
        n = alpha_v[i] * wp.length(dx[i])
        r = safety_r[i]
        if n > r:
            alpha_v[i] = alpha_v[i] * (r / n)

    @wp.kernel
    def scale_step_fraction_kernel(alpha_v: wp.array[float], beta: wp.array[float], g: wp.array[float]):
        i = wp.tid()
        alpha_v[i] = alpha_v[i] * beta[i] * g[0]

    # --- 2D Continuum Plane-Stress St. Venant-Kirchhoff Triangle Membrane Kernels ---

    @wp.kernel
    def assemble_tri_svk_grad_kernel(
        x: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        dm_inv: wp.array[wp.mat22],
        rest_area: wp.array[float],
        thick_e: wp.array[float],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        grad: wp.array[wp.vec3],
    ):
        e = wp.tid()
        tri = tris[e]
        i0 = tri[0]; i1 = tri[1]; i2 = tri[2]
        vol = thick_e[e] * rest_area[e]
        if vol <= 1.0e-18:
            return
        mu_2d = mu_e[e]
        lam_ps = lam_e[e]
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
        wp.atomic_add(grad, i0, -(g1 + g2))
        wp.atomic_add(grad, i1, g1)
        wp.atomic_add(grad, i2, g2)

    @wp.kernel
    def assemble_tri_svk_mas_level_kernel(
        x: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        dm_inv: wp.array[wp.mat22],
        rest_area: wp.array[float],
        pinned: wp.array[int],
        thick_e: wp.array[float],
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
        e = wp.tid()
        tri = tris[e]
        i0 = tri[0]; i1 = tri[1]; i2 = tri[2]
        vol = thick_e[e] * rest_area[e]
        if vol <= 1.0e-18:
            return
        scale = a0 + a1 * beta_e[e]
        mu_2d = scale * mu_e[e]
        lam_ps = scale * lam_e[e]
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
        I3 = wp.identity(n=3, dtype=float)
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
        thick_e: wp.array[float],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        beta_e: wp.array[float],
        a0: float,
        a1: float,
        Av: wp.array[wp.vec3],
    ):
        e = wp.tid()
        tri = tris[e]
        i0 = tri[0]; i1 = tri[1]; i2 = tri[2]
        vol = thick_e[e] * rest_area[e]
        scale = a0 + a1 * beta_e[e]
        if vol <= 1.0e-18 or scale == 0.0:
            return
        mu_2d = scale * mu_e[e]
        lam_ps = scale * lam_e[e]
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
        wp.atomic_add(Av, i0, -(av1 + av2))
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
        I3 = wp.identity(n=3, dtype=float)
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
        k_h: wp.array[float],
        grad: wp.array[wp.vec3],
    ):
        h = wp.tid()
        idx = hinges[h]
        w = hinge_w[h]
        q = w[0] * x[idx[0]] + w[1] * x[idx[1]] + w[2] * x[idx[2]] + w[3] * x[idx[3]]
        kb = k_h[h]
        for a in range(4):
            wp.atomic_add(grad, idx[a], (kb * w[a]) * q)

    @wp.kernel
    def assemble_cloth_bend_mas_level_kernel(
        hinges: wp.array[wp.vec4i],
        hinge_w: wp.array[wp.vec4],
        pinned: wp.array[int],
        k_h: wp.array[float],
        beta_h: wp.array[float],
        a0: float,
        a1: float,
        fine_to_cluster: wp.array[int],
        fine_to_slot: wp.array[int],
        block_dim: int,
        level_blocks: wp.array[float],
    ):
        h = wp.tid()
        idx = hinges[h]
        w = hinge_w[h]
        kb = (a0 + a1 * beta_h[h]) * k_h[h]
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
                val = kb * w[a] * w[b]
                base = ca * (block_dim * block_dim)
                r0 = sa * 3; c0 = sb * 3
                for r in range(3):
                    wp.atomic_add(level_blocks, base + (r0 + r) * block_dim + (c0 + r), val)

    @wp.kernel
    def matvec_cloth_bend_kernel(
        vel: wp.array[wp.vec3],
        hinges: wp.array[wp.vec4i],
        hinge_w: wp.array[wp.vec4],
        k_h: wp.array[float],
        beta_h: wp.array[float],
        a0: float,
        a1: float,
        Av: wp.array[wp.vec3],
    ):
        h = wp.tid()
        kb = (a0 + a1 * beta_h[h]) * k_h[h]
        if kb == 0.0:
            return
        idx = hinges[h]
        w = hinge_w[h]
        qv = w[0] * vel[idx[0]] + w[1] * vel[idx[1]] + w[2] * vel[idx[2]] + w[3] * vel[idx[3]]
        for a in range(4):
            wp.atomic_add(Av, idx[a], (kb * w[a]) * qv)

    # --- Time integration (unified incremental-potential coefficients, see ogc_physics) ---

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
    def predictor_kernel(
        x: wp.array[wp.vec3],
        vel: wp.array[wp.vec3],
        acc: wp.array[wp.vec3],
        p_v: float,
        p_a: float,
        x_prev: wp.array[wp.vec3],
        x_hat: wp.array[wp.vec3],
    ):
        """``x_n = x`` and the inertial target ``x_hat = x_n + p_v v_n + p_a a_n``."""
        i = wp.tid()
        xi = x[i]
        x_prev[i] = xi
        x_hat[i] = xi + p_v * vel[i] + p_a * acc[i]

    @wp.kernel
    def predictor_step_kernel(
        x: wp.array[wp.vec3],
        x_hat: wp.array[wp.vec3],
        pinned: wp.array[int],
        r_free: float,
        dx: wp.array[wp.vec3],
        alpha_v: wp.array[float],
        safety_r: wp.array[float],
    ):
        """Initial Newton direction toward the inertial target (bounded like any Newton step afterwards)."""
        i = wp.tid()
        alpha_v[i] = 1.0
        safety_r[i] = r_free
        if pinned[i] != 0:
            dx[i] = wp.vec3(0.0)
        else:
            dx[i] = x_hat[i] - x[i]

    @wp.kernel
    def alpha_state_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        vel: wp.array[wp.vec3],
        acc: wp.array[wp.vec3],
        pinned: wp.array[int],
        alpha_f: float,
        c_v: float,
        q_v: float,
        q_a: float,
        x_a: wp.array[wp.vec3],
        v_a: wp.array[wp.vec3],
    ):
        """Alpha-level state ``x_a = (1-af) x + af x_n``, ``v_a = (1-af) v(x) + af v_n`` (forces / damping)."""
        i = wp.tid()
        xi = x[i]
        xn = x_prev[i]
        x_a[i] = (1.0 - alpha_f) * xi + alpha_f * xn
        if pinned[i] != 0:
            v_a[i] = wp.vec3(0.0)
            return
        v = c_v * (xi - xn) + q_v * vel[i] + q_a * acc[i]
        v_a[i] = (1.0 - alpha_f) * v + alpha_f * vel[i]

    @wp.kernel
    def end_update_kernel(
        x: wp.array[wp.vec3],
        x_prev: wp.array[wp.vec3],
        pinned: wp.array[int],
        c_v: float,
        q_v: float,
        q_a: float,
        c_a: float,
        r_v: float,
        r_a: float,
        vel: wp.array[wp.vec3],
        acc: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if pinned[i] != 0:
            vel[i] = wp.vec3(0.0)
            acc[i] = wp.vec3(0.0)
            return
        dxn = x[i] - x_prev[i]
        v_n = vel[i]
        a_n = acc[i]
        vel[i] = c_v * dxn + q_v * v_n + q_a * a_n
        acc[i] = c_a * dxn + r_v * v_n + r_a * a_n

    # --- Vector helpers ---

    @wp.kernel
    def vec3_dot_kernel(a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array[float]):
        i = wp.tid()
        wp.atomic_add(out, 0, wp.dot(a[i], b[i]))

    @wp.kernel
    def axpy_vec3_kernel(y: wp.array[wp.vec3], x: wp.array[wp.vec3], alpha: float):
        i = wp.tid()
        y[i] = y[i] + alpha * x[i]

    @wp.kernel
    def neg_copy_kernel(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]):
        i = wp.tid()
        dst[i] = -src[i]

    @wp.kernel
    def neg_column_kernel(C: wp.array[wp.vec3], j: int, n_q: int, dst: wp.array[wp.vec3]):
        i = wp.tid()
        dst[i] = -C[i * n_q + j]

    @wp.kernel
    def add_column_kernel(C: wp.array[wp.vec3], j: int, n_q: int, dst: wp.array[wp.vec3]):
        i = wp.tid()
        dst[i] = dst[i] + C[i * n_q + j]

    @wp.kernel
    def sub_from_kernel(a: wp.array[wp.vec3], b: wp.array[wp.vec3]):
        """``b = a - b``."""
        i = wp.tid()
        b[i] = a[i] - b[i]

    # --- Device PCG with convergence masks (CUDA-graph safe; flags drive conditional nodes) ---

    @wp.kernel
    def pcg_init_kernel(
        nl_active: wp.array[int],
        rz: wp.array[float],
        cap: int,
        rz0: wp.array[float],
        pcg_it: wp.array[int],
        pcg_active: wp.array[int],
    ):
        if wp.tid() != 0:
            return
        rz0[0] = rz[0]
        pcg_it[0] = 0
        if nl_active[0] != 0 and rz[0] > 0.0 and cap > 0:
            pcg_active[0] = 1
        else:
            pcg_active[0] = 0

    @wp.kernel
    def pcg_alpha_kernel(
        x: wp.array[wp.vec3],
        r: wp.array[wp.vec3],
        p: wp.array[wp.vec3],
        Ap: wp.array[wp.vec3],
        rz_old: wp.array[float],
        pAp: wp.array[float],
        pcg_it: wp.array[int],
        pcg_active: wp.array[int],
    ):
        """CG update; negative curvature on the first direction (indefinite tangent under strong compression)
        returns the preconditioned residual itself, a descent direction the step limits then bound
        (truncated-Newton convention), instead of a zero step."""
        i = wp.tid()
        if pcg_active[0] == 0:
            return
        denom = pAp[0]
        if denom <= 0.0:
            if pcg_it[0] == 0:
                x[i] = x[i] + p[i]
            return
        alpha = rz_old[0] / denom
        x[i] = x[i] + alpha * p[i]
        r[i] = r[i] - alpha * Ap[i]

    @wp.kernel
    def pcg_beta_kernel(
        p: wp.array[wp.vec3],
        z: wp.array[wp.vec3],
        rz_old: wp.array[float],
        rz_new: wp.array[float],
        pcg_active: wp.array[int],
    ):
        i = wp.tid()
        if pcg_active[0] == 0:
            return
        denom = rz_old[0]
        beta = (rz_new[0] / denom) if denom > 0.0 else 0.0
        p[i] = z[i] + beta * p[i]

    @wp.kernel
    def pcg_advance_kernel(
        rz_old: wp.array[float],
        rz_new: wp.array[float],
        rz0: wp.array[float],
        pAp: wp.array[float],
        nl_state: wp.array[float],
        cap: int,
        pcg_it: wp.array[int],
        pcg_active: wp.array[int],
        stats: wp.array[int],
    ):
        """Advance the PCG iteration counter; stop on ``r.z <= eta^2 r0.z0``, breakdown or the cap."""
        if wp.tid() != 0 or pcg_active[0] == 0:
            return
        it = pcg_it[0] + 1
        pcg_it[0] = it
        eta = nl_state[1]
        rz_old[0] = rz_new[0]
        if rz_new[0] <= eta * eta * rz0[0] or it >= cap or pAp[0] <= 0.0:
            pcg_active[0] = 0
        stats[2] = wp.max(stats[2], it)
        stats[5] = wp.max(stats[5], it)

    # --- Newton convergence control ---

    @wp.kernel
    def nl_reset_kernel(
        nl_active: wp.array[int],
        nl_loop: wp.array[int],
        nl_state: wp.array[float],
        eta0: float,
        stats: wp.array[int],
    ):
        if wp.tid() != 0:
            return
        nl_active[0] = 1
        nl_loop[0] = 1
        nl_state[0] = 0.0
        nl_state[1] = eta0
        nl_state[2] = 0.0
        stats[4] = 0
        stats[5] = 0

    @wp.kernel
    def nl_reduce_kernel(
        grad: wp.array[wp.vec3],
        f_ext: wp.array[wp.vec3],
        x: wp.array[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
        k_el: wp.array[float],
        stiff: float,
        mass: wp.array[float],
        pinned: wp.array[int],
        eps: float,
        acc: wp.array[float],
    ):
        """Mass-weighted norms: ``acc[0] += |g_i|^2 / m_i``, ``acc[1] += |f_ext,i|^2 / m_i`` and the float32 floor
        ``acc[2] += (eps |x_i| (tr D_i + 3 s k_el,i))^2 / m_i`` (position resolution times the inertia, contact
        and elastic stiffness)."""
        i = wp.tid()
        m = mass[i]
        if pinned[i] != 0 or m <= 0.0:
            return
        g = grad[i]
        f = f_ext[i]
        D = nodal_diag[i]
        noise = eps * wp.length(x[i]) * (D[0, 0] + D[1, 1] + D[2, 2] + 3.0 * stiff * k_el[i])
        wp.atomic_add(acc, 0, wp.dot(g, g) / m)
        wp.atomic_add(acc, 1, wp.dot(f, f) / m)
        wp.atomic_add(acc, 2, noise * noise / m)

    @wp.kernel
    def nl_finalize_kernel(
        nl_active: wp.array[int],
        nl_loop: wp.array[int],
        acc: wp.array[float],
        tol: float,
        eta_floor: float,
        max_iters: int,
        nl_state: wp.array[float],
        stats: wp.array[int],
    ):
        """Converged when ``r_k <= max(tol max(r_0, r_ref), r_float32)``; else set the PCG forcing ``eta_k`` and
        count a solve. The float32 floor only applies with a tolerance (``tol = 0`` runs the full template), after
        the first solve of the step, and once the residual is either no longer contracted at the PCG forcing rate
        (``r_k > eta_floor r_{k-1}``) or already a forcing-level fraction of the applied load
        (``r_k <= eta_floor r_ext``): the floor bounds the per-vertex (incoherent) evaluation noise, which no solve
        can reduce, while a residual a solve still contracts and that is comparable to the load is coherent (e.g.
        the slow bending mode of a loaded slender body, whose force norm sits below the noise estimate yet moves it
        by far more than one position ulp)."""
        if wp.tid() != 0:
            return
        if nl_active[0] == 0:
            nl_loop[0] = 0
            return
        r2 = acc[0]
        if stats[4] == 0:
            nl_state[0] = r2
        prev2 = nl_state[2]
        nl_state[2] = r2
        ref2 = wp.max(nl_state[0], acc[1])
        floor2 = float(0.0)
        if tol > 0.0 and stats[4] > 0:
            if r2 > eta_floor * eta_floor * prev2 or r2 <= eta_floor * eta_floor * acc[1]:
                floor2 = acc[2]
        if r2 <= wp.max(tol * tol * ref2, floor2):
            nl_active[0] = 0
            nl_loop[0] = 0
            return
        eta = eta_floor
        if tol > 0.0 and nl_state[0] > 0.0:
            eta = wp.min(eta_floor, wp.sqrt(r2 / nl_state[0]))
        nl_state[1] = eta
        k_next = stats[4] + 1
        stats[4] = k_next
        nl_loop[0] = 1 if k_next <= max_iters else 0

    @wp.kernel
    def nl_unconverged_kernel(nl_active: wp.array[int], stats: wp.array[int]):
        """After the final residual check: count an unconverged step (the check itself did not solve)."""
        if wp.tid() != 0:
            return
        if nl_active[0] != 0:
            stats[3] = stats[3] + 1
            stats[4] = stats[4] - 1
            nl_active[0] = 0

    @wp.kernel
    def nl_step_stats_kernel(stats: wp.array[int]):
        """Per-step counters: steps, Newton solves, histogram of solves per step (bins 6..14)."""
        if wp.tid() != 0:
            return
        k = stats[4]
        stats[0] = stats[0] + 1
        stats[1] = stats[1] + k
        stats[6 + wp.min(k, 8)] = stats[6 + wp.min(k, 8)] + 1

    # --- Device coupled directional-derivative line search (zero float atomics, CUDA-graph safe) ---

    @wp.kernel
    def ls_diff_kernel(
        x: wp.array[wp.vec3],
        x0: wp.array[wp.vec3],
        pinned: wp.array[int],
        active: wp.array[int],
        du: wp.array[wp.vec3],
    ):
        """Effective post-limit soft increment ``du = x - x0`` (zero on pinned or inactive)."""
        i = wp.tid()
        if active[0] == 0 or pinned[i] != 0:
            du[i] = wp.vec3(0.0)
            return
        du[i] = x[i] - x0[i]

    @wp.kernel
    def ls_tile_dot_kernel(
        a: wp.array[wp.vec3],
        b: wp.array[wp.vec3],
        n: int,
        out: wp.array[float],
    ):
        """One-block tile dot product ``sum_i dot(a_i, b_i)`` into ``out[0]`` (zero float atomics)."""
        _blk, lane = wp.tid()
        acc = float(0.0)
        j = lane
        while j < n:
            acc += wp.dot(a[j], b[j])
            j += wp.block_dim()
        s = wp.tile_sum(wp.tile(acc))
        if lane == 0:
            out[0] = s[0]

    @wp.kernel
    def ls_save_phi0_kernel(dot_buf: wp.array[float], ls_state: wp.array[float]):
        if wp.tid() != 0:
            return
        ls_state[0] = dot_buf[0]

    @wp.kernel
    def ls_init_kernel(
        nl_active: wp.array[int],
        phi_cur: wp.array[float],
        ls_state: wp.array[float],
        ls_it: wp.array[int],
        ls_active: wp.array[int],
        ls_restore: wp.array[int],
    ):
        """Accept t = 1 immediately unless directional derivative overshot (phi'(1) > -0.5 phi'(0));
        otherwise initialize bracketed safeguarded secant search on phi'(t) = 0 in [0, 1]."""
        if wp.tid() != 0:
            return
        ls_it[0] = 0
        ls_restore[0] = 0
        phi0 = ls_state[0]
        phi1 = phi_cur[0]
        if nl_active[0] != 0 and phi0 < 0.0 and phi1 > -0.5 * phi0:
            ls_state[1] = 0.0
            ls_state[2] = phi0
            ls_state[3] = 1.0
            ls_state[4] = phi1
            ls_state[6] = 1.0
            ls_state[7] = wp.abs(phi1)
            denom = phi1 - phi0
            t_sec = (-phi0 / denom) if denom > 0.0 else 0.5
            ls_state[5] = wp.clamp(t_sec, 0.125, 0.875)
            ls_active[0] = 1
        else:
            ls_active[0] = 0

    @wp.kernel
    def ls_set_trial_kernel(
        x0: wp.array[wp.vec3],
        du: wp.array[wp.vec3],
        pinned: wp.array[int],
        ls_flag: wp.array[int],
        ls_state: wp.array[float],
        x: wp.array[wp.vec3],
    ):
        i = wp.tid()
        if ls_flag[0] == 0 or pinned[i] != 0:
            return
        x[i] = x0[i] + ls_state[5] * du[i]

    @wp.kernel
    def ls_advance_kernel(
        ls_active: wp.array[int],
        phi_cur: wp.array[float],
        cap: int,
        ls_state: wp.array[float],
        ls_it: wp.array[int],
        ls_restore: wp.array[int],
    ):
        """Update [lo, hi] bracket for phi'(t) = 0; stop when |phi'(t)| <= 0.25 |phi'(0)| or cap reached."""
        if wp.tid() != 0 or ls_active[0] == 0:
            return
        phi0 = ls_state[0]
        lo = ls_state[1]
        plo = ls_state[2]
        hi = ls_state[3]
        phi = ls_state[4]
        t = ls_state[5]
        best_t = ls_state[6]
        best_abs = ls_state[7]
        pt = phi_cur[0]
        apt = wp.abs(pt)
        if apt < best_abs:
            best_t = t
            best_abs = apt
            ls_state[6] = best_t
            ls_state[7] = best_abs
        if pt < 0.0:
            lo = t
            plo = pt
            ls_state[1] = lo
            ls_state[2] = plo
        else:
            hi = t
            phi = pt
            ls_state[3] = hi
            ls_state[4] = phi
        it = ls_it[0] + 1
        ls_it[0] = it
        if apt <= 0.25 * wp.abs(phi0) or it >= cap:
            ls_active[0] = 0
            if best_t != t:
                ls_state[5] = best_t
                ls_restore[0] = 1
            return
        span = hi - lo
        denom = phi - plo
        t_sec = (lo - plo * span / denom) if denom > 0.0 else (0.5 * (lo + hi))
        ls_state[5] = wp.clamp(t_sec, lo + 0.125 * span, hi - 0.125 * span)

    # --- Zero-atomic per-element Hessians, 3x3 BSR assembly, and batched multi-RHS PCG ---

    @wp.kernel
    def tri_svk_elem_hess_kernel(
        x: wp.array[wp.vec3],
        tris: wp.array[wp.vec3i],
        dm_inv: wp.array[wp.mat22],
        rest_area: wp.array[float],
        thick_e: wp.array[float],
        mu_e: wp.array[float],
        lam_e: wp.array[float],
        beta_e: wp.array[float],
        a0: float,
        a1: float,
        tri_H: wp.array3d[wp.mat33],
    ):
        """Per-triangle 3x3 array of 3x3 PSD tangent blocks for SVK membrane (zero float atomics)."""
        e = wp.tid()
        tri = tris[e]
        i0 = tri[0]; i1 = tri[1]; i2 = tri[2]
        vol = thick_e[e] * rest_area[e]
        scale = a0 + a1 * beta_e[e]
        if vol <= 1.0e-18 or scale == 0.0:
            for ia in range(3):
                for ib in range(3):
                    tri_H[e, ia, ib] = wp.mat33(0.0)
            return
        mu_2d = scale * mu_e[e]
        lam_ps = scale * lam_e[e]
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
        I3 = wp.identity(n=3, dtype=float)
        c_diag = lam_ps + 2.0 * mu_2d
        b0 = wp.vec2(-(a + c), -(b + d))
        b1 = wp.vec2(a, b)
        b2 = wp.vec2(c, d)
        for ia in range(3):
            ba = b0 if ia == 0 else (b1 if ia == 1 else b2)
            qa = ba[0] * f2 + ba[1] * f1
            for ib in range(3):
                bb = b0 if ib == 0 else (b1 if ib == 1 else b2)
                qb = bb[0] * f2 + bb[1] * f1
                g_sc = ba[0] * (Sp00 * bb[0] + Sp01 * bb[1]) + ba[1] * (Sp01 * bb[0] + Sp11 * bb[1])
                tri_H[e, ia, ib] = vol * (
                    c_diag * (ba[0] * bb[0] * f1f1 + ba[1] * bb[1] * f2f2)
                    + lam_ps * (ba[0] * bb[1] * f1f2 + ba[1] * bb[0] * f2f1)
                    + mu_2d * wp.outer(qa, qb)
                    + g_sc * I3
                )

    @wp.kernel
    def tet_elem_hess_kernel(
        Dm_inv: wp.array[wp.mat33],
        rest_vol: wp.array[float],
        beta_e: wp.array[float],
        eig_U: wp.array[wp.mat33],
        eig_V: wp.array[wp.mat33],
        eig_twist: wp.array[wp.vec3],
        eig_flip: wp.array[wp.vec3],
        eig_scale: wp.array[wp.mat33],
        a0: float,
        a1: float,
        tet_H: wp.array3d[wp.mat33],
    ):
        """Per-tet 4x4 array of 3x3 exact PSD-projected SNH tangent blocks (matches ``matvec_tet_kernel``)."""
        e = wp.tid()
        scale = a0 + a1 * beta_e[e]
        V = rest_vol[e]
        if scale == 0.0 or V <= 0.0:
            for a in range(4):
                for b in range(4):
                    tet_H[e, a, b] = wp.mat33(0.0)
            return
        Dinv = Dm_inv[e]
        g1 = wp.vec3(Dinv[0, 0], Dinv[0, 1], Dinv[0, 2])
        g2 = wp.vec3(Dinv[1, 0], Dinv[1, 1], Dinv[1, 2])
        g3 = wp.vec3(Dinv[2, 0], Dinv[2, 1], Dinv[2, 2])
        g0 = -(g1 + g2 + g3)
        U = eig_U[e]
        Vm = eig_V[e]
        tw = eig_twist[e]
        fl = eig_flip[e]
        As = eig_scale[e]
        vs = V * scale
        e0 = wp.vec3(1.0, 0.0, 0.0)
        e1 = wp.vec3(0.0, 1.0, 0.0)
        e2 = wp.vec3(0.0, 0.0, 1.0)
        for b in range(4):
            gb = g0 if b == 0 else (g1 if b == 1 else (g2 if b == 2 else g3))
            dP0 = vs * _snh_psd_apply(wp.outer(e0, gb), U, Vm, tw, fl, As)
            dP1 = vs * _snh_psd_apply(wp.outer(e1, gb), U, Vm, tw, fl, As)
            dP2 = vs * _snh_psd_apply(wp.outer(e2, gb), U, Vm, tw, fl, As)
            for a in range(4):
                ga = g0 if a == 0 else (g1 if a == 1 else (g2 if a == 2 else g3))
                c0 = dP0 * ga
                c1 = dP1 * ga
                c2 = dP2 * ga
                tet_H[e, a, b] = wp.mat33(
                    c0[0], c1[0], c2[0],
                    c0[1], c1[1], c2[1],
                    c0[2], c1[2], c2[2],
                )

    @wp.kernel
    def stretch_elem_hess_kernel(
        x: wp.array[wp.vec3],
        edges: wp.array[wp.vec2i],
        rest_len: wp.array[float],
        k_stretch: float,
        edge_H: wp.array[wp.mat33],
    ):
        """Per-edge 3x3 PSD spring Hessian block (zero float atomics)."""
        e = wp.tid()
        u = edges[e][0]; v = edges[e][1]
        d = x[v] - x[u]
        L = wp.length(d)
        L0 = rest_len[e]
        if L < 1.0e-12 or L0 < 1.0e-12 or k_stretch == 0.0:
            edge_H[e] = wp.mat33(0.0)
            return
        n = d / L
        I3 = wp.identity(n=3, dtype=float)
        nn = wp.outer(n, n)
        c_iso = wp.max(0.0, 1.0 - L0 / L)
        edge_H[e] = (k_stretch / L0) * (nn + c_iso * (I3 - nn))

    @wp.kernel
    def bsr_assemble_kernel(
        bsr_row: wp.array[int],
        bsr_col: wp.array[int],
        pinned: wp.array[int],
        mass: wp.array[float],
        c_m: float,
        contact_diag: wp.array[wp.mat33],
        has_tri: int,
        tri_ptr: wp.array[int],
        tri_eab: wp.array[int],
        tri_H: wp.array3d[wp.mat33],
        has_tet: int,
        tet_ptr: wp.array[int],
        tet_eab: wp.array[int],
        tet_H: wp.array3d[wp.mat33],
        has_hex: int,
        hex_ptr: wp.array[int],
        hex_eab: wp.array[int],
        hex_H: wp.array3d[wp.mat33],
        has_edge: int,
        edge_ptr: wp.array[int],
        edge_eab: wp.array[int],
        edge_H: wp.array[wp.mat33],
        has_hinge: int,
        hinge_ptr: wp.array[int],
        hinge_eab: wp.array[int],
        hinge_w: wp.array[wp.vec4],
        hinge_k: wp.array[float],
        hinge_beta: wp.array[float],
        a0: float,
        a1: float,
        bsr_blocks: wp.array[wp.mat33],
    ):
        """Gather exact 3x3 BSR system matrix blocks ``A_ss`` (elastic + damping + inertia + obstacle contact;
        pinned rows/columns zeroed; zero float atomics)."""
        p = wp.tid()
        u = bsr_row[p]
        w = bsr_col[p]
        if pinned[u] != 0 or pinned[w] != 0:
            bsr_blocks[p] = wp.mat33(0.0)
            return
        acc = wp.mat33(0.0)
        if has_tri != 0:
            for k in range(tri_ptr[p], tri_ptr[p + 1]):
                code = tri_eab[k]
                e = code >> 6
                a = (code >> 3) & 7
                b = code & 7
                acc = acc + tri_H[e, a, b]
        if has_tet != 0:
            for k in range(tet_ptr[p], tet_ptr[p + 1]):
                code = tet_eab[k]
                e = code >> 6
                a = (code >> 3) & 7
                b = code & 7
                acc = acc + tet_H[e, a, b]
        if has_hex != 0:
            for k in range(hex_ptr[p], hex_ptr[p + 1]):
                code = hex_eab[k]
                e = code >> 6
                a = (code >> 3) & 7
                b = code & 7
                acc = acc + hex_H[e, a, b]
        if has_edge != 0:
            for k in range(edge_ptr[p], edge_ptr[p + 1]):
                code = edge_eab[k]
                e = code >> 6
                a = (code >> 3) & 7
                b = code & 7
                sgn = 1.0 if a == b else -1.0
                acc = acc + sgn * edge_H[e]
        if has_hinge != 0:
            h_sc = float(0.0)
            for k in range(hinge_ptr[p], hinge_ptr[p + 1]):
                code = hinge_eab[k]
                e = code >> 6
                a = (code >> 3) & 7
                b = code & 7
                hw = hinge_w[e]
                h_sc = h_sc + (a0 + a1 * hinge_beta[e]) * hinge_k[e] * hw[a] * hw[b]
            if h_sc != 0.0:
                acc = acc + h_sc * wp.identity(n=3, dtype=float)
        if u == w:
            acc = acc + (c_m * mass[u]) * wp.identity(n=3, dtype=float) + contact_diag[u]
        bsr_blocks[p] = acc

    @wp.kernel
    def bsr_extract_diag_kernel(
        bsr_diag_idx: wp.array[int],
        bsr_blocks: wp.array[wp.mat33],
        pinned: wp.array[int],
        out_diag: wp.array[wp.vec3],
    ):
        """Extract exact system diagonal ``diag(A_ss)`` from BSR diagonal entries."""
        v = wp.tid()
        if pinned[v] != 0:
            out_diag[v] = wp.vec3(1.0, 1.0, 1.0)
            return
        D = bsr_blocks[bsr_diag_idx[v]]
        out_diag[v] = wp.vec3(wp.max(D[0, 0], 1.0e-12), wp.max(D[1, 1], 1.0e-12), wp.max(D[2, 2], 1.0e-12))

    @wp.kernel
    def bsr_matvec_batch_kernel(
        bsr_row_ptr: wp.array[int],
        bsr_col_idx: wp.array[int],
        bsr_blocks: wp.array[wp.mat33],
        pinned: wp.array[int],
        V_in: wp.array2d[wp.vec3],
        col_active: wp.array[int],
        V_out: wp.array2d[wp.vec3],
    ):
        """Zero-atomic batched 3x3 BSR matrix-vector product ``V_out[col] = A_ss V_in[col]``."""
        col, v = wp.tid()
        if col_active[col] == 0:
            return
        if pinned[v] != 0:
            V_out[col, v] = wp.vec3(0.0)
            return
        acc = wp.vec3(0.0)
        for p in range(bsr_row_ptr[v], bsr_row_ptr[v + 1]):
            acc = acc + bsr_blocks[p] * V_in[col, bsr_col_idx[p]]
        V_out[col, v] = acc

    @wp.kernel
    def batch_tile_dot_kernel(
        A: wp.array2d[wp.vec3],
        B: wp.array2d[wp.vec3],
        col_active: wp.array[int],
        n: int,
        out: wp.array[float],
    ):
        """One-block-per-column tile dot product ``out[col] = sum_v dot(A[col, v], B[col, v])`` (zero atomics)."""
        col, lane = wp.tid()
        acc = float(0.0)
        if col_active[col] != 0:
            j = lane
            while j < n:
                acc += wp.dot(A[col, j], B[col, j])
                j += wp.block_dim()
        s = wp.tile_sum(wp.tile(acc))
        if lane == 0 and col_active[col] != 0:
            out[col] = s[0]

    @wp.kernel
    def precond_sanitize_batch_kernel(
        R_batch: wp.array2d[wp.vec3],
        nodal_diag: wp.array[wp.mat33],
        pinned: wp.array[int],
        col_active: wp.array[int],
        Z_batch: wp.array2d[wp.vec3],
    ):
        col, i = wp.tid()
        if col_active[col] == 0:
            return
        if pinned[i] != 0:
            Z_batch[col, i] = wp.vec3(0.0)
            return
        zi = Z_batch[col, i]
        if wp.isfinite(zi[0]) and wp.isfinite(zi[1]) and wp.isfinite(zi[2]):
            return
        D = nodal_diag[i]
        d = (D[0, 0] + D[1, 1] + D[2, 2]) / 3.0
        if d > 0.0 and wp.isfinite(d):
            Z_batch[col, i] = R_batch[col, i] / d
        else:
            Z_batch[col, i] = wp.vec3(0.0)

    @wp.kernel
    def pcg_setup_batch_kernel(
        B_batch: wp.array2d[wp.vec3],
        pinned: wp.array[int],
        X_batch: wp.array2d[wp.vec3],
        R_batch: wp.array2d[wp.vec3],
    ):
        col, i = wp.tid()
        X_batch[col, i] = wp.vec3(0.0)
        R_batch[col, i] = wp.vec3(0.0) if pinned[i] != 0 else B_batch[col, i]

    @wp.kernel
    def pcg_copy_z_to_p_batch_kernel(
        Z_batch: wp.array2d[wp.vec3],
        col_active: wp.array[int],
        P_batch: wp.array2d[wp.vec3],
    ):
        col, i = wp.tid()
        if col_active[col] != 0:
            P_batch[col, i] = Z_batch[col, i]

    @wp.kernel
    def pcg_mark_all_active_kernel(
        m: int,
        nl_active: wp.array[int],
        has_rb: int,
        c_norm2: wp.array[float],
        col_active: wp.array[int],
    ):
        if wp.tid() != 0:
            return
        if nl_active[0] == 0:
            for col in range(m):
                col_active[col] = 0
            return
        col_active[0] = 1
        for col in range(1, m):
            col_active[col] = 1 if (has_rb == 0 or c_norm2[col - 1] > 0.0) else 0

    @wp.kernel
    def pcg_init_batch_kernel(
        m: int,
        nl_active: wp.array[int],
        rz: wp.array[float],
        cap: int,
        rz0: wp.array[float],
        pcg_it: wp.array[int],
        col_active: wp.array[int],
        any_active: wp.array[int],
    ):
        if wp.tid() != 0:
            return
        pcg_it[0] = 0
        any_on = int(0)
        for col in range(m):
            r0 = rz[col]
            rz0[col] = r0
            if nl_active[0] != 0 and col_active[col] != 0 and r0 > 0.0 and cap > 0:
                col_active[col] = 1
                any_on = 1
            else:
                col_active[col] = 0
        any_active[0] = any_on

    @wp.kernel
    def pcg_alpha_batch_kernel(
        X_batch: wp.array2d[wp.vec3],
        R_batch: wp.array2d[wp.vec3],
        P_batch: wp.array2d[wp.vec3],
        AP_batch: wp.array2d[wp.vec3],
        rz_old: wp.array[float],
        pAp: wp.array[float],
        pcg_it: wp.array[int],
        col_active: wp.array[int],
    ):
        col, i = wp.tid()
        if col_active[col] == 0:
            return
        denom = pAp[col]
        if denom <= 0.0:
            if pcg_it[0] == 0:
                X_batch[col, i] = X_batch[col, i] + P_batch[col, i]
            return
        alpha = rz_old[col] / denom
        X_batch[col, i] = X_batch[col, i] + alpha * P_batch[col, i]
        R_batch[col, i] = R_batch[col, i] - alpha * AP_batch[col, i]

    @wp.kernel
    def pcg_beta_batch_kernel(
        P_batch: wp.array2d[wp.vec3],
        Z_batch: wp.array2d[wp.vec3],
        rz_old: wp.array[float],
        rz_new: wp.array[float],
        col_active: wp.array[int],
    ):
        col, i = wp.tid()
        if col_active[col] == 0:
            return
        denom = rz_old[col]
        beta = (rz_new[col] / denom) if denom > 0.0 else 0.0
        P_batch[col, i] = Z_batch[col, i] + beta * P_batch[col, i]

    @wp.kernel
    def pcg_advance_batch_kernel(
        m: int,
        rz_old: wp.array[float],
        rz_new: wp.array[float],
        rz0: wp.array[float],
        pAp: wp.array[float],
        nl_state: wp.array[float],
        cap: int,
        pcg_it: wp.array[int],
        col_active: wp.array[int],
        any_active: wp.array[int],
        stats: wp.array[int],
    ):
        if wp.tid() != 0 or any_active[0] == 0:
            return
        it = pcg_it[0] + 1
        pcg_it[0] = it
        eta = nl_state[1]
        eta2 = eta * eta
        any_on = int(0)
        for col in range(m):
            if col_active[col] != 0:
                rn = rz_new[col]
                rz_old[col] = rn
                if rn <= eta2 * rz0[col] or it >= cap or pAp[col] <= 0.0:
                    col_active[col] = 0
                else:
                    any_on = 1
        any_active[0] = any_on
        stats[2] = wp.max(stats[2], it)
        stats[5] = wp.max(stats[5], it)

    @wp.kernel
    def rb_c_norm2_tile_kernel(
        C: wp.array[wp.vec3],
        n_q: int,
        nv: int,
        c_norm2: wp.array[float],
        col_active: wp.array[int],
    ):
        """Per-DOF norm squared of coupling column ``C[:, j]`` (zero float atomics); skips zero-contact Schur RHSs."""
        j, lane = wp.tid()
        acc = float(0.0)
        i = lane
        while i < nv:
            cv = C[i * n_q + j]
            acc += wp.dot(cv, cv)
            i += wp.block_dim()
        s = wp.tile_sum(wp.tile(acc))
        if lane == 0:
            c_norm2[j] = s[0]
            col_active[1 + j] = 1 if s[0] > 0.0 else 0
            if j == 0:
                col_active[0] = 0

    @wp.kernel
    def rb_pack_jc_kernel(
        Jc: wp.array[wp.vec3],
        nv: int,
        c_norm2: wp.array[float],
        X_batch: wp.array2d[wp.vec3],
    ):
        j, i = wp.tid()
        X_batch[1 + j, i] = Jc[j * nv + i] if c_norm2[j] > 0.0 else wp.vec3(0.0)

    @wp.kernel
    def rb_build_rhs_batch_kernel(
        grad: wp.array[wp.vec3],
        C: wp.array[wp.vec3],
        n_q: int,
        c_norm2: wp.array[float],
        B_batch: wp.array2d[wp.vec3],
    ):
        col, i = wp.tid()
        if col == 0:
            B_batch[0, i] = -grad[i]
        else:
            j = col - 1
            if c_norm2[j] > 0.0:
                B_batch[col, i] = B_batch[col, i] + C[i * n_q + j]
            else:
                B_batch[col, i] = wp.vec3(0.0)

    @wp.kernel
    def rb_unpack_schur_kernel(
        X_batch: wp.array2d[wp.vec3],
        Jc: wp.array[wp.vec3],
        nv: int,
        c_norm2: wp.array[float],
        dx0: wp.array[wp.vec3],
        W: wp.array[wp.vec3],
    ):
        col, i = wp.tid()
        if col == 0:
            dx0[i] = X_batch[0, i]
        else:
            j = col - 1
            W[j * nv + i] = (Jc[j * nv + i] - X_batch[col, i]) if c_norm2[j] > 0.0 else wp.vec3(0.0)

    @wp.kernel
    def single_pack_rhs_kernel(grad: wp.array[wp.vec3], B_batch: wp.array2d[wp.vec3]):
        i = wp.tid()
        B_batch[0, i] = -grad[i]

    @wp.kernel
    def single_unpack_dx_kernel(X_batch: wp.array2d[wp.vec3], dx: wp.array[wp.vec3]):
        i = wp.tid()
        dx[i] = X_batch[0, i]

    @wp.kernel
    def copy_2d_col_to_1d_kernel(
        src: wp.array2d[wp.vec3],
        col: int,
        col_active: wp.array[int],
        dst: wp.array[wp.vec3],
    ):
        i = wp.tid()
        dst[i] = src[col, i] if col_active[col] != 0 else wp.vec3(0.0)

    @wp.kernel
    def add_1d_to_2d_col_kernel(
        src: wp.array[wp.vec3],
        col: int,
        col_active: wp.array[int],
        dst: wp.array2d[wp.vec3],
    ):
        i = wp.tid()
        if col_active[col] != 0:
            dst[col, i] = dst[col, i] + src[i]

    _ELASTIC_KERNELS = {
        "tet_rest": compute_tet_rest_kernel,
        "tet_grad": assemble_tet_grad_kernel,
        "tet_mas": assemble_tet_mas_level_kernel,
        "tet_matvec": matvec_tet_kernel,
        "tet_snh_eigen": tet_snh_eigen_kernel,
        "tet_guard": tet_inversion_guard_kernel,
        "fold_clamp": fold_step_clamp_kernel,
        "precond_sanitize": precond_sanitize_kernel,
        "scale_fraction": scale_step_fraction_kernel,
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
        "predictor": predictor_kernel,
        "predictor_step": predictor_step_kernel,
        "alpha_state": alpha_state_kernel,
        "end_update": end_update_kernel,
        "dot": vec3_dot_kernel,
        "axpy": axpy_vec3_kernel,
        "neg_copy": neg_copy_kernel,
        "neg_column": neg_column_kernel,
        "add_column": add_column_kernel,
        "sub_from": sub_from_kernel,
        "pcg_init": pcg_init_kernel,
        "pcg_alpha": pcg_alpha_kernel,
        "pcg_beta": pcg_beta_kernel,
        "pcg_advance": pcg_advance_kernel,
        "nl_reset": nl_reset_kernel,
        "nl_reduce": nl_reduce_kernel,
        "nl_finalize": nl_finalize_kernel,
        "nl_unconverged": nl_unconverged_kernel,
        "nl_step_stats": nl_step_stats_kernel,
        "ls_diff": ls_diff_kernel,
        "ls_tile_dot": ls_tile_dot_kernel,
        "ls_save_phi0": ls_save_phi0_kernel,
        "ls_init": ls_init_kernel,
        "ls_set_trial": ls_set_trial_kernel,
        "ls_advance": ls_advance_kernel,
        "tri_svk_elem_hess": tri_svk_elem_hess_kernel,
        "tet_elem_hess": tet_elem_hess_kernel,
        "stretch_elem_hess": stretch_elem_hess_kernel,
        "bsr_assemble": bsr_assemble_kernel,
        "bsr_extract_diag": bsr_extract_diag_kernel,
        "bsr_matvec_batch": bsr_matvec_batch_kernel,
        "batch_tile_dot": batch_tile_dot_kernel,
        "precond_sanitize_batch": precond_sanitize_batch_kernel,
        "pcg_setup_batch": pcg_setup_batch_kernel,
        "pcg_copy_z_to_p_batch": pcg_copy_z_to_p_batch_kernel,
        "pcg_mark_all_active": pcg_mark_all_active_kernel,
        "pcg_init_batch": pcg_init_batch_kernel,
        "pcg_alpha_batch": pcg_alpha_batch_kernel,
        "pcg_beta_batch": pcg_beta_batch_kernel,
        "pcg_advance_batch": pcg_advance_batch_kernel,
        "rb_c_norm2_tile": rb_c_norm2_tile_kernel,
        "rb_pack_jc": rb_pack_jc_kernel,
        "rb_build_rhs_batch": rb_build_rhs_batch_kernel,
        "rb_unpack_schur": rb_unpack_schur_kernel,
        "single_pack_rhs": single_pack_rhs_kernel,
        "single_unpack_dx": single_unpack_dx_kernel,
        "copy_2d_col_to_1d": copy_2d_col_to_1d_kernel,
        "add_1d_to_2d_col": add_1d_to_2d_col_kernel,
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


#: Index layout of the device statistics counters (``SolverElasticOGC.nonlinear_stats``).
STAT_STEPS, STAT_NEWTON_SOLVES, STAT_PCG_MAX, STAT_UNCONVERGED, STAT_STEP_SOLVES, STAT_STEP_PCG_MAX = range(6)
STAT_HIST0 = 6
STAT_COUNT = 16


class _Obstacles:
    """Device obstacle table (see :mod:`ogc_contact` for the kinds)."""

    def __init__(self, specs: list, device: Any) -> None:
        import warp as wp

        n = len(specs)
        self.count = n
        f32 = np.float32
        local = np.array([[*s["pos"], *s["quat"]] for s in specs], dtype=f32).reshape(n, 7)
        self.kind = wp.array(np.array([s["kind"] for s in specs], dtype=np.int32), dtype=wp.int32, device=device)
        self.dims = wp.array(np.array([s["dims"] for s in specs], dtype=f32).reshape(n, 3), dtype=wp.vec3, device=device)
        self.mu = wp.array(np.array([s["mu"] for s in specs], dtype=f32), dtype=float, device=device)
        self.k = wp.array(np.array([s.get("k", 0.0) for s in specs], dtype=f32), dtype=float, device=device)
        self.body = wp.array(np.array([s["body"] for s in specs], dtype=np.int32), dtype=wp.int32, device=device)
        self.rb = wp.array(np.array([s["rb"] for s in specs], dtype=np.int32), dtype=wp.int32, device=device)
        self.local = wp.array(local, dtype=wp.transform, device=device)
        self.X = wp.array(local, dtype=wp.transform, device=device)
        self.v = wp.zeros(n, dtype=wp.vec3, device=device)
        self.w = wp.zeros(n, dtype=wp.vec3, device=device)
        self.c = wp.array(local[:, 0:3].copy(), dtype=wp.vec3, device=device)
        self.needs_sync = any(s["body"] >= 0 and s["rb"] < 0 for s in specs)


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

    The step is 100% device resident: Newton convergence, PCG termination and the rigid-block Schur
    solve are driven by device flags (conditional CUDA-graph nodes when supported, masked fixed-length
    graphs otherwise). The first step(s) run eagerly to JIT kernels and measure the PCG length.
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
        beta0 = float(self.config.rayleigh_stiffness_beta)

        pin_np = (
            np.asarray(pinned, dtype=np.int32)
            if pinned is not None
            else np.zeros(self.num_verts, dtype=np.int32)
        )
        self.pinned_np = pin_np
        self.pinned_wp = wp.array(pin_np, dtype=int, device=device)

        # Build element topology & connectivity edges for MAS hierarchy
        all_edges = []
        self.num_tets = 0
        self.tets_wp = None
        self.Dm_inv_wp = None
        self.rest_vol_wp = None
        self.tet_mu_wp = None
        self.tet_lam_wp = None
        self.tet_beta_wp = None
        t_np = None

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
            self.tet_mu_wp = wp.array(np.full(self.num_tets, self.mu, dtype=np.float32), dtype=float, device=device)
            self.tet_lam_wp = wp.array(np.full(self.num_tets, self.lam, dtype=np.float32), dtype=float, device=device)
            self.tet_beta_wp = wp.array(np.full(self.num_tets, beta0, dtype=np.float32), dtype=float, device=device)
            # Clamped stable Neo-Hookean eigensystem at the alpha-level state (refreshed every assembly)
            self._tet_eig_U = wp.zeros(self.num_tets, dtype=wp.mat33, device=device)
            self._tet_eig_V = wp.zeros(self.num_tets, dtype=wp.mat33, device=device)
            self._tet_eig_twist = wp.zeros(self.num_tets, dtype=wp.vec3, device=device)
            self._tet_eig_flip = wp.zeros(self.num_tets, dtype=wp.vec3, device=device)
            self._tet_eig_scale = wp.zeros(self.num_tets, dtype=wp.mat33, device=device)

        self.num_hexes = 0
        self.hexes_wp = None
        self.B_gauss_wp = None
        self.w_gauss_wp = None
        self.B_center_wp = None
        self.vol_hex_wp = None
        self.hex_mu_wp = None
        self.hex_lam_wp = None
        self.hex_beta_wp = None
        self._hex_geom_np = None
        self.hex_frame_wp = None
        self.B_gauss_tl_wp = None
        self.B_center_tl_wp = None
        h_np = None

        if hexes is not None and len(hexes) > 0:
            h_np = np.asarray(hexes, dtype=np.int32).reshape(-1, 8)
            self.num_hexes = len(h_np)
            Bg, wg, Bc, vh = precompute_hex8_sri_shape_grads_cpu(v0, h_np)
            self.hexes_wp = wp.array(h_np, dtype=int, device=device)
            self.B_gauss_wp = wp.array(Bg, dtype=float, device=device)
            self.w_gauss_wp = wp.array(wg, dtype=float, device=device)
            self.B_center_wp = wp.array(Bc, dtype=float, device=device)
            self.vol_hex_wp = wp.array(vh, dtype=float, device=device)
            self._hex_geom_np = (Bg, wg, Bc, vh)
            if self.config.hex_formulation == "total_lagrangian":
                R_np, Bg_t, Bc_t = precompute_hex8_frames_cpu(v0, h_np, Bg, Bc)
                self.hex_frame_wp = wp.array(R_np, dtype=wp.mat33, device=device)
                self.B_gauss_tl_wp = wp.array(Bg_t, dtype=float, device=device)
                self.B_center_tl_wp = wp.array(Bc_t, dtype=float, device=device)
            for e_i in range(self.num_hexes):
                mv = 0.125 * float(density) * float(vh[e_i])
                for k in range(8):
                    mass_np[h_np[e_i, k]] += mv
            all_edges.append(edges_from_hexes(h_np))
            self.hex_mu_wp = wp.array(np.full(self.num_hexes, self.mu, dtype=np.float32), dtype=float, device=device)
            self.hex_lam_wp = wp.array(np.full(self.num_hexes, self.lam, dtype=np.float32), dtype=float, device=device)
            self.hex_beta_wp = wp.array(np.full(self.num_hexes, beta0, dtype=np.float32), dtype=float, device=device)

        self.num_tris = 0
        self.tris_wp = None
        self.tri_dm_inv_wp = None
        self.tri_rest_area_wp = None
        self.tri_thick_wp = None
        self.tri_mu_wp = None
        self.tri_lam_wp = None
        self.tri_beta_wp = None
        self.num_edges = 0
        self.edges_wp = None
        self.edge_rest_wp = None
        self.num_hinges = 0
        self.hinges_wp = None
        self.hinge_w_wp = None
        self.hinge_k_wp = None
        self.hinge_beta_wp = None
        tri_np = None
        self._tri_geom_np = None
        self._hinges_np = np.zeros((0, 4), dtype=np.int32)
        self._hinge_w_np = np.zeros((0, 4), dtype=np.float32)
        self._edges_np = None

        if tris is not None and len(tris) > 0:
            tri_np = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
            self.num_tris = len(tri_np)
            self.tris_wp = wp.array(tri_np, dtype=wp.vec3i, device=device)
            dm_inv_np, area_np = precompute_tri_svk_rest_cpu(v0, tri_np)
            self._tri_geom_np = (dm_inv_np, area_np)
            self.tri_dm_inv_wp = wp.array(dm_inv_np, dtype=wp.mat22, device=device)
            self.tri_rest_area_wp = wp.array(area_np, dtype=float, device=device)
            n_t = self.num_tris
            self.tri_thick_wp = wp.array(np.full(n_t, self.cloth_thickness, dtype=np.float32), dtype=float, device=device)
            self.tri_mu_wp = wp.array(np.full(n_t, self.mu_2d, dtype=np.float32), dtype=float, device=device)
            self.tri_lam_wp = wp.array(np.full(n_t, self.lam_ps, dtype=np.float32), dtype=float, device=device)
            self.tri_beta_wp = wp.array(np.full(n_t, beta0, dtype=np.float32), dtype=float, device=device)

            e_np, r_np = build_unique_edges_cpu(v0, tri_np)
            self.num_edges = len(e_np)
            self.edges_wp = wp.array(e_np, dtype=wp.vec2i, device=device)
            self.edge_rest_wp = wp.array(r_np, dtype=float, device=device)
            self._edges_np = (e_np, r_np)
            hg_np, hw_np = build_cloth_hinges_cpu(v0, tri_np)
            self.num_hinges = len(hg_np)
            self._hinges_np = hg_np
            self._hinge_w_np = hw_np
            if self.num_hinges > 0:
                self.hinges_wp = wp.array(hg_np, dtype=wp.vec4i, device=device)
                self.hinge_w_wp = wp.array(hw_np, dtype=wp.vec4, device=device)
                self.hinge_k_wp = wp.array(np.full(self.num_hinges, self.k_bend, dtype=np.float32), dtype=float, device=device)
                self.hinge_beta_wp = wp.array(np.full(self.num_hinges, beta0, dtype=np.float32), dtype=float, device=device)
            areal = float(density) * float(cloth_thickness)
            for tri in tri_np:
                p0, p1, p2 = v0[tri[0]], v0[tri[1]], v0[tri[2]]
                area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
                mv = (areal * area) / 3.0
                for k in range(3):
                    mass_np[tri[k]] += mv
            all_edges.append(edges_from_tris(tri_np))

        self._elements_np = {"tets": t_np, "hexes": h_np, "tris": tri_np}
        self._v0_np = v0
        if mass is not None:
            mass_np = np.asarray(mass, dtype=np.float32)
        self.mass_np = mass_np
        self.mass_wp = wp.array(mass_np, dtype=float, device=device)
        self._has_damping = beta0 > 0.0
        self._beta_max = beta0
        # Rest elastic diagonal stiffness per vertex (float32 residual floor of the Newton test)
        self._k_el_wp = wp.array(self._elastic_diag_np(), dtype=float, device=device)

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

        # Boundary vertices (the only ones tested against obstacles)
        bnd = boundary_vertices(self.num_verts, tets=t_np, hexes=h_np, tris=tri_np)
        if bnd.size == 0:
            bnd = np.arange(self.num_verts, dtype=np.int32)
        self.boundary_np = bnd
        self.num_boundary = int(len(bnd))
        self.boundary_wp = wp.array(bnd, dtype=int, device=device)

        # Per-vertex contact parameters (defaults from the OGC config; builders override)
        nv = self.num_verts
        oc = self.ogc_cfg
        self._v_offset_wp = wp.array(np.full(nv, oc.obstacle_offset, dtype=np.float32), dtype=float, device=device)
        self._v_mu_wp = wp.array(np.full(nv, oc.friction_mu, dtype=np.float32), dtype=float, device=device)
        self._v_dhat_wp = wp.array(np.full(nv, oc.d_hat, dtype=np.float32), dtype=float, device=device)
        self._v_k_wp = wp.array(np.full(nv, oc.stiffness, dtype=np.float32), dtype=float, device=device)
        self._v_rmin_wp = wp.array(np.full(nv, oc.min_clearance, dtype=np.float32), dtype=float, device=device)
        self._v_epsv_wp = wp.array(np.full(nv, oc.friction_eps_v, dtype=np.float32), dtype=float, device=device)

        # Persistent solver workspaces (allocated ONCE)
        self.x_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.x_prev_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.x_tilde_wp = wp.array(v0, dtype=wp.vec3, device=device)
        self.vel_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.acc_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.f_ext_wp = wp.zeros(nv, dtype=wp.vec3, device=device)

        self._grad = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._x_alpha = wp.array(v0, dtype=wp.vec3, device=device)
        self._v_alpha = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._damp_grad = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._nodal_diag = wp.zeros(nv, dtype=wp.mat33, device=device)
        self._contact_diag = wp.zeros(nv, dtype=wp.mat33, device=device)
        self._safety_r = wp.zeros(nv, dtype=float, device=device)
        self._alpha_v = wp.zeros(nv, dtype=float, device=device)
        self._guard_beta = wp.zeros(nv, dtype=float, device=device)
        self._guard_g = wp.zeros(1, dtype=float, device=device)
        self._step_acc = wp.zeros(1, dtype=wp.vec3, device=device)
        self._dx = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._dx0 = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._rhs = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._r = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._z = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._p = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._Ap = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._rz_old_buf = wp.zeros(1, dtype=float, device=device)
        self._pAp_buf = wp.zeros(1, dtype=float, device=device)
        self._rz_new_buf = wp.zeros(1, dtype=float, device=device)
        self._rz0_buf = wp.zeros(1, dtype=float, device=device)
        self._hotspot_buf = wp.zeros(1, dtype=float, device=device)
        # Device convergence state (drives conditional graph nodes; never read inside a step)
        self._nl_active = wp.zeros(1, dtype=int, device=device)
        self._nl_loop = wp.zeros(1, dtype=int, device=device)
        self._pcg_active = wp.zeros(1, dtype=int, device=device)
        self._pcg_it = wp.zeros(1, dtype=int, device=device)
        self._nl_acc = wp.zeros(3, dtype=float, device=device)
        self._nl_state = wp.zeros(4, dtype=float, device=device)
        self._stats = wp.zeros(STAT_COUNT, dtype=int, device=device)
        # Device-resident coupled directional-derivative line search workspaces (allocated ONCE)
        self._ls_x0 = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._ls_du = wp.zeros(nv, dtype=wp.vec3, device=device)
        self._ls_state = wp.zeros(8, dtype=float, device=device)
        self._ls_active = wp.zeros(1, dtype=int, device=device)
        self._ls_restore = wp.zeros(1, dtype=int, device=device)
        self._ls_it = wp.zeros(1, dtype=int, device=device)
        self._ls_dot = wp.zeros(1, dtype=float, device=device)

        # Static 3x3 Block-CSR (BSR) structure and batched multi-RHS PCG workspaces (zero float atomics)
        self._bsr_nnz = 0
        self._batch_m = 0
        self._B_b = None
        self._X_b = None
        self._R_b = None
        self._Z_b = None
        self._P_b = None
        self._AP_b = None
        self._rz_old_b = None
        self._rz_new_b = None
        self._rz0_b = None
        self._pAp_b = None
        self._col_active_b = None
        self._c_norm2_b = wp.zeros(1, dtype=float, device=device)
        if hasattr(self.mas, "bind_bsr"):
            self._init_bsr(device)
            self._ensure_batch(1)

        # Obstacle table (host specs; uploaded outside graph capture)
        self._obstacle_specs: list[dict[str, Any]] = []
        self._obs: _Obstacles | None = None
        self.n_box_obstacles: int = 0

        # Optional cloth VF + EE self-contact stencil buffers
        self._sc_max_pairs = int(max(1, self.ogc_cfg.self_contact_max_pairs))
        self._sc_count = None
        self._sc_ids = None
        self._sc_w = None
        if self.ogc_cfg.self_contact_enabled and self.num_tris > 0:
            self._sc_count = wp.zeros(1, dtype=int, device=device)
            self._sc_ids = wp.zeros(self._sc_max_pairs, dtype=wp.vec4i, device=device)
            self._sc_w = wp.zeros(self._sc_max_pairs, dtype=wp.vec4, device=device)

        # Rigid block (monolithic local Schur): host spec now, device state bound on the first step
        self._spring_pan_cfg: dict[str, Any] | None = None
        self._rb_bodies: list[RigidBlockBody] | None = None
        self._rb_obstacles: list[dict[str, Any]] = []
        self._rb_point_contact: dict[str, Any] | None = None
        self._rb_gravity: tuple[float, float, float] | None = None
        self.rigid_block: RigidBlockGPU | None = None
        self._rb_body_f = None

        # Newton template / PCG length / graph state (host-static per captured graph)
        self._K = max(1, int(self.config.newton_iters))
        self._pcg_cap = max(0, int(self.config.pcg_iters))
        self._measured = self._pcg_cap > 0
        self._conditional = False
        self._step_graphs: dict[Any, Any] = {}
        self._frozen_dt = -1.0
        self._setup_done = False
        self._co: dict[str, float] = {}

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
                if hasattr(self._coarse_gpu, "bind_sparsity") and getattr(self, "_bsr_row_ptr_np", None) is not None:
                    self._coarse_gpu.bind_sparsity(
                        self._bsr_row_ptr_np,
                        self._bsr_col_np,
                        has_dynamic_offdiag=False,
                    )
                if hasattr(self._coarse_gpu, "ensure_batch"):
                    self._coarse_gpu.ensure_batch(1)

    def _init_bsr(self, device: Any) -> None:
        """Build static 3x3 Block-CSR adjacency and element-to-BSR gather maps (host, once; zero float atomics)."""
        import warp as wp

        nv = self.num_verts
        els = self._elements_np
        u_parts = [np.arange(nv, dtype=np.int64)]
        w_parts = [np.arange(nv, dtype=np.int64)]
        fam_raw: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def _collect(name: str, conn: np.ndarray | None, k_nodes: int) -> None:
            if conn is None or len(conn) == 0:
                return
            arr = np.asarray(conn, dtype=np.int64).reshape(-1, k_nodes)
            ne = len(arr)
            e_ids = np.repeat(np.arange(ne, dtype=np.int64), k_nodes * k_nodes)
            aa = np.tile(np.repeat(np.arange(k_nodes, dtype=np.int64), k_nodes), ne)
            bb = np.tile(np.arange(k_nodes, dtype=np.int64), ne * k_nodes)
            uu = arr[e_ids, aa]
            ww = arr[e_ids, bb]
            eab = ((e_ids << 6) | (aa << 3) | bb).astype(np.int32)
            u_parts.append(uu)
            w_parts.append(ww)
            fam_raw[name] = (uu, ww, eab)

        if self.config.use_svk_cloth and self.num_tris > 0:
            _collect("tri", els["tris"], 3)
        elif self.num_edges > 0 and self._edges_np is not None:
            _collect("edge", self._edges_np[0], 2)
        if self.num_tets > 0:
            _collect("tet", els["tets"], 4)
        if self.num_hexes > 0:
            _collect("hex", els["hexes"], 8)
        if self.num_hinges > 0:
            _collect("hinge", self._hinges_np, 4)

        all_u = np.concatenate(u_parts)
        all_w = np.concatenate(w_parts)
        keys = np.unique(all_u * np.int64(nv) + all_w)
        bsr_row = (keys // np.int64(nv)).astype(np.int32)
        bsr_col = (keys % np.int64(nv)).astype(np.int32)
        nnz = int(len(keys))
        row_counts = np.bincount(bsr_row, minlength=nv).astype(np.int32)
        row_ptr = np.zeros(nv + 1, dtype=np.int32)
        np.cumsum(row_counts, out=row_ptr[1:])
        diag_keys = np.arange(nv, dtype=np.int64) * np.int64(nv + 1)
        diag_idx = np.searchsorted(keys, diag_keys).astype(np.int32)

        self._bsr_nnz = nnz
        self._bsr_row_ptr_np = row_ptr
        self._bsr_col_np = bsr_col
        self._bsr_row_wp = wp.array(bsr_row, dtype=int, device=device)
        self._bsr_col_wp = wp.array(bsr_col, dtype=int, device=device)
        self._bsr_row_ptr_wp = wp.array(row_ptr, dtype=int, device=device)
        self._bsr_diag_idx_wp = wp.array(diag_idx, dtype=int, device=device)
        self._bsr_blocks_wp = wp.zeros(max(1, nnz), dtype=wp.mat33, device=device)
        if hasattr(self.mas, "bind_bsr"):
            self.mas.bind_bsr(row_ptr, bsr_col)

        dummy_ptr = wp.zeros(max(2, nnz + 1), dtype=int, device=device)
        dummy_eab = wp.zeros(1, dtype=int, device=device)
        self._bsr_fam_ptr: dict[str, Any] = {}
        self._bsr_fam_eab: dict[str, Any] = {}
        self._bsr_has_fam: dict[str, int] = {}
        for name in ("tri", "tet", "hex", "edge", "hinge"):
            if name not in fam_raw:
                self._bsr_has_fam[name] = 0
                self._bsr_fam_ptr[name] = dummy_ptr
                self._bsr_fam_eab[name] = dummy_eab
                continue
            uu, ww, eab = fam_raw[name]
            pos = np.searchsorted(keys, uu * np.int64(nv) + ww).astype(np.int32)
            order = np.argsort(pos, kind="stable")
            eab_s = eab[order]
            cnt = np.bincount(pos[order], minlength=nnz).astype(np.int32)
            ptr = np.zeros(nnz + 1, dtype=np.int32)
            np.cumsum(cnt, out=ptr[1:])
            self._bsr_has_fam[name] = 1
            self._bsr_fam_ptr[name] = wp.array(ptr, dtype=int, device=device)
            self._bsr_fam_eab[name] = wp.array(eab_s if len(eab_s) else np.zeros(1, dtype=np.int32), dtype=int, device=device)

        # Element Hessian scratch arrays (written with zero atomics once per Newton iter)
        self._tri_H_wp = wp.zeros((max(1, self.num_tris), 3, 3), dtype=wp.mat33, device=device) if self._bsr_has_fam["tri"] else wp.zeros((1, 1, 1), dtype=wp.mat33, device=device)
        self._tet_H_wp = wp.zeros((max(1, self.num_tets), 4, 4), dtype=wp.mat33, device=device) if self._bsr_has_fam["tet"] else wp.zeros((1, 1, 1), dtype=wp.mat33, device=device)
        self._hex_H_wp = wp.zeros((max(1, self.num_hexes), 8, 8), dtype=wp.mat33, device=device) if self._bsr_has_fam["hex"] else wp.zeros((1, 1, 1), dtype=wp.mat33, device=device)
        if self._bsr_has_fam["hex"] and self.config.hex_formulation == "total_lagrangian":
            self._hex_F_gp_wp = wp.zeros((max(1, self.num_hexes), 9), dtype=wp.mat33, device=device)
            self._hex_Sp_gp_wp = wp.zeros((max(1, self.num_hexes), 9), dtype=wp.mat33, device=device)
        else:
            self._hex_F_gp_wp = None
            self._hex_Sp_gp_wp = None
        self._edge_H_wp = wp.zeros(max(1, self.num_edges), dtype=wp.mat33, device=device) if self._bsr_has_fam["edge"] else wp.zeros(1, dtype=wp.mat33, device=device)
        self._dummy_hinge_w = wp.zeros(1, dtype=wp.vec4, device=device)
        self._dummy_hinge_f = wp.zeros(1, dtype=float, device=device)

    def _ensure_batch(self, m: int) -> None:
        """Pre-allocate batched multi-RHS PCG buffers for ``m`` columns (outside graph capture)."""
        import warp as wp

        m_i = max(1, int(m))
        if self._batch_m >= m_i and self._B_b is not None:
            return
        dev, nv = self.device, self.num_verts
        self._B_b = wp.zeros((m_i, nv), dtype=wp.vec3, device=dev)
        self._X_b = wp.zeros((m_i, nv), dtype=wp.vec3, device=dev)
        self._R_b = wp.zeros((m_i, nv), dtype=wp.vec3, device=dev)
        self._Z_b = wp.zeros((m_i, nv), dtype=wp.vec3, device=dev)
        self._P_b = wp.zeros((m_i, nv), dtype=wp.vec3, device=dev)
        self._AP_b = wp.zeros((m_i, nv), dtype=wp.vec3, device=dev)
        self._rz_old_b = wp.zeros(m_i, dtype=float, device=dev)
        self._rz_new_b = wp.zeros(m_i, dtype=float, device=dev)
        self._rz0_b = wp.zeros(m_i, dtype=float, device=dev)
        self._pAp_b = wp.zeros(m_i, dtype=float, device=dev)
        self._col_active_b = wp.zeros(m_i, dtype=int, device=dev)
        self._c_norm2_b = wp.zeros(max(1, m_i - 1), dtype=float, device=dev)
        self._batch_m = m_i
        if hasattr(self.mas, "ensure_batch"):
            self.mas.ensure_batch(m_i)
        if getattr(self, "_coarse_gpu", None) is not None and hasattr(self._coarse_gpu, "ensure_batch"):
            self._coarse_gpu.ensure_batch(m_i)

    def _elastic_diag_np(self, mats: dict | None = None) -> np.ndarray:
        """Largest-eigenvalue bound of each vertex's rest elastic stiffness block (per-element materials).

        ``mats`` optionally maps a family (``"tet"``, ``"hex"``, ``"tri"``) to ``(mu_e, lam_e[, thick_e])`` and
        ``"hinge"`` to ``k_h``; defaults are the constructor materials.
        """
        mats = mats or {}
        k = np.zeros(self.num_verts, dtype=np.float64)
        v0 = np.asarray(self._v0_np, dtype=np.float64)
        els = self._elements_np
        if els["tets"] is not None:
            t = els["tets"]
            mu_e, lam_e = mats.get("tet", (np.full(len(t), self.mu), np.full(len(t), self.lam)))
            Dm = np.stack([v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]], v0[t[:, 3]] - v0[t[:, 0]]], axis=2)
            V = np.abs(np.linalg.det(Dm)) / 6.0
            Dinv = np.linalg.inv(Dm)
            b = np.concatenate([-Dinv.sum(axis=1, keepdims=True), Dinv], axis=1)  # (n, 4, 3): rows of Dm^-1
            c = V * (np.asarray(lam_e) + 2.0 * np.asarray(mu_e))
            np.add.at(k, t.reshape(-1), (c[:, None] * np.sum(b * b, axis=2)).reshape(-1))
        if els["hexes"] is not None and self._hex_geom_np is not None:
            h = els["hexes"]
            Bg, wg, Bc, vh = (np.asarray(a, dtype=np.float64) for a in self._hex_geom_np)
            mu_e, lam_e = mats.get("hex", (np.full(len(h), self.mu), np.full(len(h), self.lam)))
            mu_e, lam_e = np.asarray(mu_e), np.asarray(lam_e)
            kq = np.einsum("eq,eqa->ea", wg, np.sum(Bg * Bg, axis=3)) * (2.0 * mu_e)[:, None]
            kc = (vh * (lam_e + 2.0 * mu_e))[:, None] * np.sum(Bc * Bc, axis=2)
            np.add.at(k, h.reshape(-1), (kq + kc).reshape(-1))
        if els["tris"] is not None and self._tri_geom_np is not None:
            tr = els["tris"]
            dm, area = (np.asarray(a, dtype=np.float64) for a in self._tri_geom_np)
            mu_e, lam_e, th_e = mats.get("tri", (np.full(len(tr), self.mu_2d), np.full(len(tr), self.lam_ps),
                                                 np.full(len(tr), self.cloth_thickness)))
            a_, b_, c_, d_ = dm[:, 0, 0], dm[:, 0, 1], dm[:, 1, 0], dm[:, 1, 1]
            bn = np.stack([(a_ + c_) ** 2 + (b_ + d_) ** 2, a_ ** 2 + b_ ** 2, c_ ** 2 + d_ ** 2], axis=1)
            coef = np.asarray(th_e) * area * (np.asarray(lam_e) + 2.0 * np.asarray(mu_e))
            np.add.at(k, tr.reshape(-1), (coef[:, None] * bn).reshape(-1))
            if not self.config.use_svk_cloth and self._edges_np is not None:
                e_np, r_np = self._edges_np
                ke = self.k_stretch / np.maximum(np.asarray(r_np, dtype=np.float64), np.finfo(np.float32).tiny)
                np.add.at(k, e_np.reshape(-1), np.repeat(ke, 2))
        if self.num_hinges > 0:
            kh = np.asarray(mats.get("hinge", np.full(self.num_hinges, self.k_bend)), dtype=np.float64)
            w = np.asarray(self._hinge_w_np, dtype=np.float64)
            np.add.at(k, self._hinges_np.reshape(-1), (kh[:, None] * w * w).reshape(-1))
        return k.astype(np.float32)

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

    # ------------------------------------------------------------------
    # Configuration (host side, before stepping)
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset transient integrator state, preconditioner and captured graphs for replays."""
        import warp as wp

        wp.copy(self.x_wp, self.x0_wp)
        wp.copy(self.x_prev_wp, self.x0_wp)
        self.vel_wp.zero_()
        self.acc_wp.zero_()
        self._frozen_dt = -1.0
        self._step_graphs = {}
        if self.rigid_block is not None:
            # Re-bound from the next step's input state (host, outside capture)
            self.rigid_block = None
            self._setup_done = False

    def set_obstacles(
        self,
        kinds: Any,
        positions: Any,
        quats_xyzw: Any,
        dims: Any,
        *,
        mu: Any = None,
        k: Any = None,
        body_idx: Any = None,
        rigid_block_body: Any = None,
        append: bool = True,
    ) -> None:
        """Register OGC obstacles (half-space / box / sphere / capsule, see :mod:`ogc_contact`).

        Poses are world poses for static obstacles (``body_idx = -1``) and local poses relative to the
        body for body-attached ones; ``rigid_block_body`` attaches the obstacle to a body of the rigid block
        (its pose then follows the coupled solve). Uploaded on the next step, outside graph capture.
        """
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        n = len(pos)
        kinds_a = np.broadcast_to(np.asarray(kinds, dtype=np.int64), (n,))
        quat = np.asarray(quats_xyzw, dtype=np.float64).reshape(n, 4)
        dm = np.asarray(dims, dtype=np.float64).reshape(n, 3)
        mu_a = np.broadcast_to(np.asarray(self.ogc_cfg.friction_mu if mu is None else mu, dtype=np.float64), (n,))
        k_a = np.broadcast_to(np.asarray(0.0 if k is None else k, dtype=np.float64), (n,))
        bi = np.broadcast_to(np.asarray(-1 if body_idx is None else body_idx, dtype=np.int64), (n,))
        rbi = np.broadcast_to(np.asarray(-1 if rigid_block_body is None else rigid_block_body, dtype=np.int64), (n,))
        if not append:
            self._obstacle_specs = []
        for i in range(n):
            self._obstacle_specs.append({
                "kind": int(kinds_a[i]), "pos": tuple(float(v) for v in pos[i]),
                "quat": tuple(float(v) for v in quat[i]), "dims": tuple(float(v) for v in dm[i]),
                "mu": float(mu_a[i]), "k": float(k_a[i]), "body": int(bi[i]), "rb": int(rbi[i]),
            })
        self.n_box_obstacles = sum(1 for s in self._obstacle_specs if s["kind"] == OBS_BOX)
        self._obs = None
        self._step_graphs = {}

    def set_box_obstacles(
        self,
        box_pos_np: np.ndarray,
        box_quat_xyzw_np: np.ndarray,
        box_he_np: np.ndarray,
        *,
        box_body_idx_np: np.ndarray | None = None,
        box_vel_np: np.ndarray | None = None,
    ) -> None:
        """Register static or kinematic oriented rigid boxes as OGC contact obstacles (obstacle-table wrapper).

        Kinematic boxes (``box_body_idx_np >= 0``) follow ``state_in.body_q / body_qd`` every step, so the
        initial ``box_vel_np`` is not needed.
        """
        del box_vel_np
        pos = np.asarray(box_pos_np, dtype=np.float32).reshape(-1, 3)
        if len(pos) == 0:
            return
        bidx = None if box_body_idx_np is None else np.asarray(box_body_idx_np, dtype=np.int64).reshape(-1)
        quat = np.asarray(box_quat_xyzw_np, dtype=np.float64).reshape(-1, 4)
        if bidx is not None:
            # Body-attached boxes: their pose comes from the body (shape at the body origin)
            quat = np.where((bidx >= 0)[:, None], np.array([[0.0, 0.0, 0.0, 1.0]]), quat)
            pos = np.where((bidx >= 0)[:, None], 0.0, pos)
        self.set_obstacles(OBS_BOX, pos, quat, box_he_np, body_idx=bidx)

    def set_vertex_contact(self, *, offset: Any = None, mu: Any = None, d_hat: Any = None, k: Any = None,
                           r_min: Any = None, eps_v: Any = None) -> None:
        """Per-vertex OGC parameters: offset surface, Coulomb coefficient, barrier width / stiffness,
        safety-radius floor and friction slip velocity (scalars broadcast)."""
        for arr, val in ((self._v_offset_wp, offset), (self._v_mu_wp, mu), (self._v_dhat_wp, d_hat),
                         (self._v_k_wp, k), (self._v_rmin_wp, r_min), (self._v_epsv_wp, eps_v)):
            if val is not None:
                arr.assign(np.broadcast_to(np.asarray(val, dtype=np.float32), (self.num_verts,)).copy())

    def set_material_regions(self, regions: list[dict[str, Any]]) -> None:
        """Per-element materials from vertex ranges: each region is a dict with ``range`` ``(start, end)``,
        ``youngs``, ``nu``, ``beta`` (Rayleigh stiffness damping) and optional ``thickness`` / ``bend_k``.
        Elements are assigned by their first vertex."""
        owner = np.full(self.num_verts, -1, dtype=np.int64)
        for r_i, reg in enumerate(regions):
            s, e = int(reg["range"][0]), int(reg["range"][1])
            owner[s:e] = r_i

        def per_elem(first_vertices, key_fn):
            out = np.zeros(len(first_vertices), dtype=np.float32)
            for i, v in enumerate(first_vertices):
                r = owner[int(v)]
                out[i] = key_fn(regions[r]) if r >= 0 else key_fn(None)
            return out

        def lame(reg):
            if reg is None:
                return self.mu, self.lam
            E, nu = float(reg["youngs"]), float(reg["nu"])
            return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

        def lame_ps(reg):
            if reg is None:
                return self.mu_2d, self.lam_ps
            E, nu = float(reg["youngs"]), float(reg["nu"])
            return E / (2.0 * (1.0 + nu)), E * nu / (1.0 - nu * nu)

        def beta(reg):
            return float(self.config.rayleigh_stiffness_beta) if reg is None else float(reg.get("beta", 0.0))

        els = self._elements_np
        mats: dict[str, Any] = {}
        if els["tets"] is not None:
            fv = els["tets"][:, 0]
            mats["tet"] = (per_elem(fv, lambda r: lame(r)[0]), per_elem(fv, lambda r: lame(r)[1]))
            self.tet_mu_wp.assign(mats["tet"][0])
            self.tet_lam_wp.assign(mats["tet"][1])
            self.tet_beta_wp.assign(per_elem(fv, beta))
        if els["hexes"] is not None:
            fv = els["hexes"][:, 0]
            mats["hex"] = (per_elem(fv, lambda r: lame(r)[0]), per_elem(fv, lambda r: lame(r)[1]))
            self.hex_mu_wp.assign(mats["hex"][0])
            self.hex_lam_wp.assign(mats["hex"][1])
            self.hex_beta_wp.assign(per_elem(fv, beta))
        if els["tris"] is not None:
            fv = els["tris"][:, 0]
            thick = per_elem(fv, lambda r: self.cloth_thickness if r is None else float(r.get("thickness", self.cloth_thickness)))
            mats["tri"] = (per_elem(fv, lambda r: lame_ps(r)[0]), per_elem(fv, lambda r: lame_ps(r)[1]), thick)
            self.tri_mu_wp.assign(mats["tri"][0])
            self.tri_lam_wp.assign(mats["tri"][1])
            self.tri_beta_wp.assign(per_elem(fv, beta))
            self.tri_thick_wp.assign(thick)
            if self.num_hinges > 0:
                hv = self._hinges_np[:, 0]
                mats["hinge"] = per_elem(hv, lambda r: self.k_bend if r is None else float(r.get("bend_k", self.k_bend)))
                self.hinge_k_wp.assign(mats["hinge"])
                self.hinge_beta_wp.assign(per_elem(hv, beta))
        betas = [beta(r) for r in list(regions) + [None]]
        self._has_damping = any(b > 0.0 for b in betas)
        self._beta_max = max(betas)
        self._k_el_wp.assign(self._elastic_diag_np(mats))
        self._step_graphs = {}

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
        """Couple a spring-mounted rigid carrier with the OGC bodies (1-DOF wrapper of the rigid block).

        The carrier is rigid body ``pan_body_idx`` moving vertically on a linear spring relaxed at height
        ``pan_anchor_z``; its top face (``pan_top_offset_z`` above the body origin, footprint
        ``pan_half_extents_xy`` or unbounded) is the OGC contact surface. The coupled solve is the general
        monolithic local Schur complement with ``n_q = 1`` (``coupled_iters`` is kept for callers; the device
        Newton template governs the iterations). :meth:`configure_spring_mounted_carrier` is the same call
        with neutral argument names.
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

    def configure_rigid_block(
        self,
        bodies: list[RigidBlockBody],
        *,
        obstacles: list[dict[str, Any]] | None = None,
        point_contact: dict[str, Any] | None = None,
        gravity: tuple[float, float, float] | None = None,
    ) -> None:
        """Couple a rigid joint forest monolithically (see :mod:`rigid_block`).

        ``obstacles`` are body-attached OGC obstacles (dicts with ``kind``, ``body`` = index into ``bodies``,
        local ``pos`` / ``quat`` (xyzw), ``dims``, ``mu``); ``point_contact`` gives per-body rigid-static barrier
        parameters (``d_hat``, ``k``, ``r_min``, ``eps_v`` lists). The block is bound to the state on
        :meth:`bind_initial_state` (or the first step).
        """
        self._rb_bodies = list(bodies)
        self._rb_obstacles = list(obstacles or [])
        self._rb_point_contact = point_contact
        self._rb_gravity = gravity
        self._setup_done = False

    @property
    def rigid_block_dofs(self) -> int:
        """Generalized coordinates of the coupled rigid block (0 without one)."""
        if self._rb_bodies is not None:
            return int(build_rigid_block_spec(self._rb_bodies).n_q)
        return 1 if self._spring_pan_cfg is not None else 0

    @property
    def owns_body_springs(self) -> bool:
        """True when the solver integrates rigid bodies (and their spring joints) itself."""
        return self._rb_bodies is not None or self._spring_pan_cfg is not None

    def enrich_state(self, state: Any) -> None:
        del state

    def bind_initial_state(self, state: Any) -> None:
        """Host-side, once (outside graph capture): bind the rigid block and upload the obstacle table."""
        self._setup(state)

    # ------------------------------------------------------------------
    # Device setup (host, outside capture)
    # ------------------------------------------------------------------

    def _legacy_spring_pan_block(self, body_q_np: np.ndarray) -> None:
        cfg = self._spring_pan_cfg
        bi = int(cfg["pan_body_idx"])
        z0 = float(np.asarray(body_q_np, dtype=np.float64).reshape(-1, 7)[bi, 2])
        body = RigidBlockBody(
            body_index=bi, parent=-1, joint="prismatic", axis=(0.0, 0.0, 1.0), anchor=(0.0, 0.0, 0.0),
            stiffness=cfg["spring_k"], damping=cfg["spring_c"], rest_offset=cfg["pan_anchor_z"] - z0,
            mass=cfg["pan_mass"],
        )
        top = float(cfg["pan_top_offset_z"])
        he = cfg["pan_half_extents_xy"]
        if he is not None:
            obs = {"kind": OBS_BOX, "body": 0, "pos": (0.0, 0.0, 0.0), "quat": (0.0, 0.0, 0.0, 1.0),
                   "dims": (he[0], he[1], top), "mu": float(self.ogc_cfg.friction_mu)}
        else:
            obs = {"kind": OBS_HALF_SPACE, "body": 0, "pos": (0.0, 0.0, top), "quat": (0.0, 0.0, 0.0, 1.0),
                   "dims": (0.0, 0.0, 0.0), "mu": float(self.ogc_cfg.friction_mu)}
        gx, gy, gz = (float(g) for g in self.config.gravity)
        grav = (gx, gy, gz) if (gx != 0.0 or gy != 0.0 or gz != 0.0) else (0.0, 0.0, -float(cfg["gravity"]))
        self.configure_rigid_block([body], obstacles=[obs], gravity=grav)

    def _setup(self, state: Any) -> None:
        import warp as wp

        dev = wp.get_device(self.device)
        if dev.is_capturing:
            raise RuntimeError("SolverElasticOGC: bind_initial_state()/the first step must run outside graph capture")
        cu = self.config.use_conditional_graph
        self._conditional = bool((wp.is_conditional_graph_supported() if cu is None else cu) and dev.is_cuda)
        specs = [s for s in self._obstacle_specs if s.get("source") != "legacy_floor"]
        if self.ogc_cfg.enabled:
            specs.append({"kind": OBS_HALF_SPACE, "pos": (0.0, 0.0, float(self.ogc_cfg.floor_z)),
                          "quat": (0.0, 0.0, 0.0, 1.0), "dims": (0.0, 0.0, 0.0),
                          "mu": float(self.ogc_cfg.friction_mu), "k": 0.0, "body": -1, "rb": -1, "source": "legacy_floor"})
        self._obstacle_specs = specs
        if self._spring_pan_cfg is not None and self._rb_bodies is None:
            if state is None or getattr(state, "body_q", None) is None:
                raise ValueError("spring-mounted carrier coupling needs a state with body_q")
            self._legacy_spring_pan_block(state.body_q.numpy())
        self.rigid_block = None
        if self._rb_bodies is not None:
            if state is None or getattr(state, "body_q", None) is None:
                raise ValueError("rigid-block coupling needs a state with body_q / body_qd")
            spec = build_rigid_block_spec(self._rb_bodies)
            rb = RigidBlockGPU(spec, num_verts=self.num_verts, device=self.device)
            pc = self._rb_point_contact
            if pc is not None:
                rb.set_point_contact(pc["d_hat"], pc["k"], pc["r_min"], pc["eps_v"])
            bqd = state.body_qd.numpy() if getattr(state, "body_qd", None) is not None else None
            rb.bind_initial_state(state.body_q.numpy(), bqd)
            # The spec orders bodies parents-first: map obstacles through the state body index
            slot_of = {b.body_index: i for i, b in enumerate(spec.bodies)}
            self._obstacle_specs = [s for s in self._obstacle_specs if s.get("source") != "rigid_block"]
            for ob in self._rb_obstacles:
                bi = self._rb_bodies[int(ob["body"])].body_index
                self._obstacle_specs.append({
                    "kind": int(ob["kind"]), "pos": tuple(ob["pos"]), "quat": tuple(ob["quat"]),
                    "dims": tuple(ob["dims"]), "mu": float(ob.get("mu", self.ogc_cfg.friction_mu)),
                    "k": float(ob.get("k", 0.0)), "body": int(bi), "rb": int(slot_of[bi]), "source": "rigid_block",
                })
            self.rigid_block = rb
            n_b = max(1, len(state.body_q))
            self._rb_body_f = wp.zeros(n_b, dtype=wp.spatial_vector, device=self.device)
        self._obs = _Obstacles(self._obstacle_specs, self.device) if self._obstacle_specs else None
        self.n_box_obstacles = sum(1 for s in self._obstacle_specs if s["kind"] == OBS_BOX)
        m_batch = 1 + (int(self.rigid_block.n_q) if self.rigid_block is not None else 0)
        self._ensure_batch(m_batch)
        self._step_graphs = {}
        self._setup_done = True

    # ------------------------------------------------------------------
    # Graph keys, escalation and device statistics
    # ------------------------------------------------------------------

    def graph_key(self) -> tuple:
        """Host-static parameters baked into a captured step: ``(K, PCG cap, rho_inf, n_q > 0, conditional)``."""
        cap = self._pcg_bound(True) if self._conditional else int(self._pcg_cap)
        return (int(self._K), int(cap), round(float(self.config.rho_inf), 6),
                bool(self.rigid_block_dofs > 0), bool(self._conditional))

    def escalate(self) -> bool:
        """Next Newton template (or a doubled PCG cap at the largest template when PCG actually hit the cap);
        invalidates captured graphs."""
        larger = sorted(int(t) for t in self.config.newton_templates if int(t) > self._K)
        if larger:
            self._K = larger[0]
        else:
            if self._conditional and self.config.pcg_iters <= 0:
                return False
            if self._pcg_cap > 0 and int(self._stats.numpy()[STAT_PCG_MAX]) < int(self._pcg_cap):
                return False
            bound = 3 * max(1, int(np.count_nonzero(self.pinned_np == 0)))
            new_cap = min(bound, max(1, 2 * int(self._pcg_cap)))
            if new_cap == int(self._pcg_cap):
                return False
            self._pcg_cap = new_cap
        self._step_graphs = {}
        return True

    def nonlinear_stats(self) -> dict[str, Any]:
        """Cumulative device counters (one host read; call between steps, never inside capture)."""
        s = self._stats.numpy()
        cap = self._pcg_bound(True) if self._conditional else int(self._pcg_cap)
        return {
            "steps": int(s[STAT_STEPS]),
            "newton_solves": int(s[STAT_NEWTON_SOLVES]),
            "pcg_max_iters": int(s[STAT_PCG_MAX]),
            "unconverged_steps": int(s[STAT_UNCONVERGED]),
            "newton_solves_hist": [int(v) for v in s[STAT_HIST0: STAT_HIST0 + 9]],
            "newton_template": int(self._K),
            "pcg_cap": int(cap),
            "conditional_graphs": bool(self._conditional),
        }

    # ------------------------------------------------------------------
    # Elastic operator pieces (evaluated at the alpha-level state)
    # ------------------------------------------------------------------

    def _global_scale(self, a0: float, a1: float) -> float:
        return float(a0) + float(a1) * float(self.config.rayleigh_stiffness_beta)

    def _elastic_grad(self, x_eval: Any, grad: Any) -> None:
        import warp as wp

        dev = self.device
        if self.num_tets > 0:
            wp.launch(self.ek["tet_grad"], dim=self.num_tets, device=dev,
                      inputs=[x_eval, self.tets_wp, self.Dm_inv_wp, self.rest_vol_wp, self.tet_mu_wp, self.tet_lam_wp, grad])
        if self.num_hexes > 0:
            if self.config.hex_formulation == "total_lagrangian":
                wp.launch(self.hk["tl_grad"], dim=self.num_hexes, device=dev,
                          inputs=[x_eval, self.x0_wp, self.hexes_wp, self.B_gauss_tl_wp, self.w_gauss_wp, self.B_center_tl_wp,
                                  self.vol_hex_wp, self.hex_frame_wp, self.hex_mu_wp, self.hex_lam_wp, grad])
            else:
                wp.launch(self.hk["grad"], dim=self.num_hexes, device=dev,
                          inputs=[x_eval, self.x0_wp, self.hexes_wp, self.B_gauss_wp, self.w_gauss_wp, self.B_center_wp,
                                  self.vol_hex_wp, self.mu, self.lam, grad])
        if self.config.use_svk_cloth and self.num_tris > 0:
            wp.launch(self.ek["tri_svk_grad"], dim=self.num_tris, device=dev,
                      inputs=[x_eval, self.tris_wp, self.tri_dm_inv_wp, self.tri_rest_area_wp, self.tri_thick_wp,
                              self.tri_mu_wp, self.tri_lam_wp, grad])
        elif self.num_edges > 0:
            wp.launch(self.ek["stretch_grad"], dim=self.num_edges, device=dev,
                      inputs=[x_eval, self.edges_wp, self.edge_rest_wp, self.k_stretch, grad])
        if self.num_hinges > 0:
            wp.launch(self.ek["bend_grad"], dim=self.num_hinges, device=dev,
                      inputs=[x_eval, self.hinges_wp, self.hinge_w_wp, self.hinge_k_wp, grad])

    def _elastic_mas(self, x_eval: Any, a0: float, a1: float) -> None:
        import warp as wp

        dev = self.device
        s = self._global_scale(a0, a1)
        for lv in range(self.mas.num_levels):
            lvl = [self.mas.fine_to_cluster_wp[lv], self.mas.fine_to_slot_wp[lv], self.mas.block_dims[lv], self.mas.blocks_wp[lv]]
            if self.num_tets > 0:
                wp.launch(self.ek["tet_mas"], dim=self.num_tets, device=dev,
                          inputs=[x_eval, self.tets_wp, self.Dm_inv_wp, self.rest_vol_wp, self.pinned_wp, self.tet_mu_wp,
                                  self.tet_lam_wp, self.tet_beta_wp, float(a0), float(a1), *lvl])
            if self.num_hexes > 0:
                if self.config.hex_formulation == "total_lagrangian":
                    wp.launch(self.hk["tl_mas"], dim=(self.num_hexes, 8, 8), device=dev,
                              inputs=[x_eval, self.x0_wp, self.hexes_wp, self.B_gauss_tl_wp, self.w_gauss_wp,
                                      self.B_center_tl_wp, self.vol_hex_wp, self.hex_frame_wp, self.pinned_wp, self.hex_mu_wp,
                                      self.hex_lam_wp, self.hex_beta_wp, float(a0), float(a1), *lvl])
                else:
                    wp.launch(self.hk["mas"], dim=(self.num_hexes, 8, 8), device=dev,
                              inputs=[self.hexes_wp, self.B_gauss_wp, self.w_gauss_wp, self.B_center_wp, self.vol_hex_wp,
                                      self.pinned_wp, self.mu * s, self.lam * s, *lvl])
            if self.config.use_svk_cloth and self.num_tris > 0:
                wp.launch(self.ek["tri_svk_mas"], dim=self.num_tris, device=dev,
                          inputs=[x_eval, self.tris_wp, self.tri_dm_inv_wp, self.tri_rest_area_wp, self.pinned_wp,
                                  self.tri_thick_wp, self.tri_mu_wp, self.tri_lam_wp, self.tri_beta_wp, float(a0), float(a1), *lvl])
            elif self.num_edges > 0:
                wp.launch(self.ek["stretch_mas"], dim=self.num_edges, device=dev,
                          inputs=[x_eval, self.edges_wp, self.edge_rest_wp, self.pinned_wp, self.k_stretch * s, *lvl])
            if self.num_hinges > 0:
                wp.launch(self.ek["bend_mas"], dim=self.num_hinges, device=dev,
                          inputs=[self.hinges_wp, self.hinge_w_wp, self.pinned_wp, self.hinge_k_wp, self.hinge_beta_wp,
                                  float(a0), float(a1), *lvl])

    def _elastic_matvec(self, x_eval: Any, v_in: Any, v_out: Any, a0: float, a1: float) -> None:
        """Accumulate ``(a0 + a1 beta_e) K_e(x_eval) v_in`` into ``v_out`` (per element)."""
        import warp as wp

        dev = self.device
        s = self._global_scale(a0, a1)
        if self.num_tets > 0:
            wp.launch(self.ek["tet_matvec"], dim=self.num_tets, device=dev,
                      inputs=[x_eval, v_in, self.tets_wp, self.Dm_inv_wp, self.rest_vol_wp, self.tet_beta_wp,
                              self._tet_eig_U, self._tet_eig_V, self._tet_eig_twist, self._tet_eig_flip,
                              self._tet_eig_scale, float(a0), float(a1), v_out])
        if self.num_hexes > 0:
            if self.config.hex_formulation == "total_lagrangian":
                wp.launch(self.hk["tl_matvec"], dim=self.num_hexes, device=dev,
                          inputs=[x_eval, self.x0_wp, v_in, self.hexes_wp, self.B_gauss_tl_wp, self.w_gauss_wp,
                                  self.B_center_tl_wp, self.vol_hex_wp, self.hex_frame_wp, self.hex_mu_wp, self.hex_lam_wp,
                                  self.hex_beta_wp, float(a0), float(a1), v_out])
            elif s != 0.0:
                wp.launch(self.hk["matvec"], dim=self.num_hexes, device=dev,
                          inputs=[v_in, self.hexes_wp, self.B_gauss_wp, self.w_gauss_wp, self.B_center_wp, self.vol_hex_wp,
                                  self.mu * s, self.lam * s, v_out])
        if self.config.use_svk_cloth and self.num_tris > 0:
            wp.launch(self.ek["tri_svk_matvec"], dim=self.num_tris, device=dev,
                      inputs=[x_eval, v_in, self.tris_wp, self.tri_dm_inv_wp, self.tri_rest_area_wp, self.tri_thick_wp,
                              self.tri_mu_wp, self.tri_lam_wp, self.tri_beta_wp, float(a0), float(a1), v_out])
        elif self.num_edges > 0 and s != 0.0:
            wp.launch(self.ek["stretch_matvec"], dim=self.num_edges, device=dev,
                      inputs=[x_eval, v_in, self.edges_wp, self.edge_rest_wp, self.k_stretch * s, v_out])
        if self.num_hinges > 0:
            wp.launch(self.ek["bend_matvec"], dim=self.num_hinges, device=dev,
                      inputs=[v_in, self.hinges_wp, self.hinge_w_wp, self.hinge_k_wp, self.hinge_beta_wp, float(a0),
                              float(a1), v_out])

    # ------------------------------------------------------------------
    # Assembly, operator and preconditioner (device only)
    # ------------------------------------------------------------------

    def _barrier_entry(self) -> float:
        """Design barrier compression ``s = sqrt(tol)`` at which one contact vertex carries its design force
        (:func:`ogc_physics.barrier_stiffness`): updates from outside the barrier layer enter it at most this deep.
        ``1`` (no entry bound) without a tolerance."""
        tol = float(self.config.newton_tol)
        return float(np.sqrt(tol)) if 0.0 < tol < 1.0 else 1.0

    def _contact_scalars(self) -> tuple[float, float, float]:
        oc = self.ogc_cfg
        return float(oc.safety_gamma), float(oc.two_sided_gamma), float(oc.min_clearance)

    def _has_contact(self) -> bool:
        return bool(self._obs is not None or (self.ogc_cfg.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None))

    def _assemble_state(self, h: float, co: dict) -> None:
        """Evaluate residual gradient, contact tangent blocks, safety radii and rigid-block terms at ``(x, q)``."""
        import warp as wp

        ek, ok, dev, nv = self.ek, self.ok, self.device, self.num_verts
        af, c_v, c_m = co["alpha_f"], co["c_v"], co["c_m"]
        wp.launch(ek["alpha_state"], dim=nv, device=dev,
                  inputs=[self.x_wp, self.x_prev_wp, self.vel_wp, self.acc_wp, self.pinned_wp, float(af), float(c_v),
                          float(co["q_v"]), float(co["q_a"]), self._x_alpha, self._v_alpha])
        self._grad.zero_()
        if self.num_tets > 0:
            # PSD tangent eigensystem at x_alpha: every tet mat-vec of this iteration (damping, PCG, coarse) uses it
            wp.launch(ek["tet_snh_eigen"], dim=self.num_tets, device=dev,
                      inputs=[self._x_alpha, self.tets_wp, self.Dm_inv_wp, self.tet_mu_wp, self.tet_lam_wp, self._tet_eig_U,
                              self._tet_eig_V, self._tet_eig_twist, self._tet_eig_flip, self._tet_eig_scale])
        # 1. Elastic forces at the alpha level
        self._elastic_grad(self._x_alpha, self._grad)
        # 2. Momentum-conserving stiffness-proportional Rayleigh damping beta_e K_e v_a
        if self._has_damping and c_v > 0.0:
            self._damp_grad.zero_()
            self._elastic_matvec(self._x_alpha, self._v_alpha, self._damp_grad, 0.0, 1.0)
            wp.launch(ek["axpy"], dim=nv, inputs=[self._grad, self._damp_grad, 1.0], device=dev)
        # 3. Inertia + external forces (resets contact blocks, safety radii and inversion fractions)
        wp.launch(ok["init_inertia"], dim=nv, device=dev,
                  inputs=[self.x_wp, self.x_tilde_wp, self.mass_wp, self.pinned_wp, self.f_ext_wp, float(c_m),
                          float(self._free_bubble()), self._grad, self._nodal_diag, self._contact_diag,
                          self._safety_r, self._alpha_v])
        # 4. Rigid block: generalized mass, joints, gravity / body_f (before the atomic contact terms)
        rb = self.rigid_block
        if rb is not None:
            gravity = self._rb_gravity if self._rb_gravity is not None else tuple(float(g) for g in self.config.gravity)
            rb.assemble(self._rb_body_f, gravity, co)
        # 5. Boundary vertices vs the obstacle table (+ rigid-block coupling columns)
        obs = self._obs
        if obs is not None and self.num_boundary > 0:
            g1, g2, _rm = self._contact_scalars()
            rb_args = rb.jacobian_args() if rb is not None else self._no_rb_args()
            rb_out = [rb.g_wp, rb.A_wp, rb.C_wp, rb.Jc_wp] if rb is not None else self._no_rb_out()
            wp.launch(ok["add_obstacle_contacts"], dim=self.num_boundary, device=dev,
                      inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, self.boundary_wp, self._v_offset_wp, self._v_mu_wp,
                              self._v_dhat_wp, self._v_k_wp, self._v_rmin_wp, self._v_epsv_wp, obs.count, obs.kind, obs.dims,
                              obs.mu, obs.k, obs.rb, obs.X, obs.v, obs.w, obs.c, float(g1), float(g2), float(h), *rb_args,
                              self._grad, self._nodal_diag, self._contact_diag, self._safety_r, *rb_out])
        if rb is not None:
            rb.static_contacts(obs, h)
        # 6. Unified 4-node VF + EE cloth self-contact on offset surfaces (gradient & nodal diag)
        if self.ogc_cfg.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None:
            self._self_contact_assemble(h, False)

    def _assemble_bsr(self, h: float, co: dict) -> None:
        """Assemble the static 3x3 BSR system matrix ``A_ss`` for the current state (zero float atomics)."""
        import warp as wp

        del h
        dev = self.device
        a0 = float(co["s_f"])
        a1 = float(co["s_f"] * co["c_v"])
        c_m = float(co["c_m"])
        s = self._global_scale(a0, a1)
        if self._bsr_has_fam["tri"]:
            wp.launch(
                self.ek["tri_svk_elem_hess"],
                dim=self.num_tris,
                device=dev,
                inputs=[self._x_alpha, self.tris_wp, self.tri_dm_inv_wp, self.tri_rest_area_wp,
                        self.tri_thick_wp, self.tri_mu_wp, self.tri_lam_wp, self.tri_beta_wp, a0, a1, self._tri_H_wp],
            )
        if self._bsr_has_fam["tet"]:
            wp.launch(
                self.ek["tet_elem_hess"],
                dim=self.num_tets,
                device=dev,
                inputs=[self.Dm_inv_wp, self.rest_vol_wp, self.tet_beta_wp, self._tet_eig_U, self._tet_eig_V,
                        self._tet_eig_twist, self._tet_eig_flip, self._tet_eig_scale, a0, a1, self._tet_H_wp],
            )
        if self._bsr_has_fam["hex"]:
            if self.config.hex_formulation == "total_lagrangian":
                wp.launch(
                    self.hk["tl_gauss_state"],
                    dim=(self.num_hexes, 9),
                    device=dev,
                    inputs=[self._x_alpha, self.x0_wp, self.hexes_wp, self.B_gauss_tl_wp, self.B_center_tl_wp,
                            self.hex_frame_wp, self.hex_mu_wp, self.hex_lam_wp, self._hex_F_gp_wp, self._hex_Sp_gp_wp],
                )
                wp.launch(
                    self.hk["tl_elem_hess"],
                    dim=(self.num_hexes, 8, 8),
                    device=dev,
                    inputs=[self.B_gauss_tl_wp, self.w_gauss_wp, self.B_center_tl_wp, self.vol_hex_wp,
                            self.hex_mu_wp, self.hex_lam_wp, self.hex_beta_wp, self._hex_F_gp_wp, self._hex_Sp_gp_wp,
                            a0, a1, self._hex_H_wp],
                )
            else:
                wp.launch(
                    self.hk["sri_elem_hess"],
                    dim=(self.num_hexes, 8, 8),
                    device=dev,
                    inputs=[self.B_gauss_wp, self.w_gauss_wp, self.B_center_wp, self.vol_hex_wp,
                            float(self.mu * s), float(self.lam * s), self._hex_H_wp],
                )
        if self._bsr_has_fam["edge"]:
            wp.launch(
                self.ek["stretch_elem_hess"],
                dim=self.num_edges,
                device=dev,
                inputs=[self._x_alpha, self.edges_wp, self.edge_rest_wp, float(self.k_stretch * s), self._edge_H_wp],
            )
        hw = self.hinge_w_wp if self.num_hinges > 0 else self._dummy_hinge_w
        hk = self.hinge_k_wp if self.num_hinges > 0 else self._dummy_hinge_f
        hb = self.hinge_beta_wp if self.num_hinges > 0 else self._dummy_hinge_f
        wp.launch(
            self.ek["bsr_assemble"],
            dim=self._bsr_nnz,
            device=dev,
            inputs=[
                self._bsr_row_wp, self._bsr_col_wp, self.pinned_wp, self.mass_wp, c_m, self._contact_diag,
                self._bsr_has_fam["tri"], self._bsr_fam_ptr["tri"], self._bsr_fam_eab["tri"], self._tri_H_wp,
                self._bsr_has_fam["tet"], self._bsr_fam_ptr["tet"], self._bsr_fam_eab["tet"], self._tet_H_wp,
                self._bsr_has_fam["hex"], self._bsr_fam_ptr["hex"], self._bsr_fam_eab["hex"], self._hex_H_wp,
                self._bsr_has_fam["edge"], self._bsr_fam_ptr["edge"], self._bsr_fam_eab["edge"], self._edge_H_wp,
                self._bsr_has_fam["hinge"], self._bsr_fam_ptr["hinge"], self._bsr_fam_eab["hinge"], hw, hk, hb, a0, a1,
                self._bsr_blocks_wp,
            ],
        )

    def _matvec_batch(self, V_in: Any, V_out: Any, col_active: Any, m: int, *, include_self_contact: bool = True) -> None:
        """Zero-atomic batched ``V_out[col] = A_ss V_in[col]`` for ``m`` columns (incl. dynamic self-contact on all active cols)."""
        import warp as wp

        m_i = int(m)
        wp.launch(
            self.ek["bsr_matvec_batch"],
            dim=(m_i, self.num_verts),
            device=self.device,
            inputs=[self._bsr_row_ptr_wp, self._bsr_col_wp, self._bsr_blocks_wp, self.pinned_wp, V_in, col_active, V_out],
        )
        oc = self.ogc_cfg
        if include_self_contact and oc.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None:
            inv_h = 1.0 / float(self._h)
            for col in range(m_i):
                wp.launch(
                    self.ek["copy_2d_col_to_1d"],
                    dim=self.num_verts,
                    device=self.device,
                    inputs=[V_in, col, col_active, self._p],
                )
                self._Ap.zero_()
                wp.launch(
                    self.ok["stencil4_matvec"],
                    dim=self._sc_max_pairs,
                    device=self.device,
                    inputs=[self.x_wp, self.x_prev_wp, self._p, self.pinned_wp, self._sc_count, self._sc_max_pairs,
                            self._sc_ids, self._sc_w, float(oc.self_contact_d_hat), float(oc.self_contact_offset),
                            float(oc.self_contact_stiffness), float(oc.friction_mu), float(oc.friction_eps_v),
                            inv_h, self._Ap],
                )
                wp.launch(
                    self.ek["add_1d_to_2d_col"],
                    dim=self.num_verts,
                    device=self.device,
                    inputs=[self._Ap, col, col_active, V_out],
                )

    def _apply_precond_batch(self, R_batch: Any, Z_batch: Any, col_active: Any, m: int) -> None:
        import warp as wp

        self.mas.apply_batch(self.pinned_wp, R_batch, Z_batch, col_active, int(m))
        if self._coarse_gpu is not None:
            self._coarse_gpu.apply_add_batch(R_batch, Z_batch, col_active, int(m))
        wp.launch(
            self.ek["precond_sanitize_batch"],
            dim=(int(m), self.num_verts),
            device=self.device,
            inputs=[R_batch, self._nodal_diag, self.pinned_wp, col_active, Z_batch],
        )

    def _factor_precond(self, h: float, co: dict) -> None:
        """Assemble BSR, factorize MAS blocks (gathered from BSR) and the GPU 6-DOF RBM/SA-AMG coarse space."""
        import warp as wp

        dev, nv = self.device, self.num_verts
        self._assemble_bsr(h, co)
        has_sc = bool(self.ogc_cfg.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None)
        sys_diag = None
        if has_sc:
            s_f, c_v = co["s_f"], co["c_v"]
            self.mas.zero_blocks()
            self._elastic_mas(self._x_alpha, s_f, s_f * c_v)
            self._self_contact_mas()
            if self._coarse_gpu is not None and float(self.config.sa_amg_omega) > 0.0 and self.mas.num_levels >= 1:
                wp.launch(self._coarse_gpu.kernels["extract_diag"], dim=nv, device=dev,
                          inputs=[self.mas.fine_to_cluster_wp[0], self.mas.fine_to_slot_wp[0], self.mas.block_dims[0],
                                  self.mas.blocks_wp[0], self._nodal_diag, self.pinned_wp, self._coarse_gpu._sys_diag_buf])
                sys_diag = self._coarse_gpu._sys_diag_buf
            self.mas.add_nodal_diagonals_and_factorize(self.pinned_wp, self._nodal_diag, reg_eps=self.config.mas_reg_eps)
        else:
            self.mas.assemble_from_bsr(self._bsr_blocks_wp)
            if self._coarse_gpu is not None and float(self.config.sa_amg_omega) > 0.0:
                wp.launch(self.ek["bsr_extract_diag"], dim=nv, device=dev,
                          inputs=[self._bsr_diag_idx_wp, self._bsr_blocks_wp, self.pinned_wp, self._coarse_gpu._sys_diag_buf])
                sys_diag = self._coarse_gpu._sys_diag_buf
            self.mas.factorize(reg_eps=self.config.mas_reg_eps)
        if self._coarse_gpu is not None:
            self._coarse_gpu.assemble_and_factorize_batch(
                lambda vin, vout, act, mc: self._matvec_batch(vin, vout, act, mc, include_self_contact=False),
                smooth_omega=float(self.config.sa_amg_omega),
                sys_diag=sys_diag,
                pinned=self.pinned_wp,
            )

    def _assemble(self, h: float, co: dict, refactor: bool) -> None:
        """Gradient, contact blocks, rigid-block terms and (when ``refactor``) the MAS / coarse factorization."""
        self._assemble_state(h, co)
        if refactor:
            self._factor_precond(h, co)

    def _no_rb_args(self) -> list:
        import warp as wp

        if getattr(self, "_rb_dummy", None) is None:
            dev = self.device
            self._rb_dummy = {
                "i": wp.zeros(1, dtype=wp.int32, device=dev),
                "v": wp.zeros(1, dtype=wp.vec3, device=dev),
                "f": wp.zeros(1, dtype=float, device=dev),
            }
        d = self._rb_dummy
        return [0, d["i"], d["v"], d["v"], d["i"]]

    def _no_rb_out(self) -> list:
        d = self._rb_dummy
        return [d["f"], d["f"], d["v"], d["v"]]

    def _self_broadphase_radius(self) -> float:
        oc = self.ogc_cfg
        return float(oc.self_contact_offset) + float(oc.self_contact_broadphase) * float(oc.self_contact_d_hat)

    def _free_bubble(self) -> float:
        """Safety radius of a vertex with no self-contact candidate: with self contact, nothing lies within the
        broadphase radius of it, so (two-sided) it may move ``gamma_two (r_broad - offset)`` per update without
        crossing another sheet; without self contact the update is unbounded (obstacles bound it directionally)."""
        oc = self.ogc_cfg
        if oc.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None:
            return float(oc.two_sided_gamma) * (self._self_broadphase_radius() - float(oc.self_contact_offset))
        return float(np.finfo(np.float32).max)

    def _self_contact_build(self) -> None:
        """Active VF / EE stencils on offset surfaces and the isotropic two-sided safety radii they imply."""
        import warp as wp

        ok, dev, oc = self.ok, self.device, self.ogc_cfg
        self._sc_count.zero_()
        d_hat = float(oc.self_contact_d_hat)
        off = float(oc.self_contact_offset)
        r_broad = self._self_broadphase_radius()
        gam = float(oc.two_sided_gamma)
        r_min = float(oc.min_clearance)
        wp.launch(ok["build_vf_self"], dim=(self.num_verts, self.num_tris), device=dev,
                  inputs=[self.x_wp, self.tris_wp, r_broad, d_hat, off, gam, r_min, self._sc_max_pairs, self._sc_count,
                          self._sc_ids, self._sc_w, self._safety_r])
        if self.num_edges > 0 and self.edges_wp is not None:
            wp.launch(ok["build_ee_self"], dim=(self.num_edges, self.num_edges), device=dev,
                      inputs=[self.x_wp, self.edges_wp, r_broad, d_hat, off, gam, r_min, self._sc_max_pairs, self._sc_count,
                              self._sc_ids, self._sc_w, self._safety_r])

    def _self_contact_assemble(self, h: float, refactor: bool) -> None:
        import warp as wp

        ok, dev, oc = self.ok, self.device, self.ogc_cfg
        self._self_contact_build()
        d_hat = float(oc.self_contact_d_hat)
        off = float(oc.self_contact_offset)
        inv_h = 1.0 / float(h)
        wp.launch(ok["stencil4_grad"], dim=self._sc_max_pairs, device=dev,
                  inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, self._sc_count, self._sc_max_pairs, self._sc_ids,
                          self._sc_w, d_hat, off, float(oc.self_contact_stiffness), float(oc.friction_mu),
                          float(oc.friction_eps_v), inv_h, self._grad, self._nodal_diag])
        if refactor:
            self._self_contact_mas()

    def _self_contact_mas(self) -> None:
        import warp as wp

        ok, dev, oc = self.ok, self.device, self.ogc_cfg
        d_hat = float(oc.self_contact_d_hat)
        off = float(oc.self_contact_offset)
        for lv in range(self.mas.num_levels):
            wp.launch(ok["stencil4_mas"], dim=self._sc_max_pairs, device=dev,
                      inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, self._sc_count, self._sc_max_pairs,
                              self._sc_ids, self._sc_w, d_hat, off, float(oc.self_contact_stiffness),
                              self.mas.fine_to_cluster_wp[lv], self.mas.fine_to_slot_wp[lv], self.mas.block_dims[lv],
                              self.mas.blocks_wp[lv]])

    def _apply_precond(self, r_wp: Any, z_wp: Any) -> None:
        import warp as wp

        self.mas.apply(self.pinned_wp, r_wp, z_wp)
        if self._coarse_gpu is not None:
            self._coarse_gpu.apply_add(r_wp, z_wp)
        wp.launch(self.ek["precond_sanitize"], dim=self.num_verts, device=self.device,
                  inputs=[r_wp, self._nodal_diag, self.pinned_wp, z_wp])

    def _matvec(self, v_in: Any, v_out: Any, c_m: float) -> None:
        """Soft tangent product ``(c_m M + s_f (1 + beta c_v) K(x_a) + H_contact) v`` (pinned rows zeroed)."""
        import warp as wp

        del c_m
        co = self._co
        v_out.zero_()
        self._elastic_matvec(self._x_alpha, v_in, v_out, co["s_f"], co["s_f"] * co["c_v"])
        oc = self.ogc_cfg
        if oc.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None:
            wp.launch(self.ok["stencil4_matvec"], dim=self._sc_max_pairs, device=self.device,
                      inputs=[self.x_wp, self.x_prev_wp, v_in, self.pinned_wp, self._sc_count, self._sc_max_pairs,
                              self._sc_ids, self._sc_w, float(oc.self_contact_d_hat), float(oc.self_contact_offset),
                              float(oc.self_contact_stiffness), float(oc.friction_mu), float(oc.friction_eps_v),
                              1.0 / float(self._h), v_out])
        wp.launch(self.ok["matvec_inertia_contact"], dim=self.num_verts, device=self.device,
                  inputs=[v_in, self.mass_wp, self.pinned_wp, float(co["c_m"]), self._contact_diag, v_out])

    def _dot_into(self, a: Any, b: Any, out: Any) -> None:
        import warp as wp

        out.zero_()
        wp.launch(self.ek["dot"], dim=self.num_verts, inputs=[a, b, out], device=self.device)

    # ------------------------------------------------------------------
    # Device control flow: conditional graph nodes, masked unrolling or eager host evaluation
    # ------------------------------------------------------------------

    def _cond_if(self, flag: Any, fn: Any, graphed: bool) -> None:
        import warp as wp

        if graphed:
            if self._conditional:
                wp.capture_if(flag, on_true=fn)
            else:
                fn()  # masked: every state update below checks the flag on the device
        elif int(flag.numpy()[0]) != 0:
            fn()

    def _cond_while(self, flag: Any, body: Any, cap: int, graphed: bool) -> None:
        import warp as wp

        if graphed:
            if self._conditional:
                wp.capture_while(flag, while_body=body)
            else:
                for _ in range(int(cap)):
                    body()
        else:
            for _ in range(int(cap)):
                if int(flag.numpy()[0]) == 0:
                    break
                body()

    def _pcg_bound(self, graphed: bool) -> int:
        """Eager and conditional-graph steps run to convergence within the exact-arithmetic CG bound
        (3 DOFs per unpinned vertex) unless a fixed cap is configured; unrolled masked graphs use the
        measured / escalated cap."""
        if self.config.pcg_iters > 0:
            return int(self._pcg_cap)
        if graphed and (not self._conditional) and self._pcg_cap > 0:
            return int(self._pcg_cap)
        return int(3 * max(1, int(np.count_nonzero(self.pinned_np == 0))))

    def _pcg_batch(self, B_batch: Any, X_batch: Any, m: int, graphed: bool, *, has_rb: bool) -> None:
        """Batched zero-atomic PCG solving ``A_ss X[col] = B[col]`` simultaneously for ``m`` RHS columns."""
        import warp as wp

        ek, dev, nv = self.ek, self.device, self.num_verts
        m_i = int(m)
        cap = self._pcg_bound(graphed)
        wp.launch(ek["pcg_setup_batch"], dim=(m_i, nv), device=dev, inputs=[B_batch, self.pinned_wp, X_batch, self._R_b])
        wp.launch(ek["pcg_mark_all_active"], dim=1, device=dev,
                  inputs=[m_i, self._nl_active, 1 if has_rb else 0, self._c_norm2_b, self._col_active_b])
        self._apply_precond_batch(self._R_b, self._Z_b, self._col_active_b, m_i)
        wp.launch(ek["pcg_copy_z_to_p_batch"], dim=(m_i, nv), device=dev,
                  inputs=[self._Z_b, self._col_active_b, self._P_b])
        wp.launch_tiled(ek["batch_tile_dot"], dim=[m_i], block_dim=LS_TILE_BLOCK_DIM, device=dev,
                        inputs=[self._R_b, self._Z_b, self._col_active_b, nv, self._rz_old_b])
        wp.launch(ek["pcg_init_batch"], dim=1, device=dev,
                  inputs=[m_i, self._nl_active, self._rz_old_b, cap, self._rz0_b, self._pcg_it,
                          self._col_active_b, self._pcg_active])

        def body() -> None:
            self._matvec_batch(self._P_b, self._AP_b, self._col_active_b, m_i)
            wp.launch_tiled(ek["batch_tile_dot"], dim=[m_i], block_dim=LS_TILE_BLOCK_DIM, device=dev,
                            inputs=[self._P_b, self._AP_b, self._col_active_b, nv, self._pAp_b])
            wp.launch(ek["pcg_alpha_batch"], dim=(m_i, nv), device=dev,
                      inputs=[X_batch, self._R_b, self._P_b, self._AP_b, self._rz_old_b, self._pAp_b,
                              self._pcg_it, self._col_active_b])
            self._apply_precond_batch(self._R_b, self._Z_b, self._col_active_b, m_i)
            wp.launch_tiled(ek["batch_tile_dot"], dim=[m_i], block_dim=LS_TILE_BLOCK_DIM, device=dev,
                            inputs=[self._R_b, self._Z_b, self._col_active_b, nv, self._rz_new_b])
            wp.launch(ek["pcg_beta_batch"], dim=(m_i, nv), device=dev,
                      inputs=[self._P_b, self._Z_b, self._rz_old_b, self._rz_new_b, self._col_active_b])
            wp.launch(ek["pcg_advance_batch"], dim=1, device=dev,
                      inputs=[m_i, self._rz_old_b, self._rz_new_b, self._rz0_b, self._pAp_b, self._nl_state,
                              cap, self._pcg_it, self._col_active_b, self._pcg_active, self._stats])

        self._cond_while(self._pcg_active, body, cap, graphed)

    def _pcg(self, b: Any, x: Any, graphed: bool) -> None:
        """Masked PCG for ``A x = b`` stopping at ``r.z <= eta^2 r0.z0`` (device forcing ``eta``) or the cap."""
        import warp as wp

        ek, dev, nv = self.ek, self.device, self.num_verts
        cap = self._pcg_bound(graphed)
        x.zero_()
        wp.copy(self._r, b)
        self._apply_precond(self._r, self._z)
        wp.copy(self._p, self._z)
        self._dot_into(self._r, self._z, self._rz_old_buf)
        wp.launch(ek["pcg_init"], dim=1, device=dev,
                  inputs=[self._nl_active, self._rz_old_buf, cap, self._rz0_buf, self._pcg_it, self._pcg_active])

        def body() -> None:
            self._matvec(self._p, self._Ap, 0.0)
            self._dot_into(self._p, self._Ap, self._pAp_buf)
            wp.launch(ek["pcg_alpha"], dim=nv, device=dev,
                      inputs=[x, self._r, self._p, self._Ap, self._rz_old_buf, self._pAp_buf, self._pcg_it,
                              self._pcg_active])
            self._apply_precond(self._r, self._z)
            self._dot_into(self._r, self._z, self._rz_new_buf)
            wp.launch(ek["pcg_beta"], dim=nv, device=dev,
                      inputs=[self._p, self._z, self._rz_old_buf, self._rz_new_buf, self._pcg_active])
            wp.launch(ek["pcg_advance"], dim=1, device=dev,
                      inputs=[self._rz_old_buf, self._rz_new_buf, self._rz0_buf, self._pAp_buf, self._nl_state, cap,
                              self._pcg_it, self._pcg_active, self._stats])

        self._cond_while(self._pcg_active, body, cap, graphed)

    def _check_convergence(self) -> None:
        import warp as wp

        self._nl_acc.zero_()
        wp.launch(self.ek["nl_reduce"], dim=self.num_verts, device=self.device,
                  inputs=[self._grad, self.f_ext_wp, self.x_wp, self._nodal_diag, self._k_el_wp, float(self._stiff_scale()),
                          self.mass_wp, self.pinned_wp, float(np.finfo(np.float32).eps), self._nl_acc])
        if self.rigid_block is not None:
            self.rigid_block.norm(self._nl_acc)
        wp.launch(self.ek["nl_finalize"], dim=1, device=self.device,
                  inputs=[self._nl_active, self._nl_loop, self._nl_acc, float(self.config.newton_tol),
                          float(self._eta_floor()), int(self._K), self._nl_state, self._stats])

    def _stiff_scale(self) -> float:
        co = self._co
        return float(co.get("s_f", 1.0)) * (1.0 + float(co.get("c_v", 0.0)) * float(self._beta_max))

    def _eta_floor(self) -> float:
        tol = float(self.config.newton_tol)
        return float(np.sqrt(tol)) if tol > 0.0 else float(self.config.pcg_rel_tol)

    def _ls_eval_phi(self) -> None:
        """Compute coupled directional derivative ``phi' = g_s . du + g_q . dq_ls`` into ``self._ls_dot[0]``."""
        import warp as wp

        wp.launch_tiled(self.ek["ls_tile_dot"], dim=[1], block_dim=LS_TILE_BLOCK_DIM, device=self.device,
                        inputs=[self._grad, self._ls_du, self.num_verts, self._ls_dot])
        rb = self.rigid_block
        if rb is not None and rb.n_q > 0:
            rb.ls_add_dot(self._ls_dot)

    def _solve_and_update(self, h: float, graphed: bool) -> None:
        """Newton step: soft PCG (or rigid-block Schur elimination), OGC step limits, state reassembly, and
        coupled directional-derivative line search when contact overshoot occurs."""
        import warp as wp

        ek, dev, nv = self.ek, self.device, self.num_verts
        rb = self.rigid_block
        if rb is None or rb.n_q == 0:
            wp.launch(ek["single_pack_rhs"], dim=nv, device=dev, inputs=[self._grad, self._B_b])
            self._pcg_batch(self._B_b, self._X_b, 1, graphed, has_rb=False)
            wp.launch(ek["single_unpack_dx"], dim=nv, device=dev, inputs=[self._X_b, self._dx])
        else:
            # Batched monolithic Schur elimination: solve column 0 (A_ss dx0 = -g_s) and active coupling
            # columns 1..n_q (A_ss U_j = A_ss J_j + C_j, W_j = J_j - U_j) simultaneously in one PCG loop.
            nq = int(rb.n_q)
            m = 1 + nq
            wp.launch_tiled(ek["rb_c_norm2_tile"], dim=[nq], block_dim=LS_TILE_BLOCK_DIM, device=dev,
                            inputs=[rb.C_wp, nq, nv, self._c_norm2_b, self._col_active_b])
            wp.launch(ek["rb_pack_jc"], dim=(nq, nv), device=dev,
                      inputs=[rb.Jc_wp, nv, self._c_norm2_b, self._X_b])
            self._matvec_batch(self._X_b, self._B_b, self._col_active_b, m, include_self_contact=True)
            wp.launch(ek["rb_build_rhs_batch"], dim=(m, nv), device=dev,
                      inputs=[self._grad, rb.C_wp, nq, self._c_norm2_b, self._B_b])
            self._pcg_batch(self._B_b, self._X_b, m, graphed, has_rb=True)
            wp.launch(ek["rb_unpack_schur"], dim=(m, nv), device=dev,
                      inputs=[self._X_b, rb.Jc_wp, nv, self._c_norm2_b, self._dx0, rb.W_wp])
            rb.schur_solve(self._dx0, self._dx, float(np.finfo(np.float32).eps))
            # The block's own static contacts limit its step first (independent of the soft side) and the coupled soft
            # motion is rebuilt with the limited step; the (vertex, block) pairs are bounded in _limit_and_update
            g1, _g2, _rm = self._contact_scalars()
            rb.static_step_limit(self._obs, g1)
            rb.scale_step_and_combine(self._dx0, self._dx)

        use_ls = self._has_contact()
        if use_ls:
            wp.copy(self._ls_x0, self.x_wp)
            if rb is not None and rb.n_q > 0:
                rb.ls_save()
        self._limit_and_update(h)
        if use_ls:
            wp.launch(ek["ls_diff"], dim=nv, device=dev,
                      inputs=[self.x_wp, self._ls_x0, self.pinned_wp, self._nl_active, self._ls_du])
            if rb is not None and rb.n_q > 0:
                rb.ls_diff(self._nl_active)
            # phi'(0) evaluated against the pre-update gradient still in self._grad / rb.g_wp
            self._ls_eval_phi()
            wp.launch(ek["ls_save_phi0"], dim=1, device=dev, inputs=[self._ls_dot, self._ls_state])

        # Reassemble gradient/contact state at the updated (x, q); reused directly by convergence check & next iter
        self._assemble_state(h, self._co)
        if not use_ls:
            return

        self._ls_eval_phi()
        wp.launch(ek["ls_init"], dim=1, device=dev,
                  inputs=[self._nl_active, self._ls_dot, self._ls_state, self._ls_it, self._ls_active, self._ls_restore])

        def ls_body() -> None:
            wp.launch(ek["ls_set_trial"], dim=nv, device=dev,
                      inputs=[self._ls_x0, self._ls_du, self.pinned_wp, self._ls_active, self._ls_state, self.x_wp])
            if rb is not None and rb.n_q > 0:
                rb.ls_set_trial(self._ls_active, self._ls_state)
                rb.fk(self._obs, 1.0 / float(h))
            self._assemble_state(h, self._co)
            self._ls_eval_phi()
            wp.launch(ek["ls_advance"], dim=1, device=dev,
                      inputs=[self._ls_active, self._ls_dot, LS_MAX_ITERS, self._ls_state, self._ls_it,
                              self._ls_restore])

        self._cond_while(self._ls_active, ls_body, LS_MAX_ITERS, graphed)

        def ls_restore_best() -> None:
            wp.launch(ek["ls_set_trial"], dim=nv, device=dev,
                      inputs=[self._ls_x0, self._ls_du, self.pinned_wp, self._ls_restore, self._ls_state, self.x_wp])
            if rb is not None and rb.n_q > 0:
                rb.ls_set_trial(self._ls_restore, self._ls_state)
                rb.fk(self._obs, 1.0 / float(h))
            self._assemble_state(h, self._co)

        self._cond_if(self._ls_restore, ls_restore_best, graphed)

    def _rigid_step_fraction(self) -> None:
        rb, obs = self.rigid_block, self._obs
        g1, _g2, _rm = self._contact_scalars()
        rb.static_step_limit(obs, g1)
        rb.soft_pair_coupled_fraction(self.x_wp, self._dx, self.pinned_wp, self.boundary_wp, self.num_boundary,
                                      self._safety_r, self._alpha_v, self._v_offset_wp, self._v_rmin_wp,
                                      self._v_dhat_wp, obs, g1, 1.0)

    def _limit_and_update(self, h: float, relative_self_contact: bool = False) -> None:
        """Bound and apply the coupled step (all limits in the pre-update frame): convex-obstacle approach of
        each boundary vertex (one-sided for static / kinematic), inversion guard, then one common relative-pair
        coupled fraction for rigid-block obstacles and rigid-static contacts; then the rigid update and the
        clamped soft update (isotropic OGC bubbles for self contact)."""
        import warp as wp

        ok, dev, nv = self.ok, self.device, self.num_verts
        rb = self.rigid_block
        obs = self._obs
        g1, g2, _rm = self._contact_scalars()
        if obs is not None and self.num_boundary > 0:
            wp.launch(ok["obstacle_step_limit"], dim=self.num_boundary, device=dev,
                      inputs=[self.x_wp, self._dx, self.pinned_wp, self.boundary_wp, self._v_offset_wp, self._v_rmin_wp,
                              self._v_dhat_wp, obs.count, obs.kind, obs.dims, obs.rb, obs.X, float(g1), float(g2),
                              float(self._barrier_entry()), self._alpha_v])
        s_det = float(self.config.inversion_guard)
        if s_det > 0.0 and (self.num_tets > 0 or self.num_hexes > 0):
            self._inversion_guard(s_det)
        if relative_self_contact:
            self._self_contact_relative_fraction()
        if rb is not None and rb.n_q > 0:
            self._rigid_step_fraction()
            rb.update(self._nl_active)
            rb.fk(obs, 1.0 / float(h))
        wp.launch(ok["clamped_update"], dim=nv, device=dev,
                  inputs=[self.x_wp, self._dx, self.pinned_wp, self._safety_r, self._alpha_v, self._nl_active,
                          self._hotspot_buf])

    def _inversion_guard(self, s_det: float) -> None:
        """Inversion guard on the actual per-vertex step ``alpha_i dx_i`` (bubble clamp folded in): a per-element
        pass scales each element's vertices, then a global pass returns the largest common fraction that keeps
        every element above ``s_det det F`` (the per-vertex minima of the first pass can scale an element's
        vertices unequally; the common fraction is exact). It is 1 unless the first pass left an element unsafe."""
        import warp as wp

        ek, dev, nv = self.ek, self.device, self.num_verts
        wp.launch(ek["fold_clamp"], dim=nv, inputs=[self._dx, self._safety_r, self.pinned_wp, self._alpha_v], device=dev)
        for mode in (0, 1):
            self._guard_beta.fill_(1.0)
            self._guard_g.fill_(1.0)
            if self.num_tets > 0:
                wp.launch(ek["tet_guard"], dim=self.num_tets, device=dev,
                          inputs=[self.x_wp, self._dx, self._alpha_v, self.tets_wp, self.Dm_inv_wp, s_det, mode,
                                  self._guard_beta, self._guard_g])
            if self.num_hexes > 0:
                wp.launch(self.hk["inversion_guard"], dim=self.num_hexes, device=dev,
                          inputs=[self.x_wp, self.x0_wp, self._dx, self._alpha_v, self.hexes_wp, self.B_center_wp, s_det,
                                  mode, self._guard_beta, self._guard_g])
            wp.launch(ek["scale_fraction"], dim=nv, inputs=[self._alpha_v, self._guard_beta, self._guard_g], device=dev)

    def _predictor_step(self, h: float) -> None:
        """Move the iterate toward the inertial target ``x_hat`` (and ``q_hat``) within the same step bounds as a
        Newton update: the Newton loop then starts from a feasible, near-inertial state.

        With self contact the inertial step is bounded by the relative motion of the sheet pairs (one common
        fraction, see :meth:`_self_contact_relative_fraction`) instead of per-vertex bubbles: layers moving
        together (a stack sliding down an incline) keep their inertial motion, which isotropic bubbles of the
        layer gap would otherwise cap at a few gap widths per step."""
        import warp as wp

        relative = bool(self.ogc_cfg.self_contact_enabled and self.num_tris > 0 and self._sc_count is not None)
        wp.launch(self.ek["predictor_step"], dim=self.num_verts, device=self.device,
                  inputs=[self.x_wp, self.x_tilde_wp, self.pinned_wp, float(np.finfo(np.float32).max), self._dx,
                          self._alpha_v, self._safety_r])
        rb = self.rigid_block
        if rb is not None and rb.n_q > 0:
            rb.predictor(self._co)
        self._limit_and_update(h, relative_self_contact=relative)

    def _self_contact_relative_fraction(self) -> None:
        """Scale all vertex steps by one fraction keeping every sheet pair separated: pairs inside the broadphase
        radius lose at most ``s`` times their relative step (both sides included, one-sided gamma), pairs outside
        it are ``r_broad - offset`` apart and approach by at most twice the largest deviation from the mean step."""
        import warp as wp

        ok, ek, dev, nv, oc = self.ok, self.ek, self.device, self.num_verts, self.ogc_cfg
        r_broad = self._self_broadphase_radius()
        off = float(oc.self_contact_offset)
        g1 = float(oc.safety_gamma)
        r_min = float(oc.min_clearance)
        self._guard_beta.fill_(1.0)
        self._guard_g.fill_(1.0)
        wp.launch(ok["vf_relative_fraction"], dim=(nv, self.num_tris), device=dev,
                  inputs=[self.x_wp, self._dx, self._alpha_v, self.tris_wp, r_broad, off, g1, r_min, self._guard_g])
        if self.num_edges > 0 and self.edges_wp is not None:
            wp.launch(ok["ee_relative_fraction"], dim=(self.num_edges, self.num_edges), device=dev,
                      inputs=[self.x_wp, self._dx, self._alpha_v, self.edges_wp, r_broad, off, g1, r_min, self._guard_g])
        self._step_acc.zero_()
        wp.launch(ok["step_sum"], dim=nv, inputs=[self._dx, self._alpha_v, self._step_acc], device=dev)
        wp.launch(ok["far_pair_fraction"], dim=nv, device=dev,
                  inputs=[self._dx, self._alpha_v, self._step_acc, 1.0 / float(nv), r_broad - off, g1, self._guard_g])
        wp.launch(ek["scale_fraction"], dim=nv, inputs=[self._alpha_v, self._guard_beta, self._guard_g], device=dev)

    def _newton_iteration(self, h: float, graphed: bool, refactor: bool) -> None:
        if refactor:
            self._factor_precond(h, self._co)
        else:
            self._assemble_bsr(h, self._co)
        self._solve_and_update(h, graphed)
        self._check_convergence()

    def _final_check(self, h: float) -> None:
        """Record an unconverged step when ``_nl_active`` is still set after all ``K`` iterations."""
        import warp as wp

        del h
        wp.launch(self.ek["nl_unconverged"], dim=1, inputs=[self._nl_active, self._stats], device=self.device)

    def _integrator(self) -> str:
        if self.config.quasi_static:
            return "quasi_static"
        return str(self.config.integrator).lower()

    def _record_step(self, h: float, graphed: bool) -> None:
        """One implicit step, device only: predictor, K masked/conditional Newton iterations, update."""
        import warp as wp

        ek, dev, nv = self.ek, self.device, self.num_verts
        co = integrator_coefficients(self._integrator(), h, float(self.config.rho_inf))
        self._co = co
        self._h = float(h)
        self._hotspot_buf.zero_()
        wp.launch(ek["predictor"], dim=nv, device=dev,
                  inputs=[self.x_wp, self.vel_wp, self.acc_wp, float(co["p_v"]), float(co["p_a"]), self.x_prev_wp,
                          self.x_tilde_wp])
        rb = self.rigid_block
        if rb is not None:
            rb.begin_step()
            rb.fk(self._obs, 1.0 / float(h))
        wp.launch(ek["nl_reset"], dim=1, device=dev,
                  inputs=[self._nl_active, self._nl_loop, self._nl_state, float(self._eta_floor()), self._stats])
        if self._integrator() != "quasi_static":
            self._predictor_step(h)
        frozen = str(self.config.precond_policy) == "frozen"
        frozen_ready = frozen and self._frozen_dt == float(h)
        self._assemble_state(h, self._co)
        if frozen and not frozen_ready:
            self._factor_precond(h, self._co)
        self._check_convergence()
        refactor = not frozen
        self._cond_while(self._nl_loop, lambda rf=refactor: self._newton_iteration(h, graphed, rf), int(self._K), graphed)
        self._final_check(h)
        if frozen:
            self._frozen_dt = float(h)
        if self._integrator() != "quasi_static":
            wp.launch(ek["end_update"], dim=nv, device=dev,
                      inputs=[self.x_wp, self.x_prev_wp, self.pinned_wp, float(co["c_v"]), float(co["q_v"]),
                              float(co["q_a"]), float(co["c_a"]), float(co["r_v"]), float(co["r_a"]), self.vel_wp,
                              self.acc_wp])
        if rb is not None:
            rb.end_step(co)
        wp.launch(ek["nl_step_stats"], dim=1, inputs=[self._stats], device=dev)

    def _run_step(self, h: float) -> None:
        """Inline when the caller is capturing, else replay (or capture) the solver's own step graph."""
        import warp as wp

        dev = wp.get_device(self.device)
        if dev.is_cuda and dev.is_capturing:
            self._record_step(h, graphed=True)
            return
        if (self._measured or self._conditional) and self.config.use_cuda_graph and dev.is_cuda:
            key = (self.graph_key(), round(float(h), 12), self._frozen_dt == float(h))
            graph = self._step_graphs.get(key)
            if graph is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._record_step(h, graphed=True)
                graph = capture.graph
                self._step_graphs[key] = graph
            wp.capture_launch(graph)
            return
        # Eager (first / ungraphed) steps: host-evaluated control flow; measures the PCG length. A step without
        # any linear solve (state already in equilibrium, nothing loaded yet) carries no information about it:
        # stepping stays eager until a step has solved.
        self._record_step(h, graphed=False)
        if self.config.pcg_iters <= 0:
            used = int(self._stats.numpy()[STAT_PCG_MAX])
            if used > 0:
                self._pcg_cap = max(int(self._pcg_cap), pow2_ceil(used))
                self._measured = True

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def step_arrays(self, dt: float, f_ext_np: np.ndarray | None = None) -> dict[str, float]:
        """Advance internal positions/velocities by ``dt`` (no rigid bodies; no host synchronization)."""
        if f_ext_np is not None:
            self.f_ext_wp.assign(np.asarray(f_ext_np, dtype=np.float32))
        if not self._setup_done:
            self._setup(None)
        self._run_step(float(dt))
        return {
            "total_pcg_iters": float(self._K * self._pcg_bound(True)),
            "final_grad_norm": 0.0,
            "hotspot_ratio": 0.0,
        }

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
        if not self._setup_done:
            self._setup(state_in)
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

        has_bodies = getattr(state_in, "body_q", None) is not None and len(state_in.body_q) > 0
        obs = self._obs
        if obs is not None and obs.needs_sync and has_bodies and getattr(state_in, "body_qd", None) is not None:
            wp.launch(self.ok["sync_obstacles"], dim=obs.count, device=self.device,
                      inputs=[state_in.body_q, state_in.body_qd, obs.body, obs.rb, obs.local, float(dt), obs.X, obs.v,
                              obs.w, obs.c])

        # Copy rigid body states forward before the rigid-block write-back
        if has_bodies and getattr(state_out, "body_q", None) is not None:
            wp.copy(state_out.body_q, state_in.body_q)
        if (
            getattr(state_in, "body_qd", None) is not None
            and getattr(state_out, "body_qd", None) is not None
            and len(state_in.body_qd) > 0
        ):
            wp.copy(state_out.body_qd, state_in.body_qd)

        rb = self.rigid_block
        if rb is not None:
            body_f = getattr(state_in, "body_f", None)
            if body_f is not None and len(body_f) == len(self._rb_body_f):
                wp.copy(self._rb_body_f, body_f)
            else:
                self._rb_body_f.zero_()

        self._run_step(float(dt))

        if rb is not None and getattr(state_out, "body_q", None) is not None:
            rb.write_back(state_out.body_q, state_out.body_qd)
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
