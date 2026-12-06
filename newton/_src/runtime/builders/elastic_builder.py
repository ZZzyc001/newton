# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""ElasticAssembler: ``SolverElasticOGC`` (incl. Tier C spring-support coupling) and standalone ``SolverVBD``.

Recipes (``rayleigh_stiffness_beta``, ``structured_hex_indices``, ``vbd_recipe``, ``ogc_contact_recipe``,
``ogc_iteration_recipe``) are pure Python. ``instantiate_*`` import Warp / Newton lazily.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from . import legacy_calibration as LC
from . import routing

__all__ = [
    "instantiate_elastic_ogc",
    "instantiate_vbd",
    "ogc_contact_recipe",
    "ogc_iteration_recipe",
    "rayleigh_stiffness_beta",
    "structured_hex_indices",
    "vbd_recipe",
]


def structured_hex_indices(nx: int, ny: int, nz: int, offset: int = 0) -> List[List[int]]:
    """Q1 hexahedral connectivity matching the structured hex-tet box vertex layout."""

    def _vid(ix: int, iy: int, iz: int) -> int:
        return offset + ix * (ny + 1) * (nz + 1) + iy * (nz + 1) + iz

    hexes: List[List[int]] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                hexes.append(
                    [
                        _vid(ix, iy, iz),
                        _vid(ix + 1, iy, iz),
                        _vid(ix + 1, iy + 1, iz),
                        _vid(ix, iy + 1, iz),
                        _vid(ix, iy, iz + 1),
                        _vid(ix + 1, iy, iz + 1),
                        _vid(ix + 1, iy + 1, iz + 1),
                        _vid(ix, iy + 1, iz + 1),
                    ]
                )
    return hexes


def _size3(sz: Any) -> List[float]:
    return [float(sz), float(sz), float(sz)] if isinstance(sz, (int, float)) else [float(sz[0]), float(sz[1]), float(sz[2])]


def _size2(sz: Any) -> List[float]:
    return [float(sz), float(sz)] if isinstance(sz, (int, float)) else [float(sz[0]), float(sz[1])]


def rayleigh_stiffness_beta(md: Any, total_mass_kg: float) -> float:
    """Rayleigh stiffness damping ``beta_k = 2 zeta / omega_char`` from the first deformable's fundamental mode."""
    if not md.deformables:
        return 0.0
    df = md.deformables[0]
    zeta = max(0.0, float(df.damping_ratio))
    if zeta <= 0.0:
        return 0.0
    E = max(float(df.youngs_modulus_pa), LC.RAYLEIGH_MATERIAL_FLOOR)
    nu = float(df.poissons_ratio)
    rho = max(float(df.density_kg_m3), LC.RAYLEIGH_MATERIAL_FLOOR)
    p = df.params or {}

    if df.geometry == "box":
        lx, ly, lz = _size3(p.get("size_m", [LC.DEFAULT_DEFORMABLE_BOX_SIZE_M] * 3))
        dims = sorted([max(lx, LC.RAYLEIGH_LENGTH_FLOOR_M), max(ly, LC.RAYLEIGH_LENGTH_FLOOR_M), max(lz, LC.RAYLEIGH_LENGTH_FLOOR_M)])
        h_min, l_max = dims[0], dims[2]
        if l_max / h_min >= LC.RAYLEIGH_SLENDER_ASPECT:
            # Slender cantilever fundamental bending mode
            omega_char = ((LC.CANTILEVER_FIRST_MODE_EIGENVALUE / l_max) ** 2) * math.sqrt(
                (E * h_min * h_min) / (LC.BEAM_SECTION_INERTIA_DIVISOR * rho)
            )
        else:
            # Bulk fundamental shear wave mode
            G = E / (2.0 * (1.0 + nu))
            omega_char = (math.pi / (2.0 * l_max)) * math.sqrt(G / rho)
    elif df.geometry == "sphere":
        r = max(float(p.get("radius_m", LC.DEFAULT_DEFORMABLE_RADIUS_M)), LC.RAYLEIGH_LENGTH_FLOOR_M)
        G = E / (2.0 * (1.0 + nu))
        omega_char = (math.pi / (2.0 * r)) * math.sqrt(G / rho)
    else:
        # Membrane: effective density includes lumped end masses
        lx, ly = _size2(p.get("size_m", [LC.DEFAULT_CLOTH_SIZE_M] * 2))
        t = max(float(df.thickness_m), LC.RAYLEIGH_THICKNESS_FLOOR_M)
        area = max(lx * ly, LC.RAYLEIGH_AREA_FLOOR_M2)
        n_sheets = max(1, len(md.deformables))
        vol_cloth = area * t * float(n_sheets)
        rho_eff = max(rho, float(total_mass_kg) / max(vol_cloth, LC.RAYLEIGH_VOLUME_FLOOR_M3)) if total_mass_kg > 0.0 else rho
        l_max = max(lx, ly, LC.RAYLEIGH_LENGTH_FLOOR_M)
        omega_char = (math.pi / (2.0 * l_max)) * math.sqrt(E / rho_eff)

    return float(min(LC.RAYLEIGH_BETA_MAX, (2.0 * zeta) / max(omega_char, LC.RAYLEIGH_OMEGA_FLOOR)))


def vbd_recipe(md: Any, pref: Any) -> Dict[str, Any]:
    """``SolverVBD`` iteration and particle self-contact configuration."""
    max_iters = max(1, int(pref.max_iters))
    want_self_contact = any(bool(df.self_collision) for df in md.deformables)
    cloth_t_list = [float(df.thickness_m) for df in md.deformables if df.is_cloth_family]
    min_cloth_t = min(cloth_t_list) if cloth_t_list else LC.VBD_DEFAULT_CLOTH_THICKNESS_M
    sc_gap = max(LC.VBD_SELF_CONTACT_GAP_MIN_M, min(LC.VBD_SELF_CONTACT_GAP_MAX_M, min_cloth_t))
    sc_margin = max(LC.VBD_SELF_CONTACT_MARGIN_MIN_M, min(LC.VBD_SELF_CONTACT_MARGIN_MAX_M, LC.VBD_SELF_CONTACT_MARGIN_FACTOR * sc_gap))
    return {
        "iterations": max_iters,
        "particle_enable_self_contact": want_self_contact,
        "particle_self_contact_margin": sc_margin,
        "particle_self_contact_gap": sc_gap,
        "soft_contact_damping_bidirectional": False,
    }


def instantiate_vbd(engine: Any) -> Any:
    """Standalone ``SolverVBD`` + ``CollisionPipeline`` (rigid + volumetric/cloth scenes)."""
    import newton  # noqa: PLC0415

    m = engine.model
    vc = vbd_recipe(engine.metadata, engine.preference)
    vbd_kw: Dict[str, Any] = {
        "iterations": vc["iterations"],
        "soft_contact_damping_bidirectional": bool(vc["soft_contact_damping_bidirectional"]),
    }
    if bool(vc["particle_enable_self_contact"]):
        vbd_kw["particle_enable_self_contact"] = True
        vbd_kw["particle_self_contact_margin"] = float(vc["particle_self_contact_margin"])
        vbd_kw["particle_self_contact_gap"] = float(vc["particle_self_contact_gap"])
    try:
        solver = newton.solvers.SolverVBD(m, **vbd_kw)
    except TypeError:
        vbd_kw.pop("particle_self_contact_gap", None)
        vbd_kw.pop("particle_self_contact_margin", None)
        try:
            solver = newton.solvers.SolverVBD(m, **vbd_kw)
        except TypeError:
            vbd_kw.pop("particle_enable_self_contact", None)
            vbd_kw.pop("soft_contact_damping_bidirectional", None)
            solver = newton.solvers.SolverVBD(m, **vbd_kw)
    pipe = newton.CollisionPipeline(m)
    return solver, pipe


def ogc_contact_recipe(md: Any, *, coupled_rigid: bool) -> Dict[str, Any]:
    """OGC barrier / friction parameters from material constants and static obstacles."""
    deforms = list(md.deformables)
    df0 = deforms[0]
    E_val = float(df0.youngs_modulus_pa)
    thick_val = max(float(df0.thickness_m), LC.OGC_THICKNESS_FLOOR_M)
    is_cloth = all(df.geometry == "sheet" for df in deforms)
    planes = [p for p in md.primitives if p.is_static and p.kind == "plane"]
    box_obs = [p for p in md.primitives if p.is_static and p.kind == "box"]
    want_self_contact = bool(is_cloth and (any(bool(df.self_collision) for df in deforms) or len(deforms) > 1))
    has_floor = bool(planes) or bool(coupled_rigid)
    floor_z = float(planes[0].pos[2]) if planes else 0.0
    avg_mu = sum(float(df.mu) for df in deforms) / float(len(deforms)) if deforms else LC.OGC_DEFAULT_MU

    if is_cloth:
        d_hat_floor = float(max(LC.OGC_CLOTH_FLOOR_DHAT_MIN_M, LC.OGC_CLOTH_FLOOR_DHAT_THICKNESS * thick_val))
        k_floor = float(max(LC.OGC_CLOTH_FLOOR_K_MIN, LC.OGC_CLOTH_FLOOR_K_FACTOR * E_val * thick_val * d_hat_floor))
        d_hat_box = float(max(LC.OGC_CLOTH_BOX_DHAT_MIN_M, LC.OGC_CLOTH_BOX_DHAT_THICKNESS * thick_val))
        k_box = float(max(LC.OGC_CLOTH_BOX_K_MIN, LC.OGC_CLOTH_BOX_K_FACTOR * E_val * thick_val * d_hat_box))
        d_hat_self = float(max(LC.OGC_CLOTH_SELF_DHAT_MIN_M, LC.OGC_CLOTH_SELF_DHAT_THICKNESS * thick_val))
        k_self = float(max(LC.OGC_CLOTH_SELF_K_MIN, LC.OGC_CLOTH_SELF_K_FACTOR * E_val * thick_val * d_hat_self))
        fric_mu = avg_mu if (has_floor or box_obs or want_self_contact) else 0.0
    else:
        d_hat_floor = LC.OGC_SOLID_FLOOR_DHAT_M
        k_floor = LC.OGC_SOLID_FLOOR_K
        d_hat_box = LC.OGC_SOLID_BOX_DHAT_M
        k_box = LC.OGC_SOLID_BOX_K
        d_hat_self = LC.OGC_SOLID_SELF_DHAT_M
        k_self = LC.OGC_SOLID_SELF_K
        fric_mu = avg_mu if (box_obs or (has_floor and not coupled_rigid)) else 0.0

    return {
        "is_cloth": is_cloth,
        "planes": planes,
        "box_obs": box_obs,
        "want_self_contact": want_self_contact,
        "has_floor": has_floor,
        "floor_z": floor_z,
        "d_hat_floor": d_hat_floor,
        "k_floor": k_floor,
        "d_hat_box": d_hat_box,
        "k_box": k_box,
        "d_hat_self": d_hat_self,
        "k_self": k_self,
        "fric_mu": fric_mu,
        "safety_gamma": LC.OGC_SAFETY_GAMMA_SELF_CONTACT if want_self_contact else LC.OGC_SAFETY_GAMMA,
    }


def ogc_iteration_recipe(*, contact_free: bool, use_hex8: bool, n_verts: int) -> Dict[str, int]:
    """Newton / PCG iteration counts for the OGC implicit step."""
    n_pcg_contact = LC.OGC_PCG_ITERS_SMALL if n_verts <= LC.OGC_SMALL_MESH_VERTS else LC.OGC_PCG_ITERS_LARGE
    if contact_free and use_hex8:
        return {"newton_iters": LC.OGC_NEWTON_ITERS_CONTACT_FREE_HEX8, "pcg_iters": LC.OGC_PCG_ITERS_LARGE}
    if contact_free:
        return {"newton_iters": LC.OGC_NEWTON_ITERS_CONTACT_FREE, "pcg_iters": n_pcg_contact}
    return {"newton_iters": LC.OGC_NEWTON_ITERS_CONTACT, "pcg_iters": n_pcg_contact}


def instantiate_elastic_ogc(engine: Any, *, coupled_rigid: bool) -> Any:
    """``SolverElasticOGC`` over all deformable particles (+ Tier C spring-support coupling when requested)."""
    import numpy as np  # noqa: PLC0415

    from newton._src.solvers.elastic_ogc import (  # noqa: PLC0415
        ElasticOGCConfig,
        OGCContactConfig,
        SolverElasticOGC,
    )

    m = engine.model
    md = engine.metadata
    extra = engine.extra
    verts0 = m.particle_q.numpy().astype(np.float32)
    mass_model = m.particle_mass.numpy().astype(np.float32)
    pinned_np = (mass_model <= 0.0).astype(np.int32)

    deforms = list(md.deformables)
    df0 = deforms[0]
    E_val = float(df0.youngs_modulus_pa)
    nu_val = float(df0.poissons_ratio)
    rho_val = float(df0.density_kg_m3)
    thick_val = max(float(df0.thickness_m), LC.OGC_THICKNESS_FLOOR_M)
    is_cloth = all(df.geometry == "sheet" for df in deforms)
    el_elem = str(engine.plan.discretization.elastic_element)

    tets_all: Optional[Any] = None
    hexes_all: Optional[Any] = None
    tris_all: Optional[Any] = None
    use_hex8 = (not is_cloth) and el_elem == "sri_hex8" and all(df.geometry == "box" for df in deforms)
    if is_cloth:
        tri_parts: List[Any] = []
        for df in deforms:
            if df.tris is not None and len(df.tris) > 0:
                tri_parts.append(np.asarray(df.tris, dtype=np.int32) + int(df.particle_range[0]))
        if tri_parts:
            tris_all = np.vstack(tri_parts)
    elif use_hex8:
        hex_parts: List[Any] = []
        for df in deforms:
            gr = (df.params or {}).get("grid_res", [LC.DEFAULT_FEM_BOX_GRID_RES] * 3)
            if isinstance(gr, int):
                nx = ny = nz = max(1, gr)
            else:
                nx, ny, nz = max(1, int(gr[0])), max(1, int(gr[1])), max(1, int(gr[2]))
            hex_parts.append(np.asarray(structured_hex_indices(nx, ny, nz, int(df.particle_range[0])), dtype=np.int32))
        if hex_parts:
            hexes_all = np.vstack(hex_parts)
    else:
        tet_parts: List[Any] = []
        for df in deforms:
            if df.tets is not None and len(df.tets) > 0:
                tet_parts.append(np.asarray(df.tets, dtype=np.int32) + int(df.particle_range[0]))
        if tet_parts:
            tets_all = np.vstack(tet_parts)

    # Exact model lumped masses for cloth / end masses; parity-free hex lumping for SRI-Hex8 otherwise.
    has_end_masses = any(bool((df.params or {}).get("has_end_masses")) for df in deforms)
    pass_mass = mass_model if (is_cloth or has_end_masses or not use_hex8) else None
    if pass_mass is not None:
        tot_mass_kg = float(np.sum(np.maximum(pass_mass, 0.0)))
    else:
        tot_mass_kg = float(np.sum(np.maximum(mass_model, 0.0)))
    beta_k = rayleigh_stiffness_beta(md, tot_mass_kg)

    cc = ogc_contact_recipe(md, coupled_rigid=coupled_rigid)
    ogc_cfg = OGCContactConfig(
        enabled=cc["has_floor"],
        floor_z=cc["floor_z"],
        d_hat=cc["d_hat_floor"],
        stiffness=cc["k_floor"],
        safety_gamma=cc["safety_gamma"],
        min_clearance=LC.OGC_MIN_CLEARANCE_M,
        friction_mu=cc["fric_mu"],
        friction_eps_v=LC.OGC_FRICTION_EPS_V_M_S,
        box_d_hat=cc["d_hat_box"],
        box_stiffness=cc["k_box"],
        self_contact_enabled=cc["want_self_contact"],
        self_contact_d_hat=cc["d_hat_self"],
        self_contact_stiffness=cc["k_self"],
    )

    box_obs = cc["box_obs"]
    want_self_contact = cc["want_self_contact"]
    contact_free = (not coupled_rigid) and (not cc["has_floor"]) and (not box_obs) and (not want_self_contact)
    integrator = "newmark" if contact_free else "bdf1"
    use_graph = True
    sa_omega = float(engine.plan.preconditioner.elastic_sa_omega) if not want_self_contact else 0.0
    gx, gy, gz = [float(g) for g in md.gravity]
    k_bend_phys = float(E_val * (thick_val ** 3) / max(LC.OGC_BEND_DENOM_FLOOR, LC.BEAM_SECTION_INERTIA_DIVISOR * (1.0 - nu_val * nu_val)))
    its = ogc_iteration_recipe(contact_free=contact_free, use_hex8=use_hex8, n_verts=int(len(verts0)))

    e_cfg = ElasticOGCConfig(
        newton_iters=its["newton_iters"],
        pcg_iters=its["pcg_iters"],
        pcg_rel_tol=LC.OGC_PCG_REL_TOL,
        use_rbm_coarse=True,
        use_morton_clustering=True,
        sa_amg_omega=sa_omega,
        max_precond_reuse=LC.OGC_MAX_PRECOND_REUSE_CONTACT_FREE if contact_free else 0,
        use_cuda_graph=use_graph,
        integrator=integrator,
        rayleigh_stiffness_beta=beta_k,
        use_svk_cloth=is_cloth,
        gravity=(gx, gy, gz),
        ogc=ogc_cfg,
    )

    solver = SolverElasticOGC(
        verts0,
        tets=tets_all,
        hexes=hexes_all,
        tris=tris_all,
        pinned=pinned_np,
        mass=pass_mass,
        density=rho_val,
        youngs_modulus=E_val,
        poissons_ratio=nu_val,
        cloth_thickness=thick_val,
        cloth_bend_stiffness=k_bend_phys,
        config=e_cfg,
        device=m.device,
    )

    if box_obs:
        b_pos = np.array([p.pos[:3] for p in box_obs], dtype=np.float32)
        b_quat = np.array(
            [[p.quat_wxyz[1], p.quat_wxyz[2], p.quat_wxyz[3], p.quat_wxyz[0]] for p in box_obs],
            dtype=np.float32,
        )
        b_he = np.array([[0.5 * v for v in p.char_extents()] for p in box_obs], dtype=np.float32)
        b_idx = np.array([int(p.body_index) for p in box_obs], dtype=np.int32)
        solver.set_box_obstacles(b_pos, b_quat, b_he, box_body_idx_np=b_idx)

    if coupled_rigid:
        match = routing.detect_tier_c_spring_support(md)
        if match is None:
            raise ValueError("Tier C spring-support coupling requested for a scene without a spring-supported carrier")
        p_i, jnt_sp, _df_soft = match
        rb_pan = md.primitives[p_i]
        ex_p, ey_p, ez_p = rb_pan.char_extents()
        rest_pos = jnt_sp.rest_pos if jnt_sp.rest_pos is not None else tuple(jnt_sp.anchor)
        solver.configure_spring_pan(
            pan_body_idx=int(rb_pan.body_index),
            pan_mass=rb_pan.resolved_mass_kg(),
            pan_anchor_z=float(rest_pos[2]),
            pan_top_offset_z=0.5 * ez_p,
            spring_k=float(jnt_sp.stiffness),
            spring_c=float(jnt_sp.damping),
            pan_center_xy=(float(rb_pan.pos[0]), float(rb_pan.pos[1])),
            pan_half_extents_xy=(0.5 * ex_p, 0.5 * ey_p),
            gravity=abs(gz) if gz != 0.0 else LC.STANDARD_GRAVITY_M_S2,
            coupled_iters=LC.TIER_C_COUPLED_ITERS,
        )
        extra["coupled_active_tier"] = "tier_c_local_schur"

    extra["elastic_ogc_element"] = "svk_cloth" if is_cloth else ("sri_hex8" if use_hex8 else "p1_tet")
    extra["elastic_ogc_integrator"] = integrator
    extra["elastic_ogc_rayleigh_beta"] = round(beta_k, 6)
    extra["elastic_ogc_self_contact"] = bool(want_self_contact)
    extra["elastic_ogc_box_obstacles"] = int(len(box_obs))
    return solver, None
