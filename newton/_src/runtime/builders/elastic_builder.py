# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""ElasticAssembler: ``SolverElasticOGC`` (incl. its monolithic rigid block) and standalone ``SolverVBD``.

Every OGC numerical parameter is derived from the scene physics, the substep and
``UserPreference.conservation_tol`` (see ``solvers/elastic_ogc/ogc_physics.py``): modal Rayleigh damping per
deformable, load-induced rotation and the Newton template, barrier widths / stiffnesses / trust-region
fractions, friction mollifier, contact time and the generalized-alpha ``rho_inf``. Recipes are pure Python;
``instantiate_*`` import Warp / Newton lazily.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import legacy_calibration as LC
from . import routing

__all__ = [
    "bind_initial_state",
    "deformable_extents",
    "deformable_first_mode",
    "deformable_load_rotation",
    "instantiate_elastic_ogc",
    "instantiate_vbd",
    "mesh_edge_diameter",
    "moving_obstacle_specs",
    "newton_template_recipe",
    "ogc_contact_recipe",
    "ogc_poll",
    "rayleigh_stiffness_beta",
    "rigid_block_recipe",
    "scene_rotation_estimate",
    "structured_hex_indices",
    "vbd_recipe",
]


def _physics():
    """Pure-NumPy OGC physics module (solver side; importable without Warp)."""
    from ...solvers.elastic_ogc import ogc_physics  # noqa: PLC0415

    return ogc_physics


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


# ---------------------------------------------------------------------------
# Geometry, modes, rotations (metadata first; the mesh refines when available)
# ---------------------------------------------------------------------------


def deformable_extents(df: Any, verts: Any = None) -> Optional[Tuple[float, float, float]]:
    """Principal extents (descending) of a deformable from its mesh, else from authored dimensions."""
    if verts is not None and len(verts) >= 4:
        import numpy as np  # noqa: PLC0415

        pts = np.asarray(verts, dtype=np.float64)
        c = pts - pts.mean(axis=0)
        _u, _s, vt = np.linalg.svd(c, full_matrices=False)
        proj = c @ vt.T
        ext = sorted((float(np.ptp(proj[:, k])) for k in range(proj.shape[1])), reverse=True)
        while len(ext) < 3:
            ext.append(0.0)
        if df.is_cloth_family:
            ext[2] = float(df.thickness_m)
        return (ext[0], ext[1], ext[2])
    p = df.params or {}
    if df.geometry == "box" and p.get("size_m") is not None:
        sz = p["size_m"]
        dims = [float(sz)] * 3 if isinstance(sz, (int, float)) else [float(v) for v in sz[:3]]
        return tuple(sorted(dims, reverse=True))
    if df.geometry == "sphere" and p.get("radius_m") is not None:
        d = 2.0 * float(p["radius_m"])
        return (d, d, d)
    if df.is_cloth_family and p.get("size_m") is not None:
        sz = p["size_m"]
        lx, ly = (float(sz), float(sz)) if isinstance(sz, (int, float)) else (float(sz[0]), float(sz[1]))
        return (max(lx, ly), min(lx, ly), float(df.thickness_m))
    return None


def _is_clamped(df: Any) -> bool:
    p = df.params or {}
    return bool(p.get("has_pinned_vertices")) or (df.pinned is not None and len(df.pinned) > 0)


def deformable_first_mode(df: Any, ext: Optional[Sequence[float]], areal_mass: Optional[float] = None,
                          g_mag: float = 0.0) -> float:
    """Lowest admissible angular frequency (bending / shear / membrane), 0 when the geometry is unknown.

    ``g_mag`` (self-weight) decides whether a sheet's bending mode is admissible (see ``lowest_mode_sheet``).
    """
    if ext is None:
        return 0.0
    op = _physics()
    E, nu, rho = float(df.youngs_modulus_pa), float(df.poissons_ratio), float(df.density_kg_m3)
    if df.is_cloth_family:
        return op.lowest_mode_sheet((ext[0], ext[1]), float(df.thickness_m), E, nu, rho, clamped=_is_clamped(df),
                                    areal_mass=areal_mass, g_mag=g_mag)
    if df.geometry == "sphere":
        return op.lowest_mode_sphere(0.5 * ext[0], E, nu, rho)
    return op.lowest_mode_box(ext, E, nu, rho, clamped=_is_clamped(df))


def rayleigh_stiffness_beta(md: Any, total_mass_kg: float) -> float:
    """Rayleigh stiffness damping ``beta_k = 2 zeta / omega_1`` of the first deformable (authored geometry).

    ``total_mass_kg`` (all deformable particles) lumps extra mass (e.g. end masses) into the sheet areal mass.
    """
    if not md.deformables:
        return 0.0
    df = md.deformables[0]
    ext = deformable_extents(df)
    areal = None
    if df.is_cloth_family and ext is not None and total_mass_kg > 0.0:
        area = ext[0] * ext[1] * float(max(1, len(md.deformables)))
        areal = max(float(df.density_kg_m3) * float(df.thickness_m), float(total_mass_kg) / area) if area > 0.0 else None
    return _physics().rayleigh_beta(float(df.damping_ratio),
                                    deformable_first_mode(df, ext, areal, float(md.gravity_magnitude)))


def _impact_speed(md: Any, df: Any, ext: Optional[Sequence[float]]) -> float:
    """Largest normal approach speed: free fall onto static planes, authored rigid-body speeds."""
    g = [float(v) for v in md.gravity]
    half = 0.5 * float(ext[0]) if ext is not None else 0.0
    v_best = 0.0
    for p in md.primitives:
        if p.is_static and p.kind == "plane":
            n = _plane_normal(p)
            gn = sum(g[k] * n[k] for k in range(3))
            if gn >= 0.0:
                continue
            height = sum((float(df.pos[k]) - float(p.pos[k])) * n[k] for k in range(3)) - half
            if height > 0.0:
                v_best = max(v_best, math.sqrt(2.0 * (-gn) * height))
        elif not p.is_static:
            v_best = max(v_best, math.sqrt(sum(float(v) * float(v) for v in p.vel[:3])))
    return v_best


def deformable_load_rotation(md: Any, df: Any, ext: Optional[Sequence[float]]) -> float:
    """Load-induced rotation ``theta_L`` (rad) of one deformable from the loads the scene declares.

    Authored load magnitudes are not part of the neutral metadata: a declared applied load (or unknown
    geometry) is treated as an order-one finite rotation.
    """
    op = _physics()
    p = df.params or {}
    if p.get("has_applied_load") or ext is None:
        return 1.0
    E, nu, rho = float(df.youngs_modulus_pa), float(df.poissons_ratio), float(df.density_kg_m3)
    g = float(md.gravity_magnitude)
    L, W, H = (float(v) for v in ext)
    theta = 0.0
    if df.is_cloth_family:
        t = float(df.thickness_m)
        theta = op.load_rotation_membrane(rho * t * g, L, E, t)
    elif _is_clamped(df):
        EI = E * W * H ** 3 / op.RECT_SECTION_INERTIA_DIVISOR
        theta = op.load_rotation_clamped_free(0.0, rho * g * W * H, L, EI)
    else:
        theta = rho * g * L / E if E > 0.0 else 0.0
    if not df.is_cloth_family:
        lam_mu = op.lame_parameters(E, nu)
        c_p = math.sqrt((lam_mu[1] + 2.0 * lam_mu[0]) / rho) if rho > 0.0 else 0.0
        theta = max(theta, op.load_rotation_impact(_impact_speed(md, df, ext), c_p))
    return float(theta)


def scene_rotation_estimate(md: Any, pref: Any, verts_by_df: Optional[Sequence[Any]] = None) -> Tuple[float, float]:
    """``(theta_L, Delta)``: largest load rotation and per-step rotation increment over the deformables."""
    op = _physics()
    h = float(pref.substep_dt_s)
    theta_max = 0.0
    delta_max = 0.0
    for i, df in enumerate(md.deformables):
        ext = deformable_extents(df, None if verts_by_df is None else verts_by_df[i])
        th = deformable_load_rotation(md, df, ext)
        w1 = deformable_first_mode(df, ext, None, float(md.gravity_magnitude))
        d = op.step_rotation(th, w1, h) if w1 > 0.0 else th
        theta_max = max(theta_max, th)
        delta_max = max(delta_max, d)
    return float(theta_max), float(delta_max)


def newton_template_recipe(md: Any, pref: Any, *, has_contact: bool, two_sided: bool,
                           verts_by_df: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Newton template ``K`` = smallest of the policy templates ``>= max(k_geo, k_c)`` (PCG length measured)."""
    op = _physics()
    tol = float(pref.conservation_tol)
    _theta, delta = scene_rotation_estimate(md, pref, verts_by_df)
    k_geo = op.newton_iteration_bound(delta, tol)
    k_c = op.contact_iteration_bound(tol, op.contact_gamma(tol, two_sided=two_sided)) if has_contact else 0
    k_need = -1 if k_geo < 0 else max(k_geo, k_c)
    K = op.select_newton_template(k_need, LC.OGC_NEWTON_TEMPLATES)
    return {"newton_iters": int(K), "pcg_iters": 0, "delta": float(delta), "k_geo": int(k_geo), "k_contact": int(k_c),
            "frozen_preconditioner": bool((not has_contact) and delta * delta <= tol)}


# ---------------------------------------------------------------------------
# OGC contact parameters
# ---------------------------------------------------------------------------


def _plane_normal(p: Any) -> List[float]:
    nrm = (p.dims or {}).get("normal")
    if nrm is None:
        w, x, y, z = (float(v) for v in p.quat_wxyz[:4])
        # local +z rotated by the authored orientation
        nrm = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)]
    n = [float(v) for v in nrm[:3]]
    s = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
    return [v / s for v in n]


def _support_count(verts: Any, df: Any, gravity: Sequence[float], d_hat: float) -> int:
    op = _physics()
    if verts is None:
        return 1
    if df.is_cloth_family:
        return max(1, len(verts))
    bnd = op.boundary_vertices(len(verts), tets=df.tets, hexes=df.hexes)
    return op.support_vertex_count(verts, bnd if len(bnd) else range(len(verts)), gravity, d_hat)


def ogc_contact_recipe(md: Any, pref: Any, *, verts_by_df: Optional[Sequence[Any]] = None,
                       mass_by_df: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Per-deformable barrier width / stiffness / offsets and the scene contact constants.

    Cloth: offset surfaces (obstacle ``t/2``, cloth-cloth ``t``), ``d_hat = t/2``. Solids:
    ``d_hat = max(|g| h^2, eps32 L / tol, v_kin h / gamma)``. Stiffness ``k = F_v / tol`` with the supported
    weight / impact force per contact vertex; ``eps_v = sqrt(tol) d_hat / h``, ``r_min = tol d_hat``,
    ``gamma = 1 - sqrt(tol)`` (one-sided) or ``(1 - sqrt(tol)) / 2`` (two-sided). ``tau_c`` is the longest
    contact time (Hertz impact or barrier half-period) and ``rho_inf = tol^(h / tau_c)``.
    """
    op = _physics()
    tol = float(pref.conservation_tol)
    h = float(pref.substep_dt_s)
    g_vec = [float(v) for v in md.gravity]
    g = float(md.gravity_magnitude)
    gamma_one = op.contact_gamma(tol, two_sided=False)
    gamma_two = op.contact_gamma(tol, two_sided=True)
    statics = [p for p in md.primitives if p.is_static and not is_body_attached_obstacle(md, p)]
    moving = [p for p in md.primitives if not p.is_static or is_body_attached_obstacle(md, p)]
    v_kin = max((math.sqrt(sum(float(v) * float(v) for v in p.vel[:3])) for p in moving), default=0.0)
    want_self = any(df.is_cloth_family for df in md.deformables) and (
        any(bool(df.self_collision) for df in md.deformables)
        or sum(1 for df in md.deformables if df.is_cloth_family) > 1
    )
    total_mass = 0.0
    if mass_by_df is not None:
        total_mass = float(sum(mass_by_df))
    per_df: List[Dict[str, float]] = []
    tau_c = 0.0
    for i, df in enumerate(md.deformables):
        verts = None if verts_by_df is None else verts_by_df[i]
        ext = deformable_extents(df, verts)
        m_df = float(mass_by_df[i]) if mass_by_df is not None else (
            float(df.density_kg_m3) * (ext[0] * ext[1] * ext[2] if ext is not None else 0.0))
        m_sup = total_mass if total_mass > 0.0 else m_df
        if df.is_cloth_family:
            offs = op.cloth_contact_offsets(float(df.thickness_m))
            d_hat, off = offs["d_hat"], offs["obstacle_offset"]
        else:
            L = max(abs(float(v)) for v in df.pos[:3]) + (ext[0] if ext is not None else 0.0)
            d_hat = op.solid_barrier_distance(g, h, L, tol, v_kin, gamma_one)
            off = 0.0
        n_c = _support_count(verts, df, g_vec, d_hat)
        v_imp = _impact_speed(md, df, ext)
        tau_h = 0.0
        if not df.is_cloth_family and ext is not None and v_imp > 0.0:
            E_star = float(df.youngs_modulus_pa) / (1.0 - float(df.poissons_ratio) ** 2)
            tau_h = op.hertz_contact_time(m_df, 0.5 * ext[1], E_star, v_imp)
        k = op.barrier_stiffness(tol, g, m_sup, n_c, m_df * v_imp, tau_h)
        tau_b = op.barrier_contact_time(k, d_hat, tol, m_sup, n_c)
        tau_c = max(tau_c, tau_b, tau_h)
        per_df.append({
            "d_hat": float(d_hat), "k": float(k), "offset": float(off), "mu": float(df.mu),
            "eps_v": op.friction_eps_v(tol, d_hat, h), "r_min": op.min_clearance(tol, d_hat), "n_contact": int(n_c),
            "self_offset": float(df.thickness_m) if df.is_cloth_family else 0.0,
        })
    cloth = [r for r, df in zip(per_df, md.deformables) if df.is_cloth_family]
    return {
        "per_deformable": per_df,
        "statics": statics,
        "want_self_contact": bool(want_self),
        "self_d_hat": max((r["d_hat"] for r in cloth), default=0.0),
        "self_k": max((r["k"] for r in cloth), default=0.0),
        "self_offset": max((r["self_offset"] for r in cloth), default=0.0),
        "self_eps_v": max((r["eps_v"] for r in cloth), default=0.0),
        "self_r_min": min((r["r_min"] for r in cloth), default=0.0),
        "self_mu": max((r["mu"] for r in cloth), default=0.0),
        "gamma_one": float(gamma_one),
        "gamma_two": float(gamma_two),
        "tau_c": float(tau_c),
        "rho_inf": op.rho_inf_from_contact_time(tol, h, tau_c),
        "has_obstacles": bool(statics) or any(is_body_attached_obstacle(md, p) for p in moving),
    }


def contact_impedance_ratio(md: Any, pref: Any, n_q: int) -> float:
    """Dimensionless ``Z = k_contact / k_support`` of a rigid-block scene (resting barrier stiffness, summed
    over the contact patch, against the stiffest joint spring); ``0`` without a rigid block or springs."""
    if n_q <= 0:
        return 0.0
    k_sup = max((float(j.stiffness) for j in md.joints if float(j.stiffness) > 0.0), default=0.0)
    if k_sup <= 0.0:
        return 0.0
    tol = float(pref.conservation_tol)
    rec = ogc_contact_recipe(md, pref)
    k_eq = max((2.0 * r["k"] * math.sqrt(tol) / r["d_hat"] * r["n_contact"] for r in rec["per_deformable"] if r["d_hat"] > 0.0),
               default=0.0)
    return k_eq / k_sup


# ---------------------------------------------------------------------------
# Rigid block (joint forest) from metadata
# ---------------------------------------------------------------------------


def _quat_xyzw(p: Any) -> Tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in p.quat_wxyz[:4])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (x / n, y / n, z / n, w / n)


def _shape_dims(p: Any) -> Tuple[str, Tuple[float, float, float]]:
    ex, ey, ez = p.char_extents()
    if p.kind == "box":
        return "box", (0.5 * ex, 0.5 * ey, 0.5 * ez)
    if p.kind == "sphere":
        return "sphere", (0.5 * ex, 0.0, 0.0)
    r = 0.5 * ex
    return "capsule", (r, 0.5 * ez - r, 0.0)


def is_body_attached_obstacle(md: Any, p: Any) -> bool:
    """Prescribed-motion box / sphere / capsule on a body: the OGC obstacle table follows its pose from the
    state every step (also when the geometry is authored static and moved kinematically)."""
    return bool(routing.is_moving_obstacle(md, p) and int(p.body_index) >= 0 and p.kind in ("box", "sphere", "capsule"))


def moving_obstacle_specs(md: Any) -> Dict[str, List[Any]]:
    """Body-attached OGC obstacles of prescribed-motion primitives (pose / twist synced from the state).

    Shapes sit at their body origin, so the local pose is the identity.
    """
    out: Dict[str, List[Any]] = {"kind": [], "dims": [], "mu": [], "body": []}
    for p in md.primitives:
        if not is_body_attached_obstacle(md, p):
            continue
        shape, dims = _shape_dims(p)
        out["kind"].append({"box": 1, "sphere": 2, "capsule": 3}[shape])
        out["dims"].append(dims)
        out["mu"].append(float(p.mu))
        out["body"].append(int(p.body_index))
    return out


def static_obstacle_table(md: Any) -> List[Tuple[int, Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], Any]]:
    """World-fixed OGC obstacles ``(kind, pos, quat_xyzw, dims, primitive)``: half-spaces of any normal, boxes,
    spheres and capsules (kinematically moved geometry is body-attached, see :func:`moving_obstacle_specs`)."""
    import numpy as np  # noqa: PLC0415

    from ...solvers.elastic_ogc.ogc_contact import quat_from_z_to_cpu  # noqa: PLC0415

    out = []
    for p in md.primitives:
        if not p.is_static or is_body_attached_obstacle(md, p):
            continue
        pos = tuple(float(v) for v in p.pos[:3])
        if p.kind == "plane":
            quat = tuple(float(q) for q in quat_from_z_to_cpu(np.asarray(_plane_normal(p))))
            out.append((0, pos, quat, (0.0, 0.0, 0.0), p))
        elif p.kind in ("box", "sphere", "capsule"):
            shape, dm = _shape_dims(p)
            out.append(({"box": 1, "sphere": 2, "capsule": 3}[shape], pos, _quat_xyzw(p), dm, p))
    return out


def rigid_approach_speed(md: Any, p: Any, body: Any) -> float:
    """Normal approach speed of a free / jointed rigid body toward the world-fixed obstacle it starts nearest
    to: the authored velocity's component along the obstacle normal plus free fall across the initial
    clearance (energy balance). A body sliding or rolling along a surface does not approach it with its
    tangential speed. Without world-fixed obstacles the authored speed is used."""
    import numpy as np  # noqa: PLC0415

    from ...solvers.elastic_ogc.ogc_contact import eval_obstacle_sdf_cpu, quat_rotate_cpu  # noqa: PLC0415
    from ...solvers.elastic_ogc.rigid_block import _sample_points  # noqa: PLC0415

    vel = np.asarray([float(v) for v in p.vel[:3]], dtype=np.float64)
    table = static_obstacle_table(md)
    if not table:
        return float(np.linalg.norm(vel))
    g_vec = np.asarray([float(v) for v in md.gravity[:3]], dtype=np.float64)
    pts, radius = _sample_points(body)
    pos = np.asarray([float(v) for v in p.pos[:3]], dtype=np.float64)
    quat = np.asarray(_quat_xyzw(p), dtype=np.float64)
    world = [pos + quat_rotate_cpu(quat, np.asarray(q, dtype=np.float64)) for q in (pts or [(0.0, 0.0, 0.0)])]
    best_d, best_n = None, None
    for kind, o_pos, o_quat, o_dims, _prim in table:
        for x in world:
            d, n = eval_obstacle_sdf_cpu(kind, x, np.asarray(o_pos), np.asarray(o_quat), np.asarray(o_dims))
            d = float(d) - float(radius)
            if best_d is None or d < best_d:
                best_d, best_n = d, np.asarray(n, dtype=np.float64)
    v_n = max(0.0, -float(np.dot(vel, best_n)))
    g_n = max(0.0, -float(np.dot(g_vec, best_n)))
    return float(math.sqrt(v_n * v_n + 2.0 * g_n * max(best_d, 0.0)))


def _rigid_contact_patch_count(
    kind: int,
    pos: Sequence[float],
    quat_xyzw: Sequence[float],
    dims: Sequence[float],
    surf_pts: Any,
    surf_off: Any,
    surf_dhat: Any,
    gravity_dir: Sequence[float],
) -> int:
    """Deformable surface vertices covered by a rigid obstacle's gravity-projected contact footprint.

    Projects the upward-facing deformable surface vertices along ``gravity_dir`` onto the obstacle's horizontal
    cross-section (within each vertex's offset barrier layer ``offset + d_hat``). If the rigid body starts
    horizontally offset from the deformable (e.g. on an approach ramp), evaluates the footprint at the surface
    centroid so corner clearance cannot artificially shrink the support count to 1."""
    import numpy as np  # noqa: PLC0415

    from ...solvers.elastic_ogc.ogc_contact import eval_obstacle_sdf_batch_cpu  # noqa: PLC0415

    if len(surf_pts) == 0:
        return 1
    g_hat = np.asarray(gravity_dir, dtype=np.float64).reshape(3)
    gn = float(np.linalg.norm(g_hat))
    if gn <= 0.0:
        return 1
    g_hat = g_hat / gn
    pos_a = np.asarray(pos, dtype=np.float64).reshape(3)
    quat_a = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    dims_a = np.asarray(dims, dtype=np.float64).reshape(3)
    p_proj = surf_pts - np.outer((surf_pts - pos_a) @ g_hat, g_hat)
    d_dir, _ = eval_obstacle_sdf_batch_cpu(kind, p_proj, pos_a, quat_a, dims_a)
    n_dir = int(np.count_nonzero((d_dir - surf_off) <= surf_dhat))
    if n_dir > 0:
        return n_dir
    pos_c = surf_pts.mean(axis=0)
    p_proj_c = surf_pts - np.outer((surf_pts - pos_c) @ g_hat, g_hat)
    d_c, _ = eval_obstacle_sdf_batch_cpu(kind, p_proj_c, pos_c, quat_a, dims_a)
    return max(1, int(np.count_nonzero((d_c - surf_off) <= surf_dhat)))


def rigid_block_recipe(
    md: Any,
    pref: Any,
    *,
    verts_by_df: Optional[Sequence[Any]] = None,
    contact_recipe: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Rigid-block bodies, body-attached obstacles and rigid-static barrier parameters (or ``None``)."""
    layout = routing.rigid_block_layout(md)
    if not layout:
        return None
    import numpy as np  # noqa: PLC0415

    from ...solvers.elastic_ogc.rigid_block import RigidBlockBody  # noqa: PLC0415

    op = _physics()
    tol = float(pref.conservation_tol)
    h = float(pref.substep_dt_s)
    g_vec = np.asarray(md.gravity, dtype=np.float64).reshape(3)
    g = float(md.gravity_magnitude)
    gamma_one = op.contact_gamma(tol, two_sided=False)
    # Upward-facing surface vertices & barrier layers of the deformables (for load-scaled rigid-deformable stiffness)
    surf_pts = np.zeros((0, 3), dtype=np.float64)
    surf_off = np.zeros(0, dtype=np.float64)
    surf_dhat = np.zeros(0, dtype=np.float64)
    if verts_by_df is not None and contact_recipe is not None and g > 0.0:
        g_hat = g_vec / g
        pts_parts, off_parts, dh_parts = [], [], []
        for df, v, rec in zip(md.deformables, verts_by_df, contact_recipe["per_deformable"]):
            if v is None or len(v) == 0:
                continue
            pts = np.asarray(v, dtype=np.float64).reshape(-1, 3)
            dh = float(rec["d_hat"])
            if df.is_cloth_family:
                sel = pts
            else:
                idx = op.boundary_vertices(len(pts), tets=df.tets, hexes=df.hexes)
                bv = pts[idx] if len(idx) > 0 else pts
                h_up = bv @ (-g_hat)
                sel = bv[h_up >= h_up.max() - dh]
            pts_parts.append(sel)
            off_parts.append(np.full(len(sel), float(rec["offset"]), dtype=np.float64))
            dh_parts.append(np.full(len(sel), dh, dtype=np.float64))
        if pts_parts:
            surf_pts = np.vstack(pts_parts)
            surf_off = np.concatenate(off_parts)
            surf_dhat = np.concatenate(dh_parts)
    slot = {rec["prim"]: k for k, rec in enumerate(layout)}
    bodies, obstacles = [], []
    d_hat_b, k_b, rmin_b, epsv_b = [], [], [], []
    for rec in layout:
        p = md.primitives[rec["prim"]]
        shape, dims = _shape_dims(p)
        m = float(p.resolved_mass_kg())
        j = rec["joint_meta"]
        axis, anchor, k, c, rest = (0.0, 0.0, 1.0), tuple(float(v) for v in p.pos[:3]), 0.0, 0.0, 0.0
        if j is not None:
            ax = [float(v) for v in j.axis[:3]]
            an = math.sqrt(sum(v * v for v in ax))
            axis = tuple(v / an for v in ax)
            anchor = tuple(float(v) for v in j.anchor[:3])
            k, c = float(j.stiffness), float(j.damping)
            if j.kind in ("spring_1d", "prismatic") and j.rest_pos is not None:
                rest = sum(axis[d] * (float(j.rest_pos[d]) - float(p.pos[d])) for d in range(3))
        bodies.append(RigidBlockBody(
            body_index=int(p.body_index), parent=slot[rec["parent_prim"]] if rec["parent_prim"] >= 0 else -1,
            joint=rec["joint"], axis=axis, anchor=anchor, stiffness=k, damping=c, rest_offset=rest, mass=m,
            inertia=op.solid_inertia(shape, dims, m), shape=shape, dims=dims, mu=float(p.mu),
        ))
        kind = {"box": 1, "sphere": 2, "capsule": 3}[shape]
        k_obs = 0.0
        if len(surf_pts) > 0 and m > 0.0 and g > 0.0:
            n_patch = _rigid_contact_patch_count(kind, p.pos[:3], _quat_xyzw(p), dims, surf_pts, surf_off, surf_dhat, g_vec)
            k_obs = op.barrier_stiffness(tol, g, m, n_patch)
        obstacles.append({"kind": kind, "body": len(bodies) - 1, "pos": (0.0, 0.0, 0.0), "quat": (0.0, 0.0, 0.0, 1.0),
                          "dims": dims, "mu": float(p.mu), "k": float(k_obs)})
        L = max(abs(float(v)) for v in p.pos[:3]) + max(p.char_extents())
        v_b = rigid_approach_speed(md, p, bodies[-1])
        dh = op.solid_barrier_distance(g, h, L, tol, v_b, gamma_one)
        n_pts = op.rigid_support_points(shape)
        d_hat_b.append(dh)
        k_b.append(op.barrier_stiffness(tol, g, m, n_pts))
        rmin_b.append(op.min_clearance(tol, dh))
        epsv_b.append(op.friction_eps_v(tol, dh, h))
    return {
        "bodies": bodies,
        "obstacles": obstacles,
        "point_contact": {"d_hat": d_hat_b, "k": k_b, "r_min": rmin_b, "eps_v": epsv_b},
        "n_q": int(sum(rec["dofs"] for rec in layout)),
        "gravity": tuple(float(v) for v in md.gravity),
    }


# ---------------------------------------------------------------------------
# VBD
# ---------------------------------------------------------------------------


def mesh_edge_diameter(tris: Any) -> int:
    """Hop diameter of the edge graph of a triangle mesh (longest shortest path between connected vertices).

    All-source breadth-first search on boolean reachability rows (host, once per scene): row ``v`` holds the vertices
    within ``k`` edges of ``v`` after ``k`` expansions; the diameter is the number of expansions until no row grows.
    """
    import numpy as np  # noqa: PLC0415

    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if t.shape[0] == 0:
        return 0
    verts, local = np.unique(t, return_inverse=True)
    local = local.reshape(-1, 3)
    n = int(verts.shape[0])
    edges = np.concatenate([local[:, [0, 1]], local[:, [1, 2]], local[:, [2, 0]]])
    edges = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
    degree = np.bincount(edges[:, 0], minlength=n)
    first = np.concatenate([[0], np.cumsum(degree)[:-1]])
    slot = np.arange(edges.shape[0]) - first[edges[:, 0]]
    neighbours = np.repeat(np.arange(n)[:, None], int(degree.max()), axis=1)  # padded with the vertex itself
    neighbours[edges[:, 0], slot] = edges[:, 1]
    reach = np.eye(n, dtype=bool)
    hops = 0
    while True:
        grown = reach.copy()
        for k in range(neighbours.shape[1]):
            grown |= reach[neighbours[:, k]]
        if np.array_equal(grown, reach):
            return hops
        reach = grown
        hops += 1


def vbd_recipe(md: Any, pref: Any) -> Dict[str, Any]:
    """``SolverVBD`` iteration and particle self-contact configuration.

    Self-contact keeps the thinnest sheet's thickness between layers (gap ``t_min``) and looks one sheet thickness
    beyond it (margin ``t_min + t_max``), so two stacked sheets are detected before they touch at the authored
    thicknesses. The default thickness applies only when no cloth is authored.
    """
    max_iters = max(1, int(pref.max_iters))
    want_self_contact = any(bool(df.self_collision) for df in md.deformables)
    cloth_t_list = [float(df.thickness_m) for df in md.deformables if df.is_cloth_family]
    min_cloth_t = min(cloth_t_list) if cloth_t_list else LC.VBD_DEFAULT_CLOTH_THICKNESS_M
    max_cloth_t = max(cloth_t_list) if cloth_t_list else LC.VBD_DEFAULT_CLOTH_THICKNESS_M
    sc_gap = min_cloth_t
    sc_margin = min_cloth_t + max_cloth_t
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


# ---------------------------------------------------------------------------
# SolverElasticOGC
# ---------------------------------------------------------------------------


def _structured_grid_res(verts: Any) -> Optional[Tuple[int, int, int]]:
    """Grid resolution of a structured box mesh from its distinct vertex coordinates (None when unstructured)."""
    import numpy as np  # noqa: PLC0415

    pts = np.asarray(verts, dtype=np.float64)
    if len(pts) < 2 ** 3:  # fewer vertices than one hexahedron
        return None
    span = float(np.max(np.ptp(pts, axis=0)))
    if span <= 0.0:
        return None
    # Coordinates closer than float32 noise accumulated over the mesh are the same grid plane
    quantum = span * float(np.finfo(np.float32).eps) * float(len(pts))
    planes = []
    for k in range(3):
        c = np.sort(pts[:, k])
        planes.append(np.concatenate([[c[0]], c[1:][np.diff(c) > quantum]]))
    res = tuple(len(p) - 1 for p in planes)
    if min(res) < 1 or (res[0] + 1) * (res[1] + 1) * (res[2] + 1) != len(pts):
        return None
    # The structured box layout must match (vertex id = ix (ny+1)(nz+1) + iy (nz+1) + iz)
    idx = [np.searchsorted(planes[k], pts[:, k] - quantum) for k in range(3)]
    vid = idx[0] * (res[1] + 1) * (res[2] + 1) + idx[1] * (res[2] + 1) + idx[2]
    if not np.array_equal(vid, np.arange(len(pts))):
        return None
    return (int(res[0]), int(res[1]), int(res[2]))


def instantiate_elastic_ogc(engine: Any, *, coupled_rigid: bool) -> Any:
    """``SolverElasticOGC`` over all deformable particles (+ the monolithic rigid block when coupled)."""
    import numpy as np  # noqa: PLC0415

    from newton._src.solvers.elastic_ogc import (  # noqa: PLC0415
        ElasticOGCConfig,
        OGCContactConfig,
        SolverElasticOGC,
    )

    op = _physics()
    m = engine.model
    md = engine.metadata
    pref = engine.preference
    extra = engine.extra
    tol = float(pref.conservation_tol)
    verts0 = m.particle_q.numpy().astype(np.float32)
    mass_model = m.particle_mass.numpy().astype(np.float32)
    pinned_np = (mass_model <= 0.0).astype(np.int32)

    deforms = list(md.deformables)
    df0 = deforms[0]
    is_cloth = all(df.is_cloth_family for df in deforms)
    el_elem = str(engine.plan.discretization.elastic_element)
    verts_by_df = [verts0[int(df.particle_range[0]): int(df.particle_range[1])] for df in deforms]
    mass_by_df = [float(np.sum(np.maximum(mass_model[int(df.particle_range[0]): int(df.particle_range[1])], 0.0)))
                  for df in deforms]

    # Element topology (cloth: SVK triangles; boxes: TL SRI-Hex8 on structured grids; otherwise tets)
    tet_parts: List[Any] = []
    hex_parts: List[Any] = []
    tri_parts: List[Any] = []
    for df, v in zip(deforms, verts_by_df):
        off = int(df.particle_range[0])
        if df.is_cloth_family:
            if df.tris is not None and len(df.tris) > 0:
                tri_parts.append(np.asarray(df.tris, dtype=np.int32) + off)
            continue
        grid = _structured_grid_res(v) if (el_elem == "sri_hex8" and df.geometry == "box") else None
        if grid is not None:
            hex_parts.append(np.asarray(structured_hex_indices(*grid, off), dtype=np.int32))
        elif df.tets is not None and len(df.tets) > 0:
            tet_parts.append(np.asarray(df.tets, dtype=np.int32) + off)
    tets_all = np.vstack(tet_parts) if tet_parts else None
    hexes_all = np.vstack(hex_parts) if hex_parts else None
    tris_all = np.vstack(tri_parts) if tri_parts else None
    use_hex8 = hexes_all is not None

    has_end_masses = any(bool((df.params or {}).get("has_end_masses")) for df in deforms)
    pass_mass = mass_model if (is_cloth or has_end_masses or not use_hex8) else None

    # Contact, rigid block, Newton template and integrator (all derived)
    cc = ogc_contact_recipe(md, pref, verts_by_df=verts_by_df, mass_by_df=mass_by_df)
    rbr = rigid_block_recipe(md, pref, verts_by_df=verts_by_df, contact_recipe=cc) if coupled_rigid else None
    has_contact = bool(cc["has_obstacles"] or cc["want_self_contact"] or rbr is not None)
    two_sided = bool(cc["want_self_contact"] or rbr is not None)
    its = newton_template_recipe(md, pref, has_contact=has_contact, two_sided=two_sided, verts_by_df=verts_by_df)
    integrator = "gen_alpha" if has_contact else "newmark"
    rho_inf = float(cc["rho_inf"]) if has_contact else 1.0

    ogc_cfg = OGCContactConfig(
        enabled=False,
        safety_gamma=cc["gamma_one"],
        two_sided_gamma=cc["gamma_two"],
        min_clearance=cc["self_r_min"],
        friction_mu=cc["self_mu"],
        friction_eps_v=cc["self_eps_v"],
        self_contact_enabled=cc["want_self_contact"],
        self_contact_d_hat=cc["self_d_hat"],
        self_contact_stiffness=cc["self_k"],
        self_contact_offset=cc["self_offset"],
        self_contact_broadphase=LC.OGC_SELF_BROADPHASE_DHAT_MULTIPLE,
    )
    gx, gy, gz = [float(g) for g in md.gravity]
    e_cfg = ElasticOGCConfig(
        newton_iters=its["newton_iters"],
        pcg_iters=its["pcg_iters"],
        use_rbm_coarse=True,
        use_morton_clustering=True,
        sa_amg_omega=float(engine.plan.preconditioner.elastic_sa_omega) if not cc["want_self_contact"] else 0.0,
        use_cuda_graph=True,
        integrator=integrator,
        rho_inf=rho_inf,
        use_svk_cloth=is_cloth or tris_all is not None,
        gravity=(gx, gy, gz),
        ogc=ogc_cfg,
        newton_tol=tol,
        newton_templates=tuple(LC.OGC_NEWTON_TEMPLATES),
        hex_formulation="total_lagrangian",
        inversion_guard=math.sqrt(tol),
        precond_policy="frozen" if its["frozen_preconditioner"] else "per_iteration",
    )

    E0 = float(df0.youngs_modulus_pa)
    nu0 = float(df0.poissons_ratio)
    t0 = float(df0.thickness_m)
    solver = SolverElasticOGC(
        verts0,
        tets=tets_all,
        hexes=hexes_all,
        tris=tris_all,
        pinned=pinned_np,
        mass=pass_mass,
        density=float(df0.density_kg_m3),
        youngs_modulus=E0,
        poissons_ratio=nu0,
        cloth_thickness=t0,
        cloth_bend_stiffness=E0 * t0 ** 3 / (op.RECT_SECTION_INERTIA_DIVISOR * (1.0 - nu0 * nu0)),
        config=e_cfg,
        device=m.device,
    )

    # Per-deformable materials, Rayleigh damping (lowest admissible mode) and contact parameters
    regions = []
    betas = []
    n_v = len(verts0)
    n_cloth = max(1, sum(1 for df in deforms if df.is_cloth_family))
    carried_rb_mass = (
        sum(float(b.mass) for b in rbr["bodies"] if b.joint == "free") / float(n_cloth)
        if rbr is not None else 0.0
    )
    v_par = {k: np.zeros(n_v, dtype=np.float32) for k in ("offset", "mu", "d_hat", "k", "r_min", "eps_v")}
    for df, v, mdf, rec in zip(deforms, verts_by_df, mass_by_df, cc["per_deformable"]):
        ext = deformable_extents(df, v)
        areal = None
        if df.is_cloth_family and ext is not None and ext[0] * ext[1] > 0.0:
            # Lump carried mass (end masses + free rigid-block payloads) into the sheet's effective areal mass
            areal = max(float(df.density_kg_m3) * float(df.thickness_m), (mdf + carried_rb_mass) / (ext[0] * ext[1]))
        beta = op.rayleigh_beta(float(df.damping_ratio), deformable_first_mode(df, ext, areal, float(md.gravity_magnitude)))
        betas.append(beta)
        E, nu, t = float(df.youngs_modulus_pa), float(df.poissons_ratio), float(df.thickness_m)
        regions.append({
            "range": (int(df.particle_range[0]), int(df.particle_range[1])), "youngs": E, "nu": nu, "beta": beta,
            "thickness": t, "bend_k": E * t ** 3 / (op.RECT_SECTION_INERTIA_DIVISOR * (1.0 - nu * nu)),
        })
        s, e = int(df.particle_range[0]), int(df.particle_range[1])
        for key in v_par:
            v_par[key][s:e] = rec[key]
    solver.set_material_regions(regions)
    solver.set_vertex_contact(**v_par)

    # Static obstacle table: half-spaces of any normal, boxes, spheres, capsules
    kinds, poss, quats, dims, mus = [], [], [], [], []
    for kind, pos, quat, dm, p in static_obstacle_table(md):
        kinds.append(kind)
        poss.append(pos)
        quats.append(quat)
        dims.append(dm)
        mus.append(float(p.mu))
    if kinds:
        solver.set_obstacles(np.asarray(kinds), np.asarray(poss), np.asarray(quats), np.asarray(dims), mu=np.asarray(mus))
    mv = moving_obstacle_specs(md)
    if mv["kind"]:
        n_mv = len(mv["kind"])
        ident = np.tile(np.asarray([[0.0, 0.0, 0.0, 1.0]]), (n_mv, 1))
        solver.set_obstacles(np.asarray(mv["kind"]), np.zeros((n_mv, 3)), ident, np.asarray(mv["dims"]),
                             mu=np.asarray(mv["mu"]), body_idx=np.asarray(mv["body"]))

    if rbr is not None:
        solver.configure_rigid_block(rbr["bodies"], obstacles=rbr["obstacles"], point_contact=rbr["point_contact"],
                                     gravity=rbr["gravity"])
        extra["coupled_active_tier"] = "tier_c_local_schur"
        extra["elastic_ogc_rigid_block_dofs"] = int(rbr["n_q"])

    extra["elastic_ogc_element"] = "svk_cloth" if is_cloth else ("tl_sri_hex8" if use_hex8 else "p1_tet")
    extra["elastic_ogc_integrator"] = integrator
    extra["elastic_ogc_rho_inf"] = round(rho_inf, 6)
    extra["elastic_ogc_rayleigh_beta"] = round(max(betas) if betas else 0.0, 6)
    extra["elastic_ogc_self_contact"] = bool(cc["want_self_contact"])
    extra["elastic_ogc_obstacles"] = int(len(kinds) + len(mv["kind"]))
    extra["elastic_ogc_newton_template"] = int(its["newton_iters"])
    extra["elastic_ogc_step_rotation"] = round(its["delta"], 6)
    return solver, None


def bind_initial_state(engine: Any) -> None:
    """Bind the OGC solver (rigid block, obstacle table) to the engine's initial state (host, once)."""
    solver = engine.solver
    if solver is not None and hasattr(solver, "bind_initial_state") and engine.state_0 is not None:
        solver.bind_initial_state(engine.state_0)


def ogc_poll(engine: Any) -> None:
    """Read the OGC device counters (one host read per poll) and escalate the Newton template / PCG cap
    after unconverged steps; the next graph capture picks up the new ``graph_key()``."""
    solver = engine.solver
    if solver is None or not hasattr(solver, "nonlinear_stats"):
        return
    try:
        st = solver.nonlinear_stats()
    except Exception as exc:
        engine.extra["ogc_stats_error"] = str(exc)[:160]
        return
    prev = int(engine.extra.get("ogc_unconverged_steps", 0))
    new = int(st["unconverged_steps"]) - prev
    if new > 0:
        engine.report.unconverged_step_count += new
        if solver.escalate():
            engine.governor.signals_log.append("ogc_newton_escalated")
    engine.extra["ogc_unconverged_steps"] = int(st["unconverged_steps"])
    engine.extra["ogc_newton_solves"] = int(st["newton_solves"])
    engine.extra["ogc_pcg_max_iters"] = int(st["pcg_max_iters"])
    engine.extra["ogc_newton_solves_hist"] = list(st["newton_solves_hist"])
    engine.extra["ogc_newton_template"] = int(solver.graph_key()[0])
    engine.extra["ogc_pcg_cap"] = int(solver.graph_key()[1])
    engine.extra["ogc_conditional_graphs"] = bool(st["conditional_graphs"])
