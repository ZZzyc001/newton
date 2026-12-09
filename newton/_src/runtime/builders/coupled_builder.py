# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CoupledAssembler & TriMediaAssembler: ``SolverCoupledN`` stacks (rigid + MPM, rigid + cloth + MPM).

Cloth + MPM scenes without dynamic rigid bodies run the tri-media coordinator too (kinematic liner, no wrench buffers;
the v1.1 Step 3 A/B retired the ``SolverCoupledProxy`` route). Also owns the suspended-container plane filter applied to
tri-media builders. Recipes are pure Python; ``instantiate_*`` / ``filter_suspended_container_planes`` import Warp / Newton
lazily.

The rigid + MPM coupling (``rigid_mpm_recipe``) is derived from one world's physics with one rule for every scene: the
added-mass relaxation ``omega = 1 / (1 + Z_b)`` and the MPM stride ``max(1, floor(T))`` of
:func:`multirate.coupling_timescales`, rigid sub-cycling from the Stage 3.1 CFL bound, no coupling-acceleration clamp.
The tri-media coupling (``trimedia_coupling_recipe``) uses the same building blocks with the deformable liner's
node-local added-mass ratio ``Z_c``; its continuum takes the v1.1 boundary module (swept push-back with single-source
booking on bodies and liner vertices, thin-wall transfer mask, IDP) on a grid padded by the transfer stencil only.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from . import legacy_calibration as LC
from . import mpm_builder, multirate, rigid_builder, routing
from .elastic_builder import mesh_edge_diameter, vbd_recipe

__all__ = [
    "filter_suspended_container_planes",
    "filter_suspended_container_planes_model",
    "instantiate_coupled_rigid_mpm",
    "instantiate_coupled_trimedia",
    "liner_carried_by_dynamic_body",
    "liner_contact_record_count",
    "liner_fluid_share_kg",
    "liner_rigidified",
    "liner_sheet_area_m2",
    "liner_supported_relaxation",
    "primitive_flat_support_area_m2",
    "rigid_mpm_recipe",
    "suspended_container_min_equilibrium_bottom_z",
    "suspended_plane_clearance_m",
    "suspended_plane_limit_z",
    "trimedia_cloth_collider_margin_m",
    "trimedia_contact_stiffness",
    "trimedia_coupling_recipe",
    "trimedia_cloth_iterations",
    "trimedia_cloth_wave_speed",
    "trimedia_vbd_iterations",
]


# ---------------------------------------------------------------------------
# Pure recipes
# ---------------------------------------------------------------------------


def suspended_container_min_equilibrium_bottom_z(md: Any) -> Optional[float]:
    """Lowest static-equilibrium outer-bottom height [m] of open containers hung from the world by load-carrying springs.

    A world-anchored 1-D spring along the unit axis ``a`` carries the gravity load component ``m (g . a)``: the
    container settles by ``s = m (g . a) / k`` along ``a``, i.e. by ``s a_z`` in height. Springs with ``g . a = 0`` carry
    no load and do not suspend the container (no axis threshold; a vertical spring gives the plain ``m g / k``).
    """
    g_vec = [float(v) for v in md.gravity[:3]]
    spring_by_body: Dict[int, Tuple[Any, List[float]]] = {}
    for jnt in md.joints:
        if jnt.kind == "spring_1d" and jnt.parent_primitive == -1 and float(jnt.stiffness) > 0.0:
            ax = [float(v) for v in jnt.axis[:3]]
            norm = math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
            if norm > LC.AXIS_NORM_EPS:
                a_hat = [v / norm for v in ax]
                if sum(g * a for g, a in zip(g_vec, a_hat)) != 0.0:
                    spring_by_body[int(jnt.child_primitive)] = (jnt, a_hat)
    if not spring_by_body:
        return None

    g_mag = md.gravity_magnitude
    if g_mag <= LC.GRAVITY_EPS_M_S2:
        return None

    m_load = 0.0
    for df in md.deformables:
        p = df.params or {}
        sz = p.get("size_m", [LC.DEFAULT_CLOTH_SIZE_M, LC.DEFAULT_CLOTH_SIZE_M])
        if df.is_cloth_family:
            lx, ly = (float(sz), float(sz)) if isinstance(sz, (int, float)) else (float(sz[0]), float(sz[1]))
            m_load += float(df.density_kg_m3) * lx * ly * float(df.thickness_m)
        else:
            vol = (float(sz) ** 3) if isinstance(sz, (int, float)) else (float(sz[0]) * float(sz[1]) * float(sz[2]))
            m_load += float(df.density_kg_m3) * vol
    for fl in md.fluids:
        bmin, bmax = fl.init_box_min, fl.init_box_max
        vol = max(0.0, (bmax[0] - bmin[0]) * (bmax[1] - bmin[1]) * (bmax[2] - bmin[2]))
        m_load += float(fl.density_kg_m3) * vol
    if m_load <= 0.0:
        return None

    min_eq_bot: Optional[float] = None
    for p_i, p in enumerate(md.primitives):
        if p.is_static or p.kind != "open_box" or p_i not in spring_by_body:
            continue
        jnt, a_hat = spring_by_body[p_i]
        # One source for open-container defaults: the inner size falls back to the characteristic extents
        _ix, _iy, _lz, z_in_init = multirate.open_box_inner(p)
        wt = float((p.dims or {}).get("wall_thickness_m", LC.DEFAULT_OPEN_BOX_WALL_THICKNESS_M))
        settle = m_load * sum(g * a for g, a in zip(g_vec, a_hat)) / float(jnt.stiffness)
        eq_bot = z_in_init + settle * a_hat[2] - wt
        min_eq_bot = eq_bot if min_eq_bot is None else min(min_eq_bot, eq_bot)
    return min_eq_bot


def rigid_mpm_recipe(md: Any, desc: Any, plan: Any, pref: Any, dx: float) -> Dict[str, Any]:
    """Multi-rate coupling of rigid (MuJoCo) + MPM from one world's physics (one rule for every scene).

    - ``added_mass_omega = 1`` (no under-relaxation): the implicit MPM solve already carries every dynamic collider's
      mass and inertia (its collider rigidity operator), so the harvested impulse is the implicitly coupled impulse of
      the window; relaxing it by ``1 / (1 + Z_b)`` would divide the added-mass reaction a second time (v1.1 A/B, job
      9608805: ``1 / (1 + Z_b)`` left a piston carrying a liquid column under-supported and ejected it);
    - ``mpm_stride = 1`` when ``Z_b = m_a / m_b >= 1`` (added mass at least the body's own mass: the held fluid force
      of a multi-step window is an explicit staggered coupling, unconditionally unstable once the added-mass ratio
      reaches one — Causin, Gerbeau & Nobile 2005), else ``max(1, floor(T))``, ``T = min(T_adv, T_int)`` (one cell of
      advection or a resolved interface mode per slow window at the fast step ``h``); ``Z_b`` is the added-mass ratio
      of the body catching the continuum (:func:`multirate.coupling_timescales`: a container carries all the continuum,
      a confined piston its column, an immersed body its displaced volume); the same ``Z_b`` sets the pressure
      tolerance of ``mpm_builder.pressure_iteration_budget``;
    - rigid sub-cycling: initial factor ``max(plan M, K0)`` and cap ``K_max`` of the Stage 3.1 CFL bound
      (``rigid_builder.cfl_recipe``); the hotspot scheduler runs only when the cap leaves room above the initial factor;
    - window force: zero-order hold (``extrap_beta = 0``): the window's implicit MPM impulse is applied as its average
      force over the rigid sub-steps, which returns exactly the exchanged impulse; extrapolating the unrelaxed
      impulse history (``beta = 1/2``) amplifies its step-to-step noise (v1.1 job 9608969: a spring-supported body in
      liquid with two rigid sub-steps per MPM step diverged at ``beta = 1/2, omega = 1``);
    - no coupling-acceleration clamp (``max_coupling_accel = 0``): the relaxation alone keeps the iteration contractive.

    The world count never enters (``desc`` is accepted for the plan's impedance invariants only).
    """
    del desc
    h = float(pref.substep_dt_s)
    ts = multirate.coupling_timescales(md, float(dx), h)
    cfl = rigid_builder.cfl_recipe(md, pref)
    explicit_window_stable = float(ts["Z_b"]) < 1.0
    stride = max(1, int(math.floor(float(ts["T"])))) if explicit_window_stable else 1
    initial = max(1, int(plan.coupling.initial_substeps_M), int(cfl["k0"]))
    cap = max(initial, int(cfl["k_max"]))
    coupling = {
        "initial_substeps": initial,
        "max_substeps": cap,
        "mpm_stride": stride,
        "added_mass_omega": 1.0,
        "max_coupling_accel": 0.0,
        "dynamic_multirate": cap > initial,
        "extrap_beta": 0.0,
        # In-step coupling (no cross-step interface history): the slow window starts from the body velocity advanced
        # by the previous window's non-fluid acceleration (gravity, springs, joints, contacts), so the implicit MPM
        # impulse carries the added-mass reaction to the body's whole motion and body and liquid end every window at one
        # velocity. Started from the window-start velocity, the body leaves each window ahead of the liquid by its
        # non-fluid velocity change, a jump the next implicit solve meets (the cross-step Robin / Anderson history that
        # damped it reversed the acceleration of a light body)
        "external_predictor": True,
    }
    return {"timescales": ts, "cfl_k0": int(cfl["k0"]), "cfl_k_max": int(cfl["k_max"]), "coupling": coupling}


def liner_contact_record_count(tris: Any, n_vertices: int) -> int:
    """Rigid-soft contact records [-] of a liner lying on one body face: one per vertex, edge and face (``V + E + F``).

    The tri-media VBD collision pipeline keeps full-surface rigid-soft contact (edge and face records beside the
    particle records, so rigid features narrower than the cloth spacing cannot slip between vertices). Each record acts
    on the body with the full contact stiffness, and a sheet resting flat on a face activates every vertex, edge and
    face record. Without triangles (particle records only) the count is the vertex count.
    """
    import numpy as np  # noqa: PLC0415

    if tris is None or len(tris) == 0 or n_vertices <= 0:
        return max(0, int(n_vertices))
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    return int(n_vertices) + int(len(np.unique(edges, axis=0))) + int(len(t))


def primitive_flat_support_area_m2(p: Any) -> float:
    """Largest flat face [m^2] of a rigid primitive a sheet can lie flat on: the largest face of the characteristic
    box of the box-like kinds (``box``, ``open_box`` floor and rims); zero for curved kinds, whose contact with a sheet
    stays local to a few vertices."""
    if p.kind not in ("box", "open_box"):
        return 0.0
    ex, ey, ez = p.char_extents()
    return float(max(ex * ey, ey * ez, ex * ez))


def liner_sheet_area_m2(particle_q: Any, tris: Any) -> float:
    """Area [m^2] of a triangulated sheet at the given vertex positions (0 without triangles)."""
    import numpy as np  # noqa: PLC0415

    if tris is None or len(tris) == 0:
        return 0.0
    x = np.asarray(particle_q, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return float(0.5 * np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1).sum())


def trimedia_contact_stiffness(
    md: Any,
    pref: Any,
    *,
    n_cloth_vertices: int,
    n_contact_records: Optional[int] = None,
    sheet_area_m2: Optional[float] = None,
) -> Optional[float]:
    """Rigid-soft contact stiffness [N/m] of the tri-media VBD sweep (``None`` = keep the solver defaults).

    Each dynamic body's inertial Hessian ``m_b / h^2`` at the fast step ``h``, shared by the contact records ``N_b``
    of a world's liner that can rest on it at once: ``ke = min_b m_b / (h^2 N_b)``, so the summed contact Hessian on a
    body never exceeds its own inertia and the alternating body / liner VBD sweep stays contractive. With particle
    records only ``N_b = n_c``, the vertex count. With full-surface records (:func:`liner_contact_record_count`,
    ``n_r`` about six per vertex) a sheet lying flat on a face activates its vertex, edge and face records together,
    so a body with a flat face of area ``A_b`` (:func:`primitive_flat_support_area_m2`) holds
    ``N_b = max(n_c, n_r min(1, A_b / A_s))`` of a sheet of area ``A_s``; curved bodies keep the vertex share (their
    contact with the sheet stays local). Sharing over the vertices alone while a flat face holds every record
    multiplies the summed Hessian by ``n_r / n_c``: the sweep then stops short of equilibrium within its iterations
    and the body carries a multiple of the liner's load.
    Without ``sheet_area_m2`` every body is taken to hold ``n_r`` records.
    """
    h = float(pref.substep_dt_s)
    n_c = int(n_cloth_vertices)
    n_r = int(n_c if n_contact_records is None else n_contact_records)
    if n_c <= 0 or n_r <= 0:
        return None
    ke: Optional[float] = None
    for p in md.primitives:
        m_b = p.resolved_mass_kg()
        if p.is_static or m_b <= 0.0:
            continue
        if sheet_area_m2 is None:
            n_b = float(n_r)
        elif sheet_area_m2 > 0.0:
            n_b = max(float(n_c), float(n_r) * min(1.0, primitive_flat_support_area_m2(p) / float(sheet_area_m2)))
        else:
            n_b = float(n_c)
        val = float(m_b / (h * h * n_b))
        ke = val if ke is None else min(ke, val)
    return ke


def trimedia_vbd_iterations(base_iterations: int, tris: Any) -> int:
    """VBD iterations of the tri-media cloth: the budget, at least the hop diameter ``D`` of the cloth edge graph.

    A load applied at one vertex moves one vertex further per colored Gauss-Seidel sweep, so a support force (liner
    resting on a container, fluid weight on a sag) reaches every vertex of the sheet within ``D`` iterations.
    """
    return max(int(base_iterations), mesh_edge_diameter(tris) if tris is not None else 0)


def trimedia_cloth_wave_speed(md: Any) -> float:
    """Fastest in-plane stretch-wave speed [m/s] of the cloth entities: ``c = sqrt(E / (rho (1 - nu^2)))`` (membrane)."""
    speeds = []
    for df in md.deformables:
        if not df.is_cloth_family:
            continue
        e, rho, nu = float(df.youngs_modulus_pa), float(df.density_kg_m3), float(df.poissons_ratio)
        if e > 0.0 and rho > 0.0 and -1.0 < nu < 1.0:
            speeds.append(math.sqrt(e / (rho * (1.0 - nu * nu))))
    return max(speeds, default=0.0)


def trimedia_cloth_iterations(base_iterations: int, wave_speed_m_s: float, dt_s: float, min_edge_m: float) -> int:
    """VBD iterations of the tri-media fast domain: the budget, at least the stretch-wave CFL of one step in hops.

    A colored Gauss-Seidel sweep moves information one edge further; physically a stretch wave crosses
    ``c dt / l_min`` edges in a step, so ``ceil(c dt / l_min)`` sweeps resolve every load change the step can carry
    (the hop diameter of :func:`trimedia_vbd_iterations` imposes an unbounded propagation speed instead).
    Reported only (``vbd_wave_cfl_iterations``): v1.3 R2 / R3 (ARC 9625232 / 9626207) ran the particle block at this count
    and a spring-suspended basin hung 16-22 % low, so the tri-media solve keeps the hop diameter. The AVBD soft-contact
    duals (``SolverVBD(soft_contact_avbd=True)``) exploded batched tri-media worlds in v1.3 P1.3 (9624396); with the
    Phase 1.5 force law (explicit multiplier, two-sided penalty cap, duals on synchronous iterations) they run in the
    tri-media solve (9634367: the batched spring-basin and batch-scaling scenes PASS).
    """
    hops = 0
    if wave_speed_m_s > 0.0 and dt_s > 0.0 and min_edge_m > 0.0:
        hops = int(math.ceil(wave_speed_m_s * dt_s / min_edge_m))
    return max(int(base_iterations), hops)


def trimedia_cloth_collider_margin_m(md: Any) -> float:
    """Material thickness [m] of the deformable collider faces: the physical half thickness of the sheet.

    The swept push-back adds the particle radius itself, so a particle centre rests at ``r_p + t / 2`` from the mid
    surface of the liner.
    """
    return 0.5 * max((float(df.thickness_m) for df in md.deformables), default=0.0)


def liner_carried_by_dynamic_body(md: Any) -> bool:
    """True when a dynamic body can carry the deformable (a non-static, non-kinematic primitive is present)."""
    return any((not p.is_static) and (not p.is_kinematic) for p in md.primitives)


def liner_fluid_share_kg(ts: Dict[str, Any], n_cloth_vertices: int) -> float:
    """Continuum mass per liner vertex [kg] (the node-local share behind ``Z_c``; zero without a liner).

    Sets the per-vertex relaxation of the kinematic liner (``relax_and_apply_particle_force_kernel``): the centre
    ``omega_p = m_N / (m_N + share)`` of the stable range of the lagged node-local iteration,
    ``m_N = m_p + h^2 k_p / 4`` the effective mass of the vertex's implicit fast step at its fastest mode (inertia
    plus a quarter of ``h^2`` times the normal stiffness of its active particle records; edge / face records leave
    the alternating modes of the sheet free, so they do not raise the bound). A free vertex gets ``1 / (1 + Z_c)``;
    a vertex resting on a body through one particle record of the derived contact stiffness
    (:func:`trimedia_contact_stiffness` with particle records only, ``h^2 ke = m_min / n_c``) gets
    ``(m_cloth + m_min / 4) / (m_cloth + m_min / 4 + m_fl)``; with that summed stiffness the common mode of the liner
    and its moving support stays inside its own stable range ``2 / (1 + m_fl / (m_cloth + m_min / 5))``
    (full-surface records on a flat face share the same sum, :func:`trimedia_contact_stiffness`).
    """
    if n_cloth_vertices <= 0:
        return 0.0
    return float(ts["fluid_mass_kg"]) / float(n_cloth_vertices)


def liner_supported_relaxation(
    ts: Dict[str, Any], share: float, ke: Optional[float], h: float, n_cloth_vertices: int
) -> float:
    """Relaxation of a liner vertex resting on its support through one particle record of stiffness ``ke`` (record of
    the rule implemented on device; the free-vertex value without support or share)."""
    if share <= 0.0 or n_cloth_vertices <= 0:
        return 1.0
    m_v = float(ts["cloth_mass_kg"]) / float(n_cloth_vertices)
    m_n = m_v + (h * h * float(ke) / 4.0 if ke is not None else 0.0)
    return m_n / (m_n + share)


def liner_rigidified(md: Any) -> bool:
    """Whether the deformable collider is kinematic inside the MPM solve (``rigidify_deformable_colliders``).

    The liner's support (contact with its container, VBD elasticity) lives in the fast domain, which the MPM solve cannot
    see, so the liner enters it kinematically and its vertex load is relaxed by the node-local ``omega_c = 1/(1+Z_c)``.
    The same rule holds without a carrying body (cloth + continuum scenes): the compliant alternative (vertex masses in
    the MPM rigidity operator, ``omega_c = 1``, the candidate rule :func:`liner_carried_by_dynamic_body`) was measured
    against it and the proxy route in the v1.1 Step 3 A/B and diverged, while the kinematic liner beat the proxy route.
    """
    del md
    return True


def trimedia_coupling_recipe(md: Any, desc: Any, plan: Any, pref: Any, dx: float) -> Dict[str, Any]:
    """Multi-rate coupling of rigid + deformable + MPM from one world's physics (same rules as :func:`rigid_mpm_recipe`).

    - ``mpm_stride = 1`` when ``Z = max(Z_b, Z_c) >= 1``, else ``max(1, floor(T))`` (:func:`multirate.coupling_timescales`):
      the catching body (added-mass ratio ``Z_b``) and the liner (node-local ``Z_c = m_fl / m_cloth``, kinematic inside the MPM
      solve) are both coupled explicitly across a held window, which is unconditionally unstable once the added-mass
      ratio reaches one (Causin, Gerbeau & Nobile 2005);
    - ``added_mass_omega = 1``: the catching body's mass is in the MPM collider rigidity operator (implicitly coupled impulse);
    - ``particle_coupling_omega = omega_c = 1 / (1 + Z_c)`` for the kinematic liner (:func:`liner_rigidified`), the
      centre of the stable range of the lagged node-local iteration, else 1;
    - rigid / cloth sub-cycling: initial factor ``max(plan M, K0)``, cap ``K_max`` of the Stage 3.1 CFL bound;
      extrapolation ``beta = 1/2`` when the slow domain is held over several fast calls, else a zero-order hold;
    - no Anderson window (the host IQN acts on body DOFs only, cannot see the vertex interface and synchronizes the
      host) and no acceleration clamps.

    The world count never enters (``desc`` is accepted for the plan's impedance invariants only).
    """
    del desc
    h = float(pref.substep_dt_s)
    ts = multirate.coupling_timescales(md, float(dx), h)
    cfl = rigid_builder.cfl_recipe(md, pref)
    z_explicit = max(float(ts["Z_b"]), float(ts["Z_c"]))
    stride = 1 if z_explicit >= 1.0 else max(1, int(math.floor(float(ts["T"]))))
    initial = max(1, int(plan.coupling.initial_substeps_M), int(cfl["k0"]))
    cap = max(initial, int(cfl["k_max"]))
    held = stride > 1 or initial > 1
    rigidified = bool(liner_rigidified(md))
    coupling = {
        "initial_substeps": initial,
        "max_substeps": cap,
        "mpm_stride": stride,
        "added_mass_omega": 1.0,
        "max_coupling_accel": 0.0,
        "dynamic_multirate": cap > initial,
        "extrap_beta": 0.5 if held else 0.0,
        "anderson_window": 0,
        "particle_coupling_omega": float(ts["omega_c"]) if rigidified else 1.0,
        "max_particle_coupling_accel": 0.0,
        "rigidify_deformable_colliders": rigidified,
    }
    return {"timescales": ts, "cfl_k0": int(cfl["k0"]), "cfl_k_max": int(cfl["k_max"]), "coupling": coupling}


def suspended_plane_clearance_m(md: Any) -> float:
    """Clearance [m] of a static plane below a loaded container: the largest continuum particle radius.

    A plane closer than one particle radius to the container's loaded outer bottom touches the carried particles.
    """
    return max((0.5 * float(fl.particle_spacing_m) for fl in md.fluids), default=0.0)


# ---------------------------------------------------------------------------
# Builder conditioning
# ---------------------------------------------------------------------------


def suspended_plane_limit_z(md: Any) -> Optional[float]:
    """Height [m] below which a static horizontal plane must not collide with particles (``None``: no limit).

    A container hung from the world by load-carrying springs settles to its loaded equilibrium
    (:func:`suspended_container_min_equilibrium_bottom_z`); a static plane higher than that bottom minus the clearance
    (:func:`suspended_plane_clearance_m`) would slice through the container interior and carry the cloth / continuum
    load away from the spring. Uses the full scene (container, deformables and continuum) whatever model it is applied
    to.
    """
    min_eq_bot = suspended_container_min_equilibrium_bottom_z(md)
    if min_eq_bot is None:
        return None
    return float(min_eq_bot) - suspended_plane_clearance_m(md)


def filter_suspended_container_planes(builder: Any, md: Any) -> bool:
    """Clear particle collision on static horizontal planes that a spring-suspended container sinks through.

    A container hung from the world by a vertical spring already ignores world planes for rigid contact;
    when its loaded equilibrium sinks below a static plane, that plane would otherwise slice through the
    container interior and carry the cloth/fluid load away from the spring (:func:`suspended_plane_limit_z`).
    """
    import newton  # noqa: PLC0415

    limit = suspended_plane_limit_z(md)
    if limit is None:
        return False

    sf_enum = getattr(newton, "ShapeFlags", None)
    gt_enum = getattr(newton, "GeoType", None)
    cp_flag = getattr(sf_enum, "COLLIDE_PARTICLES", None) if sf_enum is not None else None
    plane_type = getattr(gt_enum, "PLANE", None) if gt_enum is not None else None
    if cp_flag is None or plane_type is None:
        return False
    if not (hasattr(builder, "shape_body") and hasattr(builder, "shape_type") and hasattr(builder, "shape_flags")):
        return False

    cleared = False
    n_shapes = len(builder.shape_flags)
    for s_i in range(n_shapes):
        if int(builder.shape_body[s_i]) != -1:
            continue
        if int(builder.shape_type[s_i]) != int(plane_type):
            continue
        z_plane = 0.0
        if hasattr(builder, "shape_transform") and s_i < len(builder.shape_transform):
            xf = builder.shape_transform[s_i]
            try:
                z_plane = float(xf.p[2])
            except Exception:
                z_plane = float(xf[2]) if len(xf) >= 3 else 0.0
        if limit < z_plane:
            builder.shape_flags[s_i] = int(builder.shape_flags[s_i]) & ~int(cp_flag)
            cleared = True
    return cleared


def filter_suspended_container_planes_model(model: Any, md: Any) -> int:
    """:func:`filter_suspended_container_planes` on a finalized model, decided from the full scene metadata ``md``.

    The batched tri-media VBD domain runs on a cloth-only model the front-end builds from a projection of the scene
    without the continuum; conditioned with that projection, the suspended-container rule misses the continuum load
    and keeps the plane, which then holds the liner (and the load on it) inside a sinking container. Returns the
    number of planes cleared (host, once at setup).
    """
    import newton  # noqa: PLC0415

    limit = suspended_plane_limit_z(md)
    if limit is None:
        return 0
    arrays = [getattr(model, name, None) for name in ("shape_body", "shape_type", "shape_flags", "shape_transform")]
    if any(a is None or len(a) == 0 for a in arrays):
        return 0
    body, kind, flags, xform = (a.numpy() for a in arrays)
    cp_flag = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    clear = (body == -1) & (kind == int(newton.GeoType.PLANE)) & ((flags & cp_flag) != 0) & (limit < xform[:, 2])
    if not clear.any():
        return 0
    flags = flags.copy()
    flags[clear] &= ~cp_flag
    model.shape_flags.assign(flags)
    return int(clear.sum())


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------


def instantiate_coupled_rigid_mpm(engine: Any) -> Tuple[Any, Any]:
    """``SolverCoupledN`` over ``SolverMuJoCo`` (rigid) + ``SolverImplicitMPM`` (v1.1 push-back + density projection)."""
    import newton  # noqa: PLC0415

    m = engine.model
    md = engine.metadata
    desc = engine.descriptor
    pref = engine.preference
    rr = rigid_mpm_recipe(md, desc, engine.plan, pref, mpm_builder.voxel_size_m(md, pref))
    cc = rr["coupling"]
    recipe = mpm_builder.continuum_boundary_recipe(
        md,
        mpm_builder.mpm_recipe(
            md, pref, engine.volume_recovery_time_s, desc=desc, mpm_stride=cc["mpm_stride"], z_ratio=rr["timescales"]["Z_b"],
            rheology_solver=str(engine.plan.preconditioner.mpm_solver),
        ),
    )
    engine.mpm_recipe = recipe
    mc = mpm_builder.make_config(engine, recipe)
    mjc = rigid_builder.mujoco_recipe(md, engine.preference, use_mujoco_contacts=False)
    engine.mujoco_cfg = mjc
    rigid_s = rigid_builder.configure_mujoco_guards(
        newton.solvers.SolverMuJoCo(
            model=m,
            use_mujoco_contacts=False,
            iterations=mjc["iterations"],
            njmax=mjc["njmax"],
            nconmax=mjc["nconmax"],
        )
    )
    mpm_s = newton.solvers.SolverImplicitMPM(model=m, config=mc)
    mpm_builder.set_projection_particles(engine, mpm_s)
    mpm_builder.attach_inflow_emitters(engine, mpm_s)

    pipe = newton.CollisionPipeline(m, soft_contact_max=0)
    from newton._src.solvers.coupled import MultiRateConfig, SolverCoupledN  # noqa: PLC0415

    cp = engine.plan.coupling
    cfg = MultiRateConfig(
        initial_substeps=cc["initial_substeps"],
        min_substeps=1,
        max_substeps=cc["max_substeps"],
        dynamic_multirate=cc["dynamic_multirate"],
        added_mass_omega=cc["added_mass_omega"],
        max_coupling_accel=cc["max_coupling_accel"],
        mpm_stride=cc["mpm_stride"],
        enable_fast_graph=True,
        coupling_tier="auto",
        impedance_ratio_Z=float(desc.impedance_ratio_Z),
        interface_dofs=int(desc.interface_dofs),
        timescale_ratio_T=float(desc.timescale_ratio_T),
        is_nonsmooth=bool(desc.has_nonsmooth_contact_or_plasticity),
        extrap_beta=cc["extrap_beta"],
        robin_impedance_gain=float(cp.robin_impedance_gain),
        anderson_window=int(cp.anderson_window),
        audit_conservation=False,
        external_predictor=bool(cc["external_predictor"]),
        rewind_bodies=not bool(cc["external_predictor"]),
    )
    coupled = SolverCoupledN(
        m,
        rigid_solver=rigid_s,
        mpm_solver=mpm_s,
        rigid_collision_pipeline=pipe,
        config=cfg,
    )
    engine.extra["coupled_active_tier"] = str(coupled.active_tier)
    ts = rr["timescales"]
    engine.extra["rigid_mpm_coupling"] = {
        **{k: cc[k] for k in ("initial_substeps", "max_substeps", "mpm_stride", "added_mass_omega", "dynamic_multirate", "external_predictor")},
        "Z_b": round(float(ts["Z_b"]), 6),
        "T": round(float(ts["T"]), 6),
        "v_ref_m_s": round(float(ts["v_ref_m_s"]), 6),
    }
    return coupled, pipe


def _apply_vbd_contact_materials(target_m: Any, ke_val: Optional[float], avg_def_mu: float) -> None:
    """Zero the hidden rigid-soft dashpot, match the authored deformable friction and cap particle contact stiffness."""
    import newton  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    if hasattr(target_m, "soft_contact_kd"):
        try:
            target_m.soft_contact_kd = 0.0
        except Exception:
            pass
    for mu_attr in ("soft_contact_mu", "particle_mu"):
        if hasattr(target_m, mu_attr):
            try:
                setattr(target_m, mu_attr, avg_def_mu)
            except Exception:
                pass
    if ke_val is not None:
        if hasattr(target_m, "soft_contact_ke"):
            try:
                target_m.soft_contact_ke = ke_val
            except Exception:
                pass
        if hasattr(target_m, "shape_material_ke") and target_m.shape_material_ke is not None:
            try:
                ke_np = target_m.shape_material_ke.numpy().copy()
                sf_np = target_m.shape_flags.numpy() if getattr(target_m, "shape_flags", None) is not None else None
                cp_flag = int(newton.ShapeFlags.COLLIDE_PARTICLES)
                if sf_np is not None and len(sf_np) == len(ke_np):
                    mask = (sf_np & cp_flag) != 0
                    ke_np[mask] = np.minimum(ke_np[mask], ke_val)
                else:
                    ke_np[:] = np.minimum(ke_np, ke_val)
                target_m.shape_material_ke.assign(ke_np)
            except Exception:
                pass


def _make_trimedia_vbd_solver(v_model: Any, vbd_kw: Dict[str, Any]) -> Tuple[Any, Any]:
    import newton  # noqa: PLC0415

    kw_loc = dict(vbd_kw)
    try:
        s_v = newton.solvers.SolverVBD(v_model, **kw_loc)
    except TypeError:
        kw_loc.pop("tri_constitutive_model", None)
        kw_loc.pop("rigid_soft_contact_use_log_barrier", None)
        kw_loc.pop("rigid_body_particle_contact_buffer_size", None)
        kw_loc.pop("particle_self_contact_gap", None)
        kw_loc.pop("particle_self_contact_margin", None)
        try:
            s_v = newton.solvers.SolverVBD(v_model, **kw_loc)
        except TypeError:
            kw_loc.pop("particle_enable_self_contact", None)
            kw_loc.pop("soft_contact_damping_bidirectional", None)
            s_v = newton.solvers.SolverVBD(v_model, **kw_loc)
    try:
        p_v = newton.CollisionPipeline(v_model, enable_rigid_soft_full_surface_contact=True)
    except TypeError:
        p_v = newton.CollisionPipeline(v_model)
    return s_v, p_v


def _deformable_surface(m: Any, cloth_particles: List[int], fluid_slices: List[Tuple[int, int]]) -> Any:
    """World-0 deformable surface triangles in local vertex ids (``None`` without one), oriented toward the initial
    continuum centre of mass."""
    import numpy as np  # noqa: PLC0415

    if not cloth_particles or getattr(m, "tri_indices", None) is None or len(m.tri_indices) == 0:
        return None
    tri_np = m.tri_indices.numpy().reshape(-1, 3).astype(np.int64)
    cloth_np = np.asarray(cloth_particles, dtype=np.int64)
    lookup = np.full(max(int(tri_np.max()), int(cloth_np.max())) + 1, -1, dtype=np.int64)
    lookup[cloth_np] = np.arange(cloth_np.shape[0], dtype=np.int64)
    local = lookup[tri_np]
    tri_arr = local[np.all(local >= 0, axis=1)].astype(np.int32)
    if tri_arr.shape[0] == 0:
        return None
    pq_np = m.particle_q.numpy()
    fluid_pts_list = [pq_np[int(s) : int(e)] for (s, e) in fluid_slices if int(e) > int(s)]
    if fluid_pts_list:
        cloth_pts0 = pq_np[cloth_np]
        fluid_com = np.concatenate(fluid_pts_list, axis=0).mean(axis=0)
        cloth_com = cloth_pts0.mean(axis=0)
        e1 = cloth_pts0[tri_arr[:, 1]] - cloth_pts0[tri_arr[:, 0]]
        e2 = cloth_pts0[tri_arr[:, 2]] - cloth_pts0[tri_arr[:, 0]]
        avg_n = np.cross(e1, e2).mean(axis=0)
        if float(np.dot(avg_n, fluid_com - cloth_com)) < 0.0:
            tri_arr = tri_arr[:, [0, 2, 1]].copy()
    return tri_arr


def instantiate_coupled_trimedia(engine: Any) -> Tuple[Any, Any]:
    """``SolverCoupledN`` over a rigid + cloth VBD domain (single-world view or batched cloth-only model) and MPM.

    The continuum takes the v1.1 boundary module of every continuum route (``mpm_builder.continuum_boundary_recipe``:
    swept wall push-back against the container walls and the liner, booked once on the bodies and on the liner vertices;
    thin-wall transfer mask; IDP for liquids) on a sparse grid padded by the transfer stencil only
    (``mpm_builder.halo_grid_recipe``; one batched x-shift build for B worlds); the coupling follows
    :func:`trimedia_coupling_recipe`, independent of the world count. Also runs cloth + continuum scenes without a
    dynamic body (no wrench buffers, no rigid-soft stiffness; the route the v1.1 Step 3 A/B adopted over the proxy).
    """
    import numpy as np  # noqa: PLC0415
    import newton  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    from newton._src.solvers.coupled import (  # noqa: PLC0415
        BatchedElasticDomainAdapter,
        ElasticDomainAdapter,
        MultiRateConfig,
        SolverCoupledN,
    )
    from newton._src.solvers.coupled.model_view import ModelView  # noqa: PLC0415

    m = engine.model
    md = engine.metadata
    desc = engine.descriptor
    pref = engine.preference
    extra = engine.extra
    nworld = max(1, int(md.num_worlds))
    n_total_p = int(getattr(m, "particle_count", 0) or 0)
    ppw = n_total_p // nworld if nworld > 1 else n_total_p

    if not md.deformables:
        raise ValueError("tri-media coupling requires a deformable entity")
    avg_def_mu = sum(float(df.mu) for df in md.deformables) / float(len(md.deformables))
    cloth_particles = sorted(
        p for df in md.deformables for p in range(int(df.particle_range[0]), int(df.particle_range[1]))
    )
    fluid_slices = [(int(fl.particle_range[0]), int(fl.particle_range[1])) for fl in md.fluids]
    n_cloth_w = int(max(cloth_particles) + 1) if cloth_particles else 0
    fluid_start = int(min(s for s, _ in fluid_slices)) if fluid_slices else n_cloth_w
    tri_arr = _deformable_surface(m, cloth_particles, fluid_slices)

    dx = mpm_builder.voxel_size_m(md, pref)
    tr = trimedia_coupling_recipe(md, desc, engine.plan, pref, dx)
    ts, cc = tr["timescales"], tr["coupling"]

    n_records = liner_contact_record_count(tri_arr, len(cloth_particles))
    sheet_area = liner_sheet_area_m2(m.particle_q.numpy()[cloth_particles], tri_arr) if tri_arr is not None else 0.0
    ke_soft = trimedia_contact_stiffness(
        md, pref, n_cloth_vertices=len(cloth_particles), n_contact_records=n_records, sheet_area_m2=sheet_area
    )
    extra["trimedia_contact_records"] = int(n_records)
    extra["trimedia_sheet_area_m2"] = round(float(sheet_area), 6)
    if ke_soft is not None:
        extra["trimedia_soft_contact_ke"] = round(ke_soft, 2)

    _apply_vbd_contact_materials(m, ke_soft, avg_def_mu)

    vc = vbd_recipe(md, pref)
    base_iters = int(vc["iterations"])
    dt_fast = float(pref.substep_dt_s) / float(cc["initial_substeps"])
    min_edge = 0.0
    if tri_arr is not None and len(tri_arr):
        cloth_pts = m.particle_q.numpy()[cloth_particles]
        edges = np.concatenate([tri_arr[:, [0, 1]], tri_arr[:, [1, 2]], tri_arr[:, [2, 0]]], axis=0)
        lengths = np.linalg.norm(cloth_pts[edges[:, 0]] - cloth_pts[edges[:, 1]], axis=1)
        lengths = lengths[lengths > 0.0]
        min_edge = float(np.min(lengths)) if lengths.size else 0.0
    wave_speed = trimedia_cloth_wave_speed(md)
    # Decoupled blocks: the particle block sweeps the cloth hop diameter (a support load crosses the sheet one edge
    # per colored sweep), the rigid block runs the recipe budget, the count a rigid body needs to settle its own block.
    # v1.3 P1.3 measured (ARC 9625232 / 9626207): the rigid block is the cost of the fast domain (c_wall ~ 3.4 + 0.145
    # per rigid + 0.005 per particle sweep in a draped-basin pour), while cutting the particle block to the stretch-wave
    # CFL leaves a spring-suspended basin 16-22 % low, so the stretch-wave budget is reported only.
    vbd_iters = trimedia_vbd_iterations(base_iters, tri_arr)
    wave_iters = trimedia_cloth_iterations(base_iters, wave_speed, dt_fast, min_edge)
    extra["trimedia_cloth_hop_diameter"] = int(trimedia_vbd_iterations(0, tri_arr))
    extra["trimedia_cloth_wave_hops"] = int(math.ceil(wave_speed * dt_fast / min_edge)) if min_edge > 0.0 else 0
    vbd_kw: Dict[str, Any] = {
        "iterations": vbd_iters,
        "soft_contact_damping_bidirectional": False,
        "rigid_soft_contact_use_log_barrier": False,
        "rigid_body_particle_contact_buffer_size": max(
            LC.TRIMEDIA_SOFT_CONTACT_BUFFER_MIN,
            LC.TRIMEDIA_SOFT_CONTACT_BUFFER_PER_PARTICLE * max(1, nworld * n_cloth_w),
        ),
        "tri_constitutive_model": "stvk",
        # AVBD particle-body contact duals: the multiplier carries the contact force across the rigid iterations, so
        # the rigid block at the recipe budget (below) still settles a spring-suspended basin (Phase 1.5 C, ARC
        # 9632218 / 9634367: a batched spring-suspended basin scored 76.0 without the duals, 100 with them)
        "soft_contact_avbd": True,
    }
    if vbd_iters > base_iters:
        vbd_kw["rigid_iterations"] = base_iters
    extra["trimedia_vbd_rigid_iterations"] = int(min(base_iters, vbd_iters))
    if bool(vc["particle_enable_self_contact"]):
        vbd_kw["particle_enable_self_contact"] = True
        vbd_kw["particle_self_contact_margin"] = float(vc["particle_self_contact_margin"])
        vbd_kw["particle_self_contact_gap"] = float(vc["particle_self_contact_gap"])

    if nworld == 1:
        # Zero-copy prefix-sliced view isolating cloth vertices [0:n_cloth_w] from MPM particles
        vbd_view = ModelView(m, "vbd")
        vbd_view.particle_count = n_cloth_w
        vbd_s, vbd_pipe = _make_trimedia_vbd_solver(vbd_view, vbd_kw)
        vbd_dom: Any = ElasticDomainAdapter(
            vbd_s,
            name="vbd_rigid_cloth",
            particle_count_limit=n_cloth_w,
            handles_rigid_bodies=True,
        )
        coupled_pipe: Any = vbd_pipe
    else:
        aux = md.aux_models.get("cloth_only_batched")
        if aux is None:
            raise ValueError("batched tri-media coupling requires metadata.aux_models['cloth_only_batched']")
        vbd_model = aux[0]
        # The cloth-only model was conditioned from a projection without the continuum: apply the suspended-container
        # plane rule of the full scene before its collision pipeline is built
        extra["trimedia_aux_planes_cleared"] = filter_suspended_container_planes_model(vbd_model, md)
        _apply_vbd_contact_materials(vbd_model, ke_soft, avg_def_mu)
        vbd_s, vbd_pipe = _make_trimedia_vbd_solver(vbd_model, vbd_kw)
        vbd_dom = BatchedElasticDomainAdapter(
            vbd_s,
            vbd_model,
            vbd_pipe,
            n_worlds=nworld,
            n_cloth_per_world=n_cloth_w,
            particles_per_world=ppw,
            name="batched_vbd_rigid_cloth",
            handles_rigid_bodies=True,
        )
        coupled_pipe = None
        extra["trimedia_batched_worlds"] = int(nworld)

    # ImplicitMPM: v1.1 boundary module, pressure budget with the catching body's added-mass ratio, stencil-halo grid
    recipe = mpm_builder.halo_grid_recipe(
        mpm_builder.continuum_boundary_recipe(
            md,
            mpm_builder.mpm_recipe(
                routing.continuum_projection(md),
                pref,
                engine.volume_recovery_time_s,
                desc=desc,
                mpm_stride=cc["mpm_stride"],
                z_ratio=ts["Z_b"],
            ),
        )
    )
    engine.mpm_recipe = recipe
    mc = mpm_builder.make_config(engine, recipe)
    if hasattr(mc, "rigidify_deformable_colliders"):
        mc.rigidify_deformable_colliders = bool(cc["rigidify_deformable_colliders"])
    if nworld > 1:
        if hasattr(mc, "separate_worlds"):
            mc.separate_worlds = True
        mc.max_active_cell_count = -1
    mpm_s = newton.solvers.SolverImplicitMPM(model=m, config=mc)

    collider_meshes: List[Any] = []
    collider_body_ids: List[Any] = []
    collider_margins: List[Any] = []
    collider_friction: List[Any] = []
    collider_particle_ids: List[Any] = []
    collider_world_ids: List[int] = []

    # (a) Deformable cloth mesh collider(s), one per world, faces of material thickness t / 2
    cloth_margin = trimedia_cloth_collider_margin_m(md)
    if tri_arr is not None:
        pq_np = m.particle_q.numpy()
        shared_tri_wp = wp.array(tri_arr.ravel(), dtype=wp.int32, device=m.device)
        # All worlds' cloth collider meshes view consecutive slices of one point / velocity allocation, so the MPM
        # solver synchronizes them with one launch per quantity and replays one graph of their BVH refits
        # (coalesced collider sync; same points / velocities as one allocation per world)
        n_v = len(cloth_particles)
        all_pids = [w * ppw + int(lc) for w in range(nworld) for lc in cloth_particles] if nworld > 1 else list(cloth_particles)
        pts_all = wp.array(pq_np[all_pids].astype(np.float32), dtype=wp.vec3, device=m.device)
        vel_all = wp.zeros(len(all_pids), dtype=wp.vec3, device=m.device)
        for w in range(nworld):
            w_pids = all_pids[w * n_v : (w + 1) * n_v]
            cloth_mesh = wp.Mesh(
                points=pts_all[w * n_v : (w + 1) * n_v],
                indices=shared_tri_wp,
                velocities=vel_all[w * n_v : (w + 1) * n_v],
            )
            collider_meshes.append(cloth_mesh)
            collider_body_ids.append(None)
            collider_margins.append(cloth_margin)
            collider_friction.append(float(avg_def_mu))
            collider_particle_ids.append(w_pids)
            collider_world_ids.append(int(w) if nworld > 1 else -1)

    # (b) Static shapes (body_id = -1) and (c) all dynamic bodies with particle-colliding shapes
    shape_body_np = m.shape_body.numpy() if getattr(m, "shape_body", None) is not None else np.zeros(0, dtype=np.int32)
    shape_flags_np = m.shape_flags.numpy() if getattr(m, "shape_flags", None) is not None else np.zeros(0, dtype=np.int32)
    shape_world_np = m.shape_world.numpy() if getattr(m, "shape_world", None) is not None else None
    body_world_np = m.body_world.numpy() if getattr(m, "body_world", None) is not None else None
    collide_p_flag = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    static_mask = (
        (shape_body_np == -1) & ((shape_flags_np & collide_p_flag) != 0)
        if len(shape_body_np) > 0
        else np.zeros(0, dtype=bool)
    )
    if len(static_mask) > 0 and bool(np.any(static_mask)):
        if nworld > 1 and shape_world_np is not None:
            for sw_id in sorted({int(x) for x in shape_world_np[static_mask]}):
                collider_meshes.append(None)
                collider_body_ids.append(-1)
                collider_margins.append(None)
                collider_friction.append(None)
                collider_particle_ids.append(None)
                collider_world_ids.append(sw_id)
        else:
            collider_meshes.append(None)
            collider_body_ids.append(-1)
            collider_margins.append(None)
            collider_friction.append(None)
            collider_particle_ids.append(None)
            collider_world_ids.append(-1)
    dyn_col_bodies = (
        {int(b_i) for b_i in shape_body_np[(shape_body_np >= 0) & ((shape_flags_np & collide_p_flag) != 0)]}
        if len(shape_body_np) > 0
        else set()
    )
    for bidx in sorted(dyn_col_bodies):
        collider_meshes.append(None)
        collider_body_ids.append(int(bidx))
        collider_margins.append(None)
        collider_friction.append(None)
        collider_particle_ids.append(None)
        bw_id = int(body_world_np[bidx]) if (nworld > 1 and body_world_np is not None and bidx < len(body_world_np)) else -1
        collider_world_ids.append(bw_id)

    if collider_body_ids:
        sc_kw_mpm: Dict[str, Any] = {
            "collider_meshes": collider_meshes,
            "collider_body_ids": collider_body_ids,
            "collider_margins": collider_margins,
            "collider_friction": collider_friction,
            "collider_particle_ids": collider_particle_ids,
        }
        if nworld > 1:
            sc_kw_mpm["collider_world_ids"] = collider_world_ids
        mpm_s.setup_collider(**sc_kw_mpm)
    # Liquid particles of every world (rest volumes m_p / rho_0) after the colliders: the IDP budget is re-derived
    mpm_builder.set_projection_particles(engine, mpm_s)
    mpm_builder.attach_inflow_emitters(engine, mpm_s)

    # Per-vertex relaxation of the kinematic liner (centre of the stable range of its lagged node-local iteration) from
    # its continuum share and active support contacts
    liner_share = liner_fluid_share_kg(ts, len(cloth_particles)) if cc["rigidify_deformable_colliders"] else 0.0
    cp = engine.plan.coupling
    cfg = MultiRateConfig(
        initial_substeps=cc["initial_substeps"],
        min_substeps=1,
        max_substeps=cc["max_substeps"],
        dynamic_multirate=cc["dynamic_multirate"],
        added_mass_omega=cc["added_mass_omega"],
        max_coupling_accel=cc["max_coupling_accel"],
        mpm_stride=cc["mpm_stride"],
        enable_fast_graph=True,
        coupling_tier="auto",
        impedance_ratio_Z=float(desc.impedance_ratio_Z),
        interface_dofs=int(desc.interface_dofs),
        timescale_ratio_T=float(desc.timescale_ratio_T),
        is_nonsmooth=True,
        extrap_beta=cc["extrap_beta"],
        robin_impedance_gain=float(cp.robin_impedance_gain),
        anderson_window=cc["anderson_window"],
        cloth_particle_count=n_cloth_w,
        fluid_particle_start=fluid_start,
        deformable_particle_ids=(np.arange(nworld)[:, None] * ppw + np.arange(n_cloth_w)[None, :]).reshape(-1).tolist(),
        particle_coupling_omega=cc["particle_coupling_omega"],
        particle_fluid_share_kg=liner_share,
        max_particle_coupling_accel=cc["max_particle_coupling_accel"],
        rewind_bodies=False,
        rewind_particles=False,
    )
    coupled = SolverCoupledN(
        m,
        mpm_solver=mpm_s,
        fast_domains=[vbd_dom],
        rigid_collision_pipeline=coupled_pipe,
        config=cfg,
    )
    extra["coupled_active_tier"] = str(coupled.active_tier)
    extra["trimedia_cloth_particles"] = int(n_cloth_w)
    extra["trimedia_fluid_start"] = int(fluid_start)
    extra["trimedia_particle_omega"] = round(float(cc["particle_coupling_omega"]), 6)
    # World-count invariant record of the derived policy (the probe hashes it across B)
    extra["trimedia_coupling"] = {
        **{k: cc[k] for k in sorted(cc)},
        "Z_b": round(float(ts["Z_b"]), 6),
        "Z_c": round(float(ts["Z_c"]), 6),
        "omega_c": round(float(ts["omega_c"]), 6),
        "liner_fluid_share_kg": float(liner_share),
        "omega_c_supported": round(
            liner_supported_relaxation(
                ts, liner_share, ke_soft, float(pref.substep_dt_s) / float(cc["initial_substeps"]), len(cloth_particles)
            ),
            6,
        ),
        "T": round(float(ts["T"]), 6),
        "v_ref_m_s": round(float(ts["v_ref_m_s"]), 6),
        "grid_padding": int(mc.grid_padding),
        "lazy_vdb_cache": bool(mc.lazy_vdb_cache),
        "exact_grid_reuse": bool(getattr(mc, "exact_grid_reuse", False)),
        "grid_active_points": bool(getattr(mc, "grid_active_points", False)),
        "mpm_tolerance": float(mc.tolerance),
        "mpm_max_iterations": int(mc.max_iterations),
        "vbd_iterations": int(vbd_iters),
        "vbd_rigid_iterations": int(min(base_iters, vbd_iters)),
        "vbd_wave_cfl_iterations": int(wave_iters),
        "cloth_collider_margin_m": float(cloth_margin),
        "soft_contact_ke": None if ke_soft is None else round(float(ke_soft), 6),
    }
    # The coordinator runs the cloth-domain collision pipeline internally (no engine-level pipeline).
    return coupled, None
