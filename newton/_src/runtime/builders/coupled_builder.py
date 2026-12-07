# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CoupledAssembler & TriMediaAssembler: ``SolverCoupledN`` stacks (rigid + MPM, rigid + cloth + MPM).

Also owns the legacy proxy route for cloth + MPM scenes without dynamic rigid bodies
(``SolverCoupledProxy``; registered in :mod:`legacy_calibration` as ``CLOTH_MPM_PROXY_ROUTE``, retired in 3.4)
and the suspended-container plane filter applied to tri-media builders. Recipes are pure Python;
``instantiate_*`` / ``filter_suspended_container_planes`` import Warp / Newton lazily.

The rigid + MPM coupling (``rigid_mpm_recipe``) is derived from one world's physics with one rule for every scene: the
added-mass relaxation ``omega = 1 / (1 + Z_b)`` and the MPM stride ``max(1, floor(T))`` of
:func:`multirate.coupling_timescales`, rigid sub-cycling from the Stage 3.1 CFL bound, no coupling-acceleration clamp.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from . import legacy_calibration as LC
from . import mpm_builder, multirate, rigid_builder, routing
from .elastic_builder import vbd_recipe

__all__ = [
    "filter_suspended_container_planes",
    "instantiate_coupled_cloth_mpm",
    "instantiate_coupled_rigid_mpm",
    "instantiate_coupled_trimedia",
    "rigid_mpm_recipe",
    "suspended_container_min_equilibrium_bottom_z",
    "trimedia_contact_stiffness",
    "trimedia_coupling_recipe",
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
            m_load += float(df.density_kg_m3) * lx * ly * max(LC.SUSPENDED_LOAD_THICKNESS_FLOOR_M, float(df.thickness_m))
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
        d = p.dims or {}
        lz = float((d.get("inner_size_m") or LC.SUSPENDED_DEFAULT_INNER_SIZE_M)[2])
        wt = float(d.get("wall_thickness_m", LC.SUSPENDED_DEFAULT_WALL_THICKNESS_M))
        z_in_init = float(p.pos[2]) if bool(d.get("origin_bottom", True)) else float(p.pos[2]) - 0.5 * lz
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
    }
    return {"timescales": ts, "cfl_k0": int(cfl["k0"]), "cfl_k_max": int(cfl["k_max"]), "coupling": coupling}


def trimedia_contact_stiffness(md: Any, pref: Any, *, n_cloth_w: int) -> Optional[float]:
    """Rigid-soft contact stiffness [N/m] keeping the alternating VBD sweep contractive (``None`` = keep defaults)."""
    dt_sub = float(pref.substep_dt_s or LC.DEFAULT_SUBSTEP_DT_S)
    dyn_masses = [p.resolved_mass_kg() for p in md.primitives if (not p.is_static) and p.resolved_mass_kg() > 0.0]
    ke_soft: Optional[float] = None
    if dyn_masses and n_cloth_w > 0:
        # Total rigid-soft contact Hessian stays O(2 m_rigid / dt^2) across ~2 n_cloth surface records per world
        h_inertial = min(dyn_masses) / max(LC.TRIMEDIA_DT2_FLOOR, dt_sub * dt_sub)
        ke_soft = float(
            min(
                LC.TRIMEDIA_SOFT_CONTACT_KE_MAX,
                max(
                    LC.TRIMEDIA_SOFT_CONTACT_KE_MIN,
                    LC.TRIMEDIA_SOFT_CONTACT_KE_GAIN * h_inertial / max(LC.TRIMEDIA_CONTACT_RECORDS_MIN, 2.0 * float(n_cloth_w)),
                ),
            )
        )
    return ke_soft


def trimedia_coupling_recipe(md: Any, *, cloth_am_ratio: float) -> Dict[str, Any]:
    """MPM stride and particle coupling relaxation for tri-media coupling from the fluid-to-cloth mass ratio."""
    nworld = max(1, int(md.num_worlds))
    if nworld == 1:
        mpm_stride = 1
        p_omega = float(min(LC.TRIMEDIA_OMEGA_MAX_SINGLE, max(LC.TRIMEDIA_OMEGA_MIN_SINGLE, LC.TRIMEDIA_OMEGA_GAIN_SINGLE / (1.0 + cloth_am_ratio))))
    else:
        mpm_stride = LC.TRIMEDIA_MPM_STRIDE_LARGE_BATCH if nworld >= LC.TRIMEDIA_LARGE_BATCH_WORLDS else LC.TRIMEDIA_MPM_STRIDE_BATCH
        p_omega = float(min(LC.TRIMEDIA_OMEGA_MAX_BATCH, max(LC.TRIMEDIA_OMEGA_MIN_BATCH, LC.TRIMEDIA_OMEGA_GAIN_BATCH / (1.0 + cloth_am_ratio))))
    return {"mpm_stride": mpm_stride, "particle_coupling_omega": p_omega}


# ---------------------------------------------------------------------------
# Builder conditioning
# ---------------------------------------------------------------------------


def filter_suspended_container_planes(builder: Any, md: Any) -> bool:
    """Clear particle collision on static horizontal planes that a spring-suspended container sinks through.

    A container hung from the world by a vertical spring already ignores world planes for rigid contact;
    when its loaded equilibrium sinks below a static plane, that plane would otherwise slice through the
    container interior and carry the cloth/fluid load away from the spring.
    """
    import newton  # noqa: PLC0415

    min_eq_bot = suspended_container_min_equilibrium_bottom_z(md)
    if min_eq_bot is None:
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
        if min_eq_bot < z_plane + LC.SUSPENDED_PLANE_CLEARANCE_M:
            builder.shape_flags[s_i] = int(builder.shape_flags[s_i]) & ~int(cp_flag)
            cleared = True
    return cleared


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
        **{k: cc[k] for k in ("initial_substeps", "max_substeps", "mpm_stride", "added_mass_omega", "dynamic_multirate")},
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


def instantiate_coupled_trimedia(engine: Any) -> Tuple[Any, Any]:
    """``SolverCoupledN`` over a rigid + cloth VBD domain (single-world view or batched cloth-only model) and MPM."""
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
    extra = engine.extra
    nworld = max(1, int(md.num_worlds))
    n_total_p = int(getattr(m, "particle_count", 0) or 0)
    ppw = n_total_p // nworld if nworld > 1 else n_total_p

    avg_def_mu = (
        sum(float(df.mu) for df in md.deformables) / float(len(md.deformables))
        if md.deformables
        else LC.TRIMEDIA_DEFAULT_CLOTH_MU
    )
    cloth_particles = sorted(
        p for df in md.deformables for p in range(int(df.particle_range[0]), int(df.particle_range[1]))
    )
    fluid_slices = [(int(fl.particle_range[0]), int(fl.particle_range[1])) for fl in md.fluids]
    n_cloth_w = int(max(cloth_particles) + 1) if cloth_particles else 0
    fluid_start = int(min(s for s, _ in fluid_slices)) if fluid_slices else n_cloth_w

    ke_soft = trimedia_contact_stiffness(md, engine.preference, n_cloth_w=n_cloth_w)
    if ke_soft is not None:
        extra["trimedia_soft_contact_ke"] = round(ke_soft, 2)

    _apply_vbd_contact_materials(m, ke_soft, avg_def_mu)

    vc = vbd_recipe(md, engine.preference)
    vbd_iters = max(LC.TRIMEDIA_VBD_MIN_ITERATIONS, int(vc["iterations"]))
    vbd_kw: Dict[str, Any] = {
        "iterations": vbd_iters,
        "soft_contact_damping_bidirectional": False,
        "rigid_soft_contact_use_log_barrier": False,
        "rigid_body_particle_contact_buffer_size": max(
            LC.TRIMEDIA_SOFT_CONTACT_BUFFER_MIN,
            LC.TRIMEDIA_SOFT_CONTACT_BUFFER_PER_PARTICLE * max(1, nworld * n_cloth_w),
        ),
        "tri_constitutive_model": "stvk",
    }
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

    # ImplicitMPM with deformable cloth mesh collider(s) + static shapes + dynamic rigid colliders
    recipe = mpm_builder.mpm_recipe(routing.continuum_projection(md), engine.preference, engine.volume_recovery_time_s)
    engine.mpm_recipe = recipe
    mc = mpm_builder.make_config(engine, recipe)
    mc.max_iterations = min(
        max(int(mc.max_iterations), LC.TRIMEDIA_MPM_MIN_ITERS_BATCH if nworld > 1 else LC.TRIMEDIA_MPM_MIN_ITERS_SINGLE),
        LC.TRIMEDIA_MPM_MAX_ITERS_BATCH if nworld > 1 else LC.TRIMEDIA_MPM_MAX_ITERS_SINGLE,
    )
    mc.tolerance = min(float(mc.tolerance), LC.TRIMEDIA_MPM_TOLERANCE_SINGLE if nworld == 1 else LC.TRIMEDIA_MPM_TOLERANCE_BATCH)
    if hasattr(mc, "rigidify_deformable_colliders"):
        mc.rigidify_deformable_colliders = True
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

    # (a) Deformable cloth mesh collider(s), oriented toward the initial continuum center of mass
    if cloth_particles and hasattr(m, "tri_indices") and m.tri_indices is not None and len(m.tri_indices) > 0:
        pq_np = m.particle_q.numpy()
        tri_np = m.tri_indices.numpy().reshape(-1, 3)
        loc = {int(p_i): i for i, p_i in enumerate(cloth_particles)}
        tri_local: List[List[int]] = []
        for t_row in tri_np:
            if all(int(q) in loc for q in t_row):
                tri_local.append([loc[int(t_row[0])], loc[int(t_row[1])], loc[int(t_row[2])]])
        if tri_local:
            cloth_pts0 = pq_np[cloth_particles].astype(np.float32, copy=True)
            tri_arr = np.asarray(tri_local, dtype=np.int32)
            fluid_pts_list = [pq_np[int(s) : int(e)] for (s, e) in fluid_slices if int(e) > int(s)]
            if fluid_pts_list:
                fluid_com = np.concatenate(fluid_pts_list, axis=0).mean(axis=0)
                cloth_com = cloth_pts0.mean(axis=0)
                e1 = cloth_pts0[tri_arr[:, 1]] - cloth_pts0[tri_arr[:, 0]]
                e2 = cloth_pts0[tri_arr[:, 2]] - cloth_pts0[tri_arr[:, 0]]
                avg_n = np.cross(e1, e2).mean(axis=0)
                if float(np.dot(avg_n, fluid_com - cloth_com)) < 0.0:
                    tri_arr = tri_arr[:, [0, 2, 1]].copy()
            shared_tri_wp = wp.array(tri_arr.ravel(), dtype=wp.int32, device=m.device)
            cloth_margin = float(max(LC.TRIMEDIA_CLOTH_COLLIDER_MARGIN_MIN_M, LC.TRIMEDIA_CLOTH_COLLIDER_MARGIN_VOXELS * float(mc.voxel_size)))
            for w in range(nworld):
                w_pids = [w * ppw + int(lc) for lc in cloth_particles] if nworld > 1 else cloth_particles
                cloth_pts_w = pq_np[w_pids].astype(np.float32, copy=True)
                cloth_mesh = wp.Mesh(
                    points=wp.array(cloth_pts_w, dtype=wp.vec3, device=m.device),
                    indices=shared_tri_wp,
                    velocities=wp.zeros(len(w_pids), dtype=wp.vec3, device=m.device),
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

    # Fluid-to-cloth added-mass ratio sizes the kinematic-collider force relaxation (stability cone)
    pmass_np = m.particle_mass.numpy() if getattr(m, "particle_mass", None) is not None else np.zeros(0, dtype=np.float32)
    cloth_mass_tot = float(pmass_np[cloth_particles].sum()) if (len(pmass_np) > 0 and cloth_particles) else 0.0
    fluid_mass_tot = (
        float(sum(float(pmass_np[int(s) : int(e)].sum()) for (s, e) in fluid_slices if int(e) > int(s)))
        if len(pmass_np) > 0
        else 0.0
    )
    cloth_am_ratio = fluid_mass_tot / max(LC.TRIMEDIA_MASS_FLOOR_KG, cloth_mass_tot) if cloth_mass_tot > 0.0 else 1.0
    tr = trimedia_coupling_recipe(md, cloth_am_ratio=cloth_am_ratio)

    cp = engine.plan.coupling
    cfg = MultiRateConfig(
        initial_substeps=1,
        min_substeps=1,
        max_substeps=LC.TRIMEDIA_MAX_SUBSTEPS,
        dynamic_multirate=False,
        added_mass_omega=LC.TRIMEDIA_ADDED_MASS_OMEGA,
        max_coupling_accel=LC.TRIMEDIA_MAX_COUPLING_ACCEL,
        mpm_stride=tr["mpm_stride"],
        enable_fast_graph=True,
        coupling_tier="auto",
        impedance_ratio_Z=float(desc.impedance_ratio_Z),
        interface_dofs=int(desc.interface_dofs),
        timescale_ratio_T=float(desc.timescale_ratio_T),
        is_nonsmooth=True,
        extrap_beta=LC.TRIMEDIA_EXTRAP_BETA,
        robin_impedance_gain=float(cp.robin_impedance_gain),
        anderson_window=LC.TRIMEDIA_ANDERSON_WINDOW,
        cloth_particle_count=n_cloth_w if nworld == 1 else n_total_p,
        fluid_particle_start=fluid_start if nworld == 1 else 0,
        particle_coupling_omega=tr["particle_coupling_omega"],
        max_particle_coupling_accel=LC.TRIMEDIA_MAX_PARTICLE_COUPLING_ACCEL,
        project_mpm_outside=True,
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
    extra["trimedia_cloth_am_ratio"] = round(cloth_am_ratio, 3)
    extra["trimedia_particle_omega"] = round(tr["particle_coupling_omega"], 4)
    # The coordinator runs the cloth-domain collision pipeline internally (no engine-level pipeline).
    return coupled, None


def instantiate_coupled_cloth_mpm(engine: Any) -> Tuple[Any, Any]:
    """Legacy proxy route (``LC.CLOTH_MPM_PROXY_ROUTE``): ``SolverCoupledProxy`` over ``SolverVBD`` + ``SolverImplicitMPM``."""
    import newton  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415
    from newton.solvers.experimental.coupled import SolverCoupledProxy  # noqa: PLC0415

    m = engine.model
    md = engine.metadata
    recipe = mpm_builder.mpm_recipe(md, engine.preference, engine.volume_recovery_time_s)
    engine.mpm_recipe = recipe
    mc = mpm_builder.make_config(engine, recipe)
    vc = vbd_recipe(md, engine.preference)
    max_iters = max(1, int(engine.preference.max_iters))
    proxy_iters = max(1, min(LC.PROXY_MAX_ITERATIONS, max_iters // LC.PROXY_BUDGET_ITERS_PER_ITERATION))
    cloth_particles = [p for df in md.deformables for p in range(int(df.particle_range[0]), int(df.particle_range[1]))]
    mpm_particles = [p for fl in md.fluids for p in range(int(fl.particle_range[0]), int(fl.particle_range[1]))]
    solver = SolverCoupledProxy(
        model=m,
        entries=[
            SolverCoupledProxy.Entry(
                name="vbd",
                solver=lambda v: newton.solvers.SolverVBD(model=v, iterations=vc["iterations"]),
                particles=cloth_particles,
            ),
            SolverCoupledProxy.Entry(
                name="mpm",
                solver=lambda v: newton.solvers.SolverImplicitMPM(model=v, config=mc),
                particles=mpm_particles,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="vbd",
                    destination="mpm",
                    particles=cloth_particles,
                    proxy_particles=cloth_particles,
                    mass_scale=LC.PROXY_CLOTH_MASS_SCALE,
                    mode="lagged",
                )
            ],
            iterations=proxy_iters,
        ),
    )
    # Deformable mesh collider on the MPM entry
    if hasattr(m, "tri_indices") and m.tri_indices is not None and len(m.tri_indices) > 0:
        tri = m.tri_indices.numpy().reshape(-1, 3)
        loc = {p_i: i for i, p_i in enumerate(cloth_particles)}
        idx = [loc[int(pp)] for t_ in tri if all(int(qq) in loc for qq in t_) for pp in t_]
        if idx:
            mesh = wp.Mesh(
                points=wp.array(m.particle_q.numpy()[cloth_particles], dtype=wp.vec3),
                indices=wp.array(idx, dtype=wp.int32),
                velocities=wp.zeros(len(cloth_particles), dtype=wp.vec3),
            )
            solver.solver("mpm").setup_collider(
                collider_meshes=[mesh, None],
                collider_body_ids=[None, -1],
                collider_margins=[LC.PROXY_CLOTH_COLLIDER_MARGIN_M, None],
                collider_friction=[LC.PROXY_CLOTH_COLLIDER_FRICTION, LC.PROXY_STATIC_COLLIDER_FRICTION],
                collider_particle_ids=[cloth_particles, None],
                model=solver.view("mpm"),
            )
    pipe = newton.CollisionPipeline(m)
    return solver, pipe
