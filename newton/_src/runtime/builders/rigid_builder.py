# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""RigidAssembler: ``SolverSteel`` + ``CollisionPipeline`` (with an internal ``SolverMuJoCo`` fallback).

Recipes (``*_recipe``, ``rigid_cfl_substeps``, ``rigid_contact_gap_m``) are pure Python. The
``instantiate_*`` functions, the explicit spring kernel, contact extraction and observable polling import
Warp / Newton lazily. All numeric conditioning constants live in :mod:`legacy_calibration`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from . import legacy_calibration as LC

__all__ = [
    "configure_mujoco_guards",
    "contact_growth_target",
    "instantiate_mujoco",
    "instantiate_steel",
    "launch_device_springs",
    "mujoco_extract_contacts",
    "mujoco_poll",
    "mujoco_recipe",
    "pack_device_springs",
    "prepare_steel_builder",
    "resized_free_body_constraint_max",
    "rigid_cfl_substeps",
    "rigid_contact_gap_m",
    "steel_extract_contacts",
    "steel_poll",
    "steel_recipe",
]


# ---------------------------------------------------------------------------
# Pure recipes
# ---------------------------------------------------------------------------


def rigid_cfl_substeps(md: Any, dt: float) -> int:
    """Internal CFL sub-substep factor for ballistic impacts against thin obstacles (``1`` = none).

    When an initial dynamic body velocity displaces a body by more than a fraction of its smallest
    half-extent within one substep, subdivides ``dt`` so the per-sub-substep sweep stays below a
    bounded fraction of that half-extent.
    """
    if dt <= 0.0 or int(md.num_worlds) > 1:
        return 1
    dyn = [p for p in md.primitives if not p.is_static]
    if not dyn:
        return 1
    v_max = 0.0
    min_r = LC.CFL_MIN_RADIUS_SENTINEL_M
    for p in dyn:
        v = p.vel or (0.0, 0.0, 0.0)
        spd = math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)
        if spd > v_max:
            v_max = spd
        ext = p.char_extents()
        r_char = 0.5 * min(float(ext[0]), float(ext[1]), float(ext[2]))
        if r_char > LC.CFL_MIN_RADIUS_EPS_M and r_char < min_r:
            min_r = r_char
    if v_max <= LC.CFL_MIN_SPEED_M_S or min_r >= LC.CFL_RADIUS_UNSET_THRESHOLD_M:
        return 1
    disp = v_max * float(dt)
    if disp <= LC.CFL_TRIGGER_DISP_FRACTION * min_r:
        return 1
    target_disp = min(LC.CFL_TARGET_DISP_FRACTION * min_r, LC.CFL_TARGET_DISP_MAX_M)
    return max(2, min(LC.CFL_MAX_SUBSTEPS, int(math.ceil(disp / max(target_disp, LC.CFL_TARGET_DISP_FLOOR_M)))))


def rigid_contact_gap_m(md: Any, dt: Optional[float] = None) -> float:
    """Per-shape narrow-phase detection gap [m] from the minimum dynamic body extent.

    Tightens the gap further for high-speed ballistic impacts against thin static slabs.
    """
    dyn = [p for p in md.primitives if not p.is_static]
    if not dyn:
        return LC.RIGID_GAP_MAX_M
    min_dim = min(min(p.char_extents()) for p in dyn)
    base_gap = float(min(LC.RIGID_GAP_MAX_M, max(LC.RIGID_GAP_MIN_M, LC.RIGID_GAP_EXTENT_FRACTION * min_dim)))
    eff_dt = float(dt) if (dt is not None and dt > 0.0) else LC.RIGID_GAP_DEFAULT_DT_S
    if rigid_cfl_substeps(md, eff_dt) > 1:
        static_slab_thicks = [min(p.char_extents()) for p in md.primitives if p.is_static and p.kind == "box"]
        if static_slab_thicks:
            min_t = min(static_slab_thicks)
            if min_t <= LC.RIGID_THIN_SLAB_MAX_THICKNESS_M:
                return float(
                    min(LC.RIGID_THIN_SLAB_GAP_MAX_M, max(LC.RIGID_THIN_SLAB_GAP_MIN_M, LC.RIGID_THIN_SLAB_GAP_FRACTION * min_t))
                )
        return float(min(base_gap, LC.RIGID_CFL_GAP_MAX_M))
    return base_gap


def steel_recipe(
    md: Any,
    desc: Any,
    plan: Any,
    pref: Any,
    *,
    masked_bodies: int,
    articulation_count: int,
) -> Dict[str, Any]:
    """``SolverSteel`` iteration, capacity, gating and determinism configuration."""
    nworld = max(1, int(md.num_worlds))
    iters_scale = float(pref.iteration_scale)
    is_dense_pile = (
        desc.packing_fraction >= LC.STEEL_DENSE_PILE_PACKING_FRACTION
        and desc.num_dynamic_bodies >= LC.STEEL_DENSE_PILE_MIN_BODIES
    )
    base_iters = LC.STEEL_DENSE_PILE_ITERATIONS if is_dense_pile else LC.STEEL_BASE_ITERATIONS
    iterations = max(base_iters, int(round(base_iters * iters_scale)))
    has_limits = any(j.limits is not None for j in md.joints)
    has_jfric = any(float(j.frictionloss) > 0.0 for j in md.joints)
    n_jnt = len(md.joints)
    art_max = max(
        LC.STEEL_ARTICULATION_ROWS_MIN,
        min(LC.STEEL_ARTICULATION_ROWS_MAX, n_jnt * LC.STEEL_ARTICULATION_ROWS_PER_JOINT + LC.STEEL_ARTICULATION_ROWS_MIN),
    )

    dt_cur = float(pref.substep_dt_s)
    cfl_substeps = rigid_cfl_substeps(md, dt_cur)
    gap_m = rigid_contact_gap_m(md, dt=dt_cur)
    gap_gate = (
        float(min(LC.STEEL_CONTACT_GAP_GATE_M, max(LC.STEEL_CONTACT_GAP_GATE_MIN_M, LC.STEEL_CONTACT_GAP_GATE_FACTOR * gap_m)))
        if cfl_substeps > 1
        else LC.STEEL_CONTACT_GAP_GATE_M
    )

    cap_ov = pref.capacity_override or {}
    capacity_override_initial: Optional[int] = None
    governor_cap: Optional[int] = None
    if cap_ov.get("max_contacts") is not None:
        contact_max = max(1, int(cap_ov["max_contacts"]))
        capacity_override_initial = contact_max
        governor_cap = contact_max
        # Bound SMEM free-body row capacity by the scene estimate so oversized overrides stay in fast SMEM PGS.
        plan_fb_max = max(LC.STEEL_FB_MAX_MIN, int(plan.buffers.free_body_constraint_max))
        fb_max = min(max(LC.STEEL_FB_MAX_OVERRIDE_MIN, int(contact_max) * LC.STEEL_ROWS_PER_CONTACT), plan_fb_max)
    elif masked_bodies > 0 and nworld > 1:
        # Size contact and SMEM row buffers to the active (unmasked) dynamic bodies
        n_dyn_per_w = max(1, int(desc.num_dynamic_bodies))
        n_active_tot = max(1, nworld * n_dyn_per_w - masked_bodies)
        contact_max = max(
            LC.STEEL_ACTIVE_CONTACT_MAX_MIN,
            int(math.ceil(LC.STEEL_ACTIVE_CONTACT_SAFETY * LC.STEEL_ACTIVE_CONTACTS_PER_BODY * n_active_tot)),
        )
        fb_max = max(
            LC.STEEL_FB_MAX_MIN,
            int(LC.STEEL_ROWS_PER_CONTACT * max(LC.STEEL_ACTIVE_ROWS_MIN, LC.STEEL_ACTIVE_ROWS_PER_BODY * n_dyn_per_w)),
        )
        governor_cap = contact_max
    else:
        contact_max = int(plan.buffers.rigid_contact_max)
        fb_max = int(plan.buffers.free_body_constraint_max)

    req_det_explicit = bool(pref.require_determinism)
    # Large batched scenes without explicit determinism enable passive-island sleeping.
    use_sleeping = bool(
        (nworld >= LC.STEEL_SLEEPING_MIN_WORLDS)
        and (not req_det_explicit)
        and (n_jnt == 0)
        and (int(articulation_count or 0) > 0)
    )
    det_flag = bool(plan.preconditioner.rigid_deterministic_sort) and (not use_sleeping)
    use_ec = plan.preconditioner.rigid_pgs_mode != "parallel_global_jacobi"
    return {
        "iterations": iterations,
        "has_limits": has_limits,
        "has_jfric": has_jfric,
        "art_max": art_max,
        "deterministic": det_flag,
        "use_edge_colored_pgs": use_ec,
        "nworld": nworld,
        "contact_max": contact_max,
        "fb_max": fb_max,
        "contact_gap_gate": gap_gate,
        "enable_sleeping": use_sleeping,
        "cfl_substeps": cfl_substeps,
        "capacity_override_initial": capacity_override_initial,
        "governor_cap": governor_cap,
    }


def resized_free_body_constraint_max(new_contact_max: int, nworld: int) -> int:
    """Free-body SMEM row capacity matching a resized contact capacity."""
    per_world = max(LC.STEEL_PER_WORLD_CONTACTS_MIN, int(math.ceil(new_contact_max / float(max(1, nworld)))))
    return max(LC.STEEL_FB_MAX_MIN, min(LC.STEEL_FB_MAX_MAX, int(LC.STEEL_ROWS_PER_CONTACT * per_world)))


def contact_growth_target(resize_to: Optional[int], raw_ncon: int, rc_max: int) -> int:
    """New contact capacity after a watermark crossing (governor request or geometric growth)."""
    return max(
        int(resize_to or 0),
        int(math.ceil(raw_ncon * LC.CONTACT_GROWTH_FACTOR)) + LC.CONTACT_GROWTH_PAD,
        int(math.ceil(rc_max * LC.CONTACT_GROWTH_FACTOR)),
    )


def mujoco_recipe(md: Any, pref: Any, *, use_mujoco_contacts: bool) -> Dict[str, Any]:
    """``SolverMuJoCo`` iteration and contact/constraint capacity configuration."""
    max_iters = max(1, int(pref.max_iters))
    n_rigid = len(md.primitives)
    nworld = max(1, int(md.num_worlds))
    co = pref.capacity_override or {}
    cap_max_contacts = max(1, int(co["max_contacts"])) if co.get("max_contacts") is not None else None
    cap_scale = max(1.0, float(pref.capacity_scale))
    rows = LC.MUJOCO_CONSTRAINTS_PER_CONTACT
    if nworld == 1:
        base_cap_ceil = LC.MUJOCO_NCONMAX_CEIL_LARGE_N if n_rigid > LC.MUJOCO_LARGE_N_BODIES else LC.MUJOCO_NCONMAX_CEIL
        default_nconmax = min(base_cap_ceil, max(LC.MUJOCO_NCONMAX_MIN, LC.MUJOCO_CONTACTS_PER_BODY * max(1, n_rigid)))
        default_njmax = min(rows * base_cap_ceil, max(LC.MUJOCO_NJMAX_MIN, rows * default_nconmax))
    else:
        default_nconmax = max(LC.MUJOCO_NCONMAX_MIN_BATCHED, LC.MUJOCO_CONTACTS_PER_BODY_BATCHED * max(1, n_rigid))
        default_njmax = max(LC.MUJOCO_NJMAX_MIN_BATCHED, rows * default_nconmax)
    if cap_max_contacts is not None:
        nconmax = cap_max_contacts
        njmax = max(rows * nconmax, int(co.get("max_constraints", rows * nconmax)))
    elif cap_scale > 1.0:
        nconmax = min(LC.MUJOCO_NCONMAX_SCALED_CEIL, max(1, int(round(default_nconmax * cap_scale))))
        njmax = min(LC.MUJOCO_NJMAX_SCALED_CEIL, max(rows * nconmax, int(round(default_njmax * cap_scale))))
    else:
        nconmax = int(co.get("nconmax", default_nconmax))
        njmax = int(co.get("njmax", max(default_njmax, rows * nconmax)))
    return {
        "iterations": max_iters,
        "ls_iterations": max(LC.MUJOCO_LS_ITERATIONS_MIN, max_iters * LC.MUJOCO_LS_ITERATIONS_FACTOR),
        "use_mujoco_contacts": bool(use_mujoco_contacts),
        "njmax": njmax,
        "nconmax": nconmax,
    }


# ---------------------------------------------------------------------------
# Model conditioning (pre-finalize builder hooks and post-finalize material population)
# ---------------------------------------------------------------------------


def prepare_steel_builder(builder: Any, md: Any, pref: Any) -> None:
    """Apply the physical detection gap and register ``SolverSteel`` custom attributes on a builder."""
    import newton  # noqa: PLC0415

    rigid_gap_m = rigid_contact_gap_m(md, dt=float(pref.substep_dt_s))
    if hasattr(builder, "rigid_gap"):
        builder.rigid_gap = rigid_gap_m
    if hasattr(builder, "shape_gap") and isinstance(builder.shape_gap, list):
        builder.shape_gap = [min(float(g), rigid_gap_m) for g in builder.shape_gap]
    try:
        newton.solvers.SolverSteel.register_custom_attributes(builder)
    except Exception:
        pass


def populate_shape_restitution(model: Any, md: Any, extra: Dict[str, Any]) -> None:
    """Copy authored per-body restitution onto ``model.shape_material_restitution``."""
    rest_wp = getattr(model, "shape_material_restitution", None)
    shape_body_wp = getattr(model, "shape_body", None)
    if rest_wp is None or shape_body_wp is None:
        return
    try:
        rest_np = rest_wp.numpy().copy()
        sb_np = shape_body_wp.numpy()
        rest_by_body = {int(p.body_index): float(p.restitution) for p in md.primitives if int(p.body_index) >= 0}
        static_prims = [p for p in md.primitives if p.is_static]
        default_static_rest = (
            max((float(p.restitution) for p in static_prims), default=0.0) if static_prims else 0.0
        )
        bpw = max(1, int(md.bodies_per_world))
        dirty = False
        for s_i in range(len(rest_np)):
            b_i = int(sb_np[s_i]) if s_i < len(sb_np) else -1
            if b_i >= 0:
                r = rest_by_body.get(b_i % bpw)
                val = float(r) if r is not None else 0.0
            else:
                val = default_static_rest
            if abs(float(rest_np[s_i]) - val) > LC.RESTITUTION_ASSIGN_TOL:
                rest_np[s_i] = val
                dirty = True
        if dirty:
            rest_wp.assign(rest_np)
    except Exception as exc:
        extra["restitution_assign_warning"] = str(exc)[:180]


def mask_padding_bodies(model: Any, md: Any, extra: Dict[str, Any]) -> int:
    """Mark legacy parked batch padding bodies kinematic + non-colliding (Phase-1 carry-over).

    Returns:
        Number of masked bodies.
    """
    import newton  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    nworld = max(1, int(md.num_worlds))
    if not (
        LC.LEGACY_PADDING_BODY_MASKING
        and md.legacy_padding_bodies
        and nworld > 1
        and getattr(model, "body_flags", None) is not None
        and getattr(model, "shape_flags", None) is not None
        and getattr(model, "shape_body", None) is not None
    ):
        return 0
    try:
        bf_np = model.body_flags.numpy().copy()
        kin_bit = int(newton.BodyFlags.KINEMATIC)
        parked_global_mask = np.zeros(len(bf_np), dtype=bool)
        for gb in md.legacy_padding_bodies:
            gb = int(gb)
            if 0 <= gb < len(bf_np):
                bf_np[gb] = int(bf_np[gb]) | kin_bit
                parked_global_mask[gb] = True
        model.body_flags.assign(bf_np)

        sf_np = model.shape_flags.numpy().copy()
        sb_np = model.shape_body.numpy()
        col_bit = int(newton.ShapeFlags.COLLIDE_SHAPES)
        n_masked_shapes = 0
        for sh_i in range(len(sf_np)):
            gb = int(sb_np[sh_i])
            if 0 <= gb < len(parked_global_mask) and parked_global_mask[gb]:
                sf_np[sh_i] = int(sf_np[sh_i]) & (~col_bit)
                n_masked_shapes += 1
        if n_masked_shapes > 0:
            model.shape_flags.assign(sf_np)
            scp = getattr(model, "shape_contact_pairs", None)
            if scp is not None and len(scp) > 0:
                pairs_np = scp.numpy().reshape(-1, 2)
                keep_p = (sf_np[pairs_np[:, 0]] & col_bit) != 0
                keep_p &= (sf_np[pairs_np[:, 1]] & col_bit) != 0
                kept_pairs = np.ascontiguousarray(pairs_np[keep_p], dtype=np.int32)
                model.shape_contact_pairs = wp.array(kept_pairs, dtype=wp.vec2i, device=model.device)
                extra["het_batch_kept_contact_pairs"] = int(len(kept_pairs))
        masked = int(parked_global_mask.sum())
        extra["het_batch_masked_padding_bodies"] = masked
        extra["het_batch_masked_padding_shapes"] = int(n_masked_shapes)
        return masked
    except Exception as exc:
        extra["het_batch_mask_warning"] = str(exc)[:180]
        return 0


# ---------------------------------------------------------------------------
# Solver instantiation
# ---------------------------------------------------------------------------


def build_steel_pipeline_and_solver(model: Any, cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    """Construct a synchronized ``CollisionPipeline`` + ``SolverSteel`` for the given capacity."""
    import newton  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    contact_max = int(cfg["contact_max"])
    deterministic = bool(cfg["deterministic"])
    model.rigid_contact_max = int(contact_max)
    pipe_kw: Dict[str, Any] = {
        "soft_contact_max": 0,
        "rigid_contact_max": int(contact_max),
        "deterministic": bool(deterministic),
    }
    try:
        pipe = newton.CollisionPipeline(model, **pipe_kw)
    except TypeError:
        pipe_kw.pop("deterministic", None)
        try:
            pipe = newton.CollisionPipeline(model, **pipe_kw)
        except TypeError:
            pipe_kw.pop("soft_contact_max", None)
            pipe = newton.CollisionPipeline(model, **pipe_kw)

    det_mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
    steel_kw: Dict[str, Any] = {
        "iterations": int(cfg["iterations"]),
        "enable_joint_limits": bool(cfg["has_limits"]),
        "enable_joint_friction": bool(cfg["has_jfric"]),
        "free_body_constraint_max": int(cfg["fb_max"]),
        "articulation_constraint_max": int(cfg["art_max"]),
        "enable_restitution": True,
        "restitution_velocity_threshold": LC.STEEL_RESTITUTION_VELOCITY_THRESHOLD_M_S,
        "contact_gap_gate": float(cfg.get("contact_gap_gate", LC.STEEL_CONTACT_GAP_GATE_M)),
        "deterministic": det_mode,
        "use_edge_colored_pgs": bool(cfg["use_edge_colored_pgs"]),
        "edge_colored_max_colors": LC.STEEL_EDGE_COLORED_MAX_COLORS,
    }
    if bool(cfg.get("enable_sleeping", False)):
        steel_kw["enable_sleeping"] = True
        steel_kw["sleep_skip_constraints"] = True
        steel_kw["sleep_quiet_time"] = float(LC.STEEL_SLEEP_QUIET_TIME_S)
    try:
        solver = newton.solvers.SolverSteel(model, **steel_kw)
    except (TypeError, ValueError, NotImplementedError):
        steel_kw.pop("enable_sleeping", None)
        steel_kw.pop("sleep_skip_constraints", None)
        steel_kw.pop("sleep_quiet_time", None)
        try:
            solver = newton.solvers.SolverSteel(model, **steel_kw)
        except TypeError:
            steel_kw.pop("use_edge_colored_pgs", None)
            steel_kw.pop("edge_colored_max_colors", None)
            solver = newton.solvers.SolverSteel(model, **steel_kw)
    if hasattr(solver, "_refresh_shape_materials"):
        solver._refresh_shape_materials()
    return solver, pipe


def instantiate_steel(engine: Any) -> Optional[Tuple[Any, Any]]:
    """Build ``SolverSteel`` + pipeline; returns ``None`` when the joint topology needs the MuJoCo fallback."""
    m = engine.model
    md = engine.metadata
    extra = engine.extra
    populate_shape_restitution(m, md, extra)
    steel_ns = getattr(m, "steel", None)
    if steel_ns is not None:
        ad = getattr(steel_ns, "rigid_body_angular_damping", None)
        if ad is not None:
            try:
                ad.zero_()
            except Exception:
                pass

    # Mask parked padding slots BEFORE constructing the pipeline / solver (no bogus pairs or rows).
    masked = mask_padding_bodies(m, md, extra)

    cfg = steel_recipe(
        md,
        engine.descriptor,
        engine.plan,
        engine.preference,
        masked_bodies=masked,
        articulation_count=int(getattr(m, "articulation_count", 0) or 0),
    )
    engine.steel_cfl_substeps = int(cfg["cfl_substeps"])
    if engine.steel_cfl_substeps > 1:
        extra["steel_cfl_substeps"] = int(engine.steel_cfl_substeps)
        extra["steel_contact_gap_gate"] = round(cfg["contact_gap_gate"], 6)
    if cfg["capacity_override_initial"] is not None:
        engine.capacity_override_initial = int(cfg["capacity_override_initial"])
    if cfg["governor_cap"] is not None:
        engine.governor.current_contact_cap = int(cfg["governor_cap"])
    if cfg["capacity_override_initial"] is not None:
        extra["effective_rigid_contact_max"] = int(cfg["contact_max"])
    if cfg["enable_sleeping"]:
        extra["steel_enable_sleeping"] = True
    engine.steel_cfg = {
        k: cfg[k]
        for k in (
            "iterations",
            "has_limits",
            "has_jfric",
            "art_max",
            "deterministic",
            "use_edge_colored_pgs",
            "nworld",
            "contact_max",
            "fb_max",
            "contact_gap_gate",
            "enable_sleeping",
        )
    }
    try:
        return build_steel_pipeline_and_solver(m, engine.steel_cfg)
    except (NotImplementedError, ValueError):
        return None


def configure_mujoco_guards(solver: Any) -> Any:
    """Suppress MuJoCo Warp overflow logging and set ``geom_condim = 1`` on frictionless geoms."""
    import numpy as np  # noqa: PLC0415

    mjw_model = getattr(solver, "mjw_model", None)
    if mjw_model is not None and hasattr(getattr(mjw_model, "opt", None), "warn_overflow"):
        try:
            mjw_model.opt.warn_overflow = 0
        except Exception:
            pass
    if mjw_model is not None:
        gf_wp = getattr(mjw_model, "geom_friction", None)
        gc_wp = getattr(mjw_model, "geom_condim", None)
        if gf_wp is not None and gc_wp is not None:
            try:
                gf_np = gf_wp.numpy()
                gc_np = gc_wp.numpy().copy()
                mu_slide = gf_np[..., 0]
                if mu_slide.ndim > gc_np.ndim:
                    mu_slide = mu_slide.max(axis=0)
                zero_mu = mu_slide <= LC.MUJOCO_FRICTIONLESS_MU
                if bool(np.any(zero_mu)):
                    gc_np[zero_mu] = 1
                    gc_wp.assign(gc_np)
            except Exception:
                pass
    return solver


def _apply_joint_limit_solref(solver: Any, md: Any) -> None:
    mjw_model = getattr(solver, "mjw_model", None)
    limited = sorted(
        (j for j in md.joints if j.limit_solref is not None),
        key=lambda j: int(j.limit_solref_order),
    )
    if mjw_model is None or not limited:
        return
    jnt_sr_wp = getattr(mjw_model, "jnt_solref", None)
    jnt_si_wp = getattr(mjw_model, "jnt_solimp", None)
    if jnt_sr_wp is None:
        return
    try:
        sr_np = jnt_sr_wp.numpy().copy()
        si_np = jnt_si_wp.numpy().copy() if jnt_si_wp is not None else None
        jnt_rng = getattr(mjw_model, "jnt_range", None)
        rng_np = jnt_rng.numpy() if jnt_rng is not None else None
        jnt_lim = getattr(mjw_model, "jnt_limited", None)
        lim_np = jnt_lim.numpy() if jnt_lim is not None else None
        jnt_dof = getattr(mjw_model, "jnt_dofadr", None)
        dof_np = jnt_dof.numpy() if jnt_dof is not None else None
        njnt = int(sr_np.shape[-2]) if sr_np.ndim >= 2 else 0
        dirty_sr = False
        dirty_si = False
        for jnt_s in limited:
            tc_v, zeta_v = jnt_s.limit_solref
            if jnt_s.limits is None:
                continue
            lo_t, hi_t = float(jnt_s.limits[0]), float(jnt_s.limits[1])
            rest_t = float(jnt_s.restitution)
            dof_t = int(jnt_s.dof_index) if int(jnt_s.dof_index) >= 0 else None
            matched_mj: List[int] = []
            for mj_j in range(njnt):
                is_lim = True
                if lim_np is not None:
                    l_val = lim_np[0, mj_j] if lim_np.ndim >= 2 else lim_np[mj_j]
                    is_lim = bool(l_val)
                if not is_lim:
                    continue
                if rng_np is not None:
                    r_v = rng_np[0, mj_j] if rng_np.ndim >= 3 else rng_np[mj_j]
                    if abs(float(r_v[0]) - lo_t) < LC.MUJOCO_LIMIT_MATCH_TOL and abs(float(r_v[1]) - hi_t) < LC.MUJOCO_LIMIT_MATCH_TOL:
                        matched_mj.append(mj_j)
                        continue
                if dof_np is not None and dof_t is not None:
                    d_v = int(dof_np[0, mj_j] if dof_np.ndim >= 2 else dof_np[mj_j])
                    if d_v == int(dof_t):
                        matched_mj.append(mj_j)
            for mj_j in matched_mj:
                sr_np[..., mj_j, 0] = float(tc_v)
                sr_np[..., mj_j, 1] = float(zeta_v)
                dirty_sr = True
                if si_np is not None and rest_t > LC.MUJOCO_LIMIT_RESTITUTION_MIN and si_np.shape[-1] >= len(LC.MUJOCO_LIMIT_SOLIMP):
                    si_np[..., mj_j, : len(LC.MUJOCO_LIMIT_SOLIMP)] = list(LC.MUJOCO_LIMIT_SOLIMP)
                    dirty_si = True
        if dirty_sr:
            jnt_sr_wp.assign(sr_np)
        if dirty_si and jnt_si_wp is not None and si_np is not None:
            jnt_si_wp.assign(si_np)
    except Exception:
        pass


def instantiate_mujoco(engine: Any) -> Tuple[Any, Any]:
    """Build ``SolverMuJoCo`` (MuJoCo contacts) for joint topologies ``SolverSteel`` does not implement."""
    import newton  # noqa: PLC0415

    m = engine.model
    mjc = mujoco_recipe(engine.metadata, engine.preference, use_mujoco_contacts=True)
    engine.mujoco_cfg = mjc
    solver = newton.solvers.SolverMuJoCo(
        m,
        iterations=mjc["iterations"],
        ls_iterations=mjc["ls_iterations"],
        use_mujoco_contacts=mjc["use_mujoco_contacts"],
        njmax=mjc["njmax"],
        nconmax=mjc["nconmax"],
    )
    configure_mujoco_guards(solver)
    _apply_joint_limit_solref(solver, engine.metadata)
    pipe = None if mjc["use_mujoco_contacts"] else newton.CollisionPipeline(m)
    return solver, pipe


# ---------------------------------------------------------------------------
# Explicit spring_1d forces for bodies without a native joint (zero-sync GPU kernel)
# ---------------------------------------------------------------------------

_SPRING_KERNEL_CACHE: List[Any] = []


def _device_spring_kernel() -> Any:
    if _SPRING_KERNEL_CACHE:
        return _SPRING_KERNEL_CACHE[0]
    import warp as wp  # noqa: PLC0415

    @wp.kernel
    def _apply_fallback_spring_1d_kernel(
        bodies_per_world: int,
        n_springs: int,
        sp_bidx: wp.array(dtype=wp.int32),
        sp_rest: wp.array(dtype=wp.vec3),
        sp_axis: wp.array(dtype=wp.vec3),
        sp_kd_params: wp.array(dtype=wp.vec2),
        body_q: wp.array(dtype=wp.transform),
        body_qd: wp.array(dtype=wp.spatial_vector),
        body_f: wp.array(dtype=wp.spatial_vector),
    ):
        tid = wp.tid()
        w = tid // n_springs
        si = tid - w * n_springs
        gi = w * bodies_per_world + sp_bidx[si]
        if gi < 0 or gi >= body_f.shape[0]:
            return
        pos = wp.transform_get_translation(body_q[gi])
        vel = wp.spatial_top(body_qd[gi])
        ax = sp_axis[si]
        disp = wp.dot(pos - sp_rest[si], ax)
        v_ax = wp.dot(vel, ax)
        kp = sp_kd_params[si]
        f_mag = -kp[0] * disp - kp[1] * v_ax
        f = ax * f_mag
        wp.atomic_add(body_f, gi, wp.spatial_vector(f[0], f[1], f[2], 0.0, 0.0, 0.0))

    _SPRING_KERNEL_CACHE.append(_apply_fallback_spring_1d_kernel)
    return _apply_fallback_spring_1d_kernel


def pack_device_springs(engine: Any) -> Optional[Dict[str, Any]]:
    """Pack GPU-resident explicit spring descriptors (``None`` on CPU devices or without springs)."""
    md = engine.metadata
    if not md.springs or engine.model is None:
        return None
    try:
        import numpy as np  # noqa: PLC0415
        import warp as wp  # noqa: PLC0415

        dev = getattr(engine.model, "device", wp.get_device())
        if not dev.is_cuda:
            return None
        bidxs: List[int] = []
        rests: List[List[float]] = []
        axes: List[List[float]] = []
        kds: List[List[float]] = []
        for sp in md.springs:
            ax = [float(v) for v in sp.axis[:3]]
            an = math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
            if an <= LC.SPRING_AXIS_NORM_EPS:
                continue
            bidxs.append(int(sp.child_body))
            rests.append([float(sp.rest_pos[0]), float(sp.rest_pos[1]), float(sp.rest_pos[2])])
            axes.append([ax[0] / an, ax[1] / an, ax[2] / an])
            kds.append([float(sp.stiffness), float(sp.damping)])
        if not bidxs:
            return None
        cfg = {
            "device": dev,
            "n_springs": int(len(bidxs)),
            "sp_bidx": wp.array(np.asarray(bidxs, dtype=np.int32), dtype=wp.int32, device=dev),
            "sp_rest": wp.array(np.asarray(rests, dtype=np.float32), dtype=wp.vec3, device=dev),
            "sp_axis": wp.array(np.asarray(axes, dtype=np.float32), dtype=wp.vec3, device=dev),
            "sp_kd_params": wp.array(np.asarray(kds, dtype=np.float32), dtype=wp.vec2, device=dev),
        }
        engine.extra["dev_fallback_springs_active"] = True
        return cfg
    except Exception as exc:
        engine.extra["dev_fallback_springs_warn"] = str(exc)[:160]
        return None


def launch_device_springs(cfg: Dict[str, Any], state: Any, bodies_per_world: int, nworld: int) -> None:
    import warp as wp  # noqa: PLC0415

    wp.launch(
        _device_spring_kernel(),
        dim=nworld * int(cfg["n_springs"]),
        inputs=[
            int(bodies_per_world),
            int(cfg["n_springs"]),
            cfg["sp_bidx"],
            cfg["sp_rest"],
            cfg["sp_axis"],
            cfg["sp_kd_params"],
            state.body_q,
            state.body_qd,
            state.body_f,
        ],
        device=cfg["device"],
    )


# ---------------------------------------------------------------------------
# Observables polling and contact extraction
# ---------------------------------------------------------------------------


def steel_poll(engine: Any) -> None:
    """Contact-buffer and SMEM row overflow accounting for ``SolverSteel``."""
    rep = engine.report
    if engine.contacts is not None:
        try:
            rc_cnt = getattr(engine.contacts, "rigid_contact_count", None)
            rc_max = int(getattr(engine.contacts, "rigid_contact_max", 0) or 0)
            if rc_cnt is not None and rc_max > 0:
                raw_ncon = int(rc_cnt.numpy().reshape(-1)[0])
                engine.last_raw_contact_count = max(0, raw_ncon)
                if raw_ncon > rc_max:
                    rep.buffer_overflow_count += 1
                    engine.extra["rigid_contact_overflow_count"] = raw_ncon
                    engine.extra["rigid_contact_max"] = rc_max
        except Exception:
            pass
    if engine.solver is not None:
        ovf = getattr(engine.solver, "constraint_overflow", None)
        if ovf is not None:
            try:
                val = int(ovf.numpy().max()) if hasattr(ovf, "numpy") else int(ovf)
                if val != 0:
                    rep.buffer_overflow_count += 1
                    engine.extra["steel_constraint_overflow"] = val
            except Exception:
                pass


def mujoco_poll(engine: Any) -> None:
    """MuJoCo Warp ``overflow`` bit accounting (iteration bits vs buffer overflow bits)."""
    if engine.solver is None:
        return
    mjw_data = getattr(engine.solver, "mjw_data", None)
    if mjw_data is None:
        return
    rep = engine.report
    buf_ovf_this_step = False
    ovf = getattr(mjw_data, "overflow", None)
    if ovf is not None:
        try:
            ovf_np = ovf.numpy()
            mask = int(ovf_np.max()) if hasattr(ovf_np, "max") else int(ovf_np)
            if mask != 0:
                iter_bits = 0
                for bit in LC.MUJOCO_ITERATION_OVERFLOW_BITS:
                    iter_bits |= 1 << int(bit)
                if mask & iter_bits:
                    rep.unconverged_step_count += 1
                if mask & (~iter_bits):
                    rep.buffer_overflow_count += 1
                    buf_ovf_this_step = True
                engine.extra["last_overflow_mask"] = mask
        except Exception:
            pass
    if not buf_ovf_this_step:
        try:
            ncon_arr = getattr(mjw_data, "nacon", getattr(mjw_data, "ncon", None))
            nconmax_cfg = int((engine.mujoco_cfg or {}).get("nconmax", 0))
            nworld_cfg = max(1, int(engine.metadata.num_worlds))
            if ncon_arr is not None and nconmax_cfg > 0:
                ncon_cur = int(ncon_arr.numpy().reshape(-1)[0])
                if ncon_cur > nconmax_cfg * nworld_cfg:
                    rep.buffer_overflow_count += 1
                    engine.extra["nacon_exceeded_cap"] = ncon_cur
        except Exception:
            pass


def _quat_xyzw_rotate(q_xyzw: Any, v: Any, np: Any) -> Any:
    qx, qy, qz, qw = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.array(
        [
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        ],
        dtype=np.float64,
    )


def steel_extract_contacts(engine: Any) -> Optional[List[Dict[str, Any]]]:
    """World-0 rigid contact records with ``CONTACT_F`` normal forces for ``SolverSteel``."""
    import numpy as np  # noqa: PLC0415

    contacts = engine.contacts
    model = engine.model
    if contacts is None or model is None:
        return None
    try:
        raw_ncon = int(contacts.rigid_contact_count.numpy().reshape(-1)[0])
        engine.last_raw_contact_count = max(0, raw_ncon)
        rc_max = int(getattr(contacts, "rigid_contact_max", 0) or 0)
        ncon = min(raw_ncon, rc_max) if rc_max > 0 else raw_ncon
        if ncon <= 0:
            return []

        s0_arr = contacts.rigid_contact_shape0.numpy()[:ncon]
        s1_arr = contacts.rigid_contact_shape1.numpy()[:ncon]
        p0_arr = contacts.rigid_contact_point0.numpy()[:ncon]
        p1_arr = contacts.rigid_contact_point1.numpy()[:ncon]
        nrm_arr = contacts.rigid_contact_normal.numpy()[:ncon]
        m0_arr = contacts.rigid_contact_margin0.numpy()[:ncon]
        m1_arr = contacts.rigid_contact_margin1.numpy()[:ncon]

        shape_body = model.shape_body.numpy()
        shape_world = model.shape_world.numpy() if getattr(model, "shape_world", None) is not None else None
        s0 = engine.state_0
        bq = (
            engine.prev_body_q_np
            if engine.prev_body_q_np is not None
            else (
                s0.body_q.numpy()
                if getattr(s0, "body_q", None) is not None and len(s0.body_q) > 0
                else None
            )
        )
        cf_arr = None
        obs = engine.steel_observables
        if obs is not None and getattr(obs, "contact_f", None) is not None:
            cf_arr = obs.contact_f.numpy()[:ncon]

        bpw = max(1, int(engine.metadata.bodies_per_world))

        def _shape_to_body(sh_i: int) -> Tuple[int, int, int]:
            if sh_i < 0 or sh_i >= len(shape_body):
                return -1, -1, -1
            b_i = int(shape_body[sh_i])
            w_i = int(shape_world[sh_i]) if (shape_world is not None and sh_i < len(shape_world)) else -1
            if b_i < 0:
                return -1, -1, w_i
            w_eff = w_i if w_i >= 0 else (b_i // bpw)
            return b_i, b_i % bpw, w_eff

        def _to_world(b_i: int, pt_local: Any) -> Any:
            if b_i < 0 or bq is None or b_i >= len(bq):
                return np.asarray(pt_local, dtype=np.float64)
            pos = bq[b_i, :3].astype(np.float64)
            quat = bq[b_i, 3:7]
            return pos + _quat_xyzw_rotate(quat, pt_local, np)

        records: List[Dict[str, Any]] = []
        for i in range(ncon):
            sh0, sh1 = int(s0_arr[i]), int(s1_arr[i])
            if sh0 < 0 or sh1 < 0:
                continue
            b0, loc0, w0 = _shape_to_body(sh0)
            b1, loc1, w1 = _shape_to_body(sh1)
            if (w0 > 0) or (w1 > 0):
                continue
            n_vec = np.asarray(nrm_arr[i], dtype=np.float64)
            n_norm = float(np.linalg.norm(n_vec))
            if n_norm < LC.CONTACT_NORMAL_MIN_NORM:
                continue
            n_unit = n_vec / n_norm

            p0_w = _to_world(b0, p0_arr[i])
            p1_w = _to_world(b1, p1_arr[i])
            margin_tot = float(m0_arr[i]) + float(m1_arr[i])
            dist_m = float(np.dot(p1_w - p0_w, n_unit)) - margin_tot
            pos_mid = 0.5 * (p0_w + p1_w)

            fn = 0.0
            if cf_arr is not None:
                f0 = np.asarray(cf_arr[i, :3], dtype=np.float64)
                fn = float(-np.dot(f0, n_unit))
            records.append(
                {
                    "normal_force_N": fn,
                    "dist_m": dist_m,
                    "margin_m": LC.STEEL_CONTACT_REPORT_MARGIN_M,
                    "body_a": loc0,
                    "body_b": loc1,
                    "normal": [float(n_unit[0]), float(n_unit[1]), float(n_unit[2])],
                    "pos": [float(pos_mid[0]), float(pos_mid[1]), float(pos_mid[2])],
                    "force_measured": cf_arr is not None,
                }
            )
        return records
    except Exception as exc:
        engine.extra["extract_contacts_error"] = str(exc)[:180]
        return []


def mujoco_extract_contacts(engine: Any) -> Optional[List[Dict[str, Any]]]:
    """World-0 contact records with MuJoCo Warp normal forces (``None`` when no MuJoCo data exists)."""
    import numpy as np  # noqa: PLC0415

    mjw_model = getattr(engine.solver, "mjw_model", None)
    mjw_data = getattr(engine.solver, "mjw_data", None)
    if mjw_model is None or mjw_data is None:
        engine.report.s4_unavailable = True
        return None
    try:
        import mujoco_warp as mjw  # noqa: PLC0415
        import warp as wp  # noqa: PLC0415

        ncon_arr = getattr(mjw_data, "nacon", getattr(mjw_data, "ncon", None))
        if ncon_arr is None:
            engine.last_raw_contact_count = 0
            return []
        raw_ncon = int(ncon_arr.numpy().reshape(-1)[0])
        engine.last_raw_contact_count = max(0, raw_ncon)
        if raw_ncon <= 0:
            return []

        # Clamp the stored count to the allocated buffer so intentional overflow never reads out of bounds.
        buf_cap = int(len(mjw_data.contact.dist))
        naconmax_attr = getattr(mjw_data, "naconmax", None)
        if naconmax_attr is not None:
            try:
                buf_cap = min(buf_cap, int(naconmax_attr))
            except Exception:
                pass
        ncon = min(raw_ncon, max(0, buf_cap))
        if ncon <= 0:
            return []

        cids = wp.array(np.arange(ncon, dtype=np.int32), dtype=wp.int32)
        out_buf = wp.zeros(ncon, dtype=wp.spatial_vector)
        mjw.contact_force(mjw_model, mjw_data, cids, False, out_buf)
        forces = out_buf.numpy()

        dists = mjw_data.contact.dist.numpy()[:ncon]
        margins = mjw_data.contact.includemargin.numpy()[:ncon]
        frames = mjw_data.contact.frame.numpy()[:ncon]
        positions = mjw_data.contact.pos.numpy()[:ncon]
        worldids = mjw_data.contact.worldid.numpy()[:ncon] if hasattr(mjw_data.contact, "worldid") else np.zeros(ncon, dtype=int)
        geom_pairs = mjw_data.contact.geom.numpy()[:ncon] if hasattr(mjw_data.contact, "geom") else None
        geom_bodyid = mjw_model.geom_bodyid.numpy() if hasattr(mjw_model, "geom_bodyid") else None

        def _resolve_body(gidx: int) -> Any:
            if geom_bodyid is not None and 0 <= gidx < len(geom_bodyid):
                # MuJoCo body 0 is the world; body (k + 1) is Newton body k
                mj_b = int(geom_bodyid[gidx])
                return -1 if mj_b == 0 else mj_b - 1
            return f"geom_{gidx}"

        records: List[Dict[str, Any]] = []
        for i in range(ncon):
            if int(worldids[i]) != 0:
                continue
            n_vec = (
                [float(frames[i, 0, 0]), float(frames[i, 0, 1]), float(frames[i, 0, 2])]
                if frames.ndim == 3
                else [float(frames[i, 0]), float(frames[i, 1]), float(frames[i, 2])]
            )
            records.append(
                {
                    "normal_force_N": float(forces[i, 0]),
                    "dist_m": float(dists[i]),
                    "margin_m": float(margins[i]),
                    "body_a": _resolve_body(int(geom_pairs[i, 0])) if geom_pairs is not None else -1,
                    "body_b": _resolve_body(int(geom_pairs[i, 1])) if geom_pairs is not None else "body",
                    "normal": n_vec,
                    "pos": [float(positions[i, 0]), float(positions[i, 1]), float(positions[i, 2])],
                    "force_measured": True,
                }
            )
        return records
    except Exception:
        return []
