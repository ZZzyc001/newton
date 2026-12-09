# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""RigidAssembler: ``SolverSteel`` + ``CollisionPipeline`` (with an internal ``SolverMuJoCo`` fallback).

Recipes are pure Python; the rigid conditioning derivations live in :mod:`rigid_conditioning`. Each rigid
generalisation feature is one recipe function, so a front-end can A/B a feature by replacing that single function:

- :func:`joint_limit_restitution_recipe`: joint-limit rebound (opt-in ``SolverSteel`` limit restitution);
- :func:`row_budget_recipe`: constraint rows, shared-memory row cap and edge colours;
- :func:`pgs_budget_recipe`: PGS iterations, contact warm start and Nesterov momentum;
- :func:`world_pruning_recipe`: world / island pruning thresholds;
- :func:`cfl_recipe`: dynamic CFL sub-cycling bound and contact gap.

The ``instantiate_*`` functions, the explicit spring kernel, contact extraction and observable polling import
Warp / Newton lazily. Remaining numeric policy constants live in :mod:`legacy_calibration`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from . import legacy_calibration as LC
from . import rigid_conditioning as RC

__all__ = [
    "CFL_READBACK_LAG_FRAMES",
    "build_steel_pipeline_and_solver",
    "build_steel_solver",
    "cfl_recipe",
    "closed_loop_recipe",
    "configure_mujoco_guards",
    "contact_gap_m",
    "contact_growth_target",
    "initial_any_slow",
    "instantiate_mujoco",
    "instantiate_steel",
    "joint_limit_restitution_recipe",
    "launch_device_springs",
    "model_dynamic_pieces",
    "mujoco_extract_contacts",
    "mujoco_poll",
    "mujoco_recipe",
    "pack_device_springs",
    "pgs_budget_recipe",
    "populate_joint_limit_restitution",
    "prepare_steel_builder",
    "grown_free_body_constraint_max",
    "row_budget_recipe",
    "steel_extract_contacts",
    "steel_poll",
    "steel_recipe",
    "steel_row_demand",
    "steel_shared_memory_budget",
    "world_pruning_recipe",
]

# The engine reads each frame's CFL summary one frame late (pinned-host copy + event of the previous frame).
CFL_READBACK_LAG_FRAMES = 1


# ---------------------------------------------------------------------------
# Pure recipes (one per rigid generalisation feature)
# ---------------------------------------------------------------------------


def cfl_recipe(md: Any, pref: Any) -> Dict[str, Any]:
    """Dynamic CFL bound and contact gap (:func:`rigid_conditioning.cfl_bound` with the engine's readback lag)."""
    return RC.cfl_bound(md, pref, lag_frames=CFL_READBACK_LAG_FRAMES)


def contact_gap_m(md: Any, pref: Any) -> float:
    """Narrow-phase contact gap [m]: free-fall sink of one substep plus the scene's float32 position resolution."""
    return float(cfl_recipe(md, pref)["gap_m"])


def joint_limit_restitution_recipe(md: Any, pref: Any) -> Optional[Dict[str, Any]]:
    """Limit restitution of limited joints with a positive coefficient (``None`` when no limit rebounds)."""
    restitutive = [j for j in md.joints if j.limits is not None and float(j.restitution) > 0.0]
    if not restitutive:
        return None
    return {
        "velocity_threshold": RC.joint_limit_restitution_threshold(md, float(pref.substep_dt_s)),
        "dofs": [(int(j.dof_index), min(1.0, float(j.restitution))) for j in restitutive if int(j.dof_index) >= 0],
    }


def row_budget_recipe(
    md: Any,
    desc: Any,
    plan: Any,
    pref: Any,
    *,
    rows_cap: Optional[int],
    has_limits: bool,
    has_jfric: bool,
    pieces: Optional[Tuple[int, int]] = None,
    mesh_pair_contacts: Optional[int] = None,
) -> Dict[str, Any]:
    """Contact capacity, free-body / articulation rows per world and edge colours.

    Free-body rows are the scene's physical need, 3 rows per contact of ``p (z / 2)`` contacts per dynamic collision
    piece plus a static support manifold (:func:`rigid_conditioning.free_body_rows_needed`). A capacity request
    (``max_contacts``) sizes the global contact buffer only, never the per-world rows or the sweep's shared memory;
    a world that needs more rows than estimated grows them through the dynamic resize path. Articulation rows are
    exact per limited / friction DOF and link contact. Edge colours follow Shannon's bound on the expected contact
    degree.

    Args:
        pieces: ``(convex, mesh)`` dynamic collision shapes of one world (default: from the metadata).
        mesh_pair_contacts: Contacts a pair with a mesh keeps after the narrow phase's reduction (default: a face
            manifold).
    """
    degree = int(desc.expected_max_contact_degree)
    convex, mesh = pieces if pieces is not None else RC.dynamic_shape_pieces(md)
    mesh_cap = int(mesh_pair_contacts) if mesh_pair_contacts is not None else RC.FACE_MANIFOLD_POINTS
    fb_max = RC.free_body_rows_needed(int(convex), degree, mesh_pieces=int(mesh), mesh_pair_contacts=mesh_cap)
    cap_ov = pref.capacity_override or {}
    capacity_override_initial: Optional[int] = None
    governor_cap: Optional[int] = None
    if cap_ov.get("max_contacts") is not None:
        contact_max = max(1, int(cap_ov["max_contacts"]))
        capacity_override_initial = contact_max
        governor_cap = contact_max
    else:
        contact_max = int(plan.buffers.rigid_contact_max)
    return {
        "contact_max": int(contact_max),
        "fb_max": int(fb_max),
        "art_max": RC.articulation_rows_needed(md, limits_enabled=has_limits, friction_enabled=has_jfric),
        "edge_colors": RC.edge_colors_shannon(int(desc.expected_max_contact_degree)),
        "rows_cap": rows_cap,
        "capacity_override_initial": capacity_override_initial,
        "governor_cap": governor_cap,
    }


def pgs_budget_recipe(md: Any, desc: Any, plan: Any, pref: Any, *, nesterov_supported: bool) -> Dict[str, Any]:
    """PGS iterations and Nesterov momentum (:func:`rigid_conditioning.pgs_iteration_budget`; no contact warm start)."""
    return RC.pgs_iteration_budget(
        md, pref, num_worlds=max(1, int(md.num_worlds)), nesterov_supported=bool(nesterov_supported)
    )


def world_pruning_recipe(md: Any, plan: Any, pref: Any) -> Optional[Dict[str, Any]]:
    """Quiescence thresholds and island labelling of the plan's ``world_pruning_mode`` (``None`` when off)."""
    mode = str(getattr(plan.preconditioner, "world_pruning_mode", "off"))
    if mode == "off":
        return None
    q = RC.quiescence_thresholds(md, pref)
    return {
        "mode": mode,
        "label_rounds": RC.label_rounds(max(1, int(md.bodies_per_world))),
        "gravity": tuple(float(g) for g in md.gravity[:3]),
        **q,
    }


def steel_recipe(
    md: Any,
    desc: Any,
    plan: Any,
    pref: Any,
    *,
    rows_cap: Optional[int] = None,
    cuda: bool = False,
    shared_budget_bytes: Optional[int] = None,
    pieces: Optional[Tuple[int, int]] = None,
    mesh_pair_contacts: Optional[int] = None,
) -> Dict[str, Any]:
    """``SolverSteel`` iteration, capacity, gating, determinism, pruning and CFL configuration.

    Nesterov momentum is usable on CUDA in the shared-memory sweep and, for worlds of free bodies only, in the
    edge-coloured global-memory sweep that takes over beyond the shared-memory row budget (``SolverSteel``'s opt-in
    ``nesterov_momentum`` covers both), so ``k_N`` sets the budget on either path.

    Args:
        rows_cap: Free-body rows fitting the device's shared-memory budget (``None`` when unknown).
        cuda: Whether the model lives on a CUDA device (Nesterov momentum is CUDA-only).
        shared_budget_bytes: Shared-memory spill threshold passed to ``SolverSteel`` (``None`` keeps its default).
        pieces: ``(convex, mesh)`` dynamic collision shapes of one world (default: from the metadata).
        mesh_pair_contacts: Contacts a pair with a mesh keeps after contact reduction (default: a face manifold).
    """
    nworld = max(1, int(md.num_worlds))
    has_limits = any(j.limits is not None for j in md.joints)
    has_jfric = any(float(j.frictionloss) > 0.0 for j in md.joints)
    rows = row_budget_recipe(
        md,
        desc,
        plan,
        pref,
        rows_cap=rows_cap,
        has_limits=has_limits,
        has_jfric=has_jfric,
        pieces=pieces,
        mesh_pair_contacts=mesh_pair_contacts,
    )
    use_edge_colored = plan.preconditioner.rigid_pgs_mode != "parallel_global_jacobi"
    smem_sweep = plan.preconditioner.rigid_pgs_mode == "smem_tiled" and (rows_cap is None or rows["fb_max"] <= rows_cap)
    # The global-memory sweep carries momentum on its edge-coloured path, which runs for worlds without articulations
    articulated = any(j.kind in RC.JOINT_NATIVE_KINDS for j in md.joints)
    global_momentum = use_edge_colored and not articulated
    pgs = pgs_budget_recipe(md, desc, plan, pref, nesterov_supported=bool(cuda) and (smem_sweep or global_momentum))
    jlr = joint_limit_restitution_recipe(md, pref) if has_limits else None
    cfl = cfl_recipe(md, pref)
    dt = float(pref.substep_dt_s)
    return {
        "iterations": int(pgs["iterations"]),
        "contact_warmstart": bool(pgs["contact_warmstart"]),
        "nesterov_momentum": bool(pgs["nesterov_momentum"]),
        "has_limits": has_limits,
        "has_jfric": has_jfric,
        "art_max": int(rows["art_max"]),
        "deterministic": bool(plan.preconditioner.rigid_deterministic_sort),
        "use_edge_colored_pgs": bool(use_edge_colored),
        "smem_sweep": bool(smem_sweep),
        "edge_colored_max_colors": int(rows["edge_colors"]),
        "nworld": nworld,
        "contact_max": int(rows["contact_max"]),
        "fb_max": int(rows["fb_max"]),
        "contact_gap_gate": RC.cfl_gap_gate(cfl, int(cfl["k0"])),
        # A contact closing slower than it covers the contact gap in one substep does not bounce.
        "restitution_velocity_threshold": float(cfl["gap_m"] / dt) if dt > 0.0 else 0.0,
        "joint_limit_restitution": jlr is not None,
        "joint_limit_restitution_velocity_threshold": float(jlr["velocity_threshold"]) if jlr is not None else 0.0,
        "mf_gs_shared_budget_bytes": shared_budget_bytes,
        "world_pruning": world_pruning_recipe(md, plan, pref),
        "cfl": cfl,
        "cfl_k0": int(cfl["k0"]),
        "capacity_override_initial": rows["capacity_override_initial"],
        "governor_cap": rows["governor_cap"],
        "pgs": pgs,
    }


def initial_any_slow(cfl: Dict[str, Any], nworld: int) -> bool:
    """Whether the first frame already slices slow and fast worlds (batched worlds starting below and above K = 1)."""
    if int(cfl["k0"]) <= 1 or int(nworld) <= 1:
        return False
    overridden = {int(w): float(e) for w, e in (cfl.get("eta0_worlds") or {}).items() if 0 <= int(w) < int(nworld)}
    base_slow = float(cfl.get("eta0_base", 0.0)) <= 1.0 and len(overridden) < int(nworld)
    return bool(base_slow or any(e <= 1.0 for e in overridden.values()))


def grown_free_body_constraint_max(demand_rows: int, current_rows: int) -> int:
    """Free-body rows after a world requested more rows than allocated (geometric growth, as the contact buffer)."""
    return RC.grown_free_body_rows(int(demand_rows), int(current_rows), LC.CONTACT_GROWTH_FACTOR)


def steel_row_demand(solver: Any) -> Optional[int]:
    """Largest free-body row count any world requested in the solver's last step when a world overflowed its rows.

    Reads the solver's capacity flags and per-world row requests on the host (eager capacity checks only, never
    inside a captured substep); ``None`` when no world overflowed or the counts are unavailable.
    """
    flags = getattr(solver, "constraint_overflow", None)
    requested = getattr(solver, "_mf_slot_counter", None)
    rows = int(getattr(solver, "_free_body_constraint_max", 0) or 0)
    if flags is None or requested is None or rows <= 0:
        return None
    try:
        if not bool(flags.numpy().any()):
            return None
        demand = int(requested.numpy().max())
    except Exception:
        return None
    return demand if demand > rows else None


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


def closed_loop_recipe(md: Any, pref: Any) -> Optional[Dict[str, Any]]:
    """MuJoCo step map and equality reference of closed kinematic loops (``None`` without a loop closure).

    A loop closure is an equality row (MuJoCo ``CONNECT``) the constraint solver enforces on top of the joint tree.

    - Integrator ``"discrete"``: MuJoCo's discrete step map solves the constraint rows in the effective metric
      ``M - h df/dv`` (velocity-implicit actuator and joint damping included). Under ``implicitfast`` the rows are
      solved with ``M`` alone and the implicit damping is applied afterwards with ``M - h df/dv``, so the constraint
      impulse is computed for a step that is not the one taken: a velocity servo whose ``h kv`` exceeds the link
      inertia (it reaches its target speed in one step) opens the loop by the whole impulse mismatch in that step,
      whatever the equality stiffness.
    - Equality reference: critical damping (``zeta = 1``) at the stiffest spring the discrete step resolves,
      ``h^2 k imp = 1`` (MuJoCo's discrete reference-safety bound for spring rows). With ``k = 1 / (d_max^2 tc^2 zeta^2)``
      and ``imp <= d_max`` the bound holds for every violation when ``tc = h / sqrt(d_max)``; ``d_max`` is each
      row's own impedance (``solimp[1]``) and ``h`` the substep (sub-cycled calls take shorter steps, for which
      the same ``tc`` is a softer, still resolvable spring).
    """
    if not any(bool(j.is_loop_closure) for j in md.joints):
        return None
    return {"integrator": "discrete", "eq_timeconst_h": float(pref.substep_dt_s), "eq_dampratio": 1.0}


# ---------------------------------------------------------------------------
# Model conditioning (pre-finalize builder hooks and post-finalize material population)
# ---------------------------------------------------------------------------


def prepare_steel_builder(builder: Any, md: Any, pref: Any) -> None:
    """Apply the physical contact gap and register ``SolverSteel`` custom attributes on a builder."""
    import newton  # noqa: PLC0415

    gap = contact_gap_m(md, pref)
    if hasattr(builder, "rigid_gap"):
        builder.rigid_gap = gap
    if hasattr(builder, "shape_gap") and isinstance(builder.shape_gap, list):
        builder.shape_gap = [min(float(g), gap) for g in builder.shape_gap]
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


def populate_joint_limit_restitution(model: Any, md: Any, extra: Dict[str, Any]) -> bool:
    """Write authored limit restitution onto the ``steel:joint_limit_restitution`` DOF attribute of every world."""
    coeff = getattr(getattr(model, "steel", None), "joint_limit_restitution", None)
    if coeff is None:
        extra["joint_limit_restitution_warning"] = "steel:joint_limit_restitution not registered"
        return False
    try:
        vals = coeff.numpy().copy()
        nworld = max(1, int(md.num_worlds))
        per_world = len(vals) // nworld
        for j in md.joints:
            if j.limits is None or float(j.restitution) <= 0.0 or int(j.dof_index) < 0:
                continue
            for w in range(nworld):
                d = w * per_world + int(j.dof_index)
                if 0 <= d < len(vals):
                    vals[d] = min(1.0, max(0.0, float(j.restitution)))
        coeff.assign(vals)
        return True
    except Exception as exc:
        extra["joint_limit_restitution_warning"] = str(exc)[:180]
        return False


# ---------------------------------------------------------------------------
# Solver instantiation
# ---------------------------------------------------------------------------


def steel_shared_memory_budget(model: Any, art_max: int) -> Tuple[Optional[int], Optional[int]]:
    """``(S, B_fixed)``: usable static shared memory [B] of the device and the sweep's row-independent footprint.

    ``S = min(max_shared_memory_per_block, static __shared__ limit)``; ``B_fixed`` is the matrix-free Gauss-Seidel
    block without free-body rows (``None, None`` off CUDA).
    """
    dev = getattr(model, "device", None)
    attr = int(getattr(dev, "max_shared_memory_per_block", 0) or 0)
    if not bool(getattr(dev, "is_cuda", False)) or attr <= 0:
        return None, None
    from ...solvers.steel import solver_steel as steel_mod  # noqa: PLC0415

    budget = min(attr, int(steel_mod._STATIC_SHARED_MEMORY_BYTES))
    nworld = max(1, int(getattr(model, "world_count", 1) or 1))
    dofs = int(math.ceil(int(getattr(model, "joint_dof_count", 0) or 0) / float(nworld)))
    fixed = int(
        steel_mod._mfgs_block_shared_bytes(
            int(art_max), 0, dofs, shared_metadata=False, has_drive_rows=False, fuse_vel_limits=False
        )
    )
    return budget, fixed


def _make_pipeline(model: Any, cfg: Dict[str, Any], *, warmstart: bool) -> Any:
    import newton  # noqa: PLC0415

    kw: Dict[str, Any] = {
        "soft_contact_max": 0,
        "rigid_contact_max": int(cfg["contact_max"]),
        "deterministic": bool(cfg["deterministic"]),
    }
    if warmstart:
        kw["contact_matching"] = "latest"
    if cfg.get("body_frozen") is not None:
        kw["body_frozen"] = cfg["body_frozen"]
    try:
        return newton.CollisionPipeline(model, **kw)
    except TypeError:
        kw.pop("deterministic", None)
        try:
            return newton.CollisionPipeline(model, **kw)
        except TypeError:
            kw.pop("soft_contact_max", None)
            return newton.CollisionPipeline(model, **kw)


def build_steel_pipeline_and_solver(model: Any, cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    """Construct a synchronized ``CollisionPipeline`` + ``SolverSteel`` for the given configuration.

    Optional features (Nesterov momentum, contact warm start, joint-limit restitution, shared-memory budget) are
    dropped one at a time when the solver rejects a combination; the base configuration's error propagates (the
    engine then falls back to MuJoCo). Dropped features are listed in ``cfg["dropped_options"]``.
    """
    model.rigid_contact_max = int(cfg["contact_max"])
    base_kw, optional = _steel_solver_options(cfg)
    names = [n for n, _ in optional]
    attempts = [names] + [[n for n in names if n != drop] for drop in names] + ([[]] if len(names) > 1 else [])
    last_exc: Optional[BaseException] = None
    for keep in attempts:
        try:
            pipe = _make_pipeline(model, cfg, warmstart="contact_warmstart" in keep)
            solver = _construct_steel(model, base_kw, optional, keep)
        except (TypeError, ValueError, NotImplementedError) as exc:
            last_exc = exc
            continue
        cfg["dropped_options"] = [n for n in names if n not in keep]
        return solver, pipe
    assert last_exc is not None
    raise last_exc


def build_steel_solver(model: Any, cfg: Dict[str, Any]) -> Any:
    """A second ``SolverSteel`` with the configuration (and kept options) of :func:`build_steel_pipeline_and_solver`.

    It holds its own step history (persistent friction patches, joint-limit rebound carries): the engine steps the
    sub-cycled calls of fast worlds with it, so the calls that only hold slow worlds never write their history.
    """
    base_kw, optional = _steel_solver_options(cfg)
    dropped = set(cfg.get("dropped_options") or [])
    return _construct_steel(model, base_kw, optional, [n for n, _ in optional if n not in dropped])


def _construct_steel(
    model: Any, base_kw: Dict[str, Any], optional: List[Tuple[str, Dict[str, Any]]], keep: List[str]
) -> Any:
    import newton  # noqa: PLC0415

    kw = dict(base_kw)
    for name, extra_kw in optional:
        if name in keep:
            kw.update(extra_kw)
    try:
        solver = newton.solvers.SolverSteel(model, **kw)
    except TypeError:
        kw.pop("use_edge_colored_pgs", None)
        kw.pop("edge_colored_max_colors", None)
        solver = newton.solvers.SolverSteel(model, **kw)
    if hasattr(solver, "_refresh_shape_materials"):
        solver._refresh_shape_materials()
    return solver


def _steel_solver_options(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any]]]]:
    """``SolverSteel`` keyword arguments of a configuration: the base set and the optional features (droppable)."""
    import warp as wp  # noqa: PLC0415

    det_mode = wp.DeterministicMode.RUN_TO_RUN if bool(cfg["deterministic"]) else wp.DeterministicMode.NOT_GUARANTEED
    base_kw: Dict[str, Any] = {
        "iterations": int(cfg["iterations"]),
        "enable_joint_limits": bool(cfg["has_limits"]),
        "enable_joint_friction": bool(cfg["has_jfric"]),
        "free_body_constraint_max": int(cfg["fb_max"]),
        "articulation_constraint_max": int(cfg["art_max"]),
        "enable_restitution": True,
        "restitution_velocity_threshold": float(cfg["restitution_velocity_threshold"]),
        "contact_gap_gate": float(cfg["contact_gap_gate"]),
        "deterministic": det_mode,
        "use_edge_colored_pgs": bool(cfg["use_edge_colored_pgs"]),
        "edge_colored_max_colors": int(cfg["edge_colored_max_colors"]),
    }
    optional: List[Tuple[str, Dict[str, Any]]] = []
    if cfg.get("nesterov_momentum"):
        optional.append(("nesterov_momentum", {"nesterov_momentum": True}))
    if cfg.get("contact_warmstart"):
        optional.append(("contact_warmstart", {"contact_warmstart": True}))
    if cfg.get("joint_limit_restitution"):
        optional.append(
            (
                "joint_limit_restitution",
                {
                    "joint_limit_restitution": True,
                    "joint_limit_restitution_velocity_threshold": float(
                        cfg["joint_limit_restitution_velocity_threshold"]
                    ),
                },
            )
        )
    if cfg.get("mf_gs_shared_budget_bytes"):
        budget_kw = {"mf_gs_shared_budget_bytes": int(cfg["mf_gs_shared_budget_bytes"])}
        optional.append(("mf_gs_shared_budget_bytes", budget_kw))
    return base_kw, optional


def model_dynamic_pieces(model: Any) -> Optional[Tuple[int, int]]:
    """``(convex, mesh)`` colliding shapes of the dynamic bodies of the busiest world of a finalized model.

    Meshes and heightfields count as mesh pieces. ``None`` when the model carries no shape arrays.
    """
    import numpy as np  # noqa: PLC0415

    from ...geometry.flags import ShapeFlags  # noqa: PLC0415
    from ...geometry.types import GeoType  # noqa: PLC0415

    try:
        shape_body = model.shape_body.numpy()
        shape_type = model.shape_type.numpy()
        inv_mass = model.body_inv_mass.numpy()
    except Exception:
        return None
    if len(shape_body) == 0 or len(inv_mass) == 0:
        return 0, 0
    flags = getattr(model, "shape_flags", None)
    collide = (
        (flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0 if flags is not None else np.ones(len(shape_body), bool)
    )
    body = np.clip(shape_body, 0, len(inv_mass) - 1)
    dynamic = (shape_body >= 0) & collide & (inv_mass[body] > 0.0)
    body_world = getattr(model, "body_world", None)
    world = body_world.numpy()[body] if body_world is not None else np.zeros(len(shape_body), dtype=np.int64)
    world = np.maximum(world, 0)
    mesh = np.isin(shape_type, (int(GeoType.MESH), int(GeoType.HFIELD)))
    convex_w = np.bincount(world[dynamic & ~mesh], minlength=1)
    mesh_w = np.bincount(world[dynamic & mesh], minlength=1)
    return int(convex_w.max()), int(mesh_w.max())


def instantiate_steel(engine: Any) -> Optional[Tuple[Any, Any]]:
    """Build ``SolverSteel`` + pipeline (+ pruning / CFL device state); ``None`` when MuJoCo must take over."""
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

    cuda = bool(getattr(getattr(m, "device", None), "is_cuda", False))
    art_rows = RC.articulation_rows_needed(
        md,
        limits_enabled=any(j.limits is not None for j in md.joints),
        friction_enabled=any(float(j.frictionloss) > 0.0 for j in md.joints),
    )
    budget, fixed = steel_shared_memory_budget(m, art_rows) if cuda else (None, None)
    rows_cap = RC.smem_rows_cap(budget, fixed) if budget is not None and fixed is not None else None
    from ...geometry.contact_reduction import MAX_CONTACTS_PER_PAIR  # noqa: PLC0415

    cfg = steel_recipe(
        md,
        engine.descriptor,
        engine.plan,
        engine.preference,
        rows_cap=rows_cap,
        cuda=cuda,
        shared_budget_bytes=budget,
        pieces=model_dynamic_pieces(m),
        mesh_pair_contacts=int(MAX_CONTACTS_PER_PAIR),
    )
    if cfg["joint_limit_restitution"]:
        populate_joint_limit_restitution(m, md, extra)

    # Device pruning / CFL sampling state (CUDA; the pipeline drops pairs of frozen bodies)
    pruning = cfg["world_pruning"]
    cfl = cfg["cfl"]
    engine.rigid_rt = None
    if cuda and (pruning is not None or int(cfl["k_max"]) > 1):
        from . import rigid_device  # noqa: PLC0415

        engine.rigid_rt = rigid_device.RigidRuntime(m, md, pruning=pruning if cuda else None, cfl=cfl, device=m.device)
    cfg["body_frozen"] = engine.rigid_rt.frozen_mask if engine.rigid_rt is not None else None
    engine.cfl_bound = cfl
    engine.cfl_K = int(cfg["cfl_k0"])
    engine.cfl_any_slow = initial_any_slow(cfl, int(md.num_worlds)) if engine.rigid_rt is not None else False
    engine.steel_cfl_substeps = engine.cfl_K

    pgs = cfg["pgs"]
    extra.update(
        {
            "steel_iterations": int(cfg["iterations"]),
            "steel_pgs_chain_length": int(pgs["chain_length"]),
            "steel_pgs_k_gs": int(pgs["k_gs"]),
            "steel_pgs_k_floor": int(pgs["k_floor"]),
            "steel_contact_warmstart": bool(cfg["contact_warmstart"]),
            "steel_nesterov_momentum": bool(cfg["nesterov_momentum"]),
            "steel_free_body_constraint_max": int(cfg["fb_max"]),
            "steel_articulation_constraint_max": int(cfg["art_max"]),
            "steel_smem_rows_cap": rows_cap,
            "steel_world_pruning_mode": pruning["mode"] if pruning is not None else "off",
            "steel_cfl_k_max": int(cfl["k_max"]),
            "steel_contact_gap_m": float(cfl["gap_m"]),
            "steel_joint_limit_restitution": bool(cfg["joint_limit_restitution"]),
        }
    )
    if engine.cfl_K > 1:
        extra["steel_cfl_substeps"] = int(engine.cfl_K)
        extra["steel_contact_gap_gate"] = round(float(cfg["contact_gap_gate"]), 6)
    if pgs["momentum_unavailable"]:
        # The chain needs more than the floor but the solve has no momentum (CPU, Jacobi mode, articulated spill)
        extra["steel_pgs_momentum_unavailable"] = True
    if pgs["nesterov_momentum"] and not cfg["smem_sweep"]:
        # Rows beyond the shared-memory budget: the momentum runs in the edge-coloured global-memory sweep
        extra["steel_global_sweep_momentum"] = True
    if cfg["capacity_override_initial"] is not None:
        engine.capacity_override_initial = int(cfg["capacity_override_initial"])
        extra["effective_rigid_contact_max"] = int(cfg["contact_max"])
    if cfg["governor_cap"] is not None:
        engine.governor.current_contact_cap = int(cfg["governor_cap"])
    engine.steel_cfg = cfg
    try:
        built = build_steel_pipeline_and_solver(m, cfg)
    except (NotImplementedError, ValueError):
        # The MuJoCo fallback owns its own stepping: no Steel pruning or CFL sub-cycling
        engine.rigid_rt = None
        engine.cfl_bound = None
        engine.cfl_K = 1
        engine.steel_cfl_substeps = 1
        return None
    if cfg.get("dropped_options"):
        extra["steel_dropped_options"] = list(cfg["dropped_options"])
    return built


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


def _apply_equality_solref(solver: Any, loop: Dict[str, Any]) -> None:
    """Write the closed-loop equality reference of :func:`closed_loop_recipe` into every equality row.

    ``tc = h / sqrt(d_max)`` per row, with ``d_max`` clamped to MuJoCo's impedance range exactly as the constraint
    kernels clamp it.
    """
    import mujoco  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    mjw_model = getattr(solver, "mjw_model", None)
    sr_wp = getattr(mjw_model, "eq_solref", None)
    si_wp = getattr(mjw_model, "eq_solimp", None)
    if sr_wp is None or si_wp is None or sr_wp.size == 0:
        return
    sr_np = sr_wp.numpy().copy()
    d_max = np.clip(si_wp.numpy()[..., 1].astype(np.float64), mujoco.mjMINIMP, mujoco.mjMAXIMP)
    sr_np[..., 0] = float(loop["eq_timeconst_h"]) / np.sqrt(d_max)
    sr_np[..., 1] = float(loop["eq_dampratio"])
    sr_wp.assign(sr_np)


def instantiate_mujoco(engine: Any) -> Tuple[Any, Any]:
    """Build ``SolverMuJoCo`` (MuJoCo contacts) for joint topologies ``SolverSteel`` does not implement.

    Models with a closed kinematic loop take the step map and equality reference of :func:`closed_loop_recipe`;
    every other model is built exactly as before (no integrator argument, equality rows untouched).
    """
    import newton  # noqa: PLC0415

    m = engine.model
    mjc = mujoco_recipe(engine.metadata, engine.preference, use_mujoco_contacts=True)
    engine.mujoco_cfg = mjc
    loop = closed_loop_recipe(engine.metadata, engine.preference)
    loop_kw: Dict[str, Any] = {"integrator": loop["integrator"]} if loop is not None else {}
    solver = newton.solvers.SolverMuJoCo(
        m,
        iterations=mjc["iterations"],
        ls_iterations=mjc["ls_iterations"],
        use_mujoco_contacts=mjc["use_mujoco_contacts"],
        njmax=mjc["njmax"],
        nconmax=mjc["nconmax"],
        **loop_kw,
    )
    configure_mujoco_guards(solver)
    _apply_joint_limit_solref(solver, engine.metadata)
    if loop is not None:
        engine.mujoco_cfg = {**mjc, "closed_loop": dict(loop)}
        _apply_equality_solref(solver, loop)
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

    # Postponed annotations are resolved in module globals by Warp; expose the lazily imported module there.
    globals()["wp"] = wp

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
    for solver in (engine.solver, getattr(engine, "solver_fast", None)):
        ovf = getattr(solver, "constraint_overflow", None) if solver is not None else None
        if ovf is not None:
            try:
                val = int(ovf.numpy().max()) if hasattr(ovf, "numpy") else int(ovf)
                if val != 0:
                    rep.buffer_overflow_count += 1
                    engine.extra["steel_constraint_overflow"] = val
                    break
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
        obs = getattr(engine, "steel_observables_last", None) or engine.steel_observables
        if obs is not None and getattr(obs, "contact_f", None) is not None:
            cf_arr = obs.contact_f.numpy()[:ncon]

        bpw = max(1, int(engine.metadata.bodies_per_world))
        # Contacts beyond the solver's gap gate get no rows, so the gate bounds action at a distance.
        gate = getattr(engine.solver, "contact_gap_gate", None)
        margin = float(gate) if gate is not None else float(engine.steel_cfg.get("contact_gap_gate", 0.0))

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
                    "margin_m": margin,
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
