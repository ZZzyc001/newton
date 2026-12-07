# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MPMAssembler: ``SolverImplicitMPM`` configuration (grid, capacity, pressure budget, wall push-back, density projection).

``voxel_size_m``, ``fluid_reference_scales``, ``pressure_iteration_budget``, ``mpm_recipe`` and
``continuum_boundary_recipe`` are pure Python; ``make_config``, ``set_projection_particles``,
``instantiate_implicit_mpm`` and ``project_outside`` import Warp / Newton lazily.

Every route takes the Krylov pressure budget of ``pressure_iteration_budget`` (tolerance from
``UserPreference.conservation_tol``); the grid cell follows from the particle spacing only. The standalone and rigid + MPM
routes add the v1.1 boundary treatment (``continuum_boundary_recipe``): in-step swept wall push-back with single-source
impulse booking, the thin-wall transfer mask and, for liquids, the implicit density projection (IDP) whose tolerance is
the one-particle volume-fraction quantum and whose iteration cap is the Krylov bound of the grid Poisson operator; native
volume recovery is kept only where a granular continuum shares the grid. The tri-media and cloth + MPM proxy routes keep
their Step-3 configuration (post-step ``project_outside`` of the proxy route included).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import continuum_geometry
from . import legacy_calibration as LC
from . import routing

__all__ = [
    "V11_CONFIG_FIELDS",
    "continuum_boundary_recipe",
    "fixed_grid_padding_m",
    "fluid_reference_scales",
    "instantiate_implicit_mpm",
    "make_config",
    "mpm_recipe",
    "pressure_iteration_budget",
    "project_outside",
    "set_projection_particles",
    "voxel_size_m",
]

#: ``SolverImplicitMPM.Config`` fields set by ``continuum_boundary_recipe`` (applied only when the solver has them)
V11_CONFIG_FIELDS = (
    "particle_wall_pushback",
    "thin_wall_transfer_mask",
    "density_projection",
    "idp_tolerance",
    "idp_max_iterations",
)


def _quat_to_rotmat(q_wxyz: Any) -> List[List[float]]:
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < LC.QUAT_NORM_EPS:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    else:
        w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _matvec3(R: List[List[float]], v: List[float]) -> List[float]:
    return [
        R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
        R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
        R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    ]


def voxel_size_m(md: Any, pref: Any) -> float:
    """MPM background-grid cell size [m] from the finest particle spacing and the resolution request."""
    min_spacing = min((float(fl.particle_spacing_m) for fl in md.fluids), default=LC.MPM_DEFAULT_PARTICLE_SPACING_M)
    res_scale = max(LC.MPM_RESOLUTION_SCALE_MIN, float(pref.resolution_scale))
    return max(LC.MPM_VOXEL_MIN_M, min(LC.MPM_VOXEL_MAX_M, (min_spacing * LC.MPM_PARTICLES_PER_CELL) / res_scale))


def fluid_reference_scales(md: Any, dx: float) -> Tuple[float, float]:
    """Fluid domain length ``L_f`` [m] and reference speed ``v_ref`` [m/s].

    ``L_f`` is the largest extent of the fluid seeding boxes and the cavities enclosing them (the region the
    pressure Poisson problem may span); ``v_ref = max(sqrt(2 g H_f), authored body speeds)`` with ``H_f`` the
    fluid seeding height (free-fall speed of the column).
    """
    boxes = [b for fl in md.fluids for b in fl.seeding_boxes()]
    if not boxes:
        return float(dx), 0.0
    lo = np.min(np.array([b[0] for b in boxes], dtype=np.float64), axis=0)
    hi = np.max(np.array([b[1] for b in boxes], dtype=np.float64), axis=0)
    h_f = float(hi[2] - lo[2])
    for c_lo, c_hi in continuum_geometry.fluid_cavity_bounds(md, dx):
        lo = np.minimum(lo, c_lo)
        hi = np.maximum(hi, c_hi)
    speeds = [math.sqrt(sum(float(v) * float(v) for v in p.vel[:3])) for p in md.primitives if not p.is_static or p.is_kinematic]
    v_ref = max([math.sqrt(2.0 * md.gravity_magnitude * max(h_f, 0.0))] + speeds)
    return float(np.max(hi - lo)), float(v_ref)


def pressure_iteration_budget(
    md: Any,
    pref: Any,
    dx: float,
    dt_mpm: float,
    *,
    desc: Any = None,
    plan: Any = None,
    confined_piston: bool = False,
    z_ratio: Optional[float] = None,
    rheology_solver: Optional[str] = None,
) -> Dict[str, Any]:
    """Pressure tolerance and iteration cap of the implicit MPM solve.

    ``tol_p = conservation_tol / max(1, Z)`` keeps the interface momentum residual of an impedance ratio ``Z``
    within the conservation tolerance. The cap is the Krylov bound ``k = ceil(0.5 sqrt(kappa) ln(2 r0 / tol_p))``
    times ``iteration_scale``, with ``sqrt(kappa) = 2 n / pi`` of the grid Poisson operator over ``n = L_f / dx``
    cells and the initial residual ``r0 = min(1, v_ref dt / dx)`` (cell CFL number); the device convergence check
    still stops earlier. The two-level coarse-voxel correction preconditions only the Krylov stages of the rheology
    solve, so the Gauss-Seidel bound is kept for every preconditioner. A dynamic piston closing a confined
    column adds its rigid mode to the pressure operator with the added-mass weight ``Z``, which scales the
    condition number by ``1 + Z`` (``confined_piston``). ``Z`` is the interface added-mass ratio ``z_ratio`` of the
    coupling recipe when given, else the descriptor's impedance ratio.

    The rheology solve iterates nonlinear Gauss-Seidel sweeps (Krylov stages are restricted to solids without
    contacts), so the cap follows the smoother actually used (``rheology_solver``, the plan's ``mpm_solver``):

    - ``"colored_gs"`` (plain colored Gauss-Seidel): the sweep contracts the lowest Poisson mode by the Gauss-Seidel
      spectral radius ``rho = cos^2(pi / n) ~ 1 - (pi / n)^2`` (``kappa / 4 = (n / pi)^2`` sweeps per e-fold), so
      ``k = ceil((n / pi)^2 (1 + Z)_{confined} ln(r0 / tol_p))``; the Krylov-rate bound below under-resolves the pressure of
      small scenes on this path (v1.1 A/B job 9609433: a floating box in a 10-cell tank sank at the Krylov cap and
      floated at the Gauss-Seidel one);
    - the two-level coarse-voxel correction (``"coarse_voxel_vcycle_pcg"``) removes the low modes at the coarse level,
      so the per-sweep contraction is mesh-independent and the Krylov-rate bound above is kept.
    """
    if z_ratio is None:
        z_ratio = float(getattr(desc, "impedance_ratio_Z", 0.0) or 0.0)
    z_ratio = float(z_ratio)
    tol_p = float(pref.conservation_tol) / max(1.0, z_ratio)
    if rheology_solver is None and plan is not None:
        rheology_solver = str(getattr(getattr(plan, "preconditioner", None), "mpm_solver", "") or "") or None
    l_f, v_ref = fluid_reference_scales(md, dx)
    n_cells = max(1.0, l_f / float(dx))
    sqrt_kappa = 2.0 * n_cells / math.pi
    if confined_piston:
        sqrt_kappa *= math.sqrt(1.0 + z_ratio)
    r0 = min(1.0, v_ref * float(dt_mpm) / float(dx))
    if rheology_solver == "colored_gs":
        k = math.ceil((0.5 * sqrt_kappa) ** 2 * math.log(max(1.0, r0 / tol_p)))
    else:
        k = math.ceil(0.5 * sqrt_kappa * math.log(max(1.0, 2.0 * r0 / tol_p)))
    k = max(1, int(math.ceil(k * max(1.0, float(pref.iteration_scale)))))
    return {"tolerance": float(tol_p), "max_iterations": k, "n_cells": n_cells, "r0": r0, "v_ref": v_ref,
            "rheology_solver": rheology_solver}


def fixed_grid_padding_m(dx: float) -> float:
    """Headroom [m] of a fixed grid around its initial bounds (the fixed-grid padding cells of ``make_config``)."""
    return float(min(LC.MPM_GRID_PADDING, LC.MPM_FIXED_GRID_PADDING_MAX)) * float(dx)


def _prescribed_travel_m(p: Any) -> float:
    """Largest distance [m] a prescribed-motion primitive travels from its authored position (``inf`` when unknown)."""
    if not p.is_kinematic:
        return 0.0
    if not p.kinematic_waypoints:
        return math.inf
    x0 = [float(v) for v in p.pos[:3]]
    travel = 0.0
    for wpt in p.kinematic_waypoints:
        w = [float(v) for v in wpt[:3]] + x0[len(wpt[:3]):]
        travel = max(travel, math.sqrt(sum((w[k] - x0[k]) ** 2 for k in range(3))))
    return travel


def mpm_recipe(
    md: Any,
    pref: Any,
    volume_recovery_time_s: Optional[float],
    *,
    desc: Any = None,
    mpm_stride: int = 1,
    z_ratio: Optional[float] = None,
    rheology_solver: Optional[str] = None,
) -> Dict[str, Any]:
    """Grid type, active-cell capacity, pressure budget and volume recovery for ``SolverImplicitMPM`` (every route).

    The cell size follows from the particle spacing (``voxel_size_m``); the pressure tolerance and iteration cap are
    ``pressure_iteration_budget`` over the MPM step ``substep_dt_s * mpm_stride`` (added-mass ratio ``z_ratio`` of the
    coupling recipe, else the impedance ratio of ``desc``; confined pistons from ``continuum_geometry.confined_piston``).
    A fixed grid is chosen only for a full-footprint fill of a static open container that never travels farther than the
    fixed-grid padding (``fixed_grid_padding_m``): a prescribed-motion container that leaves its initial grid takes the
    sparse grid, like dynamic containers.
    """
    dx = voxel_size_m(md, pref)
    co = pref.capacity_override or {}
    cap_scale = max(1.0, float(pref.capacity_scale))
    cap_max_particles = max(1, int(co["max_particles"])) if co.get("max_particles") is not None else None
    has_fluid = "fluid" in routing.effective_media(md)

    fills = [
        (list(fl.params["fill_box_min"]), list(fl.params["fill_box_max"]))
        for fl in md.fluids
        if fl.params.get("fill_box_min") is not None and fl.params.get("fill_box_max") is not None
    ]
    xs = [v for lo, hi in fills for v in (lo[0], hi[0])]
    ys = [v for lo, hi in fills for v in (lo[1], hi[1])]
    zs = [v for lo, hi in fills for v in (lo[2], hi[2])]
    open_box_bounds = []
    holder_travel = []
    for p in md.primitives:
        if not (p.is_static and p.kind == "open_box"):
            continue
        holder_travel.append(_prescribed_travel_m(p))
        d = p.dims or {}
        inner = d.get("inner_size_m", list(LC.MPM_DEFAULT_OPEN_BOX_INNER_SIZE_M))
        ilx, ily, ilz = float(inner[0]), float(inner[1]), float(inner[2])
        z0 = float(p.pos[2]) if bool(d.get("origin_bottom", True)) else float(p.pos[2]) - 0.5 * ilz
        bx0, bx1 = float(p.pos[0]) - 0.5 * ilx, float(p.pos[0]) + 0.5 * ilx
        by0, by1 = float(p.pos[1]) - 0.5 * ily, float(p.pos[1]) + 0.5 * ily
        bz0, bz1 = z0, z0 + ilz
        open_box_bounds.append((bx0, bx1, by0, by1, bz0, bz1))
        xs.extend([bx0, bx1])
        ys.extend([by0, by1])
        zs.extend([bz0, bz1])
    for p in md.primitives:
        if p.kind == "compound":
            sub_shapes = (p.dims or {}).get("sub_shapes") or []
            if sub_shapes:
                R_rb = _quat_to_rotmat(p.quat_wxyz)
                for sub in sub_shapes:
                    lp = [float(x) for x in sub.get("local_pos", [0.0, 0.0, 0.0])]
                    wd = _matvec3(R_rb, lp)
                    wx, wy, wz = p.pos[0] + wd[0], p.pos[1] + wd[1], p.pos[2] + wd[2]
                    if "half_extents_m" in sub:
                        he = sub["half_extents_m"]
                        rx, ry, rz = float(he[0]), float(he[1]), float(he[2])
                    else:
                        r = float(sub.get("radius_m", LC.DEFAULT_PRIMITIVE_RADIUS_M))
                        hl = float(sub.get("half_length_m", r))
                        rx, ry, rz = r, r, hl
                    xs.extend([wx - rx, wx + rx])
                    ys.extend([wy - ry, wy + ry])
                    zs.extend([wz - rz, wz + rz])
        elif p.is_static and p.kind in ("plane", "tri_ground"):
            zs.append(float(p.pos[2]))
    span_x = (max(xs) - min(xs) + LC.MPM_SPAN_PAD_XY_M) if xs else LC.MPM_DEFAULT_SPAN_M
    span_y = (max(ys) - min(ys) + LC.MPM_SPAN_PAD_XY_M) if ys else LC.MPM_DEFAULT_SPAN_M
    span_z = (max(zs) - min(zs) + LC.MPM_SPAN_PAD_Z_M) if zs else LC.MPM_DEFAULT_SPAN_M
    pad = LC.MPM_ACTIVE_CELL_PAD_CELLS
    est_cells = ((span_x / dx) + pad) * ((span_y / dx) + pad) * ((span_z / dx) + pad)
    pow2 = max(
        LC.MPM_ACTIVE_CELLS_POW2_MIN,
        min(LC.MPM_ACTIVE_CELLS_POW2_MAX, int(math.ceil(math.log2(max(LC.MPM_CELL_COUNT_FLOOR, est_cells)))) + 1),
    )

    eff_vrt: Optional[float] = None
    if volume_recovery_time_s is not None and volume_recovery_time_s > 0.0 and has_fluid:
        eff_vrt = float(volume_recovery_time_s)

    # Full-footprint enclosed tanks keep a fixed grid; partial fills and open scenes use a sparse grid.
    full_footprint_enclosed = bool(open_box_bounds) and bool(fills)
    if full_footprint_enclosed:
        tol = LC.MPM_FIXED_GRID_ENCLOSURE_TOL_M
        for lo, hi in fills:
            fx0, fy0 = float(lo[0]), float(lo[1])
            fx1, fy1 = float(hi[0]), float(hi[1])
            fspan_x = max(0.0, fx1 - fx0)
            fspan_y = max(0.0, fy1 - fy0)
            matched_full = False
            for (bx0, bx1, by0, by1, _bz0, _bz1), travel in zip(open_box_bounds, holder_travel):
                if travel > fixed_grid_padding_m(dx):
                    # Prescribed motion carries the fluid beyond the fixed grid's headroom
                    continue
                if fx0 >= bx0 - tol and fx1 <= bx1 + tol and fy0 >= by0 - tol and fy1 <= by1 + tol:
                    inner_x = max(LC.MPM_SPAN_EPS_M, bx1 - bx0)
                    inner_y = max(LC.MPM_SPAN_EPS_M, by1 - by0)
                    if (fspan_x >= LC.MPM_FIXED_GRID_FILL_FRACTION * inner_x) and (fspan_y >= LC.MPM_FIXED_GRID_FILL_FRACTION * inner_y):
                        matched_full = True
                        break
            if not matched_full:
                full_footprint_enclosed = False
                break
    grid_type = "fixed" if full_footprint_enclosed else "sparse"

    base_active_cells = 1 << pow2
    if cap_scale > 1.0:
        scaled_cells = int(round(base_active_cells * cap_scale))
        pow2_eff = max(pow2, min(LC.MPM_ACTIVE_CELLS_POW2_CAP, int(math.ceil(math.log2(max(LC.MPM_CELL_COUNT_FLOOR, float(scaled_cells)))))))
        eff_active_cells = 1 << pow2_eff
    else:
        eff_active_cells = base_active_cells
    if cap_max_particles is not None:
        min_cells_from_p = max(
            LC.MPM_MIN_CELLS_FROM_PARTICLES,
            int(cap_max_particles) // max(1, LC.MPM_PARTICLES_PER_CELL ** 3) * LC.MPM_CELLS_PER_PARTICLE_BLOCK,
        )
        pow2_p = min(LC.MPM_ACTIVE_CELLS_POW2_CAP, int(math.ceil(math.log2(max(LC.MPM_CELL_COUNT_FLOOR, float(min_cells_from_p))))))
        eff_active_cells = max(eff_active_cells, 1 << pow2_p)

    stride = max(1, int(mpm_stride))
    budget = pressure_iteration_budget(
        md, pref, dx, float(pref.substep_dt_s) * stride, desc=desc,
        confined_piston=continuum_geometry.confined_piston(md, dx), z_ratio=z_ratio, rheology_solver=rheology_solver,
    )

    return {
        "voxel_size": dx,
        "ppc": LC.MPM_PARTICLES_PER_CELL,
        "tolerance": float(budget["tolerance"]),
        "max_iterations": int(budget["max_iterations"]),
        "pressure_budget": budget,
        "mpm_stride": stride,
        "grid_type": grid_type,
        "grid_padding": LC.MPM_GRID_PADDING,
        "max_active_cell_count": int(eff_active_cells),
        "volume_recovery_time": eff_vrt,
    }


def make_config(engine: Any, recipe: Dict[str, Any]) -> Any:
    """``SolverImplicitMPM.Config`` from a recipe and the execution plan (lazy VDB, P2G mode, preconditioner)."""
    import newton  # noqa: PLC0415

    extra = engine.extra
    plan = engine.plan
    mc = newton.solvers.SolverImplicitMPM.Config()
    mc.voxel_size = float(recipe["voxel_size"])
    mc.tolerance = float(recipe["tolerance"])
    mc.max_iterations = int(recipe["max_iterations"])
    mc.grid_type = str(recipe["grid_type"])
    mc.grid_padding = int(recipe["grid_padding"])
    mc.max_active_cell_count = int(recipe["max_active_cell_count"])

    vrt = recipe.get("volume_recovery_time")
    if vrt is not None and float(vrt) > 0.0:
        if hasattr(mc, "volume_recovery_time"):
            mc.volume_recovery_time = float(vrt)
            extra["volume_recovery_time_applied"] = float(vrt)
        else:
            extra["volume_recovery_time_missing_in_venv"] = True
    else:
        extra["volume_recovery_time_applied"] = None

    for key in V11_CONFIG_FIELDS:
        if key not in recipe:
            continue
        if hasattr(mc, key):
            setattr(mc, key, recipe[key])
            extra[f"mpm_{key}"] = recipe[key]
        else:
            extra.setdefault("mpm_config_fields_missing_in_venv", []).append(key)
    extra["mpm_budget_tolerance"] = float(mc.tolerance)
    extra["mpm_budget_max_iterations"] = int(mc.max_iterations)

    mc.lazy_vdb_cache = True
    mc.lazy_vdb_halo = int(plan.buffers.lazy_vdb_halo) if plan is not None else LC.MPM_LAZY_VDB_HALO_DEFAULT
    mc.domain_max_coord = LC.MPM_DOMAIN_MAX_COORD_M
    if plan is not None:
        want_colored_p2g = str(plan.discretization.mpm_p2g_mode) == "colored_8_block_gather"
        want_coarse_precond = str(plan.preconditioner.mpm_solver) == "coarse_voxel_vcycle_pcg"
        if hasattr(mc, "use_colored_p2g"):
            mc.use_colored_p2g = bool(want_colored_p2g)
        if hasattr(mc, "use_coarse_voxel_precond"):
            mc.use_coarse_voxel_precond = bool(want_coarse_precond)
        extra["mpm_use_colored_p2g"] = bool(want_colored_p2g)
        extra["mpm_use_coarse_voxel_precond"] = bool(want_coarse_precond)
    # Fixed enclosed tanks only need a few voxels of headroom
    if str(getattr(mc, "grid_type", "")) == "fixed":
        mc.grid_padding = min(int(mc.grid_padding), LC.MPM_FIXED_GRID_PADDING_MAX)
    else:
        mc.grid_padding = min(int(mc.grid_padding), LC.MPM_SPARSE_GRID_PADDING_MAX)
    return mc


def continuum_boundary_recipe(md: Any, recipe: Dict[str, Any]) -> Dict[str, Any]:
    """``recipe`` plus the v1.1 boundary treatment of the standalone and rigid + MPM routes.

    - ``particle_wall_pushback`` / ``thin_wall_transfer_mask``: in-step swept push-back against every collider (the
      wall impulse is booked once and returned through ``collect_wall_impulses``) and same-side transfers across thin
      walls; the post-step ``project_outside`` is not used on these routes;
    - liquids take the implicit density projection with the particles' rest volumes ``m_p / rho_0``
      (:func:`set_projection_particles`); its tolerance (the volume fraction of one particle in a cell,
      ``q = min(m_p / rho_0) / dx^3``) and Krylov iteration bound ``k = ceil((n / pi) ln(2 / q))`` of the grid Poisson
      operator (``sqrt(kappa) = 2 n / pi`` over the fluid extent of ``n`` cells) are derived by the solver from those
      rest volumes, so they follow the actual seeding density (which need not be one particle per ``(2 r_p)^3``);
    - native volume recovery stays only where a granular continuum shares the grid (the solver skips it for projected
      particles; target: solver default); liquid-only scenes run without it.
    """
    out = dict(recipe)
    dx = float(recipe["voxel_size"])
    liquids = [fl for fl in md.fluids if fl.kind != "granular"]
    has_granular = any(fl.kind == "granular" for fl in md.fluids)
    out["particle_wall_pushback"] = True
    out["thin_wall_transfer_mask"] = True
    out["density_projection"] = "idp" if liquids else "none"
    # Derived by the solver from the particles' rest volumes (one source of truth for the seeding density)
    out["idp_tolerance"] = None
    out["idp_max_iterations"] = None
    if not has_granular:
        out["volume_recovery_time"] = None
    return out


def set_projection_particles(engine: Any, solver: Any) -> None:
    """Select the liquid particles of every world for the density projection (after solver construction)."""
    fn = getattr(solver, "set_density_projection_particles", None)
    recipe = engine.mpm_recipe or {}
    if not callable(fn) or recipe.get("density_projection") != "idp":
        return
    import warp as wp  # noqa: PLC0415

    m = engine.model
    md = engine.metadata
    n = int(getattr(m, "particle_count", 0) or 0)
    nworld = max(1, int(md.num_worlds))
    ppw = int(md.particles_per_world) if int(md.particles_per_world) > 0 else n // nworld
    mask = np.zeros(n, dtype=np.int32)
    # Liquid volume each particle carries at rest density (m_p / rho_0): the seeding may not be at spacing 2 r_p
    rest_volumes = np.zeros(n, dtype=np.float32)
    particle_mass = m.particle_mass.numpy()
    for fl in md.fluids:
        if fl.kind == "granular":
            continue
        s, e = int(fl.particle_range[0]), int(fl.particle_range[1])
        for w in range(nworld):
            lo, hi = max(0, w * ppw + s), min(n, w * ppw + e)
            if hi > lo:
                mask[lo:hi] = 1
                rest_volumes[lo:hi] = particle_mass[lo:hi] / float(fl.density_kg_m3)
    fn(
        wp.array(mask, dtype=wp.int32, device=m.device),
        rest_volumes=wp.array(rest_volumes, dtype=float, device=m.device),
    )
    engine.extra["idp_particle_count"] = int(mask.sum())


def instantiate_implicit_mpm(engine: Any) -> Any:
    """Standalone ``SolverImplicitMPM`` with the v1.1 boundary treatment (``continuum_boundary_recipe``)."""
    import newton  # noqa: PLC0415

    md = engine.metadata
    recipe = continuum_boundary_recipe(
        md,
        mpm_recipe(
            md, engine.preference, engine.volume_recovery_time_s, desc=engine.descriptor,
            rheology_solver=str(engine.plan.preconditioner.mpm_solver),
        ),
    )
    engine.mpm_recipe = recipe
    mc = make_config(engine, recipe)
    solver = newton.solvers.SolverImplicitMPM(engine.model, config=mc)
    set_projection_particles(engine, solver)
    return solver, None


def project_outside(engine: Any, dt: float) -> None:
    """Project continuum particles outside colliders after a substep of the cloth + MPM proxy route (Step 3).

    Cloth vertices sharing the particle buffer are preserved untouched while continuum particles are projected. The
    standalone and rigid + MPM routes push particles back inside the step instead (``continuum_boundary_recipe``).
    """
    extra = engine.extra
    s0 = engine.state_0
    if engine.solver is None or s0 is None:
        return
    backend = engine.backend
    if backend != "coupled_cloth_mpm":
        return
    solver_fn = getattr(engine.solver, "solver", None)
    if not callable(solver_fn):
        return
    try:
        mpm_solver = solver_fn("mpm")
    except Exception:
        return

    proj_fn = getattr(mpm_solver, "project_outside", None)
    if not callable(proj_fn):
        return

    md = engine.metadata
    deform_ranges = [(int(df.particle_range[0]), int(df.particle_range[1])) for df in md.deformables]
    try:
        if backend != "coupled_cloth_mpm" or not deform_ranges:
            proj_fn(s0, s0, dt)
            extra["mpm_project_outside_active"] = True
            return

        pq_full = getattr(s0, "particle_q", None)
        pqd_full = getattr(s0, "particle_qd", None)
        if pq_full is None or len(pq_full) == 0:
            return
        full_n = int(len(pq_full))
        view_fn = getattr(engine.solver, "view", None)
        mpm_view = view_fn("mpm") if callable(view_fn) else None
        view_n = int(getattr(mpm_view, "particle_count", full_n)) if mpm_view is not None else full_n

        if view_n == full_n:
            def_ranges = [(s_d, e_d) for s_d, e_d in deform_ranges if 0 <= s_d < e_d <= full_n]
            used_wp_save = False
            if def_ranges:
                try:
                    import warp as wp  # noqa: PLC0415

                    if isinstance(pq_full, wp.array):
                        saved_wp = []
                        has_qd = isinstance(pqd_full, wp.array) and len(pqd_full) == full_n
                        for s_d, e_d in def_ranges:
                            cnt = e_d - s_d
                            q_buf = wp.empty(cnt, dtype=pq_full.dtype, device=pq_full.device)
                            wp.copy(q_buf, pq_full, dest_offset=0, src_offset=s_d, count=cnt)
                            qd_buf = None
                            if has_qd:
                                qd_buf = wp.empty(cnt, dtype=pqd_full.dtype, device=pqd_full.device)
                                wp.copy(qd_buf, pqd_full, dest_offset=0, src_offset=s_d, count=cnt)
                            saved_wp.append((s_d, cnt, q_buf, qd_buf))
                        proj_fn(s0, s0, dt)
                        for s_d, cnt, q_buf, qd_buf in saved_wp:
                            wp.copy(pq_full, q_buf, dest_offset=s_d, src_offset=0, count=cnt)
                            if qd_buf is not None:
                                wp.copy(pqd_full, qd_buf, dest_offset=s_d, src_offset=0, count=cnt)
                        used_wp_save = True
                except Exception:
                    used_wp_save = False
            if not used_wp_save:
                pq_np = pq_full.numpy()
                pqd_np = pqd_full.numpy() if pqd_full is not None and len(pqd_full) == full_n else None
                saved_np = [
                    (s_d, e_d, pq_np[s_d:e_d].copy(), pqd_np[s_d:e_d].copy() if pqd_np is not None else None)
                    for s_d, e_d in def_ranges
                ]
                proj_fn(s0, s0, dt)
                if saved_np:
                    pq_after = pq_full.numpy().copy()
                    pqd_after = pqd_full.numpy().copy() if pqd_full is not None and len(pqd_full) == full_n else None
                    for s_d, e_d, q_sav, qd_sav in saved_np:
                        pq_after[s_d:e_d] = q_sav
                        if pqd_after is not None and qd_sav is not None:
                            pqd_after[s_d:e_d] = qd_sav
                    pq_full.assign(pq_after)
                    if pqd_after is not None:
                        pqd_full.assign(pqd_after)
            extra["mpm_project_outside_active"] = True
            return

        f_ranges = [(int(fl.particle_range[0]), int(fl.particle_range[1])) for fl in md.fluids]
        f_ranges = [(s, e) for s, e in f_ranges if e > s]
        if mpm_view is None or not f_ranges:
            return
        ms = min(s for s, _ in f_ranges)
        me = max(e for _, e in f_ranges)
        m_count = me - ms
        if m_count != view_n:
            return
        if engine.mpm_projection_state is None and hasattr(mpm_view, "state"):
            engine.mpm_projection_state = mpm_view.state()
        ps = engine.mpm_projection_state
        if ps is None or getattr(ps, "particle_q", None) is None:
            return
        used_wp_slice = False
        try:
            import warp as wp  # noqa: PLC0415

            if isinstance(pq_full, wp.array) and isinstance(ps.particle_q, wp.array):
                wp.copy(ps.particle_q, pq_full, dest_offset=0, src_offset=ms, count=m_count)
                has_qd = isinstance(pqd_full, wp.array) and isinstance(getattr(ps, "particle_qd", None), wp.array)
                if has_qd:
                    wp.copy(ps.particle_qd, pqd_full, dest_offset=0, src_offset=ms, count=m_count)
                proj_fn(ps, ps, dt)
                wp.copy(pq_full, ps.particle_q, dest_offset=ms, src_offset=0, count=m_count)
                if has_qd:
                    wp.copy(pqd_full, ps.particle_qd, dest_offset=ms, src_offset=0, count=m_count)
                used_wp_slice = True
        except Exception:
            used_wp_slice = False
        if not used_wp_slice:
            pq_np = pq_full.numpy()
            ps.particle_q.assign(pq_np[ms:me])
            has_qd = pqd_full is not None and getattr(ps, "particle_qd", None) is not None
            if has_qd:
                ps.particle_qd.assign(pqd_full.numpy()[ms:me])
            proj_fn(ps, ps, dt)
            pq_out = pq_full.numpy().copy()
            pq_out[ms:me] = ps.particle_q.numpy()
            pq_full.assign(pq_out)
            if has_qd:
                pqd_out = pqd_full.numpy().copy()
                pqd_out[ms:me] = ps.particle_qd.numpy()
                pqd_full.assign(pqd_out)
        extra["mpm_project_outside_active"] = True
    except Exception as exc:
        extra.setdefault("mpm_project_outside_error", str(exc)[:200])
