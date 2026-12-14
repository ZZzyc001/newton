# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MPMAssembler: ``SolverImplicitMPM`` configuration (grid, capacity, pressure budget, wall push-back, density projection).

``voxel_size_m``, ``fluid_reference_scales``, ``pressure_iteration_budget``, ``mpm_recipe`` and
``continuum_boundary_recipe`` are pure Python; ``make_config``, ``set_projection_particles``
and ``instantiate_implicit_mpm`` import Warp / Newton lazily.

Every route takes the pressure budget of ``pressure_iteration_budget`` (tolerance from ``UserPreference.conservation_tol``;
Gauss-Seidel-rate cap on the projected Gauss-Seidel routes, Krylov-rate cap on the tri-media route); the grid cell follows
from the particle spacing only. The standalone and rigid + MPM
routes add the v1.1 boundary treatment (``continuum_boundary_recipe``): in-step swept wall push-back with single-source
impulse booking, the thin-wall transfer mask and, for liquids, the implicit density projection (IDP) whose tolerance is
the one-particle volume-fraction quantum and whose iteration cap is the Krylov bound of the grid Poisson operator; native
volume recovery is kept only where a granular continuum shares the grid. The tri-media route takes the same treatment on
a sparse grid padded by the transfer stencil only (``halo_grid_recipe``, ``stencil_halo_cells``), identical per world
at any world count (cloth + continuum scenes without a dynamic body included); no route keeps a post-step projection.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..policy import PRESSURE_CHECK_BATCH
from . import continuum_geometry
from . import legacy_calibration as LC
from . import routing

__all__ = [
    "V11_CONFIG_FIELDS",
    "attach_inflow_emitters",
    "continuum_boundary_recipe",
    "fixed_grid_padding_m",
    "fluid_reference_scales",
    "halo_grid_recipe",
    "inflow_emitter_specs",
    "inflow_pool_box",
    "instantiate_implicit_mpm",
    "make_config",
    "mpm_recipe",
    "pressure_iteration_budget",
    "pressure_vcycle_levels",
    "seeding_height_m",
    "set_projection_particles",
    "stencil_halo_cells",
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


# PRESSURE_CHECK_BATCH is imported from runtime.policy (mirrors solve_rheology._GRAPH_SOLVE_GRANULARITY).


def seeding_height_m(md: Any) -> float:
    """Vertical extent [m] of the fluid seeding boxes (the depth of the seeded liquid; 0 without fluids)."""
    boxes = [b for fl in md.fluids for b in fl.seeding_boxes()]
    if not boxes:
        return 0.0
    lo = min(float(b[0][2]) for b in boxes)
    hi = max(float(b[1][2]) for b in boxes)
    return max(0.0, hi - lo)


def pressure_vcycle_levels(n_cells: float) -> int:
    """Levels of the pressure V-cycle: 2 x 2 x 2 aggregation until one aggregate spans the fluid extent of ``n_cells``
    cells (``ceil(log2 n) + 1``; 0 below two cells, where there is nothing to coarsen)."""
    n = float(n_cells)
    if not math.isfinite(n) or n < 2.0:
        return 0
    return int(math.ceil(math.log2(n))) + 1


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
    """Pressure tolerance, iteration cap and pressure-correction levels of the implicit MPM solve.

    ``tol_p = conservation_tol / max(1, Z)`` keeps the interface momentum residual of an impedance ratio ``Z``
    within the conservation tolerance (``Z``: the interface added-mass ratio ``z_ratio`` of the coupling recipe when given,
    else the descriptor's impedance ratio). Over the fluid extent of ``n = L_f / dx`` cells (``L_f`` from
    ``fluid_reference_scales``) with the initial residual ``r0 = min(1, v_ref dt / dx)`` (cell CFL number):

    - The rheology solve iterates projected colored Gauss-Seidel sweeps. A sweep contracts the lowest pressure mode of the
      span by the Gauss-Seidel spectral radius ``cos^2(pi / n) ~ 1 - (pi / n)^2`` (``(n / pi)^2`` sweeps per e-fold), times
      ``1 + Z`` when a dynamic piston closes the column (``confined_piston``: its rigid mode joins the pressure operator
      with the added-mass weight ``Z``), so the cap is the Gauss-Seidel bound
      ``k = ceil((n / pi)^2 (1 + Z)_confined ln(r0 / tol_p)) * iteration_scale``; the device convergence check stops earlier.
      Every Gauss-Seidel route takes this cap: the pressure correction (``"colored_gs_vcycle"``, the default) can shorten a
      solve only by converging it earlier, never by a lower cap (v1.1 A/B job 9609433: a floating box in a 10-cell tank
      sank at the former Krylov-rate cap and floated at this one).
    - ``"colored_gs_vcycle"`` (default) carries the contact-aware multilevel pressure correction on
      ``pressure_vcycle_levels(n)`` levels (2 x 2 x 2 aggregation until one aggregate spans the extent) uniformly
      across both liquid and granular continua, gated at runtime on spherical residual dominance
      (``2 ||r_sph||^2 >= ||r||^2``) so deviatoric-dominated sweeps retain uninterrupted momentum while spherical
      compression stalls receive coarse correction. When no continuum cell lies at least ``PRESSURE_CHECK_BATCH`` cells
      below a free surface (``n_D = H_f / dx < PRESSURE_CHECK_BATCH``, the seeding height; a column closed by a dynamic
      piston has no free surface: ``n_D = n``), the sweeps of the first batch already carry a pressure change across
      the whole span (one cell per sweep) before the first convergence check, so no coarse level carries anything the
      batch has not, and the scene takes no levels (levels 0: no correction recorded in its solve). ``"colored_gs"``
      (opt-out, ``UserPreference.pressure_vcycle = False``) runs the plain sweeps (levels 0).
    - Without a rheology solver label (the tri-media route) the Krylov-rate bound
      ``ceil(0.5 sqrt(kappa) ln(2 r0 / tol_p))``, ``sqrt(kappa) = 2 n / pi``, is kept, without a correction.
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
    gs_route = rheology_solver in ("colored_gs", "colored_gs_vcycle")
    if gs_route:
        k = math.ceil((0.5 * sqrt_kappa) ** 2 * math.log(max(1.0, r0 / tol_p)))
    else:
        k = math.ceil(0.5 * sqrt_kappa * math.log(max(1.0, 2.0 * r0 / tol_p)))
    k = max(1, int(math.ceil(k * max(1.0, float(pref.iteration_scale)))))
    n_dirichlet = n_cells if confined_piston else max(1.0, seeding_height_m(md) / float(dx))
    levels = 0
    if rheology_solver == "colored_gs_vcycle" and n_dirichlet >= PRESSURE_CHECK_BATCH:
        levels = pressure_vcycle_levels(n_cells)
    return {"tolerance": float(tol_p), "max_iterations": k, "n_cells": n_cells, "r0": r0, "v_ref": v_ref,
            "rheology_solver": rheology_solver, "pressure_levels": levels, "n_dirichlet": n_dirichlet}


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

    out = {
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
    if inflow_emitter_specs(md):
        # Pool particles not yet released are inactive: only the active particles may allocate cells
        out["grid_active_points"] = True
    return out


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

    mc.lazy_vdb_cache = bool(recipe.get("lazy_vdb_cache", True))
    if hasattr(mc, "exact_grid_reuse"):
        mc.exact_grid_reuse = bool(recipe.get("exact_grid_reuse", False))
    if hasattr(mc, "grid_active_points"):
        mc.grid_active_points = bool(recipe.get("grid_active_points", False))
    mc.lazy_vdb_halo = int(plan.buffers.lazy_vdb_halo) if plan is not None else LC.MPM_LAZY_VDB_HALO_DEFAULT
    mc.domain_max_coord = LC.MPM_DOMAIN_MAX_COORD_M
    levels = int((recipe.get("pressure_budget") or {}).get("pressure_levels", 0) or 0)
    if hasattr(mc, "pressure_multigrid_levels"):
        mc.pressure_multigrid_levels = levels
        extra["mpm_pressure_vcycle_levels"] = levels
    elif levels:
        extra.setdefault("mpm_config_fields_missing_in_venv", []).append("pressure_multigrid_levels")
    if plan is not None:
        # ColoredBlockGatherP2G needs a dense grid and is not on the step path; the fem gather is order-independent
        want_colored_p2g = False
        # The coarse-voxel Krylov preconditioner of the rheology solver only serves Krylov solver stages, which the MPM
        # routes do not take (KNOWN_ISSUES C1); no plan selects it
        want_coarse_precond = False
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


def stencil_halo_cells() -> int:
    """Grid padding [cells] that the particle transfers need around the cells holding particles.

    The quadratic B-spline deposit of a particle (order 2, support half-width ``(order + 1) / 2 = 1.5`` cells, the
    phase-fraction and P2G kernel) reaches the centres of the cells at index distance 1 from its own cell only: a
    centre at distance 2 lies at least ``1.5 h`` away. The Q1 velocity nodes of every particle cell then have all 8
    incident cells allocated, so collider rasterization sees every node the particles touch. Hence
    ``ceil(support - 1/2) = 1``.
    """
    order = 2
    support = (order + 1) / 2.0
    return int(math.ceil(support - 0.5))


def halo_grid_recipe(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """``recipe`` with the stencil-halo grid of the tri-media route (sparse grids only; fixed grids keep their headroom).

    Each step uses exactly the cells of the particles dilated by :func:`stencil_halo_cells` (no capacity
    reservation, no growth from the sparse-grid padding cap), and the lazy topology reuse (which pads by its own halo
    and keeps a previous grid) is off, so a world's grid is the same function of its own particles at one world (plain
    sparse allocation) and inside a batch (one x-shift build of all worlds). Only the active particles activate cells
    (``grid_active_points``, both builds): the kinematic liner's vertices and particles not yet released carry no mass
    on the grid, and the liner reaches the continuum through its rasterized collider on the continuum's own cells.
    The plain sparse allocation keeps the previous grid when the particles activate exactly its cells
    (``exact_grid_reuse``: the grid a rebuild would produce, so the results are those of rebuilding every step; it
    saves the allocation, the function-space partitions and their host synchronizations on the steps where no cell
    enters or leaves the set).
    """
    out = dict(recipe)
    if out.get("grid_type") == "sparse":
        out["grid_padding"] = stencil_halo_cells()
    out["lazy_vdb_cache"] = False
    out["exact_grid_reuse"] = True
    out["grid_active_points"] = True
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


def inflow_emitter_specs(md: Any) -> List[Dict[str, Any]]:
    """Inflow nozzles of the scene: liquid entities whose ``params["inflow"]`` describes a continuous emitter.

    Each entry holds the keyword arguments of ``SolverImplicitMPM.add_particle_emitter`` for the entity's world-0
    particle range (its pre-allocated pool). ``inflow`` keys (SI): ``nozzle_pos_m``, ``nozzle_radius_m``,
    ``velocity_m_s``, ``volume_rate_m3_s``, optional ``start_time_s`` and ``duration_s``.
    """
    out: List[Dict[str, Any]] = []
    for fl in md.fluids:
        inf = (fl.params or {}).get("inflow")
        if not isinstance(inf, dict):
            continue
        s, e = int(fl.particle_range[0]), int(fl.particle_range[1])
        out.append({
            "begin": s,
            "count": max(0, e - s),
            "nozzle_pos": [float(v) for v in inf["nozzle_pos_m"]],
            "nozzle_radius": float(inf["nozzle_radius_m"]),
            "velocity": [float(v) for v in inf["velocity_m_s"]],
            "volume_rate": float(inf["volume_rate_m3_s"]),
            "rest_density": float(fl.density_kg_m3),
            "start_time": float(inf.get("start_time_s", 0.0)),
            "duration": float(inf.get("duration_s", math.inf)),
        })
    return out


def inflow_pool_box(inflow: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    """Seeding box of an inflow nozzle's particle pool: a cube holding exactly the volume the nozzle delivers.

    The volume is ``Q * duration`` (``volume_rate_m3_s``, finite ``duration_s``); the cube (side ``V^(1/3)``) sits upstream of
    the exit, touching its centre, so the pool's rest volume ``m_p / rho_0`` per particle times the pool size is the
    delivered volume. Its particles are released through the nozzle by the emitter; the box itself is never simulated.
    """
    volume = float(inflow["volume_rate_m3_s"]) * float(inflow["duration_s"])
    if not (volume > 0.0 and math.isfinite(volume)):
        raise ValueError("inflow pool needs a positive rate and a finite duration")
    side = volume ** (1.0 / 3.0)
    v = np.asarray(inflow["velocity_m_s"], dtype=np.float64)
    centre = np.asarray(inflow["nozzle_pos_m"], dtype=np.float64) - 0.5 * side * v / np.linalg.norm(v)
    return [float(c - 0.5 * side) for c in centre], [float(c + 0.5 * side) for c in centre]


def attach_inflow_emitters(engine: Any, solver: Any) -> None:
    """Register the scene's inflow nozzles on the MPM solver (after construction; every world gets its own pool)."""
    specs = inflow_emitter_specs(engine.metadata)
    if not specs:
        return
    if not callable(getattr(solver, "add_particle_emitter", None)):
        raise RuntimeError("the MPM solver has no particle emitter (continuous inflow unsupported in this build)")
    md = engine.metadata
    nworld = max(1, int(md.num_worlds))
    n = int(getattr(engine.model, "particle_count", 0) or 0)
    ppw = int(md.particles_per_world) if int(md.particles_per_world) > 0 else n // nworld
    described = []
    for sp in specs:
        if sp["count"] <= 0:
            continue
        em = solver.add_particle_emitter(**sp, world_count=nworld, world_stride=ppw)
        described.append(em.describe())
    engine.extra["inflow_emitters"] = described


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
    attach_inflow_emitters(engine, solver)
    return solver, None
