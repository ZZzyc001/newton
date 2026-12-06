# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Legacy calibration registry: every numeric conditioning constant ported from the Phase-0 front-end.

Each constant is a module attribute registered with its provenance (``origin``: file and line at
commit ``cef0c17c``) and its category (``retire_in``), either the Phase-3 stage that replaces it with a derived
quantity or the non-retiring category:

- ``"3.2"``: elastic / cloth discretization, OGC contact, Tier C coupling (fully retired by Stage 3.2);
- ``"3.3"``: analytic seal finder and activation, MPM pressure budgets, volume recovery (still in use, see below);
- ``"3.4"``: multi-rate / tri-media coupling, the legacy proxy route and the VBD self-contact sizing;
- ``"keep"`` (:data:``NON_RETIRING``): values that are not physical tuning (authoring defaults for omitted inputs,
  numeric guards, buffer-growth and launch-scheduling policy, MuJoCo fallback sizing) or that stay by design
  (documented algorithmic policy and conventional physical values); each carries a ``justification``, prefixed
  ``"policy:"`` / ``"physics:"`` for the by-design entries.

Stage 3.1 retired its rigid conditioning constants (CFL, contact gap, gap gate, restitution threshold, iteration
counts, constraint-row bounds, batch padding and the sleeping switch): they are derived in
:mod:``rigid_conditioning`` now. Stage 3.2 retired every elastic / cloth / OGC / Tier C calibration constant (no
``"3.2"`` entry remains): the OGC solver derives them from physics and ``UserPreference.conservation_tol``
(``solvers/elastic_ogc/ogc_physics.py``).

Stage 3.3 derived the seal activation (``0 < min_feature <= r_s dx``), the MPM pressure budget (Krylov bound from
``conservation_tol``), the grid refinement and the volume-recovery target (rest packing fraction with boundary-biased
cells masked), but could not retire the legacy constants without regressions on the core continuum cards (volume
drift on large tanks, newly sealed 0.5-1-voxel walls, piston-passage refinement). Stage 3.3-lite keeps the oriented
seal primitives for geometry the axis-aligned finder cannot express and restores the legacy finder, activation
threshold, volume-recovery targets (0.91 / 0.96, recovery-time caps, the large-FSI particle-count branch) and MPM
iteration / tolerance / voxel recipes: those entries stay in category ``"3.3"`` (note suffix ``_KEPT_33``). Scenes using
the oriented primitives (no legacy seal configuration exists for them) take the derived Stage 3.3 recipe
(``SEAL_RESOLUTION_VOXELS``, non-retiring). Grid sizing, capacity, sampling conventions and guards became
non-retiring in Stage 3.3.

Builders reference these names (``LC.<NAME>``) instead of bare literals. Values keep the exact Python
type of the original literal (``int`` vs ``float``) so solver constructor arguments stay identical.
Pure Python; importable without Warp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

__all__ = ["CATEGORIES", "NON_RETIRING", "LegacyConstant", "RETIRE_STAGES", "registry"]

RETIRE_STAGES = ("3.2", "3.3", "3.4")
NON_RETIRING = "keep"
CATEGORIES = (*RETIRE_STAGES, NON_RETIRING)


@dataclass(frozen=True)
class LegacyConstant:
    """Provenance record of one ported constant."""

    name: str
    value: Any
    origin: str
    retire_in: str
    note: str = ""
    justification: str = ""


_REGISTRY: Dict[str, LegacyConstant] = {}


def _c(name: str, value: Any, origin: str, retire_in: str, note: str = "", justification: str = "") -> Any:
    if retire_in not in CATEGORIES:
        raise ValueError(f"{name}: unknown category {retire_in!r}")
    if retire_in == NON_RETIRING and not justification:
        raise ValueError(f"{name}: a non-retiring constant needs a justification")
    if name in _REGISTRY:
        raise ValueError(f"{name}: duplicate legacy constant")
    _REGISTRY[name] = LegacyConstant(
        name=name, value=value, origin=f"{origin} @cef0c17c", retire_in=retire_in, note=note, justification=justification
    )
    return value


# Justifications of the non-retiring categories
_J_DEFAULT = "authoring default completing an omitted scene input (not solver tuning)"
_J_GUARD = "numeric guard against degenerate inputs (no effect on well-posed scenes)"
_J_GROWTH = "contact-buffer growth policy of the RuntimeGovernor (capacity management; solutions unchanged)"
_J_SCHED = "host launch / polling cadence of CUDA-graph chunks (performance only; solutions unchanged)"
_J_MUJOCO = "MuJoCo Warp fallback sizing and conventions, identical to newton_main (fallback route only)"
_J_INPUT = "authoring default or sanitization of an omitted / out-of-range scene input (not solver tuning)"
_J_CAPACITY = "grid capacity / padding / coordinate-range allocation (memory layout; solutions unchanged when not exceeded)"
_J_CONVENTION = (
    "MPM sampling convention: two particles per cell per axis (8 per quadratic B-spline cell), which maps the authored "
    "particle spacing to the grid"
)
_J_ENVELOPE = (
    "grid-resolution envelope of the target hardware (memory floor / coarsest admissible cell); clamps the authored "
    "spacing request only"
)
_J_LAYOUT = "selection between the fixed and sparse storage of the same grid cells (performance; solutions unchanged)"

# Note suffix of the 3.3 entries that Stage 3.3 derived but could not retire without regressions
_KEPT_33 = " [Stage 3.3 could not retire it without regressions; legacy value restored by 3.3-lite]"


def registry() -> Dict[str, LegacyConstant]:
    """Copy of the registry (name -> ``LegacyConstant``)."""
    return dict(_REGISTRY)


# ---------------------------------------------------------------------------
# Rigid front-end defaults, numeric guards, governor / scheduling policy, MuJoCo fallback (non-retiring)
# ---------------------------------------------------------------------------

DEFAULT_BOX_HALF_EXTENT_M = _c("DEFAULT_BOX_HALF_EXTENT_M", 0.05, "willsim_adapter.py:139", NON_RETIRING, "box half extent when authored geometry omits it", _J_DEFAULT)
DEFAULT_PRIMITIVE_RADIUS_M = _c("DEFAULT_PRIMITIVE_RADIUS_M", 0.05, "willsim_adapter.py:142", NON_RETIRING, "sphere/capsule/cylinder/sub-shape radius default", _J_DEFAULT)
DEFAULT_PRIMITIVE_HEIGHT_M = _c("DEFAULT_PRIMITIVE_HEIGHT_M", 0.1, "willsim_adapter.py:146", NON_RETIRING, "capsule/cylinder height default", _J_DEFAULT)
DEFAULT_OPEN_BOX_INNER_SIZE_M = _c("DEFAULT_OPEN_BOX_INNER_SIZE_M", 0.2, "willsim_adapter.py:149", NON_RETIRING, "open container inner size default (characteristic extents)", _J_DEFAULT)
DEFAULT_OPEN_BOX_WALL_THICKNESS_M = _c("DEFAULT_OPEN_BOX_WALL_THICKNESS_M", 0.02, "willsim_adapter.py:150", NON_RETIRING, "open container wall thickness default (characteristic extents)", _J_DEFAULT)
DEFAULT_UNKNOWN_EXTENT_M = _c("DEFAULT_UNKNOWN_EXTENT_M", 0.1, "willsim_adapter.py:155", NON_RETIRING, "extent of primitives without explicit dimensions", _J_DEFAULT)
DEFAULT_BODY_MASS_KG = _c("DEFAULT_BODY_MASS_KG", 1.0, "willsim_adapter.py:994", NON_RETIRING, "mass of bodies with neither mass nor density", _J_DEFAULT)
INTROSPECT_MASS_FLOOR_KG = _c("INTROSPECT_MASS_FLOOR_KG", 1.0e-6, "willsim_adapter.py:1021", NON_RETIRING, "body mass floor", _J_GUARD)
RESTITUTION_ASSIGN_TOL = _c("RESTITUTION_ASSIGN_TOL", 1e-9, "willsim_adapter.py:1333", NON_RETIRING, "restitution write threshold", _J_GUARD)
GOVERNOR_BUFFER_HIGH_WATERMARK = _c("GOVERNOR_BUFFER_HIGH_WATERMARK", 0.80, "willsim_adapter.py:1466", NON_RETIRING, "RuntimeGovernor contact-buffer watermark", _J_GROWTH)
SPRING_AXIS_NORM_EPS = _c("SPRING_AXIS_NORM_EPS", 1.0e-12, "willsim_adapter.py:2513", NON_RETIRING, "spring axis degeneracy guard", _J_GUARD)
CONTACT_RESIZE_OCCUPANCY = _c("CONTACT_RESIZE_OCCUPANCY", 0.80, "willsim_adapter.py:2676", NON_RETIRING, "occupancy triggering a governor resize check", _J_GROWTH)
CONTACT_GROWTH_FACTOR = _c("CONTACT_GROWTH_FACTOR", 2.0, "willsim_adapter.py:2690", NON_RETIRING, "contact capacity growth factor", _J_GROWTH)
CONTACT_GROWTH_PAD = _c("CONTACT_GROWTH_PAD", 1024, "willsim_adapter.py:2690", NON_RETIRING, "contact capacity growth pad", _J_GROWTH)
CONTACT_REGROWTH_FACTOR = _c("CONTACT_REGROWTH_FACTOR", 2, "willsim_adapter.py:2704", NON_RETIRING, "contact capacity regrowth factor after a second overflow", _J_GROWTH)
CONTACT_REGROWTH_PAD = _c("CONTACT_REGROWTH_PAD", 2048, "willsim_adapter.py:2704", NON_RETIRING, "contact capacity regrowth pad", _J_GROWTH)
STEEL_EAGER_RESIZE_WARMUP_STEPS = _c("STEEL_EAGER_RESIZE_WARMUP_STEPS", 4, "willsim_adapter.py:2769", NON_RETIRING, "steps with per-substep capacity guard", _J_SCHED)
STEEL_OBSERVABLE_TAIL_STEPS = _c("STEEL_OBSERVABLE_TAIL_STEPS", 2, "willsim_adapter.py:2777", NON_RETIRING, "even observable tail after graphed chunks", _J_SCHED)
STEEL_GRAPH_CHUNK_MIN_STEPS = _c("STEEL_GRAPH_CHUNK_MIN_STEPS", 10, "willsim_adapter.py:2777", NON_RETIRING, "chunk length using an observable tail", _J_SCHED)
GRAPH_PAIRS_LARGE = _c("GRAPH_PAIRS_LARGE", 4, "willsim_adapter.py:2800", NON_RETIRING, "ping-pong pairs per captured graph for long chunks", _J_SCHED)
GRAPH_PAIRS_LARGE_MIN_STEPS = _c("GRAPH_PAIRS_LARGE_MIN_STEPS", 8, "willsim_adapter.py:2800", NON_RETIRING, "remaining steps for the large graph", _J_SCHED)
GRAPH_PAIRS_MEDIUM = _c("GRAPH_PAIRS_MEDIUM", 2, "willsim_adapter.py:2800", NON_RETIRING, "ping-pong pairs per captured graph for medium chunks", _J_SCHED)
GRAPH_PAIRS_MEDIUM_MIN_STEPS = _c("GRAPH_PAIRS_MEDIUM_MIN_STEPS", 4, "willsim_adapter.py:2800", NON_RETIRING, "remaining steps for the medium graph", _J_SCHED)
POLL_EVERY_SUBSTEP_MAX_CHUNK = _c("POLL_EVERY_SUBSTEP_MAX_CHUNK", 16, "willsim_adapter.py:2863", NON_RETIRING, "chunk length polled every substep", _J_SCHED)
CONTACT_NORMAL_MIN_NORM = _c("CONTACT_NORMAL_MIN_NORM", 1e-9, "willsim_adapter.py:2978", NON_RETIRING, "degenerate contact normal guard", _J_GUARD)
TIMING_GRAPH_PAIRS = _c("TIMING_GRAPH_PAIRS", 5, "willsim_adapter.py:3131", NON_RETIRING, "ping-pong pairs per pure-timing graph", _J_SCHED)
GRAPH_DT_MATCH_TOL_S = _c("GRAPH_DT_MATCH_TOL_S", 1e-12, "newton_adapter.py:5420", NON_RETIRING, "graph substep match tolerance", _J_GUARD)
MUJOCO_NCONMAX_CEIL_LARGE_N = _c("MUJOCO_NCONMAX_CEIL_LARGE_N", 65536, "newton_adapter.py:1617", NON_RETIRING, "MuJoCo contact ceiling for N > 1200 bodies", _J_MUJOCO)
MUJOCO_NCONMAX_CEIL = _c("MUJOCO_NCONMAX_CEIL", 131072, "newton_adapter.py:1617", NON_RETIRING, "MuJoCo contact ceiling", _J_MUJOCO)
MUJOCO_LARGE_N_BODIES = _c("MUJOCO_LARGE_N_BODIES", 1200, "newton_adapter.py:1617", NON_RETIRING, "body count of the reduced ceiling", _J_MUJOCO)
MUJOCO_NCONMAX_MIN = _c("MUJOCO_NCONMAX_MIN", 1024, "newton_adapter.py:1618", NON_RETIRING, "MuJoCo contact floor (single world)", _J_MUJOCO)
MUJOCO_CONTACTS_PER_BODY = _c("MUJOCO_CONTACTS_PER_BODY", 96, "newton_adapter.py:1618", NON_RETIRING, "MuJoCo contacts per body (single world)", _J_MUJOCO)
MUJOCO_NJMAX_MIN = _c("MUJOCO_NJMAX_MIN", 4096, "newton_adapter.py:1619", NON_RETIRING, "MuJoCo constraint floor (single world)", _J_MUJOCO)
MUJOCO_CONSTRAINTS_PER_CONTACT = _c("MUJOCO_CONSTRAINTS_PER_CONTACT", 4, "newton_adapter.py:1619", NON_RETIRING, "MuJoCo constraint rows per contact", _J_MUJOCO)
MUJOCO_NCONMAX_MIN_BATCHED = _c("MUJOCO_NCONMAX_MIN_BATCHED", 64, "newton_adapter.py:1621", NON_RETIRING, "MuJoCo contact floor per world (batched)", _J_MUJOCO)
MUJOCO_CONTACTS_PER_BODY_BATCHED = _c("MUJOCO_CONTACTS_PER_BODY_BATCHED", 16, "newton_adapter.py:1621", NON_RETIRING, "MuJoCo contacts per body (batched)", _J_MUJOCO)
MUJOCO_NJMAX_MIN_BATCHED = _c("MUJOCO_NJMAX_MIN_BATCHED", 256, "newton_adapter.py:1622", NON_RETIRING, "MuJoCo constraint floor per world (batched)", _J_MUJOCO)
MUJOCO_NCONMAX_SCALED_CEIL = _c("MUJOCO_NCONMAX_SCALED_CEIL", 524288, "newton_adapter.py:1627", NON_RETIRING, "MuJoCo scaled contact ceiling", _J_MUJOCO)
MUJOCO_NJMAX_SCALED_CEIL = _c("MUJOCO_NJMAX_SCALED_CEIL", 2097152, "newton_adapter.py:1628", NON_RETIRING, "MuJoCo scaled constraint ceiling", _J_MUJOCO)
MUJOCO_LS_ITERATIONS_MIN = _c("MUJOCO_LS_ITERATIONS_MIN", 10, "newton_adapter.py:1634", NON_RETIRING, "MuJoCo line-search iterations floor", _J_MUJOCO)
MUJOCO_LS_ITERATIONS_FACTOR = _c("MUJOCO_LS_ITERATIONS_FACTOR", 2, "newton_adapter.py:1634", NON_RETIRING, "MuJoCo line-search iterations per iteration", _J_MUJOCO)
MUJOCO_FRICTIONLESS_MU = _c("MUJOCO_FRICTIONLESS_MU", 1e-9, "newton_adapter.py:4099", NON_RETIRING, "friction below which condim = 1", _J_MUJOCO)
MUJOCO_LIMIT_MATCH_TOL = _c("MUJOCO_LIMIT_MATCH_TOL", 1e-4, "newton_adapter.py:4158", NON_RETIRING, "joint-limit range match tolerance", _J_MUJOCO)
MUJOCO_LIMIT_RESTITUTION_MIN = _c("MUJOCO_LIMIT_RESTITUTION_MIN", 1e-6, "newton_adapter.py:4169", NON_RETIRING, "restitution enabling the limit solimp override", _J_MUJOCO)
MUJOCO_LIMIT_SOLIMP = _c("MUJOCO_LIMIT_SOLIMP", (0.94, 0.982, 0.001, 0.5, 2.0), "newton_adapter.py:4170", NON_RETIRING, "joint-limit solimp for restitutive limits", _J_MUJOCO)
MUJOCO_ITERATION_OVERFLOW_BITS = _c("MUJOCO_ITERATION_OVERFLOW_BITS", (9, 10), "newton_adapter.py:5169", NON_RETIRING, "overflow bits meaning solver / line-search iteration exhaustion", _J_MUJOCO)

# ---------------------------------------------------------------------------
# Elastic / cloth / OGC / Tier C (retired in 3.2; VBD self-contact sizing re-tagged to 3.4)
# ---------------------------------------------------------------------------

VBD_DEFAULT_CLOTH_THICKNESS_M = _c("VBD_DEFAULT_CLOTH_THICKNESS_M", 0.001, "newton_adapter.py:1655", "3.4", "cloth thickness default for self-contact sizing")
VBD_SELF_CONTACT_GAP_MIN_M = _c("VBD_SELF_CONTACT_GAP_MIN_M", 0.0005, "newton_adapter.py:1656", "3.4", "self-contact gap floor")
VBD_SELF_CONTACT_GAP_MAX_M = _c("VBD_SELF_CONTACT_GAP_MAX_M", 0.003, "newton_adapter.py:1656", "3.4", "self-contact gap cap")
VBD_SELF_CONTACT_MARGIN_MIN_M = _c("VBD_SELF_CONTACT_MARGIN_MIN_M", 0.001, "newton_adapter.py:1657", "3.4", "self-contact margin floor")
VBD_SELF_CONTACT_MARGIN_MAX_M = _c("VBD_SELF_CONTACT_MARGIN_MAX_M", 0.004, "newton_adapter.py:1657", "3.4", "self-contact margin cap")
VBD_SELF_CONTACT_MARGIN_FACTOR = _c("VBD_SELF_CONTACT_MARGIN_FACTOR", 2.0, "newton_adapter.py:1657", "3.4", "self-contact margin per gap")

# ---------------------------------------------------------------------------
# Continuum grid, seals, volume recovery (3.3). Grid sizing, capacity, conventions and guards are non-retiring;
# the seal finder / activation, MPM pressure budget and volume-recovery constants stay "3.3": Stage 3.3 derived
# them but could not retire them without regressions, so Stage 3.3-lite restores the legacy values (see module doc)
# ---------------------------------------------------------------------------

QUAT_NORM_EPS = _c("QUAT_NORM_EPS", 1.0e-12, "newton_adapter.py:111", NON_RETIRING, "degenerate quaternion guard", justification=_J_GUARD)
AXIS_NORM_EPS = _c("AXIS_NORM_EPS", 1.0e-9, "willsim_adapter.py:456", NON_RETIRING, "degenerate joint axis guard", justification=_J_GUARD)
VERTICAL_AXIS_MIN_FRACTION = _c("VERTICAL_AXIS_MIN_FRACTION", 0.90, "willsim_adapter.py:456", "3.3", "|axis_z| / |axis| above which a joint axis counts as vertical (also Tier C spring and suspended-container spring detection)" + _KEPT_33)
VESSEL_MIN_WALL_COUNT = _c("VESSEL_MIN_WALL_COUNT", 4, "willsim_adapter.py:194", "3.3", "minimum box sub-shapes forming a compound vessel" + _KEPT_33)
VESSEL_WALL_OFFSET_EPS_M = _c("VESSEL_WALL_OFFSET_EPS_M", 1e-6, "willsim_adapter.py:206", "3.3", "wall local-offset sign threshold" + _KEPT_33)
VESSEL_FLOOR_SLAB_HEIGHT_FRACTION = _c("VESSEL_FLOOR_SLAB_HEIGHT_FRACTION", 0.25, "willsim_adapter.py:240", "3.3", "floor slab height fraction of wall height" + _KEPT_33)
VESSEL_FLOOR_Z_TOL_M = _c("VESSEL_FLOOR_Z_TOL_M", 0.05, "willsim_adapter.py:240", "3.3", "floor slab top tolerance above the wall bottom" + _KEPT_33)
VESSEL_BAFFLE_INSIDE_TOL_M = _c("VESSEL_BAFFLE_INSIDE_TOL_M", 1e-4, "willsim_adapter.py:244", "3.3", "interior divider containment tolerance" + _KEPT_33)
VESSEL_STANDALONE_BAFFLE_XY_TOL_M = _c("VESSEL_STANDALONE_BAFFLE_XY_TOL_M", 0.01, "willsim_adapter.py:277", "3.3", "standalone baffle cavity containment tolerance" + _KEPT_33)
VESSEL_STANDALONE_BAFFLE_STRICT_TOL_M = _c("VESSEL_STANDALONE_BAFFLE_STRICT_TOL_M", 1e-3, "willsim_adapter.py:281", "3.3", "standalone baffle strict-interior / z-overlap tolerance" + _KEPT_33)
SEAL_MIN_POSITIVE_GAP_M = _c("SEAL_MIN_POSITIVE_GAP_M", 1.0e-6, "willsim_adapter.py:323", "3.3", "smallest gap/thickness counted as a sub-voxel feature" + _KEPT_33)
SEAL_CHAMBER_TOL_M = _c("SEAL_CHAMBER_TOL_M", 0.02, "willsim_adapter.py:342", "3.3", "piston-in-chamber containment tolerance" + _KEPT_33)
SEAL_FLUID_ENCLOSURE_TOL_M = _c("SEAL_FLUID_ENCLOSURE_TOL_M", 0.01, "willsim_adapter.py:371", "3.3", "fluid-inside-vessel lateral/bottom tolerance" + _KEPT_33)
SEAL_FLUID_ENCLOSURE_TOP_TOL_M = _c("SEAL_FLUID_ENCLOSURE_TOP_TOL_M", 0.05, "willsim_adapter.py:376", "3.3", "fluid-inside-vessel top tolerance" + _KEPT_33)
SEAL_SUBVOXEL_FRACTION = _c("SEAL_SUBVOXEL_FRACTION", 0.5, "willsim_adapter.py:481", "3.3", "clearance / voxel ratio below which a seal is needed" + _KEPT_33)
SEAL_RESOLUTION_VOXELS = _c(
    "SEAL_RESOLUTION_VOXELS", 1.0, "willsim_adapter.py:481", NON_RETIRING,
    "seal resolution r_s [cells] of the derived recipe of oriented-seal scenes (grid refinement dx <= s / r_s and "
    "dx <= w_min / (2 r_s + 2), cavity reach r_s dx of the pressure budget); activation keeps SEAL_SUBVOXEL_FRACTION",
    justification="sampling bound of the rasterized collider: solids are resolved down to one cell; thinner walls and gaps fall between samples",
)
SEAL_PISTON_SIDE_TOL_M = _c("SEAL_PISTON_SIDE_TOL_M", 0.005, "willsim_adapter.py:495", "3.3", "fluid-above/below-piston classification tolerance" + _KEPT_33)
SEAL_MARGIN_MAX_M = _c("SEAL_MARGIN_MAX_M", 0.001, "willsim_adapter.py:517", "3.3", "analytic seal margin upper bound" + _KEPT_33)
SEAL_MARGIN_MIN_M = _c("SEAL_MARGIN_MIN_M", 0.0005, "willsim_adapter.py:517", "3.3", "analytic seal margin lower bound" + _KEPT_33)
SEAL_UNBOUNDED_PISTON_XY_M = _c("SEAL_UNBOUNDED_PISTON_XY_M", 1.0e6, "willsim_adapter.py:549", "3.3", "piston footprint sentinel for static (piston-less) seals" + _KEPT_33)
SEAL_STATIC_MARGIN_FRACTION = _c("SEAL_STATIC_MARGIN_FRACTION", 0.25, "willsim_adapter.py:557", "3.3", "static seal margin as a fraction of the thinnest feature" + _KEPT_33)
SEAL_RIGID_GAP_MAX_M = _c("SEAL_RIGID_GAP_MAX_M", 0.0004, "willsim_adapter.py:1300", "3.3", "narrow-phase gap cap in sub-voxel sealed vessels" + _KEPT_33)
SEAL_RIGID_GAP_FRACTION = _c("SEAL_RIGID_GAP_FRACTION", 0.4, "willsim_adapter.py:1300", "3.3", "narrow-phase gap as a fraction of the sub-voxel clearance" + _KEPT_33)
INTROSPECT_SPACING_FLOOR_M = _c("INTROSPECT_SPACING_FLOOR_M", 1.0e-4, "willsim_adapter.py:1047", NON_RETIRING, "particle spacing floor", justification=_J_GUARD)
INTROSPECT_VOXEL_PER_SPACING = _c("INTROSPECT_VOXEL_PER_SPACING", 2.0, "willsim_adapter.py:1048", NON_RETIRING, "voxel size per particle spacing before grid sizing", justification=_J_CONVENTION)
INTROSPECT_PARTICLE_VOLUME_FLOOR_M3 = _c("INTROSPECT_PARTICLE_VOLUME_FLOOR_M3", 1.0e-12, "willsim_adapter.py:1053", NON_RETIRING, "particle volume floor", justification=_J_GUARD)
MPM_LAZY_VDB_HALO_DEFAULT = _c("MPM_LAZY_VDB_HALO_DEFAULT", 2, "willsim_adapter.py:1374", NON_RETIRING, "lazy VDB halo without a plan", justification=_J_CAPACITY)
MPM_DOMAIN_MAX_COORD_M = _c("MPM_DOMAIN_MAX_COORD_M", 20.0, "willsim_adapter.py:1375", NON_RETIRING, "MPM domain coordinate bound", justification=_J_CAPACITY)
MPM_FIXED_GRID_PADDING_MAX = _c("MPM_FIXED_GRID_PADDING_MAX", 2, "willsim_adapter.py:1387", NON_RETIRING, "fixed-grid padding cap [voxels]", justification=_J_CAPACITY)
MPM_SPARSE_GRID_PADDING_MAX = _c("MPM_SPARSE_GRID_PADDING_MAX", 4, "willsim_adapter.py:1389", NON_RETIRING, "sparse-grid padding cap [voxels]", justification=_J_CAPACITY)
MPM_LARGE_FSI_PARTICLE_THRESHOLD = _c("MPM_LARGE_FSI_PARTICLE_THRESHOLD", 15_000, "willsim_adapter.py:1644", "3.3", "particle count of the unconstrained large-FSI branch" + _KEPT_33)
SEAL_VOXEL_SIZE_MAX_M = _c("SEAL_VOXEL_SIZE_MAX_M", 0.013, "willsim_adapter.py:1651", "3.3", "voxel cap in sealed vessels" + _KEPT_33)
SEAL_MPM_MIN_ITERATIONS = _c("SEAL_MPM_MIN_ITERATIONS", 200, "willsim_adapter.py:1652", "3.3", "pressure iterations floor in sealed vessels" + _KEPT_33)
SEAL_MPM_TOLERANCE = _c("SEAL_MPM_TOLERANCE", 1.0e-4, "willsim_adapter.py:1653", "3.3", "pressure tolerance cap in sealed vessels" + _KEPT_33)
SEAL_VOLUME_RECOVERY_TIME_MAX_S = _c("SEAL_VOLUME_RECOVERY_TIME_MAX_S", 0.015, "willsim_adapter.py:1655", "3.3", "volume recovery time cap in sealed vessels" + _KEPT_33)
SEAL_VOLUME_RECOVERY_TARGET = _c("SEAL_VOLUME_RECOVERY_TARGET", 0.91, "willsim_adapter.py:1657", "3.3", "volume recovery target in sealed vessels (grid-boundary bias compensation)" + _KEPT_33)
LARGE_FSI_MPM_MAX_ITERATIONS = _c("LARGE_FSI_MPM_MAX_ITERATIONS", 55, "willsim_adapter.py:1661", "3.3", "pressure iterations cap for large unconstrained FSI" + _KEPT_33)
LARGE_FSI_VOLUME_RECOVERY_TIME_MAX_S = _c("LARGE_FSI_VOLUME_RECOVERY_TIME_MAX_S", 0.015, "willsim_adapter.py:1663", "3.3", "volume recovery time cap for large unconstrained FSI" + _KEPT_33)
LARGE_FSI_VOLUME_RECOVERY_TARGET = _c("LARGE_FSI_VOLUME_RECOVERY_TARGET", 0.96, "willsim_adapter.py:1665", "3.3", "volume recovery target for large unconstrained FSI" + _KEPT_33)
RIGID_MPM_MAX_ITERATIONS = _c("RIGID_MPM_MAX_ITERATIONS", 80, "willsim_adapter.py:1667", "3.3", "pressure iterations cap otherwise" + _KEPT_33)
MPM_BAFFLE_DEFAULT_SPACING_M = _c("MPM_BAFFLE_DEFAULT_SPACING_M", 0.008, "willsim_adapter.py:2362", "3.3", "spacing hint default for baffle grid alignment" + _KEPT_33)
MPM_BAFFLE_VOXEL_FLOOR_M = _c("MPM_BAFFLE_VOXEL_FLOOR_M", 0.008, "willsim_adapter.py:2366", "3.3", "voxel floor for baffle grid alignment" + _KEPT_33)
MPM_BAFFLE_MIN_ITERATIONS = _c("MPM_BAFFLE_MIN_ITERATIONS", 80, "willsim_adapter.py:2368", "3.3", "pressure iterations floor with a static baffle" + _KEPT_33)
MPM_DEFAULT_PARTICLE_SPACING_M = _c("MPM_DEFAULT_PARTICLE_SPACING_M", 0.005, "newton_adapter.py:1671", NON_RETIRING, "particle spacing without continua", justification=_J_INPUT)
MPM_PARTICLES_PER_CELL = _c("MPM_PARTICLES_PER_CELL", 2, "newton_adapter.py:1672", NON_RETIRING, "particles per cell per axis", justification=_J_CONVENTION)
MPM_VOXEL_MIN_M = _c("MPM_VOXEL_MIN_M", 0.004, "newton_adapter.py:1673", NON_RETIRING, "voxel size floor", justification=_J_ENVELOPE)
MPM_VOXEL_MAX_M = _c("MPM_VOXEL_MAX_M", 0.02, "newton_adapter.py:1673", NON_RETIRING, "voxel size cap", justification=_J_ENVELOPE)
MPM_RESOLUTION_SCALE_MIN = _c("MPM_RESOLUTION_SCALE_MIN", 0.25, "newton_adapter.py:1587", NON_RETIRING, "resolution request floor", justification=_J_INPUT)
MPM_DEFAULT_OPEN_BOX_INNER_SIZE_M = _c("MPM_DEFAULT_OPEN_BOX_INNER_SIZE_M", (0.3, 0.3, 0.25), "newton_adapter.py:1689", NON_RETIRING, "open container inner size default (grid sizing)", justification=_J_INPUT)
MPM_SPAN_PAD_XY_M = _c("MPM_SPAN_PAD_XY_M", 0.15, "newton_adapter.py:1721", NON_RETIRING, "horizontal grid span pad", justification=_J_CAPACITY)
MPM_SPAN_PAD_Z_M = _c("MPM_SPAN_PAD_Z_M", 0.20, "newton_adapter.py:1723", NON_RETIRING, "vertical grid span pad", justification=_J_CAPACITY)
MPM_DEFAULT_SPAN_M = _c("MPM_DEFAULT_SPAN_M", 0.4, "newton_adapter.py:1721", NON_RETIRING, "grid span without geometry", justification=_J_CAPACITY)
MPM_ACTIVE_CELL_PAD_CELLS = _c("MPM_ACTIVE_CELL_PAD_CELLS", 16.0, "newton_adapter.py:1724", NON_RETIRING, "active cell pad per axis [cells]", justification=_J_CAPACITY)
MPM_ACTIVE_CELLS_POW2_MIN = _c("MPM_ACTIVE_CELLS_POW2_MIN", 12, "newton_adapter.py:1725", NON_RETIRING, "active cell exponent floor", justification=_J_CAPACITY)
MPM_ACTIVE_CELLS_POW2_MAX = _c("MPM_ACTIVE_CELLS_POW2_MAX", 22, "newton_adapter.py:1725", NON_RETIRING, "active cell exponent cap", justification=_J_CAPACITY)
MPM_CELL_COUNT_FLOOR = _c("MPM_CELL_COUNT_FLOOR", 64.0, "newton_adapter.py:1725", NON_RETIRING, "cell count floor in log2", justification=_J_CAPACITY)
MPM_FIXED_GRID_ENCLOSURE_TOL_M = _c("MPM_FIXED_GRID_ENCLOSURE_TOL_M", 0.02, "newton_adapter.py:1749", NON_RETIRING, "fill-inside-container tolerance", justification=_J_LAYOUT)
MPM_SPAN_EPS_M = _c("MPM_SPAN_EPS_M", 1e-6, "newton_adapter.py:1751", NON_RETIRING, "container span guard", justification=_J_GUARD)
MPM_FIXED_GRID_FILL_FRACTION = _c("MPM_FIXED_GRID_FILL_FRACTION", 0.70, "newton_adapter.py:1753", NON_RETIRING, "fill footprint fraction for a fixed grid", justification=_J_LAYOUT)
MPM_ACTIVE_CELLS_POW2_CAP = _c("MPM_ACTIVE_CELLS_POW2_CAP", 23, "newton_adapter.py:1765", NON_RETIRING, "scaled active cell exponent cap", justification=_J_CAPACITY)
MPM_MIN_CELLS_FROM_PARTICLES = _c("MPM_MIN_CELLS_FROM_PARTICLES", 4096, "newton_adapter.py:1771", NON_RETIRING, "cell floor from particle overrides", justification=_J_CAPACITY)
MPM_CELLS_PER_PARTICLE_BLOCK = _c("MPM_CELLS_PER_PARTICLE_BLOCK", 4, "newton_adapter.py:1771", NON_RETIRING, "cells per ppc^3 particle block", justification=_J_CAPACITY)
MPM_TOLERANCE = _c("MPM_TOLERANCE", 1.0e-3, "newton_adapter.py:1778", "3.3", "pressure tolerance" + _KEPT_33)
MPM_MAX_ITERATIONS_CAP = _c("MPM_MAX_ITERATIONS_CAP", 250, "newton_adapter.py:1779", "3.3", "pressure iterations cap" + _KEPT_33)
MPM_MIN_ITERATIONS = _c("MPM_MIN_ITERATIONS", 50, "newton_adapter.py:1779", "3.3", "pressure iterations floor" + _KEPT_33)
MPM_ITERATIONS_PER_BUDGET_ITER = _c("MPM_ITERATIONS_PER_BUDGET_ITER", 5, "newton_adapter.py:1779", "3.3", "pressure iterations per budget iteration" + _KEPT_33)
MPM_GRID_PADDING = _c("MPM_GRID_PADDING", 8, "newton_adapter.py:1781", NON_RETIRING, "grid padding before fixed/sparse caps", justification=_J_CAPACITY)

# ---------------------------------------------------------------------------
# Multi-rate / tri-media / legacy proxy route (retire 3.4)
# ---------------------------------------------------------------------------

GRAVITY_EPS_M_S2 = _c("GRAVITY_EPS_M_S2", 1.0e-9, "willsim_adapter.py:665", "3.4", "gravity magnitude guard")
DEFAULT_CLOTH_SIZE_M = _c("DEFAULT_CLOTH_SIZE_M", 0.2, "willsim_adapter.py:671", "3.4", "cloth/rod planar size default")
SUSPENDED_LOAD_THICKNESS_FLOOR_M = _c("SUSPENDED_LOAD_THICKNESS_FLOOR_M", 1.0e-5, "willsim_adapter.py:674", "3.4", "cloth thickness floor in the suspended-load estimate")
SUSPENDED_DEFAULT_INNER_SIZE_M = _c("SUSPENDED_DEFAULT_INNER_SIZE_M", (0.2, 0.2, 0.08), "willsim_adapter.py:691", "3.4", "suspended container inner size default")
SUSPENDED_DEFAULT_WALL_THICKNESS_M = _c("SUSPENDED_DEFAULT_WALL_THICKNESS_M", 0.005, "willsim_adapter.py:692", "3.4", "suspended container wall thickness default")
SUSPENDED_PLANE_CLEARANCE_M = _c("SUSPENDED_PLANE_CLEARANCE_M", 0.005, "willsim_adapter.py:723", "3.4", "equilibrium-bottom-to-plane clearance below which plane particle collision is cleared")
SEAL_COUPLING_MIN_SUBSTEPS = _c("SEAL_COUPLING_MIN_SUBSTEPS", 2, "willsim_adapter.py:1700", "3.4", "initial rigid substeps floor in sealed vessels")
SEAL_ADDED_MASS_OMEGA_HIGH_Z = _c("SEAL_ADDED_MASS_OMEGA_HIGH_Z", 0.50, "willsim_adapter.py:1702", "3.4", "added-mass relaxation at high impedance in sealed vessels")
SEAL_HIGH_IMPEDANCE_Z = _c("SEAL_HIGH_IMPEDANCE_Z", 2.0, "willsim_adapter.py:1702", "3.4", "impedance ratio threshold in sealed vessels")
RIGID_MPM_ADDED_MASS_OMEGA = _c("RIGID_MPM_ADDED_MASS_OMEGA", 0.65, "willsim_adapter.py:1702", "3.4", "added-mass relaxation for rigid + MPM coupling")
SEAL_MAX_COUPLING_ACCEL = _c("SEAL_MAX_COUPLING_ACCEL", 0.0, "willsim_adapter.py:1703", "3.4", "coupling acceleration clamp in sealed vessels (0 = unclamped)")
LARGE_FSI_MPM_STRIDE = _c("LARGE_FSI_MPM_STRIDE", 2, "willsim_adapter.py:1708", "3.4", "MPM stride for large unconstrained FSI")
RIGID_MPM_MAX_COUPLING_ACCEL = _c("RIGID_MPM_MAX_COUPLING_ACCEL", 120.0, "willsim_adapter.py:1710", "3.4", "coupling acceleration clamp for rigid + MPM")
LARGE_FSI_EXTRAP_BETA = _c("LARGE_FSI_EXTRAP_BETA", 0.5, "willsim_adapter.py:1712", "3.4", "multi-rate extrapolation for large unconstrained FSI")
RIGID_MPM_MAX_SUBSTEPS = _c("RIGID_MPM_MAX_SUBSTEPS", 4, "willsim_adapter.py:1724", "3.4", "multi-rate substep cap for rigid + MPM")
TRIMEDIA_DEFAULT_CLOTH_MU = _c("TRIMEDIA_DEFAULT_CLOTH_MU", 0.45, "willsim_adapter.py:1768", "3.4", "cloth friction without deformables")
DEFAULT_SUBSTEP_DT_S = _c("DEFAULT_SUBSTEP_DT_S", 1.0 / 240.0, "willsim_adapter.py:1820", "3.4", "substep when none is requested")
TRIMEDIA_DT2_FLOOR = _c("TRIMEDIA_DT2_FLOOR", 1e-12, "willsim_adapter.py:1828", "3.4", "dt^2 floor")
TRIMEDIA_SOFT_CONTACT_KE_MAX = _c("TRIMEDIA_SOFT_CONTACT_KE_MAX", 500.0, "willsim_adapter.py:1830", "3.4", "rigid-soft contact stiffness cap")
TRIMEDIA_SOFT_CONTACT_KE_MIN = _c("TRIMEDIA_SOFT_CONTACT_KE_MIN", 50.0, "willsim_adapter.py:1830", "3.4", "rigid-soft contact stiffness floor")
TRIMEDIA_SOFT_CONTACT_KE_GAIN = _c("TRIMEDIA_SOFT_CONTACT_KE_GAIN", 1.9, "willsim_adapter.py:1830", "3.4", "inertial stiffness gain")
TRIMEDIA_CONTACT_RECORDS_MIN = _c("TRIMEDIA_CONTACT_RECORDS_MIN", 32.0, "willsim_adapter.py:1830", "3.4", "active surface contact record floor")
TRIMEDIA_VBD_MIN_ITERATIONS = _c("TRIMEDIA_VBD_MIN_ITERATIONS", 32, "willsim_adapter.py:1837", "3.4", "VBD iterations floor for tri-media")
TRIMEDIA_SOFT_CONTACT_BUFFER_MIN = _c("TRIMEDIA_SOFT_CONTACT_BUFFER_MIN", 4096, "willsim_adapter.py:1842", "3.4", "rigid-particle contact buffer floor")
TRIMEDIA_SOFT_CONTACT_BUFFER_PER_PARTICLE = _c("TRIMEDIA_SOFT_CONTACT_BUFFER_PER_PARTICLE", 12, "willsim_adapter.py:1842", "3.4", "rigid-particle contact records per cloth particle")
TRIMEDIA_MPM_MIN_ITERS_BATCH = _c("TRIMEDIA_MPM_MIN_ITERS_BATCH", 40, "willsim_adapter.py:1928", "3.4", "MPM iterations floor (batched)")
TRIMEDIA_MPM_MIN_ITERS_SINGLE = _c("TRIMEDIA_MPM_MIN_ITERS_SINGLE", 48, "willsim_adapter.py:1928", "3.4", "MPM iterations floor (single world)")
TRIMEDIA_MPM_MAX_ITERS_BATCH = _c("TRIMEDIA_MPM_MAX_ITERS_BATCH", 48, "willsim_adapter.py:1928", "3.4", "MPM iterations cap (batched)")
TRIMEDIA_MPM_MAX_ITERS_SINGLE = _c("TRIMEDIA_MPM_MAX_ITERS_SINGLE", 56, "willsim_adapter.py:1928", "3.4", "MPM iterations cap (single world)")
TRIMEDIA_MPM_TOLERANCE_SINGLE = _c("TRIMEDIA_MPM_TOLERANCE_SINGLE", 5.0e-4, "willsim_adapter.py:1929", "3.4", "MPM tolerance cap (single world)")
TRIMEDIA_MPM_TOLERANCE_BATCH = _c("TRIMEDIA_MPM_TOLERANCE_BATCH", 1.0e-3, "willsim_adapter.py:1929", "3.4", "MPM tolerance cap (batched)")
TRIMEDIA_CLOTH_COLLIDER_MARGIN_MIN_M = _c("TRIMEDIA_CLOTH_COLLIDER_MARGIN_MIN_M", 0.004, "willsim_adapter.py:1972", "3.4", "cloth collider margin floor")
TRIMEDIA_CLOTH_COLLIDER_MARGIN_VOXELS = _c("TRIMEDIA_CLOTH_COLLIDER_MARGIN_VOXELS", 0.30, "willsim_adapter.py:1972", "3.4", "cloth collider margin per voxel")
TRIMEDIA_MASS_FLOOR_KG = _c("TRIMEDIA_MASS_FLOOR_KG", 1.0e-6, "willsim_adapter.py:2065", "3.4", "cloth mass floor in the added-mass ratio")
TRIMEDIA_MPM_STRIDE_LARGE_BATCH = _c("TRIMEDIA_MPM_STRIDE_LARGE_BATCH", 4, "willsim_adapter.py:2069", "3.4", "MPM stride for B >= 64 (batch stride rule)")
TRIMEDIA_MPM_STRIDE_BATCH = _c("TRIMEDIA_MPM_STRIDE_BATCH", 2, "willsim_adapter.py:2069", "3.4", "MPM stride for 1 < B < 64 (batch stride rule; B == 1 -> 1)")
TRIMEDIA_LARGE_BATCH_WORLDS = _c("TRIMEDIA_LARGE_BATCH_WORLDS", 64, "willsim_adapter.py:2069", "3.4", "world count of the large-batch stride")
TRIMEDIA_OMEGA_MAX_SINGLE = _c("TRIMEDIA_OMEGA_MAX_SINGLE", 0.25, "willsim_adapter.py:2071", "3.4", "particle coupling relaxation cap (single world)")
TRIMEDIA_OMEGA_MIN_SINGLE = _c("TRIMEDIA_OMEGA_MIN_SINGLE", 0.04, "willsim_adapter.py:2071", "3.4", "particle coupling relaxation floor (single world)")
TRIMEDIA_OMEGA_GAIN_SINGLE = _c("TRIMEDIA_OMEGA_GAIN_SINGLE", 0.55, "willsim_adapter.py:2071", "3.4", "particle coupling relaxation gain (single world)")
TRIMEDIA_OMEGA_MAX_BATCH = _c("TRIMEDIA_OMEGA_MAX_BATCH", 0.30, "willsim_adapter.py:2073", "3.4", "particle coupling relaxation cap (batched)")
TRIMEDIA_OMEGA_MIN_BATCH = _c("TRIMEDIA_OMEGA_MIN_BATCH", 0.06, "willsim_adapter.py:2073", "3.4", "particle coupling relaxation floor (batched)")
TRIMEDIA_OMEGA_GAIN_BATCH = _c("TRIMEDIA_OMEGA_GAIN_BATCH", 0.85, "willsim_adapter.py:2073", "3.4", "particle coupling relaxation gain (batched)")
TRIMEDIA_MAX_SUBSTEPS = _c("TRIMEDIA_MAX_SUBSTEPS", 2, "willsim_adapter.py:2081", "3.4", "multi-rate substep cap for tri-media")
TRIMEDIA_ADDED_MASS_OMEGA = _c("TRIMEDIA_ADDED_MASS_OMEGA", 0.50, "willsim_adapter.py:2083", "3.4", "added-mass relaxation for tri-media")
TRIMEDIA_MAX_COUPLING_ACCEL = _c("TRIMEDIA_MAX_COUPLING_ACCEL", 0.0, "willsim_adapter.py:2084", "3.4", "coupling acceleration clamp for tri-media (0 = unclamped)")
TRIMEDIA_EXTRAP_BETA = _c("TRIMEDIA_EXTRAP_BETA", 0.0, "willsim_adapter.py:2092", "3.4", "multi-rate extrapolation for tri-media")
TRIMEDIA_ANDERSON_WINDOW = _c("TRIMEDIA_ANDERSON_WINDOW", 0, "willsim_adapter.py:2094", "3.4", "Anderson window for tri-media")
TRIMEDIA_MAX_PARTICLE_COUPLING_ACCEL = _c("TRIMEDIA_MAX_PARTICLE_COUPLING_ACCEL", 0.0, "willsim_adapter.py:2098", "3.4", "particle coupling acceleration clamp (0 = unclamped)")
CLOTH_MPM_PROXY_ROUTE = _c("CLOTH_MPM_PROXY_ROUTE", True, "newton_adapter.py:4267", "3.4", "cloth + continuum without dynamic rigid bodies keeps the SolverCoupledProxy route")
PROXY_MAX_ITERATIONS = _c("PROXY_MAX_ITERATIONS", 4, "newton_adapter.py:1806", "3.4", "proxy coupling iterations cap")
PROXY_BUDGET_ITERS_PER_ITERATION = _c("PROXY_BUDGET_ITERS_PER_ITERATION", 5, "newton_adapter.py:1806", "3.4", "budget iterations per proxy iteration")
PROXY_CLOTH_MASS_SCALE = _c("PROXY_CLOTH_MASS_SCALE", 0.5, "newton_adapter.py:1807", "3.4", "proxy cloth mass scale")
PROXY_CLOTH_COLLIDER_MARGIN_M = _c("PROXY_CLOTH_COLLIDER_MARGIN_M", 0.001, "newton_adapter.py:4325", "3.4", "proxy cloth collider margin")
PROXY_CLOTH_COLLIDER_FRICTION = _c("PROXY_CLOTH_COLLIDER_FRICTION", 0.5, "newton_adapter.py:4326", "3.4", "proxy cloth collider friction")
PROXY_STATIC_COLLIDER_FRICTION = _c("PROXY_STATIC_COLLIDER_FRICTION", 0.0, "newton_adapter.py:4326", "3.4", "proxy static collider friction")

# ---------------------------------------------------------------------------
# Algorithmic policy and physical conventions (non-retiring, Stage 3.2; justification prefixed policy: / physics:)
# ---------------------------------------------------------------------------

OGC_NEWTON_TEMPLATES = _c(
    "OGC_NEWTON_TEMPLATES", (2, 4, 6), "willsim_adapter.py:2259", NON_RETIRING,
    note="captured OGC Newton-graph lengths K",
    justification="policy: captured Newton-graph lengths K (plan directive 4): a bounded set of graph variants per "
    "scene; the derived iteration bound max(k_geo, k_contact) selects the smallest template and unconverged steps "
    "escalate through it",
)
OGC_SELF_BROADPHASE_DHAT_MULTIPLE = _c(
    "OGC_SELF_BROADPHASE_DHAT_MULTIPLE", 4.0, "solver_elastic_ogc.py:1822", NON_RETIRING,
    note="cloth self-contact broadphase radius beyond the offset surface [barrier widths]",
    justification="policy: cloth self-contact broadphase radius beyond the offset surface in barrier widths: pairs "
    "inside it shrink the OGC safety radii (O(V T) brute-force search cost versus coverage of fast approach within "
    "one iteration)",
)
OGC_SELF_CONTACT_ALL_PAIRS_MAX = _c(
    "OGC_SELF_CONTACT_ALL_PAIRS_MAX", 4.0e6, "solver_elastic_ogc.py:1825", NON_RETIRING,
    note="all-pairs OGC cloth self-contact candidate cap (larger cloth stays on the hashed VBD route)",
    justification="policy: the OGC cloth self-contact broadphase is all-pairs (V T + E^2 / 2 candidate tests per "
    "Newton assembly): at the ~2e10 candidates/s a 48-byte-per-candidate pass sustains on L40S-class memory "
    "bandwidth this keeps the broadphase near 0.2 ms per assembly (about a third of a 4-substep real-time frame at "
    "K = 6); larger self-colliding cloth stays on the hashed VBD route until a BVH broadphase lands",
)
DEFAULT_GRAVITY_M_S2 = _c(
    "DEFAULT_GRAVITY_M_S2", 9.81, "willsim_adapter.py:2332", NON_RETIRING,
    note="ModelMetadata default gravity magnitude",
    justification="physics: ModelMetadata default gravity magnitude when a front-end authors none (conventional "
    "standard gravity)",
)
