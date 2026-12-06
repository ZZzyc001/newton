# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Legacy calibration registry: every numeric conditioning constant ported from the Phase-0 front-end.

Each constant is a module attribute registered with its provenance (``origin``: file and line at
commit ``cef0c17c``) and the Phase-3 stage that replaces it with a derived quantity (``retire_in``):

- ``"3.1"``: rigid conditioning, dynamic CFL, contact capacity, batch padding / sleeping;
- ``"3.2"``: elastic / cloth discretization, OGC contact, Tier C coupling;
- ``"3.3"``: continuum grid sizing, analytic seals, volume recovery;
- ``"3.4"``: multi-rate / tri-media coupling, the legacy proxy route and the VBD self-contact sizing.

Constants that stay by design carry a permanent category instead of a stage (``PERMANENT_CATEGORIES``):
``"policy"`` (algorithmic policy with a documented justification) and ``"physics"`` (conventional physical
values). Stage 3.2 retired every elastic / cloth / OGC / Tier C calibration constant; the OGC solver derives
them from physics and ``UserPreference.conservation_tol`` (``solvers/elastic_ogc/ogc_physics.py``).

Builders reference these names (``LC.<NAME>``) instead of bare literals. Values keep the exact Python
type of the original literal (``int`` vs ``float``) so solver constructor arguments stay identical.
Pure Python; importable without Warp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

__all__ = ["PERMANENT_CATEGORIES", "LegacyConstant", "RETIRE_STAGES", "registry"]

RETIRE_STAGES = ("3.1", "3.2", "3.3", "3.4")
PERMANENT_CATEGORIES = ("policy", "physics")


@dataclass(frozen=True)
class LegacyConstant:
    """Provenance record of one ported constant."""

    name: str
    value: Any
    origin: str
    retire_in: str
    note: str = ""


_REGISTRY: Dict[str, LegacyConstant] = {}


def _c(name: str, value: Any, origin: str, retire_in: str, note: str = "") -> Any:
    if retire_in not in RETIRE_STAGES and retire_in not in PERMANENT_CATEGORIES:
        raise ValueError(f"{name}: unknown retire stage {retire_in!r}")
    if retire_in in PERMANENT_CATEGORIES and not note:
        raise ValueError(f"{name}: permanent constants need a justification note")
    if name in _REGISTRY:
        raise ValueError(f"{name}: duplicate legacy constant")
    _REGISTRY[name] = LegacyConstant(name=name, value=value, origin=f"{origin} @cef0c17c", retire_in=retire_in, note=note)
    return value


def registry() -> Dict[str, LegacyConstant]:
    """Copy of the registry (name -> ``LegacyConstant``)."""
    return dict(_REGISTRY)


# ---------------------------------------------------------------------------
# Rigid conditioning, CFL, contact capacity, graphs (retire 3.1)
# ---------------------------------------------------------------------------

DEFAULT_BOX_HALF_EXTENT_M = _c("DEFAULT_BOX_HALF_EXTENT_M", 0.05, "willsim_adapter.py:139", "3.1", "box half extent when authored geometry omits it")
DEFAULT_PRIMITIVE_RADIUS_M = _c("DEFAULT_PRIMITIVE_RADIUS_M", 0.05, "willsim_adapter.py:142", "3.1", "sphere/capsule/cylinder/sub-shape radius default")
DEFAULT_PRIMITIVE_HEIGHT_M = _c("DEFAULT_PRIMITIVE_HEIGHT_M", 0.1, "willsim_adapter.py:146", "3.1", "capsule/cylinder height default")
DEFAULT_OPEN_BOX_INNER_SIZE_M = _c("DEFAULT_OPEN_BOX_INNER_SIZE_M", 0.2, "willsim_adapter.py:149", "3.1", "open container inner size default (characteristic extents)")
DEFAULT_OPEN_BOX_WALL_THICKNESS_M = _c("DEFAULT_OPEN_BOX_WALL_THICKNESS_M", 0.02, "willsim_adapter.py:150", "3.1", "open container wall thickness default (characteristic extents)")
DEFAULT_UNKNOWN_EXTENT_M = _c("DEFAULT_UNKNOWN_EXTENT_M", 0.1, "willsim_adapter.py:155", "3.1", "extent of primitives without explicit dimensions")
DEFAULT_BODY_MASS_KG = _c("DEFAULT_BODY_MASS_KG", 1.0, "willsim_adapter.py:994", "3.1", "mass of bodies with neither mass nor density")
CFL_MIN_RADIUS_SENTINEL_M = _c("CFL_MIN_RADIUS_SENTINEL_M", 1.0e9, "willsim_adapter.py:577", "3.1", "initial minimum body radius sentinel")
CFL_MIN_RADIUS_EPS_M = _c("CFL_MIN_RADIUS_EPS_M", 1.0e-6, "willsim_adapter.py:585", "3.1", "smallest body radius considered")
CFL_MIN_SPEED_M_S = _c("CFL_MIN_SPEED_M_S", 1.0e-6, "willsim_adapter.py:587", "3.1", "initial speed below which no CFL subdivision is needed")
CFL_RADIUS_UNSET_THRESHOLD_M = _c("CFL_RADIUS_UNSET_THRESHOLD_M", 1.0e8, "willsim_adapter.py:587", "3.1", "radius sentinel threshold")
CFL_TRIGGER_DISP_FRACTION = _c("CFL_TRIGGER_DISP_FRACTION", 0.45, "willsim_adapter.py:590", "3.1", "per-substep sweep / radius ratio triggering subdivision")
CFL_TARGET_DISP_FRACTION = _c("CFL_TARGET_DISP_FRACTION", 0.06, "willsim_adapter.py:592", "3.1", "target per-sub-substep sweep / radius ratio")
CFL_TARGET_DISP_MAX_M = _c("CFL_TARGET_DISP_MAX_M", 0.0006, "willsim_adapter.py:592", "3.1", "target per-sub-substep sweep cap")
CFL_TARGET_DISP_FLOOR_M = _c("CFL_TARGET_DISP_FLOOR_M", 1.0e-5, "willsim_adapter.py:593", "3.1", "target sweep floor")
CFL_MAX_SUBSTEPS = _c("CFL_MAX_SUBSTEPS", 64, "willsim_adapter.py:593", "3.1", "CFL sub-substep cap")
RIGID_GAP_MAX_M = _c("RIGID_GAP_MAX_M", 0.002, "willsim_adapter.py:611", "3.1", "per-shape detection gap cap (also gap without dynamic bodies)")
RIGID_GAP_MIN_M = _c("RIGID_GAP_MIN_M", 0.0005, "willsim_adapter.py:611", "3.1", "per-shape detection gap floor")
RIGID_GAP_EXTENT_FRACTION = _c("RIGID_GAP_EXTENT_FRACTION", 0.04, "willsim_adapter.py:611", "3.1", "detection gap as a fraction of the smallest dynamic extent")
RIGID_GAP_DEFAULT_DT_S = _c("RIGID_GAP_DEFAULT_DT_S", 1.0 / 240.0, "willsim_adapter.py:612", "3.1", "substep used for the gap CFL check when none is given")
RIGID_THIN_SLAB_MAX_THICKNESS_M = _c("RIGID_THIN_SLAB_MAX_THICKNESS_M", 0.006, "willsim_adapter.py:621", "3.1", "static slab thickness treated as thin")
RIGID_THIN_SLAB_GAP_MAX_M = _c("RIGID_THIN_SLAB_GAP_MAX_M", 0.00015, "willsim_adapter.py:622", "3.1", "thin-slab impact gap cap")
RIGID_THIN_SLAB_GAP_MIN_M = _c("RIGID_THIN_SLAB_GAP_MIN_M", 0.00005, "willsim_adapter.py:622", "3.1", "thin-slab impact gap floor")
RIGID_THIN_SLAB_GAP_FRACTION = _c("RIGID_THIN_SLAB_GAP_FRACTION", 0.10, "willsim_adapter.py:622", "3.1", "thin-slab gap as a fraction of slab thickness")
RIGID_CFL_GAP_MAX_M = _c("RIGID_CFL_GAP_MAX_M", 0.0002, "willsim_adapter.py:623", "3.1", "gap cap under CFL subdivision")
INTROSPECT_MASS_FLOOR_KG = _c("INTROSPECT_MASS_FLOOR_KG", 1.0e-6, "willsim_adapter.py:1021", "3.1", "body mass floor")
INTROSPECT_MAX_JOINT_TREE_DEPTH = _c("INTROSPECT_MAX_JOINT_TREE_DEPTH", 8, "willsim_adapter.py:1101", "3.1", "joint-tree depth cap")
RESTITUTION_ASSIGN_TOL = _c("RESTITUTION_ASSIGN_TOL", 1e-9, "willsim_adapter.py:1333", "3.1", "restitution write threshold")
STEEL_CONTACT_GAP_GATE_M = _c("STEEL_CONTACT_GAP_GATE_M", 0.0045, "willsim_adapter.py:1406", "3.1", "SolverSteel contact gap gate")
STEEL_SLEEP_QUIET_TIME_S = _c("STEEL_SLEEP_QUIET_TIME_S", 0.06, "willsim_adapter.py:1408", "3.1", "sleeping quiet time")
STEEL_RESTITUTION_VELOCITY_THRESHOLD_M_S = _c("STEEL_RESTITUTION_VELOCITY_THRESHOLD_M_S", 0.05, "willsim_adapter.py:1435", "3.1", "restitution velocity threshold")
STEEL_EDGE_COLORED_MAX_COLORS = _c("STEEL_EDGE_COLORED_MAX_COLORS", 16, "willsim_adapter.py:1439", "3.1", "edge-colored PGS color cap")
GOVERNOR_BUFFER_HIGH_WATERMARK = _c("GOVERNOR_BUFFER_HIGH_WATERMARK", 0.80, "willsim_adapter.py:1466", "3.1", "RuntimeGovernor contact-buffer watermark")
LEGACY_PADDING_BODY_MASKING = _c("LEGACY_PADDING_BODY_MASKING", True, "willsim_adapter.py:1487", "3.1", "mask parked batch padding bodies (kinematic + non-colliding)")
STEEL_DENSE_PILE_PACKING_FRACTION = _c("STEEL_DENSE_PILE_PACKING_FRACTION", 0.05, "willsim_adapter.py:1545", "3.1", "packing fraction of a dense pile")
STEEL_DENSE_PILE_MIN_BODIES = _c("STEEL_DENSE_PILE_MIN_BODIES", 64, "willsim_adapter.py:1545", "3.1", "dynamic bodies of a dense pile")
STEEL_DENSE_PILE_ITERATIONS = _c("STEEL_DENSE_PILE_ITERATIONS", 16, "willsim_adapter.py:1547", "3.1", "PGS iterations for dense piles")
STEEL_BASE_ITERATIONS = _c("STEEL_BASE_ITERATIONS", 12, "willsim_adapter.py:1547", "3.1", "PGS iterations otherwise")
STEEL_ARTICULATION_ROWS_MIN = _c("STEEL_ARTICULATION_ROWS_MIN", 32, "willsim_adapter.py:1555", "3.1", "articulation constraint rows floor (and offset)")
STEEL_ARTICULATION_ROWS_MAX = _c("STEEL_ARTICULATION_ROWS_MAX", 4096, "willsim_adapter.py:1555", "3.1", "articulation constraint rows cap")
STEEL_ARTICULATION_ROWS_PER_JOINT = _c("STEEL_ARTICULATION_ROWS_PER_JOINT", 8, "willsim_adapter.py:1555", "3.1", "articulation constraint rows per joint")
STEEL_CONTACT_GAP_GATE_MIN_M = _c("STEEL_CONTACT_GAP_GATE_MIN_M", 0.0005, "willsim_adapter.py:1560", "3.1", "gap gate floor under CFL subdivision")
STEEL_CONTACT_GAP_GATE_FACTOR = _c("STEEL_CONTACT_GAP_GATE_FACTOR", 4.0, "willsim_adapter.py:1560", "3.1", "gap gate per detection gap under CFL subdivision")
STEEL_FB_MAX_MIN = _c("STEEL_FB_MAX_MIN", 256, "willsim_adapter.py:1574", "3.1", "free-body SMEM row floor")
STEEL_FB_MAX_OVERRIDE_MIN = _c("STEEL_FB_MAX_OVERRIDE_MIN", 16, "willsim_adapter.py:1575", "3.1", "free-body row floor under capacity overrides")
STEEL_ROWS_PER_CONTACT = _c("STEEL_ROWS_PER_CONTACT", 3, "willsim_adapter.py:1575", "3.1", "constraint rows per contact (normal + 2 tangents)")
STEEL_ACTIVE_CONTACT_MAX_MIN = _c("STEEL_ACTIVE_CONTACT_MAX_MIN", 256, "willsim_adapter.py:1581", "3.1", "contact capacity floor for masked batches")
STEEL_ACTIVE_CONTACT_SAFETY = _c("STEEL_ACTIVE_CONTACT_SAFETY", 1.5, "willsim_adapter.py:1581", "3.1", "contact capacity safety factor for masked batches")
STEEL_ACTIVE_CONTACTS_PER_BODY = _c("STEEL_ACTIVE_CONTACTS_PER_BODY", 8, "willsim_adapter.py:1581", "3.1", "contacts per active body for masked batches")
STEEL_ACTIVE_ROWS_MIN = _c("STEEL_ACTIVE_ROWS_MIN", 64, "willsim_adapter.py:1582", "3.1", "per-world contact floor for masked batch rows")
STEEL_ACTIVE_ROWS_PER_BODY = _c("STEEL_ACTIVE_ROWS_PER_BODY", 5, "willsim_adapter.py:1582", "3.1", "contacts per dynamic body for masked batch rows")
STEEL_SLEEPING_MIN_WORLDS = _c("STEEL_SLEEPING_MIN_WORLDS", 128, "willsim_adapter.py:1592", "3.1", "world count enabling passive-island sleeping")
SPRING_AXIS_NORM_EPS = _c("SPRING_AXIS_NORM_EPS", 1.0e-12, "willsim_adapter.py:2513", "3.1", "spring axis degeneracy guard")
STEEL_PER_WORLD_CONTACTS_MIN = _c("STEEL_PER_WORLD_CONTACTS_MIN", 64, "willsim_adapter.py:2625", "3.1", "per-world contact floor when resizing")
STEEL_FB_MAX_MAX = _c("STEEL_FB_MAX_MAX", 786432, "willsim_adapter.py:2626", "3.1", "free-body SMEM row cap when resizing")
CONTACT_RESIZE_OCCUPANCY = _c("CONTACT_RESIZE_OCCUPANCY", 0.80, "willsim_adapter.py:2676", "3.1", "occupancy triggering a governor resize check")
CONTACT_GROWTH_FACTOR = _c("CONTACT_GROWTH_FACTOR", 2.0, "willsim_adapter.py:2690", "3.1", "contact capacity growth factor")
CONTACT_GROWTH_PAD = _c("CONTACT_GROWTH_PAD", 1024, "willsim_adapter.py:2690", "3.1", "contact capacity growth pad")
CONTACT_REGROWTH_FACTOR = _c("CONTACT_REGROWTH_FACTOR", 2, "willsim_adapter.py:2704", "3.1", "contact capacity regrowth factor after a second overflow")
CONTACT_REGROWTH_PAD = _c("CONTACT_REGROWTH_PAD", 2048, "willsim_adapter.py:2704", "3.1", "contact capacity regrowth pad")
STEEL_EAGER_RESIZE_WARMUP_STEPS = _c("STEEL_EAGER_RESIZE_WARMUP_STEPS", 4, "willsim_adapter.py:2769", "3.1", "steps with per-substep capacity guard")
STEEL_OBSERVABLE_TAIL_STEPS = _c("STEEL_OBSERVABLE_TAIL_STEPS", 2, "willsim_adapter.py:2777", "3.1", "even observable tail after graphed chunks")
STEEL_GRAPH_CHUNK_MIN_STEPS = _c("STEEL_GRAPH_CHUNK_MIN_STEPS", 10, "willsim_adapter.py:2777", "3.1", "chunk length using an observable tail")
GRAPH_PAIRS_LARGE = _c("GRAPH_PAIRS_LARGE", 4, "willsim_adapter.py:2800", "3.1", "ping-pong pairs per captured graph for long chunks")
GRAPH_PAIRS_LARGE_MIN_STEPS = _c("GRAPH_PAIRS_LARGE_MIN_STEPS", 8, "willsim_adapter.py:2800", "3.1", "remaining steps for the large graph")
GRAPH_PAIRS_MEDIUM = _c("GRAPH_PAIRS_MEDIUM", 2, "willsim_adapter.py:2800", "3.1", "ping-pong pairs per captured graph for medium chunks")
GRAPH_PAIRS_MEDIUM_MIN_STEPS = _c("GRAPH_PAIRS_MEDIUM_MIN_STEPS", 4, "willsim_adapter.py:2800", "3.1", "remaining steps for the medium graph")
STEEL_GRAPH_CACHE_SIZE = _c("STEEL_GRAPH_CACHE_SIZE", 4, "willsim_adapter.py:2825", "3.1", "cached steel step graphs")
POLL_EVERY_SUBSTEP_MAX_CHUNK = _c("POLL_EVERY_SUBSTEP_MAX_CHUNK", 16, "willsim_adapter.py:2863", "3.1", "chunk length polled every substep")
CONTACT_NORMAL_MIN_NORM = _c("CONTACT_NORMAL_MIN_NORM", 1e-9, "willsim_adapter.py:2978", "3.1", "degenerate contact normal guard")
STEEL_CONTACT_REPORT_MARGIN_M = _c("STEEL_CONTACT_REPORT_MARGIN_M", 0.005, "willsim_adapter.py:3009", "3.1", "reported steel contact margin (action-at-a-distance bound)")
TIMING_GRAPH_PAIRS = _c("TIMING_GRAPH_PAIRS", 5, "willsim_adapter.py:3131", "3.1", "ping-pong pairs per pure-timing graph")
GRAPH_DT_MATCH_TOL_S = _c("GRAPH_DT_MATCH_TOL_S", 1e-12, "newton_adapter.py:5420", "3.1", "graph substep match tolerance")
MUJOCO_NCONMAX_CEIL_LARGE_N = _c("MUJOCO_NCONMAX_CEIL_LARGE_N", 65536, "newton_adapter.py:1617", "3.1", "MuJoCo contact ceiling for N > 1200 bodies")
MUJOCO_NCONMAX_CEIL = _c("MUJOCO_NCONMAX_CEIL", 131072, "newton_adapter.py:1617", "3.1", "MuJoCo contact ceiling")
MUJOCO_LARGE_N_BODIES = _c("MUJOCO_LARGE_N_BODIES", 1200, "newton_adapter.py:1617", "3.1", "body count of the reduced ceiling")
MUJOCO_NCONMAX_MIN = _c("MUJOCO_NCONMAX_MIN", 1024, "newton_adapter.py:1618", "3.1", "MuJoCo contact floor (single world)")
MUJOCO_CONTACTS_PER_BODY = _c("MUJOCO_CONTACTS_PER_BODY", 96, "newton_adapter.py:1618", "3.1", "MuJoCo contacts per body (single world)")
MUJOCO_NJMAX_MIN = _c("MUJOCO_NJMAX_MIN", 4096, "newton_adapter.py:1619", "3.1", "MuJoCo constraint floor (single world)")
MUJOCO_CONSTRAINTS_PER_CONTACT = _c("MUJOCO_CONSTRAINTS_PER_CONTACT", 4, "newton_adapter.py:1619", "3.1", "MuJoCo constraint rows per contact")
MUJOCO_NCONMAX_MIN_BATCHED = _c("MUJOCO_NCONMAX_MIN_BATCHED", 64, "newton_adapter.py:1621", "3.1", "MuJoCo contact floor per world (batched)")
MUJOCO_CONTACTS_PER_BODY_BATCHED = _c("MUJOCO_CONTACTS_PER_BODY_BATCHED", 16, "newton_adapter.py:1621", "3.1", "MuJoCo contacts per body (batched)")
MUJOCO_NJMAX_MIN_BATCHED = _c("MUJOCO_NJMAX_MIN_BATCHED", 256, "newton_adapter.py:1622", "3.1", "MuJoCo constraint floor per world (batched)")
MUJOCO_NCONMAX_SCALED_CEIL = _c("MUJOCO_NCONMAX_SCALED_CEIL", 524288, "newton_adapter.py:1627", "3.1", "MuJoCo scaled contact ceiling")
MUJOCO_NJMAX_SCALED_CEIL = _c("MUJOCO_NJMAX_SCALED_CEIL", 2097152, "newton_adapter.py:1628", "3.1", "MuJoCo scaled constraint ceiling")
MUJOCO_LS_ITERATIONS_MIN = _c("MUJOCO_LS_ITERATIONS_MIN", 10, "newton_adapter.py:1634", "3.1", "MuJoCo line-search iterations floor")
MUJOCO_LS_ITERATIONS_FACTOR = _c("MUJOCO_LS_ITERATIONS_FACTOR", 2, "newton_adapter.py:1634", "3.1", "MuJoCo line-search iterations per iteration")
MUJOCO_FRICTIONLESS_MU = _c("MUJOCO_FRICTIONLESS_MU", 1e-9, "newton_adapter.py:4099", "3.1", "friction below which condim = 1")
MUJOCO_LIMIT_MATCH_TOL = _c("MUJOCO_LIMIT_MATCH_TOL", 1e-4, "newton_adapter.py:4158", "3.1", "joint-limit range match tolerance")
MUJOCO_LIMIT_RESTITUTION_MIN = _c("MUJOCO_LIMIT_RESTITUTION_MIN", 1e-6, "newton_adapter.py:4169", "3.1", "restitution enabling the limit solimp override")
MUJOCO_LIMIT_SOLIMP = _c("MUJOCO_LIMIT_SOLIMP", (0.94, 0.982, 0.001, 0.5, 2.0), "newton_adapter.py:4170", "3.1", "joint-limit solimp for restitutive limits")
MUJOCO_ITERATION_OVERFLOW_BITS = _c("MUJOCO_ITERATION_OVERFLOW_BITS", (9, 10), "newton_adapter.py:5169", "3.1", "overflow bits meaning solver / line-search iteration exhaustion")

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
# Continuum grid, seals, volume recovery (retire 3.3)
# ---------------------------------------------------------------------------

QUAT_NORM_EPS = _c("QUAT_NORM_EPS", 1.0e-12, "newton_adapter.py:111", "3.3", "degenerate quaternion guard")
AXIS_NORM_EPS = _c("AXIS_NORM_EPS", 1.0e-9, "willsim_adapter.py:456", "3.3", "degenerate joint axis guard")
VERTICAL_AXIS_MIN_FRACTION = _c("VERTICAL_AXIS_MIN_FRACTION", 0.90, "willsim_adapter.py:456", "3.3", "|axis_z| / |axis| above which a joint axis counts as vertical")
VESSEL_MIN_WALL_COUNT = _c("VESSEL_MIN_WALL_COUNT", 4, "willsim_adapter.py:194", "3.3", "minimum box sub-shapes forming a compound vessel")
VESSEL_WALL_OFFSET_EPS_M = _c("VESSEL_WALL_OFFSET_EPS_M", 1e-6, "willsim_adapter.py:206", "3.3", "wall local-offset sign threshold")
VESSEL_FLOOR_SLAB_HEIGHT_FRACTION = _c("VESSEL_FLOOR_SLAB_HEIGHT_FRACTION", 0.25, "willsim_adapter.py:240", "3.3", "floor slab height fraction of wall height")
VESSEL_FLOOR_Z_TOL_M = _c("VESSEL_FLOOR_Z_TOL_M", 0.05, "willsim_adapter.py:240", "3.3", "floor slab top tolerance above the wall bottom")
VESSEL_BAFFLE_INSIDE_TOL_M = _c("VESSEL_BAFFLE_INSIDE_TOL_M", 1e-4, "willsim_adapter.py:244", "3.3", "interior divider containment tolerance")
VESSEL_STANDALONE_BAFFLE_XY_TOL_M = _c("VESSEL_STANDALONE_BAFFLE_XY_TOL_M", 0.01, "willsim_adapter.py:277", "3.3", "standalone baffle cavity containment tolerance")
VESSEL_STANDALONE_BAFFLE_STRICT_TOL_M = _c("VESSEL_STANDALONE_BAFFLE_STRICT_TOL_M", 1e-3, "willsim_adapter.py:281", "3.3", "standalone baffle strict-interior / z-overlap tolerance")
SEAL_MIN_POSITIVE_GAP_M = _c("SEAL_MIN_POSITIVE_GAP_M", 1.0e-6, "willsim_adapter.py:323", "3.3", "smallest gap/thickness counted as a sub-voxel feature")
SEAL_CHAMBER_TOL_M = _c("SEAL_CHAMBER_TOL_M", 0.02, "willsim_adapter.py:342", "3.3", "piston-in-chamber containment tolerance")
SEAL_FLUID_ENCLOSURE_TOL_M = _c("SEAL_FLUID_ENCLOSURE_TOL_M", 0.01, "willsim_adapter.py:371", "3.3", "fluid-inside-vessel lateral/bottom tolerance")
SEAL_FLUID_ENCLOSURE_TOP_TOL_M = _c("SEAL_FLUID_ENCLOSURE_TOP_TOL_M", 0.05, "willsim_adapter.py:376", "3.3", "fluid-inside-vessel top tolerance")
SEAL_SUBVOXEL_FRACTION = _c("SEAL_SUBVOXEL_FRACTION", 0.5, "willsim_adapter.py:481", "3.3", "clearance / voxel ratio below which a seal is needed")
SEAL_PISTON_SIDE_TOL_M = _c("SEAL_PISTON_SIDE_TOL_M", 0.005, "willsim_adapter.py:495", "3.3", "fluid-above/below-piston classification tolerance")
SEAL_MARGIN_MAX_M = _c("SEAL_MARGIN_MAX_M", 0.001, "willsim_adapter.py:517", "3.3", "analytic seal margin upper bound")
SEAL_MARGIN_MIN_M = _c("SEAL_MARGIN_MIN_M", 0.0005, "willsim_adapter.py:517", "3.3", "analytic seal margin lower bound")
SEAL_UNBOUNDED_PISTON_XY_M = _c("SEAL_UNBOUNDED_PISTON_XY_M", 1.0e6, "willsim_adapter.py:549", "3.3", "piston footprint sentinel for static (piston-less) seals")
SEAL_STATIC_MARGIN_FRACTION = _c("SEAL_STATIC_MARGIN_FRACTION", 0.25, "willsim_adapter.py:557", "3.3", "static seal margin as a fraction of the thinnest feature")
SEAL_RIGID_GAP_MAX_M = _c("SEAL_RIGID_GAP_MAX_M", 0.0004, "willsim_adapter.py:1300", "3.3", "narrow-phase gap cap in sub-voxel sealed vessels")
SEAL_RIGID_GAP_FRACTION = _c("SEAL_RIGID_GAP_FRACTION", 0.4, "willsim_adapter.py:1300", "3.3", "narrow-phase gap as a fraction of the sub-voxel clearance")
INTROSPECT_SPACING_FLOOR_M = _c("INTROSPECT_SPACING_FLOOR_M", 1.0e-4, "willsim_adapter.py:1047", "3.3", "particle spacing floor")
INTROSPECT_VOXEL_PER_SPACING = _c("INTROSPECT_VOXEL_PER_SPACING", 2.0, "willsim_adapter.py:1048", "3.3", "voxel size per particle spacing before grid sizing")
INTROSPECT_PARTICLE_VOLUME_FLOOR_M3 = _c("INTROSPECT_PARTICLE_VOLUME_FLOOR_M3", 1.0e-12, "willsim_adapter.py:1053", "3.3", "particle volume floor")
MPM_LAZY_VDB_HALO_DEFAULT = _c("MPM_LAZY_VDB_HALO_DEFAULT", 2, "willsim_adapter.py:1374", "3.3", "lazy VDB halo without a plan")
MPM_DOMAIN_MAX_COORD_M = _c("MPM_DOMAIN_MAX_COORD_M", 20.0, "willsim_adapter.py:1375", "3.3", "MPM domain coordinate bound")
MPM_FIXED_GRID_PADDING_MAX = _c("MPM_FIXED_GRID_PADDING_MAX", 2, "willsim_adapter.py:1387", "3.3", "fixed-grid padding cap [voxels]")
MPM_SPARSE_GRID_PADDING_MAX = _c("MPM_SPARSE_GRID_PADDING_MAX", 4, "willsim_adapter.py:1389", "3.3", "sparse-grid padding cap [voxels]")
MPM_LARGE_FSI_PARTICLE_THRESHOLD = _c("MPM_LARGE_FSI_PARTICLE_THRESHOLD", 15_000, "willsim_adapter.py:1644", "3.3", "particle count of the unconstrained large-FSI branch")
SEAL_VOXEL_SIZE_MAX_M = _c("SEAL_VOXEL_SIZE_MAX_M", 0.013, "willsim_adapter.py:1651", "3.3", "voxel cap in sealed vessels")
SEAL_MPM_MIN_ITERATIONS = _c("SEAL_MPM_MIN_ITERATIONS", 200, "willsim_adapter.py:1652", "3.3", "pressure iterations floor in sealed vessels")
SEAL_MPM_TOLERANCE = _c("SEAL_MPM_TOLERANCE", 1.0e-4, "willsim_adapter.py:1653", "3.3", "pressure tolerance cap in sealed vessels")
SEAL_VOLUME_RECOVERY_TIME_MAX_S = _c("SEAL_VOLUME_RECOVERY_TIME_MAX_S", 0.015, "willsim_adapter.py:1655", "3.3", "volume recovery time cap in sealed vessels")
SEAL_VOLUME_RECOVERY_TARGET = _c("SEAL_VOLUME_RECOVERY_TARGET", 0.91, "willsim_adapter.py:1657", "3.3", "volume recovery target in sealed vessels (grid-boundary bias compensation)")
LARGE_FSI_MPM_MAX_ITERATIONS = _c("LARGE_FSI_MPM_MAX_ITERATIONS", 55, "willsim_adapter.py:1661", "3.3", "pressure iterations cap for large unconstrained FSI")
LARGE_FSI_VOLUME_RECOVERY_TIME_MAX_S = _c("LARGE_FSI_VOLUME_RECOVERY_TIME_MAX_S", 0.015, "willsim_adapter.py:1663", "3.3", "volume recovery time cap for large unconstrained FSI")
LARGE_FSI_VOLUME_RECOVERY_TARGET = _c("LARGE_FSI_VOLUME_RECOVERY_TARGET", 0.96, "willsim_adapter.py:1665", "3.3", "volume recovery target for large unconstrained FSI")
RIGID_MPM_MAX_ITERATIONS = _c("RIGID_MPM_MAX_ITERATIONS", 80, "willsim_adapter.py:1667", "3.3", "pressure iterations cap otherwise")
MPM_BAFFLE_DEFAULT_SPACING_M = _c("MPM_BAFFLE_DEFAULT_SPACING_M", 0.008, "willsim_adapter.py:2362", "3.3", "spacing hint default for baffle grid alignment")
MPM_BAFFLE_VOXEL_FLOOR_M = _c("MPM_BAFFLE_VOXEL_FLOOR_M", 0.008, "willsim_adapter.py:2366", "3.3", "voxel floor for baffle grid alignment")
MPM_BAFFLE_MIN_ITERATIONS = _c("MPM_BAFFLE_MIN_ITERATIONS", 80, "willsim_adapter.py:2368", "3.3", "pressure iterations floor with a static baffle")
MPM_DEFAULT_PARTICLE_SPACING_M = _c("MPM_DEFAULT_PARTICLE_SPACING_M", 0.005, "newton_adapter.py:1671", "3.3", "particle spacing without continua")
MPM_PARTICLES_PER_CELL = _c("MPM_PARTICLES_PER_CELL", 2, "newton_adapter.py:1672", "3.3", "particles per cell per axis")
MPM_VOXEL_MIN_M = _c("MPM_VOXEL_MIN_M", 0.004, "newton_adapter.py:1673", "3.3", "voxel size floor")
MPM_VOXEL_MAX_M = _c("MPM_VOXEL_MAX_M", 0.02, "newton_adapter.py:1673", "3.3", "voxel size cap")
MPM_RESOLUTION_SCALE_MIN = _c("MPM_RESOLUTION_SCALE_MIN", 0.25, "newton_adapter.py:1587", "3.3", "resolution request floor")
MPM_DEFAULT_OPEN_BOX_INNER_SIZE_M = _c("MPM_DEFAULT_OPEN_BOX_INNER_SIZE_M", (0.3, 0.3, 0.25), "newton_adapter.py:1689", "3.3", "open container inner size default (grid sizing)")
MPM_SPAN_PAD_XY_M = _c("MPM_SPAN_PAD_XY_M", 0.15, "newton_adapter.py:1721", "3.3", "horizontal grid span pad")
MPM_SPAN_PAD_Z_M = _c("MPM_SPAN_PAD_Z_M", 0.20, "newton_adapter.py:1723", "3.3", "vertical grid span pad")
MPM_DEFAULT_SPAN_M = _c("MPM_DEFAULT_SPAN_M", 0.4, "newton_adapter.py:1721", "3.3", "grid span without geometry")
MPM_ACTIVE_CELL_PAD_CELLS = _c("MPM_ACTIVE_CELL_PAD_CELLS", 16.0, "newton_adapter.py:1724", "3.3", "active cell pad per axis [cells]")
MPM_ACTIVE_CELLS_POW2_MIN = _c("MPM_ACTIVE_CELLS_POW2_MIN", 12, "newton_adapter.py:1725", "3.3", "active cell exponent floor")
MPM_ACTIVE_CELLS_POW2_MAX = _c("MPM_ACTIVE_CELLS_POW2_MAX", 22, "newton_adapter.py:1725", "3.3", "active cell exponent cap")
MPM_CELL_COUNT_FLOOR = _c("MPM_CELL_COUNT_FLOOR", 64.0, "newton_adapter.py:1725", "3.3", "cell count floor in log2")
MPM_FIXED_GRID_ENCLOSURE_TOL_M = _c("MPM_FIXED_GRID_ENCLOSURE_TOL_M", 0.02, "newton_adapter.py:1749", "3.3", "fill-inside-container tolerance")
MPM_SPAN_EPS_M = _c("MPM_SPAN_EPS_M", 1e-6, "newton_adapter.py:1751", "3.3", "container span guard")
MPM_FIXED_GRID_FILL_FRACTION = _c("MPM_FIXED_GRID_FILL_FRACTION", 0.70, "newton_adapter.py:1753", "3.3", "fill footprint fraction for a fixed grid")
MPM_ACTIVE_CELLS_POW2_CAP = _c("MPM_ACTIVE_CELLS_POW2_CAP", 23, "newton_adapter.py:1765", "3.3", "scaled active cell exponent cap")
MPM_MIN_CELLS_FROM_PARTICLES = _c("MPM_MIN_CELLS_FROM_PARTICLES", 4096, "newton_adapter.py:1771", "3.3", "cell floor from particle overrides")
MPM_CELLS_PER_PARTICLE_BLOCK = _c("MPM_CELLS_PER_PARTICLE_BLOCK", 4, "newton_adapter.py:1771", "3.3", "cells per ppc^3 particle block")
MPM_TOLERANCE = _c("MPM_TOLERANCE", 1.0e-3, "newton_adapter.py:1778", "3.3", "pressure tolerance")
MPM_MAX_ITERATIONS_CAP = _c("MPM_MAX_ITERATIONS_CAP", 250, "newton_adapter.py:1779", "3.3", "pressure iterations cap")
MPM_MIN_ITERATIONS = _c("MPM_MIN_ITERATIONS", 50, "newton_adapter.py:1779", "3.3", "pressure iterations floor")
MPM_ITERATIONS_PER_BUDGET_ITER = _c("MPM_ITERATIONS_PER_BUDGET_ITER", 5, "newton_adapter.py:1779", "3.3", "pressure iterations per budget iteration")
MPM_GRID_PADDING = _c("MPM_GRID_PADDING", 8, "newton_adapter.py:1781", "3.3", "grid padding before fixed/sparse caps")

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
# Permanent policy and physical conventions (not retired)
# ---------------------------------------------------------------------------

OGC_NEWTON_TEMPLATES = _c(
    "OGC_NEWTON_TEMPLATES", (2, 4, 6), "willsim_adapter.py:2259", "policy",
    "captured Newton-graph lengths K (plan directive 4): a bounded set of graph variants per scene; the derived "
    "iteration bound max(k_geo, k_contact) selects the smallest template and unconverged steps escalate through it",
)
OGC_SELF_BROADPHASE_DHAT_MULTIPLE = _c(
    "OGC_SELF_BROADPHASE_DHAT_MULTIPLE", 4.0, "solver_elastic_ogc.py:1822", "policy",
    "cloth self-contact broadphase radius beyond the offset surface in barrier widths: pairs inside it shrink the OGC "
    "safety radii (O(V T) brute-force search cost versus coverage of fast approach within one iteration)",
)
OGC_SELF_CONTACT_ALL_PAIRS_MAX = _c(
    "OGC_SELF_CONTACT_ALL_PAIRS_MAX", 4.0e6, "solver_elastic_ogc.py:1825", "policy",
    "the OGC cloth self-contact broadphase is all-pairs (V T + E^2 / 2 candidate tests per Newton assembly): at the "
    "~2e10 candidates/s a 48-byte-per-candidate pass sustains on L40S-class memory bandwidth this keeps the "
    "broadphase near 0.2 ms per assembly (about a third of a 4-substep real-time frame at K = 6); larger self-colliding "
    "cloth stays on the hashed VBD route until a BVH broadphase lands",
)
DEFAULT_GRAVITY_M_S2 = _c(
    "DEFAULT_GRAVITY_M_S2", 9.81, "willsim_adapter.py:2332", "physics",
    "ModelMetadata default gravity magnitude when a front-end authors none (conventional standard gravity)",
)
