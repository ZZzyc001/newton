# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Neutral scene intermediate representation (``ModelMetadata``) consumed by ``WillSimEngine``.

A front-end (USD importer, benchmark harness, agent-generated scene) translates its authored scene into a
``newton.Model`` plus this neutral metadata. The metadata carries only geometry, materials, topology and
prescribed-motion information indexed by integer body/particle ranges -- never entity names, scene names or
benchmark identifiers. Every field is plain Python/NumPy so Layers 1-2 (``SceneIntrospector``,
``PolicySynthesizer``) run on CPU hosts without Warp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

from .builders import legacy_calibration as LC

__all__ = [
    "DeformableEntityMeta",
    "FluidEntityMeta",
    "JointMeta",
    "ModelMetadata",
    "PrimitiveMeta",
    "SpringMeta",
]

CLOTH_GEOMETRIES = ("sheet", "chain", "rod")


@dataclass
class PrimitiveMeta:
    """Authored rigid geometry of one rigid entity (static world geometry or a simulated body).

    Attributes:
        kind: Geometric primitive (``"box"``, ``"sphere"``, ``"capsule"``, ``"cylinder"``, ``"plane"``,
            ``"open_box"``, ``"hollow_cylinder"``, ``"mesh"``, ``"compound"``, ``"tri_ground"``).
        body_index: World-0 body index, or ``-1`` for static world geometry.
        pos: Authored world position [m].
        quat_wxyz: Authored orientation quaternion (w, x, y, z), not renormalized.
        dims: Numeric geometric parameters exactly as authored (``half_extents_m``, ``radius_m``,
            ``inner_size_m``, ``wall_thickness_m``, ``normal``, ``sub_shapes``, ``origin_bottom``, ...).
        is_static: Authored as static (immovable) geometry.
        is_kinematic: Authored with prescribed (kinematic) motion.
        mu: Coulomb friction coefficient [-].
        restitution: Normal restitution coefficient [-].
        mass_kg: Authored mass [kg], or ``None`` when the mass is density-defined.
        density_kg_m3: Authored density [kg/m^3], or ``None``.
        vel: Authored initial linear velocity [m/s].
        kinematic_waypoints: Prescribed-trajectory waypoint positions [m] (empty when not trajectory-driven).
    """

    kind: str
    body_index: int
    pos: Tuple[float, ...]
    quat_wxyz: Tuple[float, ...]
    dims: Dict[str, Any]
    is_static: bool
    is_kinematic: bool
    mu: float
    restitution: float
    mass_kg: Optional[float] = None
    density_kg_m3: Optional[float] = None
    vel: Tuple[float, ...] = (0.0, 0.0, 0.0)
    kinematic_waypoints: Tuple[Tuple[float, ...], ...] = ()

    def char_extents(self) -> Tuple[float, float, float]:
        """Characteristic full bounding extents ``(dx, dy, dz)`` [m] of the authored primitive."""
        p = self.dims or {}
        if self.kind == "box":
            he = p.get("half_extents_m", [LC.DEFAULT_BOX_HALF_EXTENT_M] * 3)
            return (2.0 * float(he[0]), 2.0 * float(he[1]), 2.0 * float(he[2]))
        if self.kind == "sphere":
            d = 2.0 * float(p.get("radius_m", LC.DEFAULT_PRIMITIVE_RADIUS_M))
            return (d, d, d)
        if self.kind in ("capsule", "cylinder"):
            r = float(p.get("radius_m", LC.DEFAULT_PRIMITIVE_RADIUS_M))
            hl = float(p.get("half_length_m", 0.5 * float(p.get("height_m", LC.DEFAULT_PRIMITIVE_HEIGHT_M))))
            return (2.0 * r, 2.0 * r, 2.0 * (hl + (r if self.kind == "capsule" else 0.0)))
        if self.kind == "open_box":
            ins = p.get("inner_size_m", [LC.DEFAULT_OPEN_BOX_INNER_SIZE_M] * 3)
            wt = float(p.get("wall_thickness_m", LC.DEFAULT_OPEN_BOX_WALL_THICKNESS_M))
            return (float(ins[0]) + 2.0 * wt, float(ins[1]) + 2.0 * wt, float(ins[2]) + wt)
        he = p.get("half_extents_m")
        if isinstance(he, (list, tuple)) and len(he) >= 3:
            return (2.0 * float(he[0]), 2.0 * float(he[1]), 2.0 * float(he[2]))
        return (LC.DEFAULT_UNKNOWN_EXTENT_M, LC.DEFAULT_UNKNOWN_EXTENT_M, LC.DEFAULT_UNKNOWN_EXTENT_M)

    def resolved_mass_kg(self) -> float:
        """Mass [kg]: authored mass, else density times characteristic box volume, else the unit default."""
        if self.mass_kg is not None:
            return max(0.0, float(self.mass_kg))
        if self.density_kg_m3 is not None:
            ex, ey, ez = self.char_extents()
            return max(0.0, float(self.density_kg_m3) * ex * ey * ez)
        return LC.DEFAULT_BODY_MASS_KG


@dataclass
class DeformableEntityMeta:
    """One deformable solid or cloth/rod entity occupying a contiguous world-0 particle range.

    Attributes:
        kind: ``"cloth"`` (surface / curve) or ``"volumetric"``.
        particle_range: World-0 global particle index range ``[start, end)``.
        tris, tets, hexes: Element connectivity in local vertex ids (``None`` when absent).
        pinned: Authored pinned local vertex ids (``None`` when none).
        youngs_modulus_pa, poissons_ratio, density_kg_m3, damping_ratio, thickness_m, mu: Material constants.
        self_collision: Authored self-collision request.
        params: Numeric / structural parameters (``size_m``, ``radius_m``, ``grid_res``,
            ``has_rigid_attachments``, ``has_initial_wrap``, ``has_end_masses``, ``has_applied_load``).
        geometry: Authored geometry family (``"box"``, ``"sphere"``, ``"sheet"``, ``"chain"``, ``"rod"``).
        pos: Authored center position [m].
    """

    kind: str
    particle_range: Tuple[int, int]
    tris: Any
    tets: Any
    hexes: Any
    pinned: Any
    youngs_modulus_pa: float
    poissons_ratio: float
    density_kg_m3: float
    damping_ratio: float
    thickness_m: float
    mu: float
    self_collision: bool
    params: Dict[str, Any] = field(default_factory=dict)
    geometry: str = "box"
    pos: Tuple[float, ...] = (0.0, 0.0, 0.0)

    @property
    def is_cloth_family(self) -> bool:
        return self.geometry in CLOTH_GEOMETRIES


@dataclass
class FluidEntityMeta:
    """One fluid or granular continuum seeded on a contiguous world-0 particle range.

    Attributes:
        kind: ``"liquid"`` or ``"granular"``.
        particle_range: World-0 global particle index range ``[start, end)``.
        particle_spacing_m, density_kg_m3, viscosity_pa_s, friction_angle_deg, cohesion_pa: Material constants.
        init_box_min, init_box_max: Authored initial bounding box [m].
        params: Numeric extras: ``sub_boxes`` (authored seeding sub-boxes), ``fill_box_min`` /
            ``fill_box_max`` (resolved particle-fill bounds), ``spacing_param_m`` (optional authored spacing hint).
    """

    kind: str
    particle_range: Tuple[int, int]
    particle_spacing_m: float
    density_kg_m3: float
    viscosity_pa_s: float
    friction_angle_deg: float
    cohesion_pa: float
    init_box_min: Tuple[float, ...]
    init_box_max: Tuple[float, ...]
    params: Dict[str, Any] = field(default_factory=dict)

    def seeding_boxes(self) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
        """Authored seeding boxes (sub-boxes when given, else the initial bounding box)."""
        sbs = self.params.get("sub_boxes")
        if isinstance(sbs, list) and sbs:
            return [
                (
                    (float(sb[0][0]), float(sb[0][1]), float(sb[0][2])),
                    (float(sb[1][0]), float(sb[1][1]), float(sb[1][2])),
                )
                for sb in sbs
            ]
        return [
            (
                (float(self.init_box_min[0]), float(self.init_box_min[1]), float(self.init_box_min[2])),
                (float(self.init_box_max[0]), float(self.init_box_max[1]), float(self.init_box_max[2])),
            )
        ]


@dataclass
class SpringMeta:
    """Linear spring along a world axis acting on a body that has no native Newton joint."""

    child_body: int
    parent_body: int
    axis: Tuple[float, ...]
    anchor: Tuple[float, ...]
    rest_pos: Tuple[float, ...]
    stiffness: float
    damping: float


@dataclass
class JointMeta:
    """Neutral joint descriptor (all authored joints, including springs and loop closures).

    Attributes:
        kind: ``"revolute"``, ``"prismatic"``, ``"fixed"`` or ``"spring_1d"``.
        joint_index: Builder joint index (``-1`` when not instantiated as a native joint).
        parent_body, child_body: World-0 body indices (``-1`` for world / static geometry).
        axis: Authored joint axis (world frame, not renormalized).
        limits: ``(lower, upper)`` limits or ``None``.
        stiffness, damping, restitution: Joint drive / spring and limit restitution coefficients.
        parent_primitive, child_primitive: Indices into ``ModelMetadata.primitives`` (``-1`` for world).
        anchor: Authored anchor position [m].
        rest_pos: Spring rest position of the child body [m] (``None`` for non-spring joints).
        dof_index: First DOF index of the joint in world 0 (``-1`` when unknown).
        limit_solref: Joint-limit (time constant, damping ratio) pair or ``None``.
        armature, frictionloss: Joint armature and dry friction.
        is_loop_closure: Closes a kinematic loop.
        limit_solref_order: Application order of ``limit_solref`` (builder joint traversal order).
    """

    kind: str
    joint_index: int
    parent_body: int
    child_body: int
    axis: Tuple[float, ...]
    limits: Optional[Tuple[float, float]]
    stiffness: float
    damping: float
    restitution: float
    parent_primitive: int = -1
    child_primitive: int = -1
    anchor: Tuple[float, ...] = (0.0, 0.0, 0.0)
    rest_pos: Optional[Tuple[float, ...]] = None
    dof_index: int = -1
    limit_solref: Optional[Tuple[float, float]] = None
    armature: float = 0.0
    frictionloss: float = 0.0
    is_loop_closure: bool = False
    limit_solref_order: int = -1


@dataclass
class ModelMetadata:
    """Neutral scene IR accompanying a ``newton.Model``.

    Attributes:
        num_worlds: Number of replicated worlds.
        bodies_per_world, particles_per_world: Per-world body / particle counts.
        gravity: Gravity vector [m/s^2].
        primitives, deformables, fluids, springs, joints: Entity descriptors (world 0).
        kinematic_bodies: World-0 body indices with prescribed kinematics.
        legacy_padding_bodies: Phase-1-only global body indices of parked batch padding bodies (retired in 3.1).
        world_initial_overrides: Per-world initial pose/velocity overrides keyed by world then body index.
        aux_models: Auxiliary models built by the front-end, e.g. ``{"cloth_only_batched": (Model, ModelMetadata)}``.
        declared_media: Media tags declared by the scene author in addition to the entities present.
        num_actuators: Number of authored scenario actuators (forces, drives, prescribed trajectories).
    """

    num_worlds: int = 1
    bodies_per_world: int = 0
    particles_per_world: int = 0
    gravity: Tuple[float, ...] = (0.0, 0.0, -LC.STANDARD_GRAVITY_M_S2)
    primitives: List[PrimitiveMeta] = field(default_factory=list)
    deformables: List[DeformableEntityMeta] = field(default_factory=list)
    fluids: List[FluidEntityMeta] = field(default_factory=list)
    springs: List[SpringMeta] = field(default_factory=list)
    joints: List[JointMeta] = field(default_factory=list)
    kinematic_bodies: List[int] = field(default_factory=list)
    legacy_padding_bodies: List[int] = field(default_factory=list)
    world_initial_overrides: Dict[int, Dict[int, Dict[str, Any]]] = field(default_factory=dict)
    aux_models: Dict[str, Any] = field(default_factory=dict)
    declared_media: Tuple[str, ...] = ()
    num_actuators: int = 0

    @property
    def gravity_magnitude(self) -> float:
        gx, gy, gz = [float(g) for g in self.gravity]
        return math.sqrt(gx * gx + gy * gy + gz * gz)

    def dynamic_primitives(self) -> List[PrimitiveMeta]:
        return [p for p in self.primitives if not p.is_static]

    def primitive_for_body(self, body_index: int) -> Optional[PrimitiveMeta]:
        for p in self.primitives:
            if p.body_index == int(body_index) and p.body_index >= 0:
                return p
        return None
