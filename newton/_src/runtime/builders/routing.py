# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Layer 2 backend routing: pure function of ``ModelMetadata``, ``SceneDescriptor`` and the coupling tier.

Selects which engine backend (concrete solver stack) a scene runs on. Every decision reads only neutral
geometry, materials, topology and media information (no names or identifiers). The routing table
reproduces the Phase-0 architecture selection exactly; the legacy architecture strings are kept so
existing reports stay comparable (``legacy_architecture``).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Set, Tuple

from ..validation import UnsupportedChannelError
from . import legacy_calibration as LC

__all__ = [
    "BACKENDS",
    "BACKEND_TO_LEGACY",
    "LEGACY_TO_BACKEND",
    "base_architecture",
    "FREE_BODY_COUPLING",
    "continuum_projection",
    "effective_media",
    "is_moving_obstacle",
    "is_trimedia",
    "legacy_architecture",
    "ogc_capability",
    "rigid_block_layout",
    "select_backend",
    "self_contact_candidates",
    "uses_mpm_grid",
]

#: Engine backends (concrete solver stacks owned by ``WillSimEngine``).
BACKENDS = (
    "steel",
    "mujoco",
    "vbd",
    "elastic_ogc",
    "implicit_mpm",
    "coupled_rigid_mpm",
    "coupled_cloth_mpm",
    "coupled_rigid_elastic",
    "coupled_trimedia",
)

#: Phase-0 architecture label of each backend (reported as ``solver_architecture``).
BACKEND_TO_LEGACY = {
    "steel": "willsim_steel",
    "mujoco": "mujoco",
    "vbd": "vbd",
    "elastic_ogc": "willsim_elastic_ogc",
    "implicit_mpm": "implicit_mpm",
    "coupled_rigid_mpm": "willsim_coupled_rigid_mpm",
    "coupled_cloth_mpm": "coupled_proxy_vbd_mpm",
    "coupled_rigid_elastic": "willsim_coupled_rigid_elastic",
    "coupled_trimedia": "willsim_coupled_trimedia",
}
LEGACY_TO_BACKEND = {v: k for k, v in BACKEND_TO_LEGACY.items()}


def effective_media(md: Any) -> Set[str]:
    """Media present in the scene: declared media plus the media implied by the entities."""
    media: Set[str] = set(md.declared_media)
    if md.primitives:
        media.add("rigid")
    for df in md.deformables:
        media.add("cloth" if df.is_cloth_family else "deformable")
    for fl in md.fluids:
        media.add("granular" if fl.kind == "granular" else "fluid")
    return media


def _has_dynamic_rigid(md: Any) -> bool:
    return any(not p.is_static for p in md.primitives)


def is_trimedia(md: Any) -> bool:
    """Dynamic rigid + cloth + fluid/granular without volumetric solids (any world count)."""
    eff = effective_media(md)
    has_cloth = "cloth" in eff
    has_mpm = ("fluid" in eff) or ("granular" in eff)
    has_vol_def = "deformable" in eff
    return bool(has_cloth and has_mpm and _has_dynamic_rigid(md) and (not has_vol_def))


def base_architecture(md: Any) -> str:
    """Single-medium / pairwise architecture implied by the media mix (tri-media handled first).

    Raises:
        UnsupportedChannelError: The media mix has no coupler (volumetric solid + continuum, or tri-media
            combinations outside the rigid + cloth + fluid class); a ``ValueError``.
    """
    if is_trimedia(md):
        return "willsim_coupled_trimedia"
    eff = effective_media(md)
    has_mpm = ("fluid" in eff) or ("granular" in eff)
    has_def = "deformable" in eff
    has_vbd = has_def or ("cloth" in eff)
    has_dyn_rigid = _has_dynamic_rigid(md)
    explicit_tri = ("rigid" in set(md.declared_media)) and has_vbd and has_mpm
    if has_vbd and has_mpm:
        if has_dyn_rigid or explicit_tri:
            raise UnsupportedChannelError("rigid + deformable + continuum mix has no engine coupler")
        if has_def:
            raise UnsupportedChannelError("volumetric solid + continuum mix has no engine coupler")
        return "coupled_proxy_vbd_mpm"
    if has_mpm:
        return "coupled_proxy_mujoco_mpm" if has_dyn_rigid else "implicit_mpm"
    if has_vbd:
        return "vbd"
    return "mujoco"


def continuum_projection(md: Any) -> Any:
    """Metadata view of the continuum sub-problem of a tri-media scene (solids removed, continuum declared)."""
    media = [m for m in md.declared_media if m not in ("cloth", "deformable")]
    if not any(m in ("fluid", "granular") for m in media):
        media.append("fluid")
    return dataclasses.replace(md, deformables=[], declared_media=tuple(media))


def uses_mpm_grid(md: Any) -> bool:
    """True when the scene is discretized on an MPM background grid."""
    return base_architecture(md) in (
        "implicit_mpm",
        "coupled_proxy_mujoco_mpm",
        "coupled_proxy_vbd_mpm",
        "willsim_coupled_trimedia",
    )


#: Commit-B rollout switch: free rigid roots and kinematic (prescribed-motion) obstacles join the OGC
#: rigid-block route. When ``False`` such scenes keep their previous backend.
FREE_BODY_COUPLING = True

_OGC_DEFORMABLE_GEOMETRIES = ("box", "sphere", "sheet")
_OGC_STATIC_KINDS = ("plane", "box", "sphere", "capsule")
_OGC_DYNAMIC_KINDS = ("box", "sphere", "capsule")
_OGC_JOINT_DOFS = {"spring_1d": 1, "prismatic": 1, "revolute": 1, "fixed": 0}
_FREE_ROOT_DOFS = 6


def _cloth_size(df: Any) -> Tuple[int, int]:
    """(vertices, triangles) of a cloth deformable from its mesh, else its authored grid (0, 0 when unknown)."""
    if df.tris is not None and len(df.tris) > 0:
        n_v = int(df.particle_range[1]) - int(df.particle_range[0])
        if n_v <= 0:
            n_v = 1 + max(max(int(v) for v in tri) for tri in df.tris)
        return n_v, int(len(df.tris))
    gr = (df.params or {}).get("grid_res")
    if gr is None:
        return 0, 0
    nx, ny = (int(gr), int(gr)) if isinstance(gr, (int, float)) else (int(gr[0]), int(gr[1]))
    return (nx + 1) * (ny + 1), 2 * nx * ny


def self_contact_candidates(md: Any) -> int:
    """All-pairs cloth self-contact broadphase candidates per assembly (V T + E^2 / 2), 0 without self contact."""
    cloth = [df for df in md.deformables if df.is_cloth_family]
    if not cloth or not (any(bool(df.self_collision) for df in cloth) or len(cloth) > 1):
        return 0
    n_v = n_t = 0
    for df in cloth:
        v, t = _cloth_size(df)
        n_v += v
        n_t += t
    n_e = 3 * n_t // 2
    return int(n_v * n_t + n_e * n_e // 2)


def is_moving_obstacle(md: Any, p: Any) -> bool:
    """Prescribed-motion (kinematic) rigid primitive: an OGC obstacle that follows the state every step."""
    return bool(p.is_kinematic) or (int(p.body_index) >= 0 and int(p.body_index) in set(md.kinematic_bodies))


def rigid_block_layout(md: Any) -> Optional[List[Dict[str, Any]]]:
    """World-rooted joint forest of the simulated (dynamic, non-kinematic) rigid primitives.

    Returns one record per simulated primitive (``prim``, ``parent_prim`` (``-1`` world), ``joint``
    (``"free"`` or the joint kind), ``joint_meta``, ``dofs``) or ``None`` when the bodies do not form a forest
    of supported, limit-free, loop-free joints.
    """
    sim = [i for i, p in enumerate(md.primitives) if not p.is_static and not is_moving_obstacle(md, p)]
    sim_set = set(sim)
    parent_of: Dict[int, Tuple[int, Any]] = {}
    for j in md.joints:
        if j.kind not in _OGC_JOINT_DOFS or j.limits is not None or bool(j.is_loop_closure):
            return None
        c = int(j.child_primitive)
        p = int(j.parent_primitive)
        if c not in sim_set or c in parent_of or (p != -1 and p not in sim_set) or p == c:
            return None
        parent_of[c] = (p, j)
    out = []
    for i in sim:
        if i in parent_of:
            p, j = parent_of[i]
            out.append({"prim": i, "parent_prim": p, "joint": j.kind, "joint_meta": j, "dofs": _OGC_JOINT_DOFS[j.kind]})
        else:
            out.append({"prim": i, "parent_prim": -1, "joint": "free", "joint_meta": None, "dofs": _FREE_ROOT_DOFS})
    # Forest check: every chain reaches the world without revisiting a body
    for rec in out:
        seen = set()
        cur = rec["prim"]
        while cur != -1:
            if cur in seen:
                return None
            seen.add(cur)
            cur = parent_of[cur][0] if cur in parent_of else -1
    return out


def ogc_capability(md: Any, *, allow_free_bodies: Optional[bool] = None) -> Tuple[bool, int]:
    """Whether ``SolverElasticOGC`` (+ its monolithic rigid block) owns the scene, and the rigid DOFs ``n_q``.

    Requirements: one world, no continua, box / sphere / sheet deformables without rigid attachments or an
    initial wrap; prescribed-motion (kinematic) obstacles only with sheets (volumetric solids cannot be
    driven inversion-free by an obstacle whose motion cannot be refused); static obstacles are planes of
    any normal, boxes, spheres or capsules; simulated rigid
    bodies are boxes / spheres / capsules forming one world-rooted joint-forest component without limits or
    loop closures (free roots and moving obstacles only with ``FREE_BODY_COUPLING``); no actuators drive the
    rigid block (joint drives are not modelled by the block); ``n_q`` fits the exact local Schur complement;
    the all-pairs cloth self-contact broadphase stays within ``OGC_SELF_CONTACT_ALL_PAIRS_MAX`` candidates.
    """
    allow_free = FREE_BODY_COUPLING if allow_free_bodies is None else bool(allow_free_bodies)
    if int(md.num_worlds) != 1 or md.fluids or not md.deformables:
        return False, 0
    for df in md.deformables:
        if df.geometry not in _OGC_DEFORMABLE_GEOMETRIES:
            return False, 0
        dp = df.params or {}
        if dp.get("has_initial_wrap") or dp.get("has_rigid_attachments"):
            return False, 0
    if self_contact_candidates(md) > LC.OGC_SELF_CONTACT_ALL_PAIRS_MAX:
        return False, 0
    volumetric = any(not df.is_cloth_family for df in md.deformables)
    for p in md.primitives:
        if is_moving_obstacle(md, p) and volumetric:
            # A prescribed-motion obstacle imposes displacement on a volumetric solid; every OGC update limit
            # (one-sided trust region, inversion guard) can refuse motion, so an imposed crush is realized only
            # through barrier penetration and the elements cannot follow it inversion-free.
            return False, 0
        if p.is_static and is_moving_obstacle(md, p):
            # Kinematically moved static geometry follows its body pose in the obstacle table
            if p.kind not in _OGC_DYNAMIC_KINDS or int(p.body_index) < 0:
                return False, 0
        elif p.is_static:
            if p.kind not in _OGC_STATIC_KINDS:
                return False, 0
        elif p.kind not in _OGC_DYNAMIC_KINDS:
            return False, 0
        elif is_moving_obstacle(md, p) and not allow_free:
            return False, 0
    layout = rigid_block_layout(md)
    if layout is None:
        return False, 0
    if any(r["joint"] == "free" for r in layout) and not allow_free:
        return False, 0
    roots = [r for r in layout if r["parent_prim"] == -1]
    if len(roots) > 1:
        return False, 0  # no rigid-rigid contact model across separate components
    n_q = int(sum(r["dofs"] for r in layout))
    if layout and int(md.num_actuators) > 0:
        return False, 0
    from ...solvers.coupled.interface_coupling import MAX_SCHUR_DOFS  # noqa: PLC0415

    if n_q > MAX_SCHUR_DOFS:
        return False, 0
    return True, n_q


def _default_backend_for_domains(domains: Set[str], tier: str) -> str:
    """Backend implied by the domain set alone (used when no metadata is available)."""
    has_mpm = "mpm" in domains
    has_solid = bool(domains & {"elastic", "cloth"})
    has_rigid = "rigid" in domains
    if has_mpm:
        if not has_solid:
            return "coupled_rigid_mpm" if has_rigid else "implicit_mpm"
        return "coupled_trimedia" if has_rigid else "coupled_cloth_mpm"
    if has_solid:
        if has_rigid:
            return "coupled_rigid_elastic" if tier == "tier_c_local_schur" else "vbd"
        return "elastic_ogc"
    return "steel"


def legacy_architecture(md: Any, desc: Any, tier: str) -> str:
    """Architecture label selected for the scene (Phase-0 labels; OGC route from :func:`ogc_capability`)."""
    del tier
    base = base_architecture(md)
    domains = set(desc.domains_present)
    if domains == {"rigid"} and base == "mujoco":
        return "willsim_steel"
    if domains == {"rigid", "mpm"} and base == "coupled_proxy_mujoco_mpm":
        return "willsim_coupled_rigid_mpm"
    if base == "willsim_coupled_trimedia":
        return base
    ok, n_q = ogc_capability(md)
    if ok:
        return "willsim_coupled_rigid_elastic" if n_q > 0 else "willsim_elastic_ogc"
    return base


def select_backend(desc: Any, tier: str, md: Any = None) -> str:
    """Engine backend for a scene (metadata-driven; falls back to the domain set without metadata)."""
    if md is None:
        return _default_backend_for_domains(set(desc.domains_present), tier)
    legacy = legacy_architecture(md, desc, tier)
    if legacy not in LEGACY_TO_BACKEND:
        raise ValueError(f"no engine backend owns architecture {legacy!r}")
    return LEGACY_TO_BACKEND[legacy]
