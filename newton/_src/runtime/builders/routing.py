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
import math
from typing import Any, Optional, Set, Tuple

from . import legacy_calibration as LC

__all__ = [
    "BACKENDS",
    "BACKEND_TO_LEGACY",
    "LEGACY_TO_BACKEND",
    "base_architecture",
    "continuum_projection",
    "detect_tier_c_spring_support",
    "effective_media",
    "is_pure_elastic_ogc_scene",
    "is_trimedia",
    "legacy_architecture",
    "select_backend",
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
        ValueError: The media mix has no coupler (volumetric solid + continuum, or tri-media
            combinations outside the rigid + cloth + fluid class).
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
            raise ValueError("rigid + deformable + continuum mix has no engine coupler")
        if has_def:
            raise ValueError("volumetric solid + continuum mix has no engine coupler")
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


def _axis_vertical_fraction(axis: Any) -> Optional[float]:
    ax = [float(v) for v in axis[:3]]
    norm = math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
    if norm <= LC.AXIS_NORM_EPS:
        return None
    return abs(ax[2]) / norm


def detect_tier_c_spring_support(md: Any) -> Optional[Tuple[int, Any, Any]]:
    """Detect one spring-supported rigid box carrying one unpinned volumetric solid resting on its top face.

    Returns:
        ``(primitive_index, joint_meta, deformable_meta)`` or ``None``.
    """
    if int(md.num_worlds) != 1:
        return None
    if md.fluids or int(md.num_actuators) > 0:
        return None
    if len(md.deformables) != 1 or len(md.joints) != 1:
        return None
    dyn = [i for i, p in enumerate(md.primitives) if not p.is_static]
    if len(dyn) != 1 or len(md.primitives) != 1:
        return None
    p_i = dyn[0]
    rb = md.primitives[p_i]
    jnt = md.joints[0]
    df = md.deformables[0]
    if rb.kind != "box":
        return None
    if jnt.kind != "spring_1d" or jnt.parent_primitive != -1 or jnt.child_primitive != p_i:
        return None
    if jnt.limits is not None or float(jnt.stiffness) <= 0.0:
        return None
    vfrac = _axis_vertical_fraction(jnt.axis)
    if vfrac is None or vfrac < LC.VERTICAL_AXIS_MIN_FRACTION:
        return None
    if df.geometry not in ("box", "sphere"):
        return None
    dp = df.params or {}
    if dp.get("has_rigid_attachments") or dp.get("has_pinned_vertices"):
        return None
    _ex, _ey, ez_rb = rb.char_extents()
    rb_top_z = float(rb.pos[2]) + 0.5 * ez_rb
    if df.geometry == "box":
        sz = dp.get("size_m", [LC.DEFAULT_DEFORMABLE_BOX_SIZE_M] * 3)
        df_hz = 0.5 * (float(sz) if isinstance(sz, (int, float)) else float(sz[2]))
    else:
        df_hz = float(dp.get("radius_m", LC.DEFAULT_DEFORMABLE_RADIUS_M))
    df_bot_z = float(df.pos[2]) - df_hz
    if df_bot_z < rb_top_z - LC.TIER_C_REST_CONTACT_TOL_M:
        return None
    return p_i, jnt, df


def is_pure_elastic_ogc_scene(md: Any) -> bool:
    """Single-world volumetric/cloth scene whose only obstacles are static horizontal planes or boxes."""
    if int(md.num_worlds) != 1:
        return False
    if not md.deformables or md.fluids or md.joints:
        return False
    if _has_dynamic_rigid(md):
        return False
    for df in md.deformables:
        if df.geometry not in ("box", "sphere", "sheet"):
            return False
        dp = df.params or {}
        if dp.get("has_initial_wrap") or dp.get("has_rigid_attachments"):
            return False
    has_vol_fem = any(df.geometry in ("box", "sphere") for df in md.deformables)
    if has_vol_fem and md.primitives:
        return False
    for p in md.primitives:
        if p.kind == "plane":
            nrm = (p.dims or {}).get("normal", [0.0, 0.0, 1.0])
            nn = math.sqrt(sum(float(v) * float(v) for v in nrm[:3])) or 1.0
            if float(nrm[2]) / nn < LC.OGC_HORIZONTAL_PLANE_MIN_NZ:
                return False
        elif p.kind != "box":
            return False
    return True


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
    """Phase-0 architecture label selected for the scene."""
    base = base_architecture(md)
    domains = set(desc.domains_present)
    if domains == {"rigid"} and base == "mujoco":
        return "willsim_steel"
    if domains == {"rigid", "mpm"} and base == "coupled_proxy_mujoco_mpm":
        return "willsim_coupled_rigid_mpm"
    if base == "willsim_coupled_trimedia":
        return base
    if tier == "tier_c_local_schur" and detect_tier_c_spring_support(md) is not None:
        return "willsim_coupled_rigid_elastic"
    if is_pure_elastic_ogc_scene(md):
        return "willsim_elastic_ogc"
    return base


def select_backend(desc: Any, tier: str, md: Any = None) -> str:
    """Engine backend for a scene (metadata-driven; falls back to the domain set without metadata)."""
    if md is None:
        return _default_backend_for_domains(set(desc.domains_present), tier)
    legacy = legacy_architecture(md, desc, tier)
    if legacy not in LEGACY_TO_BACKEND:
        raise ValueError(f"no engine backend owns architecture {legacy!r}")
    return LEGACY_TO_BACKEND[legacy]
