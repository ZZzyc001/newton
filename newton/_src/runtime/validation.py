# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compile-time scene validation and structured error attribution (pure Python; no Warp).

:func:`validate_metadata` inspects the neutral :class:`ModelMetadata` before any solver is built and reports, per issue,
the entity, the field, the reason and the direction of the fix. ``error`` issues stop the engine
(:class:`SceneValidationError`); nothing is repaired silently. Checks:

- missing or invalid fields: non-finite / non-positive material constants, Poisson ratios outside ``(-1, 1/2)``, inverted
  seeding boxes, dynamic bodies without a mass or a density, friction / restitution outside their physical ranges;
- unit conflicts: a liquid, granular or solid material lighter than air (``rho < 1.204 kg/m^3``, dry air at 20 C and
  1 atm) is a density given in g/cm^3 or g/L instead of kg/m^3 (water entered as 1.0);
- severe initial penetration: two solid primitives (or a solid and a ground plane) overlapping by more than half the
  smaller one's half-extent along the separating direction, a configuration no contact solve resolves within one
  step without ejecting a body (touching or resting contacts pass).

:data:`ERROR_SOURCES` is the attribution vocabulary of the diagnostics report (``error_source``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, List, Optional

__all__ = [
    "AIR_DENSITY_KG_M3",
    "ERROR_SOURCES",
    "SceneValidationError",
    "UnsupportedChannelError",
    "ValidationIssue",
    "classify_error",
    "validate_metadata",
]

#: Density of dry air at 20 C and 1 atm [kg/m^3]: every liquid, granular or solid material is denser.
AIR_DENSITY_KG_M3 = 1.204

#: Attribution of a run's failure (diagnostics report field ``error_source``).
ERROR_SOURCES = ("none", "scene_or_param_error", "solver_internal_error", "unsupported_channel")

_SOLID_KINDS = ("box", "sphere", "capsule", "cylinder")


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "error" | "warning"
    entity: str
    field: str
    reason: str
    fix: str

    def to_dict(self) -> dict:
        return asdict(self)


class SceneValidationError(ValueError):
    """The scene cannot be compiled: one or more ``error`` issues (attributed to the scene / its parameters)."""

    error_source = "scene_or_param_error"

    def __init__(self, issues: List[ValidationIssue]):
        self.issues = list(issues)
        lines = [f"{i.entity}.{i.field}: {i.reason} (fix: {i.fix})" for i in self.issues if i.severity == "error"]
        super().__init__("scene validation failed: " + "; ".join(lines))

    def to_dict(self) -> dict:
        return {"error_source": self.error_source, "issues": [i.to_dict() for i in self.issues]}


class UnsupportedChannelError(ValueError):
    """The scene needs a physics channel or coupler the engine does not implement."""

    error_source = "unsupported_channel"


def classify_error(exc: Optional[BaseException], *, crashed: bool = False, nonfinite: bool = False) -> str:
    """Attribution of a failure: an exception's declared source, else ``solver_internal_error`` for crashes and
    non-finite states of a validated scene, else ``none``."""
    if exc is not None:
        src = getattr(exc, "error_source", None)
        if src in ERROR_SOURCES:
            return str(src)
        return "solver_internal_error"
    if crashed or nonfinite:
        return "solver_internal_error"
    return "none"


def _finite_pos(x: Any) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0.0


def _half_extents(p: Any) -> Optional[List[float]]:
    try:
        ext = p.char_extents()
    except Exception:
        return None
    return [0.5 * float(e) for e in ext]


def _identity_rotation(p: Any) -> bool:
    q = [float(v) for v in getattr(p, "quat_wxyz", (1.0, 0.0, 0.0, 0.0))]
    return abs(abs(q[0]) - 1.0) <= 1.0e-9 and max(abs(q[1]), abs(q[2]), abs(q[3])) <= 1.0e-9


def _local_direction(p: Any, n: List[float]) -> List[float]:
    """World direction ``n`` in the primitive's local frame (``R^T n``, authored quaternion normalized)."""
    w, x, y, z = (float(v) for v in getattr(p, "quat_wxyz", (1.0, 0.0, 0.0, 0.0)))
    s = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / s, x / s, y / s, z / s
    r = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return [sum(r[i][k] * n[i] for i in range(3)) for k in range(3)]


def _overlap_depth(a: Any, b: Any) -> Optional[float]:
    """Penetration depth of two solid primitives (spheres exactly; axis-aligned boxes and capsules / cylinders through
    their axis-aligned bounding boxes when unrotated). ``None`` when the pair is not checked."""
    ha, hb = _half_extents(a), _half_extents(b)
    if ha is None or hb is None:
        return None
    pa = [float(v) for v in a.pos[:3]]
    pb = [float(v) for v in b.pos[:3]]
    if a.kind == "sphere" and b.kind == "sphere":
        d = math.dist(pa, pb)
        return ha[0] + hb[0] - d
    if not (_identity_rotation(a) and _identity_rotation(b)):
        return None
    return min(ha[k] + hb[k] - abs(pa[k] - pb[k]) for k in range(3))


def validate_metadata(md: Any) -> List[ValidationIssue]:
    """All validation issues of a scene (empty when it compiles cleanly)."""
    out: List[ValidationIssue] = []

    def err(entity, field, reason, fix, severity="error"):
        out.append(ValidationIssue(severity, entity, field, reason, fix))

    g = [float(v) for v in getattr(md, "gravity", (0.0, 0.0, 0.0))]
    if not all(math.isfinite(v) for v in g):
        err("scene", "gravity", "non-finite gravity vector", "give gravity in m/s^2, e.g. (0, 0, -9.81)")
    built = int(getattr(md, "particles_per_world", 0) or 0) > 0

    for i, fl in enumerate(getattr(md, "fluids", []) or []):
        ent = f"fluid[{i}]"
        if not _finite_pos(fl.particle_spacing_m):
            err(ent, "particle_spacing_m", "missing or non-positive particle spacing", "set the seeding spacing in m")
        if not _finite_pos(fl.density_kg_m3):
            err(ent, "density_kg_m3", "missing or non-positive density", "set the rest density in kg/m^3")
        elif float(fl.density_kg_m3) < AIR_DENSITY_KG_M3:
            err(ent, "density_kg_m3", f"{float(fl.density_kg_m3):g} kg/m^3 is lighter than air: unit conflict",
                "give the density in kg/m^3 (water: 1000, not 1.0)")
        if not (math.isfinite(float(fl.viscosity_pa_s)) and float(fl.viscosity_pa_s) >= 0.0):
            err(ent, "viscosity_pa_s", "negative or non-finite dynamic viscosity", "set mu >= 0 in Pa s")
        if fl.kind == "granular" and not (0.0 <= float(fl.friction_angle_deg) < 90.0):
            err(ent, "friction_angle_deg", "friction angle outside [0, 90) degrees", "give the angle of repose in degrees")
        lo, hi = list(fl.init_box_min), list(fl.init_box_max)
        if len(lo) >= 3 and len(hi) >= 3 and any(float(hi[k]) < float(lo[k]) for k in range(3)):
            err(ent, "init_box", "seeding box max below min", "swap or correct the box corners")
        if built:
            s, e = int(fl.particle_range[0]), int(fl.particle_range[1])
            if e <= s:
                err(ent, "particle_range", "no particle was seeded", "enlarge the seeding box or reduce the spacing")

    for i, df in enumerate(getattr(md, "deformables", []) or []):
        ent = f"deformable[{i}]"
        if not _finite_pos(df.youngs_modulus_pa):
            err(ent, "youngs_modulus_pa", "missing or non-positive Young's modulus", "set E in Pa")
        nu = float(df.poissons_ratio)
        if not (math.isfinite(nu) and -1.0 < nu < 0.5):
            err(ent, "poissons_ratio", f"Poisson ratio {nu:g} outside (-1, 0.5)", "use a value in (-1, 0.5), e.g. 0.3")
        if not _finite_pos(df.density_kg_m3):
            err(ent, "density_kg_m3", "missing or non-positive density", "set the density in kg/m^3")
        elif float(df.density_kg_m3) < AIR_DENSITY_KG_M3:
            err(ent, "density_kg_m3", f"{float(df.density_kg_m3):g} kg/m^3 is lighter than air: unit conflict",
                "give the density in kg/m^3")
        if float(df.thickness_m) < 0.0 or not math.isfinite(float(df.thickness_m)):
            err(ent, "thickness_m", "negative or non-finite thickness", "set the material thickness in m")

    prims = list(getattr(md, "primitives", []) or [])
    for i, p in enumerate(prims):
        ent = f"primitive[{i}]({p.kind})"
        if not p.is_static and not p.is_kinematic:
            m = getattr(p, "mass_kg", None)
            rho = getattr(p, "density_kg_m3", None)
            if m is None and rho is None:
                err(ent, "mass_kg", "dynamic body without mass or density", "give mass_kg or density_kg_m3")
            elif m is not None and not _finite_pos(m):
                err(ent, "mass_kg", "non-positive or non-finite mass of a dynamic body", "give the mass in kg")
            elif m is None and rho is not None and float(rho) < AIR_DENSITY_KG_M3:
                err(ent, "density_kg_m3", "body lighter than air: unit conflict", "give the density in kg/m^3")
        if not (math.isfinite(float(p.mu)) and float(p.mu) >= 0.0):
            err(ent, "mu", "negative or non-finite friction coefficient", "set mu >= 0")
        if not (0.0 <= float(p.restitution) <= 1.0):
            err(ent, "restitution", "restitution outside [0, 1]", "set e in [0, 1]")

    # Severe initial penetration between solid primitives (at least one dynamic) and of dynamic solids into planes
    solids = [(i, p) for i, p in enumerate(prims) if p.kind in _SOLID_KINDS]
    for a_i in range(len(solids)):
        i, a = solids[a_i]
        for j, b in solids[a_i + 1 :]:
            if a.is_static and b.is_static:
                continue
            depth = _overlap_depth(a, b)
            if depth is None:
                continue
            ha, hb = _half_extents(a), _half_extents(b)
            limit = 0.5 * min(min(ha), min(hb))
            if depth > limit:
                err(f"primitive[{i}]({a.kind})", "pos", f"overlaps primitive[{j}]({b.kind}) by {depth:.4g} m "
                    f"(> half the smaller half-extent {limit:.4g} m): severe initial penetration",
                    "separate the bodies so they at most touch")
    for i, p in solids:
        if p.is_static:
            continue
        h = _half_extents(p)
        if h is None:
            continue
        for j, pl in enumerate(prims):
            if pl.kind != "plane" or not pl.is_static:
                continue
            n = [float(v) for v in ((pl.dims or {}).get("normal", (0.0, 0.0, 1.0)))[:3]]
            nn = math.sqrt(sum(v * v for v in n)) or 1.0
            n = [v / nn for v in n]
            signed = sum((float(p.pos[k]) - float(pl.pos[k])) * n[k] for k in range(3))
            # Support of the body along -n: its local box hull (exact for boxes and for capsules / cylinders lying
            # along or across the normal), rotated by the authored orientation
            n_loc = _local_direction(p, n)
            support = sum(abs(n_loc[k]) * h[k] for k in range(3)) if p.kind != "sphere" else h[0]
            depth = support - signed
            if depth > 0.5 * min(h):
                err(f"primitive[{i}]({p.kind})", "pos", f"sinks {depth:.4g} m into the plane primitive[{j}]: severe "
                    "initial penetration", "raise the body above the plane")
    return out
