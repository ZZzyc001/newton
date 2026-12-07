# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Continuum geometry from neutral metadata (pure NumPy; no Warp, no identifiers).

Fluid cavities are open boxes, hollow cylinders and compound-wall vessels at any orientation, static or attached to a
body, whose closed faces hold a seeded continuum. Derived invariants:

- :func:`fluid_cavity_bounds`: world AABBs of the cavities enclosing a continuum (extent of the pressure Poisson
  domain, ``mpm_builder.fluid_reference_scales``);
- :func:`min_continuum_clearance_m`: smallest positive authored clearance between a dynamic body inside a continuum
  cavity and the particle-colliding geometry around it (cavity boundary, dividers, other bodies); the engine keeps the
  rigid narrow-phase gap at or below half of it;
- :func:`confined_piston`: a dynamic body on a one-DOF joint inside a continuum cavity that closes the bore on the
  grid (its lateral clearance is below one cell), so its rigid mode enters the pressure operator.

Geometry is evaluated at the authored pose (t0). A seeding box is enclosed by a cavity when every corner lies inside its
closed faces inflated by one grid cell (the grid cannot resolve a smaller overhang) and below its open rim.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import legacy_calibration as LC
from . import rigid_conditioning as RC

__all__ = [
    "CAVITY_BOX",
    "CAVITY_CYL",
    "confined_piston",
    "continuum_cavities",
    "fluid_cavity_bounds",
    "min_continuum_clearance_m",
]

CAVITY_BOX = "cavity_box"
CAVITY_CYL = "cavity_cyl"
_SIDES = (-1, 1)
_ONE_DOF_KINDS = ("prismatic", "spring_1d")


def _rot(q_wxyz: Any) -> np.ndarray:
    w, x, y, z = (float(c) for c in q_wxyz[:4])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < LC.QUAT_NORM_EPS:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _unit(v: Any) -> Optional[np.ndarray]:
    a = np.asarray([float(c) for c in v[:3]], dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / n if n > LC.AXIS_NORM_EPS else None


def _corners(lo: Any, hi: Any) -> np.ndarray:
    return np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i, j, k in itertools.product((0, 1), repeat=3)], dtype=np.float64)


def _face_bit(axis: int, side: int) -> int:
    return 1 << (2 * int(axis) + (1 if side > 0 else 0))


def _is_closed(c: Dict[str, Any], axis: int, side: int) -> bool:
    return bool(c["closed"] & _face_bit(axis, side))


def _frame(owner: Any, local_pos: Any) -> Tuple[np.ndarray, np.ndarray]:
    R = _rot(owner.quat_wxyz)
    return np.asarray(owner.pos[:3], dtype=np.float64) + R @ np.asarray(local_pos, dtype=np.float64), R


def _cavity(kind: str, index: int, owner: Any, local_pos: Any, h: Any, closed: int, dividers: List[Dict[str, Any]]) -> Dict[str, Any]:
    center, R = _frame(owner, local_pos)
    return {"kind": kind, "owner": int(index), "center": center, "R": R, "h": np.asarray(h, dtype=np.float64),
            "closed": int(closed), "dividers": dividers}


def _to_local(c: Dict[str, Any], x: Any) -> np.ndarray:
    return c["R"].T @ (np.asarray(x, dtype=np.float64) - c["center"])


def _contains(c: Dict[str, Any], x_l: np.ndarray, tol: float) -> bool:
    """Local point inside the cavity: closed faces inflated by ``tol``, open faces bound at the rim."""
    h = c["h"]
    if c["kind"] == CAVITY_CYL and math.hypot(x_l[0], x_l[1]) > h[0] + tol:
        return False
    for a in range(3):
        if c["kind"] == CAVITY_CYL and a < 2:
            continue
        for s in _SIDES:
            if s * x_l[a] > h[a] + (tol if _is_closed(c, a, s) else 0.0):
                return False
    return True


def _compound_cavity(index: int, p: Any, subs: List[Any]) -> Optional[Dict[str, Any]]:
    """Inner faces of a compound of unrotated box walls (thin axis = wall normal) in the compound frame."""
    boxes = []
    for s in subs:
        if not (isinstance(s, dict) and s.get("shape") == "box"):
            continue
        lq = s.get("local_quat_wxyz")
        if lq is not None and np.any(np.abs(_rot(lq) - np.eye(3)) > 0.0):
            continue
        c = np.asarray(s.get("local_pos", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
        he = np.asarray(s.get("half_extents_m", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
        boxes.append((c - he, c + he, int(np.argmin(he)), c, he))
    walls = {}
    for a in (0, 1):
        normal_a = [b for b in boxes if b[2] == a]
        if len(normal_a) < 2:
            return None
        lo_w = min(normal_a, key=lambda b: b[3][a])
        hi_w = max(normal_a, key=lambda b: b[3][a])
        if not lo_w[1][a] < hi_w[0][a]:
            return None
        walls[a] = (lo_w, hi_w)
    outer = [w for pair in walls.values() for w in pair]
    lo = np.array([walls[0][0][1][0], walls[1][0][1][1], min(w[0][2] for w in outer)])
    hi = np.array([walls[0][1][0][0], walls[1][1][0][1], max(w[1][2] for w in outer)])
    closed = ((1 << 6) - 1) & ~_face_bit(2, 1) & ~_face_bit(2, -1)
    dividers = []
    z_mid = 0.5 * (lo[2] + hi[2])
    for b in boxes:
        if any(b is w for w in outer):
            continue
        if b[2] == 2 and b[1][2] <= z_mid:
            closed |= _face_bit(2, -1)
            lo[2] = max(lo[2], b[1][2])
        elif b[2] in (0, 1) and lo[b[2]] < b[3][b[2]] < hi[b[2]]:
            center, R = _frame(p, b[3])
            dividers.append({"center": center, "R": R, "h": np.asarray(b[4], dtype=np.float64)})
    if np.any(hi <= lo):
        return None
    return _cavity(CAVITY_BOX, index, p, 0.5 * (hi + lo), 0.5 * (hi - lo), closed, dividers)


def _cavities(md: Any) -> List[Dict[str, Any]]:
    """Open boxes, hollow cylinders and compound-wall vessels of the scene (any orientation; static or body-attached)."""
    out: List[Dict[str, Any]] = []
    for i, p in enumerate(md.primitives):
        d = p.dims or {}
        if p.kind == "open_box":
            ins = d.get("inner_size_m")
            if not (isinstance(ins, (list, tuple)) and len(ins) >= 3):
                continue
            h = 0.5 * np.asarray([float(v) for v in ins[:3]])
            ctr_l = np.array([0.0, 0.0, h[2]]) if bool(d.get("origin_bottom", True)) else np.zeros(3)
            out.append(_cavity(CAVITY_BOX, i, p, ctr_l, h, ((1 << 6) - 1) & ~_face_bit(2, 1), []))
        elif p.kind == "hollow_cylinder":
            if d.get("inner_radius_m") is None or d.get("height_m") is None:
                continue
            r_in, hh = float(d["inner_radius_m"]), 0.5 * float(d["height_m"])
            ctr_l = np.array([0.0, 0.0, hh]) if bool(d.get("origin_bottom", False)) else np.zeros(3)
            out.append(_cavity(CAVITY_CYL, i, p, ctr_l, (r_in, r_in, hh), _face_bit(2, -1), []))
        elif p.kind == "compound" and isinstance(d.get("sub_shapes"), list):
            cav = _compound_cavity(i, p, d["sub_shapes"])
            if cav is not None:
                out.append(cav)
    return out


def continuum_cavities(md: Any, voxel_size_m: Optional[float] = None) -> List[Dict[str, Any]]:
    """Cavities enclosing every seeding box of at least one continuum (closed faces inflated by one cell ``dx``)."""
    reach = float(voxel_size_m) if voxel_size_m else 0.0
    out = []
    for cav in _cavities(md):
        for fl in md.fluids:
            boxes = fl.seeding_boxes()
            if boxes and all(_contains(cav, _to_local(cav, x), reach) for lo, hi in boxes for x in _corners(lo, hi)):
                out.append(cav)
                break
    return out


def fluid_cavity_bounds(md: Any, voxel_size_m: Optional[float] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """World AABBs ``(lo, hi)`` of the cavities enclosing a continuum (:func:`continuum_cavities`)."""
    out = []
    for cav in continuum_cavities(md, voxel_size_m):
        pts = np.array([cav["center"] + cav["R"] @ (np.asarray(s) * cav["h"]) for s in itertools.product(_SIDES, repeat=3)])
        out.append((pts.min(axis=0), pts.max(axis=0)))
    return out


# ---------------------------------------------------------------------------
# Clearances (support functions along rays from a body centre)
# ---------------------------------------------------------------------------


def _solid(p: Any) -> Optional[Dict[str, Any]]:
    """Oriented frame and half extents of a convex primitive (box, sphere, capsule, cylinder; local axis z)."""
    d = p.dims or {}
    if p.kind == "box":
        he = 0.5 * np.asarray(p.char_extents(), dtype=np.float64)
    elif p.kind in ("sphere", "capsule", "cylinder"):
        r = float(d.get("radius_m", LC.DEFAULT_PRIMITIVE_RADIUS_M))
        hl = r if p.kind == "sphere" else float(d.get("half_length_m", 0.5 * float(d.get("height_m", LC.DEFAULT_PRIMITIVE_HEIGHT_M))))
        he = np.array([r, r, hl])
    else:
        return None
    return {"kind": p.kind, "center": np.asarray(p.pos[:3], dtype=np.float64), "R": _rot(p.quat_wxyz), "h": he}


def _support(s: Dict[str, Any], d: np.ndarray) -> float:
    """Support distance of a solid from its centre along the world unit direction ``d``."""
    dl = s["R"].T @ d
    h = s["h"]
    if s["kind"] == "sphere":
        return float(h[0])
    if s["kind"] == "capsule":
        return float(h[0] + h[2] * abs(dl[2]))
    if s["kind"] == "cylinder":
        return float(h[0] * math.sqrt(max(0.0, 1.0 - dl[2] * dl[2])) + h[2] * abs(dl[2]))
    return float(np.dot(np.abs(dl), h))


def _boundary_distance(c: Dict[str, Any], x0: np.ndarray, d: np.ndarray) -> float:
    """Distance from a point inside a cavity to its closed boundary along ``d`` (``inf`` through an open face)."""
    o = _to_local(c, x0)
    dl = c["R"].T @ d
    h = c["h"]
    best, face = math.inf, None
    if c["kind"] == CAVITY_CYL:
        a2 = dl[0] * dl[0] + dl[1] * dl[1]
        if a2 > 0.0:
            b = o[0] * dl[0] + o[1] * dl[1]
            disc = b * b - a2 * (o[0] * o[0] + o[1] * o[1] - h[0] * h[0])
            best = (-b + math.sqrt(max(disc, 0.0))) / a2
        axes = (2,)
    else:
        axes = (0, 1, 2)
    for a in axes:
        if dl[a] != 0.0:
            t = (math.copysign(h[a], dl[a]) - o[a]) / dl[a]
            if t < best:
                best, face = t, (a, 1 if dl[a] > 0.0 else -1)
    if face is not None and not _is_closed(c, face[0], face[1]):
        return math.inf
    return best


def _ray_box_entry(s: Dict[str, Any], x0: np.ndarray, d: np.ndarray) -> float:
    """Entry distance of the ray ``x0 + t d`` (``t > 0``) into an oriented box, ``inf`` when missed."""
    o = s["R"].T @ (x0 - s["center"])
    dl = s["R"].T @ d
    t0, t1 = -math.inf, math.inf
    for a in range(3):
        if dl[a] == 0.0:
            if abs(o[a]) > s["h"][a]:
                return math.inf
            continue
        ta, tb = (-s["h"][a] - o[a]) / dl[a], (s["h"][a] - o[a]) / dl[a]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    return t0 if (t0 <= t1 and t0 > 0.0) else math.inf


def _inside(md: Any, cav: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    """Convex primitives (other than the cavity's owner) whose centre lies inside the cavity."""
    out = []
    for i, p in enumerate(md.primitives):
        if i == cav["owner"]:
            continue
        s = _solid(p)
        if s is not None and _contains(cav, _to_local(cav, s["center"]), 0.0):
            out.append((i, s))
    return out


def _clearances(cav: Dict[str, Any], s: Dict[str, Any], obstacles: List[Dict[str, Any]], dirs: List[np.ndarray]) -> List[float]:
    """Gap between a solid and the cavity boundary / obstacles along each direction (negative when overlapping)."""
    out = []
    for d in dirs:
        reach = min([_boundary_distance(cav, s["center"], d)] + [_ray_box_entry(w, s["center"], d) for w in obstacles])
        if math.isfinite(reach):
            out.append(reach - _support(s, d))
    return out


def _resolution(md: Any) -> float:
    """float32 position resolution of the authored scene: smaller clearances are touching contacts."""
    return RC.FLOAT32_EPS * RC.scene_extent(md)


def min_continuum_clearance_m(md: Any, voxel_size_m: Optional[float] = None) -> Optional[float]:
    """Smallest positive authored clearance [m] between a dynamic body inside a continuum cavity and its surroundings.

    For every dynamic convex body whose centre lies in a cavity enclosing a continuum, the clearance along each of its
    principal axes and the cavity axes (both senses) is the distance to the nearest closed cavity face, compound
    divider or other primitive inside the cavity (oriented bounding box), minus the body's support distance. Pairs
    without a dynamic body exchange no contact impulse and are skipped; touching pairs (clearance below the float32
    position resolution of the scene) and open directions are ignored. ``None`` when no positive clearance exists.
    """
    eps = _resolution(md)
    best: Optional[float] = None
    for cav in continuum_cavities(md, voxel_size_m):
        inside = _inside(md, cav)
        for i, s in inside:
            p = md.primitives[i]
            if p.is_static or p.is_kinematic:
                continue
            obstacles = list(cav["dividers"]) + [o for j, o in inside if j != i]
            dirs = [sgn * axes[:, k] for axes in (s["R"], cav["R"]) for k in range(3) for sgn in _SIDES]
            for g in _clearances(cav, s, obstacles, dirs):
                if g > eps and (best is None or g < best):
                    best = float(g)
    return best


def confined_piston(md: Any, voxel_size_m: float) -> bool:
    """A dynamic body on a one-DOF joint inside a continuum cavity whose lateral clearance is below one cell ``dx``.

    Lateral directions are the body axes other than the one most aligned with the joint axis; a passage narrower than
    one cell is closed on the grid, so the body confines the column and its rigid mode joins the pressure operator.
    """
    dx = float(voxel_size_m)
    cavities = continuum_cavities(md, dx)
    if not cavities or dx <= 0.0:
        return False
    for jnt in md.joints:
        if jnt.kind not in _ONE_DOF_KINDS or not (0 <= int(jnt.child_primitive) < len(md.primitives)):
            continue
        p = md.primitives[int(jnt.child_primitive)]
        u = _unit(jnt.axis)
        s = _solid(p)
        if p.is_static or p.is_kinematic or u is None or s is None:
            continue
        k = int(np.argmax([abs(float(u @ s["R"][:, a])) for a in range(3)]))
        lateral = [sgn * s["R"][:, a] for a in range(3) if a != k for sgn in _SIDES]
        for cav in cavities:
            if not _contains(cav, _to_local(cav, s["center"]), 0.0):
                continue
            obstacles = list(cav["dividers"]) + [o for j, o in _inside(md, cav) if j != int(jnt.child_primitive)]
            gaps = _clearances(cav, s, obstacles, lateral)
            if gaps and min(gaps) < dx:
                return True
    return False
