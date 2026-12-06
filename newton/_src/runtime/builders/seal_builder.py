# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""AnalyticSealBuilder: oriented analytic seal discovery from neutral metadata.

``discover_seal_primitives`` is pure Python / NumPy: it finds, at any orientation, the fluid cavities (``open_box``,
``hollow_cylinder``, compound-wall vessels), the thin walls inside them (static or prescribed-motion boxes) and
the pistons sliding in them (bodies on prismatic / 1-D spring joints), using only static / kinematic flags, joint
axes and authored geometry. A seal is needed when the thinnest such feature is unresolved by the grid,
``0 < min_feature <= r_s dx`` (``r_s = LC.SEAL_RESOLUTION_VOXELS``). ``instantiate_oriented_seal`` imports Newton
lazily. ``extract_static_vessels``, ``estimate_subvoxel_clearance_m`` and ``analytic_seal_kwargs`` are wrappers
kept for the axis-aligned interface.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import legacy_calibration as LC

__all__ = [
    "analytic_seal_kwargs",
    "discover_seal_primitives",
    "fluid_cavity_bounds",
    "needs_seal",
    "estimate_subvoxel_clearance_m",
    "extract_static_vessels",
    "instantiate_oriented_seal",
    "instantiate_seal",
    "legacy_seal_kwargs",
    "seal_margin_m",
    "seal_primitive_records",
]

CAVITY_BOX = "cavity_box"
CAVITY_CYL = "cavity_cyl"
SLAB = "slab"
PISTON = "piston"
_SIDES = (-1, 1)


def seal_margin_m() -> float:
    """Seal surfaces sit on the solid surface (``sdf = 0``) plus a guard of two float32 ulps at the domain bound."""
    return 2.0 * float(np.spacing(np.float32(LC.MPM_DOMAIN_MAX_COORD_M)))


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


def _quat_wxyz(q_wxyz: Any) -> Tuple[float, float, float, float]:
    w, x, y, z = (float(c) for c in q_wxyz[:4])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < LC.QUAT_NORM_EPS:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def _unit(v: Any) -> Optional[np.ndarray]:
    a = np.asarray(v[:3], dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / n if n > LC.AXIS_NORM_EPS else None


def _fluid_boxes(md: Any) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    boxes: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []
    for fl in md.fluids:
        boxes.extend(fl.seeding_boxes())
    return boxes


def _corners(lo: Any, hi: Any) -> np.ndarray:
    return np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i, j, k in itertools.product((0, 1), repeat=3)], dtype=np.float64)


def _prim(kind: str, owner: Any, local_pos: Any, h: Any, **kw: Any) -> Dict[str, Any]:
    """Primitive record of an unrotated frame offset by ``local_pos`` from its owner's authored pose.

    Holds the world frame at t0 (``center``, ``R``) and the exact frame relative to the owner (body frame).
    """
    o_pos = np.asarray(owner.pos[:3], dtype=np.float64)
    R_o = _rot(owner.quat_wxyz)
    local = np.asarray(local_pos, dtype=np.float64)
    center = o_pos + R_o @ local
    R = R_o
    body = int(owner.body_index) if (not owner.is_static or owner.is_kinematic) else -1
    rec = {
        "kind": kind,
        "body": body if body >= 0 else -1,
        "dynamic": bool(body >= 0 and not owner.is_static and not owner.is_kinematic),
        "center": np.asarray(center, dtype=np.float64),
        "R": np.asarray(R, dtype=np.float64),
        "local_pos": local,
        "local_R": np.eye(3),
        "h": np.asarray(h, dtype=np.float64),
        "closed": (1 << 6) - 1,
        "axis": 2,
        "fluid_side": 0,
        "shell": 0.0,
        "foot_lo": (0.0, 0.0),
        "foot_hi": (0.0, 0.0),
    }
    rec.update(kw)
    return rec


def _face_bit(axis: int, side: int) -> int:
    return 1 << (2 * int(axis) + (1 if side > 0 else 0))


def _is_closed(c: Dict[str, Any], axis: int, side: int) -> bool:
    return bool(c["closed"] & _face_bit(axis, side))


def _to_local(c: Dict[str, Any], x: Any) -> np.ndarray:
    return c["R"].T @ (np.asarray(x, dtype=np.float64) - c["center"])


def _cavity_contains(c: Dict[str, Any], x_l: np.ndarray, tol: float, *, rim: bool = False) -> bool:
    """Local point inside the cavity (closed faces inflated by ``tol``; open faces bound only with ``rim``)."""
    h = c["h"]
    if c["kind"] == CAVITY_CYL and math.hypot(x_l[0], x_l[1]) > h[0] + tol:
        return False
    for a in range(3):
        if c["kind"] == CAVITY_CYL and a < 2:
            continue
        for s in _SIDES:
            if _is_closed(c, a, s):
                if s * x_l[a] > h[a] + tol:
                    return False
            elif rim and s * x_l[a] > h[a]:
                return False
    return True


def _cavities(md: Any) -> List[Dict[str, Any]]:
    """Open boxes, hollow cylinders and compound-wall vessels (any orientation; static or body-attached)."""
    out: List[Dict[str, Any]] = []
    for p in md.primitives:
        d = p.dims or {}
        if p.kind == "open_box":
            ins = d.get("inner_size_m")
            if not (isinstance(ins, (list, tuple)) and len(ins) >= 3):
                continue
            h = 0.5 * np.asarray([float(v) for v in ins[:3]])
            ctr_l = np.array([0.0, 0.0, h[2]]) if bool(d.get("origin_bottom", True)) else np.zeros(3)
            out.append(
                _prim(CAVITY_BOX, p, ctr_l, h, closed=((1 << 6) - 1) & ~_face_bit(2, 1),
                      shell=float(d.get("wall_thickness_m", 0.0) or 0.0), dividers=[])
            )
        elif p.kind == "hollow_cylinder":
            if d.get("inner_radius_m") is None or d.get("height_m") is None:
                continue
            r_in, hh = float(d["inner_radius_m"]), 0.5 * float(d["height_m"])
            ctr_l = np.array([0.0, 0.0, hh]) if bool(d.get("origin_bottom", False)) else np.zeros(3)
            out.append(
                _prim(CAVITY_CYL, p, ctr_l, (r_in, r_in, hh), closed=_face_bit(2, -1),
                      shell=float(d.get("wall_thickness_m", 0.0) or 0.0), dividers=[])
            )
        elif p.kind == "compound" and isinstance(d.get("sub_shapes"), list):
            cav = _compound_cavity(p, d["sub_shapes"])
            if cav is not None:
                out.append(cav)
    return out


def _compound_cavity(p: Any, subs: List[Any]) -> Optional[Dict[str, Any]]:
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
    shells = [2.0 * w[4][w[2]] for w in outer]
    closed = ((1 << 6) - 1) & ~_face_bit(2, 1) & ~_face_bit(2, -1)
    dividers = []
    z_mid = 0.5 * (lo[2] + hi[2])
    for b in boxes:
        if any(b is w for w in outer):
            continue
        if b[2] == 2 and b[1][2] <= z_mid:
            closed |= _face_bit(2, -1)
            lo[2] = max(lo[2], b[1][2])
            shells.append(2.0 * b[4][2])
        elif b[2] in (0, 1) and lo[b[2]] < b[3][b[2]] < hi[b[2]]:
            dividers.append(b)
    if np.any(hi <= lo):
        return None
    h = 0.5 * (hi - lo)
    ctr = 0.5 * (hi + lo)
    cav = _prim(CAVITY_BOX, p, ctr, h, closed=closed, shell=float(min(shells)), dividers=[])
    for b in dividers:
        cav["dividers"].append(_prim(SLAB, p, b[3], b[4], axis=b[2], divider=True))
    return cav


def _encloses(c: Dict[str, Any], boxes: List[Any], tol: float) -> bool:
    """Every seeding-box corner inside the cavity: closed faces inflated by ``tol``, open faces at the rim."""
    return bool(boxes) and all(
        _cavity_contains(c, _to_local(c, x), tol, rim=True) for lo, hi in boxes for x in _corners(lo, hi)
    )


def _support_box(R: np.ndarray, h: np.ndarray, d: np.ndarray) -> float:
    return float(sum(h[k] * abs(float(d @ R[:, k])) for k in range(3)))


def _ray_exit(c: Dict[str, Any], x0: np.ndarray, d: np.ndarray) -> float:
    """Distance from a point inside a cavity to its lateral boundary along world direction ``d``."""
    o = _to_local(c, x0)
    dl = c["R"].T @ d
    h = c["h"]
    if c["kind"] == CAVITY_CYL:
        a2 = dl[0] * dl[0] + dl[1] * dl[1]
        if a2 <= 0.0:
            return math.inf
        b = o[0] * dl[0] + o[1] * dl[1]
        disc = b * b - a2 * (o[0] * o[0] + o[1] * o[1] - h[0] * h[0])
        return (-b + math.sqrt(max(disc, 0.0))) / a2
    t = math.inf
    for a in range(3):
        if dl[a] != 0.0:
            t = min(t, (math.copysign(h[a], dl[a]) - o[a]) / dl[a])
    return t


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


def _piston_extents(p: Any) -> Optional[np.ndarray]:
    d = p.dims or {}
    if p.kind == "box":
        return 0.5 * np.asarray(p.char_extents(), dtype=np.float64)
    if p.kind == "cylinder":
        r = float(d.get("radius_m", LC.DEFAULT_PRIMITIVE_RADIUS_M))
        hl = float(d.get("half_length_m", 0.5 * float(d.get("height_m", LC.DEFAULT_PRIMITIVE_HEIGHT_M))))
        return np.array([r, r, hl])
    return None


def _support_piston(p: Any, R: np.ndarray, he: np.ndarray, d: np.ndarray) -> float:
    if p.kind == "cylinder":
        ca = abs(float(d @ R[:, 2]))
        return he[0] * math.sqrt(max(0.0, 1.0 - ca * ca)) + he[2] * ca
    return _support_box(R, he, d)


def _find_piston(md: Any, jnt: Any, cavities: List[Dict[str, Any]], tol: float) -> Optional[Tuple[Dict[str, Any], float]]:
    """Piston primitive and lateral clearance of a body on a prismatic / 1-D spring joint, or ``None``.

    The joint axis must run along a cavity axis closely enough that the stroke ``S`` cannot jam the piston in its
    clearance ``g`` (``S sin(theta) <= g``); ``g`` is the smallest difference between the bore (cavity or chamber
    between dividers) and the piston support functions over the lateral directions.
    """
    if jnt.child_primitive < 0 or jnt.child_primitive >= len(md.primitives):
        return None
    p = md.primitives[jnt.child_primitive]
    u = _unit(jnt.axis)
    he = _piston_extents(p)
    if p.is_static or p.is_kinematic or he is None or u is None or int(p.body_index) < 0:
        return None
    x_p = np.asarray(p.pos[:3], dtype=np.float64)
    R_p = _rot(p.quat_wxyz)
    for cav in cavities:
        if cav["body"] >= 0 or not cav.get("encloses_fluid") or not _cavity_contains(cav, _to_local(cav, x_p), 0.0, rim=True):
            continue
        dots = [abs(float(u @ cav["R"][:, a])) for a in range(3)]
        a_c = int(np.argmax(dots))
        if cav["kind"] == CAVITY_CYL and a_c != 2:
            continue
        k = int(np.argmax([abs(float(u @ R_p[:, a])) for a in range(3)]))
        if p.kind == "cylinder" and k != 2:
            continue
        b, c = (k + 1) % 3, (k + 2) % 3
        walls = list(cav["dividers"]) + [s for s in cav["slabs"] if s["body"] < 0]
        foot = []
        gaps = []
        for lat in (b, c):
            ext = []
            for s in _SIDES:
                d = s * R_p[:, lat]
                reach = min([_ray_exit(cav, x_p, d)] + [_ray_box_entry(w, x_p, d) for w in walls])
                ext.append(s * reach)
                gaps.append(reach - _support_piston(p, R_p, he, d))
            foot.append(ext)
        g = min(gaps)
        if not g > 0.0:
            continue
        sin_t = math.sqrt(max(0.0, 1.0 - dots[a_c] * dots[a_c]))
        lim = jnt.limits
        stroke = float(lim[1]) - float(lim[0]) if (jnt.kind == "prismatic" and lim is not None) else 2.0 * float(cav["h"][a_c])
        if stroke * sin_t > g:
            continue
        e_k = R_p[:, k]
        proj = []
        for lo, hi in _fluid_boxes(md):
            ctr = 0.5 * (np.asarray(lo) + np.asarray(hi)) - x_p
            if foot[0][0] <= ctr @ R_p[:, b] <= foot[0][1] and foot[1][0] <= ctr @ R_p[:, c] <= foot[1][1]:
                proj.extend(float((x - x_p) @ e_k) for x in _corners(lo, hi))
        side = 0
        if proj and min(proj) >= 0.0:
            side = 1
        elif proj and max(proj) <= 0.0:
            side = -1
        rec = _prim(PISTON, p, np.zeros(3), he, axis=k, fluid_side=side,
                    foot_lo=(foot[0][0], foot[1][0]), foot_hi=(foot[0][1], foot[1][1]))
        return rec, float(g)
    return None


def discover_seal_primitives(md: Any, voxel_size_m: Optional[float] = None, r_s: Optional[float] = None) -> Dict[str, Any]:
    """Seal primitives (world frame at t0) and the sub-voxel features of a scene.

    Args:
        md: ``ModelMetadata``.
        voxel_size_m: Grid cell size ``dx`` [m]; fluid enclosure inflates closed cavity faces by ``r_s dx`` and
            walls inside a cavity are seal slabs when their thinnest extent is at most ``r_s dx`` (``None``: no
            inflation, every wall counts).
        r_s: Seal resolution in cells (default ``LC.SEAL_RESOLUTION_VOXELS``).

    Returns:
        ``prims`` (cavities enclosing fluid, their slabs and compound dividers, pistons), ``features``
        (``(thickness_or_gap_m, label)``), ``min_feature``, ``piston_clearance`` (smallest dynamic-piston gap),
        ``has_dynamic_piston``, ``narrowest_passage`` (smallest opening between a wall edge and a closed cavity
        face) and ``thin_static_slab``.
    """
    r_s = float(LC.SEAL_RESOLUTION_VOXELS if r_s is None else r_s)
    reach = r_s * float(voxel_size_m) if voxel_size_m is not None and voxel_size_m > 0.0 else 0.0
    out: Dict[str, Any] = {
        "prims": [], "features": [], "min_feature": None, "piston_clearance": None,
        "has_dynamic_piston": False, "narrowest_passage": None, "thin_static_slab": False,
    }
    if not md.fluids:
        return out
    cavities = _cavities(md)
    for cav in cavities:
        cav["encloses_fluid"] = any(_encloses(cav, fl.seeding_boxes(), reach) for fl in md.fluids)
        cav["slabs"] = []
    fluid_cavities = [c for c in cavities if c["encloses_fluid"]]
    features: List[Tuple[float, str]] = []

    # Thin walls (static or prescribed-motion boxes) inside fluid cavities; normal = thinnest axis
    for p in md.primitives:
        if p.kind != "box" or not (p.is_static or p.is_kinematic):
            continue
        he = 0.5 * np.asarray(p.char_extents(), dtype=np.float64)
        axis = int(np.argmin(he))
        thick = 2.0 * float(he[axis])
        if not (thick > 0.0 and (reach <= 0.0 or thick <= reach)):
            continue
        x = np.asarray(p.pos[:3], dtype=np.float64)
        host = next((c for c in fluid_cavities if _cavity_contains(c, _to_local(c, x), 0.0, rim=True)), None)
        if host is None:
            continue
        slab = _prim(SLAB, p, np.zeros(3), he, axis=axis)
        host["slabs"].append(slab)
        features.append((thick, "kinematic_slab" if p.is_kinematic else "static_slab"))
        out["thin_static_slab"] = out["thin_static_slab"] or slab["body"] < 0

    pistons = []
    for jnt in md.joints:
        if jnt.kind not in ("prismatic", "spring_1d"):
            continue
        found = _find_piston(md, jnt, fluid_cavities, reach)
        if found is not None:
            pistons.append(found[0])
            features.append((found[1], "piston_clearance"))
            pc = out["piston_clearance"]
            out["piston_clearance"] = found[1] if pc is None else min(pc, found[1])

    passages: List[float] = []
    for cav in fluid_cavities:
        if cav["shell"] > 0.0:
            features.append((float(cav["shell"]), "cavity_wall"))
        for s in cav["dividers"] + cav["slabs"]:
            o = _to_local(cav, s["center"])
            R_l = cav["R"].T @ s["R"]
            normal_axis = int(np.argmax(np.abs(R_l[:, s["axis"]])))
            for a in range(3):
                # Openings along the wall plane only (the normal direction is the wall's own chamber)
                if a == normal_axis or (cav["kind"] == CAVITY_CYL and a < 2):
                    continue
                ext = _support_box(R_l, s["h"], np.eye(3)[a])
                for side in _SIDES:
                    gap = float(cav["h"][a] - side * o[a] - ext)
                    if _is_closed(cav, a, side) and gap > 0.0:
                        passages.append(gap)
        out["prims"].append(cav)
        out["prims"].extend(cav["dividers"])
        out["prims"].extend(cav["slabs"])
    out["prims"].extend(pistons)
    out["has_dynamic_piston"] = any(pr["dynamic"] for pr in pistons)
    out["features"] = features
    pos_feats = [f for f, _ in features if f > 0.0]
    out["min_feature"] = min(pos_feats) if pos_feats else None
    out["narrowest_passage"] = min(passages) if passages else None
    return out


def fluid_cavity_bounds(md: Any, voxel_size_m: Optional[float] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """World AABBs ``(lo, hi)`` of the cavities enclosing a fluid entity."""
    reach = float(LC.SEAL_RESOLUTION_VOXELS) * float(voxel_size_m) if voxel_size_m else 0.0
    out = []
    for cav in _cavities(md):
        if any(_encloses(cav, fl.seeding_boxes(), reach) for fl in md.fluids):
            pts = np.array([cav["center"] + cav["R"] @ (np.asarray(s) * cav["h"]) for s in itertools.product(_SIDES, repeat=3)])
            out.append((pts.min(axis=0), pts.max(axis=0)))
    return out


def needs_seal(disc: Dict[str, Any], voxel_size_m: float, r_s: Optional[float] = None) -> bool:
    """Activation criterion ``0 < min_feature <= r_s dx``."""
    r_s = float(LC.SEAL_RESOLUTION_VOXELS if r_s is None else r_s)
    mf = disc.get("min_feature")
    return mf is not None and 0.0 < float(mf) <= r_s * float(voxel_size_m)


# ---------------------------------------------------------------------------
# Wrappers of the axis-aligned interface
# ---------------------------------------------------------------------------


def _axis_aligned(c: Dict[str, Any]) -> bool:
    return bool(np.all(c["R"] == np.eye(3)))


def extract_static_vessels(md: Any) -> List[Dict[str, Any]]:
    """Static axis-aligned box cavities as ``inner_min / inner_max / baffle / has_floor`` records."""
    vessels: List[Dict[str, Any]] = []
    for c in _cavities(md):
        if c["kind"] != CAVITY_BOX or c["body"] >= 0 or not _axis_aligned(c):
            continue
        baffle = next((s for s in c["dividers"]), None)
        vessels.append(
            {
                "inner_min": tuple(float(v) for v in c["center"] - c["h"]),
                "inner_max": tuple(float(v) for v in c["center"] + c["h"]),
                "baffle_min": tuple(float(v) for v in baffle["center"] - baffle["h"]) if baffle else None,
                "baffle_max": tuple(float(v) for v in baffle["center"] + baffle["h"]) if baffle else None,
                "has_floor": _is_closed(c, 2, -1),
                "wall_thickness_m": float(c["shell"]),
                "baffle_thickness_m": float(2.0 * baffle["h"][baffle["axis"]]) if baffle else 0.0,
            }
        )
    return vessels


def estimate_subvoxel_clearance_m(md: Any, voxel_size_m: Optional[float] = None) -> Optional[float]:
    """Thinnest seal feature [m] (cavity wall, thin wall, piston clearance) of the fluid cavities, or ``None``."""
    return discover_seal_primitives(md, voxel_size_m)["min_feature"]


def seal_primitive_records(disc: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int, List[int]]:
    """Keyword records of ``analytic_sdf_seal.SealPrimitive`` (body frames), the reaction slot count and slot bodies.

    Primitives on dynamic bodies get one reaction slot per body; static and prescribed-motion primitives get none.
    """
    kinds = {CAVITY_BOX: 0, CAVITY_CYL: 1, SLAB: 2, PISTON: 3}
    margin = seal_margin_m()
    slot_of: Dict[int, int] = {}
    recs = []
    for rec in disc["prims"]:
        attached = rec["body"] >= 0
        R = rec["local_R"] if attached else rec["R"]
        pos = rec["local_pos"] if attached else rec["center"]
        slot = slot_of.setdefault(int(rec["body"]), len(slot_of)) if rec["dynamic"] else -1
        w, x, y, z = _rotmat_to_quat_wxyz(R)
        recs.append(
            {
                "kind": kinds[rec["kind"]], "body": int(rec["body"]), "pos": tuple(float(v) for v in pos),
                "quat_xyzw": (x, y, z, w), "h": tuple(float(v) for v in rec["h"]), "closed": int(rec["closed"]),
                "foot_lo": tuple(float(v) for v in rec["foot_lo"]), "foot_hi": tuple(float(v) for v in rec["foot_hi"]),
                "axis": int(rec["axis"]), "fluid_side": int(rec["fluid_side"]), "margin": margin,
                "shell": float(rec["shell"]), "slot": slot,
            }
        )
    return recs, len(slot_of), [b for b, _ in sorted(slot_of.items(), key=lambda kv: kv[1])]


def _rotmat_to_quat_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Unit quaternion of a rotation matrix; the identity maps to exactly ``(1, 0, 0, 0)``."""
    m = np.asarray(R, dtype=np.float64)
    if np.all(m == np.eye(3)):
        return (1.0, 0.0, 0.0, 0.0)
    cands = [
        1.0 + m[0, 0] + m[1, 1] + m[2, 2],
        1.0 + m[0, 0] - m[1, 1] - m[2, 2],
        1.0 - m[0, 0] + m[1, 1] - m[2, 2],
        1.0 - m[0, 0] - m[1, 1] + m[2, 2],
    ]
    i = int(np.argmax(cands))
    s = 2.0 * math.sqrt(max(cands[i], 0.0))
    qi = 0.5 * 0.5 * s
    if i == 0:
        q = (qi, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif i == 1:
        q = ((m[2, 1] - m[1, 2]) / s, qi, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif i == 2:
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, qi, (m[1, 2] + m[2, 1]) / s)
    else:
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, qi)
    return _quat_wxyz(q)


def legacy_seal_kwargs(disc: Dict[str, Any], md: Any) -> Optional[Dict[str, Any]]:
    """``AnalyticVesselSealConfig`` keywords projecting the discovered primitives identically, or ``None``.

    Pure-Python mirror of ``analytic_sdf_seal.legacy_equivalent_config``: one static unrotated box cavity with closed
    lateral faces, at most one static unrotated slab with a lateral normal and at most one vertical piston whose
    frame is its unrotated body frame.
    """
    cav = [r for r in disc["prims"] if r["kind"] in (CAVITY_BOX, CAVITY_CYL)]
    slabs = [r for r in disc["prims"] if r["kind"] == SLAB]
    pistons = [r for r in disc["prims"] if r["kind"] == PISTON]
    if len(cav) != 1 or len(slabs) > 1 or len(pistons) > 1:
        return None
    c = cav[0]
    lateral = _face_bit(0, -1) | _face_bit(0, 1) | _face_bit(1, -1) | _face_bit(1, 1)
    if c["kind"] != CAVITY_BOX or c["body"] >= 0 or not _axis_aligned(c) or (c["closed"] & lateral) != lateral:
        return None
    kw: Dict[str, Any] = {
        "box_min": tuple(float(x) for x in c["center"] - c["h"]),
        "box_max": tuple(float(x) for x in c["center"] + c["h"]),
        "seal_bottom": _is_closed(c, 2, -1),
        "seal_top": _is_closed(c, 2, 1),
        "margin": seal_margin_m(),
        "piston_reaction_enabled": False,
    }
    if slabs:
        s = slabs[0]
        if s["body"] >= 0 or not _axis_aligned(s) or s["axis"] == 2:
            return None
        kw["baffle_min"] = tuple(float(x) for x in s["center"] - s["h"])
        kw["baffle_max"] = tuple(float(x) for x in s["center"] + s["h"])
    if pistons:
        pr = pistons[0]
        if pr["body"] < 0 or not _axis_aligned(pr) or pr["axis"] != 2 or np.any(pr["local_pos"] != 0.0):
            return None
        bq = _authored_body_q(md)[pr["body"]]
        kw.update(
            {
                "piston_body_idx": int(pr["body"]),
                "piston_xy_min": (float(bq[0] + pr["foot_lo"][0]), float(bq[1] + pr["foot_lo"][1])),
                "piston_xy_max": (float(bq[0] + pr["foot_hi"][0]), float(bq[1] + pr["foot_hi"][1])),
                "piston_local_z_bottom": -float(pr["h"][2]),
                "piston_local_z_top": float(pr["h"][2]),
                "piston_side": {1: "bottom", -1: "top", 0: "both"}[int(pr["fluid_side"])],
                "piston_reaction_enabled": True,
            }
        )
    return kw


def analytic_seal_kwargs(md: Any, voxel_size_m: float) -> Optional[Dict[str, Any]]:
    """``AnalyticVesselSealConfig`` keywords when a seal is needed and the axis-aligned kernel expresses it."""
    if voxel_size_m <= 0.0:
        return None
    disc = discover_seal_primitives(md, voxel_size_m)
    if not needs_seal(disc, voxel_size_m):
        return None
    return legacy_seal_kwargs(disc, md)


def _authored_body_q(md: Any) -> Optional[np.ndarray]:
    """Authored body transforms ``(p, q_xyzw)`` indexed by world-0 body index (from the primitives)."""
    n = max([int(p.body_index) for p in md.primitives] + [-1]) + 1
    if n <= 0:
        return None
    bq = np.zeros((n, 7))
    bq[:, 6] = 1.0
    for p in md.primitives:
        if int(p.body_index) >= 0:
            w, x, y, z = _quat_wxyz(p.quat_wxyz)
            bq[int(p.body_index)] = [float(p.pos[0]), float(p.pos[1]), float(p.pos[2]), x, y, z, w]
    return bq


def instantiate_seal(mpm_solver: Any, seal_kw: Dict[str, Any]) -> None:
    """Attach an ``AnalyticVesselSealConfig`` built from ``seal_kw`` to an implicit MPM solver."""
    from newton._src.solvers.implicit_mpm.analytic_sdf_seal import (  # noqa: PLC0415
        AnalyticVesselSealConfig,
    )

    mpm_solver.set_analytic_seal(AnalyticVesselSealConfig(**seal_kw))


def instantiate_oriented_seal(mpm_solver: Any, disc: Dict[str, Any], md: Any) -> Any:
    """Attach the discovered primitives (axis-aligned kernel when it expresses them identically)."""
    from newton._src.solvers.implicit_mpm.analytic_sdf_seal import (  # noqa: PLC0415
        AnalyticVesselSealConfig,
        OrientedSealConfig,
        SealPrimitive,
    )

    recs, n_slots, slot_body = seal_primitive_records(disc)
    prims = [SealPrimitive(**r) for r in recs]
    legacy_kw = legacy_seal_kwargs(disc, md)
    cfg = OrientedSealConfig(
        prims=prims, n_slots=n_slots, slot_body=tuple(slot_body),
        legacy=AnalyticVesselSealConfig(**legacy_kw) if legacy_kw is not None else None,
    )
    mpm_solver.set_analytic_seal(cfg)
    return cfg
