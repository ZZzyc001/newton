# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""AnalyticSealBuilder: analytic sub-voxel seal discovery from neutral metadata.

Two finders, both pure Python (``instantiate_seal`` / ``instantiate_oriented_seal`` import Newton lazily), using
only static / kinematic flags, joint axes and authored geometry (zero identifiers):

- the axis-aligned finder of the Phase-0 front-end (``extract_static_vessels``, ``estimate_subvoxel_clearance_m``,
  ``analytic_seal_kwargs``), reproduced exactly: axis-aligned rectangular vessels, one vertical piston and one
  static interior baffle, projected by the axis-aligned ``AnalyticVesselSealConfig`` kernel;
- the general discovery (``discover_seal_primitives``, Stage 3.3): fluid cavities (``open_box``,
  ``hollow_cylinder``, compound-wall vessels) at any orientation, static or prescribed-motion thin walls inside
  them and pistons on prismatic / 1-D spring joints along any axis, projected by the oriented kernel
  (``OrientedSealConfig``, full force + torque reaction on dynamic bodies).

Dispatch (Stage 3.3-lite, ``oriented_seal_discovery``): the general discovery is used only when the scene holds
seal geometry the axis-aligned finder cannot express (``novel_seal_primitives``: a rotated, cylindrical or
body-attached cavity, a rotated, horizontal or prescribed-motion thin wall, a piston that is not an unrotated
vertical box) and its thinnest feature needs a seal under the legacy criterion
``SEAL_MIN_POSITIVE_GAP_M < feature < SEAL_SUBVOXEL_FRACTION * dx``; those scenes also take the Stage 3.3 derived MPM
recipe (``mpm_builder.oriented_seal_mpm_recipe``). Every other scene keeps the axis-aligned finder and the legacy
recipes, so its solver configuration is exactly the Phase-1 one.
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
    "estimate_subvoxel_clearance_m",
    "extract_static_vessels",
    "fluid_cavity_bounds",
    "instantiate_oriented_seal",
    "instantiate_seal",
    "legacy_seal_kwargs",
    "needs_seal",
    "novel_seal_primitives",
    "oriented_seal_discovery",
    "seal_feature_m",
    "seal_margin_m",
    "seal_primitive_records",
]


# ---------------------------------------------------------------------------
# Axis-aligned finder (Phase 0 / Phase 1, unchanged)
# ---------------------------------------------------------------------------


def _fluid_boxes(md: Any) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    boxes: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []
    for fl in md.fluids:
        boxes.extend(fl.seeding_boxes())
    return boxes


def extract_static_vessels(md: Any) -> List[Dict[str, Any]]:
    """Static open-box / compound-wall enclosures and interior baffles (pure geometry)."""
    vessels: List[Dict[str, Any]] = []
    for p in md.primitives:
        if not p.is_static or p.is_kinematic:
            continue
        d = p.dims or {}
        if p.kind == "open_box":
            ins = d.get("inner_size_m")
            if isinstance(ins, (list, tuple)) and len(ins) >= 3:
                cx, cy, cz = [float(v) for v in p.pos[:3]]
                ix, iy, iz = float(ins[0]), float(ins[1]), float(ins[2])
                wt = float(d.get("wall_thickness_m", 0.0) or 0.0)
                vessels.append(
                    {
                        "inner_min": (cx - 0.5 * ix, cy - 0.5 * iy, cz),
                        "inner_max": (cx + 0.5 * ix, cy + 0.5 * iy, cz + iz),
                        "baffle_min": None,
                        "baffle_max": None,
                        "has_floor": True,
                        "wall_thickness_m": wt,
                        "baffle_thickness_m": 0.0,
                    }
                )
        elif p.kind == "compound" and isinstance(d.get("sub_shapes"), list):
            subs = [s for s in d["sub_shapes"] if isinstance(s, dict) and s.get("shape") == "box"]
            if len(subs) < LC.VESSEL_MIN_WALL_COUNT:
                continue
            cx, cy, cz = [float(v) for v in p.pos[:3]]
            boxes = []
            for s in subs:
                lp = s.get("local_pos", [0.0, 0.0, 0.0])
                he = s.get("half_extents_m", [0.0, 0.0, 0.0])
                bmin = (cx + float(lp[0]) - float(he[0]), cy + float(lp[1]) - float(he[1]), cz + float(lp[2]) - float(he[2]))
                bmax = (cx + float(lp[0]) + float(he[0]), cy + float(lp[1]) + float(he[1]), cz + float(lp[2]) + float(he[2]))
                boxes.append((bmin, bmax, [float(v) for v in he], [float(v) for v in lp]))

            # Outer perimeter walls by extremal X/Y positions
            eps = LC.VESSEL_WALL_OFFSET_EPS_M
            xs_lo = [b for b in boxes if b[3][0] < -eps and b[2][0] < b[2][2]]
            xs_hi = [b for b in boxes if b[3][0] > eps and b[2][0] < b[2][2]]
            ys_lo = [b for b in boxes if b[3][1] < -eps and b[2][1] < b[2][2]]
            ys_hi = [b for b in boxes if b[3][1] > eps and b[2][1] < b[2][2]]
            if not (xs_lo and xs_hi and ys_lo and ys_hi):
                continue
            wx_lo = min(xs_lo, key=lambda b: b[0][0])
            wx_hi = max(xs_hi, key=lambda b: b[1][0])
            wy_lo = min(ys_lo, key=lambda b: b[0][1])
            wy_hi = max(ys_hi, key=lambda b: b[1][1])
            outer_ids = {id(wx_lo), id(wx_hi), id(wy_lo), id(wy_hi)}

            inner_x0, inner_x1 = wx_lo[1][0], wx_hi[0][0]
            inner_y0, inner_y1 = wy_lo[1][1], wy_hi[0][1]
            wall_z0 = min(wx_lo[0][2], wx_hi[0][2], wy_lo[0][2], wy_hi[0][2])
            wall_z1 = max(wx_lo[1][2], wx_hi[1][2], wy_lo[1][2], wy_hi[1][2])
            if inner_x1 <= inner_x0 or inner_y1 <= inner_y0 or wall_z1 <= wall_z0:
                continue

            outer_wt = min(
                2.0 * wx_lo[2][0],
                2.0 * wx_hi[2][0],
                2.0 * wy_lo[2][1],
                2.0 * wy_hi[2][1],
            )
            has_floor = False
            inner_z0 = wall_z0
            baffle_min = None
            baffle_max = None
            baffle_wt = 0.0
            for b in boxes:
                if id(b) in outer_ids:
                    continue
                # Horizontal slab spanning bottom -> vessel floor
                if b[2][2] < LC.VESSEL_FLOOR_SLAB_HEIGHT_FRACTION * (wall_z1 - wall_z0) and b[1][2] <= wall_z0 + LC.VESSEL_FLOOR_Z_TOL_M:
                    has_floor = True
                    inner_z0 = max(inner_z0, b[1][2])
                # Vertical interior divider inside outer walls -> central baffle
                elif b[0][0] > inner_x0 - LC.VESSEL_BAFFLE_INSIDE_TOL_M and b[1][0] < inner_x1 + LC.VESSEL_BAFFLE_INSIDE_TOL_M:
                    baffle_min = b[0]
                    baffle_max = b[1]
                    baffle_wt = 2.0 * min(b[2][0], b[2][1])

            vessels.append(
                {
                    "inner_min": (inner_x0, inner_y0, inner_z0),
                    "inner_max": (inner_x1, inner_y1, wall_z1),
                    "baffle_min": baffle_min,
                    "baffle_max": baffle_max,
                    "has_floor": has_floor,
                    "wall_thickness_m": float(outer_wt),
                    "baffle_thickness_m": float(baffle_wt),
                }
            )

    # Pair any standalone static non-kinematic vertical box strictly inside a cavity as a baffle
    tol_xy = LC.VESSEL_STANDALONE_BAFFLE_XY_TOL_M
    tol_in = LC.VESSEL_STANDALONE_BAFFLE_STRICT_TOL_M
    for p in md.primitives:
        if not p.is_static or p.kind != "box" or p.is_kinematic:
            continue
        ex, ey, ez = p.char_extents()
        if min(ex, ey) >= ez:
            continue
        bx0, bx1 = float(p.pos[0]) - 0.5 * ex, float(p.pos[0]) + 0.5 * ex
        by0, by1 = float(p.pos[1]) - 0.5 * ey, float(p.pos[1]) + 0.5 * ey
        bz0, bz1 = float(p.pos[2]) - 0.5 * ez, float(p.pos[2]) + 0.5 * ez
        for v in vessels:
            if v["baffle_min"] is not None:
                continue
            vx0, vy0, vz0 = v["inner_min"]
            vx1, vy1, vz1 = v["inner_max"]
            inside_xy = (
                bx0 >= vx0 - tol_xy
                and bx1 <= vx1 + tol_xy
                and by0 >= vy0 - tol_xy
                and by1 <= vy1 + tol_xy
                and ((bx0 > vx0 + tol_in and bx1 < vx1 - tol_in) or (by0 > vy0 + tol_in and by1 < vy1 - tol_in))
            )
            overlaps_z = bz1 > vz0 + tol_in and bz0 < vz1 - tol_in
            if inside_xy and overlaps_z:
                v["baffle_min"] = (bx0, by0, bz0)
                v["baffle_max"] = (bx1, by1, bz1)
                v["baffle_thickness_m"] = float(min(ex, ey))
                break

    return vessels


def _encloses_fluid(v: Dict[str, Any], fluid_boxes: List[Any]) -> bool:
    vx0, vy0, vz0 = v["inner_min"]
    vx1, vy1, vz1 = v["inner_max"]
    tol = LC.SEAL_FLUID_ENCLOSURE_TOL_M
    tol_top = LC.SEAL_FLUID_ENCLOSURE_TOP_TOL_M
    return bool(fluid_boxes) and all(
        fb0[0] >= vx0 - tol
        and fb1[0] <= vx1 + tol
        and fb0[1] >= vy0 - tol
        and fb1[1] <= vy1 + tol
        and fb0[2] >= vz0 - tol
        and fb1[2] <= vz1 + tol_top
        for fb0, fb1 in fluid_boxes
    )


def estimate_subvoxel_clearance_m(md: Any) -> Optional[float]:
    """Smallest sub-voxel barrier thickness or wall clearance [m] of any static fluid vessel.

    Considers (1) lateral clearance between constrained moving boxes and vessel/baffle walls, (2) wall
    and baffle thickness of vessels enclosing the initial fluid and (3) the swept-envelope wall clearance
    of kinematic boxes moving inside such a vessel.
    """
    vessels = extract_static_vessels(md)
    if not vessels or not md.fluids:
        return None
    constrained = {
        j.child_primitive for j in md.joints if j.kind in ("prismatic", "spring_1d") and j.child_primitive >= 0
    }

    min_gap: List[Optional[float]] = [None]

    def _upd(val: float) -> None:
        if val > LC.SEAL_MIN_POSITIVE_GAP_M and (min_gap[0] is None or val < min_gap[0]):
            min_gap[0] = float(val)

    tol = LC.SEAL_CHAMBER_TOL_M
    # 1. Constrained moving box lateral clearance (hydraulic piston seals)
    for p_i, p in enumerate(md.primitives):
        if p.is_static or (constrained and p_i not in constrained):
            continue
        if p.kind != "box":
            continue
        ex, ey, _ez = p.char_extents()
        bx0, bx1 = float(p.pos[0]) - 0.5 * ex, float(p.pos[0]) + 0.5 * ex
        by0, by1 = float(p.pos[1]) - 0.5 * ey, float(p.pos[1]) + 0.5 * ey
        for v in vessels:
            vx0, vy0, _vz0 = v["inner_min"]
            vx1, vy1, _vz1 = v["inner_max"]
            chambers = [(vx0, vx1)]
            if v["baffle_min"] is not None and v["baffle_max"] is not None:
                chambers = [(vx0, v["baffle_min"][0]), (v["baffle_max"][0], vx1)]
            for cx0, cx1 in chambers:
                if bx0 >= cx0 - tol and bx1 <= cx1 + tol and by0 >= vy0 - tol and by1 <= vy1 + tol:
                    gaps = [abs(bx0 - cx0), abs(cx1 - bx1), abs(by0 - vy0), abs(vy1 - by1)]
                    _upd(min(gaps))

    fluid_boxes = _fluid_boxes(md)

    # 2. Static thin walls / thin interior baffles enclosing the fluid
    for v in vessels:
        vx0, vy0, vz0 = v["inner_min"]
        vx1, vy1, vz1 = v["inner_max"]
        if not _encloses_fluid(v, fluid_boxes):
            continue
        wt = float(v.get("wall_thickness_m", 0.0) or 0.0)
        bt = float(v.get("baffle_thickness_m", 0.0) or 0.0)
        if wt > LC.SEAL_MIN_POSITIVE_GAP_M:
            _upd(wt)
        if bt > LC.SEAL_MIN_POSITIVE_GAP_M:
            _upd(bt)

        # 3. Kinematic box sweeping close to static vessel inner walls (pinch clearance)
        for p in md.primitives:
            if p.kind != "box" or not p.is_kinematic:
                continue
            ex, ey, _ez = p.char_extents()
            xs_c = [float(p.pos[0])]
            ys_c = [float(p.pos[1])]
            for wpt in p.kinematic_waypoints:
                xs_c.append(float(wpt[0]))
                ys_c.append(float(wpt[1]))
            bx0 = min(xs_c) - 0.5 * ex
            bx1 = max(xs_c) + 0.5 * ex
            by0 = min(ys_c) - 0.5 * ey
            by1 = max(ys_c) + 0.5 * ey
            if bx0 >= vx0 - tol and bx1 <= vx1 + tol and by0 >= vy0 - tol and by1 <= vy1 + tol:
                gaps = [abs(bx0 - vx0), abs(vx1 - bx1), abs(by0 - vy0), abs(vy1 - by1)]
                _upd(min(gaps))

    return min_gap[0]


def _seal_margin(gap: float, scale: float) -> float:
    return float(min(LC.SEAL_MARGIN_MAX_M, max(LC.SEAL_MARGIN_MIN_M, scale * gap)))


def analytic_seal_kwargs(md: Any, voxel_size_m: float) -> Optional[Dict[str, Any]]:
    """``AnalyticVesselSealConfig`` keyword arguments discovered from vessel, joint and fluid geometry.

    Finds the static vessel cavity, an optional interior baffle and a vertically constrained moving box
    with sub-voxel lateral clearance (``0 < gap < 0.5 * voxel_size``), or else a static sub-voxel thin-wall /
    thin-baffle / tight-kinematic-clearance vessel enclosing the initial fluid (``piston_body_idx = -1``).
    """
    vessels = extract_static_vessels(md)
    if not vessels or not md.fluids or voxel_size_m <= 0.0:
        return None
    fluid_boxes = _fluid_boxes(md)
    half_vox = LC.SEAL_SUBVOXEL_FRACTION * float(voxel_size_m)
    tol = LC.SEAL_CHAMBER_TOL_M

    # 1. Vertically constrained 1-DOF sliding/spring boxes (hydraulic moving-piston seals)
    vert_constrained = set()
    for j in md.joints:
        if j.kind in ("prismatic", "spring_1d") and j.child_primitive >= 0:
            ax = [float(v) for v in j.axis[:3]]
            norm = math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
            if norm > LC.AXIS_NORM_EPS and abs(ax[2]) / norm >= LC.VERTICAL_AXIS_MIN_FRACTION:
                vert_constrained.add(j.child_primitive)

    best_match: Optional[Tuple[float, Dict[str, Any]]] = None
    if vert_constrained:
        for p_i, p in enumerate(md.primitives):
            if p.is_static or p.kind != "box" or p_i not in vert_constrained:
                continue
            ex, ey, ez = p.char_extents()
            hz = 0.5 * ez
            bx0, bx1 = float(p.pos[0]) - 0.5 * ex, float(p.pos[0]) + 0.5 * ex
            by0, by1 = float(p.pos[1]) - 0.5 * ey, float(p.pos[1]) + 0.5 * ey
            bz = float(p.pos[2])

            for v in vessels:
                vx0, vy0, vz0 = v["inner_min"]
                vx1, vy1, vz1 = v["inner_max"]
                chambers = [(vx0, vx1)]
                if v["baffle_min"] is not None and v["baffle_max"] is not None:
                    chambers = [(vx0, float(v["baffle_min"][0])), (float(v["baffle_max"][0]), vx1)]

                for cx0, cx1 in chambers:
                    if bx0 < cx0 - tol or bx1 > cx1 + tol or by0 < vy0 - tol or by1 > vy1 + tol:
                        continue
                    gap = min(abs(bx0 - cx0), abs(cx1 - bx1), abs(by0 - vy0), abs(vy1 - by1))
                    if not (LC.SEAL_MIN_POSITIVE_GAP_M < gap < half_vox):
                        continue

                    f_z_lo: Optional[float] = None
                    f_z_hi: Optional[float] = None
                    for fb_min, fb_max in fluid_boxes:
                        ox = min(fb_max[0], cx1) - max(fb_min[0], cx0)
                        oy = min(fb_max[1], vy1) - max(fb_min[1], vy0)
                        if ox > LC.SEAL_MIN_POSITIVE_GAP_M and oy > LC.SEAL_MIN_POSITIVE_GAP_M:
                            f_z_lo = fb_min[2] if f_z_lo is None else min(f_z_lo, fb_min[2])
                            f_z_hi = fb_max[2] if f_z_hi is None else max(f_z_hi, fb_max[2])

                    if f_z_lo is None or f_z_hi is None:
                        continue
                    if f_z_hi <= bz + LC.SEAL_PISTON_SIDE_TOL_M:
                        side = "top"
                    elif f_z_lo >= bz - LC.SEAL_PISTON_SIDE_TOL_M:
                        side = "bottom"
                    else:
                        side = "both"

                    bidx = int(p.body_index) if int(p.body_index) >= 0 else -1
                    cfg_dict: Dict[str, Any] = {
                        "box_min": (float(vx0), float(vy0), float(vz0)),
                        "box_max": (float(vx1), float(vy1), float(vz1)),
                        "baffle_min": tuple(float(x) for x in v["baffle_min"]) if v["baffle_min"] is not None else (0.0, 0.0, 0.0),
                        "baffle_max": tuple(float(x) for x in v["baffle_max"]) if v["baffle_max"] is not None else (-1.0, -1.0, -1.0),
                        "piston_body_idx": bidx,
                        "piston_xy_min": (float(cx0), float(vy0)),
                        "piston_xy_max": (float(cx1), float(vy1)),
                        "piston_local_z_bottom": float(-hz),
                        "piston_local_z_top": float(+hz),
                        "piston_side": side,
                        "seal_bottom": bool(v["has_floor"]),
                        "seal_top": False,
                        "piston_reaction_enabled": True,
                        "margin": _seal_margin(gap, 1.0),
                    }
                    if best_match is None or gap < best_match[0]:
                        best_match = (gap, cfg_dict)

    if best_match is not None:
        return best_match[1]

    # 2. Static thin-wall / thin-baffle / tight-kinematic-clearance vessel seal (no moving piston)
    min_feat = estimate_subvoxel_clearance_m(md)
    if min_feat is None or not (LC.SEAL_MIN_POSITIVE_GAP_M < min_feat < half_vox):
        return None
    far = LC.SEAL_UNBOUNDED_PISTON_XY_M
    for v in vessels:
        vx0, vy0, vz0 = v["inner_min"]
        vx1, vy1, vz1 = v["inner_max"]
        if not _encloses_fluid(v, fluid_boxes):
            continue
        return {
            "box_min": (float(vx0), float(vy0), float(vz0)),
            "box_max": (float(vx1), float(vy1), float(vz1)),
            "baffle_min": tuple(float(x) for x in v["baffle_min"]) if v["baffle_min"] is not None else (0.0, 0.0, 0.0),
            "baffle_max": tuple(float(x) for x in v["baffle_max"]) if v["baffle_max"] is not None else (-1.0, -1.0, -1.0),
            "piston_body_idx": -1,
            "piston_xy_min": (-far, -far),
            "piston_xy_max": (far, far),
            "piston_local_z_bottom": 0.0,
            "piston_local_z_top": 0.0,
            "piston_side": "top",
            "seal_bottom": bool(v["has_floor"]),
            "seal_top": False,
            "piston_reaction_enabled": False,
            "margin": _seal_margin(min_feat, LC.SEAL_STATIC_MARGIN_FRACTION),
        }

    return None


def instantiate_seal(mpm_solver: Any, seal_kw: Dict[str, Any]) -> None:
    """Attach an ``AnalyticVesselSealConfig`` built from ``seal_kw`` to an implicit MPM solver."""
    from newton._src.solvers.implicit_mpm.analytic_sdf_seal import (  # noqa: PLC0415
        AnalyticVesselSealConfig,
    )

    mpm_solver.set_analytic_seal(AnalyticVesselSealConfig(**seal_kw))


# ---------------------------------------------------------------------------
# General oriented discovery (Stage 3.3)
# ---------------------------------------------------------------------------

CAVITY_BOX = "cavity_box"
CAVITY_CYL = "cavity_cyl"
SLAB = "slab"
PISTON = "piston_seal"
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
        rec = _prim(PISTON, p, np.zeros(3), he, axis=k, fluid_side=side, shape=str(p.kind),
                    foot_lo=(foot[0][0], foot[1][0]), foot_hi=(foot[0][1], foot[1][1]))
        return rec, float(g)
    return None


def discover_seal_primitives(md: Any, voxel_size_m: Optional[float] = None, r_s: Optional[float] = None) -> Dict[str, Any]:
    """Oriented seal primitives (world frame at t0) and the sub-voxel features of a scene.

    Args:
        md: ``ModelMetadata``.
        voxel_size_m: Grid cell size ``dx`` [m]; fluid enclosure inflates closed cavity faces by ``r_s dx`` and
            walls inside a cavity are seal slabs when their thinnest extent is below ``r_s dx`` (``None``: no
            inflation, every wall counts).
        r_s: Sub-voxel fraction (default ``LC.SEAL_SUBVOXEL_FRACTION``, the legacy seal activation fraction).

    Returns:
        ``prims`` (cavities enclosing fluid, their slabs and compound dividers, pistons), ``features``
        (``(thickness_or_gap_m, label)``), ``min_feature``, ``piston_clearance`` (smallest dynamic-piston gap),
        ``has_dynamic_piston``, ``narrowest_passage`` (smallest opening between a wall edge and a closed cavity
        face) and ``thin_static_slab``.
    """
    r_s = float(LC.SEAL_SUBVOXEL_FRACTION if r_s is None else r_s)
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

    # Thin walls (static or prescribed-motion boxes thinner than r_s dx) inside fluid cavities; normal = thinnest axis
    for p in md.primitives:
        if p.kind != "box" or not (p.is_static or p.is_kinematic):
            continue
        he = 0.5 * np.asarray(p.char_extents(), dtype=np.float64)
        axis = int(np.argmin(he))
        thick = 2.0 * float(he[axis])
        if not (thick > 0.0 and (reach <= 0.0 or thick < reach)):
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
    """World AABBs ``(lo, hi)`` of the cavities enclosing a fluid entity (closed faces inflated by ``r_s dx``).

    Used by the derived pressure budget of oriented-seal scenes (``mpm_builder.fluid_reference_scales``), with the seal
    resolution ``r_s = LC.SEAL_RESOLUTION_VOXELS``.
    """
    reach = float(LC.SEAL_RESOLUTION_VOXELS) * float(voxel_size_m) if voxel_size_m else 0.0
    out = []
    for cav in _cavities(md):
        if any(_encloses(cav, fl.seeding_boxes(), reach) for fl in md.fluids):
            pts = np.array([cav["center"] + cav["R"] @ (np.asarray(s) * cav["h"]) for s in itertools.product(_SIDES, repeat=3)])
            out.append((pts.min(axis=0), pts.max(axis=0)))
    return out


def needs_seal(disc: Dict[str, Any], voxel_size_m: float, r_s: Optional[float] = None) -> bool:
    """Legacy activation criterion ``SEAL_MIN_POSITIVE_GAP_M < min_feature < r_s dx`` (``r_s = SEAL_SUBVOXEL_FRACTION``)."""
    r_s = float(LC.SEAL_SUBVOXEL_FRACTION if r_s is None else r_s)
    mf = disc.get("min_feature")
    return mf is not None and LC.SEAL_MIN_POSITIVE_GAP_M < float(mf) < r_s * float(voxel_size_m)


def novel_seal_primitives(disc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Discovered primitives the axis-aligned finder cannot express.

    The axis-aligned finder reads unrotated extents of static vessels, takes vertical static boxes as baffles,
    prescribed-motion boxes only as a swept clearance and vertical boxes on vertical joints as pistons. Beyond it:
    cylindrical, rotated or body-attached cavities; rotated, horizontal or prescribed-motion thin walls; pistons
    that are rotated, cylindrical or slide along a non-vertical axis.
    """
    out: List[Dict[str, Any]] = []
    for rec in disc["prims"]:
        kind = rec["kind"]
        if kind in (CAVITY_BOX, CAVITY_CYL):
            novel = kind == CAVITY_CYL or rec["body"] >= 0 or not _axis_aligned(rec)
        elif kind == SLAB:
            novel = rec["body"] >= 0 or not _axis_aligned(rec) or int(rec["axis"]) == 2
        else:
            novel = not _axis_aligned(rec) or int(rec["axis"]) != 2 or rec.get("shape", "box") != "box"
        if novel:
            out.append(rec)
    return out


def oriented_seal_discovery(md: Any, voxel_size_m: Optional[float]) -> Optional[Dict[str, Any]]:
    """General discovery of a scene that needs the oriented seal, else ``None`` (axis-aligned finder).

    Non-``None`` only when the discovery holds geometry the axis-aligned finder cannot express
    (:func:`novel_seal_primitives`) and its thinnest feature needs a seal (:func:`needs_seal`).
    """
    if not md.fluids or voxel_size_m is None or float(voxel_size_m) <= 0.0:
        return None
    disc = discover_seal_primitives(md, voxel_size_m)
    if not novel_seal_primitives(disc) or not needs_seal(disc, voxel_size_m):
        return None
    return disc


def seal_feature_m(md: Any, voxel_size_m: Optional[float]) -> Optional[float]:
    """Thinnest seal feature [m] reported to the descriptor and the rigid gap conditioning.

    The general discovery's thinnest feature when the scene needs the oriented seal, else the axis-aligned
    finder's sub-voxel clearance (``estimate_subvoxel_clearance_m``, Phase-1 value).
    """
    disc = oriented_seal_discovery(md, voxel_size_m)
    if disc is not None:
        return float(disc["min_feature"])
    return estimate_subvoxel_clearance_m(md)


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


def _axis_aligned(c: Dict[str, Any]) -> bool:
    return bool(np.all(c["R"] == np.eye(3)))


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
