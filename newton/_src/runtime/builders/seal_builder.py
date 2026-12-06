# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""AnalyticSealBuilder: analytic sub-voxel vessel / piston / baffle seal discovery from neutral metadata.

Recipes are pure Python (no Warp); ``instantiate_seal`` imports Newton lazily. Phase 1 reproduces the
axis-aligned rectangular vessel, vertical piston and static interior baffle discovery of the Phase-0
front-end exactly (zero identifiers: only static/kinematic flags, joint axes and authored geometry).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from . import legacy_calibration as LC

__all__ = [
    "analytic_seal_kwargs",
    "estimate_subvoxel_clearance_m",
    "extract_static_vessels",
    "instantiate_seal",
]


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
