# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Multi-rate coupling of a continuum with rigid / deformable interfaces: B-invariant recipes (pure Python; no Warp).

Ported from the Stage 3.4 work (``wip/stage34``) for the v1.1 rigid + MPM and tri-media recipes
(``coupled_builder.rigid_mpm_recipe``, ``coupled_builder.trimedia_coupling_recipe``). Everything follows from one
world's physics and the fast step ``h``; the world count never enters:

- reference speed of the continuum ``v_ref = max(|v0|, sqrt(2 g dz_fall))`` with ``dz_fall`` the drop from the top of
  the seeded continuum to the highest rigid support that catches its whole footprint;
- added-mass ratios ``Z_b = m_a / m_b`` (catching body, added mass ``m_a``: see :func:`coupling_timescales`) and
  ``Z_c = m_fl / m_cloth`` (deformable liner, node-local)
  and the partitioned relaxation factors ``omega = 1 / (1 + Z)`` (centre of the stable range ``(0, 2 / (1 + Z))`` of
  the lagged added-mass iteration); the liner + container system ratio ``m_fl / (m_cloth + m_container)`` sets the
  interface time scale;
- time-scale ratio ``T = min(T_adv, T_int)``: advection ``T_adv = dx / (v_ref h)`` (one cell per slow window) and
  interface dynamics ``T_int = min(omega_b, omega_sys) / (Omega h)`` with ``Omega`` the fastest interface mode
  (spring-supported body carrying the continuum, gravity sloshing ``sqrt(g kappa tanh(kappa d))``, ``kappa = pi / L``);
  the slow-domain stride of a window is ``max(1, floor(T))``;
- CFL level of the coupled call ``K = 2^ceil(log2 eta)``, ``eta = max(v_fl h / dx, v_vertex h / delta_c)`` (``cfl_bounds``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Tuple

from . import continuum_geometry
from . import legacy_calibration as LC
from . import rigid_conditioning as RC

__all__ = [
    "added_mass_kg",
    "catching_container",
    "cfl_bounds",
    "coupling_timescales",
    "fluid_reference_speed",
    "open_box_inner",
    "support_top_below",
]

Box = Tuple[Tuple[float, float, float], Tuple[float, float, float]]


def _seed_boxes(md: Any) -> List[Tuple[Any, Box]]:
    return [(fl, box) for fl in md.fluids for box in fl.seeding_boxes()]


def _box_volume(box: Box) -> float:
    lo, hi = box
    return max(0.0, hi[0] - lo[0]) * max(0.0, hi[1] - lo[1]) * max(0.0, hi[2] - lo[2])


def _covers(cx: float, cy: float, hx: float, hy: float, box: Box) -> bool:
    lo, hi = box
    return lo[0] >= cx - hx and hi[0] <= cx + hx and lo[1] >= cy - hy and hi[1] <= cy + hy


def open_box_inner(p: Any) -> Tuple[float, float, float, float]:
    """(inner size x, inner size y, inner size z, inner floor height) of an open container (the one source of the
    open-container defaults: an omitted inner size falls back to the characteristic extents)."""
    d = p.dims or {}
    ins = d.get("inner_size_m")
    if ins is None:
        ex, ey, ez = p.char_extents()
        ins = (ex, ey, ez)
    lz = float(ins[2])
    floor = float(p.pos[2]) if bool(d.get("origin_bottom", True)) else float(p.pos[2]) - lz / 2.0
    return float(ins[0]), float(ins[1]), lz, floor


def catching_container(md: Any, box: Box) -> Optional[int]:
    """Index of the highest open container whose inner footprint holds the seeded box above its floor, or None."""
    best: Optional[Tuple[float, int]] = None
    for i, p in enumerate(md.primitives):
        if p.kind != "open_box":
            continue
        ix, iy, _iz, floor = open_box_inner(p)
        if floor <= box[0][2] and _covers(float(p.pos[0]), float(p.pos[1]), ix / 2.0, iy / 2.0, box):
            if best is None or floor > best[0]:
                best = (floor, i)
    return None if best is None else best[1]


def support_top_below(md: Any, box: Box) -> Optional[float]:
    """Height [m] of the highest particle-colliding rigid support under the whole footprint of a seeded box.

    Supports are upward planes, open-container floors and box tops covering the footprint (curved bodies catch only
    part of a column and are not supports).
    """
    lo, _hi = box
    tops: List[float] = []
    for p in md.primitives:
        d = p.dims or {}
        if p.kind == "plane":
            n = d.get("normal", (0.0, 0.0, 1.0))
            if float(n[2]) > 0.0 and float(p.pos[2]) <= lo[2]:
                tops.append(float(p.pos[2]))
        elif p.kind == "open_box":
            ix, iy, _iz, floor = open_box_inner(p)
            if floor <= lo[2] and _covers(float(p.pos[0]), float(p.pos[1]), ix / 2.0, iy / 2.0, box):
                tops.append(floor)
        elif p.kind == "box":
            ex, ey, ez = p.char_extents()
            top = float(p.pos[2]) + ez / 2.0
            if top <= lo[2] and _covers(float(p.pos[0]), float(p.pos[1]), ex / 2.0, ey / 2.0, box):
                tops.append(top)
    return max(tops) if tops else None


def _initial_speed(md: Any) -> float:
    v0 = 0.0
    for fl in md.fluids:
        vel = (fl.params or {}).get("velocity_m_s")
        if isinstance(vel, (list, tuple)) and len(vel) >= 3:
            v0 = max(v0, math.sqrt(sum(float(c) * float(c) for c in vel[:3])))
    return v0


def fluid_reference_speed(md: Any) -> Tuple[float, float]:
    """``(v_ref, dz_fall)``: largest speed the continuum reaches before its support carries it [m/s, m]."""
    g = md.gravity_magnitude
    dz = 0.0
    for _fl, box in _seed_boxes(md):
        sup = support_top_below(md, box)
        top = box[1][2]
        dz = max(dz, top - sup if sup is not None else top - box[0][2])
    return max(_initial_speed(md), math.sqrt(2.0 * g * dz)), dz


def _cloth_mass(md: Any) -> float:
    m = 0.0
    for df in md.deformables:
        if not df.is_cloth_family:
            continue
        sz = (df.params or {}).get("size_m")
        if sz is None:
            continue
        lx, ly = (float(sz), float(sz)) if isinstance(sz, (int, float)) else (float(sz[0]), float(sz[1]))
        m += float(df.density_kg_m3) * lx * ly * float(df.thickness_m)
    return m


def _solid_volume(p: Any) -> float:
    """Volume [m^3] of a convex primitive (bounding-box volume for other kinds)."""
    d = p.dims or {}
    if p.kind in ("sphere", "capsule", "cylinder"):
        r = float(d.get("radius_m", LC.DEFAULT_PRIMITIVE_RADIUS_M))
        if p.kind == "sphere":
            return 4.0 / 3.0 * math.pi * r ** 3
        hl = float(d.get("half_length_m", 0.5 * float(d.get("height_m", LC.DEFAULT_PRIMITIVE_HEIGHT_M))))
        return math.pi * r * r * 2.0 * hl + (4.0 / 3.0 * math.pi * r ** 3 if p.kind == "capsule" else 0.0)
    ex, ey, ez = p.char_extents()
    return ex * ey * ez


def added_mass_kg(md: Any, index: int, dx: float, m_fl: float, *, container: bool) -> float:
    """Continuum mass a catching body must accelerate with itself (its added mass ``m_a``).

    A container holding the continuum carries all of it; a body closing a confined column (a piston whose lateral
    clearance is below one cell, :func:`continuum_geometry.confined_piston`) moves the whole column; a body immersed
    in the continuum displaces at most its own volume of it, ``m_a = min(m_fl, rho_f V_b)``.
    """
    if container:
        return m_fl
    for j in md.joints:
        if int(j.child_primitive) == int(index) and continuum_geometry.confined_piston(
            dataclasses.replace(md, joints=[j]), dx
        ):
            return m_fl
    rho = max((float(fl.density_kg_m3) for fl in md.fluids), default=0.0)
    return min(m_fl, rho * _solid_volume(md.primitives[index]))


def _spring_stiffness(md: Any, prim_index: int) -> float:
    p = md.primitives[prim_index]
    k = 0.0
    for j in md.joints:
        if j.kind in ("spring_1d", "prismatic") and int(j.child_primitive) == prim_index:
            k += max(0.0, float(j.stiffness))
    for sp in md.springs:
        if p.body_index >= 0 and int(sp.child_body) == int(p.body_index):
            k += max(0.0, float(sp.stiffness))
    return k


def coupling_timescales(md: Any, dx: float, h: float) -> Dict[str, Any]:
    """Per-world interface invariants and the time-scale ratio of a continuum coupled to rigid / deformable bodies.

    The catching body is the dynamic container holding the continuum, else the dynamic body with the largest added-mass
    ratio ``Z = m_a / m_b`` (:func:`added_mass_kg`); its spring mode is loaded by the added mass.
    """
    g = md.gravity_magnitude
    boxes = _seed_boxes(md)
    m_fl = sum(float(fl.density_kg_m3) * _box_volume(box) for fl, box in boxes)
    v_ref, dz = fluid_reference_speed(md)

    # Catching body: the dynamic open container holding the continuum, else the dynamic body with the largest
    # added-mass ratio (the one that bounds the shared relaxation factor)
    container: Optional[int] = None
    for _fl, box in boxes:
        c = catching_container(md, box)
        if c is not None and not md.primitives[c].is_static:
            container = c
            break
    dyn = [i for i, p in enumerate(md.primitives) if not p.is_static and p.resolved_mass_kg() > 0.0]
    if container is not None:
        catcher: Optional[int] = container
        m_a = m_fl
    elif dyn:
        ratios = [(added_mass_kg(md, i, dx, m_fl, container=False) / md.primitives[i].resolved_mass_kg(), i) for i in dyn]
        z_max, catcher = max(ratios, key=lambda zi: zi[0])
        m_a = z_max * md.primitives[catcher].resolved_mass_kg()
    else:
        catcher, m_a = None, 0.0
    m_b = md.primitives[catcher].resolved_mass_kg() if catcher is not None else 0.0
    m_container = md.primitives[container].resolved_mass_kg() if container is not None else 0.0
    m_cloth = _cloth_mass(md)
    z_b = m_a / m_b if m_b > 0.0 else 0.0
    # Deformable liner: node-local added mass m_fl / m_cloth. A container backs the liner only when the liner-floor
    # contact transmits the load within the window (contact period below H); the soft implicit contact of light
    # liners and the CFL refinement of H do not guarantee that, and the node-local factor is stable at any contact
    # stiffness (see test_stage34_multirate). The container mass still sets the window's interface time scale.
    z_c = m_fl / m_cloth if m_cloth > 0.0 else (m_fl / m_container if m_container > 0.0 else 0.0)
    omega_b = 1.0 / (1.0 + z_b)
    omega_c = 1.0 / (1.0 + z_c)
    # Interface time scale of the liner + container system (the mode the window must resolve)
    z_sys = m_fl / (m_cloth + m_container) if (m_cloth + m_container) > 0.0 else 0.0
    omega_sys = 1.0 / (1.0 + z_sys)

    # Fastest interface mode: spring-supported catcher loaded by the continuum, or gravity sloshing
    k = _spring_stiffness(md, catcher) if catcher is not None else 0.0
    omega_spring = math.sqrt(k / (m_b + m_a)) if (k > 0.0 and m_b + m_a > 0.0) else 0.0
    if container is not None:
        ix, iy, _iz, _floor = open_box_inner(md.primitives[container])
        length = max(ix, iy)
        depth = sum(_box_volume(b) for _f, b in boxes) / max(ix * iy, dx * dx)
    elif boxes:
        lo, hi = max(boxes, key=lambda fb: _box_volume(fb[1]))[1]
        length = max(hi[0] - lo[0], hi[1] - lo[1])
        depth = hi[2] - lo[2]
    else:
        length, depth = 0.0, 0.0
    omega_slosh = 0.0
    if length > 0.0 and depth > 0.0 and g > 0.0:
        kappa = math.pi / length
        omega_slosh = math.sqrt(g * kappa * math.tanh(kappa * depth))
    big_omega = max(omega_spring, omega_slosh)

    t_adv = dx / (v_ref * h) if (v_ref > 0.0 and h > 0.0) else math.inf
    t_int = min(omega_b, omega_sys) / (big_omega * h) if (big_omega > 0.0 and h > 0.0) else math.inf
    t = min(t_adv, t_int)
    return {
        "v_ref_m_s": v_ref,
        "dz_fall_m": dz,
        "fluid_mass_kg": m_fl,
        "added_mass_kg": m_a,
        "catcher": catcher,
        "Z_b": z_b,
        "Z_c": z_c,
        "cloth_mass_kg": m_cloth,
        "omega_b": omega_b,
        "omega_c": omega_c,
        "Z_sys": z_sys,
        "Omega_rad_s": big_omega,
        "T_adv": t_adv,
        "T_int": t_int,
        "T": t if math.isfinite(t) else 1.0,
    }


def cfl_bounds(md: Any, dx: float, h: float, vertex_margin: float) -> Dict[str, Any]:
    """Initial and largest CFL level of a coupled call at step ``h``.

    The initial level resolves ``v_ref`` on the grid; the largest one resolves the energy bound of the scene (free fall
    from the highest seeded continuum to the lowest support, plus the authored speed) on the finer of the grid cell and
    the deformable collider margin, so a blow-up cannot request unbounded sub-cycling.
    """
    v_ref, _dz = fluid_reference_speed(md)
    tops = [box[1][2] for _fl, box in _seed_boxes(md)]
    floors = [s for s in (support_top_below(md, box) for _fl, box in _seed_boxes(md)) if s is not None]
    floors += [float(p.pos[2]) for p in md.primitives if p.kind == "plane"]
    drop = (max(tops) - min(floors)) if (tops and floors) else 0.0
    v_hat = _initial_speed(md) + math.sqrt(2.0 * md.gravity_magnitude * max(0.0, drop))
    length = min(dx, vertex_margin) if vertex_margin > 0.0 else dx
    k0 = RC.cfl_level(v_ref * h / dx) if dx > 0.0 else 1
    k_max = max(k0, RC.cfl_level(v_hat * h / length) if length > 0.0 else 1)
    return {"k0": int(k0), "k_max": int(k_max), "v_hat_m_s": v_hat, "dx_m": dx, "vertex_margin_m": vertex_margin}
