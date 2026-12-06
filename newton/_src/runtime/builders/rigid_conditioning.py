# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy rigid conditioning derivations of the Steel assembler (no Warp).

Every quantity follows from authored geometry, masses, gravity, the substep and the user's tolerances; nothing
depends on benchmark identifiers or tuning tables:

- :func:`cfl_bound`, :func:`cfl_measured_eta`, :func:`cfl_frame_levels`: contact gap, energy-bounded speed and the
  dynamic sub-cycling levels of the engine's frame-boundary readback;
- :func:`pgs_iteration_budget`: Gauss-Seidel energy contraction of the longest support chain;
- :func:`dynamic_shape_pieces`, :func:`free_body_rows_needed`, :func:`grown_free_body_rows`,
  :func:`articulation_rows_needed`, :func:`smem_rows_cap`, :func:`edge_colors_shannon`: constraint-row arithmetic
  (rows follow the scene's contacts, never a contact-buffer capacity request);
- :func:`quiescence_thresholds`, :func:`label_rounds`, :func:`label_islands_reference`: world / island pruning;
- :func:`joint_limit_restitution_threshold`, :func:`joint_limit_rebound`, :func:`joint_limit_rebound_carry`,
  :func:`joint_limit_rebound_rhs`: joint-limit restitution (time-of-impact split, non-penetrating).

The device kernels in :mod:`rigid_device` and ``SolverSteel`` mirror the reference functions here exactly.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import legacy_calibration as LC

__all__ = [
    "CHAIN_DEGREE",
    "FACE_MANIFOLD_POINTS",
    "FLOAT32_BYTES",
    "FLOAT32_EPS",
    "ISOSTATIC_DEGREE",
    "JOINT_NATIVE_KINDS",
    "OPEN_BOX_PIECES",
    "ROWS_PER_CONTACT",
    "articulation_rows_needed",
    "cfl_bound",
    "cfl_gap_gate",
    "cfl_frame_levels",
    "cfl_level",
    "cfl_measured_eta",
    "chain_delassus",
    "contacts_per_world",
    "dynamic_shape_pieces",
    "edge_colors_shannon",
    "free_body_rows_needed",
    "gravity_frame",
    "grown_free_body_rows",
    "gs_energy_contraction",
    "gs_iterations",
    "joint_limit_rebound",
    "joint_limit_rebound_carry",
    "joint_limit_rebound_rhs",
    "joint_limit_restitution_threshold",
    "joint_tree_depth",
    "k_floor",
    "label_islands_reference",
    "label_rounds",
    "nesterov_iterations",
    "pgs_iteration_budget",
    "quiescence_thresholds",
    "scene_extent",
    "smem_rows_cap",
    "support_chain",
    "support_degree",
]

# Machine constants of the float32 device solve.
FLOAT32_EPS = float(np.finfo(np.float32).eps)
FLOAT32_BYTES = int(np.dtype(np.float32).itemsize)
_F64_EPS = float(np.finfo(np.float64).eps)
# Degrees of freedom of a free rigid body.
RIGID_BODY_DOF = 6
# A resting planar face is supported by the 4 corners of its contact rectangle.
FACE_MANIFOLD_POINTS = 4
# A frictional contact solves one normal and two tangent rows.
ROWS_PER_CONTACT = 3
# Isostatic coordination of 6-DOF bodies: z / 2 shared contacts per body remove its 6 DOFs.
ISOSTATIC_DEGREE = 2 * RIGID_BODY_DOF
# Coordination of a serial chain (support below, load above).
CHAIN_DEGREE = 2
# Faces of a box (two per axis); an open box is built from all of them but its lid: a floor and four walls.
_BOX_FACES = 2 * 3
OPEN_BOX_PIECES = _BOX_FACES - 1
# Primitives bounding a half-space (infinite thickness, nothing tunnels through them).
HALF_SPACE_KINDS = ("plane", "tri_ground")
_JOINT_NATIVE_KINDS = ("revolute", "prismatic", "fixed")
# Joint kinds the solver builds as articulations (other kinds are explicit forces)
JOINT_NATIVE_KINDS = _JOINT_NATIVE_KINDS
_SPRING_KINDS = ("spring_1d", "prismatic")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _vec3(v: Any) -> np.ndarray:
    return np.asarray([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)


def gravity_frame(md: Any) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Gravity magnitude and an orthonormal frame ``(up, e1, e2)`` with ``up = -g / |g|`` (``+z`` in zero gravity)."""
    g = _vec3(md.gravity)
    g_mag = float(np.linalg.norm(g))
    up = -g / g_mag if g_mag > 0.0 else np.eye(3)[2]
    seed = np.eye(3)[int(np.argmin(np.abs(up)))]
    e1 = seed - float(np.dot(seed, up)) * up
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(up, e1)
    return g_mag, up, e1, e2


def _half_extents(p: Any) -> np.ndarray:
    return 0.5 * np.asarray(p.char_extents(), dtype=np.float64)


def _support_half(h: np.ndarray, d: np.ndarray) -> float:
    """Half extent of an axis-aligned box of half extents ``h`` along the unit direction ``d``."""
    return float(np.dot(np.abs(d), h))


def _thickness(p: Any) -> float:
    """Thinnest feature [m] of a primitive (``inf`` for half-spaces); walls count for containers."""
    if p.kind in HALF_SPACE_KINDS:
        return math.inf
    dims = p.dims or {}
    if p.kind in ("open_box", "hollow_cylinder"):
        return float(dims.get("wall_thickness_m", LC.DEFAULT_OPEN_BOX_WALL_THICKNESS_M))
    return float(2.0 * np.min(_half_extents(p)))


def _dynamic_bodies(md: Any) -> List[Any]:
    return [p for p in md.primitives if (not p.is_static) and int(p.body_index) >= 0]


def _bodies_per_world(md: Any) -> int:
    top = max((int(p.body_index) for p in _dynamic_bodies(md)), default=-1) + 1
    return max(int(md.bodies_per_world), top)


def _override_entries(md: Any) -> List[Tuple[int, Dict[str, Any]]]:
    out: List[Tuple[int, Dict[str, Any]]] = []
    for _w, bmap in sorted((md.world_initial_overrides or {}).items()):
        for b, ov in sorted(bmap.items()):
            out.append((int(b), dict(ov or {})))
    return out


def scene_extent(md: Any) -> float:
    """Diagonal [m] of the bounding box of every finite primitive at its authored pose.

    Per-world initial overrides are excluded: the extent sets the contact gap, a scene constant that no world's
    initial state may change for the other worlds of its batch.
    """
    lo = np.full(3, math.inf)
    hi = np.full(3, -math.inf)
    poses = [(p, _vec3(p.pos)) for p in md.primitives if p.kind not in HALF_SPACE_KINDS]
    for p, c in poses:
        h = _half_extents(p)
        lo = np.minimum(lo, c - h)
        hi = np.maximum(hi, c + h)
    if not np.all(np.isfinite(lo)):
        return 0.0
    return float(np.linalg.norm(hi - lo))


# ---------------------------------------------------------------------------
# Dynamic CFL
# ---------------------------------------------------------------------------


def cfl_level(eta: float) -> int:
    """Sub-cycling factor ``K = 2^ceil(log2 eta)`` (``1`` when ``eta <= 1``)."""
    eta = float(eta)
    if not math.isfinite(eta) or eta <= 1.0:
        return 1
    return int(2 ** int(math.ceil(math.log2(eta))))


def cfl_gap_gate(bound: Dict[str, Any], k: int) -> float:
    """Contact gap gate [m] of a solver call at ``dt / k``: base gap plus the bounded sweep of one call.

    A call at ``k = 1`` advances the slow worlds (every world when none is sub-cycled), whose bodies sweep less than
    ``gap + t / 2`` per substep; its sweep bound is the authored scene's energy bound ``vhat_base``, which no world's
    initial override changes, so a world's gate does not depend on the other worlds of its batch. Sub-cycled calls
    (``k > 1``, fast worlds only) use the bound over every world's initial state, ``vhat``.
    """
    k = max(1, int(k))
    speed = bound["vhat_base_m_s"] if k == 1 else bound["vhat_m_s"]
    return float(bound["gap_m"] + speed * bound["dt_s"] / float(k))


def _spring_terms(md: Any, g_mag: float) -> Tuple[float, float]:
    """Largest spring acceleration [m/s^2] and spring speed-squared bound [m^2/s^2] over linear springs."""
    a_max = 0.0
    v2_max = 0.0
    entries: List[Tuple[int, Any, Any, float]] = []
    for sp in md.springs:
        entries.append((int(sp.child_body), sp.axis, sp.rest_pos, float(sp.stiffness)))
    for j in md.joints:
        if j.kind in _SPRING_KINDS and j.rest_pos is not None and float(j.stiffness) > 0.0:
            entries.append((int(j.child_body), j.axis, j.rest_pos, float(j.stiffness)))
    for child, axis, rest, k in entries:
        prim = md.primitive_for_body(child) if child >= 0 else None
        if prim is None or k <= 0.0:
            continue
        m = max(prim.resolved_mass_kg(), LC.INTROSPECT_MASS_FLOOR_KG)
        ax = _vec3(axis)
        n = float(np.linalg.norm(ax))
        if n <= 0.0:
            continue
        x0 = abs(float(np.dot(_vec3(prim.pos) - _vec3(rest), ax / n)))
        # Released from x0, gravity shifts the equilibrium by m g / k and the swing doubles that shift.
        x_max = x0 + 2.0 * m * g_mag / k
        a_max = max(a_max, k * x_max / m)
        v2_max = max(v2_max, k * x_max * x_max / m)
    return a_max, v2_max


def cfl_bound(md: Any, pref: Any, *, lag_frames: int = 1) -> Dict[str, Any]:
    """Dynamic CFL bound of a rigid scene.

    Per world and substep the device evaluates
    ``eta_w = max_b (|v_b| + |w_b| r_b + a_max (L + 1) T_f) dt / (gap + t_b / 2)``:
    a body may sweep at most the contact gap plus half of the thinnest feature it can meet per sub-substep, so its
    contact normal stays on the entry side. A frame's level is decided from the frame measured ``L`` frames earlier
    (the engine reads the previous frame's pinned-host copy while the current one runs: ``L = 1``), so the margin
    covers the velocity gained until the end of the decided frame, ``(L + 1) T_f`` with ``T_f`` the frame time.

    The contact gap is the free-fall sink of one substep plus the float32 position resolution of the authored scene,
    ``|g| dt^2 + eps_f32 L_scene``. ``K_max`` follows from the energy bound ``vhat^2 = v0^2 + 2 |g| H + k x_max^2 / m``
    (initial speeds including per-world overrides, scene drop height ``H``, linear spring energy); ``vhat_base`` is the
    same bound over the authored scene alone (the sweep bound of unsliced calls, see :func:`cfl_gap_gate`).

    Returns:
        Dict with ``gap_m``, ``vhat_m_s``, ``vhat_base_m_s``, ``a_max_m_s2``, ``a_term_m_s`` (``a_max (L + 1) T_f``), ``dt_s``, ``frame_time_s``,
        ``lag_frames``, ``k_max``, ``k0`` (initial factor), ``eta0`` with its authored part ``eta0_base`` and the
        per-world ``eta0_worlds`` of overridden worlds, ``eta_max``, ``min_feature_thickness_m``,
        ``scene_extent_m`` and, per world-0 body, ``body_radius_m`` and ``body_thickness_eff_m``.
    """
    dt = float(pref.substep_dt_s)
    spf = max(1, int(pref.substeps_per_frame))
    frame_time = spf * dt
    g_mag, up, _e1, _e2 = gravity_frame(md)
    extent = scene_extent(md)
    gap = g_mag * dt * dt + FLOAT32_EPS * extent
    bpw = max(_bodies_per_world(md), 1)
    radius = np.zeros(bpw, dtype=np.float64)
    thick_eff = np.full(bpw, math.inf, dtype=np.float64)
    out: Dict[str, Any] = {
        "gap_m": float(gap),
        "vhat_m_s": 0.0,
        "vhat_base_m_s": 0.0,
        "a_max_m_s2": float(g_mag),
        "a_term_m_s": float(g_mag * (lag_frames + 1) * frame_time),
        "dt_s": dt,
        "frame_time_s": frame_time,
        "lag_frames": int(lag_frames),
        "k_max": 1,
        "k0": 1,
        "eta0": 0.0,
        "eta0_base": 0.0,
        "eta0_worlds": {},
        "eta_max": 0.0,
        "min_feature_thickness_m": math.inf,
        "scene_extent_m": float(extent),
        "body_radius_m": radius.tolist(),
        "body_thickness_eff_m": thick_eff.tolist(),
    }
    dyn = _dynamic_bodies(md)
    if not dyn or dt <= 0.0:
        return out

    # Thinnest feature each body can meet: the thinner of the pair against every other finite primitive. Half-spaces
    # (planes) cannot be tunnelled through, so a body that meets only half-spaces has no sweep bound.
    thick_all = sorted((_thickness(p), i) for i, p in enumerate(md.primitives))
    for i, p in enumerate(md.primitives):
        if p.is_static or int(p.body_index) < 0:
            continue
        b = int(p.body_index)
        other = next((t for t, j in thick_all if j != i), math.inf)
        thick_eff[b] = min(_thickness(p), other) if math.isfinite(other) else math.inf
        radius[b] = float(np.linalg.norm(_half_extents(p)))

    a_spring, v2_spring = _spring_terms(md, g_mag)
    a_max = g_mag + a_spring
    a_term = a_max * float(lag_frames + 1) * frame_time

    # Initial speeds and heights: the authored scene, then every world's overrides on top of it
    speeds = {int(p.body_index): float(np.linalg.norm(_vec3(p.vel or (0.0, 0.0, 0.0)))) for p in dyn}
    by_body = {int(p.body_index): p for p in dyn}
    tops = [float(np.dot(_vec3(p.pos), up)) + _support_half(_half_extents(p), up) for p in dyn]
    bottoms = []
    for p in md.primitives:
        s = float(np.dot(_vec3(p.pos), up))
        bottoms.append(s if p.kind in HALF_SPACE_KINDS else s - _support_half(_half_extents(p), up))

    def _energy_speed(speed_list: List[float], top_list: List[float]) -> float:
        drop = max(0.0, max(top_list) - min(bottoms)) if (top_list and bottoms) else 0.0
        v0 = max(speed_list, default=0.0)
        return math.sqrt(v0 * v0 + 2.0 * g_mag * drop + v2_spring)

    vhat_base = _energy_speed(list(speeds.values()), tops)
    for b, ov in _override_entries(md):
        prim = by_body.get(b)
        if prim is None:
            continue
        if ov.get("vel") is not None:
            speeds[b] = max(speeds.get(b, 0.0), float(np.linalg.norm(_vec3(ov["vel"]))))
        if ov.get("pos") is not None:
            tops.append(float(np.dot(_vec3(ov["pos"]), up)) + _support_half(_half_extents(prim), up))
    vhat = _energy_speed(list(speeds.values()), tops)

    t_min = float(min(thick_eff[int(p.body_index)] for p in dyn))
    eta_max = (vhat + a_term) * dt / (gap + 0.5 * t_min) if math.isfinite(t_min) else 0.0
    k_max = cfl_level(eta_max)

    def _eta(v: float, b: int) -> float:
        t_b = float(thick_eff[b])
        return (v + a_term) * dt / (gap + 0.5 * t_b) if math.isfinite(t_b) else 0.0

    # Initial per-world ratios: authored speeds, replaced per body by the world's overrides
    authored = {int(p.body_index): float(np.linalg.norm(_vec3(p.vel or (0.0, 0.0, 0.0)))) for p in dyn}
    eta0_base = max((_eta(v, b) for b, v in authored.items()), default=0.0)
    eta0_worlds: Dict[int, float] = {}
    for w, bmap in sorted((md.world_initial_overrides or {}).items()):
        speeds_w = dict(authored)
        for b, ov in bmap.items():
            if int(b) in speeds_w and (ov or {}).get("vel") is not None:
                speeds_w[int(b)] = float(np.linalg.norm(_vec3(ov["vel"])))
        eta0_worlds[int(w)] = max((_eta(v, b) for b, v in speeds_w.items()), default=0.0)
    eta0 = max([eta0_base, *eta0_worlds.values()])
    out.update(
        {
            "vhat_m_s": float(vhat),
            "vhat_base_m_s": float(vhat_base),
            "a_max_m_s2": float(a_max),
            "a_term_m_s": float(a_term),
            "k_max": int(k_max),
            "k0": int(min(k_max, cfl_level(eta0))),
            "eta0": float(eta0),
            "eta0_base": float(eta0_base),
            "eta0_worlds": eta0_worlds,
            "eta_max": float(eta_max),
            "min_feature_thickness_m": t_min,
            "body_radius_m": radius.tolist(),
            "body_thickness_eff_m": thick_eff.tolist(),
        }
    )
    return out


def cfl_measured_eta(bound: Dict[str, Any], speed: float, thickness: float) -> float:
    """Mirror of the device sample (``rigid_device`` ``accumulate_eta``) of one body after a substep.

    ``(s + a_term) dt / (gap + t / 2)`` with ``s = |v| + |w| r`` and ``t`` the thinnest feature the body can meet
    (``0`` for a body that meets only half-spaces).
    """
    t = float(thickness)
    if not math.isfinite(t):
        return 0.0
    return (float(speed) + float(bound["a_term_m_s"])) * float(bound["dt_s"]) / (float(bound["gap_m"]) + 0.5 * t)


def cfl_frame_levels(bound: Dict[str, Any], frame_eta: Sequence[float]) -> List[int]:
    """Sub-cycling factor of each frame as the engine decides it (twin of the frame-boundary readback).

    ``frame_eta[i]`` is the largest ratio sampled during frame ``i``. The engine publishes frame ``f - 1`` at the
    boundary of frame ``f`` and reads the frame published ``L`` boundaries earlier, so frame ``f > L`` runs at
    ``clamp(cfl_level(frame_eta[f - L - 1]), 1, K_max)``; frames ``0..L`` run at ``k0``, whose ratio already
    carries the acceleration of ``(L + 1) T_f``. The sample of frame ``f - L - 1`` ends ``(L + 1) T_f`` before
    frame ``f`` ends, which the ``a_max (L + 1) T_f`` margin of every sample covers.
    """
    lag = int(bound["lag_frames"])
    k_max = int(bound["k_max"])
    out: List[int] = []
    for f in range(len(frame_eta)):
        if f <= lag:
            out.append(int(bound["k0"]))
        else:
            out.append(max(1, min(k_max, cfl_level(float(frame_eta[f - lag - 1])))))
    return out


# ---------------------------------------------------------------------------
# PGS iteration budget
# ---------------------------------------------------------------------------


def _box_inverse_inertia(m: float, h: np.ndarray) -> np.ndarray:
    """Inverse principal inertia of a solid box of half extents ``h``: ``I_x = m (h_y^2 + h_z^2) / 3``."""
    sq = h * h
    inertia = m * np.array([sq[1] + sq[2], sq[0] + sq[2], sq[0] + sq[1]]) / 3.0
    return 1.0 / np.maximum(inertia, _F64_EPS)


def chain_delassus(
    masses: Sequence[float], half_extents: Sequence[Sequence[float]], *, static_base: bool = True
) -> np.ndarray:
    """Normal-row Delassus matrix ``J M^-1 J^T`` of a vertical chain of boxes (bottom to top).

    Each interface, and the static support of the bottom body when ``static_base``, is a 4-point face manifold at
    the corners of the overlap rectangle; bodies use their real masses and box inertias.
    """
    n = len(masses)
    if n == 0:
        return np.zeros((0, 0))
    hs = [np.asarray(h, dtype=np.float64) for h in half_extents]
    normal = np.eye(3)[2]
    dof = RIGID_BODY_DOF
    ifaces: List[Tuple[int, int]] = ([(-1, 0)] if static_base else []) + [(i - 1, i) for i in range(1, n)]
    rows: List[np.ndarray] = []
    for lo, hi in ifaces:
        hx = hs[hi][0] if lo < 0 else min(hs[lo][0], hs[hi][0])
        hy = hs[hi][1] if lo < 0 else min(hs[lo][1], hs[hi][1])
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                row = np.zeros(dof * n)
                r_hi = np.array([sx * hx, sy * hy, -hs[hi][2]])
                row[dof * hi : dof * hi + 3] = normal
                row[dof * hi + 3 : dof * (hi + 1)] = np.cross(r_hi, normal)
                if lo >= 0:
                    r_lo = np.array([sx * hx, sy * hy, hs[lo][2]])
                    row[dof * lo : dof * lo + 3] = -normal
                    row[dof * lo + 3 : dof * (lo + 1)] = -np.cross(r_lo, normal)
                rows.append(row)
    if not rows:
        return np.zeros((0, 0))
    jac = np.asarray(rows)
    inv_m = np.concatenate(
        [
            np.concatenate([np.full(3, 1.0 / max(float(m), _F64_EPS)), _box_inverse_inertia(float(m), h)])
            for m, h in zip(masses, hs)
        ]
    )
    # Some BLAS builds flag spurious floating-point exceptions in matmul; the result is checked instead.
    with np.errstate(all="ignore"):
        delassus = (jac * inv_m) @ jac.T
    if not np.all(np.isfinite(delassus)):
        raise ValueError("chain_delassus: non-finite Delassus matrix")
    return delassus


def gs_energy_contraction(a: np.ndarray) -> float:
    """Worst-case energy contraction of one forward Gauss-Seidel sweep on ``A x = b`` (A symmetric PSD).

    The A-adjoint of a forward sweep is the backward sweep, so ``||T_f||_A^2 = rho(T_b T_f)``: every sweep reduces the
    impulse-error energy by at least this factor, whatever the (non-normal) transient. The null space of a redundant
    4-point manifold is invariant (eigenvalue 1) and excluded.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return 0.0
    d = np.diag(np.diag(a))
    lower = np.tril(a, -1)
    upper = np.triu(a, 1)
    with np.errstate(all="ignore"):
        t_f = -np.linalg.solve(d + lower, upper)
        t_b = -np.linalg.solve(d + upper, lower)
        ev = np.abs(np.linalg.eigvals(t_b @ t_f))
    ev = ev[np.isfinite(ev)]
    tol = math.sqrt(_F64_EPS) * max(1.0, float(ev.max(initial=0.0)))
    keep = ev[np.abs(ev - 1.0) > tol]
    return float(keep.max(initial=0.0))


def gs_iterations(rho: float, eps: float) -> int:
    """Sweeps reducing the error energy by ``eps``: ``ceil(ln eps / ln rho)`` (``1`` for an exact sweep)."""
    if rho <= 0.0:
        return 1
    rho = min(float(rho), 1.0 - _F64_EPS)
    return max(1, int(math.ceil(math.log(float(eps)) / math.log(rho))))


def nesterov_iterations(rho: float, eps: float) -> int:
    """Accelerated sweeps: contraction ``1 - sqrt(1 - rho)`` per sweep (momentum with restart)."""
    if rho <= 0.0:
        return 1
    return gs_iterations(1.0 - math.sqrt(max(0.0, 1.0 - float(rho))), eps)


def k_floor(eps: float) -> int:
    """Iteration floor: GS sweeps of the elementary stacked contact, two identical cubes on a static support.

    A single body on the ground converges faster and every longer chain or mass ratio slower, so any scene with a
    stacked contact needs at least this many sweeps.
    """
    unit = (0.5, 0.5, 0.5)
    return gs_iterations(gs_energy_contraction(chain_delassus([1.0, 1.0], [unit, unit], static_base=True)), eps)


def joint_tree_depth(md: Any) -> int:
    """Bodies on the longest root-to-leaf path of the native joint forest (``0`` without joints)."""
    parent: Dict[int, int] = {}
    for j in md.joints:
        if j.kind in _JOINT_NATIVE_KINDS and int(j.child_body) >= 0:
            parent[int(j.child_body)] = int(j.parent_body)
    best = 0
    for child in parent:
        depth = 0
        node = child
        seen = set()
        while node >= 0 and node not in seen:
            seen.add(node)
            depth += 1
            node = parent.get(node, -1)
        best = max(best, depth)
    return best


def support_chain(md: Any) -> Dict[str, Any]:
    """Longest support chain of the scene's dynamic bodies (world 0).

    Candidates: the longest bottom-to-top sequence of bodies with overlapping footprints, the pile layer count
    ``ceil(sum V_dyn / (A_container h_body))`` and the deepest articulated path. Returns the chain's masses and half
    extents (bottom to top; the median body repeated when a pile or articulation sets the length), its length,
    mass ratio, static-base flag and the median body height.
    """
    g_mag, up, e1, e2 = gravity_frame(md)
    depth = joint_tree_depth(md)
    dyn = [p for p in _dynamic_bodies(md) if not p.is_kinematic]
    if not dyn:
        return {
            "length": 0,
            "masses": [],
            "half_extents": [],
            "mass_ratio": 1.0,
            "static_base": False,
            "body_height_m": 0.0,
            "pile_layers": 0,
            "joint_depth": depth,
        }
    masses = np.array([max(p.resolved_mass_kg(), LC.INTROSPECT_MASS_FLOOR_KG) for p in dyn])
    halves = np.array([_half_extents(p) for p in dyn])
    pos = np.array([_vec3(p.pos) for p in dyn])
    # Elementwise projections (no BLAS: some builds flag spurious floating-point exceptions in matmul)
    s = np.sum(pos * up, axis=1)
    c1 = np.sum(pos * e1, axis=1)
    c2 = np.sum(pos * e2, axis=1)
    f1 = np.sum(halves * np.abs(e1), axis=1)
    f2 = np.sum(halves * np.abs(e2), axis=1)
    h_body = float(np.median(2.0 * np.sum(halves * np.abs(up), axis=1)))

    n = len(dyn)
    order = np.argsort(s, kind="stable")
    best = np.ones(n, dtype=np.int64)
    prev = np.full(n, -1, dtype=np.int64)
    if g_mag > 0.0:
        for k_i in range(1, n):
            i = order[k_i]
            cand = order[:k_i]
            ok = (
                (s[cand] < s[i])
                & (np.abs(c1[cand] - c1[i]) < f1[cand] + f1[i])
                & (np.abs(c2[cand] - c2[i]) < f2[cand] + f2[i])
            )
            if np.any(ok):
                sel = cand[ok]
                j = int(sel[int(np.argmax(best[sel]))])
                best[i] = best[j] + 1
                prev[i] = j
    path: List[int] = []
    node = int(np.argmax(best))
    while node >= 0:
        path.append(node)
        node = int(prev[node])
    path.reverse()

    # Pile layers inside the widest static container (else inside the bodies' own footprint)
    area = 0.0
    for p in md.primitives:
        if p.is_static and p.kind == "open_box":
            inner = 0.5 * np.asarray((p.dims or {}).get("inner_size_m", p.char_extents()), dtype=np.float64)
            area = max(area, 4.0 * _support_half(inner, e1) * _support_half(inner, e2))
    if area <= 0.0:
        area = float((np.max(c1 + f1) - np.min(c1 - f1)) * (np.max(c2 + f2) - np.min(c2 - f2)))
    volume = float(np.sum(np.prod(2.0 * halves, axis=1)))
    layers = 1
    if g_mag > 0.0 and area * h_body > 0.0:
        ratio = volume / (area * h_body)
        # Exact multiples (a full rectangular pile) must not round up through float noise
        layers = max(1, int(math.ceil(ratio * (1.0 - FLOAT32_EPS))))
    path_len = len(path) if g_mag > 0.0 else 1
    length = max(path_len, layers, depth)
    if length == path_len:
        chain_m = masses[path[:length]].tolist()
        chain_h = halves[path[:length]].tolist()
    else:
        med = int(np.argsort(masses, kind="stable")[n // 2])
        chain_m = [float(masses[med])] * length
        chain_h = [halves[med].tolist()] * length
    ratio = float(max(chain_m) / max(min(chain_m), LC.INTROSPECT_MASS_FLOOR_KG))
    return {
        "length": int(length),
        "masses": [float(m) for m in chain_m],
        "half_extents": [[float(x) for x in h] for h in chain_h],
        "mass_ratio": ratio,
        "static_base": bool(g_mag > 0.0),
        "body_height_m": h_body,
        "pile_layers": int(layers),
        "joint_depth": int(depth),
    }


def pgs_iteration_budget(
    md: Any,
    pref: Any,
    *,
    num_worlds: int,
    nesterov_supported: bool,
    chain: Optional[Dict[str, Any]] = None,
    contact_warmstart: bool = False,
) -> Dict[str, Any]:
    """PGS iterations from the Gauss-Seidel contraction of the scene's longest support chain.

    ``eps = pref.conservation_tol``; ``k_GS = ceil(ln eps / ln rho)`` and ``k_N = ceil(ln eps / ln(1 - sqrt(1 - rho)))``
    with ``rho`` the GS energy contraction of the chain's 4-point-manifold Delassus matrix. Every step solves its chain
    from a cold start (no contact warm start: impulses carried over a resting stack's contact changes feed energy
    into it), so the budget is not amortised over steps:

    - ``k_GS <= K_floor``: the floor (exactly the legacy count for two-body manifolds);
    - otherwise ``k = k_N`` when Nesterov momentum is usable (CUDA: the shared-memory Gauss-Seidel kernel, and the
      edge-coloured global-memory sweep of free-body worlds whose rows exceed the shared-memory budget, both with
      gradient restart), else ``k = k_GS``;

    ``iterations = max(K_floor, ceil(max(K_floor, k) s))`` with ``s = pref.iteration_scale``.

    Without momentum (CPU, the parallel Jacobi mode, or articulated worlds beyond the shared-memory budget, whose
    portable sweep carries no momentum) the plain count ``k_GS`` is used uncapped: a stiff chain then costs its full
    contraction count (thousands of sweeps for a mass ratio of 10^3), reported as ``momentum_unavailable``; the
    tolerance and ``iteration_scale`` are the user's levers on that cost.

    ``contact_warmstart=True`` (opt-in, off by default) restores the amortised single-world variant: warm-started
    contacts converge the chain over ``N_a = sqrt(2 h / |g|) / dt`` steps (the time a body falls its own height),
    ``k = ceil(k_GS / N_a)`` with momentum only if that still exceeds the floor.
    """
    eps = float(pref.conservation_tol)
    kf = k_floor(eps)
    ch = chain if chain is not None else support_chain(md)
    rho = 0.0
    if ch["length"] > 0:
        rho = gs_energy_contraction(chain_delassus(ch["masses"], ch["half_extents"], static_base=ch["static_base"]))
    k_gs = gs_iterations(rho, eps)
    k_n = nesterov_iterations(rho, eps)
    g_mag = gravity_frame(md)[0]
    dt = float(pref.substep_dt_s)
    warm = False
    nesterov = False
    amort = 1.0
    if k_gs <= kf:
        k_eff = kf
    elif contact_warmstart and int(num_worlds) <= 1:
        warm = True
        if g_mag > 0.0 and dt > 0.0 and ch["body_height_m"] > 0.0:
            amort = max(1.0, math.sqrt(2.0 * ch["body_height_m"] / g_mag) / dt)
        k_eff = int(math.ceil(k_gs / amort))
        nesterov = bool(nesterov_supported) and k_eff > kf
        if nesterov:
            k_eff = int(math.ceil(k_n / amort))
    else:
        nesterov = bool(nesterov_supported)
        k_eff = k_n if nesterov else k_gs
    base = max(kf, int(k_eff))
    iterations = max(kf, int(math.ceil(base * float(pref.iteration_scale))))
    return {
        "iterations": int(iterations),
        "k_floor": int(kf),
        "k_gs": int(k_gs),
        "k_nesterov": int(k_n),
        "rho": float(rho),
        "contact_warmstart": bool(warm),
        "nesterov_momentum": bool(nesterov),
        "momentum_unavailable": bool(k_gs > kf and not nesterov and not warm),
        "amortization_steps": float(amort),
        "chain_length": int(ch["length"]),
        "chain_mass_ratio": float(ch["mass_ratio"]),
    }


# ---------------------------------------------------------------------------
# Constraint-row arithmetic
# ---------------------------------------------------------------------------


def support_degree(n_pieces: int, expected_degree: int = ISOSTATIC_DEGREE) -> int:
    """Contact neighbours of a collision piece: isostatic coordination, bounded by the scene's expected contact degree
    and by the pieces present (the others plus the static support)."""
    return int(max(1, min(ISOSTATIC_DEGREE, int(expected_degree), int(n_pieces))))


def dynamic_shape_pieces(md: Any) -> Tuple[int, int]:
    """``(convex, mesh)`` collision pieces of one world's dynamic bodies.

    Contact manifolds form between collision shapes, not bodies: a compound counts its sub-shapes, an open box its
    floor and walls, and a triangle mesh (also the meshed hollow cylinder) is one mesh piece.
    """
    convex = 0
    mesh = 0
    for p in _dynamic_bodies(md):
        subs = (p.dims or {}).get("sub_shapes")
        if p.kind in ("mesh", "hollow_cylinder"):
            mesh += 1
        elif p.kind == "open_box":
            convex += OPEN_BOX_PIECES
        elif isinstance(subs, (list, tuple)) and subs:
            convex += len(subs)
        else:
            convex += 1
    return convex, mesh


def contacts_per_world(
    n_pieces: int,
    expected_degree: int = ISOSTATIC_DEGREE,
    *,
    mesh_pieces: int = 0,
    mesh_pair_contacts: int = FACE_MANIFOLD_POINTS,
) -> int:
    """Contacts of one world: ``z / 2`` shared manifolds per dynamic collision piece plus one static support manifold.

    A convex pair touches in a face manifold of ``FACE_MANIFOLD_POINTS`` contacts; a pair with a mesh piece keeps at
    most ``mesh_pair_contacts`` (the narrow phase's reduction cap). ``n_pieces`` counts the convex pieces.
    """
    n_convex = max(0, int(n_pieces))
    n_mesh = max(0, int(mesh_pieces))
    z = support_degree(n_convex + n_mesh, expected_degree)
    shared = (FACE_MANIFOLD_POINTS * n_convex + max(1, int(mesh_pair_contacts)) * n_mesh) * z // CHAIN_DEGREE
    return int(shared + FACE_MANIFOLD_POINTS)


def free_body_rows_needed(
    n_pieces: int,
    expected_degree: int = ISOSTATIC_DEGREE,
    *,
    mesh_pieces: int = 0,
    mesh_pair_contacts: int = FACE_MANIFOLD_POINTS,
) -> int:
    """Free-body rows of one world: 3 per contact of the physical estimate :func:`contacts_per_world`.

    The rows follow the scene's contacts only: a request for a larger (or smaller) global contact buffer changes
    neither the per-world rows nor the shared memory of the sweep.
    """
    return int(
        ROWS_PER_CONTACT
        * contacts_per_world(
            n_pieces, expected_degree, mesh_pieces=mesh_pieces, mesh_pair_contacts=mesh_pair_contacts
        )
    )


def grown_free_body_rows(demand_rows: int, current_rows: int, growth: float) -> int:
    """Free-body rows after a world requested ``demand_rows`` beyond the current rows: geometric growth past the
    larger of the two (dynamic resize; the step that overflowed is reported)."""
    base = max(int(demand_rows), int(current_rows))
    return int(max(int(current_rows) + 1, math.ceil(base * float(growth))))


def articulation_rows_needed(md: Any, *, limits_enabled: bool, friction_enabled: bool) -> int:
    """Dense (articulated) rows of one world: 2 per limited DOF, 1 per friction DOF and 3 per contact on a link.

    Each articulated link carries a support manifold and a chain-neighbour manifold (``CHAIN_DEGREE / 2 + 1`` face
    manifolds of ``FACE_MANIFOLD_POINTS`` contacts).
    """
    native = [j for j in md.joints if j.kind in _JOINT_NATIVE_KINDS]
    limited = sum(1 for j in native if j.limits is not None) if limits_enabled else 0
    friction = sum(1 for j in native if float(j.frictionloss) > 0.0) if friction_enabled else 0
    links = len({int(j.child_body) for j in native if int(j.child_body) >= 0})
    manifolds = CHAIN_DEGREE // 2 + 1
    contact_rows = ROWS_PER_CONTACT * FACE_MANIFOLD_POINTS * manifolds * links
    return int(max(1, CHAIN_DEGREE * limited + friction + contact_rows))


def smem_rows_cap(shared_bytes: int, fixed_bytes: int) -> int:
    """Free-body rows fitting beside the fixed shared-memory footprint (one float32 per row)."""
    return int(max(0, (int(shared_bytes) - int(fixed_bytes)) // FLOAT32_BYTES))


def edge_colors_shannon(max_degree: int) -> int:
    """Colours of an edge colouring of the contact multigraph: Shannon's bound ``floor(3 Delta / 2)``."""
    return int(max(1, (3 * max(1, int(max_degree))) // 2))


# ---------------------------------------------------------------------------
# World / island pruning
# ---------------------------------------------------------------------------


def quiescence_thresholds(md: Any, pref: Any) -> Dict[str, Any]:
    """Quiet speed and persistence of the pruning state machine.

    A body is quiet when its surface speed ``|v| + |w| r_b`` stays below ``v_q = |g| dt`` (the speed one substep of free
    fall adds: resting-contact noise) for a whole frame, during ``N_q = ceil(2 / substeps_per_frame) + 1`` consecutive
    frames (at least two quiet substeps beyond the frame in which it settled).
    """
    g_mag = gravity_frame(md)[0]
    dt = float(pref.substep_dt_s)
    spf = max(1, int(pref.substeps_per_frame))
    return {
        "v_quiet_m_s": float(g_mag * dt),
        "quiet_frames": int(math.ceil(2.0 / spf)) + 1,
        "frame_substeps": int(spf),
    }


def label_rounds(bodies_per_world: int) -> int:
    """Hook-and-shortcut rounds labelling the contact islands of a world: ``ceil(log2 n) + 2``."""
    return int(math.ceil(math.log2(max(2, int(bodies_per_world))))) + CHAIN_DEGREE


def label_islands_reference(n_bodies: int, edges: Sequence[Tuple[int, int]], rounds: int) -> np.ndarray:
    """Reference of the device island labelling (deterministic double-buffered FastSV hooking).

    Per round, from the labels ``f`` and grandparents ``gf = f[f]``: ``f' = min(f, gf)``; for every contact edge
    ``(u, v)``, in both directions, ``f'[f[u]] = min(f'[f[u]], gf[v])`` and ``f'[u] = min(f'[u], gf[v])``. Only min
    reductions write ``f'``, so the labels do not depend on the edge order even before convergence.
    """
    f = np.arange(int(n_bodies), dtype=np.int64)
    e = np.asarray(list(edges), dtype=np.int64).reshape(-1, 2)
    for _ in range(int(rounds)):
        gf = f[f]
        nxt = np.minimum(f, gf)
        if len(e):
            for a, b in ((e[:, 0], e[:, 1]), (e[:, 1], e[:, 0])):
                np.minimum.at(nxt, f[a], gf[b])
                np.minimum.at(nxt, a, gf[b])
        f = nxt
    return f


# ---------------------------------------------------------------------------
# Joint-limit restitution
# ---------------------------------------------------------------------------


def joint_limit_restitution_threshold(md: Any, dt: float) -> float:
    """Closing-speed threshold of restitutive limits: the speed gravity adds in one substep.

    Prismatic DOFs use ``|g| dt`` [m/s]; revolute DOFs ``|g| dt / l`` [rad/s] with ``l`` the anchor-to-centre lever (no
    gravity torque about a centred axis). The smallest threshold over restitutive limited joints is returned
    (``0`` in zero gravity or without restitutive limits).
    """
    g_mag = gravity_frame(md)[0]
    best = math.inf
    for j in md.joints:
        if j.limits is None or float(j.restitution) <= 0.0:
            continue
        thr = g_mag * float(dt)
        if j.kind == "revolute":
            prim = md.primitive_for_body(int(j.child_body))
            lever = float(np.linalg.norm(_vec3(prim.pos) - _vec3(j.anchor))) if prim is not None else 0.0
            thr = thr / lever if lever > 0.0 else 0.0
        best = min(best, thr)
    return 0.0 if not math.isfinite(best) else float(best)


def joint_limit_rebound(
    restitution: float,
    incident: float,
    phi: float,
    dt: float,
    threshold: float,
    *,
    start_rate: Optional[float] = None,
    carry: float = 0.0,
    slop: float = 0.0,
) -> Tuple[bool, float, float]:
    """NumPy mirror of the device rule ``joint_limit_rebound`` (Steel kernels) for one restitutive limit row.

    A limit row enforces ``J v - target >= w`` with the speculative floor ``w = -bias`` (``bias = phi / dt`` when
    separated, ``beta phi / dt`` when violated). ``incident = u = J v_hat - target`` is the step's unconstrained
    rate (negative when closing) and ``start_rate = v0`` the rate entering the step (default ``u``: no free
    acceleration, ``a dt = u - v0``). Returns ``(applies, floor, rebound)``; when ``applies`` the row's floor
    becomes ``max(floor, -bias)``, so the rebound never crosses the bound and a violated row keeps its position
    correction.

    Symplectic Euler moves a row by its step rate, the mean of the motion over the step (the velocity at the step's
    middle). A row that touches its bound or reaches it this step meets it at ``tau = phi / (|u| dt)`` of the step,
    with velocity ``V_c = v0 + a dt (tau + 1/2)``, and rebounds only when ``V_c < -threshold`` (a resting row sees
    ``|V_c| = |a| dt / 2``). After the impact the row moves at ``-e V_c + a (t - t_c)``:

    - it lands at the end-of-step gap ``(1 - tau) dt (-e V_c + a dt (1 - tau) / 2)`` (floor: that gap less ``phi``,
      over ``dt``), and
    - returns the post-impact velocity at the landing step's middle, ``rebound = -e V_c + a dt (1/2 - tau)``; after the
      solve :func:`joint_limit_rebound_carry` keeps the part of it the landing step did not reach, and the next step
      adds that jump to its unconstrained rate (floor ``incident + carry``).

    End-of-step positions and rates then follow the exact bounce (no phase lead from turning a step early, apex
    ratio ``e^2`` under gravity, an elastic bounce keeps its height and an inelastic series comes to rest).
    """
    if carry > 0.0:
        return True, float(incident) + float(carry), 0.0
    e = min(max(float(restitution), 0.0), 1.0)
    u = float(incident)
    if e <= 0.0 or u >= 0.0:
        return False, 0.0, 0.0
    if not (phi <= slop or phi + dt * u <= slop):
        return False, 0.0, 0.0
    a_dt = 0.0 if start_rate is None else u - float(start_rate)
    tau = min(float(phi) / (-u * float(dt)), 1.0) if phi > 0.0 else 0.0
    impact = u - a_dt + a_dt * (tau + 0.5)
    if impact >= -float(threshold):
        return False, 0.0, 0.0
    rebound = -e * impact + a_dt * (0.5 - tau)
    gap_end = max(0.0, (1.0 - tau) * float(dt) * (-e * impact + 0.5 * a_dt * (1.0 - tau)))
    return True, (gap_end - max(float(phi), 0.0)) / float(dt), rebound


def joint_limit_rebound_carry(rebound: float, solved_rate: float) -> float:
    """Velocity jump an impact step still owes its row after the solve: ``max(0, rebound - (J v - target))``
    (mirror of ``finish_joint_limit_rebound_carry``; zero when the step recorded no rebound)."""
    if rebound <= 0.0:
        return 0.0
    return float(max(0.0, float(rebound) - float(solved_rate)))


def joint_limit_rebound_rhs(
    restitution: float,
    incident: float,
    phi: float,
    dt: float,
    threshold: float,
    rhs: float,
    *,
    start_rate: Optional[float] = None,
    carry: float = 0.0,
    slop: float = 0.0,
) -> Tuple[float, float]:
    """Right-hand side of a restitutive limit row after the rebound rule (``J v + rhs >= 0``, limit target zero).

    ``rhs`` is the row's bias before the rule (``phi / dt`` or ``beta phi / dt``); returns ``(rhs', rebound)``
    with ``rhs' = min(rhs, -floor)`` when :func:`joint_limit_rebound` applies.
    """
    applies, floor, rebound = joint_limit_rebound(
        restitution, incident, phi, dt, threshold, start_rate=start_rate, carry=carry, slop=slop
    )
    if not applies:
        return float(rhs), rebound
    return float(min(float(rhs), -floor)), rebound
