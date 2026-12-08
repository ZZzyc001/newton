# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""On-demand Agent exports of a :class:`WillSimEngine` run (pure NumPy; no Warp import).

:class:`ExportOptions` switches every export on separately, each with its own sampling rate; all are off by default and
then the engine never builds a sample (no host read, no synchronization, no hot-path work). When at least one export is
due, the engine reads one :class:`FrameSample` at the end of an ``engine.step`` call (frame boundary) and the
:class:`ExportRecorder` updates:

- ``event_timeline``: time-ordered events with entity and value: ``first_contact`` / ``separation`` of a body (its
  non-gravitational acceleration crosses ``g / 2``, the midpoint between free fall and full support; contact records are
  used where the backend reports them), ``slide_start`` (a loaded body's horizontal speed rises through ``g dt``, the
  speed one sampling interval of gravity gives), ``overflow`` (the first liquid / granular particle outside the inner
  volume of the container it started in) and ``comes_to_rest`` (every speed below ``g dt`` for two samples after motion);
- ``dynamics_curves``: per body position, speed, angular speed and the support / lateral components of its
  non-gravitational force ``m (dv/dt - g)``; per deformable the peak edge strain and mean speed; per continuum the centre
  of mass, active volume ``sum m_p / rho_0``, height quantiles and peak speed; summaries (min, max, final, time of max);
- ``spatial_hotspots``: the largest penetration (contact records), edge strain, contact slip speed and particle stress
  over the run, each with its position, entity and time; ``time_breakdown_ms``: the engine's stage timers (profiling
  syncs are enabled only with this export);
- ``trajectory_4d``: body poses, deformable vertices and a fixed subset of continuum particles per frame, in memory and
  as one ``.npz`` (SimRender input).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = ["ExportOptions", "ExportRecorder", "FrameSample"]


@dataclass
class ExportOptions:
    """Per-export switches and sampling rates [Hz] (``0``: every engine step call). All exports are off by default."""

    event_timeline: bool = False
    dynamics_curves: bool = False
    spatial_hotspots: bool = False
    time_breakdown: bool = False
    trajectory_4d: bool = False
    event_hz: float = 0.0
    curves_hz: float = 0.0
    hotspots_hz: float = 0.0
    trajectory_hz: float = 0.0
    trajectory_max_particles: int = 0
    """Continuum particles kept per frame in ``trajectory_4d`` (``0``: all)."""

    @property
    def any_sampled(self) -> bool:
        return bool(self.event_timeline or self.dynamics_curves or self.spatial_hotspots or self.trajectory_4d)

    @property
    def any_enabled(self) -> bool:
        return self.any_sampled or bool(self.time_breakdown)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FrameSample:
    """Host-side frame of the engine state (built only when an export is due)."""

    t: float
    gravity: np.ndarray
    body_q: Optional[np.ndarray] = None
    body_qd: Optional[np.ndarray] = None
    body_mass: Optional[np.ndarray] = None
    particle_q: Optional[np.ndarray] = None
    particle_qd: Optional[np.ndarray] = None
    particle_mass: Optional[np.ndarray] = None
    particle_active: Optional[np.ndarray] = None
    particle_stress_norm: Optional[np.ndarray] = None
    contacts: Optional[List[Dict[str, Any]]] = None
    deformables: List[Tuple[str, int, int, Optional[np.ndarray]]] = field(default_factory=list)
    continua: List[Tuple[str, int, int, float, Optional[Tuple[np.ndarray, np.ndarray]]]] = field(default_factory=list)


def _due(t: float, last: Optional[float], hz: float) -> bool:
    return last is None or hz <= 0.0 or t - last >= 1.0 / hz - 1.0e-12


class ExportRecorder:
    """Incremental exports from successive :class:`FrameSample` (see the module docstring)."""

    def __init__(self, options: ExportOptions):
        self.options = options
        self.events: List[Dict[str, Any]] = []
        self.curves: Dict[str, Any] = {"t": [], "bodies": {}, "deformables": {}, "continua": {}}
        self.hotspots: Dict[str, Dict[str, Any]] = {}
        self.frames: List[Dict[str, np.ndarray]] = []
        self.samples = 0
        self._last: Dict[str, Optional[float]] = {"events": None, "curves": None, "hotspots": None, "trajectory": None}
        self._prev: Optional[FrameSample] = None
        self._loaded: Dict[str, bool] = {}
        self._sliding: Dict[str, bool] = {}
        self._overflowed: Dict[str, bool] = {}
        self._rest_count = 0
        self._moved = False
        self._at_rest = False
        self._rest_lengths: Dict[str, np.ndarray] = {}
        self._fluid_subset: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ scheduling
    def due(self, t: float) -> bool:
        o = self.options
        return (
            (o.event_timeline and _due(t, self._last["events"], o.event_hz))
            or (o.dynamics_curves and _due(t, self._last["curves"], o.curves_hz))
            or (o.spatial_hotspots and _due(t, self._last["hotspots"], o.hotspots_hz))
            or (o.trajectory_4d and _due(t, self._last["trajectory"], o.trajectory_hz))
        )

    # ------------------------------------------------------------------ helpers
    def _body_kinematics(self, s: FrameSample):
        """Per body: speed, angular speed, horizontal speed and non-gravitational force (support, lateral)."""
        out = {}
        if s.body_q is None or s.body_qd is None or len(s.body_q) == 0:
            return out
        g = np.asarray(s.gravity, dtype=np.float64)
        g_mag = float(np.linalg.norm(g))
        up = -g / g_mag if g_mag > 0.0 else np.array([0.0, 0.0, 1.0])
        prev = self._prev
        for b in range(len(s.body_q)):
            v = np.asarray(s.body_qd[b, :3], dtype=np.float64)
            w = np.asarray(s.body_qd[b, 3:6], dtype=np.float64)
            a_ng = np.zeros(3)
            if prev is not None and prev.body_qd is not None and len(prev.body_qd) == len(s.body_qd) and s.t > prev.t:
                a_ng = (v - np.asarray(prev.body_qd[b, :3], dtype=np.float64)) / (s.t - prev.t) - g
            m = float(s.body_mass[b]) if s.body_mass is not None and b < len(s.body_mass) else 0.0
            f = m * a_ng
            support = float(np.dot(f, up))
            lateral = float(np.linalg.norm(f - support * up))
            horiz = float(np.linalg.norm(v - np.dot(v, up) * up))
            out[f"body[{b}]"] = {
                "pos": np.asarray(s.body_q[b, :3], dtype=np.float64), "speed": float(np.linalg.norm(v)),
                "angular_speed": float(np.linalg.norm(w)), "horizontal_speed": horiz, "support_N": support,
                "lateral_N": lateral, "a_ng": float(np.linalg.norm(a_ng)), "g": g_mag,
            }
        return out

    def _contact_bodies(self, s: FrameSample) -> Optional[set]:
        if s.contacts is None:
            return None
        bodies = set()
        for c in s.contacts:
            if float(c.get("normal_force_N", 0.0)) > 0.0:
                for key in ("body_a", "body_b"):
                    b = int(c.get(key, -1))
                    if b >= 0:
                        bodies.add(f"body[{b}]")
        return bodies

    def _continuum_points(self, s: FrameSample, s0: int, e0: int):
        if s.particle_q is None or e0 <= s0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        idx = np.arange(s0, e0)
        if s.particle_active is not None:
            idx = idx[s.particle_active[s0:e0]]
        q = np.asarray(s.particle_q[idx], dtype=np.float64)
        qd = np.asarray(s.particle_qd[idx], dtype=np.float64) if s.particle_qd is not None else np.zeros_like(q)
        m = np.asarray(s.particle_mass[idx], dtype=np.float64) if s.particle_mass is not None else np.zeros(len(idx))
        fin = np.all(np.isfinite(q), axis=1)
        return q[fin], qd[fin], m[fin]

    def _edge_strain(self, name: str, q: np.ndarray, tris: Optional[np.ndarray]):
        if tris is None or len(tris) == 0:
            return None
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
        e = np.unique(np.sort(e, axis=1), axis=0)
        lengths = np.linalg.norm(q[e[:, 0]] - q[e[:, 1]], axis=1)
        rest = self._rest_lengths.setdefault(name, lengths.copy())
        strain = lengths / np.maximum(rest, 1.0e-12) - 1.0
        k = int(np.argmax(strain))
        return float(strain[k]), 0.5 * (q[e[k, 0]] + q[e[k, 1]])

    def _hot(self, key: str, value: float, pos, entity: str, t: float):
        cur = self.hotspots.get(key)
        if cur is None or value > cur["value"]:
            self.hotspots[key] = {"value": float(value), "pos": [float(x) for x in np.asarray(pos).ravel()[:3]],
                                  "entity": entity, "t_s": float(t)}

    # ------------------------------------------------------------------ update
    def observe(self, s: FrameSample) -> None:
        o = self.options
        t = float(s.t)
        self.samples += 1
        kin = self._body_kinematics(s)
        g_mag = float(np.linalg.norm(np.asarray(s.gravity, dtype=np.float64)))
        dt_s = (t - self._prev.t) if self._prev is not None and t > self._prev.t else 0.0
        v_rest = g_mag * dt_s
        contact_bodies = self._contact_bodies(s)

        if o.event_timeline and _due(t, self._last["events"], o.event_hz):
            self._last["events"] = t
            for name, k in kin.items():
                loaded = (name in contact_bodies) if contact_bodies is not None else (self._prev is not None and k["a_ng"] > 0.5 * k["g"])
                was = self._loaded.get(name)
                if loaded and not was:
                    self.events.append({"t_s": t, "event": "first_contact" if was is None or not any(
                        e["entity"] == name and e["event"] == "first_contact" for e in self.events) else "contact",
                        "entity": name, "metric": "support_N", "value": k["support_N"]})
                elif was and not loaded:
                    self.events.append({"t_s": t, "event": "separation", "entity": name, "metric": "a_ng_m_s2", "value": k["a_ng"]})
                self._loaded[name] = bool(loaded)
                sliding = bool(loaded and dt_s > 0.0 and k["horizontal_speed"] > v_rest)
                if sliding and not self._sliding.get(name, False):
                    self.events.append({"t_s": t, "event": "slide_start", "entity": name, "metric": "horizontal_speed_m_s",
                                        "value": k["horizontal_speed"]})
                self._sliding[name] = sliding
            for name, s0, e0, rho, cavity in s.continua:
                if cavity is None or self._overflowed.get(name):
                    continue
                q, _qd, _m = self._continuum_points(s, s0, e0)
                if len(q) == 0:
                    continue
                lo, hi = cavity
                out = np.any((q[:, :2] < lo[:2]) | (q[:, :2] > hi[:2]), axis=1) & (q[:, 2] < hi[2])
                out |= q[:, 2] < lo[2]
                if np.any(out):
                    self._overflowed[name] = True
                    self.events.append({"t_s": t, "event": "overflow", "entity": name, "metric": "escaped_fraction",
                                        "value": float(np.mean(out))})
            speeds = [k["speed"] for k in kin.values()]
            if s.particle_qd is not None and len(s.particle_qd):
                act = s.particle_active if s.particle_active is not None else np.ones(len(s.particle_qd), dtype=bool)
                pq = np.asarray(s.particle_qd[act], dtype=np.float64)
                if len(pq):
                    speeds.append(float(np.max(np.linalg.norm(pq, axis=1))))
            if speeds and dt_s > 0.0:
                vmax = max(speeds)
                if vmax >= v_rest:
                    self._moved, self._rest_count, self._at_rest = True, 0, False
                else:
                    self._rest_count += 1
                    if self._moved and self._rest_count >= 2 and not self._at_rest:
                        self._at_rest = True
                        self.events.append({"t_s": t, "event": "comes_to_rest", "entity": "scene", "metric": "max_speed_m_s",
                                            "value": vmax})

        if o.dynamics_curves and _due(t, self._last["curves"], o.curves_hz):
            self._last["curves"] = t
            self.curves["t"].append(t)
            for name, k in kin.items():
                c = self.curves["bodies"].setdefault(name, {"pos": [], "speed": [], "angular_speed": [], "support_N": [], "lateral_N": []})
                c["pos"].append([float(x) for x in k["pos"]])
                for key in ("speed", "angular_speed", "support_N", "lateral_N"):
                    c[key].append(float(k[key]))
            for name, s0, e0, tris in s.deformables:
                if s.particle_q is None:
                    continue
                q = np.asarray(s.particle_q[s0:e0], dtype=np.float64)
                local = None if tris is None else tris
                es = self._edge_strain(name, q, local)
                c = self.curves["deformables"].setdefault(name, {"max_edge_strain": [], "mean_speed": []})
                c["max_edge_strain"].append(None if es is None else es[0])
                qd = s.particle_qd[s0:e0] if s.particle_qd is not None else np.zeros_like(q)
                c["mean_speed"].append(float(np.mean(np.linalg.norm(qd, axis=1))) if len(qd) else 0.0)
            for name, s0, e0, rho, _cav in s.continua:
                q, qd, m = self._continuum_points(s, s0, e0)
                c = self.curves["continua"].setdefault(name, {"com": [], "volume_m3": [], "z_p05": [], "z_p50": [], "z_p95": [], "max_speed": []})
                if len(q) == 0:
                    for key in c:
                        c[key].append(None)
                    continue
                w = m if np.sum(m) > 0.0 else np.ones(len(q))
                c["com"].append([float(x) for x in np.average(q, axis=0, weights=w)])
                c["volume_m3"].append(float(np.sum(m) / rho) if rho > 0.0 else None)
                for key, qq in (("z_p05", 5), ("z_p50", 50), ("z_p95", 95)):
                    c[key].append(float(np.percentile(q[:, 2], qq)))
                c["max_speed"].append(float(np.max(np.linalg.norm(qd, axis=1))) if len(qd) else 0.0)

        if o.spatial_hotspots and _due(t, self._last["hotspots"], o.hotspots_hz):
            self._last["hotspots"] = t
            for c in s.contacts or []:
                depth = -float(c.get("dist_m", 0.0))
                if depth > 0.0:
                    self._hot("max_penetration_m", depth, c.get("pos", (0.0, 0.0, 0.0)), f"body[{c.get('body_a', -1)}]-body[{c.get('body_b', -1)}]", t)
            for name, k in kin.items():
                if self._loaded.get(name):
                    self._hot("max_contact_slip_m_s", k["horizontal_speed"], k["pos"], name, t)
            for name, s0, e0, tris in s.deformables:
                if s.particle_q is None:
                    continue
                es = self._edge_strain(name, np.asarray(s.particle_q[s0:e0], dtype=np.float64), tris)
                if es is not None:
                    self._hot("max_edge_strain", es[0], es[1], name, t)
            if s.particle_stress_norm is not None and s.particle_q is not None and len(s.particle_stress_norm):
                sn = np.where(s.particle_active, s.particle_stress_norm, -np.inf) if s.particle_active is not None else s.particle_stress_norm
                k = int(np.argmax(sn))
                if math.isfinite(float(sn[k])):
                    owner = next((n for n, a, b, *_ in s.continua if a <= k < b), f"particle[{k}]")
                    self._hot("max_particle_stress_pa", float(sn[k]), s.particle_q[k], owner, t)

        if o.trajectory_4d and _due(t, self._last["trajectory"], o.trajectory_hz):
            self._last["trajectory"] = t
            frame: Dict[str, np.ndarray] = {"t": np.array([t])}
            if s.body_q is not None:
                frame["body_q"] = np.asarray(s.body_q, dtype=np.float32).copy()
            for name, s0, e0, _tris in s.deformables:
                if s.particle_q is not None:
                    frame[f"{name}/q"] = np.asarray(s.particle_q[s0:e0], dtype=np.float32).copy()
            for name, s0, e0, _rho, _cav in s.continua:
                if s.particle_q is None or e0 <= s0:
                    continue
                sub = self._fluid_subset.get(name)
                if sub is None:
                    n = e0 - s0
                    cap = int(self.options.trajectory_max_particles)
                    stride = max(1, math.ceil(n / cap)) if cap > 0 else 1
                    sub = np.arange(s0, e0, stride)
                    self._fluid_subset[name] = sub
                q = np.asarray(s.particle_q[sub], dtype=np.float32).copy()
                if s.particle_active is not None:
                    q[~s.particle_active[sub]] = np.nan  # not yet released / inactive
                frame[f"{name}/q"] = q
            self.frames.append(frame)
        self._prev = s

    # ------------------------------------------------------------------ outputs
    def _curve_summary(self) -> Dict[str, Any]:
        t = np.asarray(self.curves["t"], dtype=np.float64)
        out: Dict[str, Any] = {}
        for group in ("bodies", "deformables", "continua"):
            for name, series in self.curves[group].items():
                for key, vals in series.items():
                    if key in ("pos", "com"):
                        continue
                    arr = np.array([np.nan if v is None else v for v in vals], dtype=np.float64)
                    if arr.size == 0 or not np.any(np.isfinite(arr)):
                        continue
                    k = int(np.nanargmax(arr))
                    out[f"{name}.{key}"] = {"min": float(np.nanmin(arr)), "max": float(arr[k]), "final": float(arr[-1]),
                                            "t_max_s": float(t[k]) if k < len(t) else None}
        return out

    def report(self, time_breakdown_ms: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """JSON-serializable exports (only the enabled ones)."""
        o = self.options
        out: Dict[str, Any] = {"options": o.to_dict(), "samples": self.samples}
        if o.event_timeline:
            out["event_timeline"] = sorted(self.events, key=lambda e: e["t_s"])
        if o.dynamics_curves:
            out["dynamics_curves"] = {"curves": self.curves, "summary": self._curve_summary()}
        if o.spatial_hotspots:
            out["spatial_hotspots"] = self.hotspots
        if o.time_breakdown:
            out["time_breakdown_ms"] = dict(time_breakdown_ms or {})
        if o.trajectory_4d:
            out["trajectory_4d"] = {"frames": len(self.frames), "keys": sorted({k for f in self.frames for k in f})}
        json.dumps(out)  # serializability check
        return out

    def trajectory(self) -> Dict[str, np.ndarray]:
        """Stacked trajectory arrays (frame axis first); continuum subsets are fixed over the run."""
        out: Dict[str, np.ndarray] = {}
        keys = sorted({k for f in self.frames for k in f})
        for k in keys:
            parts = [f[k] for f in self.frames if k in f]
            out[k] = np.concatenate(parts) if k == "t" else np.stack(parts)
        for name, sub in self._fluid_subset.items():
            out[f"{name}/indices"] = sub
        return out

    def save_trajectory(self, path: str) -> None:
        np.savez_compressed(path, **self.trajectory())
