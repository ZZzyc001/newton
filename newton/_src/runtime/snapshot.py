# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mid-run snapshots of a :class:`WillSimEngine`: save, restore, fork with parameter overrides, serialize (no Warp import).

A snapshot copies to the host every device array reachable from the engine's states, control, contacts, model and
solver stack (solver internals included: warm-start fields, AVBD / ALM duals, MPM particle masks and emitter clocks,
coupling caches), plus the NumPy arrays and scalar attributes of the solver objects (Python-side histories such as the
coupling scheduler's), keyed by their attribute path. Restoring writes every value back in place (same arrays, same
shapes), so captured CUDA graphs that reference those arrays stay valid; arrays reallocated since the snapshot (per-step
scratch) are reported as ``skipped``. Scratch pools (``temporary_store``), graphs and solver configuration objects are not
walked. Serialization: one ``.npz`` with every array and a JSON manifest (time, step, backend, scalar attributes).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
import json
import types
from typing import Any, Dict, List, Tuple

import numpy as np

__all__ = ["EngineSnapshot", "apply_param_overrides", "collect_state", "restore_state"]

#: Attribute names never walked: scratch pools, captured graphs, back references and caches rebuilt every step.
SKIP_NAMES = frozenset({
    "temporary_store", "_temps", "temporaries", "graph", "_graph", "_step_graph", "_steel_graphs", "_cg_graph",
    "_component_graph", "solve_graph", "governor", "metadata", "descriptor", "plan", "preference", "extra", "report",
    "device", "_scratchpad", "_vdb_cache", "_colored_p2g", "_recorder", "exports",
})
MAX_DEPTH = 6

PathT = Tuple[Tuple[str, Any], ...]


def _is_device_array(x: Any) -> bool:
    """Warp-array duck type (also matches the host stand-ins of the CPU tests)."""
    return hasattr(x, "numpy") and hasattr(x, "assign") and hasattr(x, "shape") and not isinstance(x, type)


#: Roots whose objects' NumPy arrays and scalar attributes are captured too (Python-side solver state)
HOST_STATE_ROOTS = frozenset({"solver", "solver_fast"})


def _foreign(x: Any) -> bool:
    """Library objects (Warp, NumPy, builtins) whose Python attributes are not solver state."""
    mod = type(x).__module__ or ""
    return mod.startswith(("warp", "numpy", "builtins"))


def _children(obj: Any):
    if is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            yield ("attr", f.name), getattr(obj, f.name, None)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, (str, int)):
                yield ("key", k), v
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield ("item", i), v
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            yield ("attr", k), v


def _path_str(path: PathT) -> str:
    out = []
    for kind, tok in path:
        out.append(f".{tok}" if kind == "attr" else (f"[{tok}]" if kind == "item" else f"[{tok!r}]"))
    return "".join(out).lstrip(".")


def collect_state(roots: Dict[str, Any]) -> Tuple[Dict[str, Tuple[PathT, Any]], Dict[str, Tuple[PathT, Any]]]:
    """Device arrays (first path of every distinct array) and NumPy / scalar attributes of solver objects."""
    arrays: Dict[str, Tuple[PathT, Any]] = {}
    host: Dict[str, Tuple[PathT, Any]] = {}
    seen = set()

    def walk(obj: Any, path: PathT, depth: int, owner_is_solver: bool):
        if obj is None or depth > MAX_DEPTH:
            return
        if _is_device_array(obj):
            if id(obj) not in seen:
                seen.add(id(obj))
                arrays[_path_str(path)] = (path, obj)
            return
        if isinstance(obj, np.ndarray):
            if owner_is_solver and id(obj) not in seen:
                seen.add(id(obj))
                host[_path_str(path)] = (path, obj.copy())
            return
        if isinstance(obj, (bool, int, float)) and not isinstance(obj, type):
            if owner_is_solver:
                host[_path_str(path)] = (path, obj)
            return
        if isinstance(obj, (str, bytes, type, types.ModuleType)) or callable(obj):
            return
        if id(obj) in seen:
            return
        seen.add(id(obj))
        capture_host = owner_is_solver and not _foreign(obj)
        for (kind, tok), child in _children(obj):
            if kind == "attr" and (tok in SKIP_NAMES or str(tok).startswith("__")):
                continue
            walk(child, path + ((kind, tok),), depth + 1, capture_host)

    for name, root in roots.items():
        walk(root, (("attr", name),), 0, name in HOST_STATE_ROOTS)
    return arrays, host


def _resolve(roots: Dict[str, Any], path: PathT) -> Any:
    obj: Any = roots
    for i, (kind, tok) in enumerate(path):
        if i == 0:
            obj = roots.get(tok)
        elif kind == "attr":
            obj = getattr(obj, tok, None)
        else:
            try:
                obj = obj[tok]
            except Exception:
                return None
        if obj is None:
            return None
    return obj


def _set(roots: Dict[str, Any], path: PathT, value: Any) -> bool:
    parent = _resolve(roots, path[:-1]) if len(path) > 1 else None
    if parent is None:
        return False
    kind, tok = path[-1]
    try:
        if kind == "attr":
            setattr(parent, tok, value)
        else:
            parent[tok] = value
        return True
    except Exception:
        return False


@dataclass
class EngineSnapshot:
    """Host copy of an engine's mutable state at one instant (see the module docstring)."""

    sim_time: float
    step_index: int
    backend: str
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)
    paths: Dict[str, PathT] = field(default_factory=dict)
    host_values: Dict[str, Any] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self.arrays.values()))

    def manifest(self) -> Dict[str, Any]:
        return {
            "sim_time": float(self.sim_time),
            "step_index": int(self.step_index),
            "backend": self.backend,
            "arrays": {k: [list(v.shape), str(v.dtype)] for k, v in self.arrays.items()},
            "paths": {k: [list(t) for t in p] for k, p in self.paths.items()},
            "host_scalars": {k: v for k, v in self.host_values.items() if isinstance(v, (bool, int, float))},
        }

    def save(self, path: str) -> None:
        """One ``.npz``: every array (device and NumPy host arrays) plus the JSON manifest."""
        payload = {f"a:{k}": v for k, v in self.arrays.items()}
        payload.update({f"h:{k}": v for k, v in self.host_values.items() if isinstance(v, np.ndarray)})
        payload["__manifest__"] = np.frombuffer(json.dumps(self.manifest()).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str) -> "EngineSnapshot":
        with np.load(path, allow_pickle=False) as data:
            man = json.loads(bytes(data["__manifest__"]).decode("utf-8"))
            arrays = {k[2:]: data[k].copy() for k in data.files if k.startswith("a:")}
            host = {k[2:]: data[k].copy() for k in data.files if k.startswith("h:")}
        host.update(man["host_scalars"])
        paths = {k: tuple((t[0], t[1]) for t in p) for k, p in man["paths"].items()}
        return cls(man["sim_time"], man["step_index"], man["backend"], arrays, paths, host)


def take_snapshot(roots: Dict[str, Any], *, sim_time: float, step_index: int, backend: str) -> EngineSnapshot:
    arrays, host = collect_state(roots)
    snap = EngineSnapshot(float(sim_time), int(step_index), str(backend))
    for key, (path, arr) in arrays.items():
        snap.arrays[key] = np.array(arr.numpy(), copy=True)
        snap.paths[key] = path
    for key, (path, val) in host.items():
        snap.host_values[key] = val
        snap.paths[key] = path
    return snap


def restore_state(roots: Dict[str, Any], snap: EngineSnapshot) -> Dict[str, List[str]]:
    """Write a snapshot back in place; returns the restored and skipped keys."""
    restored: List[str] = []
    skipped: List[str] = []
    for key, value in snap.arrays.items():
        target = _resolve(roots, snap.paths[key])
        if target is not None and _is_device_array(target) and tuple(target.shape) == tuple(value.shape):
            target.assign(value)
            restored.append(key)
        else:
            skipped.append(key)
    for key, value in snap.host_values.items():
        path = snap.paths.get(key)
        if path is None:
            skipped.append(key)
            continue
        target = _resolve(roots, path)
        if isinstance(value, np.ndarray):
            if isinstance(target, np.ndarray) and target.shape == value.shape:
                target[...] = value
                restored.append(key)
            elif _set(roots, path, value.copy()):
                restored.append(key)
            else:
                skipped.append(key)
        elif _set(roots, path, value):
            restored.append(key)
        else:
            skipped.append(key)
    return {"restored": restored, "skipped": skipped}


def apply_param_overrides(model: Any, overrides: Dict[str, Any]) -> List[str]:
    """``model.<array>`` overrides: broadcast a value (scalar, or a sequence over the array's rows) into a model array."""
    changed = []
    for key, value in overrides.items():
        if not key.startswith("model."):
            continue
        name = key.split(".", 1)[1]
        arr = getattr(model, name, None)
        if arr is None or not _is_device_array(arr):
            raise KeyError(f"model has no array {name!r}")
        cur = np.array(arr.numpy(), copy=True)
        cur[...] = np.asarray(value, dtype=cur.dtype)
        arr.assign(cur)
        changed.append(name)
    return changed
