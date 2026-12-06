# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for SolverElasticOGC as a SolverBase subclass (no GPU or warp required).

Static (AST) checks cover the class bases, the backward-compatible raw constructor, the from_model
signature, the CouplingInterfaceV2 attributes and the absence of benchmark identifiers in elastic_ogc/.
Runtime checks load the module inside a stub package whose 'solver' module provides a call-recording
SolverBase, stand in for the few warp calls the constructor makes with numpy arrays, and compare the
internal state built by from_model with the state built by the raw constructor.
"""

from __future__ import annotations

import ast
import enum
import importlib.util
from pathlib import Path
import re
import sys
import types
import unittest
from unittest import mock

import numpy as np

SOLVERS_ROOT = Path(__file__).resolve().parents[1] / "_src" / "solvers"
EO_DIR = SOLVERS_ROOT / "elastic_ogc"
SOLVER_SRC = EO_DIR / "solver_elastic_ogc.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub_package(name: str, path: Path) -> types.ModuleType:
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(path)]
    sys.modules[name] = pkg
    return pkg


# ---------------------------------------------------------------------------
# Stub package: <pkg>.solver provides a recording SolverBase, <pkg>.elastic_ogc is the real directory
# ---------------------------------------------------------------------------

_PKG = "_eogc_sb_solvers"


class _RecordingSolverBase:
    """Mirrors the parts of newton.solvers.SolverBase that SolverElasticOGC relies on."""

    class CollisionSlot(enum.IntEnum):
        RIGID = 0

    class CollisionFrequencyType(enum.IntEnum):
        AUTO = 0
        NONE = 1

    init_calls: list = []

    def __init__(self, model, *, collision_pipeline=None, collision_frequency=None, collision_frequency_type=None):
        _RecordingSolverBase.init_calls.append(model)
        self.model = model
        self.collision_pipeline = collision_pipeline
        self._pipeline_contacts = None
        self._module_options = {}
        self._applied_module_options_revision = -1
        self._collision_frequency = dict.fromkeys(_RecordingSolverBase.CollisionSlot, 1)
        self._collision_frequency_type = dict.fromkeys(
            _RecordingSolverBase.CollisionSlot, _RecordingSolverBase.CollisionFrequencyType.AUTO
        )

    @property
    def device(self):
        return self.model.device

    @property
    def contacts(self):
        return self._pipeline_contacts

    def reset(self, state, world_mask=None, flags=None):
        del state, world_mask, flags

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        raise NotImplementedError


_stub_package(_PKG, SOLVERS_ROOT)
_solver_stub = types.ModuleType(_PKG + ".solver")
_solver_stub.SolverBase = _RecordingSolverBase
sys.modules[_PKG + ".solver"] = _solver_stub
_stub_package(_PKG + ".elastic_ogc", EO_DIR)
_eo = _load_module(_PKG + ".elastic_ogc.solver_elastic_ogc", SOLVER_SRC)
_hex = sys.modules[_PKG + ".elastic_ogc.hex8_sri"]
_da = _load_module("_eogc_sb_domain_adapters", SOLVERS_ROOT / "coupled" / "domain_adapters.py")

SolverElasticOGC = _eo.SolverElasticOGC
ElasticOGCConfig = _eo.ElasticOGCConfig
OGCContactConfig = sys.modules[_PKG + ".elastic_ogc.ogc_contact"].OGCContactConfig


# ---------------------------------------------------------------------------
# numpy stand-in for the warp calls made by SolverElasticOGC.__init__
# ---------------------------------------------------------------------------


class _WpType:
    def __init__(self, name: str, shape: tuple, np_dtype) -> None:
        self.name = name
        self.shape = shape
        self.np_dtype = np_dtype


class _FakeWpArray:
    def __init__(self, data: np.ndarray) -> None:
        self.data = data

    def numpy(self) -> np.ndarray:
        return self.data

    def __len__(self) -> int:
        return len(self.data)


def _np_layout(dtype):
    if isinstance(dtype, _WpType):
        return dtype.shape, dtype.np_dtype
    if dtype is int:
        return (), np.int32
    return (), np.float32


def _make_fake_warp() -> types.ModuleType:
    wp = types.ModuleType("warp")
    for name, shape, np_dtype in (
        ("vec2i", (2,), np.int32),
        ("vec3i", (3,), np.int32),
        ("vec4i", (4,), np.int32),
        ("vec3", (3,), np.float32),
        ("vec4", (4,), np.float32),
        ("quat", (4,), np.float32),
        ("mat22", (2, 2), np.float32),
        ("mat33", (3, 3), np.float32),
    ):
        setattr(wp, name, _WpType(name, shape, np_dtype))

    def array(data, dtype=float, device=None):
        del device
        shape, np_dtype = _np_layout(dtype)
        a = np.array(data, dtype=np_dtype, copy=True)
        return _FakeWpArray(a.reshape((-1,) + shape) if shape else a.reshape(-1))

    def zeros(n, dtype=float, device=None):
        del device
        shape, np_dtype = _np_layout(dtype)
        return _FakeWpArray(np.zeros((int(n),) + shape, dtype=np_dtype))

    def launch(kernel, dim, inputs, device=None):
        del device
        kernel(dim, *inputs)

    wp.array = array
    wp.zeros = zeros
    wp.empty = zeros
    wp.launch = launch
    return wp


def _fake_tet_rest_kernel(dim, x0, tets, dm_inv, rest_vol):
    x = x0.data
    t = tets.data
    for e in range(dim):
        p0, p1, p2, p3 = x[t[e, 0]], x[t[e, 1]], x[t[e, 2]], x[t[e, 3]]
        dm = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=1)
        rest_vol.data[e] = abs(np.linalg.det(dm) / 6.0)
        dm_inv.data[e] = np.linalg.inv(dm)


class _FakeMAS:
    def __init__(self, levels_cpu, device=None) -> None:
        self.levels_cpu = levels_cpu
        self.num_levels = len(levels_cpu)
        self.device = device


class _FakeCoarse:
    def __init__(self, P_tent, device=None, reg_rel=None) -> None:
        self.P_tent = P_tent
        self.device = device
        self.reg_rel = reg_rel


def _build(fn, *args, **kwargs):
    """Run a SolverElasticOGC construction path with the numpy warp stand-in in place."""
    with mock.patch.dict(sys.modules, {"warp": _make_fake_warp()}), mock.patch.multiple(
        _eo,
        _get_elastic_kernels=lambda: {"tet_rest": _fake_tet_rest_kernel},
        get_ogc_kernels=lambda: {},
        get_hex8_sri_kernels=lambda: {},
        MASPreconditionerGPU=_FakeMAS,
        GPUCoarseSpace=_FakeCoarse,
    ):
        return fn(*args, **kwargs)


def _sig(value):
    """Hashable, exact signature of an internal attribute (array bytes, dtypes and shapes included)."""
    if isinstance(value, _FakeWpArray):
        value = value.data
    if isinstance(value, np.ndarray):
        return ("ndarray", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, _FakeMAS):
        return ("mas", tuple(tuple((k, _sig(v)) for k, v in sorted(vars(lv).items())) for lv in value.levels_cpu))
    if isinstance(value, _FakeCoarse):
        return ("coarse", _sig(value.P_tent), value.reg_rel, value.device)
    if isinstance(value, dict):
        return ("dict", tuple(sorted((repr(k), _sig(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_sig(v) for v in value))
    return ("obj", value)


_SOLVERBASE_KEYS = {
    "model",
    "collision_pipeline",
    "_pipeline_contacts",
    "_module_options",
    "_applied_module_options_revision",
    "_collision_frequency",
    "_collision_frequency_type",
}


def _internal_state(solver, *, drop_solverbase: bool = False) -> dict:
    out = {}
    for key, value in vars(solver).items():
        if drop_solverbase and key in _SOLVERBASE_KEYS:
            continue
        if key in ("ek", "ok", "hk"):
            out[key] = tuple(sorted(value))
        else:
            out[key] = _sig(value)
    return out


# ---------------------------------------------------------------------------
# Fake newton.Model (only the attributes from_model reads)
# ---------------------------------------------------------------------------


class _ModelArray:
    def __init__(self, a) -> None:
        self._a = np.asarray(a)

    def numpy(self) -> np.ndarray:
        return self._a

    def __len__(self) -> int:
        return len(self._a)


class _FakeModel:
    def __init__(self, q, mass, *, tets=None, tris=None, device="fake:0") -> None:
        self.particle_q = _ModelArray(np.asarray(q, dtype=np.float32))
        self.particle_mass = _ModelArray(np.asarray(mass, dtype=np.float32))
        self.tet_indices = _ModelArray(np.asarray(tets, dtype=np.int32).reshape(-1, 4)) if tets is not None else None
        self.tri_indices = _ModelArray(np.asarray(tris, dtype=np.int32).reshape(-1, 3)) if tris is not None else None
        self.particle_count = len(q)
        self.device = device


def _hexes_to_tets(hexes: np.ndarray) -> np.ndarray:
    split = ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6))
    return np.asarray([[h[a], h[b], h[c], h[d]] for h in hexes for (a, b, c, d) in split], dtype=np.int32)


def _surface_tris(tets: np.ndarray) -> np.ndarray:
    count: dict = {}
    for t in tets:
        for f in ((t[0], t[1], t[2]), (t[0], t[1], t[3]), (t[0], t[2], t[3]), (t[1], t[2], t[3])):
            key = tuple(sorted(int(v) for v in f))
            count[key] = count.get(key, 0) + 1
    return np.asarray([k for k, c in count.items() if c == 1], dtype=np.int32)


def _cloth_grid(nx: int, ny: int, size: float = 0.2) -> tuple:
    xs = np.linspace(0.0, size, nx + 1)
    ys = np.linspace(0.0, size, ny + 1)
    verts = np.asarray([[x, y, 0.3] for y in ys for x in xs], dtype=np.float32)
    tris = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 1, a + nx + 2
            tris.append((a, b, d))
            tris.append((a, d, c))
    return verts, np.asarray(tris, dtype=np.int32)


_MATERIAL = {"youngs_modulus": 2.0e5, "poissons_ratio": 0.3, "density": 1100.0}


# ---------------------------------------------------------------------------
# Static contract (AST)
# ---------------------------------------------------------------------------


def _solver_tree() -> ast.Module:
    return ast.parse(SOLVER_SRC.read_text())


def _class_def(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {cls.name}.{name} not found")


_REQUIRED = object()


def _kwonly(fn: ast.FunctionDef) -> dict:
    """Keyword-only argument name -> literal default (_REQUIRED marks a keyword without default)."""
    out = {}
    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        out[arg.arg] = _REQUIRED if default is None else ast.literal_eval(default)
    return out


def _class_assignments(cls: ast.ClassDef) -> dict:
    out = {}
    for node in cls.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            out[node.target.id] = ast.literal_eval(node.value)
    return out


class TestElasticOGCStaticContract(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = _solver_tree()
        self.cls = _class_def(self.tree, "SolverElasticOGC")

    def test_class_bases_include_solverbase(self) -> None:
        bases = [b.id for b in self.cls.bases if isinstance(b, ast.Name)]
        self.assertIn("SolverBase", bases)

    def test_solverbase_imported_from_newton_solver_module(self) -> None:
        found = False
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.level == 2 and node.module == "solver":
                found = found or any(alias.name == "SolverBase" for alias in node.names)
        self.assertTrue(found, "expected 'from ..solver import SolverBase'")

    def test_raw_constructor_is_backward_compatible(self) -> None:
        init = _method(self.cls, "__init__")
        self.assertEqual([a.arg for a in init.args.args], ["self", "verts0"])
        expected = {
            "tets": None,
            "hexes": None,
            "tris": None,
            "pinned": None,
            "mass": None,
            "density": 1000.0,
            "youngs_modulus": 1.0e5,
            "poissons_ratio": 0.35,
            "cloth_thickness": 0.002,
            "cloth_stretch_stiffness": 2000.0,
            "cloth_bend_stiffness": 1.0e-3,
            "config": None,
            "device": "cuda:0",
            "name": "elastic_ogc",
            "model": None,
        }
        kw = _kwonly(init)
        self.assertEqual(kw, expected)
        self.assertEqual(list(kw), list(expected))

    def test_from_model_signature(self) -> None:
        fm = _method(self.cls, "from_model")
        self.assertIn("classmethod", [d.id for d in fm.decorator_list if isinstance(d, ast.Name)])
        self.assertEqual([a.arg for a in fm.args.args], ["cls", "model"])
        kw = _kwonly(fm)
        expected = {
            "particle_range": _REQUIRED,
            "tets": None,
            "hexes": None,
            "tris": None,
            "pinned": None,
            "youngs_modulus": _REQUIRED,
            "poissons_ratio": _REQUIRED,
            "density": _REQUIRED,
            "cloth_thickness": 0.002,
            "cloth_stretch_stiffness": 2000.0,
            "cloth_bend_stiffness": 1.0e-3,
            "config": None,
            "device": None,
            "name": "elastic_ogc",
        }
        for key, default in expected.items():
            self.assertIn(key, kw)
            if default is _REQUIRED:
                self.assertIs(kw[key], _REQUIRED, key)
            else:
                self.assertEqual(kw[key], default, key)
        self.assertIs(kw.get("use_model_mass"), True)

    def test_coupling_interface_v2_members(self) -> None:
        attrs = _class_assignments(self.cls)
        self.assertEqual(attrs.get("domain_kind"), "elastic")
        self.assertEqual(attrs.get("graph_mode"), "recordable")
        self.assertEqual(attrs.get("name"), "elastic_ogc")
        step_args = ["self", "state_in", "state_out", "control", "contacts", "dt"]
        self.assertEqual([a.arg for a in _method(self.cls, "step_domain").args.args], step_args)
        self.assertEqual([a.arg for a in _method(self.cls, "step").args.args], step_args)
        self.assertEqual([a.arg for a in _method(self.cls, "enrich_state").args.args], ["self", "state"])

    def test_spring_carrier_alias_present(self) -> None:
        original = _kwonly(_method(self.cls, "configure_spring_pan"))
        alias = _kwonly(_method(self.cls, "configure_spring_mounted_carrier"))
        self.assertEqual(len(original), len(alias))
        self.assertEqual(list(original.values()), list(alias.values()))

    def test_no_benchmark_identifiers_in_elastic_ogc(self) -> None:
        patterns = [r"\bM[0-6]-\d\d\b", r"\bG-\d\d\b"]
        object_names = (
            "scale_pan",
            "spring_piston",
            "piston",
            "basin",
            "baffle",
            "catch_sphere",
            "cloth_hammock",
            "hammock",
            "draped_cloth",
            "soft_weight",
            "thin_cup",
            "thin_wall",
            "slosh_paddle",
            "slosh_tank",
            "stack_box",
            "pusher_left",
            "pusher_right",
        )
        patterns += [r"\b" + re.escape(n) + r"\b" for n in object_names]
        patterns += ['"' + re.escape(n) + '"' for n in object_names + ("cantilever",)]
        files = sorted(EO_DIR.glob("*.py"))
        self.assertTrue(files)
        for path in files:
            text = path.read_text()
            for pat in patterns:
                m = re.search(pat, text, flags=re.IGNORECASE)
                self.assertIsNone(m, f"{path.name}: forbidden identifier {m.group(0) if m else ''!r}")


# ---------------------------------------------------------------------------
# Runtime contract (stub SolverBase + numpy warp stand-in)
# ---------------------------------------------------------------------------


class TestElasticOGCConstructionParity(unittest.TestCase):
    def setUp(self) -> None:
        _RecordingSolverBase.init_calls.clear()

    def _assert_same_state(self, a, b, *, drop_solverbase: bool = False) -> None:
        sa = _internal_state(a, drop_solverbase=drop_solverbase)
        sb = _internal_state(b, drop_solverbase=drop_solverbase)
        self.assertEqual(sorted(sa), sorted(sb))
        for key in sa:
            self.assertEqual(sa[key], sb[key], f"internal attribute {key!r} differs")

    def test_tet_path_matches_raw_constructor(self) -> None:
        verts, hexes = _hex.build_hex_box_cpu(2, 1, 1, 0.2, 0.1, 0.1)
        tets = _hexes_to_tets(hexes)
        mass = np.full(len(verts), 0.01, dtype=np.float32)
        mass[:2] = 0.0  # zero-mass (pinned) particles
        model = _FakeModel(verts, mass, tets=tets, tris=_surface_tris(tets))
        cfg = ElasticOGCConfig(newton_iters=6, pcg_iters=24, ogc=OGCContactConfig(enabled=True, floor_z=0.0))
        k_bend = 1.0e-3

        raw = _build(
            SolverElasticOGC,
            verts.astype(np.float32),
            tets=tets,
            pinned=(mass <= 0.0).astype(np.int32),
            mass=mass,
            cloth_thickness=0.004,
            cloth_bend_stiffness=k_bend,
            config=cfg,
            device=model.device,
            model=model,
            **_MATERIAL,
        )
        built = _build(
            SolverElasticOGC.from_model,
            model,
            particle_range=(0, len(verts)),
            tets=tets,
            cloth_thickness=0.004,
            cloth_bend_stiffness=k_bend,
            config=cfg,
            **_MATERIAL,
        )
        self._assert_same_state(raw, built)
        self.assertEqual(int(built.pinned_wp.numpy().sum()), 2)
        self.assertEqual(built.num_tets, len(tets))
        self.assertEqual(built.num_tris, 0)

        # Default topology from the model: tetrahedra only (builder surface triangles are not cloth).
        defaulted = _build(
            SolverElasticOGC.from_model,
            model,
            particle_range=(0, len(verts)),
            cloth_thickness=0.004,
            cloth_bend_stiffness=k_bend,
            config=cfg,
            **_MATERIAL,
        )
        self._assert_same_state(raw, defaulted)

    def test_sub_range_reindexes_model_topology(self) -> None:
        verts, hexes = _hex.build_hex_box_cpu(1, 1, 2, 0.1, 0.1, 0.2)
        tets = _hexes_to_tets(hexes)
        n = len(verts)
        k = 4  # leading particles that belong to another object
        lead = np.asarray([[1.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.0, 0.1, 0.0], [1.0, 0.0, 0.1]], dtype=np.float32)
        q = np.vstack([lead, verts.astype(np.float32), lead + 2.0])
        mass = np.concatenate([np.full(k, 0.5), np.full(n, 0.02), np.full(k, 0.5)]).astype(np.float32)
        mass[k + 1] = 0.0
        foreign_tets = np.asarray([[0, 1, 2, 3], [n + k, n + k + 1, n + k + 2, n + k + 3]], dtype=np.int32)
        straddling = np.asarray([[k - 1, k, k + 1, k + 2]], dtype=np.int32)
        model_tets = np.vstack([foreign_tets[:1], tets + k, straddling, foreign_tets[1:]])
        model = _FakeModel(q, mass, tets=model_tets, tris=_surface_tris(model_tets), device="fake:1")

        raw = _build(
            SolverElasticOGC,
            verts.astype(np.float32),
            tets=tets,
            pinned=(mass[k : k + n] <= 0.0).astype(np.int32),
            mass=mass[k : k + n],
            device="fake:1",
            model=model,
            **_MATERIAL,
        )
        built = _build(SolverElasticOGC.from_model, model, particle_range=(k, k + n), **_MATERIAL)
        self._assert_same_state(raw, built)
        self.assertEqual(built.num_verts, n)
        self.assertEqual(int(built.pinned_wp.numpy().sum()), 1)

    def test_hex8_path_with_density_lumped_mass(self) -> None:
        verts, hexes = _hex.build_hex_box_cpu(4, 1, 1, 0.4, 0.1, 0.1)
        mass = np.full(len(verts), 0.05, dtype=np.float32)
        model = _FakeModel(verts, mass)
        cfg = ElasticOGCConfig(newton_iters=1, pcg_iters=32, integrator="newmark", max_precond_reuse=3)
        raw = _build(
            SolverElasticOGC,
            verts.astype(np.float32),
            hexes=hexes,
            pinned=np.zeros(len(verts), dtype=np.int32),
            mass=None,
            config=cfg,
            device=model.device,
            model=model,
            **_MATERIAL,
        )
        built = _build(
            SolverElasticOGC.from_model,
            model,
            particle_range=(0, len(verts)),
            hexes=hexes,
            use_model_mass=False,
            config=cfg,
            **_MATERIAL,
        )
        self._assert_same_state(raw, built)
        self.assertEqual(built.num_hexes, len(hexes))
        self.assertEqual(built.num_tets, 0)
        # Density lumping, not the model masses
        self.assertFalse(np.allclose(built.mass_np, mass))

    def test_cloth_path_defaults_to_model_triangles(self) -> None:
        verts, tris = _cloth_grid(4, 3)
        mass = np.full(len(verts), 0.002, dtype=np.float32)
        mass[0] = 0.0
        model = _FakeModel(verts, mass, tris=tris)
        cfg = ElasticOGCConfig(
            use_svk_cloth=True,
            ogc=OGCContactConfig(enabled=True, self_contact_enabled=True, self_contact_max_pairs=64),
        )
        raw = _build(
            SolverElasticOGC,
            verts,
            tris=tris,
            pinned=(mass <= 0.0).astype(np.int32),
            mass=mass,
            cloth_thickness=0.001,
            config=cfg,
            device=model.device,
            model=model,
            **_MATERIAL,
        )
        built = _build(
            SolverElasticOGC.from_model,
            model,
            particle_range=(0, len(verts)),
            cloth_thickness=0.001,
            config=cfg,
            **_MATERIAL,
        )
        self._assert_same_state(raw, built)
        self.assertEqual(built.num_tris, len(tris))
        self.assertGreater(built.num_hinges, 0)

    def test_model_none_path_is_unchanged(self) -> None:
        verts, hexes = _hex.build_hex_box_cpu(2, 1, 1, 0.2, 0.1, 0.1)
        tets = _hexes_to_tets(hexes)
        mass = np.full(len(verts), 0.01, dtype=np.float32)
        model = _FakeModel(verts, mass, tets=tets, device="fake:2")

        plain = _build(SolverElasticOGC, verts, tets=tets, mass=mass, device="cuda:7", **_MATERIAL)
        self.assertEqual(_RecordingSolverBase.init_calls, [])
        self.assertIsNone(plain.model)
        self.assertEqual(plain.device, "cuda:7")
        self.assertIsNone(plain.collision_pipeline)
        self.assertIsNone(plain.contacts)
        self.assertEqual(plain.name, "elastic_ogc")

        bound = _build(SolverElasticOGC, verts, tets=tets, mass=mass, device="cuda:7", model=model, **_MATERIAL)
        self.assertEqual(len(_RecordingSolverBase.init_calls), 1)
        self.assertIs(_RecordingSolverBase.init_calls[0], model)
        self.assertIs(bound.model, model)
        # The constructor device wins over model.device (SolverBase.device is overridden)
        self.assertEqual(bound.device, "cuda:7")
        self._assert_same_state(plain, bound, drop_solverbase=True)

        via_model = _build(SolverElasticOGC.from_model, model, particle_range=(0, len(verts)), **_MATERIAL)
        self.assertEqual(via_model.device, "fake:2")

    def test_particle_range_validation(self) -> None:
        verts, tris = _cloth_grid(1, 1)
        model = _FakeModel(verts, np.ones(len(verts), dtype=np.float32), tris=tris)
        with self.assertRaises(ValueError):
            _build(SolverElasticOGC.from_model, model, particle_range=(0, len(verts) + 1), **_MATERIAL)
        with self.assertRaises(ValueError):
            _build(SolverElasticOGC.from_model, model, particle_range=(3, 2), **_MATERIAL)

    def test_model_elements_in_range_helper(self) -> None:
        elems = np.asarray([[0, 1, 2], [3, 4, 5], [2, 3, 4], [5, 6, 7]], dtype=np.int32)
        local = _eo._model_elements_in_range(_ModelArray(elems), 3, 3, 7)
        np.testing.assert_array_equal(local, np.asarray([[0, 1, 2]], dtype=np.int32))
        self.assertEqual(local.dtype, np.int32)
        self.assertIsNone(_eo._model_elements_in_range(None, 3, 0, 8))
        self.assertIsNone(_eo._model_elements_in_range(np.zeros((0, 3), dtype=np.int32), 3, 0, 8))
        self.assertIsNone(_eo._model_elements_in_range(elems, 3, 8, 9))


class TestElasticOGCProtocol(unittest.TestCase):
    def _solver(self):
        verts, tris = _cloth_grid(2, 2)
        model = _FakeModel(verts, np.full(len(verts), 0.01, dtype=np.float32), tris=tris)
        return _build(SolverElasticOGC.from_model, model, particle_range=(0, len(verts)), **_MATERIAL)

    def test_is_solverbase_and_coupling_interface_v2(self) -> None:
        solver = self._solver()
        self.assertIsInstance(solver, _RecordingSolverBase)
        self.assertIsInstance(solver, _da.CouplingInterfaceV2)
        self.assertEqual(solver.domain_kind, "elastic")
        self.assertEqual(solver.graph_mode, "recordable")
        self.assertEqual(_da.infer_solver_graph_mode(solver), "recordable")
        self.assertEqual(_da.ElasticDomainAdapter(solver).graph_mode, "recordable")
        self.assertIsNone(solver.enrich_state(object()))

    def test_step_domain_delegates_to_step(self) -> None:
        solver = self._solver()
        calls = []
        solver.step = lambda *args: calls.append(args)
        sentinel = (object(), object(), object(), object(), 1.0 / 240.0)
        solver.step_domain(*sentinel)
        self.assertEqual(calls, [sentinel])

    def test_spring_carrier_alias_stores_identical_config(self) -> None:
        a = self._solver()
        b = self._solver()
        a.configure_spring_pan(
            pan_body_idx=2,
            pan_mass=0.5,
            pan_anchor_z=0.3,
            pan_top_offset_z=0.01,
            spring_k=400.0,
            spring_c=2.0,
            pan_center_xy=(0.1, -0.2),
            pan_half_extents_xy=(0.05, 0.06),
            gravity=9.81,
            coupled_iters=4,
        )
        b.configure_spring_mounted_carrier(
            carrier_body_idx=2,
            carrier_mass=0.5,
            spring_anchor_z=0.3,
            contact_top_offset_z=0.01,
            spring_k=400.0,
            spring_c=2.0,
            carrier_center_xy=(0.1, -0.2),
            carrier_half_extents_xy=(0.05, 0.06),
            gravity=9.81,
            coupled_iters=4,
        )
        self.assertEqual(a._spring_pan_cfg, b._spring_pan_cfg)


class TestWarpFreeFallbackImport(unittest.TestCase):
    def test_file_path_loading_outside_newton_package(self) -> None:
        """Loading under a top-level stub package (as other CPU tests do) still exposes the helpers."""
        pkg = "_eogc_sb_flat"
        _stub_package(pkg, EO_DIR)
        mod = _load_module(pkg + ".solver_elastic_ogc", SOLVER_SRC)
        base = mod.SolverElasticOGC.__mro__[1]
        self.assertEqual(base.__name__, "SolverBase")
        self.assertIs(base, mod.SolverBase)
        self.assertEqual(base.__module__, pkg + ".solver_elastic_ogc")
        energy, grad, hess = mod.eval_tri_svk_plane_stress_cpu(
            np.array([0.0, 0.0, 0.0]),
            np.array([1.1, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            1.0e5,
            0.3,
            0.001,
        )
        self.assertGreater(energy, 0.0)
        self.assertEqual(grad.shape, (3, 3))
        self.assertEqual(hess.shape, (9, 9))


if __name__ == "__main__":
    unittest.main()
