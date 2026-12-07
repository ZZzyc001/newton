# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the rigid generalisation derivations (pure NumPy; runnable as a script without Warp).

Covers support-chain extraction and the Gauss-Seidel contraction behind the PGS budget, the iteration floor, the
dynamic CFL bound and sub-cycling schedule, quiescence thresholds, the island-labelling reference, the pruning
enum of the execution plan, constraint-row arithmetic, the joint-limit restitution mirror, the retired calibration
entries and the opt-in solver / pipeline surface (checked from source, no import).
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1] / "_src"
REPO_ROOT = Path(__file__).resolve().parents[3]
PKG = "_ws31_root"

RETIRED = (
    "CFL_MIN_RADIUS_SENTINEL_M",
    "CFL_MIN_RADIUS_EPS_M",
    "CFL_MIN_SPEED_M_S",
    "CFL_RADIUS_UNSET_THRESHOLD_M",
    "CFL_TRIGGER_DISP_FRACTION",
    "CFL_TARGET_DISP_FRACTION",
    "CFL_TARGET_DISP_MAX_M",
    "CFL_TARGET_DISP_FLOOR_M",
    "CFL_MAX_SUBSTEPS",
    "RIGID_GAP_MAX_M",
    "RIGID_GAP_MIN_M",
    "RIGID_GAP_EXTENT_FRACTION",
    "RIGID_GAP_DEFAULT_DT_S",
    "RIGID_THIN_SLAB_MAX_THICKNESS_M",
    "RIGID_THIN_SLAB_GAP_MAX_M",
    "RIGID_THIN_SLAB_GAP_MIN_M",
    "RIGID_THIN_SLAB_GAP_FRACTION",
    "RIGID_CFL_GAP_MAX_M",
    "STEEL_CONTACT_GAP_GATE_M",
    "STEEL_CONTACT_GAP_GATE_MIN_M",
    "STEEL_CONTACT_GAP_GATE_FACTOR",
    "STEEL_RESTITUTION_VELOCITY_THRESHOLD_M_S",
    "STEEL_CONTACT_REPORT_MARGIN_M",
    "LEGACY_PADDING_BODY_MASKING",
    "STEEL_SLEEPING_MIN_WORLDS",
    "STEEL_SLEEP_QUIET_TIME_S",
    "STEEL_ACTIVE_CONTACT_MAX_MIN",
    "STEEL_ACTIVE_CONTACT_SAFETY",
    "STEEL_ACTIVE_CONTACTS_PER_BODY",
    "STEEL_ACTIVE_ROWS_MIN",
    "STEEL_ACTIVE_ROWS_PER_BODY",
    "STEEL_BASE_ITERATIONS",
    "STEEL_DENSE_PILE_PACKING_FRACTION",
    "STEEL_DENSE_PILE_MIN_BODIES",
    "STEEL_DENSE_PILE_ITERATIONS",
    "INTROSPECT_MAX_JOINT_TREE_DEPTH",
    "STEEL_FB_MAX_MIN",
    "STEEL_FB_MAX_OVERRIDE_MIN",
    "STEEL_FB_MAX_MAX",
    "STEEL_PER_WORLD_CONTACTS_MIN",
    "STEEL_ROWS_PER_CONTACT",
    "STEEL_ARTICULATION_ROWS_MIN",
    "STEEL_ARTICULATION_ROWS_MAX",
    "STEEL_ARTICULATION_ROWS_PER_JOINT",
    "STEEL_EDGE_COLORED_MAX_COLORS",
    "STEEL_GRAPH_CACHE_SIZE",
)


def _load():
    for name, path in (
        (PKG, SRC_ROOT),
        (f"{PKG}.solvers", SRC_ROOT / "solvers"),
        (f"{PKG}.solvers.coupled", SRC_ROOT / "solvers" / "coupled"),
        (f"{PKG}.solvers.steel", SRC_ROOT / "solvers" / "steel"),
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(path)]
            sys.modules[name] = mod
    rt = importlib.import_module(f"{PKG}.runtime")
    b = f"{PKG}.runtime.builders"
    return (
        rt,
        importlib.import_module(f"{b}.rigid_conditioning"),
        importlib.import_module(f"{b}.rigid_builder"),
        importlib.import_module(f"{b}.legacy_calibration"),
        importlib.import_module(f"{b}.rigid_device"),
        # The edge-colored sweep's NumPy surface (Warp kernels are built lazily, on first use)
        importlib.import_module(f"{PKG}.solvers.steel.edge_colored_pgs"),
    )


def _gs_rho(a):
    """Asymptotic forward Gauss-Seidel spectral radius (null-space eigenvalue 1 excluded)."""
    d = np.diag(np.diag(a))
    t = -np.linalg.solve(d + np.tril(a, -1), np.triu(a, 1))
    ev = np.abs(np.linalg.eigvals(t))
    return float(ev[np.abs(ev - 1.0) > 1e-8].max(initial=0.0))


def _point_chain(n):
    """Normal Delassus of n unit point masses stacked on a static support (one contact per interface)."""
    a = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    a[0, 0] = 1.0
    return a


class TestStage31Rigid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt, cls.RC, cls.RB, cls.LC, cls.RD, cls.EC = _load()

    def _prim(self, kind, pos, dims, *, static, body=-1, mass=1.0, vel=(0.0, 0.0, 0.0), kin=False):
        return self.rt.PrimitiveMeta(
            kind=kind,
            body_index=body,
            pos=tuple(pos),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            dims=dict(dims),
            is_static=static,
            is_kinematic=kin,
            mu=0.5,
            restitution=0.0,
            mass_kg=None if static else mass,
            vel=tuple(vel),
        )

    def _plane(self):
        return self._prim("plane", (0, 0, 0), {"normal": [0, 0, 1]}, static=True)

    def _stack(self, n, half=0.05, masses=None, nworld=1, **kw):
        boxes = [
            self._prim(
                "box",
                (0, 0, half + 2 * half * i),
                {"half_extents_m": [half] * 3},
                static=False,
                body=i,
                mass=(masses[i] if masses else 1.0),
            )
            for i in range(n)
        ]
        return self.rt.ModelMetadata(primitives=[self._plane(), *boxes], bodies_per_world=n, num_worlds=nworld, **kw)

    # -- PGS budget ---------------------------------------------------------------------------

    def test_chain_extraction(self):
        RC = self.RC
        ch = RC.support_chain(self._stack(10))
        self.assertEqual((ch["length"], ch["pile_layers"], ch["mass_ratio"]), (10, 10, 1.0))
        heavy = RC.support_chain(self._stack(3, masses=[1.0, 1.0, 1000.0]))
        self.assertAlmostEqual(heavy["mass_ratio"], 1000.0)
        self.assertEqual(heavy["masses"], [1.0, 1.0, 1000.0])
        # Side-by-side bodies do not support each other
        row = [
            self._prim("box", (0.2 * i, 0, 0.05), {"half_extents_m": [0.05] * 3}, static=False, body=i)
            for i in range(5)
        ]
        flat = self.rt.ModelMetadata(primitives=[self._plane(), *row], bodies_per_world=5)
        self.assertEqual(RC.support_chain(flat)["length"], 1)
        # Pile layers: 64 cubes in a 2x2-cube container footprint -> 16 layers
        cup = self._prim(
            "open_box", (0, 0, 0), {"inner_size_m": [0.2, 0.2, 2.0], "wall_thickness_m": 0.01}, static=True
        )
        pile = [
            self._prim(
                "box", (0.3 * (i % 8), 0.3 * (i // 8), 0.05), {"half_extents_m": [0.05] * 3}, static=False, body=i
            )
            for i in range(64)
        ]
        self.assertEqual(
            RC.support_chain(self.rt.ModelMetadata(primitives=[cup, *pile], bodies_per_world=64))["length"], 16
        )
        # Zero gravity: no support chains; articulated depth still counts
        self.assertEqual(RC.support_chain(self._stack(5, gravity=(0.0, 0.0, 0.0)))["length"], 1)
        joints = [
            self.rt.JointMeta(
                kind="revolute",
                joint_index=i,
                parent_body=i - 1,
                child_body=i,
                axis=(0, 1, 0),
                limits=None,
                stiffness=0.0,
                damping=0.0,
                restitution=0.0,
            )
            for i in range(4)
        ]
        self.assertEqual(RC.joint_tree_depth(self.rt.ModelMetadata(joints=joints)), 4)

    def test_gauss_seidel_contraction_vs_chain_bound(self):
        RC = self.RC
        unit = [0.5, 0.5, 0.5]
        prev = 0.0
        for n in range(1, 11):
            # Exact asymptotic GS radius of a point chain on a static support: cos^2(pi / (2 n))
            self.assertAlmostEqual(_gs_rho(_point_chain(n)), math.cos(math.pi / (2 * n)) ** 2, places=9)
            rho = RC.gs_energy_contraction(RC.chain_delassus([1.0] * n, [unit] * n))
            # The 4-point manifold energy contraction stays below the mixed-boundary chain bound cos^2(pi / (2n + 1))
            self.assertLess(rho, math.cos(math.pi / (2 * n + 1)) ** 2 + 1e-12)
            self.assertGreaterEqual(rho, prev)
            # ... and above the asymptotic radius (worst case over all errors, not only the slowest mode)
            self.assertGreaterEqual(rho + 1e-12, _gs_rho(RC.chain_delassus([1.0] * n, [unit] * n)) ** 2)
            prev = rho
        self.assertAlmostEqual(RC.gs_energy_contraction(RC.chain_delassus([1.0, 1.0], [unit, unit])), 0.55244, places=4)
        # Heavy on light converges slower than a uniform pair
        heavy = RC.gs_energy_contraction(RC.chain_delassus([1.0, 1000.0], [unit, unit]))
        self.assertGreater(heavy, 0.9)

    def test_iteration_floor_is_derived(self):
        RC = self.RC
        self.assertEqual(RC.k_floor(1.0e-3), 12)
        self.assertLess(RC.k_floor(1.0e-2), RC.k_floor(1.0e-3))
        self.assertLess(RC.k_floor(1.0e-3), RC.k_floor(1.0e-4))
        rho = 0.5524
        self.assertEqual(RC.gs_iterations(rho, 1.0e-3), math.ceil(math.log(1.0e-3) / math.log(rho)))
        self.assertEqual(
            RC.nesterov_iterations(rho, 1.0e-3), math.ceil(math.log(1.0e-3) / math.log(1.0 - math.sqrt(1.0 - rho)))
        )
        self.assertEqual(RC.gs_iterations(0.0, 1.0e-3), 1)

    def test_pgs_budget_policy(self):
        RC, rt = self.RC, self.rt
        pref = rt.UserPreference()
        single = RC.pgs_iteration_budget(self._stack(1), pref, num_worlds=1, nesterov_supported=True)
        self.assertEqual(
            (single["iterations"], single["contact_warmstart"], single["nesterov_momentum"]), (12, False, False)
        )
        # Two-body manifolds keep exactly the legacy floor
        pair = RC.pgs_iteration_budget(self._stack(2), pref, num_worlds=1, nesterov_supported=True)
        self.assertEqual((pair["k_gs"], pair["iterations"], pair["nesterov_momentum"]), (12, 12, False))
        # Longer chains: cold start (no contact warm start), not amortised, momentum where the SMEM sweep runs
        for n, k_n in ((5, 16), (16, 51)):
            for nworld in (1, 8):
                b = RC.pgs_iteration_budget(self._stack(n), pref, num_worlds=nworld, nesterov_supported=True)
                self.assertFalse(b["contact_warmstart"])
                self.assertTrue(b["nesterov_momentum"])
                self.assertEqual((b["k_nesterov"], b["iterations"]), (k_n, k_n))
                self.assertEqual(b["amortization_steps"], 1.0)
        tall = self._stack(10)
        g = RC.pgs_iteration_budget(tall, pref, num_worlds=1, nesterov_supported=False)
        self.assertEqual((g["nesterov_momentum"], g["iterations"], g["momentum_unavailable"]), (False, g["k_gs"], True))
        # A body 100x heavier on three light ones: ~1500 plain sweeps, ~100 accelerated ones
        heavy = RC.pgs_iteration_budget(
            self._stack(4, masses=[1.0, 1.0, 1.0, 100.0]), pref, num_worlds=1, nesterov_supported=True
        )
        self.assertGreater(heavy["k_gs"], 1000)
        self.assertLess(heavy["iterations"], 150)
        self.assertEqual(heavy["iterations"], heavy["k_nesterov"])
        # Momentum never lowers the count below the floor
        rho = math.exp(math.log(1.0e-3) / 13)
        self.assertLess(RC.nesterov_iterations(rho, 1.0e-3), 12)
        # The amortised warm-start variant stays available (opt-in)
        warm = RC.pgs_iteration_budget(tall, pref, num_worlds=1, nesterov_supported=True, contact_warmstart=True)
        self.assertTrue(warm["contact_warmstart"])
        n_a = math.sqrt(2.0 * 0.1 / 9.81) / pref.substep_dt_s
        self.assertAlmostEqual(warm["amortization_steps"], n_a)
        self.assertEqual(warm["iterations"], max(12, math.ceil(warm["k_gs"] / n_a)))
        self.assertFalse(
            RC.pgs_iteration_budget(tall, pref, num_worlds=8, nesterov_supported=True, contact_warmstart=True)[
                "contact_warmstart"
            ]
        )
        scaled = RC.pgs_iteration_budget(
            self._stack(1), dataclasses.replace(pref, iteration_scale=2.0), num_worlds=1, nesterov_supported=False
        )
        self.assertEqual(scaled["iterations"], 24)
        tight = RC.pgs_iteration_budget(
            self._stack(1), dataclasses.replace(pref, conservation_tol=1.0e-4), num_worlds=1, nesterov_supported=False
        )
        self.assertEqual(tight["iterations"], RC.k_floor(1.0e-4))
        # The recipe never asks for a contact warm start
        src = (SRC_ROOT / "runtime" / "builders" / "rigid_builder.py").read_text()
        self.assertNotIn("contact_warmstart=True", src)

    # -- Dynamic CFL --------------------------------------------------------------------------

    def test_cfl_levels_and_bound(self):
        RC, rt = self.RC, self.rt
        self.assertEqual([RC.cfl_level(x) for x in (0.0, 0.5, 1.0, 1.01, 2.0, 2.5, 33.0)], [1, 1, 1, 2, 2, 4, 64])
        pref = rt.UserPreference()
        dt = pref.substep_dt_s
        slow = RC.cfl_bound(self._stack(3), pref)
        self.assertEqual((slow["k_max"], slow["k0"]), (1, 1))
        self.assertAlmostEqual(slow["vhat_m_s"], math.sqrt(2.0 * 9.81 * 0.3))
        self.assertAlmostEqual(slow["gap_m"], 9.81 * dt * dt + float(np.finfo(np.float32).eps) * slow["scene_extent_m"])
        # One-frame readback lag: the margin covers the gap frame and the decided frame
        self.assertAlmostEqual(slow["a_term_m_s"], 9.81 * 2 * pref.substeps_per_frame * dt)
        ball = self._prim("sphere", (0, 0, 0.5), {"radius_m": 0.01}, static=False, body=0, vel=(0.0, 0.0, -20.0))
        slab = self._prim("box", (0, 0, 0.2), {"half_extents_m": [0.2, 0.2, 0.002]}, static=True)
        fast = RC.cfl_bound(self.rt.ModelMetadata(primitives=[slab, ball], bodies_per_world=1), pref)
        eta0 = (20.0 + fast["a_term_m_s"]) * dt / (fast["gap_m"] + 0.002)
        self.assertAlmostEqual(fast["eta0"], eta0)
        self.assertEqual(fast["k0"], RC.cfl_level(eta0))
        self.assertGreaterEqual(fast["k_max"], fast["k0"])
        self.assertAlmostEqual(fast["body_thickness_eff_m"][0], 0.004)
        self.assertAlmostEqual(RC.cfl_gap_gate(fast, 4), fast["gap_m"] + fast["vhat_m_s"] * dt / 4)
        # Per-world overrides raise the initial level
        resting = self.rt.ModelMetadata(
            primitives=[slab, dataclasses.replace(ball, vel=(0.0, 0.0, 0.0))],
            bodies_per_world=1,
            num_worlds=2,
            world_initial_overrides={1: {0: {"vel": [0.0, 0.0, -20.0]}}},
        )
        bound = RC.cfl_bound(resting, pref)
        self.assertEqual(bound["k0"], fast["k0"])
        self.assertLess(bound["eta0_base"], 1.0)
        self.assertAlmostEqual(bound["eta0_worlds"][1], eta0)
        # The first frame already slices the resting world from the fast one
        self.assertTrue(self.RB.initial_any_slow(bound, 2))
        self.assertFalse(self.RB.initial_any_slow(fast, 1))
        self.assertFalse(self.RB.initial_any_slow(fast, 4))  # every world starts fast
        # Springs add their acceleration and energy
        spring = self.rt.SpringMeta(
            child_body=0,
            parent_body=-1,
            axis=(0, 0, 1),
            anchor=(0, 0, 1),
            rest_pos=(0, 0, 0.6),
            stiffness=1000.0,
            damping=0.0,
        )
        sprung = RC.cfl_bound(dataclasses.replace(self._stack(1), springs=[spring]), pref)
        self.assertGreater(sprung["a_max_m_s2"], 9.81)

    def test_sub_cycle_schedule(self):
        calls = self.rt.WillSimEngine._steel_calls
        dt = 1.0 / 240.0
        self.assertEqual(calls(SimpleNamespace(cfl_K=1, cfl_any_slow=True), dt), [(dt, 0, 1)])
        self.assertEqual(calls(SimpleNamespace(cfl_K=4, cfl_any_slow=False), dt), [(dt / 4, 0, 4)] * 4)
        sliced = calls(SimpleNamespace(cfl_K=4, cfl_any_slow=True), dt)
        self.assertEqual(sliced, [(dt, 1, 1)] + [(dt / 4, 2, 4)] * 4)
        # Every world advances exactly dt: slow worlds in the first call, fast worlds in the K sub-steps
        slow_t = sum(c[0] for c in sliced if c[1] != 1)
        fast_t = sum(c[0] for c in sliced if c[1] != 2)
        self.assertAlmostEqual(slow_t, dt)
        self.assertAlmostEqual(fast_t, dt)

    # -- Pruning ------------------------------------------------------------------------------

    def test_quiescence_thresholds(self):
        RC, rt = self.RC, self.rt
        q = RC.quiescence_thresholds(self._stack(2), rt.UserPreference())
        self.assertAlmostEqual(q["v_quiet_m_s"], 9.81 / 240.0)
        for spf, nq in ((1, 3), (2, 2), (4, 2), (8, 2)):
            self.assertEqual(
                RC.quiescence_thresholds(self._stack(2), rt.UserPreference(substeps_per_frame=spf))["quiet_frames"], nq
            )
        self.assertEqual(
            RC.quiescence_thresholds(self._stack(2, gravity=(0, 0, 0)), rt.UserPreference())["v_quiet_m_s"], 0.0
        )

    def test_island_labels_reference(self):
        RC = self.RC
        rng = np.random.default_rng(7)

        def components(n, edges):
            parent = list(range(n))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a, b in edges:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            roots = [find(i) for i in range(n)]
            return np.array([min(i for i in range(n) if roots[i] == roots[j]) for j in range(n)])

        for n in (2, 8, 33, 128):
            rounds = RC.label_rounds(n)
            self.assertEqual(rounds, math.ceil(math.log2(n)) + 2)
            for _ in range(20):
                perm = rng.permutation(n)
                path = [(int(perm[i]), int(perm[i + 1])) for i in range(n - 1)]
                np.testing.assert_array_equal(RC.label_islands_reference(n, path, rounds), components(n, path))
                m = int(rng.integers(n // 2, 2 * n))
                graph = [tuple(int(x) for x in rng.integers(0, n, 2)) for _ in range(m)]
                np.testing.assert_array_equal(RC.label_islands_reference(n, graph, rounds), components(n, graph))
                # Order independence even before convergence (only min reductions)
                shuffled = [graph[i] for i in rng.permutation(len(graph))]
                np.testing.assert_array_equal(
                    RC.label_islands_reference(n, graph, 1), RC.label_islands_reference(n, shuffled, 1)
                )

    def test_pruning_mode_selection(self):
        rt = self.rt
        pref = rt.UserPreference()
        mode = lambda md, p=pref: rt.plan_scene(md, p).plan.preconditioner.world_pruning_mode  # noqa: E731
        self.assertEqual(mode(self._stack(2)), "off")
        self.assertEqual(mode(self._stack(2, nworld=8)), "world_island")
        self.assertEqual(mode(self._stack(2, nworld=8), dataclasses.replace(pref, priority="high_fidelity")), "world")
        self.assertEqual(mode(self._stack(2, nworld=8, gravity=(0.0, 0.0, 0.0))), "off")
        self.assertEqual(mode(self._stack(2, nworld=8, num_actuators=1)), "off")
        self.assertEqual(mode(self._stack(2, nworld=8, kinematic_bodies=[0])), "off")
        desc = rt.SceneIntrospector.inspect_arrays(
            domains_present=("rigid", "mpm"), num_worlds=8, body_masses=np.ones(2)
        )
        self.assertEqual(rt.PolicySynthesizer.synthesize(desc).preconditioner.world_pruning_mode, "off")
        # Batched rigid scenes keep run-to-run determinism (no sleeping switch any more)
        self.assertTrue(rt.plan_scene(self._stack(2, nworld=256)).plan.preconditioner.rigid_deterministic_sort)

    # -- Row arithmetic -----------------------------------------------------------------------

    def test_row_arithmetic(self):
        RC, rt = self.RC, self.rt
        # p (z / 2) per body reproduces the legacy 8 (small stacks, z = 4) and 24 (piles, isostatic z = 12)
        self.assertEqual(RC.contacts_per_world(100) - RC.FACE_MANIFOLD_POINTS, 24 * 100)
        self.assertEqual(RC.contacts_per_world(100, expected_degree=4) - RC.FACE_MANIFOLD_POINTS, 8 * 100)
        self.assertEqual(RC.support_degree(3), 3)
        self.assertEqual(RC.free_body_rows_needed(1), 3 * (2 + 4))
        # A pair with a mesh piece keeps up to the narrow phase's reduction cap instead of a face manifold
        self.assertEqual(RC.contacts_per_world(0, mesh_pieces=1, mesh_pair_contacts=255), 255 // 2 + 4)
        self.assertEqual(RC.free_body_rows_needed(2, 8, mesh_pieces=1, mesh_pair_contacts=64), 3 * ((8 + 64) * 3 // 2 + 4))
        self.assertEqual(RC.smem_rows_cap(48 * 1024, 1024), (48 * 1024 - 1024) // 4)
        self.assertEqual(RC.smem_rows_cap(1024, 4096), 0)
        self.assertEqual([RC.edge_colors_shannon(d) for d in (1, 2, 8, 16)], [1, 3, 12, 24])
        # Dynamic resize: geometric growth past the demand, never below the current rows + 1
        self.assertEqual(RC.grown_free_body_rows(1000, 600, 1.5), 1500)
        self.assertEqual(RC.grown_free_body_rows(10, 600, 1.0), 601)
        lim = rt.JointMeta(
            kind="revolute",
            joint_index=0,
            parent_body=-1,
            child_body=0,
            axis=(0, 1, 0),
            limits=(-1.0, 1.0),
            stiffness=0.0,
            damping=0.0,
            restitution=0.5,
            frictionloss=0.1,
        )
        md = rt.ModelMetadata(joints=[lim])
        self.assertEqual(RC.articulation_rows_needed(md, limits_enabled=True, friction_enabled=True), 2 + 1 + 24)
        self.assertEqual(RC.articulation_rows_needed(md, limits_enabled=False, friction_enabled=False), 24)
        self.assertEqual(RC.articulation_rows_needed(rt.ModelMetadata(), limits_enabled=True, friction_enabled=True), 1)

    # -- Joint-limit restitution --------------------------------------------------------------

    def test_joint_limit_restitution_mirror(self):
        RC, rt = self.RC, self.rt
        dt = 1.0 / 240.0
        # One limit row of a unit-response DOF touching its bound: PGS projection lam = max(0, -(J v + rhs) / D)
        for e in (0.0, 0.3, 0.8, 1.0):
            v_in = -2.0
            rhs, rebound = RC.joint_limit_rebound_rhs(e, v_in, 0.0, dt, 0.05, 0.0, slop=1.0e-6)
            lam = max(0.0, -(v_in + rhs))
            self.assertAlmostEqual(v_in + lam, -e * v_in if e > 0.0 else 0.0)
            self.assertAlmostEqual(rebound, -e * v_in)
            self.assertEqual(RC.joint_limit_rebound_carry(rebound, v_in + lam), 0.0)  # reached at once
        self.assertEqual(RC.joint_limit_rebound_rhs(0.8, -0.01, 0.0, dt, 0.05, 0.25), (0.25, 0.0))  # below threshold
        self.assertEqual(RC.joint_limit_rebound_rhs(0.8, -1.0, 0.5, dt, 0.05, 0.25), (0.25, 0.0))  # will not reach it
        # Reaches the bound this step: lands at the exact post-impact gap and records the rebound
        phi = 0.002
        rhs, rebound = RC.joint_limit_rebound_rhs(0.8, -1.0, phi, dt, 0.05, phi / dt)
        self.assertAlmostEqual(rebound, 0.8)
        self.assertAlmostEqual(phi - dt * rhs, 0.8 * (1.0 * dt - phi))  # end gap with J v = -rhs
        self.assertGreaterEqual(-rhs, -phi / dt)  # never below the speculative floor
        # The jump the landing step still owes is added to the next step's unconstrained rate
        carry = RC.joint_limit_rebound_carry(rebound, -rhs)
        self.assertAlmostEqual(carry, 1.8 * phi / dt)
        self.assertEqual(RC.joint_limit_rebound_carry(0.8, 1.0), 0.0)  # already leaving faster
        self.assertEqual(RC.joint_limit_rebound_carry(0.0, -1.0), 0.0)
        g_dt = 9.81 * dt
        rhs2, rebound2 = RC.joint_limit_rebound_rhs(0.8, -rhs - g_dt, 0.8 * (dt - phi), dt, 0.05, 1.0, carry=carry)
        self.assertAlmostEqual(-rhs2, 0.8 - g_dt)  # rebound speed less this step's free deceleration
        self.assertEqual(rebound2, 0.0)
        # A row resting on its bound under gravity (entering rate 0) meets it at |a| dt / 2: no rebound
        self.assertEqual(RC.joint_limit_rebound(0.8, -g_dt, 0.0, dt, g_dt, start_rate=0.0), (False, 0.0, 0.0))
        self.assertAlmostEqual(RC.joint_limit_rebound_rhs(1.7, -1.0, 0.0, dt, 0.0, 0.0)[0], -1.0)  # clamped to e = 1
        # A violated row keeps its position correction: floor max(e |u|, beta |phi| / dt)
        beta, pen = 0.2, -0.05
        rhs3, _ = RC.joint_limit_rebound_rhs(0.5, -0.1, pen, dt, 0.0, beta * pen / dt)
        self.assertAlmostEqual(-rhs3, max(0.05, -beta * pen / dt))
        bob = self._prim("box", (0.5, 0, 1.0), {"half_extents_m": [0.05] * 3}, static=False, body=0)
        hinge = rt.JointMeta(
            kind="revolute",
            joint_index=0,
            parent_body=-1,
            child_body=0,
            axis=(0, 1, 0),
            limits=(-1.0, 1.0),
            stiffness=0.0,
            damping=0.0,
            restitution=0.8,
            anchor=(0.0, 0.0, 1.0),
            dof_index=0,
        )
        md = rt.ModelMetadata(primitives=[bob], joints=[hinge], bodies_per_world=1)
        self.assertAlmostEqual(RC.joint_limit_restitution_threshold(md, dt), 9.81 * dt / 0.5)
        slider = dataclasses.replace(hinge, kind="prismatic")
        self.assertAlmostEqual(
            RC.joint_limit_restitution_threshold(dataclasses.replace(md, joints=[slider]), dt), 9.81 * dt
        )
        self.assertEqual(RC.joint_limit_restitution_threshold(dataclasses.replace(md, gravity=(0, 0, 0)), dt), 0.0)
        recipe = self.RB.joint_limit_restitution_recipe(md, rt.UserPreference())
        self.assertEqual(recipe["dofs"], [(0, 0.8)])
        self.assertIsNone(
            self.RB.joint_limit_restitution_recipe(
                dataclasses.replace(md, joints=[dataclasses.replace(hinge, restitution=0.0)]), rt.UserPreference()
            )
        )

    def test_joint_limit_multi_bounce(self):
        """A zero-gravity slider bouncing between its limits: zero penetration, rebound ratio e at every impact and
        end-of-step positions on the exact bounce (no phase lead from turning a step early)."""
        RC = self.RC
        dt, lo, hi, e = 1.0 / 240.0, -0.1, 0.1, 0.8

        def run(rule_e, steps=960, accel=0.0, q0=0.0, v0=1.0, threshold=0.0):
            q, v, carry = q0, v0, [0.0, 0.0]
            qs, vs = [q], [v]
            for _ in range(steps):
                v_hat = v + accel * dt
                lower, upper, rebound = -math.inf, math.inf, [0.0, 0.0]
                for side, sign, phi in ((0, 1.0, q - lo), (1, -1.0, hi - q)):
                    bias = phi / dt if phi >= 0.0 else 0.2 * phi / dt
                    rhs, rebound[side] = RC.joint_limit_rebound_rhs(
                        rule_e, sign * v_hat, phi, dt, threshold, bias, start_rate=sign * v, carry=carry[side]
                    )
                    if sign > 0.0:
                        lower = max(lower, -rhs)
                    else:
                        upper = min(upper, rhs)
                v = min(max(v_hat, lower), upper)
                carry = [RC.joint_limit_rebound_carry(rebound[0], v), RC.joint_limit_rebound_carry(rebound[1], -v)]
                q += v * dt
                qs.append(q)
                vs.append(v)
            return np.array(qs), np.array(vs)

        def exact(t):
            q, v, tt = 0.0, 1.0, 0.0
            while True:
                t_hit = ((hi if v > 0.0 else lo) - q) / v
                if tt + t_hit > t:
                    return q + v * (t - tt)
                tt += t_hit
                q, v = (hi if v > 0.0 else lo), -e * v

        qs, vs = run(e)
        self.assertLessEqual(qs.max(), hi + 1.0e-12)
        self.assertGreaterEqual(qs.min(), lo - 1.0e-12)
        # Settled speed after each impact (the impact step itself carries the step-averaged velocity)
        flips = [i for i in range(2, len(vs)) if np.sign(vs[i]) != np.sign(vs[i - 2]) and vs[i] * vs[i - 1] > 0.0]
        speeds = [abs(vs[i]) for i in flips]
        self.assertGreaterEqual(len(speeds), 5)
        for k, s in enumerate(speeds):
            self.assertAlmostEqual(s, e ** (k + 1), places=9)
        t = np.arange(len(qs)) * dt
        self.assertLess(float(np.max(np.abs(qs - np.array([exact(x) for x in t])))), 1.0e-9)
        # Inelastic limits stop at the bound without penetrating
        q0, v0 = run(0.0, steps=120)
        self.assertLessEqual(q0.max(), hi + 1.0e-12)
        self.assertAlmostEqual(v0[-1], 0.0)
        # Under gravity (slider dropped 0.15 m onto its lower bound, threshold |g| dt): successive apex heights
        # shrink by e^2, nothing penetrates, and the series comes to rest without restitutive jitter
        g = 9.81
        for e_g in (0.5, 0.8):
            qg, vg = run(e_g, steps=2400, accel=-g, q0=0.05, v0=0.0, threshold=g * dt)
            self.assertGreaterEqual(qg.min(), lo - 1.0e-12)
            apex = [qg[i] - lo for i in range(1, len(qg) - 1) if vg[i - 1] > 0.0 >= vg[i]]
            self.assertGreaterEqual(len(apex), 3)
            self.assertLess(abs(apex[0] - e_g * e_g * 0.15), g * dt * dt)
            for k in range(2):
                self.assertLess(abs(apex[k + 1] / apex[k] - e_g * e_g), 0.02)
            self.assertEqual(float(np.max(np.abs(vg[-120:]))), 0.0)
            self.assertAlmostEqual(qg[-1], lo, places=9)
        # Perfectly elastic limits keep bouncing (no energy drain beyond the flight's own discretisation)
        q1, v1 = run(1.0, steps=1440, accel=-g, q0=0.05, v0=0.0, threshold=g * dt)
        apex1 = [q1[i] - lo for i in range(1, len(q1) - 1) if v1[i - 1] > 0.0 >= v1[i]]
        self.assertGreaterEqual(len(apex1), 4)
        self.assertGreater(min(apex1[k + 1] / apex1[k] for k in range(len(apex1) - 1)), 0.999)

    # -- Dynamic CFL frame schedule -----------------------------------------------------------

    def test_body_world_layout(self):
        layout = self.RD.body_world_layout
        # A single-world model finalized without a world context: its bodies are world 0's
        cw, local = layout(np.array([-1, -1, -1]), None, 1, 3)
        self.assertEqual((cw.tolist(), local.tolist()), ([0, 0, 0], [0, 1, 2]))
        cw, local = layout(np.array([0, 0, 1, 1]), np.array([0, 2]), 2, 2)
        self.assertEqual((cw.tolist(), local.tolist()), ([0, 0, 1, 1], [0, 1, 0, 1]))
        # With several worlds a body outside every world has no metadata entry (no CFL contribution)
        cw, local = layout(np.array([-1, 0, 1]), np.array([1, 2]), 2, 1)
        self.assertEqual((cw.tolist(), local.tolist()), ([-1, 0, 1], [-1, 0, 0]))

    def test_cfl_frame_schedule_replay(self):
        """Ball accelerated from rest by 146 m/s^2 onto a 4 mm static slab (r = 11.4 mm, B = 1).

        The bound reproduces the engine's reported gap (2.54 mm), K_max = 16 and initial gate (8.69 mm, k0 = 8). With
        the frame readback the twin refines to K = 16 before the impact and every sub-step sweeps less than
        gap + t / 2. With a readback that never sees the body (bodies outside any world skipped), the level drops to
        K = 1 at frame L + 1, reproducing the GPU frames 0.464, 0.443, 0.382, 0.275, 0.128 m and a sweep of ~10x the
        bound: the centre crosses the slab in one step.
        """
        RC, rt = self.RC, self.rt
        g, r, half, z0 = 146.0, 0.0114, 0.002, 0.464
        slab = self._prim("box", (0, 0, 0), {"half_extents_m": [0.2, 0.2, half]}, static=True)
        ball = self._prim("sphere", (0, 0, z0), {"radius_m": r}, static=False, body=0, mass=0.04)
        md = rt.ModelMetadata(primitives=[slab, ball], bodies_per_world=1, gravity=(0.0, 0.0, -g))
        pref = rt.UserPreference(substep_dt_s=1.0 / 240.0, substeps_per_frame=4)
        b = self.RB.cfl_recipe(md, pref)
        self.assertAlmostEqual(b["gap_m"], 2.54e-3, places=4)
        self.assertEqual((b["k_max"], b["k0"], b["lag_frames"]), (16, 8, 1))
        self.assertAlmostEqual(RC.cfl_gap_gate(b, b["k0"]), 8.69e-3, places=4)
        self.assertEqual(RC.cfl_frame_levels(b, [0.0, 0.0, 9.0, 0.5]), [8, 8, 1, 1])
        t_eff = b["body_thickness_eff_m"][0]
        bound = b["gap_m"] + 0.5 * t_eff

        def replay(sees_body):
            dt, z, v, etas, levels, frames, worst = b["dt_s"], z0, 0.0, [], [], [z0], 0.0
            for f in range(12):
                k = RC.cfl_frame_levels(b, etas + [0.0])[f]
                levels.append(k)
                eta_f = 0.0
                for _ in range(pref.substeps_per_frame):
                    for _ in range(k):
                        v -= g * dt / k
                        z += v * dt / k
                        worst = max(worst, abs(v) * dt / k / bound)
                        if z - r <= half + b["gap_m"]:
                            return levels, frames, worst
                    eta_f = max(eta_f, RC.cfl_measured_eta(b, abs(v), t_eff) if sees_body else 0.0)
                etas.append(eta_f)
                frames.append(z)
            raise AssertionError("no impact")

        levels, _, worst = replay(True)
        self.assertEqual(levels[:3], [8, 8, 8])
        self.assertEqual(levels[-1], 16)
        self.assertLess(worst, 1.0)
        levels, frames, worst = replay(False)
        self.assertEqual(levels[2:], [1] * (len(levels) - 2))
        np.testing.assert_allclose(frames[:5], [0.464, 0.443, 0.382, 0.275, 0.128], atol=1.5e-3)
        self.assertGreater(worst * bound, r + half + b["gap_m"])

    def test_cfl_diagnostics_tally(self):
        eng = self.rt.WillSimEngine
        stub = SimpleNamespace(cfl_K=8, _cfl_tally=True, _cfl_k_hist={}, _cfl_eta_seen=4.5, cfl_bound={}, extra={})
        eng._tally_cfl(stub, 4)
        stub.cfl_K = 16
        eng._tally_cfl(stub, 8)
        stub._cfl_tally = False
        eng._tally_cfl(stub, 100)  # pure-timing substeps are not counted
        eng._publish_cfl_diagnostics(stub)
        self.assertEqual(stub.extra["steel_cfl_k_hist"], {"8": 4, "16": 8})
        self.assertEqual(stub.extra["steel_cfl_eta_max"], 4.5)
        # Without a frame readback (CPU, static level) only the histogram is reported
        cold = SimpleNamespace(cfl_K=8, _cfl_tally=True, _cfl_k_hist={}, _cfl_eta_seen=None, cfl_bound={}, extra={})
        eng._tally_cfl(cold, 4)
        eng._publish_cfl_diagnostics(cold)
        self.assertEqual(cold.extra, {"steel_cfl_k_hist": {"8": 4}})

    # -- Row budget, global-sweep momentum and batch isolation -------------------------------------

    def _pile(self, n, *, nworld=1, half=0.025, **kw):
        """``n`` cubes laid out in layers of 4 x 5 inside a snug static container."""
        cup = self._prim(
            "open_box", (0, 0, 0), {"inner_size_m": [10 * half, 8 * half, 40 * half], "wall_thickness_m": 0.02}, static=True
        )
        cubes = [
            self._prim(
                "box",
                ((i % 5 - 2) * 2 * half, (i // 5 % 4 - 1.5) * 2 * half, half + 2 * half * (i // 20)),
                {"half_extents_m": [half] * 3},
                static=False,
                body=i,
                mass=0.1,
            )
            for i in range(n)
        ]
        return self.rt.ModelMetadata(
            primitives=[self._plane(), cup, *cubes], bodies_per_world=n, num_worlds=nworld, **kw
        )

    def test_rows_follow_scene_not_capacity(self):
        """A contact-capacity request scales the global contact buffer only: the per-world rows (and so the sweep's
        shared memory and path) are the scene's physical need at 1x and 10x capacity alike."""
        RC, RB, rt = self.RC, self.RB, self.rt
        md = self._pile(16)
        pref = rt.UserPreference()
        planned = rt.plan_scene(md, pref)
        deg = planned.descriptor.expected_max_contact_degree
        rows, contacts = {}, {}
        for cap in (None, 2048, 20480):
            p = dataclasses.replace(pref, capacity_override=None if cap is None else {"max_contacts": cap})
            cfg = RB.steel_recipe(md, planned.descriptor, planned.plan, p, rows_cap=12159, cuda=True)
            rows[cap], contacts[cap] = cfg["fb_max"], cfg["contact_max"]
        self.assertEqual(len(set(rows.values())), 1, rows)
        self.assertEqual(rows[None], RC.free_body_rows_needed(16, deg))
        self.assertEqual((contacts[2048], contacts[20480]), (2048, 20480))
        self.assertEqual(contacts[None], planned.plan.buffers.rigid_contact_max)
        # Contact manifolds form between shapes: a compound 4-leg table (top + 4 legs) and a load box are 6 pieces,
        # so the rows hold the table's 4 leg manifolds and the load's support (20 contacts observed)
        table = self._prim("compound", (0, 0, 0.11), {"sub_shapes": [{"shape": "box"}] * 5}, static=False, body=0)
        load = self._prim("box", (0.08, 0.04, 0.24), {"half_extents_m": [0.04] * 3}, static=False, body=1)
        md2 = rt.ModelMetadata(primitives=[self._plane(), table, load], bodies_per_world=2)
        self.assertEqual(RC.dynamic_shape_pieces(md2), (6, 0))
        p2 = rt.plan_scene(md2, pref)
        cfg2 = RB.steel_recipe(md2, p2.descriptor, p2.plan, pref)
        self.assertGreaterEqual(cfg2["fb_max"], RC.ROWS_PER_CONTACT * 20)
        # The built model's shape counts (busiest world) replace the metadata estimate; mesh pieces use the
        # narrow phase's per-pair reduction cap
        cfg3 = RB.steel_recipe(md2, p2.descriptor, p2.plan, pref, pieces=(6, 1), mesh_pair_contacts=255)
        self.assertEqual(
            cfg3["fb_max"],
            RC.free_body_rows_needed(6, p2.descriptor.expected_max_contact_degree, mesh_pieces=1, mesh_pair_contacts=255),
        )
        cup = self._prim("open_box", (0, 0, 0), {"inner_size_m": [0.1] * 3}, static=False, body=0)
        cyl = self._prim("hollow_cylinder", (1, 0, 0), {"radius_m": 0.05}, static=False, body=1)
        self.assertEqual(RC.dynamic_shape_pieces(rt.ModelMetadata(primitives=[cup, cyl])), (RC.OPEN_BOX_PIECES, 1))

    def test_row_resize_path(self):
        """Rows grow only when a world requested more than allocated (dynamic resize at host polls); a contact
        buffer resize leaves them unchanged."""
        RB, eng = self.RB, self.rt.WillSimEngine

        class Host:
            def __init__(self, values):
                self.values = np.asarray(values)

            def numpy(self):
                return self.values

        solver = SimpleNamespace(
            constraint_overflow=Host([False, True, False]), _mf_slot_counter=Host([10, 900, 40]), _free_body_constraint_max=600
        )
        self.assertEqual(RB.steel_row_demand(solver), 900)
        solver.constraint_overflow = Host([False, False, False])
        self.assertIsNone(RB.steel_row_demand(solver))  # nothing dropped
        solver.constraint_overflow = Host([True, False, False])
        solver._mf_slot_counter = Host([10, 500, 40])
        self.assertIsNone(RB.steel_row_demand(solver))  # contact-buffer loss, rows suffice
        self.assertEqual(RB.grown_free_body_constraint_max(900, 600), math.ceil(900 * self.LC.CONTACT_GROWTH_FACTOR))

        rebuilt = []
        stub = SimpleNamespace(
            model=object(),
            backend="steel",
            steel_cfg={"fb_max": 600, "contact_max": 1000, "nworld": 4},
            _rebuild_steel=lambda: rebuilt.append(True),
            contact_resize_count=0,
            row_resize_count=0,
            report=SimpleNamespace(contact_resize_count=0),
            extra={},
            solver=SimpleNamespace(
                constraint_overflow=Host([False, True]), _mf_slot_counter=Host([0, 900]), _free_body_constraint_max=600
            ),
            # The sub-cycling solver of a world-sliced batch reports its own row requests
            solver_fast=SimpleNamespace(
                constraint_overflow=Host([True, False]), _mf_slot_counter=Host([700, 0]), _free_body_constraint_max=600
            ),
            plan=SimpleNamespace(buffers=SimpleNamespace(allow_dynamic_resize=True)),
        )
        eng.resize_contact_buffers(stub, 4000)
        self.assertEqual((stub.steel_cfg["contact_max"], stub.steel_cfg["fb_max"]), (4000, 600))
        self.assertTrue(eng._maybe_grow_free_body_rows(stub))
        self.assertEqual(stub.steel_cfg["fb_max"], RB.grown_free_body_constraint_max(900, 600))
        self.assertEqual((len(rebuilt), stub.row_resize_count), (2, 1))

    def test_global_sweep_momentum_budget(self):
        """Rows beyond the shared-memory budget keep Nesterov momentum (edge-coloured global sweep), so a ten-layer
        pile is budgeted k_N sweeps, not the plain Gauss-Seidel count."""
        RB, rt = self.RB, self.rt
        md = self._pile(200)
        pref = rt.UserPreference()
        planned = rt.plan_scene(md, pref)
        spill = RB.steel_recipe(md, planned.descriptor, planned.plan, pref, rows_cap=1000, cuda=True)
        self.assertFalse(spill["smem_sweep"])
        self.assertTrue(spill["nesterov_momentum"])
        pgs = spill["pgs"]
        self.assertEqual(pgs["chain_length"], 10)
        self.assertGreater(pgs["k_gs"], 100)
        self.assertEqual(spill["iterations"], pgs["k_nesterov"])
        self.assertLess(spill["iterations"], 100)
        self.assertFalse(pgs["momentum_unavailable"])
        smem = RB.steel_recipe(md, planned.descriptor, planned.plan, pref, rows_cap=10**6, cuda=True)
        self.assertTrue(smem["smem_sweep"] and smem["nesterov_momentum"])
        self.assertEqual(smem["iterations"], spill["iterations"])
        # No momentum off CUDA or in the parallel Jacobi mode: the plain count, reported
        cpu = RB.steel_recipe(md, planned.descriptor, planned.plan, pref, rows_cap=1000, cuda=False)
        self.assertEqual((cpu["iterations"], cpu["pgs"]["momentum_unavailable"]), (pgs["k_gs"], True))
        jacobi = dataclasses.replace(
            planned.plan,
            preconditioner=dataclasses.replace(planned.plan.preconditioner, rigid_pgs_mode="parallel_global_jacobi"),
        )
        self.assertFalse(RB.steel_recipe(md, planned.descriptor, jacobi, pref, rows_cap=1000, cuda=True)["nesterov_momentum"])

    def test_colored_sweep_momentum_reference(self):
        """Projected Nesterov momentum with gradient restart on the edge-colored sweep (NumPy mirror of the kernels):
        a stack converges in about k_N sweeps instead of k_GS, the start points stay feasible and the impulse error
        never exceeds its initial value."""
        RC, EC = self.RC, self.EC
        g_dt = 9.81 / 240.0
        for masses in ([1.0] * 5, [1.0] * 10, [1.0] * 16, [1.0, 1.0, 1.0, 100.0]):
            n = len(masses)
            a = RC.chain_delassus(masses, [[0.5] * 3] * n)
            # Rows per interface (4-point manifold) between body j - 1 (-1: ground) and body j
            body_a = np.repeat(np.arange(n) - 1, RC.FACE_MANIFOLD_POINTS)
            body_b = np.repeat(np.arange(n), RC.FACE_MANIFOLD_POINTS)
            colors, _ = EC.edge_color_contacts_cpu(body_a, body_b)
            self.assertTrue(EC.verify_edge_coloring_cpu(body_a, body_b, colors))
            rhs = np.where(body_a < 0, -g_dt, 0.0)  # free fall closes only the ground rows
            rho = RC.gs_energy_contraction(a)
            k_gs, k_n = RC.gs_iterations(rho, 1.0e-3), RC.nesterov_iterations(rho, 1.0e-3)
            ref = EC.colored_pgs_reference(a, rhs, colors, 40 * k_gs)[-1]

            def errors(hist):
                with np.errstate(all="ignore"):
                    e = np.array([float((h - ref) @ a @ (h - ref)) for h in hist])
                return e / e[0]

            plain = errors(EC.colored_pgs_reference(a, rhs, colors, 2 * k_n))
            hist = EC.colored_pgs_reference(a, rhs, colors, 2 * k_n, momentum=True)
            accel = errors(hist)
            reached = int(np.argmax(accel <= 1.0e-3))
            self.assertGreater(reached, 0)
            self.assertLessEqual(reached, math.ceil(1.5 * k_n), (masses, reached, k_n))
            self.assertGreater(plain[reached], 10.0 * 1.0e-3)  # the plain sweep is far from converged there
            self.assertTrue(np.all(hist >= 0.0))
            self.assertLessEqual(float(accel.max()), 1.0 + 1.0e-12)
        # A forced restart (friction switching on) drops the momentum for that sweep
        a = RC.chain_delassus([1.0] * 3, [[0.5] * 3] * 3)
        cols = np.arange(12) % 8
        rhs = -np.ones(12) * g_dt
        h_free = EC.colored_pgs_reference(a, rhs, cols, 6, momentum=True)
        h_restart = EC.colored_pgs_reference(a, rhs, cols, 6, momentum=True, restart_iteration=3)
        np.testing.assert_array_equal(h_free[:3], h_restart[:3])
        self.assertFalse(np.array_equal(h_free[4:], h_restart[4:]))

    def test_batch_isolation_bounds(self):
        """What a world sees is a function of that world (or of the authored scene): per-world initial overrides of
        other worlds change neither the contact gap nor the gate of the calls that advance slow worlds."""
        RC, RB, rt = self.RC, self.RB, self.rt
        pref = rt.UserPreference()
        clean = self._stack(3, nworld=64)
        mixed = dataclasses.replace(
            clean,
            world_initial_overrides={
                17: {b: {"vel": [28.0, 0.0, 0.0]} for b in range(3)},
                43: {0: {"vel": [0.0, 30.0, -5.0], "pos": [40.0, 0.0, 0.05]}},
            },
        )
        bc, bm = RC.cfl_bound(clean, pref), RC.cfl_bound(mixed, pref)
        self.assertEqual(bc["gap_m"], bm["gap_m"])
        self.assertEqual(bc["scene_extent_m"], bm["scene_extent_m"])
        self.assertEqual(bc["vhat_base_m_s"], bm["vhat_base_m_s"])
        self.assertGreater(bm["vhat_m_s"], 10.0 * bc["vhat_m_s"])
        self.assertGreater(bm["k_max"], 1)
        # Calls at the substep (slow worlds, or every world when none is sub-cycled) gate by the authored bound
        self.assertEqual(RC.cfl_gap_gate(bc, 1), RC.cfl_gap_gate(bm, 1))
        self.assertAlmostEqual(RC.cfl_gap_gate(bm, 1), bm["gap_m"] + bm["vhat_base_m_s"] * bm["dt_s"])
        # Sub-cycled calls advance the fast worlds with the bound over every world's initial state
        self.assertAlmostEqual(RC.cfl_gap_gate(bm, 4), bm["gap_m"] + bm["vhat_m_s"] * bm["dt_s"] / 4)
        # Scene constants of the Steel configuration do not see the overrides either
        pc, pm = rt.plan_scene(clean, pref), rt.plan_scene(mixed, pref)
        cc = RB.steel_recipe(clean, pc.descriptor, pc.plan, pref, rows_cap=12000, cuda=True)
        cm = RB.steel_recipe(mixed, pm.descriptor, pm.plan, pref, rows_cap=12000, cuda=True)
        for key in ("iterations", "nesterov_momentum", "fb_max", "contact_max", "restitution_velocity_threshold"):
            self.assertEqual(cc[key], cm[key], key)
        self.assertEqual(cc["world_pruning"], cm["world_pruning"])
        # Engine: the per-call gate of a sliced substep (slow call first, then K fast calls)
        calls = rt.WillSimEngine._steel_calls(SimpleNamespace(cfl_K=4, cfl_any_slow=True), bm["dt_s"])
        gates = [RC.cfl_gap_gate(bm, k) for _, _, k in calls]
        self.assertEqual(gates[0], RC.cfl_gap_gate(bc, 1))
        # Whatever the schedule, a substep labels its islands once, from its first collision pass (start state)
        for k_level, any_slow in ((1, False), (4, True), (4, False)):
            log = []
            main = SimpleNamespace(step=lambda *a: log.append(("solve", a[-1])), contact_gap_gate=None)
            fast_solver = SimpleNamespace(step=lambda *a: log.append(("solve_fast", a[-1])), contact_gap_gate=None)
            rt_stub = SimpleNamespace(
                begin_substep=lambda: log.append("begin"),
                label_islands=lambda contacts, sb: log.append(("label", len([e for e in log if e == "collide"]))),
                post_solve=lambda s_in, s_out, dt_c, mode: log.append(("post", mode)),
                end_substep=lambda state: log.append("end"),
            )
            stub = SimpleNamespace(
                cfl_K=k_level,
                cfl_any_slow=any_slow,
                rigid_rt=rt_stub,
                state_0=SimpleNamespace(clear_forces=lambda: None),
                state_1=None,
                pipe=SimpleNamespace(collide=lambda s, c: log.append("collide")),
                contacts=object(),
                cfl_bound=bm,
                solver=main,
                solver_fast=fast_solver,
                steel_observables=None,
                steel_observables_fast=None,
                steel_observables_last=None,
                control=None,
                model=SimpleNamespace(shape_body=None),
                metadata=SimpleNamespace(kinematic_bodies=[]),
                step_index=0,
                sim_time=0.0,
            )
            stub._steel_calls = lambda dt, s=stub: rt.WillSimEngine._steel_calls(s, dt)
            stub._swap = lambda: None
            rt.WillSimEngine._steel_substep(stub, bm["dt_s"], rt.StepHooks(), capture=True)
            labels = [e for e in log if isinstance(e, tuple) and e[0] == "label"]
            self.assertEqual(labels, [("label", 1)], (k_level, any_slow, log))
            self.assertEqual((log[0], log[-1]), ("begin", "end"))
            # Calls at the substep step the main solver (its history only sees the worlds they advance); sub-cycled
            # calls step the second solver
            solves = [e for e in log if isinstance(e, tuple) and e[0].startswith("solve")]
            dt = bm["dt_s"]
            expect = {
                (1, False): [("solve", dt)],
                (4, True): [("solve", dt)] + [("solve_fast", dt / 4)] * 4,
                (4, False): [("solve_fast", dt / 4)] * 4,
            }[(k_level, any_slow)]
            self.assertEqual(solves, expect)
            if k_level == 1 or any_slow:
                self.assertEqual(main.contact_gap_gate, RC.cfl_gap_gate(bc, 1))
        # The device slices worlds by the class of the frame the host level comes from (published per slot)
        src = (SRC_ROOT / "runtime" / "builders" / "rigid_device.py").read_text()
        self.assertIn("world_fast_published[w] = 1", src)
        self.assertIn("self._wp.copy(self.world_fast, self._world_fast_published[slot])", src)

    # -- Registry, plan and opt-in surfaces ----------------------------------------------------

    def test_registry_retirements(self):
        LC = self.LC
        reg = LC.registry()
        self.assertEqual(len(RETIRED), 46)
        for name in RETIRED:
            self.assertNotIn(name, reg)
            self.assertFalse(hasattr(LC, name), name)
        keep = [e for e in reg.values() if e.retire_in == LC.NON_RETIRING]
        # 46 Stage-3.1 entries plus the Stage-3.2 algorithmic-policy / physical-convention ones (prefixed justification)
        # and the Stage-3.3 continuum grid sizing / capacity / sampling-convention / guard entries
        # (v1.1 retired the seal resolution and the voxel-per-spacing of the sub-voxel clearance ratio)
        continuum = {"QUAT_NORM_EPS", "AXIS_NORM_EPS", "INTROSPECT_SPACING_FLOOR_M", "INTROSPECT_PARTICLE_VOLUME_FLOOR_M3"}
        continuum_keep = [e for e in keep if e.name.startswith("MPM_") or e.name in continuum]
        self.assertEqual(len(continuum_keep), 28)
        for retired in ("SEAL_RESOLUTION_VOXELS", "INTROSPECT_VOXEL_PER_SPACING"):
            self.assertNotIn(retired, reg)
        # v1.1 Step 3 reclassified five tri-media / VBD entries as non-retiring (guards, authoring defaults, capacity)
        trimedia_keep = {"GRAVITY_EPS_M_S2", "DEFAULT_CLOTH_SIZE_M", "VBD_DEFAULT_CLOTH_THICKNESS_M",
                         "TRIMEDIA_SOFT_CONTACT_BUFFER_MIN", "TRIMEDIA_SOFT_CONTACT_BUFFER_PER_PARTICLE"}
        self.assertEqual({e.name for e in keep if e.name in trimedia_keep}, trimedia_keep)
        rigid_keep = [e for e in keep if not e.justification.startswith(("policy:", "physics:")) and e not in continuum_keep
                      and e.name not in trimedia_keep]
        self.assertEqual(len(rigid_keep), 46)
        self.assertTrue(all(e.justification for e in keep))
        self.assertNotIn("3.1", {e.retire_in for e in reg.values()})
        for path in sorted((SRC_ROOT / "runtime").rglob("*.py")):
            src = path.read_text()
            for name in RETIRED:
                self.assertNotIn(f"LC.{name}", src, f"{path.name} uses retired {name}")

    def test_plan_whitelist_and_metadata(self):
        rt = self.rt
        fields = {f.name for f in dataclasses.fields(rt.PreconditionerPlan)}
        self.assertEqual(
            fields,
            {
                "mpm_solver",
                "elastic_precond",
                "elastic_sa_omega",
                "elastic_max_precond_reuse",
                "rigid_pgs_mode",
                "rigid_deterministic_sort",
                "world_pruning_mode",
            },
        )
        self.assertNotIn("legacy_padding_bodies", {f.name for f in dataclasses.fields(rt.ModelMetadata)})
        desc_fields = {f.name for f in dataclasses.fields(rt.SceneDescriptor)}
        self.assertTrue({"max_support_chain", "chain_mass_ratio"} <= desc_fields)
        adapter = REPO_ROOT / "eval_v4" / "adapters" / "willsim_adapter.py"
        if adapter.is_file():
            src = adapter.read_text()
            self.assertNotIn("parked_body_ids", src)
            self.assertLess(len(src.splitlines()), 800)

    def _defaults(self, path, cls_name, fn_name):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == fn_name:
                        args = item.args
                        out = {}
                        for a, d in zip(args.kwonlyargs, args.kw_defaults):
                            try:
                                out[a.arg] = ast.literal_eval(d) if d is not None else None
                            except ValueError:
                                out[a.arg] = ast.dump(d)
                        return out
        raise AssertionError(f"{cls_name}.{fn_name} not found")

    def test_opt_in_solver_and_pipeline_surface(self):
        steel = SRC_ROOT / "solvers" / "steel" / "solver_steel.py"
        kw = self._defaults(steel, "SolverSteel", "__init__")
        self.assertIs(kw["joint_limit_restitution"], False)
        self.assertEqual(kw["joint_limit_restitution_velocity_threshold"], 0.0)
        self.assertIsNone(kw["mf_gs_shared_budget_bytes"])
        self.assertIs(kw["enable_sleeping"], False)
        src = steel.read_text()
        self.assertIn('name="joint_limit_restitution"', src)
        kernels = (SRC_ROOT / "solvers" / "steel" / "kernels.py").read_text()
        for name in (
            "apply_world_joint_limit_restitution",
            "apply_fused_diagonal_joint_limit_restitution",
            "apply_sparse_diagonal_joint_limit_restitution",
        ):
            self.assertIn(f"def {name}(", kernels)
            self.assertIn(name, src)
            self.assertIn("rebound_carry", kernels[kernels.index(f"def {name}(") :][:2000])
        self.assertIn("def joint_limit_rebound(", kernels)
        self.assertIn("def clear_joint_limit_rebound_carry(", kernels)
        self.assertIn("joint_limit_restitution requires joint_limit_activation_gap=inf", src)
        pipe = self._defaults(SRC_ROOT / "sim" / "collide.py", "CollisionPipeline", "__init__")
        self.assertIsNone(pipe["body_frozen"])
        # Global-sweep momentum: opt-in on the coloring workspace, enabled only by SolverSteel(nesterov_momentum=True)
        ec = self._defaults(SRC_ROOT / "solvers" / "steel" / "edge_colored_pgs.py", "EdgeColoredParallelPGS", "__init__")
        self.assertIs(ec["momentum"], False)
        self.assertIs(ec["deterministic"], True)
        self.assertIs(kw["nesterov_momentum"], False)
        self.assertIn("momentum=self._nesterov_momentum", src)
        self.assertIn("momentum = use_ec and self._edge_colored_pgs.momentum", src)


if __name__ == "__main__":
    unittest.main()
