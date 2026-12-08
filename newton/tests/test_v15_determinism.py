# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.3 Phase 1.5 Track A: atomic-free (bit-identical) sums of the IDP and of the fluid-rigid impulse path.

- static: no float ``atomic_add`` in the IDP, the push-back impulse booking, the coupled wrench / vertex-force harvest
  and the coarse-voxel restriction (integer counters, order-free max/min and the fixed-point overflow sums remain);
- ``SegmentedSum`` (Warp, CPU when available): keyed sums equal the NumPy reference, ignore out-of-range keys, and the
  prepared form reuses one sort for several value arrays;
- NumPy twin of the gathered deposit: per-cell gathers over the binned particles (fixed order) equal the scatter.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MPM = ROOT / "_src" / "solvers" / "implicit_mpm"
COUPLED = ROOT / "_src" / "solvers" / "coupled"
HAS_WARP = importlib.util.find_spec("warp") is not None


def _float_atomic_adds(path: pathlib.Path) -> list[str]:
    """Calls ``wp.atomic_add(arr, ..., value)`` whose value is not an integer literal / fixed-point conversion."""
    tree = ast.parse(path.read_text())
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("atomic_add", "atomic_sub"):
            value = ast.unparse(node.args[-1]) if node.args else ""
            if re.fullmatch(r"-?\d+", value) or value.startswith("_fixed("):
                continue
            bad.append(f"{path.name}:{node.lineno}: {ast.unparse(node)}")
    return bad


class TestNoFloatAtomics(unittest.TestCase):
    def test_idp_and_impulse_path(self):
        for path in (
            MPM / "phase_fraction_idp.py",
            MPM / "segmented_sum.py",
            COUPLED / "coupled_n_kernels.py",
            COUPLED / "domain_adapters.py",
        ):
            bad = _float_atomic_adds(path)
            if path.name == "coupled_n_kernels.py":
                # Cloth support stiffness of the soft-contact list (not a fluid-rigid impulse; see KNOWN_ISSUES)
                bad = [b for b in bad if "out_support_ke" not in b]
            self.assertEqual(bad, [], f"float atomics in {path.name}")

    def test_coarse_voxel_restriction_and_proxy_harvest(self):
        src = (MPM / "coarse_voxel_mg.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "restrict_vec6_pressure_kernel":
                self.assertNotIn("wp.atomic", ast.unparse(node))
        sim = ast.parse((MPM / "solver_implicit_mpm.py").read_text())
        for node in ast.walk(sim):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_harvest_mpm_proxy_wrenches_kernel",
                "_harvest_mpm_proxy_particle_forces_kernel",
            ):
                self.assertNotIn("wp.atomic", ast.unparse(node))

    def test_harvest_reduces_records(self):
        da = (COUPLED / "domain_adapters.py").read_text()
        self.assertEqual(da.count("records.sum.reduce("), 2)
        idp = (MPM / "phase_fraction_idp.py").read_text()
        for needed in ("self._body_sum.reduce(", "self._contact_sum.reduce(", "self._vertex_sum.reduce(",
                       "self._cell_sum.reduce(self.cell_keys, self.residual, self.component_residual_sum"):
            self.assertIn(needed, idp)


def _bspline(x):
    a = np.abs(x)
    return np.where(a < 0.5, 0.75 - a * a, np.where(a < 1.5, 0.5 * (1.5 - a) ** 2, 0.0))


class TestGatherTwin(unittest.TestCase):
    """Dense lattice twin: scatter (per particle, 27 targets) vs gather (per cell over its 27 source buckets)."""

    def test_gather_equals_scatter(self):
        rng = np.random.default_rng(3)
        n = 8
        h = 0.1
        x = rng.uniform(0.15, n * h - 0.15, size=(400, 3))
        vol = rng.uniform(0.5, 1.5, size=400) * (0.5 * h) ** 3
        cell_of = np.floor(x / h).astype(int)
        centers = (cell_of + 0.5) * h
        frac = (x - centers) / h
        alpha_s = np.zeros((n, n, n))
        moment_s = np.zeros((n, n, n, 3))
        for p in range(len(x)):
            for o in np.ndindex(3, 3, 3):
                off = np.array(o) - 1
                t = cell_of[p] + off
                if np.any(t < 0) or np.any(t >= n):
                    continue
                q = frac[p] - off
                w = np.prod(_bspline(q))
                a = w * vol[p] / h ** 3
                alpha_s[tuple(t)] += a
                moment_s[tuple(t)] += a * h * q
        key = (cell_of[:, 0] * n + cell_of[:, 1]) * n + cell_of[:, 2]
        order = np.argsort(key, kind="stable")
        start = np.searchsorted(key[order], np.arange(n ** 3), side="left")
        end = np.searchsorted(key[order], np.arange(n ** 3), side="right")
        alpha_g = np.zeros((n, n, n))
        moment_g = np.zeros((n, n, n, 3))
        for t in np.ndindex(n, n, n):
            for o in np.ndindex(3, 3, 3):
                off = np.array(o) - 1
                src = np.array(t) - off
                if np.any(src < 0) or np.any(src >= n):
                    continue
                s = (src[0] * n + src[1]) * n + src[2]
                for j in range(start[s], end[s]):
                    p = order[j]
                    q = frac[p] - off
                    w = np.prod(_bspline(q))
                    a = w * vol[p] / h ** 3
                    alpha_g[t] += a
                    moment_g[t] += a * h * q
        np.testing.assert_allclose(alpha_g, alpha_s, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(moment_g, moment_s, rtol=1e-12, atol=1e-16)
        # Partition of unity: interior particles deposit their full volume
        self.assertAlmostEqual(alpha_g.sum() * h ** 3, vol.sum(), places=12)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestSegmentedSum(unittest.TestCase):
    def test_keyed_sums_match_reference(self):
        import warp as wp

        from newton._src.solvers.implicit_mpm.segmented_sum import SegmentedSum

        rng = np.random.default_rng(0)
        for dtype, shape in ((float, ()), (wp.vec3, (3,)), (wp.spatial_vector, (6,)), (wp.vec2, (2,))):
            for n, k in ((1, 1), (5, 3), (1000, 7), (3000, 400)):
                keys = rng.integers(-2, k + 2, size=n).astype(np.int32)
                vals = rng.standard_normal((n, *shape)).astype(np.float32)
                s = SegmentedSum(dtype, n, k, device="cpu")
                out = wp.zeros(k, dtype=dtype, device="cpu")
                s.reduce(wp.array(keys, dtype=int, device="cpu"), wp.array(vals, dtype=dtype, device="cpu"), out)
                ref = np.zeros((k, *shape))
                for i in range(n):
                    if 0 <= keys[i] < k:
                        ref[keys[i]] += vals[i]
                np.testing.assert_allclose(out.numpy(), ref, atol=1e-3)

    def test_prepared_sums_reuse_one_sort(self):
        import warp as wp

        from newton._src.solvers.implicit_mpm.segmented_sum import SegmentedSum

        rng = np.random.default_rng(1)
        n, k = 500, 20
        keys = wp.array(rng.integers(-1, k, size=n).astype(np.int32), dtype=int, device="cpu")
        s = SegmentedSum(float, n, k, device="cpu")
        s.prepare(keys, k)
        for _ in range(3):
            vals = rng.standard_normal(n).astype(np.float32)
            out = wp.zeros(k, dtype=float, device="cpu")
            s.reduce_prepared(wp.array(vals, dtype=float, device="cpu"), out)
            ref = np.bincount(np.where(keys.numpy() >= 0, keys.numpy(), k), weights=vals, minlength=k + 1)[:k]
            np.testing.assert_allclose(out.numpy(), ref, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
