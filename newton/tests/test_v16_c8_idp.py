# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.6 W1 (KNOWN_ISSUES C8): the discrete properties behind the IDP energy-pump fix.

- Packed-lattice capacity (NumPy twin, no Warp): a fluid packed against a wall at any fractional offset of the
  half-box lattice deposits exactly the shifted half-box quadrature of
  ``density_measurement.free_kernel_shifted_midpoint_mass`` (shift from the crossing between the last free and the first
  blocked half box, ``phase_fraction_idp.make_capacity_alignment_kernel``); the unshifted quadrature misreads it.
- End to end (Warp CPU, SolverImplicitMPM): a packed liquid block at rest in a box tank whose walls lie at fractional
  cell offsets is not moved by the IDP; a void enclosed by liquid is filled without lifting the free surface.
- Static: no atomics in the new kernels.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import pathlib
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MPM = ROOT / "_src" / "solvers" / "implicit_mpm"
HAS_WARP = importlib.util.find_spec("warp") is not None


def _bspline(x):
    """Quadratic B-spline (``rasterized_collisions.quadratic_bspline``)."""
    a = np.abs(x)
    return np.where(a < 0.5, 0.75 - a * a, np.where(a < 1.5, 0.5 * (1.5 - a) ** 2, 0.0))


def _packed_deposit_1d(wall, cell_center):
    """1D deposit at a cell centre (cells of size 1) of a fluid packed against a wall at ``wall`` (fluid at x > wall):
    particle centres at wall + 1/4 + k/2, each half a cell long."""
    sites = wall + 0.25 + 0.5 * np.arange(0, 12)
    return float(np.sum(0.5 * _bspline(sites - cell_center)))


def _half_box_capacity_1d(wall, cell_center, shift):
    """1D capacity twin: free half boxes (centre at or beyond the wall) of the cells around, points moved by shift."""
    centers = np.floor(cell_center) + 0.5 + 0.5 * np.arange(-8, 16) - 0.25
    free = centers >= wall
    return float(np.sum(0.5 * _bspline(centers[free] + shift - cell_center)))


def _alignment_shift_1d(wall, cell_center):
    """``make_capacity_alignment_kernel`` along one axis: the free/blocked transition nearest the cell centre, surface
    crossing t from the free half-box centre, shift toward * (t - 1/4) with toward = +1 when the blocked box lies in +x."""
    centers = np.floor(cell_center) + 0.5 + np.array([-1.25, -0.75, -0.25, 0.25, 0.75, 1.25])
    free = centers >= wall
    best, value = 1.5, 0.0
    for i in range(1, 6):
        if free[i] != free[i - 1]:
            j_free, j_blocked = (i, i - 1) if free[i] else (i - 1, i)
            distance = abs(centers[j_free] - (np.floor(cell_center) + 0.5))
            if distance < best:
                t = abs(centers[j_free] - wall)
                toward = 1.0 if j_blocked > j_free else -1.0
                best, value = distance, toward * (t - 0.25)
    return value


class TestPackedLatticeCapacity(unittest.TestCase):
    OFFSETS = (0.0, 0.07, 0.125, 0.2095, 0.25, 0.29, 0.375, 0.4999, 0.5, 0.71, 0.875)

    def test_shifted_quadrature_is_the_packed_deposit(self):
        for offset in self.OFFSETS:
            wall = 3.0 + offset
            for c in np.arange(2.5, 7.5, 1.0):
                if c + 1.5 < wall:
                    continue  # no fluid in the stencil
                shift = _alignment_shift_1d(wall, c)
                self.assertGreater(shift, -0.25 - 1e-12)
                self.assertLessEqual(shift, 0.25 + 1e-12)
                deposit = _packed_deposit_1d(wall, c)
                capacity = _half_box_capacity_1d(wall, c, shift)
                self.assertAlmostEqual(capacity, deposit, places=12, msg=f"offset {offset} cell {c}")

    def test_unshifted_quadrature_misreads_off_lattice_walls(self):
        worst = 0.0
        for c in np.arange(2.5, 7.5, 1.0):
            worst = max(worst, abs(_half_box_capacity_1d(3.125, c, 0.0) - _packed_deposit_1d(3.125, c)))
        self.assertGreater(worst, 1.0e-2)

    def test_interior_lattice_sum_is_shift_invariant(self):
        for shift in (-0.2, -0.1, 0.0, 0.13, 0.25):
            centers = 0.5 + 0.5 * np.arange(-8, 8) - 0.25
            self.assertAlmostEqual(float(np.sum(0.5 * _bspline(centers + shift - 0.5))), 1.0, places=12)

    def test_corner_is_separable(self):
        # Two walls (x and y): per-axis shifts reproduce the 2D packed deposit
        wx, wy = 2.0 + 0.125, 2.0 + 0.29
        cx, cy = 2.5, 2.5
        sx, sy = _alignment_shift_1d(wx, cx), _alignment_shift_1d(wy, cy)
        deposit = _packed_deposit_1d(wx, cx) * _packed_deposit_1d(wy, cy)
        capacity = _half_box_capacity_1d(wx, cx, sx) * _half_box_capacity_1d(wy, cy, sy)
        self.assertAlmostEqual(capacity, deposit, places=12)


def _function_source(path: pathlib.Path, name: str) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path.name}")


class TestNoAtomicsInNewKernels(unittest.TestCase):
    def test_new_kernels(self):
        for path, name in (
            (MPM / "phase_fraction_idp.py", "make_capacity_alignment_kernel"),
            (MPM / "phase_fraction_idp.py", "make_enclosed_cell_kernels"),
            (MPM / "phase_fraction_idp.py", "_density_residual"),
            (MPM / "phase_fraction_idp.py", "_static_segment_crossing"),
            (MPM / "density_measurement.py", "free_kernel_shifted_midpoint_mass"),
        ):
            self.assertNotIn("wp.atomic", _function_source(path, name), f"{name} in {path.name}")


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestShiftedMidpointMassWarp(unittest.TestCase):
    def test_matches_twin(self):
        import warp as wp

        from newton._src.solvers.implicit_mpm.density_measurement import free_kernel_shifted_midpoint_mass

        @wp.kernel
        def evaluate(offsets: wp.array[wp.vec3], masks: wp.array[wp.uint32], shifts: wp.array[wp.vec3],
                     out: wp.array[float]):
            i = wp.tid()
            out[i] = free_kernel_shifted_midpoint_mass(offsets[i], masks[i], shifts[i])

        rng = np.random.default_rng(7)
        n = 64
        offsets = rng.integers(-1, 2, size=(n, 3)).astype(np.float32)
        masks = rng.integers(0, 256, size=n).astype(np.uint32)
        shifts = rng.uniform(-0.25, 0.25, size=(n, 3)).astype(np.float32)
        out = wp.zeros(n, dtype=float, device="cpu")
        wp.launch(evaluate, dim=n, inputs=[wp.array(offsets, dtype=wp.vec3, device="cpu"),
                                           wp.array(masks, dtype=wp.uint32, device="cpu"),
                                           wp.array(shifts, dtype=wp.vec3, device="cpu")],
                  outputs=[out], device="cpu")
        expected = np.zeros(n)
        for i in range(n):
            for k in range(8):
                if masks[i] & (1 << k):
                    lower = np.array([k // 4, (k // 2) % 2, k % 2]) * 0.5 - 0.5  # density_measurement.half_box_lower
                    center = lower + 0.25 + shifts[i]
                    expected[i] += 0.125 * np.prod(_bspline(center - offsets[i]))
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5, atol=1e-7)


def _tank_case(offset, void=False, h=0.04, gravity=0.0, gap=0):
    """Packed liquid block in a static box tank whose inner walls lie at ``offset`` (cells) on the world lattice."""
    import warp as wp

    import newton
    from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

    r = 0.25 * h
    nx, ny, nz = 10, 9, 8  # particles per axis (block 5 x 4.5 x 4 cells)
    lo = np.array([offset, offset + 0.37, offset + 0.5]) * h
    hi = lo + np.array([nx + gap, ny + gap, nz]) * 2 * r  # gap: empty particle layers at the +x / +y walls
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -gravity))
    SolverImplicitMPM.register_custom_attributes(builder)
    points = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = lo + (np.array([i, j, k]) + 0.5) * 2 * r
                if void and 4 <= i <= 5 and 3 <= j <= 5 and 2 <= k <= 3:
                    continue
                points.append(p)
    for p in points:
        builder.add_particle(wp.vec3(*p), wp.vec3(0.0), mass=1000.0 * (2 * r) ** 3, radius=r)
    model = builder.finalize(device="cpu")
    model.mpm.young_modulus.fill_(1.0e15)
    model.mpm.yield_pressure.fill_(1.0e15)
    model.mpm.tensile_yield_ratio.fill_(1.0)
    config = SolverImplicitMPM.Config()
    config.voxel_size = h
    # Fixed lattice of cells at multiples of h, padded so that the wall cells are allocated (as the tank cards)
    config.grid_type = "fixed"
    config.grid_padding = 2
    config.max_iterations = 20
    config.particle_wall_pushback = True
    config.density_projection = "idp"
    solver = SolverImplicitMPM(model, config=config)
    thickness = 2 * h
    meshes = []
    walls = [
        ((lo[0] - thickness, lo[1] - thickness, lo[2] - thickness), (hi[0] + thickness, hi[1] + thickness, lo[2])),
        ((lo[0] - thickness, lo[1] - thickness, lo[2]), (lo[0], hi[1] + thickness, hi[2] + 4 * h)),
        ((hi[0], lo[1] - thickness, lo[2]), (hi[0] + thickness, hi[1] + thickness, hi[2] + 4 * h)),
        ((lo[0], lo[1] - thickness, lo[2]), (hi[0], lo[1], hi[2] + 4 * h)),
        ((lo[0], hi[1], lo[2]), (hi[0], hi[1] + thickness, hi[2] + 4 * h)),
    ]
    for a, b in walls:
        a, b = np.asarray(a), np.asarray(b)
        box = newton.Mesh.create_box(*(0.5 * (b - a)), duplicate_vertices=False, compute_normals=False,
                                     compute_uvs=False, compute_inertia=False)
        pts = wp.array(box.vertices + 0.5 * (a + b), dtype=wp.vec3, device="cpu")
        meshes.append(wp.Mesh(pts, wp.array(box.indices, dtype=int, device="cpu"), wp.zeros_like(pts)))
    # Zero face thickness: the walls are the mesh surfaces (the default thickness is a fraction of the voxel)
    solver.setup_collider(collider_meshes=meshes, collider_margins=[0.0] * len(meshes))
    return model, solver, hi


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestTankEndToEnd(unittest.TestCase):
    def _step(self, model, solver):
        state_0, state_1 = model.state(), model.state()
        before = state_0.particle_q.numpy().copy()
        solver.step(state_0, state_1, control=None, contacts=None, dt=1.0 / 240.0)
        return before, state_1.particle_q.numpy(), solver.density_projection_diagnostics()

    def test_packed_block_at_fractional_offsets_is_not_moved(self):
        for offset in (0.125, 0.29, 0.71):
            model, solver, _hi = _tank_case(offset)
            before, after, diag = self._step(model, solver)
            moved = float(np.abs(after - before).max())
            self.assertLess(moved, 1e-6 * solver._mpm_model.voxel_size, f"offset {offset}")
            self.assertEqual(int(diag["clamped_count"].numpy()[0]), 0)

    def test_enclosed_void_is_filled_without_lift(self):
        model, solver, hi = _tank_case(0.125, void=True)
        before, after, _diag = self._step(model, solver)
        h = solver._mpm_model.voxel_size
        self.assertGreater(float(np.abs(after - before).max()), 1e-3 * h)
        top = before[:, 2] > hi[2] - 0.5 * h
        # The free surface does not rise (one-sided, the bulk excess would leave through it)
        self.assertLessEqual(float((after[top, 2] - before[top, 2]).mean()), 1e-7)


if __name__ == "__main__":
    unittest.main()
