# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""v1.7 W1 (P16-13): SolverVBD follows the model's triangle materials after construction.

The elasticity kernel resolves its triangle materials at every launch (``SolverVBD._elastic_tri_materials``): the
model's current ``tri_materials`` array, or with a separately gathered membrane (CPU stvk, stretch duals) its
membrane-zeroed copy, which ``notify_model_changed`` re-derives on the device.

Property tested: a solver whose model gets new triangle materials (array replaced, then notified) steps exactly like a
solver constructed on those materials. Before the fix the plain path kept the array bound at construction.
"""

from __future__ import annotations

import unittest

import numpy as np

try:
    import warp as wp

    import newton

    HAS_WARP = True
except ImportError:  # pragma: no cover
    HAS_WARP = False

DT = 1.0 / 240.0


def _sheet(n=6, L=0.3, E=2.0e5, nu=0.3, t=0.001, rho=500.0, kd=0.01):
    b = newton.ModelBuilder()
    mu = E * t / (2.0 * (1.0 + nu))
    lmbd = E * t * nu / (1.0 - nu * nu)
    b.add_cloth_grid(
        pos=wp.vec3(-0.5 * L, -0.5 * L, 0.5), rot=wp.quat_identity(), vel=wp.vec3(0.0), dim_x=n, dim_y=n,
        cell_x=L / n, cell_y=L / n, mass=rho * t * L * L / float((n + 1) * (n + 1)), tri_ke=mu, tri_ka=lmbd, tri_kd=kd,
        edge_ke=0.0, particle_radius=t,
    )
    for c in (0, n):
        b.particle_mass[c] = 0.0
        b.particle_flags[c] = int(b.particle_flags[c]) & ~int(newton.ParticleFlags.ACTIVE)
    b.color()
    m = b.finalize(device="cpu")
    m.set_gravity((0.0, 0.0, -9.81))
    return m


def _new_materials(model):
    """Stiffer, more damped membrane (same zero / nonzero pattern, so the same kernel specialization)."""
    tri = model.tri_materials.numpy().copy()
    tri[:, 0] *= 4.0
    tri[:, 1] *= 4.0
    tri[:, 2] *= 3.0
    return tri


def _steps(solver, model, n=40):
    s0, s1, ctrl = model.state(), model.state(), model.control()
    for _ in range(n):
        solver.step(s0, s1, ctrl, None, DT)
        s0, s1 = s1, s0
    return s0.particle_q.numpy().copy()


@unittest.skipUnless(HAS_WARP, "warp / newton not importable")
class TestVBDTriMaterialsRefresh(unittest.TestCase):
    def _check(self, **solver_kw):
        # Reference: a solver constructed on the new materials
        ref_model = _sheet()
        tri_new = _new_materials(ref_model)
        ref_model.tri_materials = wp.array(tri_new, dtype=float, device="cpu")
        q_ref = _steps(newton.solvers.SolverVBD(ref_model, iterations=4, **solver_kw), ref_model)
        # Solver constructed on the old materials, then the model's array is replaced and the solver notified
        model = _sheet()
        solver = newton.solvers.SolverVBD(model, iterations=4, **solver_kw)
        model.tri_materials = wp.array(tri_new, dtype=float, device="cpu")
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        q = _steps(solver, model)
        # Same kernel specialization on both sides, so the trajectories agree bit for bit
        self.assertEqual(solver._membrane_gather_kernel is None, True if not solver_kw else False)
        np.testing.assert_array_equal(q, q_ref)
        # A solver left on the old materials does not (the edit matters)
        q_old = _steps(newton.solvers.SolverVBD(_sheet(), iterations=4, **solver_kw), _sheet())
        self.assertGreater(float(np.abs(q_old - q_ref).max()), 1.0e-6)
        return solver, model

    def test_plain_membrane_follows_replaced_array(self):
        # Plain path (no gather): before the fix the elasticity kernel kept the array bound at construction
        solver, model = self._check()
        self.assertIs(solver._tri_materials_elastic, model.tri_materials)

    def test_gathered_membrane_copy_follows_model(self):
        # CPU stvk: the membrane rows are gathered; the elasticity kernel's copy tracks the model with zero membrane
        solver, model = self._check(tri_constitutive_model="stvk")
        expect = model.tri_materials.numpy().copy()
        expect[:, :2] = 0.0
        np.testing.assert_array_equal(solver._tri_materials_elastic.numpy(), expect)


if __name__ == "__main__":
    unittest.main()
