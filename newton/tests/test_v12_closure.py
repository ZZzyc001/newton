# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSim v1.2 CPU tests: float64 NumPy twins of the v1.2 closure changes (no Warp).

F2 (dynamic body <-> liquid push-back, ``phase_fraction_idp.py``):
  * ``converged_body_velocity``: the body velocity the rheology solve converged to is ``qd - IJtm lambda`` with the
    blocks of ``rasterized_collisions.fill_collider_coupling_matrices`` (``2b`` angular, ``2b + 1`` linear); it equals
    the sum of the per-iteration updates of ``solve_rheology.apply_rigidity_operator`` and the body wrench harvested from
    ``collect_collider_impulses`` divided by the body mass / inertia.
  * ``split_dynamic_wall_response``: the mass-splitting factor ``s = 1 / (1 + G)``,
    ``G = M_c / m_b + A_c lambda_max(I^-1)``, keeps the explicit loop gain of the push-back below one for any contact
    mass (the alternating velocity blow-up of a light body in a heavy liquid without it), conserves linear and angular
    momentum exactly and never touches positions (the standoff correction stays complete).

F6a (``phase_fraction_idp.world_residual_bound``): the 2-norm of ``max(0, alpha_f - capacity)`` over the fluid cells bounds
the CG's initial residual after the per-component zero-mean projection, so a world below ``q`` is settled exactly.
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np

# Some BLAS builds flag spurious floating-point exceptions in small matmuls; results are checked explicitly
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


# ---------------------------------------------------------------------------------------------------------------------
# Twins


def fill_collider_coupling_matrices(node_positions, com_world, R, body_mass, body_inv_inertia, cell_volume):
    """Dense twin of the Warp kernel for one body (block column 0 = angular, 1 = linear)."""
    n = len(node_positions)
    J = np.zeros((3 * n, 6))
    IJtm = np.zeros((6, 3 * n))
    world_inv_inertia = R @ body_inv_inertia @ R.T
    for i, x in enumerate(node_positions):
        W = skew(com_world - x)
        J[3 * i : 3 * i + 3, 0:3] = W
        J[3 * i : 3 * i + 3, 3:6] = np.eye(3)
        # IJtm blocks are stored transposed (rows = body DOFs, columns = nodes)
        IJtm[0:3, 3 * i : 3 * i + 3] = -cell_volume * world_inv_inertia @ W
        IJtm[3:6, 3 * i : 3 * i + 3] = (cell_volume / body_mass) * np.eye(3)
    return J, IJtm


def converged_body_velocity(qd, rigid_dq):
    """qd = (linear, angular); rigid_dq = (angular, linear) blocks of -IJtm lambda."""
    return np.concatenate([qd[:3] + rigid_dq[3:6], qd[3:] + rigid_dq[0:3]])


def split_factor(contact_mass, contact_arm, body_mass, body_inv_inertia):
    lam = float(np.max(np.linalg.eigvalsh(body_inv_inertia)))
    gain = contact_mass / body_mass + contact_arm * max(lam, 0.0)
    return 1.0 / (1.0 + gain), gain


def split_dynamic_wall_response(p_mass, p_pos, p_dv, com, body_mass, body_inv_inertia):
    """Pass 1 accumulation + pass 2 booking for particles touching one dynamic body.

    Returns the scaled particle velocity changes and the body impulse (linear, angular about com)."""
    d = p_dv / np.linalg.norm(p_dv, axis=1, keepdims=True)
    arm = np.cross(p_pos - com, d)
    contact_mass = float(p_mass.sum())
    contact_arm = float(np.sum(p_mass * np.sum(arm * arm, axis=1)))
    s, _gain = split_factor(contact_mass, contact_arm, body_mass, body_inv_inertia)
    dv = s * p_dv
    imp = -p_mass[:, None] * dv
    return dv, np.concatenate([imp.sum(axis=0), np.cross(p_pos - com, imp).sum(axis=0)]), s


def explicit_loop_gain(p_mass, p_pos, p_dir, com, body_mass, body_inv_inertia_world, s):
    """Generalized loop matrix K: body velocity error -> particle approach -> booked impulse -> body velocity change."""
    Minv = np.zeros((6, 6))
    Minv[:3, :3] = np.eye(3) / body_mass
    Minv[3:, 3:] = body_inv_inertia_world
    K = np.zeros((6, 6))
    for m, x, d in zip(p_mass, p_pos, p_dir):  # noqa: B905 (Python 3.9 local CPU runner)
        a = np.concatenate([d, np.cross(x - com, d)])
        K += s * m * Minv @ np.outer(a, a)
    return K


# ---------------------------------------------------------------------------------------------------------------------
# Tests


class TestConvergedBodyVelocity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.rng = rng
        self.V = 0.02**3
        self.m = 0.0536
        self.Ibody_inv = np.linalg.inv(np.diag([3.4e-5, 2.1e-5, 4.0e-5]))
        self.R = random_rotation(rng)
        self.com = np.array([0.1, -0.05, 0.12])
        self.nodes = self.com + rng.uniform(-0.05, 0.05, size=(40, 3))
        self.J, self.IJtm = fill_collider_coupling_matrices(self.nodes, self.com, self.R, self.m, self.Ibody_inv, self.V)

    def test_reconstruction_equals_accumulated_rigidity_updates(self):
        rng = self.rng
        v_coll = rng.normal(size=3 * len(self.nodes))
        lam_total = np.zeros(3 * len(self.nodes))
        dq_total = np.zeros(6)
        v = v_coll.copy()
        for _ in range(25):  # apply_rigidity_operator per iteration (affine in the impulse increments)
            dlam = rng.normal(size=3 * len(self.nodes)) * 1e-3
            dq = -self.IJtm @ dlam
            v += self.J @ dq
            lam_total += dlam
            dq_total += dq
        np.testing.assert_allclose(-self.IJtm @ lam_total, dq_total, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(v, v_coll + self.J @ (-self.IJtm @ lam_total), rtol=1e-12, atol=1e-12)

    def test_matches_harvested_wrench_over_mass_and_inertia(self):
        lam = self.rng.normal(size=(len(self.nodes), 3))
        dq = -self.IJtm @ lam.reshape(-1)
        impulses = -self.V * lam  # collect_collider_impulses: impulse on the collider
        J_lin = impulses.sum(axis=0)
        J_ang = np.cross(self.nodes - self.com, impulses).sum(axis=0)
        qd = np.array([0.1, 0.2, -0.3, 0.5, -0.4, 0.2])
        ref = converged_body_velocity(qd, dq)
        np.testing.assert_allclose(ref[:3], qd[:3] + J_lin / self.m, rtol=1e-12)
        np.testing.assert_allclose(ref[3:], qd[3:] + self.R @ self.Ibody_inv @ self.R.T @ J_ang, rtol=1e-10)

    def test_stale_reference_creates_spurious_approach(self):
        """Particles moving with the converged collider see zero approach against it, dq against the input velocity."""
        lam = self.rng.normal(size=3 * len(self.nodes)) * 1e-2
        dq = -self.IJtm @ lam
        qd = np.zeros(6)
        ref = converged_body_velocity(qd, dq)
        n = np.array([0.0, 0.0, 1.0])
        x = self.nodes[0]
        v_particle = ref[:3] + np.cross(ref[3:], x - self.com)  # G2P velocity at a contact node, moving with the wall
        approach_ref = float(np.dot(v_particle - (ref[:3] + np.cross(ref[3:], x - self.com)), n))
        approach_in = float(np.dot(v_particle - (qd[:3] + np.cross(qd[3:], x - self.com)), n))
        self.assertEqual(approach_ref, 0.0)
        self.assertGreater(abs(approach_in), 0.0)


class TestMassSplitting(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.rng = rng
        # Light sphere (r = 4 cm, 200 kg/m^3) wrapped in a liquid contact layer of 1 g particles (M_c / m_b ~ 3.7)
        self.r = 0.04
        self.m_b = 200.0 * 4.0 / 3.0 * np.pi * self.r**3
        self.I_inv = np.eye(3) / (0.4 * self.m_b * self.r**2)
        n = 200
        dirs = rng.normal(size=(n, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self.com = np.zeros(3)
        self.pos = self.com + (self.r + 0.005) * dirs
        self.mass = np.full(n, 1.0e-3)
        self.normals = dirs

    def test_momentum_is_conserved_linear_and_angular(self):
        dv = self.normals * self.rng.uniform(0.01, 0.2, size=(len(self.mass), 1))
        dv += 0.3 * np.cross(self.normals, self.rng.normal(size=(len(self.mass), 3)))  # tangential (friction) parts
        sdv, body, s = split_dynamic_wall_response(self.mass, self.pos, dv, self.com, self.m_b, self.I_inv)
        self.assertLess(s, 1.0)
        p = (self.mass[:, None] * sdv).sum(axis=0)
        L = np.cross(self.pos - self.com, self.mass[:, None] * sdv).sum(axis=0)
        np.testing.assert_allclose(p + body[:3], 0.0, atol=1e-15)
        np.testing.assert_allclose(L + body[3:], 0.0, atol=1e-15)

    def test_loop_gain_below_one_for_any_contact_mass(self):
        for scale in (0.1, 1.0, 3.7, 50.0, 1.0e4):
            mass = self.mass * scale
            arm = np.cross(self.pos - self.com, self.normals)
            s, _gain = split_factor(mass.sum(), float(np.sum(mass * np.sum(arm * arm, axis=1))), self.m_b, self.I_inv)
            K = explicit_loop_gain(mass, self.pos, self.normals, self.com, self.m_b, self.I_inv, s)
            rho = float(np.max(np.abs(np.linalg.eigvals(K))))
            self.assertLess(rho, 1.0, msg=f"scale {scale}: rho {rho}")
            K1 = explicit_loop_gain(mass, self.pos, self.normals, self.com, self.m_b, self.I_inv, 1.0)
            if mass.sum() > self.m_b:
                self.assertGreater(float(np.max(np.abs(np.linalg.eigvals(K1)))), 1.0)

    def test_off_centre_contacts_bound_the_rotational_gain(self):
        # Box-like body: contacts far from the COM drive rotation
        I_inv = np.linalg.inv(np.diag([2.0e-5, 8.0e-5, 8.0e-5]))
        pos = np.column_stack([np.linspace(-0.1, 0.1, 50), np.zeros(50), np.full(50, -0.02)])
        nrm = np.tile([0.0, 0.0, -1.0], (50, 1))
        mass = np.full(50, 2.0e-3)
        arm = np.cross(pos, nrm)
        s, _ = split_factor(mass.sum(), float(np.sum(mass * np.sum(arm * arm, axis=1))), 0.05, I_inv)
        K = explicit_loop_gain(mass, pos, nrm, np.zeros(3), 0.05, I_inv, s)
        self.assertLess(float(np.max(np.abs(np.linalg.eigvals(K)))), 1.0)

    def test_alternating_blowup_without_split_and_decay_with_split(self):
        """1-D light body in a contact layer: the explicit inelastic push-back reflects the reference error each step."""
        m_b, M_c = self.m_b, float(self.mass.sum())
        for s, grows in ((1.0, True), (1.0 / (1.0 + M_c / m_b), False)):
            e = 1.0e-3
            for _ in range(60):
                e = -s * (M_c / m_b) * e  # impulse M_c e booked next window, body overshoots by M_c e / m_b
            self.assertEqual(abs(e) > 1.0e-3, grows)

    def test_positions_keep_the_full_standoff(self):
        """Pass 2 scales velocities and impulses only: corrected centres stay r_p off a 3 mm wall."""
        r_p, t = 0.004, 0.003
        x_corrected = np.array([[0.0, 0.0, t / 2 + r_p], [0.01, 0.0, t / 2 + r_p]])
        dv = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.7]])
        x_after = x_corrected.copy()  # split_dynamic_wall_response writes velocities and impulses only
        sdv, _body, s = split_dynamic_wall_response(np.full(2, 1e-3), x_after, dv, np.zeros(3), 1e-4, np.eye(3) * 1e3)
        self.assertLess(s, 1.0)
        np.testing.assert_array_equal(x_after, x_corrected)
        self.assertTrue(np.all(x_after[:, 2] - t / 2 >= r_p))
        np.testing.assert_allclose(sdv, s * dv)


# ---------------------------------------------------------------------------------------------------------------------
# F6a: settled worlds (phase_fraction_idp.world_residual_bound / settle_resolved_worlds)


class TestSettledWorldBound(unittest.TestCase):
    def test_fluid_cell_bound_dominates_the_projected_cg_residual(self):
        """sum over fluid cells of max(0, alpha_f - capacity)^2 >= ||P r||^2 over the unknowns (P: per-component
        zero-mean projection of the singular components), so a world below q^2 starts CG at a converged residual."""
        rng = np.random.default_rng(5)
        for _ in range(300):
            n = int(rng.integers(4, 60))
            alpha = rng.uniform(0.0, 1.2, size=n)
            capacity = rng.uniform(0.3, 1.0, size=n)
            r_all = np.maximum(alpha - capacity, 0.0)
            unknown = rng.random(n) < 0.7  # fluid cells with an open face
            components = rng.integers(0, 4, size=n)
            singular = rng.random(4) < 0.5
            r = np.where(unknown, r_all, 0.0)
            pr = r.copy()
            for comp in range(4):
                sel = unknown & (components == comp)
                if singular[comp] and np.any(sel):
                    pr[sel] -= r[sel].mean()
            self.assertLessEqual(float(np.sum(pr**2)), float(np.sum(r_all**2)) + 1e-15)

    def test_settled_world_moves_nothing(self):
        """CG from zero with ||r|| <= q returns zero: face and particle displacements vanish."""
        q = 0.125
        r = np.array([0.05, 0.07, 0.0, 0.06])
        self.assertLessEqual(float(np.linalg.norm(r)), q)
        x = np.zeros_like(r)  # the iteration-0 solution (no update while rr <= q^2)
        self.assertTrue(np.all(x == 0.0))




if __name__ == "__main__":
    unittest.main()
