# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for M3 Layer 3 General 3-Tier Asynchronous Multi-Material Coupling."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

SOLVERS_ROOT = Path(__file__).resolve().parents[1] / "_src" / "solvers"


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, SOLVERS_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestM3AsyncCoupling(unittest.TestCase):
    def test_dimensionless_tier_routing_respects_schur_boundary(self):
        ic = _load_mod("interface_coupling", "coupled/interface_coupling.py")

        # Low impedance contrast -> Tier A explicit conservative sub-cycling
        t_a, _ = ic.select_coupling_tier(impedance_ratio_Z=0.05, interface_dofs=6, timescale_ratio_T=4.0)
        self.assertEqual(t_a, "tier_a_explicit_substep")

        # High impedance + compact smooth interface -> Tier C exact local Schur
        t_c, _ = ic.select_coupling_tier(impedance_ratio_Z=50.0, interface_dofs=12, is_nonsmooth=False)
        self.assertEqual(t_c, "tier_c_local_schur")

        # High impedance BUT diffuse interface (n_gamma=500 > 64) -> Tier B (never assemble huge Schur!)
        t_b1, _ = ic.select_coupling_tier(impedance_ratio_Z=50.0, interface_dofs=500, is_nonsmooth=False)
        self.assertEqual(t_b1, "tier_b_robin_anderson")

        # High impedance + compact interface BUT non-smooth friction/plasticity -> Tier B IQN-ILS
        t_b2, _ = ic.select_coupling_tier(impedance_ratio_Z=50.0, interface_dofs=12, is_nonsmooth=True)
        self.assertEqual(t_b2, "tier_b_robin_anderson")

        # O(1) added-mass regime -> Tier B Robin + Anderson
        t_b3, _ = ic.select_coupling_tier(impedance_ratio_Z=1.2, interface_dofs=6)
        self.assertEqual(t_b3, "tier_b_robin_anderson")

    def test_iqn_ils_anderson_accelerates_stiff_interface_fixed_point(self):
        ic = _load_mod("interface_coupling", "coupled/interface_coupling.py")
        rng = np.random.default_rng(123)
        n = 8
        # Build stiff strongly coupled partitioned map G(x) = b - M x with spectral radius ~ 3.5
        # (ordinary Picard diverges; damped Picard needs > 50 steps; IQN-ILS converges in <= 12 steps!)
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        eigs = np.linspace(0.5, 3.5, n)
        M = Q @ np.diag(eigs) @ Q.T
        x_star = rng.normal(size=n)
        rhs = (np.eye(n) + M) @ x_star  # fixed point: G(x) = rhs - M x => x = x_star

        def G(x):
            return rhs - M @ x

        # IQN-ILS Anderson
        acc = ic.InterfaceAndersonAccelerator(window=6, omega0=0.25, ridge=1e-10)
        x = np.zeros(n)
        iqn_iters = 0
        for it in range(1, 40):
            x = acc.step(x, G(x))
            iqn_iters = it
            if np.linalg.norm(x - x_star) < 1e-6:
                break
        self.assertLess(np.linalg.norm(x - x_star), 1e-6)
        self.assertLessEqual(iqn_iters, 16)

        # Under-relaxed Picard at same omega0=0.25 takes many more iterations
        x_p = np.zeros(n)
        pic_iters = 0
        for it in range(1, 200):
            x_p = x_p + 0.25 * (G(x_p) - x_p)
            pic_iters = it
            if np.linalg.norm(x_p - x_star) < 1e-6:
                break
        self.assertLess(iqn_iters, pic_iters // 2)

    def test_compact_local_schur_matches_monolithic_solve_at_extreme_stiffness(self):
        ic = _load_mod("interface_coupling", "coupled/interface_coupling.py")
        # 10^7 stiffness contrast (e.g., stiff barrier + light rigid body on soft spring)
        k_bar = 1.0e7
        k_sp = 100.0
        n1, n2 = 6, 3
        rng = np.random.default_rng(7)
        C = rng.normal(size=(n1, n2))
        A11 = np.eye(n1) * 10.0 + k_bar * (C @ C.T)
        A12 = -k_bar * C
        A21 = A12.T
        A22 = np.eye(n2) * k_sp + k_bar * (C.T @ C)
        g1 = rng.normal(size=n1)
        g2 = rng.normal(size=n2)

        schur = ic.CompactLocalSchurSolver(reg_rel=1e-12)
        dx1, dx2 = schur.solve_block(A11, A12, A21, A22, g1, g2)

        A_full = np.block([[A11, A12], [A21, A22]])
        g_full = np.concatenate([g1, g2])
        dx_ref = np.linalg.solve(A_full, -g_full)
        np.testing.assert_allclose(np.concatenate([dx1, dx2]), dx_ref, rtol=1e-6, atol=1e-9)

    def test_conservative_impulse_window_exact_momentum_and_robin_stability(self):
        ic = _load_mod("interface_coupling", "coupled/interface_coupling.py")
        win = ic.ConservativeImpulseWindow(n_dofs=3, extrap_beta=0.8)
        H = 0.02
        M = 4
        h = H / M

        # Step 1 & Step 2 linear ramp
        f0 = np.array([1.0, -2.0, 3.0])
        f1 = np.array([2.0, -4.0, 6.0])
        _ = win.predict_substep_forces(f0, H, M)
        sub_forces = win.predict_substep_forces(f1, H, M)

        # Centered 2nd-order predictor preserves EXACT macro impulse integral to machine precision!
        total_imp = sum(h * fk for fk in sub_forces)
        np.testing.assert_allclose(total_imp, H * f1, rtol=1e-14, atol=1e-15)
        # Slope is non-zero (strictly increasing along the positive ramp)
        self.assertGreater(sub_forces[-1][0], sub_forces[0][0])

        # Audit exact Newton 3rd-law window conservation
        win.begin_window()
        for fk in sub_forces:
            win.record_fast_substep_impulse(h * fk)
        summary = win.finalize_window(impulse_on_slow=-(H * f1), delta_v_interface=np.array([0.1, 0.0, 0.0]), H=H)
        self.assertLess(summary.momentum_rel_err, 1e-14)
        self.assertGreater(summary.effective_impedance, 0.0)

        # Robin stabilization prevents velocity blowup even when added-mass impedance Z >> M_F / h
        dv = win.robin_stabilized_delta_v(
            f_gamma=np.array([0.0, 0.0, 0.0]),
            mass_F=np.array([0.01, 0.01, 0.01]),
            Z_gamma=np.array([1000.0, 1000.0, 1000.0]),
            v_F=np.array([1.0, 0.0, 0.0]),
            v_S_ref=np.array([0.0, 0.0, 0.0]),
            h=0.005,
        )
        # New velocity v_F + dv must remain strictly damped in [0, v_F] (no overshoot/oscillation!)
        v_new = 1.0 + dv[0]
        self.assertGreaterEqual(v_new, 0.0)
        self.assertLess(v_new, 0.01)

    def test_high_added_mass_ratio_tier_b_iqn_ils_stability(self):
        """High added-mass ratio (m_f / m_p = 8.8) routes to Tier B and converges via IQN-ILS."""
        ic = _load_mod("interface_coupling", "coupled/interface_coupling.py")
        tier, reason = ic.select_coupling_tier(
            impedance_ratio_Z=8.8, interface_dofs=6, timescale_ratio_T=1.0, is_nonsmooth=True
        )
        self.assertEqual(tier, "tier_b_robin_anderson")
        self.assertIn("8.8", reason)

        # Partitioned added-mass fixed point G(F) = F_eq - Z * (F - F_eq) with Z = 8.8 (Picard at omega=0.5 diverges!)
        Z = 8.8
        f_eq = np.array([0.0, 0.0, -34.5, 0.0, 0.0, 0.0])
        acc = ic.InterfaceAndersonAccelerator(window=6, omega0=0.5, ridge=1e-6)
        x = np.zeros(6)
        for _ in range(12):
            g = f_eq - Z * (x - f_eq)
            x = acc.step(x, g)
        self.assertLess(float(np.linalg.norm(x - f_eq)), 1e-6)

        # Verify monotone-cone safeguarded IQN-ILS directly from SolverCoupledN
        # (both converges on Z=8.8 oscillation AND never flips force sign on transient ramp!)
        import types

        for pkg, path in [
            ("_m3_coupled", SOLVERS_ROOT / "coupled"),
        ]:
            if pkg not in sys.modules:
                m_pkg = types.ModuleType(pkg)
                m_pkg.__path__ = [str(path)]
                sys.modules[pkg] = m_pkg
        _load_mod("_m3_coupled.domain_adapters", "coupled/domain_adapters.py")
        _load_mod("_m3_coupled.interface_coupling", "coupled/interface_coupling.py")
        _load_mod("_m3_coupled.multirate_scheduler", "coupled/multirate_scheduler.py")
        scn = _load_mod("_m3_coupled.solver_coupled_n", "coupled/solver_coupled_n.py")

        # 1) High added-mass Z=8.8 convergence
        acc2 = ic.InterfaceAndersonAccelerator(window=6, omega0=0.5, ridge=1e-6)
        x2 = np.zeros(6)
        for _ in range(10):
            g2 = f_eq - Z * (x2 - f_eq)
            x2 = scn.SolverCoupledN.safeguarded_iqn_update(acc2, x2, g2, omega0=0.5)
        self.assertLess(float(np.linalg.norm(x2 - f_eq)), 1e-6)

        # 2) Transient positive ramp (e.g. body entering water / step push force) must NEVER reverse sign!
        acc3 = ic.InterfaceAndersonAccelerator(window=6, omega0=0.5, ridge=1e-6)
        x3 = np.zeros(6)
        for g_val in (2.0, 3.5, 5.5, 8.0, 11.5):
            g3 = np.array([0.0, 0.0, g_val, 0.0, 0.0, 0.0])
            x_new = scn.SolverCoupledN.safeguarded_iqn_update(acc3, x3, g3, omega0=0.5)
            self.assertGreater(float(x_new[2]), float(x3[2]))
            self.assertLessEqual(float(x_new[2]), g_val + 1e-12)
            x3 = x_new

    def test_trimedia_particle_slice_state_view_and_adapter(self):
        """Zero-copy _ParticleSliceStateView isolates cloth vertices from fluid particles."""
        import types

        da = _load_mod("domain_adapters_t3", "coupled/domain_adapters.py")
        ms = _load_mod("multirate_scheduler_t3", "coupled/multirate_scheduler.py")

        n_cloth = 25
        n_fluid = 60
        pq = np.arange((n_cloth + n_fluid) * 3, dtype=np.float32).reshape(-1, 3)
        pqd = np.ones((n_cloth + n_fluid, 3), dtype=np.float32)
        pf = np.zeros((n_cloth + n_fluid, 3), dtype=np.float32)
        bq = np.array([[0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        base_state = types.SimpleNamespace(
            particle_q=pq, particle_qd=pqd, particle_f=pf, body_q=bq, body_qd=np.zeros((1, 6), dtype=np.float32)
        )
        sliced = da._ParticleSliceStateView(base_state, n_cloth)
        self.assertEqual(sliced.particle_count, n_cloth)
        self.assertEqual(sliced.particle_q.shape, (n_cloth, 3))
        self.assertEqual(sliced.particle_qd.shape, (n_cloth, 3))
        self.assertEqual(sliced.particle_f.shape, (n_cloth, 3))
        self.assertIs(sliced.body_q, bq)

        # Mutating through slice updates cloth prefix in-place and leaves fluid suffix untouched
        fluid_orig = pq[n_cloth:].copy()
        sliced.particle_q[0] = np.array([9.0, 8.0, 7.0], dtype=np.float32)
        np.testing.assert_allclose(pq[0], [9.0, 8.0, 7.0])
        np.testing.assert_array_equal(pq[n_cloth:], fluid_orig)

        # ElasticDomainAdapter delegates sliced views to the wrapped solver
        seen: list[tuple[int, int]] = []

        class _DummyVBD:
            def step(self, s_in, s_out, control, contacts, dt):
                seen.append((s_in.particle_count, s_out.particle_count))

        dom = da.ElasticDomainAdapter(_DummyVBD(), name="vbd_rc", particle_count_limit=n_cloth, handles_rigid_bodies=True)
        dom.step_domain(base_state, base_state, None, None, 0.004)
        self.assertEqual(seen, [(n_cloth, n_cloth)])
        self.assertTrue(dom.handles_rigid_bodies)

        cfg = ms.MultiRateConfig(
            cloth_particle_count=n_cloth,
            fluid_particle_start=n_cloth,
            particle_coupling_omega=0.5,
        )
        self.assertEqual(cfg.cloth_particle_count, n_cloth)
        self.assertEqual(cfg.fluid_particle_start, n_cloth)
        # v1.1 Step 3: the continuum is pushed back inside the MPM step; the post-step projection switch is gone
        self.assertFalse(hasattr(cfg, "project_mpm_outside"))


if __name__ == "__main__":
    unittest.main()
