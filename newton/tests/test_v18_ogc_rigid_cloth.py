# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 1.8 orthogonal OGC rigid-cloth coupling mechanisms:

- Load-scaled rigid-block per-obstacle barrier stiffness (``obs_k``) preserving static-obstacle ``v_k``
- Common coupled relative pair bound across all 4 sign cases of ``(a_b, n.u)`` (zero float atomics)
- Quadratic-secant normal barrier tangent (with design-compression anti-ping-pong floor)
- Zero-overshoot exact/secant PSD tangential friction tangent
- Device-resident, zero-float-atomic, CUDA-graph-safe coupled directional-derivative line search
- Honest ``SolverElasticOGC.escalate()`` PCG-cap growth guard
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

import numpy as np

from newton._src.runtime.builders import elastic_builder as EB
from newton._src.runtime.policy import UserPreference
from newton._src.runtime.metadata import DeformableEntityMeta, ModelMetadata, PrimitiveMeta
from newton._src.solvers.elastic_ogc import (
    ElasticOGCConfig,
    OGCContactConfig,
    SolverElasticOGC,
    ogc_contact as OC,
    ogc_physics as OP,
    rigid_block as RB,
)
from newton._src.solvers.elastic_ogc.solver_elastic_ogc import STAT_PCG_MAX

EO_DIR = Path(__file__).resolve().parents[1] / "_src" / "solvers" / "elastic_ogc"


def _make_grid_sheet(nx: int, ny: int, lx: float, ly: float, z0: float):
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx + 1)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1)
    verts = np.array([[x, y, z0] for y in ys for x in xs], dtype=np.float32)
    tris = []
    for iy in range(ny):
        for ix in range(nx):
            i0 = iy * (nx + 1) + ix
            i1 = i0 + 1
            i2 = i0 + (nx + 1)
            i3 = i2 + 1
            tris.append([i0, i1, i3])
            tris.append([i0, i3, i2])
    pinned = np.zeros(len(verts), dtype=np.int32)
    for iy in range(ny + 1):
        pinned[iy * (nx + 1) + 0] = 1
        pinned[iy * (nx + 1) + nx] = 1
    return verts, np.asarray(tris, dtype=np.int32), pinned


class _DummyState:
    """Minimal State-like container for standalone SolverElasticOGC rigid-block stepping."""

    def __init__(self, x_np, body_q_np, body_qd_np, device="cpu"):
        import warp as wp

        self.particle_q = wp.array(x_np.astype(np.float32), dtype=wp.vec3, device=device)
        self.particle_qd = wp.zeros(len(x_np), dtype=wp.vec3, device=device)
        self.particle_f = wp.zeros(len(x_np), dtype=wp.vec3, device=device)
        self.body_q = wp.array(body_q_np.astype(np.float32), dtype=wp.transform, device=device)
        self.body_qd = wp.array(body_qd_np.astype(np.float32), dtype=wp.spatial_vector, device=device)
        self.body_f = wp.zeros(len(body_q_np), dtype=wp.spatial_vector, device=device)


class TestLoadScaledBarrierStiffness(unittest.TestCase):
    def test_eval_obstacle_sdf_batch_matches_scalar(self):
        rng = np.random.default_rng(7)
        pts = rng.uniform(-0.3, 0.3, size=(64, 3))
        pos = np.array([0.04, -0.02, 0.05])
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        for kind, dims in (
            (OC.OBS_HALF_SPACE, np.array([0.0, 0.0, 0.0])),
            (OC.OBS_BOX, np.array([0.08, 0.05, 0.03])),
            (OC.OBS_SPHERE, np.array([0.07, 0.0, 0.0])),
            (OC.OBS_CAPSULE, np.array([0.04, 0.06, 0.0])),
        ):
            d_b, n_b = OC.eval_obstacle_sdf_batch_cpu(kind, pts, pos, q, dims)
            for i in range(len(pts)):
                d_s, n_s = OC.eval_obstacle_sdf_cpu(kind, pts[i], pos, q, dims)
                self.assertAlmostEqual(float(d_b[i]), float(d_s), places=11)
                np.testing.assert_allclose(n_b[i], n_s, atol=1e-11)

    def test_obs_k_scales_with_rigid_mass_and_footprint(self):
        verts, tris, pinned = _make_grid_sheet(16, 10, 0.40, 0.24, 0.30)
        df = DeformableEntityMeta(
            kind="cloth",
            particle_range=(0, len(verts)),
            tris=tris,
            tets=None,
            hexes=None,
            pinned=np.nonzero(pinned)[0],
            youngs_modulus_pa=4.0e6,
            poissons_ratio=0.3,
            density_kg_m3=500.0,
            damping_ratio=0.05,
            thickness_m=0.001,
            mu=0.5,
            self_collision=False,
            params={"size_m": [0.40, 0.24], "has_pinned_vertices": True},
            geometry="sheet",
            pos=(0.0, 0.0, 0.30),
        )

        def make_recipe(mass_kg: float, half_x: float):
            box = PrimitiveMeta(
                kind="box",
                body_index=0,
                pos=(0.0, 0.0, 0.3275),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                dims={"half_extents_m": (half_x, 0.15, 0.025)},
                is_static=False,
                is_kinematic=False,
                mu=0.5,
                restitution=0.0,
                mass_kg=mass_kg,
                vel=(0.0, 0.0, 0.0),
            )
            floor = PrimitiveMeta(
                kind="plane",
                body_index=-1,
                pos=(0.0, 0.0, 0.0),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                dims={"normal": (0.0, 0.0, 1.0)},
                is_static=True,
                is_kinematic=False,
                mu=0.5,
                restitution=0.0,
                mass_kg=None,
                vel=(0.0, 0.0, 0.0),
            )
            md = ModelMetadata(gravity=(0.0, 0.0, -9.81), primitives=[floor, box], deformables=[df])
            pref = UserPreference(substep_dt_s=1.0 / 240.0, conservation_tol=1.0e-3)
            cc = EB.ogc_contact_recipe(md, pref, verts_by_df=[verts], mass_by_df=[0.048])
            rbr = EB.rigid_block_recipe(md, pref, verts_by_df=[verts], contact_recipe=cc)
            return cc, rbr

        cc1, rbr1 = make_recipe(0.048, 0.05)
        cc100, rbr100 = make_recipe(4.8, 0.05)
        _cc_w, rbr_wide = make_recipe(4.8, 0.10)

        # Static cloth self-weight v_k is unchanged across heavy vs light rigid box
        self.assertAlmostEqual(cc1["per_deformable"][0]["k"], cc100["per_deformable"][0]["k"], places=12)
        k1 = rbr1["obstacles"][0]["k"]
        k100 = rbr100["obstacles"][0]["k"]
        k_wide = rbr_wide["obstacles"][0]["k"]
        # Linear scaling with rigid mass
        self.assertAlmostEqual(k100 / k1, 100.0, places=6)
        # Larger footprint distributes weight over more vertices -> lower per-vertex stiffness
        self.assertLess(k_wide, k100)
        # Matches exact discrete barrier_stiffness(tol, g, m, n_patch)
        # 16x10 grid on 0.40x0.24: dx=0.025, half_x=0.05 covers 5 columns x 11 rows = 55 vertices
        expected_k100 = OP.barrier_stiffness(1.0e-3, 9.81, 4.8, 55)
        self.assertAlmostEqual(k100, expected_k100, places=6)


class TestCommonCoupledRelativePairBound(unittest.TestCase):
    def test_all_four_sign_cases_and_uniform_direction_preservation(self):
        import warp as wp

        wp.config.quiet = True
        dev = "cpu"
        # Single free box at z = 0.030 (half_height = 0.025 -> bottom face at z = 0.005)
        # Two unpinned cloth vertices at z = 0.0 (offset = 0.0005 -> raw gap d = 0.0045, outward normal n = (0,0,-1))
        body = RB.RigidBlockBody(
            body_index=0, parent=-1, joint="free", mass=4.0,
            inertia=OP.solid_inertia("box", (0.05, 0.05, 0.025), 4.0),
            shape="box", dims=(0.05, 0.05, 0.025), mu=0.0,
        )
        spec = RB.build_rigid_block_spec([body])
        rb = RB.RigidBlockGPU(spec, num_verts=3, device=dev)
        bq = np.array([[0.0, 0.0, 0.030, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        rb.bind_initial_state(bq, np.zeros((1, 6), dtype=np.float32))

        from newton._src.solvers.elastic_ogc.solver_elastic_ogc import _Obstacles

        obs = _Obstacles([{"kind": OC.OBS_BOX, "pos": (0.0, 0.0, 0.0), "quat": (0.0, 0.0, 0.0, 1.0),
                           "dims": (0.05, 0.05, 0.025), "mu": 0.0, "k": 100.0, "body": 0, "rb": 0}], dev)
        rb.begin_step()
        rb.fk(obs, 240.0)

        x_wp = wp.array(np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.20, 0.0, 0.0]], dtype=np.float32),
                        dtype=wp.vec3, device=dev)
        pinned_wp = wp.array(np.array([0, 0, 1], dtype=np.int32), dtype=int, device=dev)
        bnd_wp = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=int, device=dev)
        safety_r = wp.array(np.full(3, 1.0e6, dtype=np.float32), dtype=float, device=dev)
        v_off = wp.array(np.full(3, 0.0005, dtype=np.float32), dtype=float, device=dev)
        v_rmin = wp.array(np.full(3, 1.0e-6, dtype=np.float32), dtype=float, device=dev)
        v_dhat = wp.array(np.full(3, 0.0005, dtype=np.float32), dtype=float, device=dev)
        gamma_one = 0.9
        d_gap = 0.0045  # 0.005 - 0.0005

        def eval_case(dz_box: float, dz_v0: float, dz_v1: float, a_init=(1.0, 0.5, 1.0)):
            # n = (0, 0, -1), so a_b = -dz_box and n.u = -dz_v; rel_close = n.(box - v) = dz_v - dz_box
            dq = np.array([0.0, 0.0, dz_box, 0.0, 0.0, 0.0], dtype=np.float32)
            dx = np.array([[0.0, 0.0, dz_v0], [0.0, 0.0, dz_v1], [0.0, 0.0, 0.0]], dtype=np.float32)
            rb.dq_wp.assign(dq)
            rb.alpha_wp.assign(np.array([1.0], dtype=np.float32))
            dx_wp = wp.array(dx, dtype=wp.vec3, device=dev)
            av_wp = wp.array(np.array(a_init, dtype=np.float32), dtype=float, device=dev)
            rb.soft_pair_coupled_fraction(x_wp, dx_wp, pinned_wp, bnd_wp, 3, safety_r, av_wp,
                                          v_off, v_rmin, v_dhat, obs, gamma_one, 1.0)
            return float(rb.alpha_wp.numpy()[0]), av_wp.numpy().copy()

        # Case 1: Box falling into stationary cloth (a_b = 0.01 > 0, n.u = 0)
        a_rb, a_v = eval_case(dz_box=-0.01, dz_v0=0.0, dz_v1=0.0, a_init=(1.0, 0.5, 1.0))
        expected = gamma_one * d_gap / 0.01
        self.assertAlmostEqual(a_rb, expected, places=5)
        # Uniform scaling preserves pre-existing vertex ratio a_v[1] / a_v[0] == 0.5
        self.assertAlmostEqual(float(a_v[0]), expected, places=5)
        self.assertAlmostEqual(float(a_v[1]), 0.5 * expected, places=5)

        # Case 2: Box and cloth moving DOWN together (rel_close == 0 -> NO false truncation!)
        a_rb, a_v = eval_case(dz_box=-0.01, dz_v0=-0.01, dz_v1=-0.02, a_init=(1.0, 0.5, 1.0))
        self.assertAlmostEqual(a_rb, 1.0, places=6)
        np.testing.assert_allclose(a_v, [1.0, 0.5, 1.0], atol=1e-6)

        # Case 3: Rebound — box moving UP (+0.005), cloth chasing UP faster (+0.015 -> rel_close = 0.01)
        a_rb, a_v = eval_case(dz_box=0.005, dz_v0=0.015, dz_v1=0.005, a_init=(1.0, 1.0, 1.0))
        self.assertAlmostEqual(a_rb, gamma_one * d_gap / 0.01, places=5)
        self.assertAlmostEqual(float(a_v[0]), a_rb, places=5)
        self.assertAlmostEqual(float(a_v[1]), a_rb, places=5)

        # Case 4: Rebound separating — box moving UP (+0.01), cloth moving UP slower (+0.005 -> rel_close = -0.005 < 0)
        a_rb, a_v = eval_case(dz_box=0.01, dz_v0=0.005, dz_v1=0.005, a_init=(1.0, 1.0, 1.0))
        self.assertAlmostEqual(a_rb, 1.0, places=6)
        np.testing.assert_allclose(a_v, [1.0, 1.0, 1.0], atol=1e-6)


class TestHeavyRigidClothConvergenceAndTangents(unittest.TestCase):
    def test_heavy_box_100to1_cloth_converges_and_zero_penetration(self):
        import warp as wp

        wp.config.quiet = True
        dev = "cpu"
        lx, ly, t = 0.40, 0.24, 0.001
        E, nu, rho = 4.0e6, 0.3, 500.0
        h = 1.0 / 240.0
        tol = 1.0e-3
        verts, tris, pinned = _make_grid_sheet(16, 10, lx, ly, 0.30)
        area_cell = (lx / 16) * (ly / 10)
        mass_v = np.zeros(len(verts), dtype=np.float32)
        for tri in tris:
            p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            a = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
            mv = rho * t * a / 3.0
            for k in range(3):
                mass_v[tri[k]] += mv
        m_sheet = float(mass_v[pinned == 0].sum())
        m_box = 100.0 * m_sheet
        he = (0.05, 0.15, 0.025)

        g1 = OP.contact_gamma(tol, two_sided=False)
        g2 = OP.contact_gamma(tol, two_sided=True)
        offs = OP.cloth_contact_offsets(t)
        d_hat, off = offs["d_hat"], offs["obstacle_offset"]
        v_k = OP.barrier_stiffness(tol, 9.81, m_sheet, len(verts))
        n_patch = EB._rigid_contact_patch_count(
            OC.OBS_BOX, (0.0, 0.0, 0.30 + he[2] + 0.002 + off), (0.0, 0.0, 0.0, 1.0), he,
            verts.astype(np.float64), np.full(len(verts), off), np.full(len(verts), d_hat), (0.0, 0.0, -9.81),
        )
        obs_k = OP.barrier_stiffness(tol, 9.81, m_box, n_patch)

        oc = OGCContactConfig(
            enabled=False, safety_gamma=g1, two_sided_gamma=g2,
            min_clearance=OP.min_clearance(tol, d_hat), friction_mu=0.5,
            friction_eps_v=OP.friction_eps_v(tol, d_hat, h),
        )
        # Use Rayleigh stiffness damping from the loaded sheet mode (matching elastic_builder)
        mu_eff = (m_sheet + m_box) / (lx * ly)
        w1 = OP.lowest_mode_sheet((lx, ly), t, E, nu, rho, clamped=True, areal_mass=mu_eff, g_mag=9.81)
        beta_k = OP.rayleigh_beta(0.05, w1)
        cfg = ElasticOGCConfig(
            newton_iters=6, pcg_iters=0, use_rbm_coarse=True, use_morton_clustering=True,
            use_cuda_graph=False, integrator="gen_alpha", rho_inf=0.0, use_svk_cloth=True,
            rayleigh_stiffness_beta=beta_k,
            gravity=(0.0, 0.0, -9.81), ogc=oc, newton_tol=tol, newton_templates=(2, 4, 6),
        )
        bend_k = E * t ** 3 / (OP.RECT_SECTION_INERTIA_DIVISOR * (1.0 - nu * nu))
        solver = SolverElasticOGC(
            verts, tris=tris, pinned=pinned, mass=mass_v, density=rho,
            youngs_modulus=E, poissons_ratio=nu, cloth_thickness=t, cloth_bend_stiffness=bend_k,
            config=cfg, device=dev,
        )
        solver.set_vertex_contact(offset=off, mu=0.5, d_hat=d_hat, k=v_k,
                                  r_min=OP.min_clearance(tol, d_hat), eps_v=OP.friction_eps_v(tol, d_hat, h))
        body = RB.RigidBlockBody(
            body_index=0, parent=-1, joint="free", mass=m_box,
            inertia=OP.solid_inertia("box", he, m_box), shape="box", dims=he, mu=0.5,
        )
        solver.configure_rigid_block(
            [body],
            obstacles=[{"kind": OC.OBS_BOX, "body": 0, "pos": (0.0, 0.0, 0.0),
                        "quat": (0.0, 0.0, 0.0, 1.0), "dims": he, "mu": 0.5, "k": obs_k}],
            gravity=(0.0, 0.0, -9.81),
        )
        bq = np.array([[0.0, 0.0, 0.30 + he[2] + 0.002 + off, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        bqd = np.zeros((1, 6), dtype=np.float32)
        s0 = _DummyState(verts, bq, bqd, device=dev)
        s1 = _DummyState(verts, bq, bqd, device=dev)
        solver.bind_initial_state(s0)

        min_clear = 1.0
        for _ in range(48):
            solver.step(s0, s1, None, None, h)
            s0, s1 = s1, s0
            x_cur = s0.particle_q.numpy()
            pose = s0.body_q.numpy()[0]
            d_raw, _ = OC.eval_obstacle_sdf_batch_cpu(OC.OBS_BOX, x_cur, pose[:3], pose[3:7], np.asarray(he))
            min_clear = min(min_clear, float(np.min(d_raw - off)))
            self.assertTrue(np.all(np.isfinite(x_cur)))
            self.assertTrue(np.all(np.isfinite(pose)))

        st = solver.nonlinear_stats()
        self.assertGreater(min_clear, -1.0e-5, f"Cloth penetrated heavy box: min_clear={min_clear}")
        self.assertLessEqual(st["unconverged_steps"], 8, f"Too many unconverged steps: {st}")
        self.assertLess(st["newton_solves"] / st["steps"], 3.0, f"Avg solves too high: {st}")
        # Box actually deflected the hammock downward (didn't deadlock at initial drop gap)
        box_z = float(s0.body_q.numpy()[0, 2])
        self.assertLess(box_z, 0.30 + he[2] - 0.003)

    def test_sliding_friction_quadratic_convergence_and_no_braking_overshoot(self):
        import warp as wp

        wp.config.quiet = True
        dev = "cpu"
        # Single triangle patch resting inside the barrier on a static half-space at z = 0 with heavy load and mu = 0.5
        verts = np.array([[0.0, 0.0, 0.00045], [0.05, 0.0, 0.00045], [0.0, 0.05, 0.00045]], dtype=np.float32)
        tris = np.array([[0, 1, 2]], dtype=np.int32)
        mass_v = np.array([0.01, 0.01, 0.01], dtype=np.float32)
        h = 1.0 / 240.0
        tol = 1.0e-3
        d_hat = 0.0005
        eps_v = OP.friction_eps_v(tol, d_hat, h)
        g1 = OP.contact_gamma(tol, two_sided=False)
        oc = OGCContactConfig(enabled=True, floor_z=0.0, safety_gamma=g1, two_sided_gamma=0.5 * g1,
                              min_clearance=OP.min_clearance(tol, d_hat), friction_mu=0.5, friction_eps_v=eps_v)
        cfg = ElasticOGCConfig(
            newton_iters=6, pcg_iters=32, use_rbm_coarse=False, use_cuda_graph=False,
            integrator="bdf1", use_svk_cloth=True, gravity=(0.0, 0.0, -9.81), ogc=oc, newton_tol=tol,
        )
        solver = SolverElasticOGC(verts, tris=tris, mass=mass_v, youngs_modulus=1.0e5, poissons_ratio=0.3,
                                  cloth_thickness=0.001, config=cfg, device=dev)
        solver.set_vertex_contact(offset=0.0, mu=0.5, d_hat=d_hat, k=200.0,
                                  r_min=OP.min_clearance(tol, d_hat), eps_v=eps_v)
        # 1) Sliding branch: tangential velocity |v_t| = 0.5 m/s >> eps_v = 0.0038 m/s
        solver.vel_wp.assign(np.tile(np.array([[0.5, 0.0, 0.0]], dtype=np.float32), (3, 1)))
        f_down = np.tile(np.array([[0.0, 0.0, -2.0]], dtype=np.float32), (3, 1))
        for _ in range(5):
            solver.step_arrays(h, f_ext_np=f_down)
        st = solver.nonlinear_stats()
        self.assertEqual(st["unconverged_steps"], 0, f"Sliding friction stalled: {st}")
        self.assertLessEqual(st["newton_solves"] / st["steps"], 2.5, f"Expected fast Newton convergence: {st}")
        # 2) Braking to rest under strong friction: velocity must remain non-negative (zero overshoot!)
        vx_prev = float(solver.vel_wp.numpy()[:, 0].mean())
        for _ in range(15):
            solver.step_arrays(h, f_ext_np=f_down)
            vx = float(solver.vel_wp.numpy()[:, 0].mean())
            self.assertGreaterEqual(vx, -1.0e-3, f"Tangential braking overshot to vx={vx}")
            self.assertLessEqual(vx, vx_prev + 1.0e-4)
            vx_prev = vx

    def test_light_cloth_static_floor_unaffected(self):
        import warp as wp

        wp.config.quiet = True
        dev = "cpu"
        verts, tris, _ = _make_grid_sheet(6, 4, 0.12, 0.08, 0.003)
        pinned = np.zeros(len(verts), dtype=np.int32)
        h = 1.0 / 240.0
        tol = 1.0e-3
        d_hat = 0.0005
        g1 = OP.contact_gamma(tol, two_sided=False)
        oc = OGCContactConfig(enabled=True, floor_z=0.0, safety_gamma=g1, two_sided_gamma=0.5 * g1,
                              min_clearance=OP.min_clearance(tol, d_hat), friction_mu=0.3,
                              friction_eps_v=OP.friction_eps_v(tol, d_hat, h))
        cfg = ElasticOGCConfig(
            newton_iters=6, pcg_iters=0, use_rbm_coarse=True, use_cuda_graph=False,
            integrator="gen_alpha", rho_inf=0.0, use_svk_cloth=True, gravity=(0.0, 0.0, -9.81),
            ogc=oc, newton_tol=tol, newton_templates=(2, 4, 6),
        )
        solver = SolverElasticOGC(verts, tris=tris, pinned=pinned, density=500.0, youngs_modulus=1.0e6,
                                  poissons_ratio=0.3, cloth_thickness=0.001, config=cfg, device=dev)
        v_k = OP.barrier_stiffness(tol, 9.81, float(solver.mass_np.sum()), len(verts))
        solver.set_vertex_contact(offset=0.0005, mu=0.3, d_hat=d_hat, k=v_k,
                                  r_min=OP.min_clearance(tol, d_hat), eps_v=OP.friction_eps_v(tol, d_hat, h))
        for _ in range(30):
            solver.step_arrays(h)
        st = solver.nonlinear_stats()
        self.assertEqual(float(solver._obs.k.numpy()[0]), 0.0)
        self.assertEqual(st["unconverged_steps"], 0, f"Static floor cloth failed to converge: {st}")
        self.assertGreater(float(solver.x_wp.numpy()[:, 2].min()), 0.0004)


class TestHonestEscalateAndGraphInvariants(unittest.TestCase):
    def test_escalate_only_grows_pcg_cap_when_cap_hit(self):
        import warp as wp

        wp.config.quiet = True
        verts, tris, pinned = _make_grid_sheet(6, 6, 0.1, 0.1, 0.1)
        cfg = ElasticOGCConfig(newton_iters=2, pcg_iters=32, newton_templates=(2, 4, 6), use_cuda_graph=False)
        solver = SolverElasticOGC(verts, tris=tris, pinned=pinned, config=cfg, device="cpu")

        # 1) Escalates through Newton templates (2 -> 4 -> 6) regardless of PCG count
        self.assertTrue(solver.escalate())
        self.assertEqual(solver._K, 4)
        self.assertTrue(solver.escalate())
        self.assertEqual(solver._K, 6)

        # 2) At largest template K=6, if PCG max < pcg_cap (20 < 32), escalate() returns False (no bogus cap blowup!)
        stats = np.zeros(16, dtype=np.int32)
        stats[STAT_PCG_MAX] = 20
        solver._stats.assign(stats)
        self.assertFalse(solver.escalate())
        self.assertEqual(solver._pcg_cap, 32)

        # 3) If PCG actually hit the cap (32 >= 32), escalate() honestly doubles pcg_cap (32 -> 64)
        stats[STAT_PCG_MAX] = 32
        solver._stats.assign(stats)
        self.assertTrue(solver.escalate())
        self.assertEqual(solver._pcg_cap, 64)

    def test_zero_new_float_atomics_and_zero_device_host_syncs(self):
        # Verify all new kernels in rigid_block.py & solver_elastic_ogc.py have ZERO atomic_add/min/max
        rb_tree = ast.parse((EO_DIR / "rigid_block.py").read_text())
        sol_tree = ast.parse((EO_DIR / "solver_elastic_ogc.py").read_text())

        def find_funcs(tree, names):
            out = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in names:
                    out[node.name] = node
            return out

        new_rb_kernels = {
            "rb_soft_pair_block_bound_kernel",
            "rb_pair_bound_reduce_kernel",
            "rb_scale_vertex_alpha_kernel",
            "rb_ls_save_kernel",
            "rb_ls_diff_kernel",
            "rb_ls_add_dot_kernel",
            "rb_ls_set_trial_kernel",
        }
        rb_fns = find_funcs(rb_tree, new_rb_kernels)
        self.assertEqual(set(rb_fns.keys()), new_rb_kernels)
        for name, fn in rb_fns.items():
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("atomic_add", "atomic_min", "atomic_max"), f"{name}: .{node.attr}")

        new_sol_kernels = {
            "ls_diff_kernel",
            "ls_tile_dot_kernel",
            "ls_save_phi0_kernel",
            "ls_init_kernel",
            "ls_set_trial_kernel",
            "ls_advance_kernel",
            "tri_svk_elem_hess_kernel",
            "tet_elem_hess_kernel",
            "stretch_elem_hess_kernel",
            "bsr_assemble_kernel",
            "bsr_extract_diag_kernel",
            "bsr_matvec_batch_kernel",
            "batch_tile_dot_kernel",
            "precond_sanitize_batch_kernel",
            "pcg_setup_batch_kernel",
            "pcg_copy_z_to_p_batch_kernel",
            "pcg_mark_all_active_kernel",
            "pcg_init_batch_kernel",
            "pcg_alpha_batch_kernel",
            "pcg_beta_batch_kernel",
            "pcg_advance_batch_kernel",
            "rb_c_norm2_tile_kernel",
            "rb_pack_jc_kernel",
            "rb_build_rhs_batch_kernel",
            "rb_unpack_schur_kernel",
            "single_pack_rhs_kernel",
            "single_unpack_dx_kernel",
            "copy_2d_col_to_1d_kernel",
            "add_1d_to_2d_col_kernel",
        }
        sol_fns = find_funcs(sol_tree, new_sol_kernels)
        self.assertEqual(set(sol_fns.keys()), new_sol_kernels)
        for name, fn in sol_fns.items():
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("atomic_add", "atomic_min", "atomic_max"), f"{name}: .{node.attr}")

        mas_tree = ast.parse((EO_DIR / "mas_preconditioner.py").read_text())
        new_mas_kernels = {
            "_gather_bsr_to_level_blocks_kernel",
            "_restrict_and_solve_batch_kernel",
            "_prolongate_all_levels_batch_kernel",
        }
        mas_fns = find_funcs(mas_tree, new_mas_kernels)
        self.assertEqual(set(mas_fns.keys()), new_mas_kernels)
        for name, fn in mas_fns.items():
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("atomic_add", "atomic_min", "atomic_max"), f"{name}: .{node.attr}")

        coarse_tree = ast.parse((EO_DIR / "coarse_space_gpu.py").read_text())
        new_coarse_kernels = {
            "smooth_prolongator_all_kernel",
            "galerkin_sparse_tile_kernel",
            "coarse_max_diag_tile_kernel",
            "fill_coarse_pad_kernel",
            "restrict_coarse_batch_tile_kernel",
            "cholesky_solve_coarse_batch_T_kernel",
            "prolongate_add_coarse_sparse_batch_kernel",
            "chol_factor_tile_kernel",
            "chol_solve_tile_m1_kernel",
            "chol_solve_tile_m8_kernel",
        }
        coarse_fns = find_funcs(coarse_tree, new_coarse_kernels)
        self.assertEqual(set(coarse_fns.keys()), new_coarse_kernels)
        for name, fn in coarse_fns.items():
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("atomic_add", "atomic_min", "atomic_max"), f"{name}: .{node.attr}")

        hex_tree = ast.parse((EO_DIR / "hex8_sri.py").read_text())
        new_hex_kernels = {"hex8_tl_gauss_state_kernel", "hex8_tl_elem_hess_kernel", "hex8_sri_elem_hess_kernel"}
        hex_fns = find_funcs(hex_tree, new_hex_kernels)
        self.assertEqual(set(hex_fns.keys()), new_hex_kernels)
        for name, fn in hex_fns.items():
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("atomic_add", "atomic_min", "atomic_max"), f"{name}: .{node.attr}")

        # Verify all new device-path methods have zero host syncs
        sol_cls = next(n for n in sol_tree.body if isinstance(n, ast.ClassDef) and n.name == "SolverElasticOGC")
        sol_methods = {n.name: n for n in sol_cls.body if isinstance(n, ast.FunctionDef)}
        for name in (
            "_assemble_state",
            "_assemble_bsr",
            "_matvec_batch",
            "_apply_precond_batch",
            "_pcg_batch",
            "_factor_precond",
            "_ls_eval_phi",
            "_solve_and_update",
            "_record_step",
            "_final_check",
        ):
            for node in ast.walk(sol_methods[name]):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("numpy", "synchronize", "synchronize_device", "assign"), f"{name}: .{node.attr}")

        rb_cls = next(n for n in rb_tree.body if isinstance(n, ast.ClassDef) and n.name == "RigidBlockGPU")
        rb_methods = {n.name: n for n in rb_cls.body if isinstance(n, ast.FunctionDef)}
        for name in ("soft_pair_coupled_fraction", "ls_save", "ls_diff", "ls_add_dot", "ls_set_trial"):
            for node in ast.walk(rb_methods[name]):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("numpy", "synchronize", "synchronize_device", "assign"), f"{name}: .{node.attr}")


class TestBSRAndBatchedPCGParity(unittest.TestCase):
    def test_bsr_matvec_and_precond_match_scalar_cloth_and_tet(self):
        import warp as wp

        wp.config.quiet = True
        rng = np.random.default_rng(7)
        # 1) SVK cloth + hinges
        verts, tris, pinned = _make_grid_sheet(6, 6, 0.2, 0.2, 0.1)
        cfg = ElasticOGCConfig(
            newton_iters=4, pcg_iters=0, newton_tol=1.0e-5, use_svk_cloth=True,
            rayleigh_stiffness_beta=2.0e-3, use_cuda_graph=False,
        )
        solver = SolverElasticOGC(verts, tris=tris, pinned=pinned, cloth_thickness=1.0e-3, config=cfg, device="cpu")
        solver.step_arrays(1.0 / 240.0)
        # Deform slightly so SVK stress Sp is nontrivial
        x_def = solver.x_wp.numpy().copy()
        x_def[pinned == 0] += rng.normal(0.0, 2.0e-3, size=x_def[pinned == 0].shape).astype(np.float32)
        solver.x_wp.assign(x_def)
        solver._assemble_state(1.0 / 240.0, solver._co)
        solver._assemble_bsr(1.0 / 240.0, solver._co)

        v_np = rng.standard_normal((solver.num_verts, 3)).astype(np.float32)
        v_np[pinned != 0] = 0.0
        v1 = wp.array(v_np, dtype=wp.vec3, device="cpu")
        out1 = wp.zeros(solver.num_verts, dtype=wp.vec3, device="cpu")
        solver._matvec(v1, out1, solver._co["c_m"])

        v2 = wp.array(np.stack([v_np, -0.5 * v_np], axis=0), dtype=wp.vec3, device="cpu")
        out2 = wp.zeros((2, solver.num_verts), dtype=wp.vec3, device="cpu")
        act = wp.ones(2, dtype=int, device="cpu")
        solver._matvec_batch(v2, out2, act, 2)
        ref = out1.numpy()
        got0, got1 = out2.numpy()[0], out2.numpy()[1]
        self.assertLess(np.linalg.norm(got0 - ref) / max(np.linalg.norm(ref), 1.0e-12), 1.0e-5)
        self.assertLess(np.linalg.norm(got1 + 0.5 * ref) / max(np.linalg.norm(ref), 1.0e-12), 1.0e-5)

        # MAS + Coarse batched apply parity vs scalar apply (+ sparse Galerkin == dense P^T AP)
        solver._factor_precond(1.0 / 240.0, solver._co)
        if solver._coarse_gpu is not None:
            cg = solver._coarse_gpu
            P_np = cg.P_wp.numpy().reshape(cg.k_cols, -1).astype(np.float64)
            AP_np = cg._AP_batch_wp.numpy().reshape(cg.k_cols, -1).astype(np.float64)
            Ac_dense = P_np @ AP_np.T
            Ac_dense = 0.5 * (Ac_dense + Ac_dense.T)
            Ac_got = cg.A_c_wp.numpy().astype(np.float64)
            self.assertLess(np.linalg.norm(Ac_got - Ac_dense) / max(np.linalg.norm(Ac_dense), 1.0e-12), 1.0e-5)
        z1 = wp.zeros(solver.num_verts, dtype=wp.vec3, device="cpu")
        solver._apply_precond(v1, z1)
        z2 = wp.zeros((2, solver.num_verts), dtype=wp.vec3, device="cpu")
        solver._apply_precond_batch(v2, z2, act, 2)
        zref = z1.numpy()
        self.assertLess(np.linalg.norm(z2.numpy()[0] - zref) / max(np.linalg.norm(zref), 1.0e-12), 1.0e-5)
        self.assertLess(np.linalg.norm(z2.numpy()[1] + 0.5 * zref) / max(np.linalg.norm(zref), 1.0e-12), 1.0e-5)

    def test_bsr_matvec_and_precond_match_scalar_tet_and_hex8_tl(self):
        import warp as wp
        from newton._src.solvers.elastic_ogc.hex8_sri import build_hex_box_cpu

        wp.config.quiet = True
        rng = np.random.default_rng(13)
        # 1) Deformed Total-Lagrangian SRI-Hex8 (cached Gauss state + BSR + tree MAS + sparse tiled coarse)
        h_verts, hexes = build_hex_box_cpu(3, 2, 2, 0.15, 0.10, 0.10)
        h_pin = (h_verts[:, 0] <= h_verts[:, 0].min() + 1.0e-6).astype(np.int32)
        h_cfg = ElasticOGCConfig(
            newton_iters=4, pcg_iters=0, newton_tol=1.0e-5, hex_formulation="total_lagrangian",
            rayleigh_stiffness_beta=2.0e-3, use_cuda_graph=False,
        )
        h_sol = SolverElasticOGC(h_verts, hexes=hexes, pinned=h_pin, config=h_cfg, device="cpu")
        h_sol.step_arrays(1.0 / 240.0)
        x_def = h_sol.x_wp.numpy().copy()
        x_def[h_pin == 0] += rng.normal(0.0, 2.0e-3, size=x_def[h_pin == 0].shape).astype(np.float32)
        h_sol.x_wp.assign(x_def)
        h_sol._assemble_state(1.0 / 240.0, h_sol._co)
        h_sol._factor_precond(1.0 / 240.0, h_sol._co)

        vh_np = rng.standard_normal((h_sol.num_verts, 3)).astype(np.float32)
        vh_np[h_pin != 0] = 0.0
        v1 = wp.array(vh_np, dtype=wp.vec3, device="cpu")
        out1 = wp.zeros(h_sol.num_verts, dtype=wp.vec3, device="cpu")
        h_sol._matvec(v1, out1, h_sol._co["c_m"])
        v2 = wp.array(np.stack([vh_np, 0.25 * vh_np], axis=0), dtype=wp.vec3, device="cpu")
        out2 = wp.zeros((2, h_sol.num_verts), dtype=wp.vec3, device="cpu")
        act = wp.ones(2, dtype=int, device="cpu")
        h_sol._matvec_batch(v2, out2, act, 2)
        ref = out1.numpy()
        self.assertLess(np.linalg.norm(out2.numpy()[0] - ref) / max(np.linalg.norm(ref), 1.0e-12), 1.0e-5)
        self.assertLess(np.linalg.norm(out2.numpy()[1] - 0.25 * ref) / max(np.linalg.norm(ref), 1.0e-12), 1.0e-5)
        z1 = wp.zeros(h_sol.num_verts, dtype=wp.vec3, device="cpu")
        h_sol._apply_precond(v1, z1)
        z2 = wp.zeros((2, h_sol.num_verts), dtype=wp.vec3, device="cpu")
        h_sol._apply_precond_batch(v2, z2, act, 2)
        zref = z1.numpy()
        self.assertLess(np.linalg.norm(z2.numpy()[0] - zref) / max(np.linalg.norm(zref), 1.0e-12), 1.0e-5)
        if h_sol._coarse_gpu is not None:
            cg = h_sol._coarse_gpu
            P_np = cg.P_wp.numpy().reshape(cg.k_cols, -1).astype(np.float64)
            AP_np = cg._AP_batch_wp.numpy().reshape(cg.k_cols, -1).astype(np.float64)
            Ac_dense = 0.5 * (P_np @ AP_np.T + (P_np @ AP_np.T).T)
            Ac_got = cg.A_c_wp.numpy().astype(np.float64)
            self.assertLess(np.linalg.norm(Ac_got - Ac_dense) / max(np.linalg.norm(Ac_dense), 1.0e-12), 1.0e-5)

        # 2) Deformed SNH Tetrahedral mesh (5-tet subdivision of each hex)
        tets = []
        for hx in hexes:
            a, b, c, d, e, f, g, h_i = [int(k) for k in hx]
            tets.extend([[a, b, c, f], [a, c, d, h_i], [a, e, f, h_i], [c, f, g, h_i], [a, c, f, h_i]])
        tets_np = np.asarray(tets, dtype=np.int32)
        t_cfg = ElasticOGCConfig(
            newton_iters=4, pcg_iters=0, newton_tol=1.0e-5,
            rayleigh_stiffness_beta=2.0e-3, use_cuda_graph=False,
        )
        t_sol = SolverElasticOGC(h_verts, tets=tets_np, pinned=h_pin, config=t_cfg, device="cpu")
        t_sol.step_arrays(1.0 / 240.0)
        xt = t_sol.x_wp.numpy().copy()
        xt[h_pin == 0] += rng.normal(0.0, 2.0e-3, size=xt[h_pin == 0].shape).astype(np.float32)
        t_sol.x_wp.assign(xt)
        t_sol._assemble_state(1.0 / 240.0, t_sol._co)
        t_sol._factor_precond(1.0 / 240.0, t_sol._co)

        out1_t = wp.zeros(t_sol.num_verts, dtype=wp.vec3, device="cpu")
        t_sol._matvec(v1, out1_t, t_sol._co["c_m"])
        out2_t = wp.zeros((2, t_sol.num_verts), dtype=wp.vec3, device="cpu")
        t_sol._matvec_batch(v2, out2_t, act, 2)
        reft = out1_t.numpy()
        self.assertLess(np.linalg.norm(out2_t.numpy()[0] - reft) / max(np.linalg.norm(reft), 1.0e-12), 1.0e-5)
        self.assertLess(np.linalg.norm(out2_t.numpy()[1] - 0.25 * reft) / max(np.linalg.norm(reft), 1.0e-12), 1.0e-5)
        z1_t = wp.zeros(t_sol.num_verts, dtype=wp.vec3, device="cpu")
        t_sol._apply_precond(v1, z1_t)
        z2_t = wp.zeros((2, t_sol.num_verts), dtype=wp.vec3, device="cpu")
        t_sol._apply_precond_batch(v2, z2_t, act, 2)
        zreft = z1_t.numpy()
        self.assertLess(np.linalg.norm(z2_t.numpy()[0] - zreft) / max(np.linalg.norm(zreft), 1.0e-12), 1.0e-5)

    def test_self_contact_with_rigid_block_schur_parity(self):
        """Self-contact cloth + 6-DOF rigid block: batched matvec & Schur elimination must include A_sc on all cols 0..n_q."""
        import warp as wp

        wp.config.quiet = True
        rng = np.random.default_rng(19)
        v_bot, t_bot, p_bot = _make_grid_sheet(3, 3, 0.12, 0.12, 0.050)
        v_top, t_top, p_top = _make_grid_sheet(3, 3, 0.12, 0.12, 0.0528)
        nv1 = len(v_bot)
        verts = np.concatenate([v_bot, v_top], axis=0)
        tris = np.concatenate([t_bot, t_top + nv1], axis=0)
        pinned = np.concatenate([p_bot, p_top], axis=0)

        ogc_cfg = OGCContactConfig(
            d_hat=2.0e-3,
            stiffness=5.0,
            friction_mu=0.3,
            self_contact_enabled=True,
            self_contact_d_hat=2.0e-3,
            self_contact_offset=1.0e-3,
            self_contact_stiffness=5.0,
            self_contact_max_pairs=2048,
        )
        cfg = ElasticOGCConfig(
            newton_iters=6,
            pcg_iters=0,
            newton_tol=1.0e-6,
            use_svk_cloth=True,
            rayleigh_stiffness_beta=2.0e-3,
            ogc=ogc_cfg,
            use_cuda_graph=False,
        )
        sol = SolverElasticOGC(
            verts, tris=tris, pinned=pinned, cloth_thickness=1.0e-3,
            config=cfg, device="cpu",
        )
        hx, hy, hz = 0.035, 0.035, 0.015
        box_mass = 0.2
        rb_body = RB.RigidBlockBody(
            body_index=0,
            parent=-1,
            joint="free",
            mass=box_mass,
            inertia=OP.solid_inertia("box", (hx, hy, hz), box_mass),
            shape="box",
            dims=(hx, hy, hz),
            mu=0.3,
        )
        sol.configure_rigid_block(
            [rb_body],
            obstacles=[{
                "kind": OC.OBS_BOX, "body": 0, "pos": (0.0, 0.0, 0.0),
                "quat": (0.0, 0.0, 0.0, 1.0), "dims": (hx, hy, hz), "mu": 0.3, "k": 5.0,
            }],
            gravity=(0.0, 0.0, -9.81),
        )
        # Position box right inside barrier layer of top cloth sheet (z_top=0.0528, box bottom=0.0540 -> d=0.0012 < d_hat=0.002)
        box_q = np.array([[0.0, 0.0, 0.0528 + hz + 1.2e-3, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        box_qd = np.zeros((1, 6), dtype=np.float32)
        st_in = _DummyState(verts, box_q, box_qd, device="cpu")
        st_out = _DummyState(verts, box_q, box_qd, device="cpu")
        sol.bind_initial_state(st_in)
        # Initialize setup & step 1 substep, then test exact multi-column matvec & Schur parity at active contact state
        dt = 1.0 / 120.0
        sol.step(st_in, st_out, None, None, dt)
        sol._assemble_state(dt, sol._co)
        sol._factor_precond(dt, sol._co)

        sc_cnt = int(sol._sc_count.numpy()[0])
        self.assertGreater(sc_cnt, 0, "Expected active cloth self-contact stencils")
        rb = sol.rigid_block
        self.assertIsNotNone(rb)
        nq = int(rb.n_q)
        m = 1 + nq
        nv = sol.num_verts
        C_np = rb.C_wp.numpy().reshape(nv, nq, 3)
        self.assertGreater(float(np.linalg.norm(C_np)), 0.0, "Expected active rigid-cloth contact coupling")

        # 1) Multi-column _matvec_batch vs scalar _matvec across ALL m=7 columns + inactive guard on col 3
        V_np = rng.standard_normal((m, nv, 3)).astype(np.float32)
        V_np[:, pinned != 0, :] = 0.0
        act_np = np.ones(m, dtype=np.int32)
        act_np[3] = 0
        V_in = wp.array(V_np, dtype=wp.vec3, device="cpu")
        V_out = wp.zeros((m, nv), dtype=wp.vec3, device="cpu")
        sentinel = np.full((m, nv, 3), 7.5, dtype=np.float32)
        V_out.assign(sentinel)
        sol._matvec_batch(V_in, V_out, wp.array(act_np, dtype=int, device="cpu"), m, include_self_contact=True)
        got = V_out.numpy()
        # Inactive col 3 must remain untouched
        self.assertTrue(np.allclose(got[3], 7.5))
        for col in range(m):
            if act_np[col] == 0:
                continue
            v1 = wp.array(V_np[col], dtype=wp.vec3, device="cpu")
            out1 = wp.zeros(nv, dtype=wp.vec3, device="cpu")
            sol._matvec(v1, out1, sol._co["c_m"])
            ref = out1.numpy()
            rel = np.linalg.norm(got[col] - ref) / max(np.linalg.norm(ref), 1.0e-12)
            self.assertLess(rel, 1.0e-5, f"col {col} matvec parity error {rel}")

        # 2) Exact Schur complement S & coupled step (dx, dq) vs dense matrix built from scalar _matvec
        ndof = 3 * nv
        free_mask = np.repeat(pinned == 0, 3)
        free_idx = np.nonzero(free_mask)[0]
        A_dense = np.zeros((ndof, ndof), dtype=np.float64)
        A_nosc = np.zeros((ndof, ndof), dtype=np.float64)
        e_buf = np.zeros((nv, 3), dtype=np.float32)
        v_wp = wp.zeros(nv, dtype=wp.vec3, device="cpu")
        o_wp = wp.zeros(nv, dtype=wp.vec3, device="cpu")
        v1_b = wp.zeros((1, nv), dtype=wp.vec3, device="cpu")
        o1_b = wp.zeros((1, nv), dtype=wp.vec3, device="cpu")
        act1 = wp.ones(1, dtype=int, device="cpu")
        for dof in free_idx:
            e_buf.fill(0.0)
            e_buf[dof // 3, dof % 3] = 1.0
            v_wp.assign(e_buf)
            sol._matvec(v_wp, o_wp, sol._co["c_m"])
            A_dense[:, dof] = o_wp.numpy().reshape(-1).astype(np.float64)
            v1_b.assign(e_buf[None, :, :])
            sol._matvec_batch(v1_b, o1_b, act1, 1, include_self_contact=False)
            A_nosc[:, dof] = o1_b.numpy()[0].reshape(-1).astype(np.float64)
        A_ff = A_dense[np.ix_(free_idx, free_idx)]
        A_nosc_ff = A_nosc[np.ix_(free_idx, free_idx)]
        g_s = sol._grad.numpy().reshape(-1).astype(np.float64)[free_idx]
        C_ff = C_np.transpose(0, 2, 1).reshape(ndof, nq).astype(np.float64)[free_idx, :]
        A_qq = rb.A_wp.numpy().reshape(nq, nq).astype(np.float64)
        g_q = rb.g_wp.numpy().astype(np.float64)
        dx_ref_f, dq_ref, S_ref = RB.schur_solve_cpu(A_ff, C_ff, A_qq, g_s, g_q)
        dx_nosc_f, dq_nosc, S_nosc = RB.schur_solve_cpu(A_nosc_ff, C_ff, A_qq, g_s, g_q)
        # Non-vacuity guard: omitting A_sc must substantially distort the Schur complement & rigid step
        self.assertGreater(
            np.linalg.norm(S_nosc - S_ref) / max(np.linalg.norm(S_ref), 1.0e-12),
            0.05,
            "Test setup must make A_sc contribute materially to S",
        )
        self.assertGreater(
            np.linalg.norm(dq_nosc - dq_ref) / max(np.linalg.norm(dq_ref), 1.0e-12),
            0.05,
            "Test setup must make A_sc contribute materially to dq",
        )

        # Run batched Schur elimination via SolverElasticOGC's exact device path with tight PCG forcing
        sol._nl_active.fill_(1)
        sol._nl_state.assign(np.array([1.0, 1.0e-6, 1.0, 0.0], dtype=np.float32))
        wp.launch_tiled(sol.ek["rb_c_norm2_tile"], dim=[nq], block_dim=256, device="cpu",
                        inputs=[rb.C_wp, nq, nv, sol._c_norm2_b, sol._col_active_b])
        wp.launch(sol.ek["rb_pack_jc"], dim=(nq, nv), device="cpu",
                  inputs=[rb.Jc_wp, nv, sol._c_norm2_b, sol._X_b])
        sol._matvec_batch(sol._X_b, sol._B_b, sol._col_active_b, m, include_self_contact=True)
        wp.launch(sol.ek["rb_build_rhs_batch"], dim=(m, nv), device="cpu",
                  inputs=[sol._grad, rb.C_wp, nq, sol._c_norm2_b, sol._B_b])
        sol._pcg_batch(sol._B_b, sol._X_b, m, graphed=False, has_rb=True)
        wp.launch(sol.ek["rb_unpack_schur"], dim=(m, nv), device="cpu",
                  inputs=[sol._X_b, rb.Jc_wp, nv, sol._c_norm2_b, sol._dx0, rb.W_wp])
        rb.schur_solve(sol._dx0, sol._dx, float(np.finfo(np.float32).eps))

        S_got = rb.S_wp.numpy().reshape(nq, nq).astype(np.float64)
        dq_got = rb.dq_wp.numpy().astype(np.float64)
        dx_got_f = sol._dx.numpy().reshape(-1).astype(np.float64)[free_idx]
        self.assertLess(np.linalg.norm(S_got - S_ref) / max(np.linalg.norm(S_ref), 1.0e-12), 1.0e-4)
        self.assertLess(np.linalg.norm(dq_got - dq_ref) / max(np.linalg.norm(dq_ref), 1.0e-12), 1.0e-4)
        self.assertLess(np.linalg.norm(dx_got_f - dx_ref_f) / max(np.linalg.norm(dx_ref_f), 1.0e-12), 1.0e-4)

    def test_conditional_graph_uses_exact_cg_bound_not_step0_truncation(self):
        import warp as wp

        wp.config.quiet = True
        verts, tris, pinned = _make_grid_sheet(5, 5, 0.1, 0.1, 0.1)
        cfg = ElasticOGCConfig(newton_iters=4, pcg_iters=0, use_cuda_graph=True)
        solver = SolverElasticOGC(verts, tris=tris, pinned=pinned, config=cfg, device="cpu")
        n_free = int(np.count_nonzero(pinned == 0))
        # Simulate masked fallback: graphed=True respects measured _pcg_cap
        solver._conditional = False
        solver._pcg_cap = 4
        self.assertEqual(solver._pcg_bound(True), 4)
        self.assertEqual(solver._pcg_bound(False), 3 * n_free)
        # Simulate conditional graph: graphed=True uses exact CG bound 3*n_free (never truncates at 4!)
        solver._conditional = True
        self.assertEqual(solver._pcg_bound(True), 3 * n_free)
        # Explicit fixed config.pcg_iters still respected
        solver.config.pcg_iters = 16
        solver._pcg_cap = 16
        self.assertEqual(solver._pcg_bound(True), 16)


if __name__ == "__main__":
    unittest.main()
