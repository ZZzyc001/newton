# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.8 wall-s1303: dual-cell inside-tie / thin-wall contact classification and half-cell viscous wall shear.

Tests cover:
- Static check: zero atomics in all new contact/rasterization kernels and helpers.
- Half-cell viscous wall shear (``viscous_wall_shear``, ``viscous_wall_drag``):
  - exact joint proximal step with Coulomb friction (both unilateral and bilateral contacts),
  - fixed point ``lambda_t = -drag u_t``, zero drag bit-for-bit identical to Coulomb,
  - wetted-share-invariant coefficient ``2 mu_node dt / (h/2)^2``,
  - drag array in contact-row index space, Poiseuille no-slip film flow on S2 and colored ``pic8`` paths,
  - inviscid liquid (``mu = 0``) leaves drag array ``None``.
- Two-sided (bilateral) sub-grid thin-wall contact kernels:
  - exact ``nor <-> -nor`` sign invariance, zero normal relative velocity for both signs of ``u_free . nor``,
  - two-sided Coulomb cone projection for warmstart impulses,
  - ``bilateral = 0`` / ``None`` bit-for-bit identical to unilateral Coulomb.
- Dual-cell boundary classification (``orient_inside_tie_contacts``):
  - grid-resolved floor & ceiling slabs (thickness ``h``): all mid-plane rows face the liquid (``bilateral == 0``),
  - tilted moving thick rigid box (single closest exit): query contact preserved bit for bit (``bilateral == 0``),
  - sub-grid thin baffle (thickness ``0.2 h``): interior nodes marked ``bilateral == 1`` with canonical normal both
    on-center and shifted off-center; L->R and R->L impacts stay symmetric without checkerboard leakage,
  - CPU == CUDA agreement on resolved slabs and sub-grid thin baffles (runs when CUDA is available).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import pathlib
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MPM = ROOT / "_src" / "solvers" / "implicit_mpm"
HAS_WARP = importlib.util.find_spec("warp") is not None


def _cuda_available() -> bool:
    if not HAS_WARP:
        return False
    import warp as wp

    return wp.is_cuda_available()


def _function_source(path: pathlib.Path, name: str) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path.name}")


class TestNoAtomicsInWallKernels(unittest.TestCase):
    def test_new_kernels_have_no_atomics(self):
        for path, name in (
            (MPM / "contact_solver_kernels.py", "viscous_wall_shear"),
            (MPM / "contact_solver_kernels.py", "contact_viscous_drag"),
            (MPM / "contact_solver_kernels.py", "viscous_wall_drag"),
            (MPM / "contact_solver_kernels.py", "is_contact_bilateral"),
            (MPM / "contact_solver_kernels.py", "project_on_friction_cone_bilateral"),
            (MPM / "contact_solver_kernels.py", "solve_coulomb_isotropic_bilateral"),
            (MPM / "rasterized_collisions.py", "_dual_cell_flanks_outside"),
            (MPM / "rasterized_collisions.py", "_orient_inside_tie"),
            (MPM / "rasterized_collisions.py", "orient_inside_tie_contacts"),
            (MPM / "solver_implicit_mpm.py", "_rasterize_viscous_wall_drag"),
        ):
            self.assertNotIn("atomic", _function_source(path, name), f"{name} in {path.name}")


def _proximal_reference(u_free, nor, w, mu, drag, bilateral=False):
    """Joint proximal minimizer along the free tangential direction."""
    u_n = float(np.dot(u_free, nor))
    t = u_free - u_n * nor
    t_norm = float(np.linalg.norm(t))
    lam_n = abs(u_n) / w if bilateral else max(-u_n, 0.0) / w
    s = np.linspace(0.0, t_norm, 200001)
    obj = (s - t_norm) ** 2 / (2.0 * w) + mu * lam_n * s + 0.5 * drag * s * s
    s_best = float(s[int(np.argmin(obj))])
    return s_best, t / max(t_norm, 1e-30), t_norm


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestWallContactKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        from newton._src.solvers.implicit_mpm.contact_solver_kernels import (
            contact_viscous_drag,
            is_contact_bilateral,
            project_on_friction_cone_bilateral,
            solve_coulomb_isotropic,
            solve_coulomb_isotropic_bilateral,
            viscous_wall_drag,
            viscous_wall_shear,
        )

        @wp.kernel
        def prox(
            u_free: wp.array[wp.vec3],
            nor: wp.array[wp.vec3],
            w: wp.array[float],
            mu: wp.array[float],
            drag: wp.array[float],
            bilateral: wp.array[wp.int8],
            coulomb: wp.array[wp.vec3],
            out: wp.array[wp.vec3],
        ):
            i = wp.tid()
            if is_contact_bilateral(bilateral, i):
                u = solve_coulomb_isotropic_bilateral(mu[i], nor[i], u_free[i])
            else:
                u = solve_coulomb_isotropic(mu[i], nor[i], u_free[i])
            coulomb[i] = u
            out[i] = viscous_wall_shear(u, nor[i], w[i], contact_viscous_drag(drag, i))

        @wp.kernel
        def proj_bilat(
            mu: wp.array[float],
            nor: wp.array[wp.vec3],
            r: wp.array[wp.vec3],
            out: wp.array[wp.vec3],
        ):
            i = wp.tid()
            out[i] = project_on_friction_cone_bilateral(mu[i], nor[i], r[i])

        cls.wp = wp
        cls.prox = prox
        cls.proj_bilat = proj_bilat
        cls.viscous_wall_drag = viscous_wall_drag

    def _run_prox(self, u_free, nor, w, mu, drag, bilateral=None):
        wp = self.wp
        n = u_free.shape[0]
        coulomb = wp.zeros(n, dtype=wp.vec3, device="cpu")
        out = wp.zeros(n, dtype=wp.vec3, device="cpu")
        wp.launch(
            self.prox,
            dim=n,
            inputs=[
                wp.array(u_free, dtype=wp.vec3, device="cpu"),
                wp.array(nor, dtype=wp.vec3, device="cpu"),
                wp.array(w, dtype=float, device="cpu"),
                wp.array(mu, dtype=float, device="cpu"),
                None if drag is None else wp.array(drag, dtype=float, device="cpu"),
                None if bilateral is None else wp.array(bilateral, dtype=wp.int8, device="cpu"),
            ],
            outputs=[coulomb, out],
            device="cpu",
        )
        return coulomb.numpy(), out.numpy()

    def test_exact_joint_proximal_step_unilateral_and_bilateral(self):
        rng = np.random.default_rng(17)
        n = 64
        nor = rng.normal(size=(n, 3))
        nor /= np.linalg.norm(nor, axis=1, keepdims=True)
        u_free = rng.normal(size=(n, 3)).astype(np.float32)
        w = rng.uniform(0.1, 3.0, size=n).astype(np.float32)
        mu = rng.uniform(0.0, 0.8, size=n).astype(np.float32)
        drag = rng.uniform(0.0, 5.0, size=n).astype(np.float32)
        nor32 = nor.astype(np.float32)

        for is_bil in (False, True):
            bil = np.full(n, 1 if is_bil else 0, dtype=np.int8)
            _coul, out = self._run_prox(u_free, nor32, w, mu, drag, bil)
            for i in range(n):
                s_ref, t_dir, _ = _proximal_reference(u_free[i], nor32[i], float(w[i]), float(mu[i]), float(drag[i]), is_bil)
                u_n_out = float(np.dot(out[i], nor32[i]))
                if is_bil:
                    self.assertAlmostEqual(u_n_out, 0.0, places=5)
                else:
                    expected_n = max(float(np.dot(u_free[i], nor32[i])), 0.0)
                    self.assertAlmostEqual(u_n_out, expected_n, places=5)
                u_t_out = out[i] - u_n_out * nor32[i]
                np.testing.assert_allclose(u_t_out, s_ref * t_dir, atol=2e-4)

    def test_bilateral_is_sign_invariant_under_normal_flip(self):
        rng = np.random.default_rng(29)
        n = 64
        nor = rng.normal(size=(n, 3))
        nor /= np.linalg.norm(nor, axis=1, keepdims=True)
        nor32 = nor.astype(np.float32)
        u_free = rng.normal(size=(n, 3)).astype(np.float32)
        w = rng.uniform(0.1, 3.0, size=n).astype(np.float32)
        mu = rng.uniform(0.0, 0.8, size=n).astype(np.float32)
        drag = rng.uniform(0.0, 5.0, size=n).astype(np.float32)
        bil = np.ones(n, dtype=np.int8)

        _c1, out1 = self._run_prox(u_free, nor32, w, mu, drag, bil)
        _c2, out2 = self._run_prox(u_free, -nor32, w, mu, drag, bil)
        np.testing.assert_allclose(out1, out2, atol=1e-6)

        wp = self.wp
        r = rng.normal(size=(n, 3)).astype(np.float32)
        p1 = wp.zeros(n, dtype=wp.vec3, device="cpu")
        p2 = wp.zeros(n, dtype=wp.vec3, device="cpu")
        wp.launch(self.proj_bilat, dim=n, inputs=[wp.array(mu, dtype=float, device="cpu"), wp.array(nor32, dtype=wp.vec3, device="cpu"), wp.array(r, dtype=wp.vec3, device="cpu")], outputs=[p1], device="cpu")
        wp.launch(self.proj_bilat, dim=n, inputs=[wp.array(mu, dtype=float, device="cpu"), wp.array(-nor32, dtype=wp.vec3, device="cpu"), wp.array(r, dtype=wp.vec3, device="cpu")], outputs=[p2], device="cpu")
        np.testing.assert_allclose(p1.numpy(), p2.numpy(), atol=1e-6)
        # Normal component sign preserved and |r_t| <= mu |r_n|
        p1_np = p1.numpy()
        rn_in = np.sum(r * nor32, axis=1)
        rn_out = np.sum(p1_np * nor32, axis=1)
        np.testing.assert_allclose(rn_out, rn_in, atol=1e-5)
        rt_out = np.linalg.norm(p1_np - rn_out[:, None] * nor32, axis=1)
        self.assertTrue(np.all(rt_out <= mu * np.abs(rn_out) + 1e-5))

    def test_zero_drag_and_unilateral_flag_bitwise_equal_coulomb(self):
        rng = np.random.default_rng(7)
        n = 32
        nor = rng.normal(size=(n, 3))
        nor /= np.linalg.norm(nor, axis=1, keepdims=True)
        nor32 = nor.astype(np.float32)
        u_free = rng.normal(size=(n, 3)).astype(np.float32)
        w = rng.uniform(0.1, 2.0, size=n).astype(np.float32)
        mu = rng.uniform(0.0, 0.5, size=n).astype(np.float32)
        zeros_f = np.zeros(n, dtype=np.float32)
        zeros_b = np.zeros(n, dtype=np.int8)

        c_none, o_none = self._run_prox(u_free, nor32, w, mu, None, None)
        c_zero, o_zero = self._run_prox(u_free, nor32, w, mu, zeros_f, zeros_b)
        np.testing.assert_array_equal(c_none, o_none)
        np.testing.assert_array_equal(c_zero, o_zero)
        np.testing.assert_array_equal(o_none, o_zero)

    def test_fixed_point_and_half_cell_drag_coefficient(self):
        wp = self.wp
        rho = 1000.0
        mu_liq = 2.0
        nu = mu_liq / rho
        h = 0.01
        dt = 1.0 / 240.0
        shares = np.array([0.05, 0.25, 0.5, 1.0], dtype=np.float32)
        node_visc = wp.array(mu_liq * shares, dtype=float, device="cpu")
        wp.launch(self.viscous_wall_drag, dim=len(shares), inputs=[node_visc, dt, h], device="cpu")
        drag = node_visc.numpy()
        w = 1.0 / (rho * shares)
        factor = 1.0 / (1.0 + w * drag)
        np.testing.assert_allclose(factor, 1.0 / (1.0 + 2.0 * nu * dt / (0.5 * h) ** 2), rtol=1e-6)

        # Fixed point: iterating u_k -> prox(u_0 - w * lambda_k) converges to lambda_t = -drag * u_t
        nor = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
        u_init = np.array([[1.0, -0.5, -0.2]], dtype=np.float32)
        d_arr = np.array([drag[2]], dtype=np.float32)
        w_arr = np.array([w[2]], dtype=np.float32)
        mu_c = np.array([0.0], dtype=np.float32)
        lam = np.zeros((1, 3), dtype=np.float32)
        for _ in range(40):
            u_free = u_init - w_arr[:, None] * lam
            _, u = self._run_prox(u_free, nor, w_arr, mu_c, d_arr, None)
            lam = (u - u_free) / w_arr[:, None]
        np.testing.assert_allclose(lam[0, :2], -d_arr[0] * u[0, :2], rtol=1e-4)


def _incline_case(viscosity, h=0.02, layers=2, slope=0.1, gravity=9.81, nx=16, ny=6, collider_basis=None):
    import warp as wp

    import newton
    from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

    r = 0.25 * h
    g = (gravity * math.sin(slope), 0.0, -gravity * math.cos(slope))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=g)
    SolverImplicitMPM.register_custom_attributes(builder)
    for i in range(nx):
        for j in range(ny):
            for k in range(layers):
                p = ((i + 0.5) * 2 * r, (j + 0.5) * 2 * r, (k + 0.5) * 2 * r)
                builder.add_particle(wp.vec3(*p), wp.vec3(0.0), mass=1000.0 * (2 * r) ** 3, radius=r)
    model = builder.finalize(device="cpu")
    model.mpm.young_modulus.fill_(1.0e15)
    model.mpm.yield_pressure.fill_(1.0e15)
    model.mpm.tensile_yield_ratio.fill_(1.0)
    model.mpm.viscosity.fill_(float(viscosity))
    config = SolverImplicitMPM.Config()
    config.voxel_size = h
    config.grid_type = "sparse"
    config.grid_padding = 2
    config.max_iterations = 200
    config.tolerance = 1.0e-6
    if collider_basis is not None:
        config.collider_basis = collider_basis
    solver = SolverImplicitMPM(model, config=config)
    a = np.array([-4.0 * h, -4.0 * h, -2.0 * h])
    b = np.array([(nx * 2 * r) + 4.0 * h, (ny * 2 * r) + 4.0 * h, 0.0])
    box = newton.Mesh.create_box(
        *(0.5 * (b - a)), duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
    )
    pts = wp.array(box.vertices + 0.5 * (a + b), dtype=wp.vec3, device="cpu")
    floor = wp.Mesh(pts, wp.array(box.indices, dtype=int, device="cpu"), wp.zeros_like(pts))
    solver.setup_collider(collider_meshes=[floor], collider_margins=[0.0], collider_friction=[0.0])
    return model, solver, g


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestViscousWallEndToEnd(unittest.TestCase):
    DT = 1.0 / 240.0

    def _capture(self, solver):
        rec = {}
        orig = solver._solve_rheology

        def wrap(scratch, rigidity_operator):
            drag = scratch.collider_viscous_drag
            rec["drag"] = None if drag is None else drag.numpy().copy()
            rec["rows"] = int(scratch.collider_matrix.nrow)
            rec["nodes"] = int(scratch.collider_node_count)
            rec["positions"] = scratch.collider_position_field.dof_values.numpy().copy()
            return orig(scratch, rigidity_operator)

        solver._solve_rheology = wrap
        return rec

    def _run(self, model, solver, steps):
        s0, s1 = model.state(), model.state()
        for _ in range(steps):
            solver.step(s0, s1, control=None, contacts=None, dt=self.DT)
            s0, s1 = s1, s0
        return s0

    def test_drag_lives_in_contact_row_space(self):
        mu = 50.0
        model, solver, _g = _incline_case(mu)
        rec = self._capture(solver)
        state = self._run(model, solver, 1)
        drag = rec["drag"]
        self.assertIsNotNone(drag)
        self.assertEqual(drag.shape[0], rec["nodes"])
        self.assertEqual(rec["rows"], rec["nodes"])
        h = solver._mpm_model.voxel_size
        x = state.particle_q.numpy()
        pos = rec["positions"][: rec["rows"]]
        carrying = np.nonzero(drag[: rec["rows"]] > 0.0)[0]
        self.assertGreater(carrying.size, 0)
        for i in carrying:
            self.assertLess(float(np.min(np.linalg.norm(x - pos[i], axis=1))), 1.5 * math.sqrt(3.0) * h)
        share = drag[carrying] / (2.0 * mu * self.DT / (0.5 * h) ** 2)
        self.assertLess(float(share.max()), 1.0 + 1e-6)

    def test_s2_and_colored_pic8_flow_at_poiseuille_speed(self):
        mu = 100.0
        h = 0.02
        for basis in (None, "pic8"):
            model, solver, g = _incline_case(mu, h=h, collider_basis=basis)
            state = self._run(model, solver, 60)
            u_mean = float(state.particle_qd.numpy()[:, 0].astype(np.float64).mean())
            u_poiseuille = g[0] * h * h / (3.0 * mu / 1000.0)
            self.assertGreater(u_mean, 0.6 * u_poiseuille, msg=f"basis={basis}")
            self.assertLess(u_mean, 1.6 * u_poiseuille, msg=f"basis={basis}")

    def test_inviscid_liquid_has_no_drag_array(self):
        model, solver, _g = _incline_case(0.0)
        rec = self._capture(solver)
        self._run(model, solver, 1)
        self.assertIsNone(rec["drag"])


def _slab_rows(device, ceiling: bool, rule: bool = True, h=0.04):
    import warp as wp

    import newton
    import newton._src.solvers.implicit_mpm.solver_implicit_mpm as sim_mod
    from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

    r = 0.25 * h
    nx, ny, nz = 12, 10, 6
    lo = np.array([-3.0 * h, -2.5 * h, 0.0])
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = lo + (np.array([i, j, k]) + 0.5) * 2 * r
                builder.add_particle(wp.vec3(*p), wp.vec3(0.0), mass=1000.0 * (2 * r) ** 3, radius=r)
    model = builder.finalize(device=device)
    model.mpm.young_modulus.fill_(1.0e15)
    model.mpm.yield_pressure.fill_(1.0e15)
    model.mpm.tensile_yield_ratio.fill_(1.0)
    config = SolverImplicitMPM.Config()
    config.voxel_size = h
    config.grid_type = "sparse"
    config.grid_padding = 2
    config.max_iterations = 4
    config.particle_wall_pushback = True
    config.density_projection = "idp"
    solver = SolverImplicitMPM(model, config=config)
    top = nz * 2 * r
    z0, z1 = (top, top + h) if ceiling else (-h, 0.0)
    mid = 0.5 * (z0 + z1)
    a = np.array([lo[0] - 2 * h, lo[1] - 2 * h, z0])
    b = np.array([lo[0] + nx * 2 * r + 2 * h, lo[1] + ny * 2 * r + 2 * h, z1])
    box = newton.Mesh.create_box(
        *(0.5 * (b - a)), duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
    )
    pts = wp.array(box.vertices + 0.5 * (a + b), dtype=wp.vec3, device=device)
    mesh = wp.Mesh(pts, wp.array(box.indices, dtype=int, device=device), wp.zeros_like(pts))
    solver.setup_collider(collider_meshes=[mesh], collider_margins=[0.0])
    if not rule:
        solver._orient_inside_ties = False

    rec = {}
    orig = sim_mod.rasterize_collider

    def wrap(*args, **kwargs):
        out = orig(*args, **kwargs)
        pos_f, dist_f, nrm_f, ids_a = args[8], args[9], args[10], args[14]
        cb = kwargs.get("collider_bilateral")
        rec["pos"] = pos_f.dof_values.numpy().copy()
        rec["dist"] = dist_f.dof_values.numpy().copy()
        rec["nrm"] = nrm_f.dof_values.numpy().copy()
        rec["ids"] = ids_a.numpy().copy()
        rec["bil"] = np.zeros(len(rec["ids"]), dtype=np.int8) if cb is None else cb.numpy().copy()
        return out

    s0, s1 = model.state(), model.state()
    with mock.patch.object(sim_mod, "rasterize_collider", wrap):
        solver.step(s0, s1, control=None, contacts=None, dt=1.0 / 240.0)
    pos, dist, nrm, ids, bil = rec["pos"], rec["dist"], rec["nrm"], rec["ids"], rec["bil"]
    n = min(len(pos), len(dist), len(nrm), len(ids))
    pos, dist, nrm, ids, bil = pos[:n], dist[:n], nrm[:n], ids[:n], bil[:n]
    hi = lo[:2] + np.array([nx, ny]) * 2 * r
    sel = (ids >= 0) & (np.abs(pos[:, 2] - mid) < 1e-6) & (np.abs(dist + 0.5 * h) < 1e-6)
    sel &= np.all((pos[:, :2] > lo[:2]) & (pos[:, :2] < hi), axis=1)
    order = np.lexsort((pos[sel, 1], pos[sel, 0]))
    return pos[sel][order], nrm[sel][order], bil[sel][order]


def _tilted_body_rows(rule: bool, h=0.04):
    import warp as wp

    import newton
    import newton._src.solvers.implicit_mpm.solver_implicit_mpm as sim_mod
    from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

    r = 0.25 * h
    nx, ny, nz = 14, 14, 12
    lo = np.array([0.13, 0.31, 0.07]) * h
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    half = 1.3 * h
    center = lo + np.array([nx, ny, nz]) * r + np.array([0.21, 0.17, 0.11]) * h
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    rot = wp.quat_from_axis_angle(wp.vec3(*axis), 0.05)
    body = builder.add_body(xform=wp.transform(wp.vec3(*center), rot), mass=1.0)
    builder.add_shape_box(body, hx=half, hy=half, hz=half)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = lo + (np.array([i, j, k]) + 0.5) * 2 * r
                if np.all(np.abs(p - center) < half + r):
                    continue
                builder.add_particle(wp.vec3(*p), wp.vec3(0.0), mass=1000.0 * (2 * r) ** 3, radius=r)
    model = builder.finalize(device="cpu")
    model.mpm.young_modulus.fill_(1.0e15)
    model.mpm.yield_pressure.fill_(1.0e15)
    model.mpm.tensile_yield_ratio.fill_(1.0)
    config = SolverImplicitMPM.Config()
    config.voxel_size = h
    config.grid_type = "fixed"
    config.grid_padding = 2
    config.max_iterations = 4
    config.particle_wall_pushback = True
    config.density_projection = "idp"
    solver = SolverImplicitMPM(model, config=config)
    solver.setup_collider(collider_meshes=[None], collider_body_ids=[body], collider_margins=[0.0])
    if not rule:
        solver._orient_inside_ties = False
    s0, s1 = model.state(), model.state()
    qd = np.zeros((model.body_count, 6), dtype=np.float32)
    qd[body] = [0.3, -0.2, 0.1, 1.0, -2.0, 0.5]
    s0.body_qd.assign(qd)
    fields = {}
    rasterize = sim_mod.rasterize_collider

    def record(*args, **kwargs):
        out = rasterize(*args, **kwargs)
        distance, normal, velocity, friction, adhesion, ids = args[9:15]
        cb = kwargs.get("collider_bilateral")
        fields.update(
            distance=distance.dof_values.numpy().copy(),
            normal=normal.dof_values.numpy().copy(),
            velocity=velocity.numpy().copy(),
            friction=friction.numpy().copy(),
            adhesion=adhesion.numpy().copy(),
            ids=ids.numpy().copy(),
            bil=np.zeros(len(ids), dtype=np.int8) if cb is None else cb.numpy().copy(),
        )
        return out

    with mock.patch.object(sim_mod, "rasterize_collider", record):
        solver.step(s0, s1, control=None, contacts=None, dt=1.0 / 240.0)
    ids = fields["ids"]
    inside = int(((ids >= 0) & (fields["distance"][: len(ids)] < -0.05 * h)).sum())
    return fields, inside


def _thin_baffle_impact(device, from_right: bool, shift_x: float = 0.0, steps: int = 40, rule: bool = True, h=0.02):
    """Liquid slug slamming into a 0.2*h thin baffle sitting on (or shifted slightly from) a Q1 vertex plane."""
    import warp as wp

    import newton
    import newton._src.solvers.implicit_mpm.solver_implicit_mpm as sim_mod
    from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

    r = 0.25 * h
    baffle_x = 0.5 * h + shift_x  # 0.5*h is a Nanogrid Q1 vertex plane
    half_t = 0.1 * h
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    speed = 2.0
    vx = -speed if from_right else speed
    for i in range(6):
        for j in range(6):
            for k in range(6):
                offset = (i + 0.5) * 2 * r + half_t + r
                px = baffle_x + offset if from_right else baffle_x - offset
                py = (j - 2.5) * 2 * r
                pz = (k - 2.5) * 2 * r
                builder.add_particle(wp.vec3(px, py, pz), wp.vec3(vx, 0.0, 0.0), mass=1000.0 * (2 * r) ** 3, radius=r)
    model = builder.finalize(device=device)
    model.mpm.young_modulus.fill_(1.0e15)
    model.mpm.yield_pressure.fill_(1.0e15)
    model.mpm.tensile_yield_ratio.fill_(1.0)
    config = SolverImplicitMPM.Config()
    config.voxel_size = h
    config.grid_type = "sparse"
    config.grid_padding = 2
    config.max_iterations = 80
    config.particle_wall_pushback = True
    config.thin_wall_transfer_mask = True
    config.density_projection = "idp"
    solver = SolverImplicitMPM(model, config=config)
    box = newton.Mesh.create_box(
        half_t, 4.0 * h, 4.0 * h, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
    )
    pts = wp.array(box.vertices + np.array([baffle_x, 0.0, 0.0]), dtype=wp.vec3, device=device)
    mesh = wp.Mesh(pts, wp.array(box.indices, dtype=int, device=device), wp.zeros_like(pts))
    solver.setup_collider(collider_meshes=[mesh], collider_margins=[0.0], collider_friction=[0.05])
    if not rule:
        solver._orient_inside_ties = False

    rec = {"bil": 0, "baffle_nrm": None, "baffle_pos": None}
    orig = sim_mod.rasterize_collider

    def wrap(*args, **kwargs):
        out = orig(*args, **kwargs)
        pos_f, dist_f, nrm_f, ids_a = args[8], args[9], args[10], args[14]
        cb = kwargs.get("collider_bilateral")
        if rec["baffle_nrm"] is None:
            pos = pos_f.dof_values.numpy()
            dist = dist_f.dof_values.numpy()
            nrm = nrm_f.dof_values.numpy()
            ids = ids_a.numpy()
            bil = np.zeros(len(ids), dtype=np.int8) if cb is None else cb.numpy()
            n = min(len(pos), len(dist), len(nrm), len(ids))
            inside = (ids[:n] >= 0) & (dist[:n] < -1e-6)
            order = np.lexsort((pos[:n][inside, 2], pos[:n][inside, 1], pos[:n][inside, 0]))
            rec["bil"] = int((bil[:n][inside] != 0).sum())
            rec["inside"] = int(inside.sum())
            rec["baffle_pos"] = pos[:n][inside][order].copy()
            rec["baffle_nrm"] = nrm[:n][inside][order].copy()
        return out

    s0, s1 = model.state(), model.state()
    with mock.patch.object(sim_mod, "rasterize_collider", wrap):
        for _ in range(steps):
            solver.step(s0, s1, control=None, contacts=None, dt=1.0 / 240.0)
            s0, s1 = s1, s0
    x = s0.particle_q.numpy()
    crossed = int((x[:, 0] < baffle_x - half_t).sum()) if from_right else int((x[:, 0] > baffle_x + half_t).sum())
    return crossed, x.shape[0], rec


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestDualCellBoundaryClassification(unittest.TestCase):
    def test_rows_with_one_closest_exit_keep_query_contact(self):
        on, inside = _tilted_body_rows(rule=True)
        off, _ = _tilted_body_rows(rule=False)
        self.assertGreater(inside, 0)
        np.testing.assert_array_equal(on["ids"], off["ids"])
        active = np.flatnonzero(on["ids"] >= 0)
        self.assertEqual(int(on["bil"][active].sum()), 0)
        for name in ("distance", "normal", "velocity", "friction", "adhesion", "ids"):
            np.testing.assert_array_equal(on[name][active], off[name][active], err_msg=name)

    def test_resolved_floor_and_ceiling_slabs_face_liquid_unilaterally(self):
        pos_f, nrm_f, bil_f = _slab_rows("cpu", ceiling=False)
        self.assertGreater(len(pos_f), 0)
        self.assertTrue(np.all(nrm_f[:, 2] > 0.99))
        self.assertEqual(int(bil_f.sum()), 0)

        pos_c, nrm_c, bil_c = _slab_rows("cpu", ceiling=True)
        self.assertGreater(len(pos_c), 0)
        self.assertTrue(np.all(nrm_c[:, 2] < -0.99))
        self.assertEqual(int(bil_c.sum()), 0)

        # Without the rule, not all ceiling rows face the liquid
        _pos_off, nrm_off, _ = _slab_rows("cpu", ceiling=True, rule=False)
        self.assertFalse(np.all(nrm_off[:, 2] < -0.99))

    def test_subgrid_thin_baffle_symmetric_and_shift_safe(self):
        # Centered thin baffle: both L->R and R->L are bilateral and block penetration cleanly
        crossed_l, n_p, rec_l = _thin_baffle_impact("cpu", from_right=False, shift_x=0.0, steps=40, rule=True)
        crossed_r, _, rec_r = _thin_baffle_impact("cpu", from_right=True, shift_x=0.0, steps=40, rule=True)
        self.assertGreater(rec_l["inside"], 0)
        self.assertEqual(rec_l["bil"], rec_l["inside"])
        self.assertEqual(rec_r["bil"], rec_r["inside"])
        # Canonical +x normal on both sides
        self.assertTrue(np.all(rec_l["baffle_nrm"][:, 0] > 0.99))
        self.assertTrue(np.all(rec_r["baffle_nrm"][:, 0] > 0.99))
        self.assertLess(crossed_l / n_p, 0.02, f"L->R crossed={crossed_l}/{n_p}")
        self.assertLess(crossed_r / n_p, 0.02, f"R->L crossed={crossed_r}/{n_p}")

        # Off-center (+0.03 h) thin baffle: still detected inside dual cell and blocks penetration
        crossed_s, _, rec_s = _thin_baffle_impact("cpu", from_right=False, shift_x=0.0006, steps=40, rule=True)
        self.assertGreater(rec_s["inside"], 0)
        self.assertEqual(rec_s["bil"], rec_s["inside"])
        self.assertLess(crossed_s / n_p, 0.02, f"shifted crossed={crossed_s}/{n_p}")

    def test_coplanar_box_seam_is_not_marked_bilateral(self):
        import warp as wp

        import newton
        import newton._src.solvers.implicit_mpm.solver_implicit_mpm as sim_mod
        from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

        h = 0.02
        r = 0.25 * h
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        for i in range(6):
            for j in range(6):
                for k in range(4):
                    p = (-0.06 + (i + 0.5) * 2 * r, -0.06 + (j + 0.5) * 2 * r, (k + 0.5) * 2 * r)
                    builder.add_particle(wp.vec3(*p), wp.vec3(0.0), mass=1000.0 * (2 * r) ** 3, radius=r)
        model = builder.finalize(device="cpu")
        model.mpm.young_modulus.fill_(1.0e15)
        model.mpm.yield_pressure.fill_(1.0e15)
        model.mpm.tensile_yield_ratio.fill_(1.0)
        config = SolverImplicitMPM.Config()
        config.voxel_size = h
        config.grid_type = "sparse"
        config.grid_padding = 2
        config.max_iterations = 4
        config.particle_wall_pushback = True
        config.density_projection = "idp"
        solver = SolverImplicitMPM(model, config=config)

        # Two thick boxes (thickness 1.5 h > h) concatenated with a coplanar seam at z = 0:
        # floor z in [-0.03, 0.0], side wall y in [-0.09, -0.06], z in [0.0, 0.12].
        b_floor = newton.Mesh.create_box(0.15, 0.15, 0.015, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False)
        b_wall = newton.Mesh.create_box(0.15, 0.015, 0.06, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False)
        v_floor = b_floor.vertices + np.array([0.0, 0.0, -0.015])
        v_wall = b_wall.vertices + np.array([0.0, -0.075, 0.06])
        verts = np.vstack([v_floor, v_wall]).astype(np.float32)
        inds = np.concatenate([b_floor.indices, b_wall.indices + len(v_floor)]).astype(np.int32)
        pts = wp.array(verts, dtype=wp.vec3, device="cpu")
        mesh = wp.Mesh(pts, wp.array(inds, dtype=int, device="cpu"), wp.zeros_like(pts))
        solver.setup_collider(collider_meshes=[mesh], collider_margins=[0.0])

        bil_count = []
        orig = sim_mod.rasterize_collider

        def wrap(*args, **kwargs):
            out = orig(*args, **kwargs)
            cb = kwargs.get("collider_bilateral")
            bil_count.append(0 if cb is None else int((cb.numpy() != 0).sum()))
            return out

        s0, s1 = model.state(), model.state()
        with mock.patch.object(sim_mod, "rasterize_collider", wrap):
            solver.step(s0, s1, control=None, contacts=None, dt=1.0 / 240.0)
        self.assertEqual(bil_count, [0])

    def test_overlapping_box_staves_are_not_marked_bilateral(self):
        import warp as wp

        import newton
        import newton._src.solvers.implicit_mpm.solver_implicit_mpm as sim_mod
        from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

        h = 0.016
        r = 0.25 * h
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        for i in range(6):
            for j in range(6):
                for k in range(6):
                    p = ((i - 2.5) * 2 * r, (j - 2.5) * 2 * r, (k - 2.5) * 2 * r)
                    builder.add_particle(wp.vec3(*p), wp.vec3(0.0), mass=1000.0 * (2 * r) ** 3, radius=r)
        model = builder.finalize(device="cpu")
        model.mpm.young_modulus.fill_(1.0e15)
        model.mpm.yield_pressure.fill_(1.0e15)
        model.mpm.tensile_yield_ratio.fill_(1.0)
        config = SolverImplicitMPM.Config()
        config.voxel_size = h
        config.grid_type = "sparse"
        config.grid_padding = 2
        config.max_iterations = 4
        config.particle_wall_pushback = True
        config.density_projection = "idp"
        solver = SolverImplicitMPM(model, config=config)

        # Two thick (2*h = 32 mm) staves overlapping by 6 mm (< h/2) along y at y in [-3 mm, +3 mm],
        # mimicking adjacent box staves of a compound hollow cylinder: nodes inside the 6 mm overlap have
        # internal end-caps within h/2 on both +/-y sides, yet their flanking S2 points x +/- (h/2) y
        # lie deep inside the staves -> must NOT be marked bilateral.
        stave_a = newton.Mesh.create_box(0.08, 0.032, 0.016, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False)
        stave_b = newton.Mesh.create_box(0.08, 0.032, 0.016, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False)
        va = stave_a.vertices + np.array([0.0, -0.029, -0.032])  # y in [-0.061, +0.003]
        vb = stave_b.vertices + np.array([0.0, +0.029, -0.032])  # y in [-0.003, +0.061]
        verts = np.vstack([va, vb]).astype(np.float32)
        inds = np.concatenate([stave_a.indices, stave_b.indices + len(va)]).astype(np.int32)
        pts = wp.array(verts, dtype=wp.vec3, device="cpu")
        mesh = wp.Mesh(pts, wp.array(inds, dtype=int, device="cpu"), wp.zeros_like(pts))
        solver.setup_collider(collider_meshes=[mesh], collider_margins=[0.0])

        cap = {}
        orig = sim_mod.rasterize_collider

        def wrap(*args, **kwargs):
            out = orig(*args, **kwargs)
            pos_f, dist_f, ids_a = args[8], args[9], args[14]
            cb = kwargs.get("collider_bilateral")
            cap["pos"] = pos_f.dof_values.numpy().copy()
            cap["dist"] = dist_f.dof_values.numpy().copy()
            cap["ids"] = ids_a.numpy().copy()
            cap["bil"] = np.zeros(len(cap["ids"]), dtype=np.int8) if cb is None else cb.numpy().copy()
            return out

        s0, s1 = model.state(), model.state()
        with mock.patch.object(sim_mod, "rasterize_collider", wrap):
            solver.step(s0, s1, control=None, contacts=None, dt=1.0 / 240.0)
        n = min(len(cap["pos"]), len(cap["dist"]), len(cap["ids"]))
        overlap = (cap["ids"][:n] >= 0) & (cap["dist"][:n] < 0.0) & (np.abs(cap["pos"][:n, 1]) < 0.003)
        self.assertGreater(int(overlap.sum()), 0)
        self.assertEqual(int((cap["bil"][:n] != 0).sum()), 0)

    @unittest.skipUnless(_cuda_available(), "CUDA not available")
    def test_cpu_and_cuda_agree_on_slabs_and_thin_baffle(self):
        for ceiling in (False, True):
            pos_c, nrm_c, bil_c = _slab_rows("cpu", ceiling)
            pos_g, nrm_g, bil_g = _slab_rows("cuda:0", ceiling)
            np.testing.assert_array_equal(pos_c, pos_g)
            np.testing.assert_array_equal(np.sign(nrm_c[:, 2]), np.sign(nrm_g[:, 2]))
            np.testing.assert_array_equal(bil_c, bil_g)

        _, _, rec_c = _thin_baffle_impact("cpu", from_right=False, steps=1, rule=True)
        _, _, rec_g = _thin_baffle_impact("cuda:0", from_right=False, steps=1, rule=True)
        np.testing.assert_array_equal(rec_c["baffle_pos"], rec_g["baffle_pos"])
        np.testing.assert_array_equal(np.sign(rec_c["baffle_nrm"][:, 0]), np.sign(rec_g["baffle_nrm"][:, 0]))
        self.assertEqual(rec_c["bil"], rec_g["bil"])


if __name__ == "__main__":
    unittest.main()
