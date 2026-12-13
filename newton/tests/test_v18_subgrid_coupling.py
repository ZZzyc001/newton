# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""WillSim v1.8 Cluster 3B (strictly pure-P0 sub-grid moving thin-body coupling) unit tests.

Covers the discrete single-cell mechanisms:
- Static AST hygiene: zero float ``atomic_add`` in new kernels, zero higher-order pressure (``P1d``/``Q1d``),
  zero card/scene hardcoding.
- ``get_average_face_normal`` / ``collision_sdf``: closed sub-mm thin box has strictly positive SDF directly above
  and below all four edges and corners (no phantom solid curtain from opposing-face normal cancellation).
- ``close_thin_wall_contacts``: skips dynamic two-sided sub-grid colliders (``collider_two_sided_thin != 0``) while
  preserving exact upstream closure on static/one-sided thin walls (``collider_two_sided_thin == 0``).
- ``detect_two_sided_thin_colliders``: flags only dynamic rigid bodies whose local wall thickness is below
  ``node_spacing`` and which have active liquid on both sides; never flags air-backed plates, thick dynamic bodies,
  or static thin baffles.
- Discrete cell momentum-balance Froude-Krylov / Archimedes buoyancy (``subgrid_pressure_buoyancy`` +
  ``apply_buoyancy_to_reference_motion``): exact hydrostatic magnitude & sign, exact zero in zero gravity,
  density-sign separation (light rises, neutral stays suspended, heavy sinks), and bitwise determinism.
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
HAS_WARP = importlib.util.find_spec("warp") is not None

if HAS_WARP:
    import warp as wp
    from newton._src.solvers.implicit_mpm.rasterized_collisions import (
        Collider,
        _ALL_COLLIDER_WORLDS,
        close_thin_wall_contacts,
        collision_sdf,
        get_average_face_normal,
    )

    @wp.kernel
    def _eval_collision_sdf_kernel(
        pts: wp.array[wp.vec3],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        out: wp.array[float],
    ):
        i = wp.tid()
        d, _n, _v, _c, _m = collision_sdf(pts[i], _ALL_COLLIDER_WORLDS, collider, body_q, body_qd, body_q_prev, 0.01)
        out[i] = d

    @wp.kernel
    def _eval_avg_normal_kernel(mesh_id: wp.uint64, pts: wp.array[wp.vec3], out: wp.array[wp.vec3]):
        i = wp.tid()
        out[i] = get_average_face_normal(mesh_id, pts[i])


def _test_devices():
    if not HAS_WARP:
        return []
    devs = ["cpu"]
    if wp.is_cuda_available():
        devs.append("cuda:0")
    return devs


class TestSubgridStaticDiscipline(unittest.TestCase):
    """Static AST and hygiene checks (no Warp required)."""

    def test_no_float_atomics_in_subgrid_kernels(self):
        path = MPM / "phase_fraction_idp.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        allowed_int_targets = {"two_sided_thin", "body_overflow"}
        checked = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in {
                "detect_two_sided_thin_colliders",
                "subgrid_pressure_buoyancy",
                "apply_buoyancy_to_reference_motion",
            }:
                checked.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr in {"atomic_add", "atomic_max", "atomic_min"}:
                            target = sub.args[0]
                            self.assertIsInstance(target, ast.Name)
                            self.assertIn(
                                target.id,
                                allowed_int_targets,
                                f"unexpected atomic on {target.id} in {node.name}",
                            )
        self.assertEqual(
            checked,
            {"detect_two_sided_thin_colliders", "subgrid_pressure_buoyancy", "apply_buoyancy_to_reference_motion"},
        )

    def test_no_higher_order_pressure_or_card_names(self):
        card_re = re.compile(r"\bM[0-6]-\d\d\b|\bG-\d\d\b|\bS13-\d\d\b")
        ho_re = re.compile(r"\bP1d\b|\bQ1d\b")
        for fname in ("phase_fraction_idp.py", "rasterized_collisions.py"):
            src = (MPM / fname).read_text(encoding="utf-8")
            self.assertIsNone(card_re.search(src), f"card ID found in {fname}")
            self.assertIsNone(ho_re.search(src), f"higher-order pressure tag found in {fname}")


def _make_box_mesh(hx, hy, hz, center=(0.0, 0.0, 0.0), device="cpu"):
    import newton

    box = newton.Mesh.create_box(
        hx, hy, hz, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
    )
    pts = wp.array(box.vertices + np.asarray(center, dtype=np.float32), dtype=wp.vec3, device=device)
    idx = wp.array(box.indices, dtype=int, device=device)
    return wp.Mesh(pts, idx, wp.zeros_like(pts))


def _add_tank_shapes(builder, lo, hi, wall_t):
    walls = [
        ((lo[0] - wall_t, lo[1] - wall_t, lo[2] - wall_t), (hi[0] + wall_t, hi[1] + wall_t, lo[2])),
        ((lo[0] - wall_t, lo[1] - wall_t, lo[2]), (lo[0], hi[1] + wall_t, hi[2])),
        ((hi[0], lo[1] - wall_t, lo[2]), (hi[0] + wall_t, hi[1] + wall_t, hi[2])),
        ((lo[0], lo[1] - wall_t, lo[2]), (hi[0], lo[1], hi[2])),
        ((lo[0], hi[1], lo[2]), (hi[0], hi[1] + wall_t, hi[2])),
    ]
    for a, b in walls:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        half = 0.5 * (b - a)
        ctr = 0.5 * (a + b)
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(*ctr), wp.quat_identity()),
            hx=float(half[0]),
            hy=float(half[1]),
            hz=float(half[2]),
        )


def _build_plate_tank_scene(
    *,
    plate_z: float,
    plate_density: float,
    plate_half_extents=(0.03, 0.03, 0.00025),
    gravity=(0.0, 0.0, -9.81),
    v_boost=(0.0, 0.0, 0.0),
    water_z_max: float = 0.12,
    h: float = 0.02,
    dynamic_body: bool = True,
    with_tank: bool = True,
    max_active_cell_count: int | None = None,
    device: str = "cpu",
):
    import newton
    from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

    r = 0.25 * h
    sp = 2.0 * r
    lo = np.array([-0.06, -0.06, 0.0], dtype=np.float64)
    hi = np.array([0.06, 0.06, water_z_max], dtype=np.float64)
    nx = int(round((hi[0] - lo[0]) / sp))
    ny = int(round((hi[1] - lo[1]) / sp))
    nz = int(round((hi[2] - lo[2]) / sp))

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=gravity)
    SolverImplicitMPM.register_custom_attributes(builder)
    mass_p = 1000.0 * (sp**3)
    v0 = np.asarray(v_boost, dtype=np.float64)
    hx, hy, hz = plate_half_extents
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = lo + (np.array([i, j, k]) + 0.5) * sp
                if abs(p[0]) <= hx and abs(p[1]) <= hy and abs(p[2] - plate_z) <= hz + 1e-4:
                    continue
                builder.add_particle(wp.vec3(*p), wp.vec3(*v0), mass=mass_p, radius=r)

    if with_tank:
        _add_tank_shapes(builder, lo, [hi[0], hi[1], water_z_max + 0.06], 2.0 * h)

    if dynamic_body:
        vol_b = 8.0 * hx * hy * hz
        m_b = plate_density * vol_b
        ixx = m_b * ((2 * hy) ** 2 + (2 * hz) ** 2) / 12.0
        iyy = m_b * ((2 * hx) ** 2 + (2 * hz) ** 2) / 12.0
        izz = m_b * ((2 * hx) ** 2 + (2 * hy) ** 2) / 12.0
        body_id = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, plate_z), wp.quat_identity()),
            mass=m_b,
            inertia=wp.mat33(ixx, 0.0, 0.0, 0.0, iyy, 0.0, 0.0, 0.0, izz),
            com=wp.vec3(0.0, 0.0, 0.0),
        )
        builder.add_shape_box(
            body=body_id,
            hx=hx,
            hy=hy,
            hz=hz,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0),
        )
    else:
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(0.0, 0.0, plate_z), wp.quat_identity()),
            hx=hx,
            hy=hy,
            hz=hz,
        )

    model = builder.finalize(device=device)
    model.mpm.young_modulus.fill_(1.0e15)
    model.mpm.yield_pressure.fill_(1.0e15)
    model.mpm.tensile_yield_ratio.fill_(1.0)

    config = SolverImplicitMPM.Config()
    config.voxel_size = h
    config.grid_type = "fixed"
    config.grid_padding = 2
    if max_active_cell_count is not None:
        config.max_active_cell_count = max_active_cell_count
    config.max_iterations = 20
    config.strain_basis = "P0"
    config.particle_wall_pushback = True
    config.thin_wall_transfer_mask = True
    config.density_projection = "idp"
    solver = SolverImplicitMPM(model, config=config)
    solver._mpm_model.collider.material_thickness.zero_()
    solver._mpm_model.collider.collider_max_thickness.zero_()

    # Find the collider ID belonging to the plate (last shape / dynamic body)
    c_body = solver._mpm_model.collider.collider_body_index.numpy()
    plate_cid = int(np.where(c_body >= 0)[0][0]) if dynamic_body else int(len(c_body) - 1)

    state_0 = model.state()
    state_1 = model.state()
    if dynamic_body and np.any(v0 != 0.0):
        bqd = state_0.body_qd.numpy()
        bqd[0, 0:3] = v0
        state_0.body_qd.assign(bqd)
    return model, solver, state_0, state_1, plate_cid


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestThinBoxNormalSign(unittest.TestCase):
    """Sub-mm closed box must keep positive SDF above and below all four edges and corners."""

    def test_sub_mm_box_edges_have_positive_exterior_sdf(self):
        import newton
        from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

        for device in _test_devices():
            with self.subTest(device=device):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
                SolverImplicitMPM.register_custom_attributes(builder)
                builder.add_particle(wp.vec3(0.0, 0.0, 0.05), wp.vec3(0.0), mass=1e-3, radius=0.005)
                model = builder.finalize(device=device)
                cfg = SolverImplicitMPM.Config()
                cfg.voxel_size = 0.02
                solver = SolverImplicitMPM(model, config=cfg)
                mesh = _make_box_mesh(0.05, 0.05, 0.00025, device=device)
                solver.setup_collider(collider_meshes=[mesh], collider_margins=[0.0])
                collider = solver._mpm_model.collider
                collider.query_max_dist = 0.1
                queries = np.array(
                    [
                        [0.05, 0.0, 0.03],
                        [-0.05, 0.0, 0.03],
                        [0.0, 0.05, -0.03],
                        [0.0, -0.05, -0.03],
                        [0.05, 0.05, 0.03],
                        [-0.05, -0.05, -0.03],
                        [0.0, 0.0, 0.03],
                        [0.0, 0.0, 0.0],
                    ],
                    dtype=np.float32,
                )
                out = wp.empty(len(queries), dtype=float, device=device)
                state = model.state()
                wp.launch(
                    _eval_collision_sdf_kernel,
                    dim=len(queries),
                    inputs=[
                        wp.array(queries, dtype=wp.vec3, device=device),
                        collider,
                        state.body_q,
                        state.body_qd,
                        None,
                    ],
                    outputs=[out],
                    device=device,
                )
                vals = out.numpy()
                for idx in range(7):
                    self.assertGreater(float(vals[idx]), 0.029, f"edge/corner query {idx} got sdf={vals[idx]}")
                self.assertLess(float(vals[7]), 0.0)

    def test_abutting_box_seam_preserves_upstream_normal(self):
        """Coplanar abutting tank walls keep upstream 45-deg pseudonormal (no back-face false positive)."""
        import newton

        box_x = newton.Mesh.create_box(
            0.015, 0.09, 0.15, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        box_y = newton.Mesh.create_box(
            0.12, 0.015, 0.15, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        v_x = box_x.vertices + np.array([-0.105, 0.0, 0.15], dtype=np.float32)
        v_y = box_y.vertices + np.array([0.0, -0.105, 0.15], dtype=np.float32)
        verts = np.concatenate([v_x, v_y], axis=0)
        inds = np.concatenate([box_x.indices, box_y.indices + len(v_x)], axis=0)
        for device in _test_devices():
            with self.subTest(device=device):
                pts = wp.array(verts, dtype=wp.vec3, device=device)
                idx = wp.array(inds, dtype=int, device=device)
                mesh = wp.Mesh(pts, idx, wp.zeros_like(pts))
                q = wp.array([[-0.0898, -0.09, 0.15]], dtype=wp.vec3, device=device)
                out = wp.empty(1, dtype=wp.vec3, device=device)
                wp.launch(_eval_avg_normal_kernel, dim=1, inputs=[mesh.id, q], outputs=[out], device=device)
                n = out.numpy()[0]
                expected = np.array([1.0, 1.0, 0.0], dtype=np.float32) / np.sqrt(2.0)
                np.testing.assert_allclose(n, expected, atol=1e-5)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestCloseThinWallTwoSidedSkip(unittest.TestCase):
    """``close_thin_wall_contacts`` seals non-two-sided thin walls and skips dynamic two-sided thin colliders."""

    def test_skips_two_sided_thin_while_sealing_static_thin_wall(self):
        import newton
        from newton._src.solvers.implicit_mpm.solver_implicit_mpm import SolverImplicitMPM

        h = 0.02
        for device in _test_devices():
            with self.subTest(device=device):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
                SolverImplicitMPM.register_custom_attributes(builder)
                builder.add_particle(wp.vec3(0.0, 0.0, -0.01), wp.vec3(0.0), mass=1e-3, radius=0.005)
                model = builder.finalize(device=device)
                cfg = SolverImplicitMPM.Config()
                cfg.voxel_size = h
                solver = SolverImplicitMPM(model, config=cfg)
                mesh = _make_box_mesh(0.10, 0.10, 0.00025, center=(0.0, 0.0, 0.0), device=device)
                solver.setup_collider(collider_meshes=[mesh], collider_margins=[0.0])
                collider = solver._mpm_model.collider
                collider.query_max_dist = 0.1
                state = model.state()

                def _run(two_sided_flag):
                    collider.collider_two_sided_thin = wp.array([two_sided_flag], dtype=int, device=device)
                    node_pos = wp.array([[0.0, 0.0, 0.005], [0.0, 0.0, 0.015]], dtype=wp.vec3, device=device)
                    env_off = wp.array([0, 2], dtype=int, device=device)
                    node_vol = wp.array([1.0, 1.0], dtype=float, device=device)
                    dist = wp.array([0.00475, 0.01475], dtype=float, device=device)
                    vel = wp.zeros(2, dtype=wp.vec3, device=device)
                    nor = wp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=wp.vec3, device=device)
                    fric = wp.zeros(2, dtype=float, device=device)
                    adh = wp.zeros(2, dtype=float, device=device)
                    cid = wp.array([0, 0], dtype=int, device=device)
                    wp.launch(
                        close_thin_wall_contacts,
                        dim=2,
                        inputs=[
                            collider,
                            state.body_q,
                            state.body_qd,
                            None,
                            h,
                            0.01,
                            node_pos,
                            env_off,
                            node_vol,
                            None,
                        ],
                        outputs=[dist, vel, nor, fric, adh, cid],
                        device=device,
                    )
                    return dist.numpy(), nor.numpy()

                # Static/one-sided thin wall (flag=0): both nodes within voxel_size closed (exact upstream behavior)
                d0, n0 = _run(0)
                self.assertAlmostEqual(float(d0[0]), 0.0, places=6)
                self.assertAlmostEqual(float(d0[1]), 0.0, places=6)
                self.assertGreater(float(n0[0, 2]), 0.99)
                # Immersed two-sided thin dynamic body (flag=1): skipped cleanly
                d1, _n1 = _run(1)
                self.assertAlmostEqual(float(d1[0]), 0.00475, places=6)
                self.assertAlmostEqual(float(d1[1]), 0.01475, places=6)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestTwoSidedThinDetection(unittest.TestCase):
    """Device-only two-sided thin dynamic collider classification."""

    def test_immersed_subgrid_dynamic_plate_detected_and_non_targets_excluded(self):
        dt = 1.0 / 120.0
        for device in _test_devices():
            with self.subTest(device=device, case="immersed_thin_dynamic"):
                _m, solver, s0, s1, pid = _build_plate_tank_scene(
                    plate_z=0.06, plate_density=2500.0, dynamic_body=True, device=device
                )
                solver.step(s0, s1, control=None, contacts=None, dt=dt)
                flags = solver._idp.collider_two_sided_thin.numpy()
                self.assertEqual(int(flags[pid]), 1)
                for cid in range(len(flags)):
                    if cid != pid:
                        self.assertEqual(int(flags[cid]), 0)

            with self.subTest(device=device, case="air_backed_top_plate"):
                _m, solver, s0, s1, pid = _build_plate_tank_scene(
                    plate_z=0.125, plate_density=500.0, dynamic_body=True, device=device
                )
                solver.step(s0, s1, control=None, contacts=None, dt=dt)
                flags = solver._idp.collider_two_sided_thin.numpy()
                self.assertEqual(int(flags[pid]), 0)

            with self.subTest(device=device, case="thick_dynamic_box"):
                _m, solver, s0, s1, pid = _build_plate_tank_scene(
                    plate_z=0.06,
                    plate_density=2500.0,
                    plate_half_extents=(0.02, 0.02, 0.015),  # 30 mm > node_spacing 10 mm
                    dynamic_body=True,
                    device=device,
                )
                for _ in range(3):
                    solver.step(s0, s1, control=None, contacts=None, dt=dt)
                    flags = solver._idp.collider_two_sided_thin.numpy()
                    self.assertEqual(int(flags[pid]), 0)
                    s0, s1 = s1, s0

            with self.subTest(device=device, case="thick_box_corner_no_false_positive"):
                # Floating thick box partially submerged so particles hug its lower 90-deg edges/corners
                _m, solver, s0, s1, pid = _build_plate_tank_scene(
                    plate_z=0.115,
                    plate_density=500.0,
                    plate_half_extents=(0.025, 0.025, 0.025),  # 50 mm cube
                    dynamic_body=True,
                    device=device,
                )
                for _ in range(5):
                    solver.step(s0, s1, control=None, contacts=None, dt=dt)
                    flags = solver._idp.collider_two_sided_thin.numpy()
                    self.assertEqual(int(flags[pid]), 0)
                    s0, s1 = s1, s0

            with self.subTest(device=device, case="static_thin_baffle"):
                _m, solver, s0, s1, pid = _build_plate_tank_scene(
                    plate_z=0.06, plate_density=2500.0, dynamic_body=False, device=device
                )
                solver.step(s0, s1, control=None, contacts=None, dt=dt)
                flags = solver._idp.collider_two_sided_thin.numpy()
                self.assertEqual(int(flags[pid]), 0)


@unittest.skipUnless(HAS_WARP, "warp not installed")
class TestSubgridBuoyancyPhysics(unittest.TestCase):
    """Hydrostatic Archimedes magnitude, zero-g null, density separation, and bitwise determinism."""

    def test_hydrostatic_magnitude_zero_g_and_determinism(self):
        from newton._src.solvers.implicit_mpm.phase_fraction_idp import _FIXED_SCALE

        dt = 1.0 / 120.0
        vol_plate = 0.06 * 0.06 * 0.0005  # 1.8e-6 m^3
        expected_buoy = 1000.0 * 9.81 * vol_plate * dt  # 1.4715e-4 N s

        for device in _test_devices():
            with self.subTest(device=device, case="hydrostatic_archimedes"):
                _m, solver, s0, s1, _pid = _build_plate_tank_scene(
                    plate_z=0.06, plate_density=1000.0, gravity=(0.0, 0.0, -9.81), device=device
                )
                solver.step(s0, s1, control=None, contacts=None, dt=dt)
                buoy_z = float(solver._idp.body_overflow.numpy()[0, 2]) / float(_FIXED_SCALE)
                self.assertGreater(buoy_z, 0.85 * expected_buoy)
                self.assertLess(buoy_z, 1.15 * expected_buoy)

            with self.subTest(device=device, case="zero_gravity"):
                _m, solver, s0, s1, _pid = _build_plate_tank_scene(
                    plate_z=0.06, plate_density=1000.0, gravity=(0.0, 0.0, 0.0), device=device
                )
                solver.step(s0, s1, control=None, contacts=None, dt=dt)
                buoy = solver._idp.body_overflow.numpy()[0, :3].astype(np.float64) / float(_FIXED_SCALE)
                self.assertLess(float(np.linalg.norm(buoy)), 1.0e-7)

            with self.subTest(device=device, case="free_fall_galilean_null"):
                for v_boost in ((0.0, 0.0, 0.0), (0.3, -0.2, 0.15)):
                    _m, solver, s0, s1, _pid = _build_plate_tank_scene(
                        plate_z=0.06,
                        plate_density=1000.0,
                        gravity=(0.0, 0.0, -9.81),
                        v_boost=v_boost,
                        with_tank=False,
                        device=device,
                    )
                    solver.step(s0, s1, control=None, contacts=None, dt=dt)
                    buoy = solver._idp.body_overflow.numpy()[0, :3].astype(np.float64) / float(_FIXED_SCALE)
                    self.assertLess(
                        float(np.linalg.norm(buoy)),
                        1.0e-5,
                        f"free-fall Galilean boost {v_boost} produced spurious buoyancy {buoy}",
                    )

            with self.subTest(device=device, case="bitwise_determinism"):
                _m0, sol0, a0, a1, _p0 = _build_plate_tank_scene(
                    plate_z=0.06, plate_density=1000.0, gravity=(0.0, 0.0, -9.81), device=device
                )
                _m1, sol1, b0, b1, _p1 = _build_plate_tank_scene(
                    plate_z=0.06, plate_density=1000.0, gravity=(0.0, 0.0, -9.81), device=device
                )
                sol0.step(a0, a1, control=None, contacts=None, dt=dt)
                sol1.step(b0, b1, control=None, contacts=None, dt=dt)
                np.testing.assert_array_equal(a1.particle_q.numpy(), b1.particle_q.numpy())
                np.testing.assert_array_equal(
                    sol0._idp.body_wall_impulse.numpy(), sol1._idp.body_wall_impulse.numpy()
                )

    def test_precontact_buoyancy_separates_light_neutral_heavy(self):
        """Explicit rigid+MPM loop: light rises, neutral stays suspended, heavy sinks."""
        dt = 1.0 / 120.0
        g_z = -9.81
        for device in _test_devices():
            z_end = {}
            for label, rho in (("light", 500.0), ("neutral", 1000.0), ("heavy", 2500.0)):
                model, solver, s0, s1, _pid = _build_plate_tank_scene(
                    plate_z=0.06, plate_density=rho, gravity=(0.0, 0.0, g_z), device=device
                )
                m_b = float(model.body_mass.numpy()[0])
                for _ in range(20):
                    bqd = s0.body_qd.numpy()
                    bqd[0, 2] += g_z * dt
                    s0.body_qd.assign(bqd)
                    solver.step(s0, s1, control=None, contacts=None, dt=dt)
                    imp = solver._idp.body_wall_impulse.numpy()[0]
                    bqd = s0.body_qd.numpy()
                    bqd[0, 0:3] += imp[0:3] / m_b
                    bq = s0.body_q.numpy()
                    bq[0, 0:3] += bqd[0, 0:3] * dt
                    s1.body_q.assign(bq)
                    s1.body_qd.assign(bqd)
                    s0, s1 = s1, s0
                z_end[label] = float(s0.body_q.numpy()[0, 2])
            self.assertGreater(z_end["light"], 0.062, f"light failed to rise: {z_end}")
            self.assertLess(abs(z_end["neutral"] - 0.06), 0.002, f"neutral drifted: {z_end}")
            self.assertLess(z_end["heavy"], 0.054, f"heavy failed to sink: {z_end}")

    def test_cuda_graph_captured_equals_eager_bitwise(self):
        """Captured CUDA graph step matches eager step bit-for-bit on immersed two-sided thin plate."""
        if not wp.is_cuda_available():
            self.skipTest("CUDA device required")
        dt = 1.0 / 120.0
        _m0, sol0, a0, a1, _p0 = _build_plate_tank_scene(
            plate_z=0.06,
            plate_density=2500.0,
            gravity=(0.0, 0.0, -9.81),
            max_active_cell_count=1024,
            device="cuda:0",
        )
        _m1, sol1, b0, b1, _p1 = _build_plate_tank_scene(
            plate_z=0.06,
            plate_density=2500.0,
            gravity=(0.0, 0.0, -9.81),
            max_active_cell_count=1024,
            device="cuda:0",
        )
        # Warm up both solvers on step 0 outside capture (allocates grid/IDP buffers)
        sol0.step(a0, a1, control=None, contacts=None, dt=dt)
        sol1.step(b0, b1, control=None, contacts=None, dt=dt)
        # Step 1: eager on sol0, graph-captured on sol1
        sol0.step(a1, a0, control=None, contacts=None, dt=dt)
        with wp.ScopedCapture(device="cuda:0") as capture:
            sol1.step(b1, b0, control=None, contacts=None, dt=dt)
        wp.capture_launch(capture.graph)
        wp.synchronize_device("cuda:0")
        np.testing.assert_array_equal(a0.particle_q.numpy(), b0.particle_q.numpy())
        np.testing.assert_array_equal(a0.particle_qd.numpy(), b0.particle_qd.numpy())
        np.testing.assert_array_equal(
            sol0._idp.body_wall_impulse.numpy(), sol1._idp.body_wall_impulse.numpy()
        )


if __name__ == "__main__":
    unittest.main()
