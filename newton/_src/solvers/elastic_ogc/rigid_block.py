# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""GPU monolithic local Schur coupling of a rigid joint forest with the OGC elastic solve.

A *rigid block* is a world-rooted forest of rigid bodies with reduced coordinates ``q`` (``n_q`` DOFs):
free roots (6 DOFs: world translation + rotation vector about the body origin), compliant prismatic
joints (``spring_1d`` / prismatic with stiffness and damping), revolute joints (stiffness, damping) and
fixed joints. Each Newton iteration of :class:`SolverElasticOGC` solves the coupled system

    [A_ss  C   ] [dx]     [g_s]
    [C^T   A_qq] [dq] = - [g_q]

by block elimination with ``n_q + 1`` PCG solves sharing one preconditioner:
``A_ss dx0 = -g_s``, ``A_ss W_j = -C_j``, ``S = A_qq + C^T W``, ``S dq = -(g_q + C^T dx0)`` (dense Cholesky on
the device), ``dx = dx0 + W dq``. ``A_qq = c_m M_q(q) + s_f (K_j + c_v C_j) + J_c^T H_c J_c`` collects the
generalized mass, joint compliance and the contact blocks; ``C = -H_c J_c`` couples the boundary vertices
in contact with moving obstacles. Coriolis / gyroscopic terms are omitted (frozen-mass linearization).

Everything after :meth:`RigidBlockGPU.bind_initial_state` (host, once) runs on the device and is CUDA-graph
capturable. This module also carries the NumPy twins used by the CPU tests (spec extraction, forward
kinematics, point Jacobians, generalized mass, Schur elimination).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "JOINT_FIXED",
    "JOINT_FREE",
    "JOINT_PRISMATIC",
    "JOINT_REVOLUTE",
    "RigidBlockBody",
    "RigidBlockGPU",
    "RigidBlockSpec",
    "build_rigid_block_spec",
    "forward_kinematics_cpu",
    "generalized_mass_cpu",
    "legacy_spring_carrier_step_cpu",
    "point_jacobian_cpu",
    "schur_solve_cpu",
]

JOINT_FIXED = 0
JOINT_PRISMATIC = 1
JOINT_REVOLUTE = 2
JOINT_FREE = 3

_JOINT_DOFS = {JOINT_FIXED: 0, JOINT_PRISMATIC: 1, JOINT_REVOLUTE: 1, JOINT_FREE: 6}
_JOINT_KIND = {"fixed": JOINT_FIXED, "prismatic": JOINT_PRISMATIC, "spring_1d": JOINT_PRISMATIC,
               "revolute": JOINT_REVOLUTE, "free": JOINT_FREE}

SHAPE_NONE = 0
SHAPE_BOX = 1
SHAPE_SPHERE = 2
SHAPE_CAPSULE = 3


@dataclass
class RigidBlockBody:
    """One rigid body of the block (all vectors in the world frame of the initial configuration).

    Attributes:
        body_index: Index into ``State.body_q``.
        parent: Index of the parent body in the block's body list (``-1`` for the world).
        joint: ``"free"``, ``"prismatic"`` / ``"spring_1d"``, ``"revolute"`` or ``"fixed"``.
        axis: Joint axis (prismatic / revolute).
        anchor: Joint anchor point (revolute pivot).
        stiffness, damping: Joint spring stiffness and damping (``N/m``, ``N s/m`` or ``N m/rad``, ``N m s/rad``).
        rest_offset: Joint coordinate at which the spring is relaxed (relative to the initial configuration).
        mass: Body mass [kg].
        inertia: Body-frame inertia about the body origin (3x3) [kg m^2].
        shape: ``"box"`` (``dims`` = half extents), ``"sphere"`` (``dims[0]`` = radius), ``"capsule"``
            (``dims`` = radius, half length along local z) or ``"none"``.
        mu: Coulomb coefficient of the body surface.
    """

    body_index: int
    parent: int
    joint: str
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    anchor: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    stiffness: float = 0.0
    damping: float = 0.0
    rest_offset: float = 0.0
    mass: float = 0.0
    inertia: Any = None
    shape: str = "none"
    dims: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mu: float = 0.0


@dataclass
class RigidBlockSpec:
    """Topologically ordered rigid block with its DOF layout."""

    bodies: List[RigidBlockBody]
    n_q: int
    dof_start: np.ndarray
    dof_type: np.ndarray  # 0 translation, 1 rotation
    dof_free: np.ndarray  # 1 for DOFs of free roots (incremental coordinates)
    affects: np.ndarray  # (n_b, n_q) 0/1: DOF j moves body b
    kinds: np.ndarray
    dof_k: np.ndarray = field(default_factory=lambda: np.zeros(0))
    dof_c: np.ndarray = field(default_factory=lambda: np.zeros(0))
    dof_rest: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_b(self) -> int:
        return len(self.bodies)

    @property
    def has_free_roots(self) -> bool:
        return bool(np.any(self.kinds == JOINT_FREE))


def build_rigid_block_spec(bodies: Sequence[RigidBlockBody]) -> RigidBlockSpec:
    """Order bodies parents-first, assign DOFs and the ancestor (affects) matrix.

    Raises:
        ValueError: Unknown joint kind, a cycle / missing parent, or a free joint below another body.
    """
    bodies = list(bodies)
    n = len(bodies)
    order: List[int] = []
    placed = [False] * n
    while len(order) < n:
        progressed = False
        for i, b in enumerate(bodies):
            if placed[i]:
                continue
            if b.parent < 0 or (0 <= b.parent < n and placed[b.parent]):
                order.append(i)
                placed[i] = True
                progressed = True
        if not progressed:
            raise ValueError("rigid block: joint graph is not a world-rooted forest")
    remap = {old: new for new, old in enumerate(order)}
    ordered = []
    for old in order:
        b = bodies[old]
        if b.joint not in _JOINT_KIND:
            raise ValueError(f"rigid block: unsupported joint kind {b.joint!r}")
        parent = remap[b.parent] if b.parent >= 0 else -1
        if _JOINT_KIND[b.joint] == JOINT_FREE and parent >= 0:
            raise ValueError("rigid block: free joints must be roots")
        ordered.append(RigidBlockBody(**{**b.__dict__, "parent": parent}))
    kinds = np.array([_JOINT_KIND[b.joint] for b in ordered], dtype=np.int32)
    dof_start = np.zeros(n, dtype=np.int32)
    n_q = 0
    for i in range(n):
        dof_start[i] = n_q
        n_q += _JOINT_DOFS[int(kinds[i])]
    dof_type = np.zeros(n_q, dtype=np.int32)
    dof_free = np.zeros(n_q, dtype=np.int32)
    dof_k = np.zeros(n_q, dtype=np.float64)
    dof_c = np.zeros(n_q, dtype=np.float64)
    dof_rest = np.zeros(n_q, dtype=np.float64)
    for i, b in enumerate(ordered):
        j0 = int(dof_start[i])
        if kinds[i] == JOINT_FREE:
            dof_type[j0 + 3: j0 + 6] = 1
            dof_free[j0: j0 + 6] = 1
        elif kinds[i] in (JOINT_PRISMATIC, JOINT_REVOLUTE):
            dof_type[j0] = 1 if kinds[i] == JOINT_REVOLUTE else 0
            dof_k[j0] = float(b.stiffness)
            dof_c[j0] = float(b.damping)
            dof_rest[j0] = float(b.rest_offset)
    affects = np.zeros((n, n_q), dtype=np.int32)
    for i in range(n):
        a = i
        while a >= 0:
            j0 = int(dof_start[a])
            affects[i, j0: j0 + _JOINT_DOFS[int(kinds[a])]] = 1
            a = ordered[a].parent
    return RigidBlockSpec(bodies=ordered, n_q=n_q, dof_start=dof_start, dof_type=dof_type, dof_free=dof_free,
                          affects=affects, kinds=kinds, dof_k=dof_k, dof_c=dof_c, dof_rest=dof_rest)


# ---------------------------------------------------------------------------
# NumPy twins
# ---------------------------------------------------------------------------


def _rotvec_to_matrix(th: np.ndarray) -> np.ndarray:
    th = np.asarray(th, dtype=np.float64)
    a = float(np.linalg.norm(th))
    if a == 0.0:
        return np.eye(3)
    k = th / a
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * (K @ K)


def _rest_frames(spec: RigidBlockSpec, poses0: Sequence[Tuple[np.ndarray, np.ndarray]]):
    """Joint data in parent frames: (axis_p, anchor_p, R_rel, p_rel) per body from initial world poses."""
    out = []
    for i, b in enumerate(spec.bodies):
        Rc, pc = (np.asarray(poses0[i][0], dtype=np.float64), np.asarray(poses0[i][1], dtype=np.float64))
        if b.parent >= 0:
            Rp, pp = (np.asarray(poses0[b.parent][0], dtype=np.float64), np.asarray(poses0[b.parent][1], dtype=np.float64))
        else:
            Rp, pp = np.eye(3), np.zeros(3)
        ax = np.asarray(b.axis, dtype=np.float64)
        nrm = float(np.linalg.norm(ax))
        ax = ax / nrm if nrm > 0.0 else np.array([0.0, 0.0, 1.0])
        out.append((Rp.T @ ax, Rp.T @ (np.asarray(b.anchor, dtype=np.float64) - pp), Rp.T @ Rc, Rp.T @ (pc - pp)))
    return out


def forward_kinematics_cpu(spec: RigidBlockSpec, poses0, q: np.ndarray, poses_n=None):
    """World poses ``(R, p)`` and DOF axes / anchors at coordinates ``q`` (free DOFs relative to ``poses_n``)."""
    frames = _rest_frames(spec, poses0)
    poses_n = poses0 if poses_n is None else poses_n
    poses: List[Tuple[np.ndarray, np.ndarray]] = []
    axes = np.zeros((spec.n_q, 3))
    anchors = np.zeros((spec.n_q, 3))
    for i, b in enumerate(spec.bodies):
        j0 = int(spec.dof_start[i])
        kind = int(spec.kinds[i])
        if kind == JOINT_FREE:
            Rn, pn = (np.asarray(poses_n[i][0], dtype=np.float64), np.asarray(poses_n[i][1], dtype=np.float64))
            R = _rotvec_to_matrix(q[j0 + 3: j0 + 6]) @ Rn
            p = pn + q[j0: j0 + 3]
            for k in range(3):
                axes[j0 + k, k] = 1.0
                axes[j0 + 3 + k, k] = 1.0
                anchors[j0 + k] = p
                anchors[j0 + 3 + k] = p
        else:
            Rp, pp = poses[b.parent] if b.parent >= 0 else (np.eye(3), np.zeros(3))
            ax_p, an_p, R_rel, p_rel = frames[i]
            if kind == JOINT_PRISMATIC:
                Rj, pj = np.eye(3), ax_p * q[j0]
            elif kind == JOINT_REVOLUTE:
                Rj = _rotvec_to_matrix(ax_p * q[j0])
                pj = an_p - Rj @ an_p
            else:
                Rj, pj = np.eye(3), np.zeros(3)
            R = Rp @ Rj @ R_rel
            p = pp + Rp @ (pj + Rj @ p_rel)
            if kind in (JOINT_PRISMATIC, JOINT_REVOLUTE):
                axes[j0] = Rp @ ax_p
                anchors[j0] = pp + Rp @ an_p
        poses.append((R, p))
    return poses, axes, anchors


def point_jacobian_cpu(spec: RigidBlockSpec, axes: np.ndarray, anchors: np.ndarray, body: int, p: np.ndarray) -> np.ndarray:
    """3 x n_q point Jacobian of a point ``p`` rigidly attached to ``body`` (twin of ``rb_jacobian_column``)."""
    J = np.zeros((3, spec.n_q))
    for j in range(spec.n_q):
        if spec.affects[body, j]:
            J[:, j] = axes[j] if spec.dof_type[j] == 0 else np.cross(axes[j], np.asarray(p) - anchors[j])
    return J


def generalized_mass_cpu(spec: RigidBlockSpec, poses, axes: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """``M_q = sum_b J_b^T diag(m_b I, R I_b R^T) J_b`` with body Jacobians at the body origins."""
    M = np.zeros((spec.n_q, spec.n_q))
    for i, b in enumerate(spec.bodies):
        R, p = poses[i]
        Ib = np.zeros((3, 3)) if b.inertia is None else np.asarray(b.inertia, dtype=np.float64)
        Iw = R @ Ib @ R.T
        Jl = point_jacobian_cpu(spec, axes, anchors, i, p)
        Ja = np.zeros((3, spec.n_q))
        for j in range(spec.n_q):
            if spec.affects[i, j] and spec.dof_type[j] == 1:
                Ja[:, j] = axes[j]
        M += float(b.mass) * Jl.T @ Jl + Ja.T @ Iw @ Ja
    return M


def schur_solve_cpu(A_ss: np.ndarray, C: np.ndarray, A_qq: np.ndarray, g_s: np.ndarray, g_q: np.ndarray):
    """Block elimination exactly as on the device: returns ``(dx, dq, S)``."""
    dx0 = -np.linalg.solve(A_ss, g_s)
    W = -np.linalg.solve(A_ss, C)
    S = A_qq + C.T @ W
    dq = -np.linalg.solve(S, g_q + C.T @ dx0)
    return dx0 + W @ dq, dq, S


def legacy_spring_carrier_step_cpu(M_s: float, m_p: float, h: float, k: float, c: float, h_ogc: float,
                                   g_soft: float, g_pan: float) -> Tuple[float, float]:
    """The retired 2x2 Schur update of the spring-mounted carrier (soft rigid shift, carrier height)."""
    a11 = M_s / (h * h) + h_ogc
    a22 = m_p / (h * h) + k + c / h + h_ogc
    a12 = -h_ogc
    det = a11 * a22 - a12 * a12
    return (-a22 * g_soft + a12 * g_pan) / det, (a12 * g_soft - a11 * g_pan) / det


def _sample_points(b: RigidBlockBody) -> Tuple[List[Tuple[float, float, float]], float]:
    """Body-frame contact sample points of a rigid body shape and their radius."""
    d = [float(v) for v in b.dims]
    if b.shape == "box":
        return [(sx * d[0], sy * d[1], sz * d[2]) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], 0.0
    if b.shape == "sphere":
        return [(0.0, 0.0, 0.0)], d[0]
    if b.shape == "capsule":
        return [(0.0, 0.0, -d[1]), (0.0, 0.0, d[1])], d[0]
    return [], 0.0


# ---------------------------------------------------------------------------
# Device kernels
# ---------------------------------------------------------------------------

_RB_KERNELS = None

# One-block tile reduction for relative pair bounds (exact min, zero float atomics).
PAIR_REDUCE_BLOCK_DIM = 256


def _get_rb_kernels():
    global _RB_KERNELS
    if _RB_KERNELS is not None:
        return _RB_KERNELS

    import warp as wp

    # With postponed annotations Warp resolves parameter types from the function globals + closure:
    # bind wp module-wide so functions whose body does not reference wp still resolve their annotations.
    globals()["wp"] = wp

    from .ogc_contact import get_ogc_kernels

    _ok = get_ogc_kernels()
    jcol = _ok["rb_jacobian_column"]
    obstacle_sdf = _ok["obstacle_sdf"]
    barrier_reach = _ok["barrier_reach"]

    @wp.func
    def _quat_exp(th: wp.vec3) -> wp.quat:
        a = wp.length(th)
        if a == 0.0:
            return wp.quat_identity()
        return wp.quat_from_axis_angle(th / a, a)

    @wp.func
    def _quat_log(q: wp.quat) -> wp.vec3:
        v = wp.vec3(q[0], q[1], q[2])
        w = q[3]
        if w < 0.0:
            v = -v
            w = -w
        s = wp.length(v)
        if s == 0.0:
            return wp.vec3(0.0)
        return v * (2.0 * wp.atan2(s, w) / s)

    @wp.func
    def _ang_col(j: int, b: int, n_q: int, dof_type: wp.array[int], dof_axis: wp.array[wp.vec3],
                 affects: wp.array[int]) -> wp.vec3:
        if affects[b * n_q + j] == 0 or dof_type[j] == 0:
            return wp.vec3(0.0)
        return dof_axis[j]

    @wp.kernel
    def rb_begin_step_kernel(
        n_q: int,
        n_b: int,
        dof_free: wp.array[int],
        q: wp.array[float],
        q_n: wp.array[float],
        pose: wp.array[wp.transform],
        pose_n: wp.array[wp.transform],
    ):
        if wp.tid() != 0:
            return
        for b in range(n_b):
            pose_n[b] = pose[b]
        for j in range(n_q):
            if dof_free[j] != 0:
                q[j] = 0.0
            q_n[j] = q[j]

    @wp.kernel
    def rb_fk_kernel(
        n_b: int,
        parent: wp.array[int],
        kind: wp.array[int],
        dof0: wp.array[int],
        axis_p: wp.array[wp.vec3],
        anchor_p: wp.array[wp.vec3],
        rel: wp.array[wp.transform],
        q: wp.array[float],
        pose_n: wp.array[wp.transform],
        pose: wp.array[wp.transform],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
    ):
        """Forward kinematics of the forest (parents first) and world DOF axes / anchors."""
        if wp.tid() != 0:
            return
        for b in range(n_b):
            k = kind[b]
            j0 = dof0[b]
            p = parent[b]
            Tp = wp.transform_identity()
            if p >= 0:
                Tp = pose[p]
            if k == 3:
                Tn = pose_n[b]
                dp = wp.vec3(q[j0], q[j0 + 1], q[j0 + 2])
                R = _quat_exp(wp.vec3(q[j0 + 3], q[j0 + 4], q[j0 + 5])) * wp.transform_get_rotation(Tn)
                T = wp.transform(wp.transform_get_translation(Tn) + dp, wp.normalize(R))
                pos = wp.transform_get_translation(T)
                for c in range(3):
                    e = wp.vec3(wp.where(c == 0, 1.0, 0.0), wp.where(c == 1, 1.0, 0.0), wp.where(c == 2, 1.0, 0.0))
                    dof_axis[j0 + c] = e
                    dof_axis[j0 + 3 + c] = e
                    dof_anchor[j0 + c] = pos
                    dof_anchor[j0 + 3 + c] = pos
                pose[b] = T
            else:
                Jt = wp.transform_identity()
                if k == 1:
                    Jt = wp.transform(axis_p[b] * q[j0], wp.quat_identity())
                elif k == 2:
                    Rj = wp.quat_from_axis_angle(axis_p[b], q[j0])
                    an = anchor_p[b]
                    Jt = wp.transform(an - wp.quat_rotate(Rj, an), Rj)
                pose[b] = wp.transform_multiply(wp.transform_multiply(Tp, Jt), rel[b])
                if k == 1 or k == 2:
                    dof_axis[j0] = wp.quat_rotate(wp.transform_get_rotation(Tp), axis_p[b])
                    dof_anchor[j0] = wp.transform_point(Tp, anchor_p[b])

    @wp.kernel
    def rb_write_obstacles_kernel(
        obs_rb: wp.array[int],
        obs_local: wp.array[wp.transform],
        pose: wp.array[wp.transform],
        pose_n: wp.array[wp.transform],
        inv_h: float,
        obs_X: wp.array[wp.transform],
        obs_v: wp.array[wp.vec3],
        obs_w: wp.array[wp.vec3],
        obs_c: wp.array[wp.vec3],
    ):
        """Obstacles attached to rigid-block bodies follow the current iterate; twist = pose change / h."""
        o = wp.tid()
        b = obs_rb[o]
        if b < 0:
            return
        T = pose[b]
        Tn = pose_n[b]
        obs_X[o] = wp.transform_multiply(T, obs_local[o])
        obs_c[o] = wp.transform_get_translation(T)
        obs_v[o] = (wp.transform_get_translation(T) - wp.transform_get_translation(Tn)) * inv_h
        dR = wp.transform_get_rotation(T) * wp.quat_inverse(wp.transform_get_rotation(Tn))
        obs_w[o] = _quat_log(dR) * inv_h

    @wp.kernel
    def rb_assemble_kernel(
        n_q: int,
        n_b: int,
        body_index: wp.array[int],
        mass: wp.array[float],
        inertia: wp.array[wp.mat33],
        pose: wp.array[wp.transform],
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        body_f: wp.array[wp.spatial_vector],
        use_body_f: int,
        gravity: wp.vec3,
        q: wp.array[float],
        q_n: wp.array[float],
        qd_n: wp.array[float],
        qdd_n: wp.array[float],
        dof_k: wp.array[float],
        dof_c: wp.array[float],
        dof_rest: wp.array[float],
        c_m: float,
        p_v: float,
        p_a: float,
        c_v: float,
        q_v: float,
        q_a: float,
        alpha_f: float,
        s_f: float,
        M: wp.array[float],
        A: wp.array[float],
        g: wp.array[float],
        q_ext: wp.array[float],
    ):
        """Generalized mass, external (gravity + body_f) forces, inertia and joint terms (1 thread)."""
        if wp.tid() != 0:
            return
        for j in range(n_q):
            g[j] = 0.0
            q_ext[j] = 0.0
            for k in range(n_q):
                M[j * n_q + k] = 0.0
        for b in range(n_b):
            T = pose[b]
            pb = wp.transform_get_translation(T)
            Rm = wp.quat_to_matrix(wp.transform_get_rotation(T))
            Iw = Rm * inertia[b] * wp.transpose(Rm)
            m = mass[b]
            fb = m * gravity
            tb = wp.vec3(0.0)
            if use_body_f != 0:
                f6 = body_f[body_index[b]]
                fb = fb + wp.spatial_top(f6)
                tb = wp.spatial_bottom(f6)
            for j in range(n_q):
                if affects[b * n_q + j] != 0:
                    Jl = jcol(j, b, n_q, pb, dof_type, dof_axis, dof_anchor, affects)
                    Ja = _ang_col(j, b, n_q, dof_type, dof_axis, affects)
                    q_ext[j] = q_ext[j] + wp.dot(Jl, fb) + wp.dot(Ja, tb)
                    for k in range(n_q):
                        if affects[b * n_q + k] != 0:
                            Jlk = jcol(k, b, n_q, pb, dof_type, dof_axis, dof_anchor, affects)
                            Jak = _ang_col(k, b, n_q, dof_type, dof_axis, affects)
                            M[j * n_q + k] = M[j * n_q + k] + m * wp.dot(Jl, Jlk) + wp.dot(Ja, Iw * Jak)
        for j in range(n_q):
            acc = float(0.0)
            for k in range(n_q):
                q_hat = q_n[k] + p_v * qd_n[k] + p_a * qdd_n[k]
                acc += M[j * n_q + k] * (q[k] - q_hat)
                A[j * n_q + k] = c_m * M[j * n_q + k]
            qd = c_v * (q[j] - q_n[j]) + q_v * qd_n[j] + q_a * qdd_n[j]
            q_al = (1.0 - alpha_f) * q[j] + alpha_f * q_n[j]
            qd_al = (1.0 - alpha_f) * qd + alpha_f * qd_n[j]
            g[j] = c_m * acc - q_ext[j] + dof_k[j] * (q_al - dof_rest[j]) + dof_c[j] * qd_al
            A[j * n_q + j] = A[j * n_q + j] + s_f * (dof_k[j] + c_v * dof_c[j])

    @wp.kernel
    def rb_static_barrier_kernel(
        n_obs: int,
        n_q: int,
        pt_body: wp.array[int],
        pt_local: wp.array[wp.vec3],
        pt_radius: wp.array[float],
        pt_dhat: wp.array[float],
        pt_k: wp.array[float],
        pt_mu: wp.array[float],
        pt_epsv: wp.array[float],
        pose: wp.array[wp.transform],
        pose_n: wp.array[wp.transform],
        obs_kind: wp.array[int],
        obs_dims: wp.array[wp.vec3],
        obs_mu: wp.array[float],
        obs_rb: wp.array[int],
        obs_X: wp.array[wp.transform],
        obs_v: wp.array[wp.vec3],
        obs_w: wp.array[wp.vec3],
        obs_c: wp.array[wp.vec3],
        h: float,
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        A: wp.array[float],
        g: wp.array[float],
    ):
        """Rigid sample point (box corner / sphere / capsule end) vs non-block obstacle barrier + friction.

        Forces act at the contact point ``c = p - r n`` on the body surface (the sample point itself for box
        corners): the friction slip is the material displacement of ``c`` (incl. the body rotation), and its
        lever arm lets friction torque a rounded body into rolling."""
        t, o = wp.tid()
        if obs_rb[o] >= 0:
            return
        b = pt_body[t]
        p = wp.transform_point(pose[b], pt_local[t])
        res = obstacle_sdf(obs_kind[o], obs_X[o], obs_dims[o], p)
        n = wp.vec3(res[0], res[1], res[2])
        d = res[3] - pt_radius[t]
        c = p - pt_radius[t] * n
        d_hat = pt_dhat[t]
        if d >= d_hat:
            return
        kb = pt_k[t]
        s = (d_hat - d) / d_hat
        fn = kb * s * s
        hn = 2.0 * kb * s / d_hat
        nn = wp.outer(n, n)
        gc = -fn * n
        Hc = hn * nn
        mu = wp.sqrt(wp.max(pt_mu[t], 0.0) * wp.max(obs_mu[o], 0.0))
        if mu > 0.0:
            c_local = wp.transform_point(wp.transform_inverse(pose[b]), c)
            u_p = c - wp.transform_point(pose_n[b], c_local)
            u_rel = u_p - (obs_v[o] + wp.cross(obs_w[o], c - obs_c[o])) * h
            v_t = (u_rel - wp.dot(u_rel, n) * n) / h
            eps_v = pt_epsv[t]
            vn = wp.sqrt(wp.dot(v_t, v_t) + eps_v * eps_v)
            coeff = mu * fn / vn
            gc = gc + coeff * v_t
            Hc = Hc + (coeff / h) * (wp.identity(n=3, dtype=float) - nn)
        for j in range(n_q):
            Jj = jcol(j, b, n_q, c, dof_type, dof_axis, dof_anchor, affects)
            if wp.dot(Jj, Jj) > 0.0:
                wp.atomic_add(g, j, wp.dot(Jj, gc))
                HJ = Hc * Jj
                for k in range(n_q):
                    wp.atomic_add(A, j * n_q + k, wp.dot(jcol(k, b, n_q, c, dof_type, dof_axis, dof_anchor, affects), HJ))

    @wp.kernel
    def rb_static_step_limit_kernel(
        n_q: int,
        pt_body: wp.array[int],
        pt_local: wp.array[wp.vec3],
        pt_radius: wp.array[float],
        pt_rmin: wp.array[float],
        pose: wp.array[wp.transform],
        obs_kind: wp.array[int],
        obs_dims: wp.array[wp.vec3],
        obs_rb: wp.array[int],
        obs_X: wp.array[wp.transform],
        gamma_one: float,
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        dq: wp.array[float],
        rb_alpha: wp.array[float],
    ):
        t, o = wp.tid()
        if obs_rb[o] >= 0:
            return
        b = pt_body[t]
        p = wp.transform_point(pose[b], pt_local[t])
        res = obstacle_sdf(obs_kind[o], obs_X[o], obs_dims[o], p)
        n = wp.vec3(res[0], res[1], res[2])
        d = wp.max(res[3] - pt_radius[t], pt_rmin[t])
        approach = float(0.0)
        for j in range(n_q):
            approach -= wp.dot(n, jcol(j, b, n_q, p, dof_type, dof_axis, dof_anchor, affects)) * dq[j]
        if approach > 0.0:
            wp.atomic_min(rb_alpha, 0, gamma_one * d / approach)

    @wp.kernel
    def rb_predictor_kernel(n_q: int, q: wp.array[float], q_n: wp.array[float], qd_n: wp.array[float],
                            qdd_n: wp.array[float], p_v: float, p_a: float, dq: wp.array[float],
                            rb_alpha: wp.array[float]):
        """Initial rigid direction toward the inertial target ``q_hat = q_n + p_v qd_n + p_a qdd_n``."""
        if wp.tid() != 0:
            return
        for j in range(n_q):
            dq[j] = q_n[j] + p_v * qd_n[j] + p_a * qdd_n[j] - q[j]
        rb_alpha[0] = 1.0

    @wp.kernel
    def rb_schur_init_kernel(n_q: int, A: wp.array[float], g: wp.array[float], S: wp.array[float],
                             rhs: wp.array[float], rb_alpha: wp.array[float]):
        if wp.tid() != 0:
            return
        for j in range(n_q):
            rhs[j] = g[j]
            for k in range(n_q):
                S[j * n_q + k] = A[j * n_q + k]
        rb_alpha[0] = 1.0

    @wp.kernel
    def rb_schur_accumulate_kernel(
        n_q: int,
        n_verts: int,
        C: wp.array[wp.vec3],
        W: wp.array[wp.vec3],
        dx0: wp.array[wp.vec3],
        S: wp.array[float],
        rhs: wp.array[float],
    ):
        """``S += C^T W`` and ``rhs += C^T dx0`` (only vertices with coupling columns contribute)."""
        i = wp.tid()
        for j in range(n_q):
            cij = C[i * n_q + j]
            if wp.dot(cij, cij) > 0.0:
                wp.atomic_add(rhs, j, wp.dot(cij, dx0[i]))
                for k in range(n_q):
                    wp.atomic_add(S, j * n_q + k, wp.dot(cij, W[k * n_verts + i]))

    @wp.kernel
    def rb_cholesky_solve_kernel(n_q: int, eps: float, S: wp.array[float], L: wp.array[float],
                                 rhs: wp.array[float], y: wp.array[float], dq: wp.array[float]):
        """Dense Cholesky of the symmetrized Schur complement and ``dq = -S^-1 rhs`` (1 thread)."""
        if wp.tid() != 0:
            return
        dmax = float(0.0)
        for i in range(n_q):
            dmax = wp.max(dmax, wp.abs(S[i * n_q + i]))
        reg = eps * dmax
        for i in range(n_q):
            for j in range(i + 1):
                s = 0.5 * (S[i * n_q + j] + S[j * n_q + i])
                for m in range(j):
                    s -= L[i * n_q + m] * L[j * n_q + m]
                if i == j:
                    L[i * n_q + i] = wp.sqrt(wp.max(s, reg))
                else:
                    L[i * n_q + j] = s / L[j * n_q + j]
        for i in range(n_q):
            s = -rhs[i]
            for j in range(i):
                s -= L[i * n_q + j] * y[j]
            y[i] = s / L[i * n_q + i]
        for r in range(n_q):
            i = n_q - 1 - r
            s = y[i]
            for j in range(i + 1, n_q):
                s -= L[j * n_q + i] * dq[j]
            dq[i] = s / L[i * n_q + i]

    @wp.kernel
    def rb_dx_combine_kernel(n_q: int, n_verts: int, W: wp.array[wp.vec3], dq: wp.array[float],
                             dx0: wp.array[wp.vec3], dx: wp.array[wp.vec3]):
        i = wp.tid()
        acc = dx0[i]
        for j in range(n_q):
            acc = acc + W[j * n_verts + i] * dq[j]
        dx[i] = acc

    @wp.kernel
    def rb_scale_step_kernel(n_q: int, rb_alpha: wp.array[float], dq: wp.array[float]):
        """Fold the rigid step fraction into ``dq`` (the soft step is then recombined from the same ``dq``)."""
        if wp.tid() != 0:
            return
        a = wp.min(rb_alpha[0], 1.0)
        for j in range(n_q):
            dq[j] = a * dq[j]
        rb_alpha[0] = 1.0

    @wp.func
    def _block_approach(n: wp.vec3, b: int, n_q: int, p: wp.vec3, dof_type: wp.array[int], dof_axis: wp.array[wp.vec3],
                        dof_anchor: wp.array[wp.vec3], affects: wp.array[int], dq: wp.array[float]) -> float:
        """Motion along ``n`` of the block point coincident with ``p`` under the full block step ``dq``."""
        a = float(0.0)
        for j in range(n_q):
            a += wp.dot(n, jcol(j, b, n_q, p, dof_type, dof_axis, dof_anchor, affects)) * dq[j]
        return a

    @wp.kernel
    def rb_soft_pair_block_bound_kernel(
        x: wp.array[wp.vec3],
        dx: wp.array[wp.vec3],
        pinned: wp.array[int],
        boundary: wp.array[int],
        safety_r: wp.array[float],
        alpha_v: wp.array[float],
        v_offset: wp.array[float],
        v_rmin: wp.array[float],
        v_dhat: wp.array[float],
        n_obs: int,
        obs_kind: wp.array[int],
        obs_dims: wp.array[wp.vec3],
        obs_rb: wp.array[int],
        obs_X: wp.array[wp.transform],
        gamma_one: float,
        entry: float,
        n_q: int,
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        dq: wp.array[float],
        pair_bound: wp.array[float],
    ):
        """Common coupled step fraction for every (boundary vertex, rigid-block obstacle) pair.

        With ``u_i`` the vertex's pre-bounded step (already satisfying static obstacles, bubbles and inversion
        guard), scaling BOTH ``u`` and ``dq`` by one common scalar ``alpha <= bound`` changes the signed gap by
        ``-alpha * (a_b - n.u_i)``. For any closing pair (``a_b - n.u_i > 0``, all 4 sign combinations of ``a_b``
        and ``n.u_i``), ``alpha <= gamma_one * reach / (a_b - n.u_i)`` prevents penetration and bounds first entry
        from outside ``d_hat`` to the design compression ``s = entry`` while keeping ``(alpha dx, alpha dq)``
        aligned with the exact coupled Newton direction."""
        t = wp.tid()
        i = boundary[t]
        bound = float(1.0)
        if pinned[i] == 0:
            xi = x[i]
            u = alpha_v[i] * dx[i]
            nrm = wp.length(u)
            r = safety_r[i]
            if nrm > r:
                u = u * (r / nrm)
            for o in range(n_obs):
                b = obs_rb[o]
                if b >= 0:
                    res = obstacle_sdf(obs_kind[o], obs_X[o], obs_dims[o], xi)
                    n = wp.vec3(res[0], res[1], res[2])
                    a_b = _block_approach(n, b, n_q, xi, dof_type, dof_axis, dof_anchor, affects, dq)
                    rel_close = a_b - wp.dot(n, u)
                    if rel_close > 0.0:
                        d_raw = res[3] - v_offset[i]
                        reach = barrier_reach(d_raw, v_rmin[i], v_dhat[i], entry, gamma_one)
                        bound = wp.min(bound, gamma_one * reach / rel_close)
        pair_bound[t] = bound

    @wp.kernel
    def rb_pair_bound_reduce_kernel(pair_bound: wp.array[float], n: int, rb_alpha: wp.array[float]):
        """Exact one-block tile minimum into ``rb_alpha[0]`` (no atomics)."""
        _blk, lane = wp.tid()
        m = float(1.0)
        j = lane
        while j < n:
            m = wp.min(m, pair_bound[j])
            j += wp.block_dim()
        r = wp.tile_min(wp.tile(m))
        if lane == 0:
            rb_alpha[0] = wp.min(rb_alpha[0], r[0])

    @wp.kernel
    def rb_scale_vertex_alpha_kernel(pinned: wp.array[int], rb_alpha: wp.array[float], alpha_v: wp.array[float]):
        """Apply the common rigid-soft coupled fraction ``rb_alpha[0]`` to every unpinned vertex."""
        i = wp.tid()
        if pinned[i] == 0:
            alpha_v[i] = alpha_v[i] * wp.min(rb_alpha[0], 1.0)

    @wp.kernel
    def rb_update_kernel(n_q: int, active: wp.array[int], rb_alpha: wp.array[float], dq: wp.array[float],
                         q: wp.array[float]):
        if wp.tid() != 0 or active[0] == 0:
            return
        a = wp.min(rb_alpha[0], 1.0)
        for j in range(n_q):
            q[j] = q[j] + a * dq[j]

    @wp.kernel
    def rb_ls_save_kernel(n_q: int, q: wp.array[float], q0: wp.array[float]):
        """Snapshot pre-update generalized coordinates for coupled directional-derivative line search."""
        if wp.tid() != 0:
            return
        for j in range(n_q):
            q0[j] = q[j]

    @wp.kernel
    def rb_ls_diff_kernel(n_q: int, active: wp.array[int], q: wp.array[float], q0: wp.array[float],
                          dq_ls: wp.array[float]):
        """Effective post-limit rigid increment ``dq_ls = q - q0`` (zero when inactive)."""
        if wp.tid() != 0:
            return
        if active[0] == 0:
            for j in range(n_q):
                dq_ls[j] = 0.0
            return
        for j in range(n_q):
            dq_ls[j] = q[j] - q0[j]

    @wp.kernel
    def rb_ls_add_dot_kernel(n_q: int, g: wp.array[float], dq_ls: wp.array[float], out: wp.array[float]):
        """Accumulate the rigid directional derivative ``g_q . dq_ls`` into ``out[0]`` (no atomics)."""
        if wp.tid() != 0:
            return
        acc = float(0.0)
        for j in range(n_q):
            acc += g[j] * dq_ls[j]
        out[0] = out[0] + acc

    @wp.kernel
    def rb_ls_set_trial_kernel(n_q: int, ls_flag: wp.array[int], ls_state: wp.array[float], q0: wp.array[float],
                               dq_ls: wp.array[float], q: wp.array[float]):
        """Set rigid trial coordinates ``q = q0 + t dq_ls`` when ``ls_flag[0] != 0``."""
        if wp.tid() != 0 or ls_flag[0] == 0:
            return
        t = ls_state[5]
        for j in range(n_q):
            q[j] = q0[j] + t * dq_ls[j]

    @wp.kernel
    def rb_norm_kernel(n_q: int, M: wp.array[float], g: wp.array[float], q_ext: wp.array[float],
                       nl_norm: wp.array[float]):
        """Adds ``sum g_j^2 / M_jj`` to ``nl_norm[0]`` and ``sum Q_ext,j^2 / M_jj`` to ``nl_norm[1]``."""
        if wp.tid() != 0:
            return
        r2 = float(0.0)
        f2 = float(0.0)
        for j in range(n_q):
            mjj = M[j * n_q + j]
            if mjj > 0.0:
                r2 += g[j] * g[j] / mjj
                f2 += q_ext[j] * q_ext[j] / mjj
        nl_norm[0] = nl_norm[0] + r2
        nl_norm[1] = nl_norm[1] + f2

    @wp.kernel
    def rb_end_step_kernel(
        n_q: int,
        n_b: int,
        body_index: wp.array[int],
        pose: wp.array[wp.transform],
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        q: wp.array[float],
        q_n: wp.array[float],
        qd_n: wp.array[float],
        qdd_n: wp.array[float],
        c_v: float,
        q_v: float,
        q_a: float,
        c_a: float,
        r_v: float,
        r_a: float,
    ):
        """Joint velocity / acceleration update at the end of the step (internal buffers only)."""
        if wp.tid() != 0:
            return
        for j in range(n_q):
            dqn = q[j] - q_n[j]
            qd = c_v * dqn + q_v * qd_n[j] + q_a * qdd_n[j]
            qdd = c_a * dqn + r_v * qd_n[j] + r_a * qdd_n[j]
            qd_n[j] = qd
            qdd_n[j] = qdd

    @wp.kernel
    def rb_write_back_kernel(
        n_q: int,
        n_b: int,
        body_index: wp.array[int],
        pose: wp.array[wp.transform],
        dof_type: wp.array[int],
        dof_axis: wp.array[wp.vec3],
        dof_anchor: wp.array[wp.vec3],
        affects: wp.array[int],
        qd_n: wp.array[float],
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
    ):
        """Write the block bodies (pose, origin velocity, angular velocity) into a state."""
        if wp.tid() != 0:
            return
        for b in range(n_b):
            T = pose[b]
            pb = wp.transform_get_translation(T)
            v = wp.vec3(0.0)
            w = wp.vec3(0.0)
            for j in range(n_q):
                v = v + jcol(j, b, n_q, pb, dof_type, dof_axis, dof_anchor, affects) * qd_n[j]
                w = w + _ang_col(j, b, n_q, dof_type, dof_axis, affects) * qd_n[j]
            bi = body_index[b]
            if bi >= 0 and bi < body_q.shape[0]:
                body_q[bi] = T
                body_qd[bi] = wp.spatial_vector(v, w)

    _RB_KERNELS = {
        "begin_step": rb_begin_step_kernel,
        "fk": rb_fk_kernel,
        "write_obstacles": rb_write_obstacles_kernel,
        "assemble": rb_assemble_kernel,
        "static_barrier": rb_static_barrier_kernel,
        "static_step_limit": rb_static_step_limit_kernel,
        "soft_pair_block_bound": rb_soft_pair_block_bound_kernel,
        "pair_bound_reduce": rb_pair_bound_reduce_kernel,
        "scale_vertex_alpha": rb_scale_vertex_alpha_kernel,
        "predictor": rb_predictor_kernel,
        "schur_init": rb_schur_init_kernel,
        "schur_accumulate": rb_schur_accumulate_kernel,
        "cholesky_solve": rb_cholesky_solve_kernel,
        "dx_combine": rb_dx_combine_kernel,
        "update": rb_update_kernel,
        "ls_save": rb_ls_save_kernel,
        "ls_diff": rb_ls_diff_kernel,
        "ls_add_dot": rb_ls_add_dot_kernel,
        "ls_set_trial": rb_ls_set_trial_kernel,
        "scale_step": rb_scale_step_kernel,
        "norm": rb_norm_kernel,
        "end_step": rb_end_step_kernel,
        "write_back": rb_write_back_kernel,
    }
    return _RB_KERNELS


class RigidBlockGPU:
    """Device state and launches of a rigid block (see module docstring)."""

    def __init__(self, spec: RigidBlockSpec, *, num_verts: int, device: Any) -> None:
        self.spec = spec
        self.n_q = int(spec.n_q)
        self.n_b = int(spec.n_b)
        self.num_verts = int(num_verts)
        self.device = device
        self.bound = False
        self.kernels = None
        # Static-contact sample points (filled by set_point_contact)
        pts_body: List[int] = []
        pts_local: List[Tuple[float, float, float]] = []
        pts_radius: List[float] = []
        pts_mu: List[float] = []
        for i, b in enumerate(spec.bodies):
            pts, r = _sample_points(b)
            for p in pts:
                pts_body.append(i)
                pts_local.append(p)
                pts_radius.append(r)
                pts_mu.append(float(b.mu))
        self.pts_body_np = np.asarray(pts_body, dtype=np.int32)
        self.pts_local_np = np.asarray(pts_local, dtype=np.float32).reshape(-1, 3)
        self.pts_radius_np = np.asarray(pts_radius, dtype=np.float32)
        self.pts_mu_np = np.asarray(pts_mu, dtype=np.float32)
        self.n_pts = int(len(pts_body))
        self.pts_dhat_np = np.zeros(self.n_pts, dtype=np.float32)
        self.pts_k_np = np.zeros(self.n_pts, dtype=np.float32)
        self.pts_rmin_np = np.zeros(self.n_pts, dtype=np.float32)
        self.pts_epsv_np = np.zeros(self.n_pts, dtype=np.float32)

    def set_point_contact(self, d_hat: Sequence[float], k: Sequence[float], r_min: Sequence[float],
                          eps_v: Sequence[float]) -> None:
        """Per-body rigid-static barrier parameters (broadcast to the body's sample points)."""
        for t in range(self.n_pts):
            b = int(self.pts_body_np[t])
            self.pts_dhat_np[t] = float(d_hat[b])
            self.pts_k_np[t] = float(k[b])
            self.pts_rmin_np[t] = float(r_min[b])
            self.pts_epsv_np[t] = float(eps_v[b])

    def bind_initial_state(self, body_q_np: np.ndarray, body_qd_np: Optional[np.ndarray] = None) -> None:
        """Host-side, once: joint frames from the initial poses, initial joint velocities, device upload."""
        import warp as wp

        spec = self.spec
        bq = np.asarray(body_q_np, dtype=np.float64).reshape(-1, 7)
        bqd = (np.zeros((len(bq), 6)) if body_qd_np is None else np.asarray(body_qd_np, dtype=np.float64).reshape(-1, 6))
        poses0 = []
        for b in spec.bodies:
            t = bq[b.body_index]
            poses0.append((_quat_xyzw_to_matrix(t[3:7]), t[0:3].copy()))
        frames = _rest_frames(spec, poses0)
        rel = np.zeros((self.n_b, 7), dtype=np.float32)
        axis_p = np.zeros((self.n_b, 3), dtype=np.float32)
        anchor_p = np.zeros((self.n_b, 3), dtype=np.float32)
        for i, (ax, an, R_rel, p_rel) in enumerate(frames):
            axis_p[i] = ax
            anchor_p[i] = an
            rel[i, 0:3] = p_rel
            rel[i, 3:7] = _matrix_to_quat_xyzw(R_rel)
        _poses, axes, anchors = forward_kinematics_cpu(spec, poses0, np.zeros(self.n_q))
        # Initial joint rates: least squares of the stacked body twists (origin velocity, angular velocity)
        rows, rhs = [], []
        for i, b in enumerate(spec.bodies):
            Jl = point_jacobian_cpu(spec, axes, anchors, i, poses0[i][1])
            Ja = np.zeros((3, self.n_q))
            for j in range(self.n_q):
                if spec.affects[i, j] and spec.dof_type[j] == 1:
                    Ja[:, j] = axes[j]
            rows += [Jl, Ja]
            rhs += [bqd[b.body_index, 0:3], bqd[b.body_index, 3:6]]
        qd0 = np.zeros(self.n_q)
        if self.n_q > 0:
            qd0 = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        dev = self.device
        f32 = np.float32
        self.parent_wp = wp.array(np.array([b.parent for b in spec.bodies], dtype=np.int32), dtype=wp.int32, device=dev)
        self.kind_wp = wp.array(spec.kinds.astype(np.int32), dtype=wp.int32, device=dev)
        self.dof0_wp = wp.array(spec.dof_start.astype(np.int32), dtype=wp.int32, device=dev)
        self.body_index_wp = wp.array(np.array([b.body_index for b in spec.bodies], dtype=np.int32), dtype=wp.int32, device=dev)
        self.axis_p_wp = wp.array(axis_p, dtype=wp.vec3, device=dev)
        self.anchor_p_wp = wp.array(anchor_p, dtype=wp.vec3, device=dev)
        self.rel_wp = wp.array(rel, dtype=wp.transform, device=dev)
        self.mass_wp = wp.array(np.array([b.mass for b in spec.bodies], dtype=f32), dtype=float, device=dev)
        inertia = np.stack([np.zeros((3, 3)) if b.inertia is None else np.asarray(b.inertia, dtype=np.float64)
                            for b in spec.bodies]).astype(f32)
        self.inertia_wp = wp.array(inertia, dtype=wp.mat33, device=dev)
        pose0 = np.zeros((self.n_b, 7), dtype=f32)
        for i, b in enumerate(spec.bodies):
            pose0[i] = bq[b.body_index].astype(f32)
        self.pose_wp = wp.array(pose0, dtype=wp.transform, device=dev)
        self.pose_n_wp = wp.array(pose0, dtype=wp.transform, device=dev)
        nq = max(1, self.n_q)
        self.dof_type_wp = wp.array(np.resize(spec.dof_type, nq).astype(np.int32), dtype=wp.int32, device=dev)
        self.dof_free_wp = wp.array(np.resize(spec.dof_free, nq).astype(np.int32), dtype=wp.int32, device=dev)
        self.affects_wp = wp.array(spec.affects.reshape(-1).astype(np.int32) if spec.affects.size else np.zeros(1, np.int32),
                                   dtype=wp.int32, device=dev)
        self.dof_k_wp = wp.array(np.resize(spec.dof_k, nq).astype(f32), dtype=float, device=dev)
        self.dof_c_wp = wp.array(np.resize(spec.dof_c, nq).astype(f32), dtype=float, device=dev)
        self.dof_rest_wp = wp.array(np.resize(spec.dof_rest, nq).astype(f32), dtype=float, device=dev)
        self.dof_axis_wp = wp.array(np.resize(axes.astype(f32), (nq, 3)), dtype=wp.vec3, device=dev)
        self.dof_anchor_wp = wp.array(np.resize(anchors.astype(f32), (nq, 3)), dtype=wp.vec3, device=dev)
        self.q_wp = wp.zeros(nq, dtype=float, device=dev)
        self.q_n_wp = wp.zeros(nq, dtype=float, device=dev)
        self.qd_n_wp = wp.array(np.resize(qd0.astype(f32), nq), dtype=float, device=dev)
        self.qdd_n_wp = wp.zeros(nq, dtype=float, device=dev)
        self.dq_wp = wp.zeros(nq, dtype=float, device=dev)
        self.q_ls0_wp = wp.zeros(nq, dtype=float, device=dev)
        self.dq_ls_wp = wp.zeros(nq, dtype=float, device=dev)
        self.M_wp = wp.zeros(nq * nq, dtype=float, device=dev)
        self.A_wp = wp.zeros(nq * nq, dtype=float, device=dev)
        self.S_wp = wp.zeros(nq * nq, dtype=float, device=dev)
        self.L_wp = wp.zeros(nq * nq, dtype=float, device=dev)
        self.g_wp = wp.zeros(nq, dtype=float, device=dev)
        self.q_ext_wp = wp.zeros(nq, dtype=float, device=dev)
        self.rhs_wp = wp.zeros(nq, dtype=float, device=dev)
        self.y_wp = wp.zeros(nq, dtype=float, device=dev)
        self.alpha_wp = wp.ones(1, dtype=float, device=dev)
        self.pair_bound_wp = wp.ones(max(1, self.num_verts), dtype=float, device=dev)
        self.C_wp = wp.zeros(self.num_verts * nq, dtype=wp.vec3, device=dev)
        self.W_wp = wp.zeros(self.num_verts * nq, dtype=wp.vec3, device=dev)
        self.Jc_wp = wp.zeros(self.num_verts * nq, dtype=wp.vec3, device=dev)
        npts = max(1, self.n_pts)
        self.pts_body_wp = wp.array(np.resize(self.pts_body_np, npts), dtype=wp.int32, device=dev)
        self.pts_local_wp = wp.array(np.resize(self.pts_local_np, (npts, 3)), dtype=wp.vec3, device=dev)
        self.pts_radius_wp = wp.array(np.resize(self.pts_radius_np, npts), dtype=float, device=dev)
        self.pts_mu_wp = wp.array(np.resize(self.pts_mu_np, npts), dtype=float, device=dev)
        self.pts_dhat_wp = wp.array(np.resize(self.pts_dhat_np, npts), dtype=float, device=dev)
        self.pts_k_wp = wp.array(np.resize(self.pts_k_np, npts), dtype=float, device=dev)
        self.pts_rmin_wp = wp.array(np.resize(self.pts_rmin_np, npts), dtype=float, device=dev)
        self.pts_epsv_wp = wp.array(np.resize(self.pts_epsv_np, npts), dtype=float, device=dev)
        self.kernels = _get_rb_kernels()
        self.bound = True

    # -- per-step launches (all device-only) --------------------------------------------------------------

    def jacobian_args(self) -> list:
        return [self.n_q, self.dof_type_wp, self.dof_axis_wp, self.dof_anchor_wp, self.affects_wp]

    def begin_step(self) -> None:
        import warp as wp

        wp.launch(self.kernels["begin_step"], dim=1, device=self.device,
                  inputs=[self.n_q, self.n_b, self.dof_free_wp, self.q_wp, self.q_n_wp, self.pose_wp, self.pose_n_wp])

    def fk(self, obstacles: Any, inv_h: float) -> None:
        import warp as wp

        wp.launch(self.kernels["fk"], dim=1, device=self.device,
                  inputs=[self.n_b, self.parent_wp, self.kind_wp, self.dof0_wp, self.axis_p_wp, self.anchor_p_wp,
                          self.rel_wp, self.q_wp, self.pose_n_wp, self.pose_wp, self.dof_axis_wp, self.dof_anchor_wp])
        if obstacles is not None and obstacles.count > 0:
            wp.launch(self.kernels["write_obstacles"], dim=obstacles.count, device=self.device,
                      inputs=[obstacles.rb, obstacles.local, self.pose_wp, self.pose_n_wp, float(inv_h),
                              obstacles.X, obstacles.v, obstacles.w, obstacles.c])

    def assemble(self, body_f: Any, gravity: Tuple[float, float, float], co: dict) -> None:
        """Rigid gradient / Hessian before the contact kernels add their (atomic) contributions."""
        import warp as wp

        self.C_wp.zero_()
        self.Jc_wp.zero_()
        use_f = 1 if body_f is not None else 0
        wp.launch(self.kernels["assemble"], dim=1, device=self.device,
                  inputs=[self.n_q, self.n_b, self.body_index_wp, self.mass_wp, self.inertia_wp, self.pose_wp,
                          self.dof_type_wp, self.dof_axis_wp, self.dof_anchor_wp, self.affects_wp,
                          body_f if body_f is not None else self._dummy_f(), use_f, wp.vec3(*gravity),
                          self.q_wp, self.q_n_wp, self.qd_n_wp, self.qdd_n_wp, self.dof_k_wp, self.dof_c_wp,
                          self.dof_rest_wp, float(co["c_m"]), float(co["p_v"]), float(co["p_a"]), float(co["c_v"]),
                          float(co["q_v"]), float(co["q_a"]), float(co["alpha_f"]), float(co["s_f"]),
                          self.M_wp, self.A_wp, self.g_wp, self.q_ext_wp])

    def _dummy_f(self) -> Any:
        import warp as wp

        if getattr(self, "_dummy_f_wp", None) is None:
            self._dummy_f_wp = wp.zeros(1, dtype=wp.spatial_vector, device=self.device)
        return self._dummy_f_wp

    def static_contacts(self, obstacles: Any, h: float) -> None:
        import warp as wp

        if self.n_pts == 0 or obstacles is None or obstacles.count == 0:
            return
        wp.launch(self.kernels["static_barrier"], dim=(self.n_pts, obstacles.count), device=self.device,
                  inputs=[obstacles.count, self.n_q, self.pts_body_wp, self.pts_local_wp, self.pts_radius_wp,
                          self.pts_dhat_wp, self.pts_k_wp, self.pts_mu_wp, self.pts_epsv_wp, self.pose_wp,
                          self.pose_n_wp, obstacles.kind, obstacles.dims, obstacles.mu, obstacles.rb, obstacles.X,
                          obstacles.v, obstacles.w, obstacles.c, float(h), self.dof_type_wp, self.dof_axis_wp,
                          self.dof_anchor_wp, self.affects_wp, self.A_wp, self.g_wp])

    def norm(self, nl_norm: Any) -> None:
        import warp as wp

        wp.launch(self.kernels["norm"], dim=1, device=self.device,
                  inputs=[self.n_q, self.M_wp, self.g_wp, self.q_ext_wp, nl_norm])

    def predictor(self, co: dict) -> None:
        import warp as wp

        wp.launch(self.kernels["predictor"], dim=1, device=self.device,
                  inputs=[self.n_q, self.q_wp, self.q_n_wp, self.qd_n_wp, self.qdd_n_wp, float(co["p_v"]), float(co["p_a"]),
                          self.dq_wp, self.alpha_wp])

    def schur_solve(self, dx0: Any, dx: Any, eps: float) -> None:
        import warp as wp

        wp.launch(self.kernels["schur_init"], dim=1, device=self.device,
                  inputs=[self.n_q, self.A_wp, self.g_wp, self.S_wp, self.rhs_wp, self.alpha_wp])
        wp.launch(self.kernels["schur_accumulate"], dim=self.num_verts, device=self.device,
                  inputs=[self.n_q, self.num_verts, self.C_wp, self.W_wp, dx0, self.S_wp, self.rhs_wp])
        wp.launch(self.kernels["cholesky_solve"], dim=1, device=self.device,
                  inputs=[self.n_q, float(eps), self.S_wp, self.L_wp, self.rhs_wp, self.y_wp, self.dq_wp])
        wp.launch(self.kernels["dx_combine"], dim=self.num_verts, device=self.device,
                  inputs=[self.n_q, self.num_verts, self.W_wp, self.dq_wp, dx0, dx])

    def static_step_limit(self, obstacles: Any, gamma_one: float) -> None:
        import warp as wp

        if self.n_pts == 0 or obstacles is None or obstacles.count == 0:
            return
        wp.launch(self.kernels["static_step_limit"], dim=(self.n_pts, obstacles.count), device=self.device,
                  inputs=[self.n_q, self.pts_body_wp, self.pts_local_wp, self.pts_radius_wp, self.pts_rmin_wp,
                          self.pose_wp, obstacles.kind, obstacles.dims, obstacles.rb, obstacles.X, float(gamma_one),
                          self.dof_type_wp, self.dof_axis_wp, self.dof_anchor_wp, self.affects_wp, self.dq_wp,
                          self.alpha_wp])

    def soft_pair_coupled_fraction(self, x: Any, dx: Any, pinned: Any, boundary: Any, n_boundary: int, safety_r: Any,
                                   alpha_v: Any, v_offset: Any, v_rmin: Any, v_dhat: Any, obstacles: Any,
                                   gamma_one: float, entry: float) -> None:
        """Compute one common coupled fraction ``rb_alpha`` for all closing (vertex, rigid-block) pairs and apply
        it uniformly to both ``rb_alpha`` and ``alpha_v``."""
        import warp as wp

        if obstacles is None or obstacles.count == 0 or n_boundary == 0:
            return
        wp.launch(self.kernels["soft_pair_block_bound"], dim=n_boundary, device=self.device,
                  inputs=[x, dx, pinned, boundary, safety_r, alpha_v, v_offset, v_rmin, v_dhat, obstacles.count,
                          obstacles.kind, obstacles.dims, obstacles.rb, obstacles.X, float(gamma_one), float(entry),
                          *self.jacobian_args(), self.dq_wp, self.pair_bound_wp])
        wp.launch_tiled(self.kernels["pair_bound_reduce"], dim=[1], block_dim=PAIR_REDUCE_BLOCK_DIM, device=self.device,
                        inputs=[self.pair_bound_wp, int(n_boundary), self.alpha_wp])
        wp.launch(self.kernels["scale_vertex_alpha"], dim=self.num_verts, device=self.device,
                  inputs=[pinned, self.alpha_wp, alpha_v])

    def update(self, active: Any) -> None:
        import warp as wp

        wp.launch(self.kernels["update"], dim=1, device=self.device,
                  inputs=[self.n_q, active, self.alpha_wp, self.dq_wp, self.q_wp])

    def ls_save(self) -> None:
        import warp as wp

        wp.launch(self.kernels["ls_save"], dim=1, device=self.device, inputs=[self.n_q, self.q_wp, self.q_ls0_wp])

    def ls_diff(self, active: Any) -> None:
        import warp as wp

        wp.launch(self.kernels["ls_diff"], dim=1, device=self.device,
                  inputs=[self.n_q, active, self.q_wp, self.q_ls0_wp, self.dq_ls_wp])

    def ls_add_dot(self, out: Any) -> None:
        import warp as wp

        wp.launch(self.kernels["ls_add_dot"], dim=1, device=self.device,
                  inputs=[self.n_q, self.g_wp, self.dq_ls_wp, out])

    def ls_set_trial(self, ls_flag: Any, ls_state: Any) -> None:
        import warp as wp

        wp.launch(self.kernels["ls_set_trial"], dim=1, device=self.device,
                  inputs=[self.n_q, ls_flag, ls_state, self.q_ls0_wp, self.dq_ls_wp, self.q_wp])

    def end_step(self, co: dict) -> None:
        import warp as wp

        wp.launch(self.kernels["end_step"], dim=1, device=self.device,
                  inputs=[self.n_q, self.n_b, self.body_index_wp, self.pose_wp, self.dof_type_wp, self.dof_axis_wp,
                          self.dof_anchor_wp, self.affects_wp, self.q_wp, self.q_n_wp, self.qd_n_wp, self.qdd_n_wp,
                          float(co["c_v"]), float(co["q_v"]), float(co["q_a"]), float(co["c_a"]), float(co["r_v"]),
                          float(co["r_a"])])

    def write_back(self, body_q: Any, body_qd: Any) -> None:
        import warp as wp

        wp.launch(self.kernels["write_back"], dim=1, device=self.device,
                  inputs=[self.n_q, self.n_b, self.body_index_wp, self.pose_wp, self.dof_type_wp, self.dof_axis_wp,
                          self.dof_anchor_wp, self.affects_wp, self.qd_n_wp, body_q, body_qd])

    def column_views(self) -> list:
        """Stable per-DOF views of the Schur columns ``W_j`` (length ``num_verts`` each)."""
        if getattr(self, "_w_views", None) is None:
            n = self.num_verts
            self._w_views = [self.W_wp[j * n: (j + 1) * n] for j in range(self.n_q)]
        return self._w_views

    def jacobian_views(self) -> list:
        """Stable per-DOF views of the contact-vertex Jacobian columns ``J_j`` (zero off the block contacts)."""
        if getattr(self, "_jc_views", None) is None:
            n = self.num_verts
            self._jc_views = [self.Jc_wp[j * n: (j + 1) * n] for j in range(self.n_q)]
        return self._jc_views

    def scale_step_and_combine(self, dx0: Any, dx: Any) -> None:
        """Apply the rigid step fraction to ``dq`` and rebuild the coupled soft step ``dx = dx0 + W dq`` with it,
        so the vertices carried by the block move with the block's actual (limited) step."""
        import warp as wp

        wp.launch(self.kernels["scale_step"], dim=1, device=self.device, inputs=[self.n_q, self.alpha_wp, self.dq_wp])
        wp.launch(self.kernels["dx_combine"], dim=self.num_verts, device=self.device,
                  inputs=[self.n_q, self.num_verts, self.W_wp, self.dq_wp, dx0, dx])


def _quat_xyzw_to_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def _matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return q / np.linalg.norm(q)
