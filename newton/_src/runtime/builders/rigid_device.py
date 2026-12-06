# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device services of the rigid assembler: world / island pruning and dynamic-CFL sampling.

Warp is imported lazily (kernels are built on first use). Everything is graph-capturable and free of host reads
except the frame-boundary readback (:meth:`RigidRuntime.publish_frame` / :meth:`RigidRuntime.read_frame`), which
the engine calls once per frame outside pure-timing runs: it publishes the frame that just ended and reads the
PREVIOUS frame through ``wp.synchronize_event`` on that frame's recorded event (one-frame lag; the device never
drains and no substep synchronises).

Pruning (deterministic; every world-level decision is a min/max reduction, so results are independent of thread
order):

- per substep: bodies track their largest surface speed ``|v| + |w| r_b``;
- per frame (device frame counter, gated kernels): a body is quiet after ``N_q`` frames below ``v_q``; islands are
  labelled from the contacts of the frame's last substep start state (the substep's first collision pass) (double-buffered hook-and-shortcut, ``rigid_conditioning.label_islands_reference``)
  or are whole worlds; an island freezes when all of its bodies are quiet and none is articulated or kinematic
  (world mode freezes whole worlds); the collision pipeline drops pairs of frozen or static shapes;
- after every solver call: a frozen body whose velocity left free flight (``|v_out - v_in - dt (g + f / m)| > v_q``)
  wakes its island; the others are held (pose copied in -> out, velocity zeroed).

World-sliced sub-cycling (dynamic CFL, batched worlds) reuses the hold: a call advancing only the slow (or only
the fast) worlds copies the other worlds' state through unchanged. The per-world class the holds read is the one
of the frame the host decided the sub-cycling level from (published with it and installed on the device stream
when the host reads it), so whether a world is sub-cycled depends on its own speed only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = ["SLICE_HOLD_FAST", "SLICE_HOLD_SLOW", "SLICE_NONE", "RigidRuntime", "body_world_layout"]

# Solver-call slicing modes of world-sliced sub-cycling
SLICE_NONE = 0
SLICE_HOLD_FAST = 1
SLICE_HOLD_SLOW = 2

_KERNELS: Dict[str, Any] = {}


def _kernels() -> Dict[str, Any]:
    if _KERNELS:
        return _KERNELS
    import warp as wp  # noqa: PLC0415

    # Kernel annotations are strings (postponed evaluation); Warp resolves them in this module's globals, so the
    # lazily imported module must be visible there before any kernel is declared.
    globals()["wp"] = wp

    @wp.kernel
    def frame_tick(counter: wp.array(dtype=wp.int32), frame_substeps: int, frame_flag: wp.array(dtype=wp.int32)):
        c = counter[0] + 1
        counter[0] = c
        if c % frame_substeps == 0:
            frame_flag[0] = 1
        else:
            frame_flag[0] = 0

    @wp.kernel
    def track_speed(
        body_qd: wp.array(dtype=wp.spatial_vector),
        body_radius: wp.array(dtype=float),
        max_speed: wp.array(dtype=float),
    ):
        b = wp.tid()
        qd = body_qd[b]
        s = wp.length(wp.spatial_top(qd)) + wp.length(wp.spatial_bottom(qd)) * body_radius[b]
        max_speed[b] = wp.max(max_speed[b], s)

    @wp.kernel
    def update_quiet(
        frame_flag: wp.array(dtype=wp.int32),
        v_quiet: float,
        max_speed: wp.array(dtype=float),
        quiet: wp.array(dtype=wp.int32),
    ):
        b = wp.tid()
        if frame_flag[0] == 0:
            return
        if max_speed[b] < v_quiet:
            quiet[b] = quiet[b] + 1
        else:
            quiet[b] = 0
        max_speed[b] = 0.0

    @wp.kernel
    def labels_init(
        frame_flag: wp.array(dtype=wp.int32), label_base: wp.array(dtype=wp.int32), labels: wp.array(dtype=wp.int32)
    ):
        b = wp.tid()
        if frame_flag[0] == 0:
            return
        labels[b] = label_base[b]

    @wp.kernel
    def labels_shortcut(
        frame_flag: wp.array(dtype=wp.int32),
        f: wp.array(dtype=wp.int32),
        gf: wp.array(dtype=wp.int32),
        nxt: wp.array(dtype=wp.int32),
    ):
        b = wp.tid()
        if frame_flag[0] == 0:
            return
        g = f[f[b]]
        gf[b] = g
        nxt[b] = wp.min(f[b], g)

    @wp.kernel
    def labels_hook(
        frame_flag: wp.array(dtype=wp.int32),
        contact_count: wp.array(dtype=wp.int32),
        shape0: wp.array(dtype=wp.int32),
        shape1: wp.array(dtype=wp.int32),
        shape_body: wp.array(dtype=wp.int32),
        hookable: wp.array(dtype=wp.int32),
        f: wp.array(dtype=wp.int32),
        gf: wp.array(dtype=wp.int32),
        nxt: wp.array(dtype=wp.int32),
    ):
        c = wp.tid()
        if frame_flag[0] == 0:
            return
        if c >= wp.min(contact_count[0], shape0.shape[0]):
            return
        s0 = shape0[c]
        s1 = shape1[c]
        if s0 < 0 or s1 < 0:
            return
        u = shape_body[s0]
        v = shape_body[s1]
        if u < 0 or v < 0 or u == v:
            return
        if hookable[u] == 0 or hookable[v] == 0:
            return
        wp.atomic_min(nxt, f[u], gf[v])
        wp.atomic_min(nxt, u, gf[v])
        wp.atomic_min(nxt, f[v], gf[u])
        wp.atomic_min(nxt, v, gf[u])

    @wp.kernel
    def island_reset(
        frame_flag: wp.array(dtype=wp.int32),
        int_max: int,
        island_min_quiet: wp.array(dtype=wp.int32),
        island_blocked: wp.array(dtype=wp.int32),
    ):
        b = wp.tid()
        if frame_flag[0] == 0:
            return
        island_min_quiet[b] = int_max
        island_blocked[b] = 0

    @wp.kernel
    def island_reduce(
        frame_flag: wp.array(dtype=wp.int32),
        labels: wp.array(dtype=wp.int32),
        quiet: wp.array(dtype=wp.int32),
        blocked: wp.array(dtype=wp.int32),
        island_min_quiet: wp.array(dtype=wp.int32),
        island_blocked: wp.array(dtype=wp.int32),
    ):
        b = wp.tid()
        if frame_flag[0] == 0:
            return
        lab = labels[b]
        wp.atomic_min(island_min_quiet, lab, quiet[b])
        if blocked[b] != 0:
            wp.atomic_max(island_blocked, lab, 1)

    @wp.kernel
    def island_freeze(
        frame_flag: wp.array(dtype=wp.int32),
        labels: wp.array(dtype=wp.int32),
        island_min_quiet: wp.array(dtype=wp.int32),
        island_blocked: wp.array(dtype=wp.int32),
        quiet_frames: int,
        body_frozen: wp.array(dtype=wp.int32),
        body_island: wp.array(dtype=wp.int32),
    ):
        b = wp.tid()
        if frame_flag[0] == 0:
            return
        lab = labels[b]
        body_island[b] = lab
        if island_min_quiet[lab] >= quiet_frames and island_blocked[lab] == 0:
            body_frozen[b] = 1
        else:
            body_frozen[b] = 0

    @wp.kernel
    def wake_detect(
        slice_mode: int,
        body_world: wp.array(dtype=wp.int32),
        world_fast: wp.array(dtype=wp.int32),
        body_frozen: wp.array(dtype=wp.int32),
        body_island: wp.array(dtype=wp.int32),
        body_qd_in: wp.array(dtype=wp.spatial_vector),
        body_qd_out: wp.array(dtype=wp.spatial_vector),
        body_f_in: wp.array(dtype=wp.spatial_vector),
        body_inv_mass: wp.array(dtype=float),
        body_radius: wp.array(dtype=float),
        gravity: wp.vec3,
        dt: float,
        v_quiet: float,
        wake_flag: wp.array(dtype=wp.int32),
    ):
        b = wp.tid()
        if body_frozen[b] == 0:
            return
        w = body_world[b]
        if slice_mode != 0 and w >= 0:
            fast = world_fast[w]
            if (slice_mode == 1 and fast != 0) or (slice_mode == 2 and fast == 0):
                return
        qd_in = body_qd_in[b]
        qd_out = body_qd_out[b]
        v_pred = wp.spatial_top(qd_in) + dt * (gravity + wp.spatial_top(body_f_in[b]) * body_inv_mass[b])
        dev = wp.length(wp.spatial_top(qd_out) - v_pred)
        dev = dev + wp.length(wp.spatial_bottom(qd_out) - wp.spatial_bottom(qd_in)) * body_radius[b]
        if dev > v_quiet:
            wp.atomic_max(wake_flag, body_island[b], 1)

    @wp.kernel
    def hold_coords(
        slice_mode: int,
        zero_when_frozen: int,
        coord_owner: wp.array(dtype=wp.int32),
        body_world: wp.array(dtype=wp.int32),
        world_fast: wp.array(dtype=wp.int32),
        body_frozen: wp.array(dtype=wp.int32),
        body_island: wp.array(dtype=wp.int32),
        wake_flag: wp.array(dtype=wp.int32),
        coord_in: wp.array(dtype=float),
        coord_out: wp.array(dtype=float),
    ):
        i = wp.tid()
        b = coord_owner[i]
        if b < 0:
            return
        kind = int(0)
        w = body_world[b]
        if slice_mode != 0 and w >= 0:
            fast = world_fast[w]
            if (slice_mode == 1 and fast != 0) or (slice_mode == 2 and fast == 0):
                kind = 1
        if kind == 0 and body_frozen[b] != 0:
            if wake_flag[body_island[b]] == 0:
                kind = 2
        if kind == 1:
            coord_out[i] = coord_in[i]
        elif kind == 2:
            if zero_when_frozen != 0:
                coord_out[i] = 0.0
            else:
                coord_out[i] = coord_in[i]

    @wp.kernel
    def hold_bodies(
        slice_mode: int,
        body_world: wp.array(dtype=wp.int32),
        world_fast: wp.array(dtype=wp.int32),
        body_island: wp.array(dtype=wp.int32),
        wake_flag: wp.array(dtype=wp.int32),
        body_q_in: wp.array(dtype=wp.transform),
        body_qd_in: wp.array(dtype=wp.spatial_vector),
        body_q_out: wp.array(dtype=wp.transform),
        body_qd_out: wp.array(dtype=wp.spatial_vector),
        body_frozen: wp.array(dtype=wp.int32),
        quiet: wp.array(dtype=wp.int32),
    ):
        b = wp.tid()
        w = body_world[b]
        if slice_mode != 0 and w >= 0:
            fast = world_fast[w]
            if (slice_mode == 1 and fast != 0) or (slice_mode == 2 and fast == 0):
                body_q_out[b] = body_q_in[b]
                body_qd_out[b] = body_qd_in[b]
                return
        if body_frozen[b] == 0:
            return
        if wake_flag[body_island[b]] != 0:
            body_frozen[b] = 0
            quiet[b] = 0
            return
        body_q_out[b] = body_q_in[b]
        body_qd_out[b] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @wp.kernel
    def accumulate_eta(
        body_qd: wp.array(dtype=wp.spatial_vector),
        body_world: wp.array(dtype=wp.int32),
        body_radius: wp.array(dtype=float),
        body_thickness: wp.array(dtype=float),
        dt: float,
        gap: float,
        a_term: float,
        world_eta: wp.array(dtype=float),
        world_vmax: wp.array(dtype=float),
    ):
        b = wp.tid()
        w = body_world[b]
        if w < 0:
            return
        qd = body_qd[b]
        s = wp.length(wp.spatial_top(qd)) + wp.length(wp.spatial_bottom(qd)) * body_radius[b]
        eta = (s + a_term) * dt / (gap + 0.5 * body_thickness[b])
        wp.atomic_max(world_eta, w, eta)
        wp.atomic_max(world_vmax, w, s)

    @wp.kernel
    def cfl_summarize(
        world_eta: wp.array(dtype=float),
        world_vmax: wp.array(dtype=float),
        summary: wp.array(dtype=float),
        world_fast_published: wp.array(dtype=wp.int32),
    ):
        w = wp.tid()
        eta = world_eta[w]
        wp.atomic_max(summary, 0, eta)
        wp.atomic_max(summary, 1, world_vmax[w])
        if eta > 1.0:
            world_fast_published[w] = 1
        else:
            world_fast_published[w] = 0
            wp.atomic_max(summary, 2, 1.0)

    _KERNELS.update(
        {
            "frame_tick": frame_tick,
            "track_speed": track_speed,
            "update_quiet": update_quiet,
            "labels_init": labels_init,
            "labels_shortcut": labels_shortcut,
            "labels_hook": labels_hook,
            "island_reset": island_reset,
            "island_reduce": island_reduce,
            "island_freeze": island_freeze,
            "wake_detect": wake_detect,
            "hold_coords": hold_coords,
            "hold_bodies": hold_bodies,
            "accumulate_eta": accumulate_eta,
            "cfl_summarize": cfl_summarize,
        }
    )
    return _KERNELS


def body_world_layout(
    body_world: np.ndarray, world_start: Optional[np.ndarray], nworld: int, bodies_per_world: int
) -> Tuple[np.ndarray, np.ndarray]:
    """``(cfl_world, local)``: the world whose CFL ratio each body raises and its index in the per-world metadata.

    Bodies of world ``w >= 0`` count for ``w`` at ``index - world_start[w]`` (or ``w * bodies_per_world``). Bodies
    outside every world (``-1``: a single-world model finalized without a world context) are world 0's bodies when
    the model has one world, with their model index as metadata index; with several worlds they belong to no
    world's metadata and are skipped (``-1``, no CFL contribution).
    """
    bw = np.asarray(body_world, dtype=np.int64).reshape(-1)
    n = len(bw)
    idx = np.arange(n, dtype=np.int64)
    nworld = max(1, int(nworld))
    bpw = max(1, int(bodies_per_world))
    inside = bw >= 0
    if world_start is not None and len(world_start) >= nworld:
        starts = np.asarray(world_start, dtype=np.int64)
        base = np.where(inside, starts[np.clip(bw, 0, len(starts) - 1)], 0)
    else:
        base = np.where(inside, bw * bpw, 0)
    local = np.where(inside, idx - base, idx if nworld == 1 else -1)
    cfl_world = np.where(inside, bw, 0 if nworld == 1 else -1)
    return cfl_world.astype(np.int32), local.astype(np.int64)


def _per_body(local_values: Any, local_index: np.ndarray, fill: float) -> np.ndarray:
    vals = np.asarray(local_values, dtype=np.float64).reshape(-1)
    out = np.full(len(local_index), fill, dtype=np.float64)
    ok = (local_index >= 0) & (local_index < len(vals))
    out[ok] = vals[local_index[ok]]
    return out


class RigidRuntime:
    """Device state of world / island pruning and dynamic-CFL sampling of one ``SolverSteel`` model.

    Args:
        model: Finalized model.
        md: ``ModelMetadata`` (gravity, worlds, bodies per world).
        pruning: ``rigid_builder.world_pruning_recipe`` result (``None`` disables pruning).
        cfl: ``rigid_conditioning.cfl_bound`` result (frame sampling runs only when ``k_max > 1``).
        device: Warp device.
    """

    def __init__(
        self, model: Any, md: Any, *, pruning: Optional[Dict[str, Any]], cfl: Optional[Dict[str, Any]], device: Any
    ):
        import warp as wp  # noqa: PLC0415

        from ...sim import JointType  # noqa: PLC0415

        self._wp = wp
        self.k = _kernels()
        self.device = device
        self.pruning = pruning
        self.cfl = cfl
        self.cfl_active = bool(cfl is not None and int(cfl["k_max"]) > 1)
        n = int(getattr(model, "body_count", 0) or 0)
        self.n_bodies = n
        self.nworld = max(1, int(md.num_worlds))
        g = [float(x) for x in md.gravity[:3]]
        self.gravity = wp.vec3(g[0], g[1], g[2])
        self.inv_mass = model.body_inv_mass
        i32 = np.int32

        bw = (
            model.body_world.numpy().astype(i32) if getattr(model, "body_world", None) is not None else np.zeros(n, i32)
        )
        starts = getattr(model, "body_world_start", None)
        start_np = starts.numpy().astype(np.int64) if starts is not None else None
        bpw = max(1, int(md.bodies_per_world))
        idx = np.arange(n, dtype=np.int64)
        cfl_world, local = body_world_layout(bw, start_np, self.nworld, bpw)
        # First body of each body's world (pruning's whole-world labels); a body outside every world is its own label
        base = np.where(bw >= 0, idx - local, idx) if n else idx
        bound = cfl if cfl is not None else {}
        radius = _per_body(bound.get("body_radius_m", []), local, 0.0)
        thickness = _per_body(bound.get("body_thickness_eff_m", []), local, np.inf)
        inv_mass = model.body_inv_mass.numpy() if n else np.zeros(0)

        def arr(values: Any, dtype: Any) -> Any:
            return wp.array(np.ascontiguousarray(values), dtype=dtype, device=device)

        size = max(n, 1)
        self.body_world = arr(bw if n else np.zeros(1, i32), wp.int32)
        # CFL sampling: a single-world model's bodies count for world 0 even outside a world context
        self.cfl_body_world = arr(cfl_world if n else np.zeros(1, i32), wp.int32)
        self.body_radius = arr((radius if n else np.zeros(1)).astype(np.float32), wp.float32)
        self.body_thickness = arr((thickness if n else np.zeros(1)).astype(np.float32), wp.float32)
        self.body_frozen = wp.zeros(size, dtype=wp.int32, device=device)
        self.body_island = arr((idx if n else np.zeros(1)).astype(i32), wp.int32)
        self.wake_flag = wp.zeros(size, dtype=wp.int32, device=device)
        # Initial per-world CFL class (eta0 > 1: sub-cycled; overridden worlds may differ from the authored one)
        fast0 = np.full(self.nworld, int(float(bound.get("eta0_base", 0.0)) > 1.0), dtype=i32)
        for w, eta in (bound.get("eta0_worlds") or {}).items():
            if 0 <= int(w) < self.nworld:
                fast0[int(w)] = int(float(eta) > 1.0)
        self.world_fast0 = fast0
        self.world_fast = arr(fast0, wp.int32)

        # Joint coordinates are held with their joint's child body
        self.q_owner = None
        self.qd_owner = None
        jc = int(getattr(model, "joint_count", 0) or 0)
        child = model.joint_child.numpy() if jc > 0 else np.zeros(0, i32)
        if jc > 0:
            for attr, starts_name in (("q_owner", "joint_q_start"), ("qd_owner", "joint_qd_start")):
                st = getattr(model, starts_name).numpy()
                owner = np.full(int(st[-1]), -1, dtype=i32)
                for j in range(jc):
                    owner[int(st[j]) : int(st[j + 1])] = int(child[j])
                if len(owner):
                    setattr(self, attr, arr(owner, wp.int32))

        if pruning is not None:
            self.v_quiet = float(pruning["v_quiet_m_s"])
            self.quiet_frames = int(pruning["quiet_frames"])
            self.frame_substeps = int(pruning["frame_substeps"])
            self.island_mode = pruning["mode"] == "world_island"
            self.rounds = int(pruning["label_rounds"]) if self.island_mode else 0
            articulated = np.zeros(n, dtype=bool)
            if jc > 0:
                jtype = model.joint_type.numpy()
                parent = model.joint_parent.numpy()
                for j in range(jc):
                    if int(jtype[j]) != int(JointType.FREE):
                        for bb in (int(parent[j]), int(child[j])):
                            if 0 <= bb < n:
                                articulated[bb] = True
            kinematic = inv_mass <= 0.0
            blocked = (articulated | kinematic) if self.island_mode else kinematic
            self.label_base = arr(((idx if self.island_mode else base) if n else np.zeros(1)).astype(i32), wp.int32)
            self.hookable = arr(((~kinematic) if n else np.zeros(1, bool)).astype(i32), wp.int32)
            self.blocked = arr((blocked if n else np.zeros(1, bool)).astype(i32), wp.int32)
            self.max_speed = wp.zeros(size, dtype=wp.float32, device=device)
            self.quiet = wp.zeros(size, dtype=wp.int32, device=device)
            self.labels_a = wp.zeros(size, dtype=wp.int32, device=device)
            self.labels_b = wp.zeros(size, dtype=wp.int32, device=device)
            self.labels_g = wp.zeros(size, dtype=wp.int32, device=device)
            # Final labels of the last labelling pass (which buffer depends on the number of rounds)
            self._labels_final = self.labels_a if self.rounds % 2 == 0 else self.labels_b
            self.island_min_quiet = wp.zeros(size, dtype=wp.int32, device=device)
            self.island_blocked = wp.zeros(size, dtype=wp.int32, device=device)
            self.counter = wp.zeros(1, dtype=wp.int32, device=device)
            self.frame_flag = wp.zeros(1, dtype=wp.int32, device=device)
            self.int_max = int(np.iinfo(np.int32).max)

        self._pending: List[int] = []
        if self.cfl_active:
            self.world_eta = wp.zeros(self.nworld, dtype=wp.float32, device=device)
            self.world_vmax = wp.zeros(self.nworld, dtype=wp.float32, device=device)
            self.summary = wp.zeros(3, dtype=wp.float32, device=device)
            self._pinned = [wp.zeros(3, dtype=wp.float32, device="cpu", pinned=True) for _ in range(2)]
            # Per-world class of each published frame, installed into world_fast when the host reads that frame
            self._world_fast_published = [wp.zeros(self.nworld, dtype=wp.int32, device=device) for _ in range(2)]
            self._events = [wp.Event(device) for _ in range(2)]
            self._slot = 0

    @property
    def frozen_mask(self) -> Any:
        """Device ``int32[body_count]`` frozen flags (the collision pipeline's ``body_frozen``), or ``None``."""
        return self.body_frozen if self.pruning is not None else None

    # ------------------------------------------------------------------
    # Per solver call / per substep (graph-capturable)
    # ------------------------------------------------------------------

    def post_solve(self, s_in: Any, s_out: Any, dt: float, slice_mode: int) -> None:
        """Wake check and hold after one solver call ``s_in -> s_out`` (no-op without pruning or slicing)."""
        if (self.pruning is None and slice_mode == SLICE_NONE) or self.n_bodies == 0:
            return
        wp = self._wp
        k = self.k
        n = self.n_bodies
        if self.pruning is not None:
            self.wake_flag.zero_()
            wp.launch(
                k["wake_detect"],
                dim=n,
                inputs=[
                    int(slice_mode),
                    self.body_world,
                    self.world_fast,
                    self.body_frozen,
                    self.body_island,
                    s_in.body_qd,
                    s_out.body_qd,
                    s_in.body_f,
                    self.inv_mass,
                    self.body_radius,
                    self.gravity,
                    float(dt),
                    self.v_quiet,
                    self.wake_flag,
                ],
                device=self.device,
            )
        for owner, src, dst, zero in (
            (self.q_owner, getattr(s_in, "joint_q", None), getattr(s_out, "joint_q", None), 0),
            (self.qd_owner, getattr(s_in, "joint_qd", None), getattr(s_out, "joint_qd", None), 1),
        ):
            if owner is None or src is None or dst is None or len(src) != len(owner):
                continue
            wp.launch(
                k["hold_coords"],
                dim=len(owner),
                inputs=[
                    int(slice_mode),
                    int(zero),
                    owner,
                    self.body_world,
                    self.world_fast,
                    self.body_frozen,
                    self.body_island,
                    self.wake_flag,
                    src,
                    dst,
                ],
                device=self.device,
            )
        quiet = self.quiet if self.pruning is not None else self.wake_flag
        wp.launch(
            k["hold_bodies"],
            dim=n,
            inputs=[
                int(slice_mode),
                self.body_world,
                self.world_fast,
                self.body_island,
                self.wake_flag,
                s_in.body_q,
                s_in.body_qd,
                s_out.body_q,
                s_out.body_qd,
                self.body_frozen,
                quiet,
            ],
            device=self.device,
        )

    def begin_substep(self) -> None:
        """Advance the device frame counter: the frame flag of this substep gates every pruning update in it."""
        if self.pruning is None or self.n_bodies == 0:
            return
        self._wp.launch(
            self.k["frame_tick"], dim=1, inputs=[self.counter, self.frame_substeps, self.frame_flag], device=self.device
        )

    def label_islands(self, contacts: Any, shape_body: Any) -> None:
        """Label this substep's contact islands (frame-gated) from the contacts of the substep's start state.

        The engine calls it after the substep's first collision pass, whatever the sub-cycling schedule, so a world's
        islands never depend on how many calls the other worlds of its batch needed.
        """
        if self.pruning is None or self.n_bodies == 0:
            return
        wp = self._wp
        k = self.k
        n = self.n_bodies
        dev = self.device
        wp.launch(k["labels_init"], dim=n, inputs=[self.frame_flag, self.label_base, self.labels_a], device=dev)
        f, nxt = self.labels_a, self.labels_b
        shape0 = getattr(contacts, "rigid_contact_shape0", None) if contacts is not None else None
        for _ in range(self.rounds):
            wp.launch(k["labels_shortcut"], dim=n, inputs=[self.frame_flag, f, self.labels_g, nxt], device=dev)
            if shape0 is not None and len(shape0) > 0:
                wp.launch(
                    k["labels_hook"],
                    dim=len(shape0),
                    inputs=[
                        self.frame_flag,
                        contacts.rigid_contact_count,
                        shape0,
                        contacts.rigid_contact_shape1,
                        shape_body,
                        self.hookable,
                        f,
                        self.labels_g,
                        nxt,
                    ],
                    device=dev,
                )
            f, nxt = nxt, f
        self._labels_final = f

    def end_substep(self, state: Any) -> None:
        """Speed tracking, frame-gated quiescence / island freeze update and CFL sampling after one substep."""
        if self.n_bodies == 0:
            return
        wp = self._wp
        k = self.k
        n = self.n_bodies
        dev = self.device
        if self.pruning is not None:
            f = self._labels_final
            wp.launch(k["track_speed"], dim=n, inputs=[state.body_qd, self.body_radius, self.max_speed], device=dev)
            wp.launch(
                k["update_quiet"], dim=n, inputs=[self.frame_flag, self.v_quiet, self.max_speed, self.quiet], device=dev
            )
            wp.launch(
                k["island_reset"],
                dim=n,
                inputs=[self.frame_flag, self.int_max, self.island_min_quiet, self.island_blocked],
                device=dev,
            )
            wp.launch(
                k["island_reduce"],
                dim=n,
                inputs=[self.frame_flag, f, self.quiet, self.blocked, self.island_min_quiet, self.island_blocked],
                device=dev,
            )
            wp.launch(
                k["island_freeze"],
                dim=n,
                inputs=[
                    self.frame_flag,
                    f,
                    self.island_min_quiet,
                    self.island_blocked,
                    self.quiet_frames,
                    self.body_frozen,
                    self.body_island,
                ],
                device=dev,
            )
        if self.cfl_active:
            c = self.cfl
            wp.launch(
                k["accumulate_eta"],
                dim=n,
                inputs=[
                    state.body_qd,
                    self.cfl_body_world,
                    self.body_radius,
                    self.body_thickness,
                    float(c["dt_s"]),
                    float(c["gap_m"]),
                    float(c["a_term_m_s"]),
                    self.world_eta,
                    self.world_vmax,
                ],
                device=dev,
            )

    # ------------------------------------------------------------------
    # Frame-boundary readback (host; never inside graphs or pure-timing runs)
    # ------------------------------------------------------------------

    def publish_frame(self) -> None:
        """Reduce the frame's per-world CFL numbers on device and start their async copy to pinned host memory."""
        if not self.cfl_active:
            return
        wp = self._wp
        self.summary.zero_()
        slot = self._slot
        wp.launch(
            self.k["cfl_summarize"],
            dim=self.nworld,
            inputs=[self.world_eta, self.world_vmax, self.summary, self._world_fast_published[slot]],
            device=self.device,
        )
        self.world_eta.zero_()
        self.world_vmax.zero_()
        wp.copy(self._pinned[slot], self.summary)
        wp.get_stream(self.device).record_event(self._events[slot])
        self._pending.append(slot)
        self._slot = 1 - slot

    def read_frame(self) -> Optional[Tuple[float, float, bool]]:
        """``(eta_max, v_max, any_slow)`` of the previous published frame (one-frame lag).

        Waits only on that frame's event, which completed while the current frame was queued, so the device never
        drains; the frame published last stays in flight. ``None`` until two frames were published.
        """
        if not self.cfl_active or len(self._pending) < 2:
            return None
        slot = self._pending.pop(0)
        self._wp.synchronize_event(self._events[slot])
        vals = self._pinned[slot].numpy()
        # The substeps queued from now on slice worlds by the class of the frame this level comes from (device copy;
        # the slot is republished only after them)
        self._wp.copy(self.world_fast, self._world_fast_published[slot])
        return float(vals[0]), float(vals[1]), bool(vals[2] > 0.0)

    def reset(self) -> None:
        """Clear pruning and CFL state in place (captured graphs keep their array handles)."""
        for name in (
            "body_frozen",
            "wake_flag",
            "max_speed",
            "quiet",
            "counter",
            "frame_flag",
            "world_eta",
            "world_vmax",
        ):
            a = getattr(self, name, None)
            if a is not None:
                a.zero_()
        self.world_fast.assign(self.world_fast0)
        for a in getattr(self, "_world_fast_published", None) or []:
            a.zero_()
        self._pending = []
