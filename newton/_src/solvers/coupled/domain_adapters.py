# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy domain adapters implementing CouplingInterfaceV2 for SolverCoupledN."""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

GraphMode = Literal["recordable", "owns_graph", "dynamic"]


def infer_solver_graph_mode(solver: Any) -> GraphMode:
    """Infer single-owner CUDA Graph capability of a sub-solver.

    Returns:
        - ``"recordable"``: Sub-solver performs fixed-topology GPU launches safely capturable
          inside an outer ``wp.ScopedCapture``.
        - ``"owns_graph"``: Sub-solver internally manages/launches its own ``wp.Graph``
          (e.g., ``SolverMuJoCo``), so outer graph capture must not wrap it (avoids CUDA error 900).
        - ``"dynamic"``: Sub-solver performs host-driven or dynamic topology rebuilds per step.
    """
    explicit = getattr(solver, "graph_mode", None)
    if explicit in ("recordable", "owns_graph", "dynamic"):
        return explicit
    cls_name = type(solver).__name__
    if cls_name == "SolverMuJoCo":
        return "owns_graph"
    if cls_name == "SolverImplicitMPM":
        return "dynamic"
    if cls_name in ("SolverElasticOGC", "SolverSemiImplicit", "SolverXPBD", "SolverVBD", "SolverSteel"):
        return "recordable"
    return "dynamic"


@runtime_checkable
class CouplingInterfaceV2(Protocol):
    """Zero-copy coupling contract for sub-solvers participating in SolverCoupledN."""

    name: str
    domain_kind: str  # "rigid" | "mpm" | "elastic"
    graph_mode: GraphMode  # "recordable" | "owns_graph" | "dynamic"

    def enrich_state(self, state: Any) -> None: ...

    def step_domain(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> None: ...


class _ParticleSliceStateView:
    """Zero-copy prefix-sliced State view isolating deformable particles [:n_particles] from MPM fluid."""

    __slots__ = ("_base", "_n", "_particle_q", "_particle_qd", "_particle_f")

    def __init__(self, base: Any, n_particles: int) -> None:
        self._base = base
        self._n = max(0, int(n_particles))
        pq = getattr(base, "particle_q", None)
        pqd = getattr(base, "particle_qd", None)
        pf = getattr(base, "particle_f", None)
        self._particle_q = pq[: self._n] if (pq is not None and len(pq) >= self._n) else pq
        self._particle_qd = pqd[: self._n] if (pqd is not None and len(pqd) >= self._n) else pqd
        self._particle_f = pf[: self._n] if (pf is not None and len(pf) >= self._n) else pf

    @property
    def particle_q(self) -> Any:
        return self._particle_q

    @property
    def particle_qd(self) -> Any:
        return self._particle_qd

    @property
    def particle_f(self) -> Any:
        return self._particle_f

    @property
    def particle_count(self) -> int:
        return int(len(self._particle_q)) if self._particle_q is not None else 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class MPMDomainAdapter:
    """Zero-copy adapter wrapping ``SolverImplicitMPM`` for slow-domain macro stepping."""

    domain_kind = "mpm"

    def __init__(
        self,
        solver: Any,
        name: str = "mpm",
        *,
        fluid_particle_start: int = 0,
        fluid_particle_end: int | None = None,
    ) -> None:
        self.solver = solver
        self.name = name
        self.graph_mode: GraphMode = infer_solver_graph_mode(solver)
        self.fluid_particle_start = max(0, int(fluid_particle_start))
        self.fluid_particle_end = None if fluid_particle_end is None else int(fluid_particle_end)
        self._record_buffers: dict = {}

    def _records(self, name: str, dtype: Any, capacity: int, key_count: int, device: Any) -> Any:
        """Record buffers of a fixed-order keyed sum (grow on demand: host check, allocation outside capture)."""
        import warp as wp
        from types import SimpleNamespace

        from ..implicit_mpm.segmented_sum import SegmentedSum

        rec = self._record_buffers.get(name)
        if rec is None or rec.keys.shape[0] < capacity:
            n = max(int(capacity), 1)
            rec = SimpleNamespace(
                keys=wp.empty(n, dtype=int, device=device),
                values=wp.empty(n, dtype=dtype, device=device),
                sum=rec.sum if rec is not None else SegmentedSum(dtype, n, key_count, device=device),
            )
            self._record_buffers[name] = rec
        rec.sum.require(capacity, key_count)
        return rec

    def enrich_state(self, state: Any) -> None:
        if hasattr(self.solver, "enrich_state"):
            self.solver.enrich_state(state)

    def sync_deformable_colliders(self, state: Any, *, sync_velocities: bool = True) -> None:
        """Synchronize deformable cloth/elastic collider meshes (points, optional velocities, BVH refit) on GPU."""
        notify = getattr(self.solver, "coupling_notify_input_state_update", None)
        if not callable(notify):
            return
        from ...sim import StateFlags

        flags = StateFlags.PARTICLE_Q | (StateFlags.PARTICLE_QD if sync_velocities else 0)
        notify(state, flags)

    def step_domain(self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float) -> None:
        del contacts
        if not hasattr(state_out, "mpm"):
            self.enrich_state(state_out)
        self.solver.step(state_in, state_out, control, None, dt)

    def harvest_wrenches(
        self,
        model: Any,
        state_mpm: Any,
        H: float,
        raw_body_wrench: Any,
        *,
        body_q_override: Any | None = None,
    ) -> None:
        import warp as wp
        from .coupled_n_kernels import harvest_mpm_wall_impulses_kernel, harvest_mpm_wrenches_zerocopy_kernel

        raw_body_wrench.zero_()
        if H <= 0.0:
            return
        impulses, positions, collider_ids = self.solver.collect_collider_impulses(state_mpm)
        if collider_ids is not None and collider_ids.shape[0] > 0:
            body_q = (
                body_q_override
                if body_q_override is not None
                else (state_mpm.body_q if state_mpm.body_q is not None else model.body_q)
            )
            n_nodes = int(collider_ids.shape[0])
            records = self._records("wrench", wp.spatial_vector, n_nodes, int(raw_body_wrench.shape[0]), model.device)
            wp.launch(
                harvest_mpm_wrenches_zerocopy_kernel,
                dim=n_nodes,
                inputs=[
                    1.0 / float(H),
                    collider_ids,
                    impulses,
                    positions,
                    self.solver.collider_body_index,
                    model.body_com,
                    body_q,
                    model.body_inv_mass,
                ],
                outputs=[records.keys, records.values],
                device=model.device,
            )
            # Per-body sums of the node wrenches in a fixed order (bit-identical run to run)
            records.sum.reduce(records.keys, records.values, raw_body_wrench, count=n_nodes)
        # Swept wall push-back of the MPM step: the particles' reaction on the bodies, booked once per correction by the
        # solver (no overlap with the grid collider impulses above), as a mean wrench over the slow window
        collect = getattr(self.solver, "collect_wall_impulses", None)
        if callable(collect):
            body_wall_impulse, _particle_wall_impulse = collect()
            if body_wall_impulse is not None and body_wall_impulse.shape[0] > 0:
                wp.launch(
                    harvest_mpm_wall_impulses_kernel,
                    dim=min(int(body_wall_impulse.shape[0]), int(raw_body_wrench.shape[0])),
                    inputs=[1.0 / float(H), body_wall_impulse, model.body_inv_mass, raw_body_wrench],
                    device=model.device,
                )

    def harvest_particle_forces(
        self,
        model: Any,
        state_mpm: Any,
        H: float,
        raw_particle_f: Any,
    ) -> None:
        """Mean nodal forces of the MPM step on the deformable collider vertices (cloth / elastic), each term once.

        Two disjoint exchanges of the slow window: (1) the grid contact impulses of the deformable collider meshes,
        scattered barycentrically onto the face vertices; (2) the swept wall push-back of the particles (the approach
        velocity left after G2P), booked per vertex by the solver (``collect_wall_impulses``). Pinned vertices
        (zero inverse mass) take neither: their support carries the load.
        """
        import warp as wp
        from .coupled_n_kernels import (
            harvest_mpm_deformable_forces_zerocopy_kernel,
            harvest_mpm_vertex_wall_impulses_kernel,
        )

        raw_particle_f.zero_()
        if H <= 0.0 or raw_particle_f.shape[0] <= 0:
            return
        inv_H = 1.0 / float(H)
        mpm_model = getattr(self.solver, "_mpm_model", None)
        collider = getattr(mpm_model, "collider", None) if mpm_model is not None else None
        if collider is not None and getattr(mpm_model, "deformable_collider_vertex_ranges", None):
            impulses, positions, collider_ids = self.solver.collect_collider_impulses(state_mpm)
            if collider_ids is not None and collider_ids.shape[0] > 0:
                n_nodes = int(collider_ids.shape[0])
                n_out = int(raw_particle_f.shape[0])
                records = self._records("vertex", wp.vec3, 3 * n_nodes, n_out, model.device)
                wp.launch(
                    harvest_mpm_deformable_forces_zerocopy_kernel,
                    dim=n_nodes,
                    inputs=[
                        inv_H,
                        collider_ids,
                        impulses,
                        positions,
                        collider.collider_mesh,
                        collider.collider_particle_offsets,
                        collider.collider_particle_ids,
                        collider.collider_max_thickness,
                        float(collider.query_max_dist),
                        model.particle_inv_mass,
                        n_out,
                    ],
                    outputs=[records.keys, records.values],
                    device=model.device,
                )
                # Per-vertex sums of the barycentric node forces in a fixed order (bit-identical run to run)
                records.sum.reduce(records.keys, records.values, raw_particle_f, count=3 * n_nodes)
        # Swept wall push-back on deformable faces: booked once per correction by the solver on the face vertices
        collect = getattr(self.solver, "collect_wall_impulses", None)
        if callable(collect):
            _body_wall_impulse, particle_wall_impulse = collect()
            if particle_wall_impulse is not None and particle_wall_impulse.shape[0] > 0:
                wp.launch(
                    harvest_mpm_vertex_wall_impulses_kernel,
                    dim=min(int(particle_wall_impulse.shape[0]), int(raw_particle_f.shape[0])),
                    inputs=[inv_H, particle_wall_impulse, model.particle_inv_mass, raw_particle_f],
                    device=model.device,
                )

    @staticmethod
    def copy_skipped_particle_state(
        model: Any,
        state_in: Any,
        state_out: Any,
        *,
        particle_start: int = 0,
        particle_end: int | None = None,
    ) -> None:
        import warp as wp
        from .coupled_n_kernels import (
            copy_particle_kinematics_kernel,
            copy_particle_slice_kinematics_kernel,
        )

        n_p = int(getattr(model, "particle_count", 0) or 0)
        p_lo = max(0, int(particle_start))
        p_hi = n_p if particle_end is None else min(n_p, int(particle_end))
        count = max(0, p_hi - p_lo)
        if count > 0 and state_in.particle_q is not None and state_out.particle_q is not None:
            if p_lo == 0 and count == n_p:
                wp.launch(
                    copy_particle_kinematics_kernel,
                    dim=n_p,
                    inputs=[state_in.particle_q, state_in.particle_qd, state_out.particle_q, state_out.particle_qd],
                    device=model.device,
                )
            else:
                wp.launch(
                    copy_particle_slice_kinematics_kernel,
                    dim=count,
                    inputs=[p_lo, state_in.particle_q, state_in.particle_qd, state_out.particle_q, state_out.particle_qd],
                    device=model.device,
                )
        if hasattr(state_in, "mpm") and hasattr(state_out, "mpm"):
            for attr in (
                "particle_elastic_strain",
                "particle_transform",
                "particle_qd_grad",
                "particle_stress",
                "particle_Jp",
            ):
                src_a = getattr(state_in.mpm, attr, None)
                dst_a = getattr(state_out.mpm, attr, None)
                if src_a is not None and dst_a is not None:
                    wp.copy(dst_a, src_a)


class RigidDomainAdapter:
    """Zero-copy adapter wrapping a rigid-body solver (SolverMuJoCo / SolverSteel)."""

    domain_kind = "rigid"

    def __init__(self, solver: Any, name: str = "rigid") -> None:
        self.solver = solver
        self.name = name
        self.graph_mode: GraphMode = infer_solver_graph_mode(solver)

    def enrich_state(self, state: Any) -> None:
        del state

    def step_domain(self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float) -> None:
        self.solver.step(state_in, state_out, control, contacts, dt)


class ElasticDomainAdapter:
    """Zero-copy adapter wrapping a deformable/cloth solver (SolverVBD / Matrix-Free OGC)."""

    domain_kind = "elastic"

    def __init__(
        self,
        solver: Any,
        name: str = "elastic",
        *,
        particle_count_limit: int | None = None,
        handles_rigid_bodies: bool = False,
    ) -> None:
        self.solver = solver
        self.name = name
        self.graph_mode: GraphMode = infer_solver_graph_mode(solver)
        self.particle_count_limit = None if particle_count_limit is None else max(0, int(particle_count_limit))
        self.handles_rigid_bodies = bool(handles_rigid_bodies)

    def enrich_state(self, state: Any) -> None:
        del state

    def step_domain(self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float) -> None:
        if self.particle_count_limit is not None:
            s_in = _ParticleSliceStateView(state_in, self.particle_count_limit)
            s_out = _ParticleSliceStateView(state_out, self.particle_count_limit)
            self.solver.step(s_in, s_out, control, contacts, dt)
        else:
            self.solver.step(state_in, state_out, control, contacts, dt)


class BatchedElasticDomainAdapter:
    """Graph-capturable multi-world VBD rigid+cloth adapter bridged to an interleaved tri-media Model.

    Keeps ``SolverVBD`` and its ``CollisionPipeline`` on a compact cloth-only batched ``Model``
    (zero fluid particles in VBD contact buffers or velocity finalize) while gathering/scattering
    cloth vertices ``[w * particles_per_world + lc] <-> [w * n_cloth_per_world + lc]`` on GPU.
    """

    domain_kind = "elastic"

    def __init__(
        self,
        solver: Any,
        vbd_model: Any,
        vbd_pipeline: Any,
        *,
        n_worlds: int,
        n_cloth_per_world: int,
        particles_per_world: int,
        name: str = "batched_vbd_rigid_cloth",
        handles_rigid_bodies: bool = True,
    ) -> None:
        self.solver = solver
        self.vbd_model = vbd_model
        self.vbd_pipeline = vbd_pipeline
        self.name = name
        self.graph_mode: GraphMode = infer_solver_graph_mode(solver)
        self.particle_count_limit: int | None = None
        self.handles_rigid_bodies = bool(handles_rigid_bodies)
        self._n_worlds = max(1, int(n_worlds))
        self._n_cloth_per_world = max(0, int(n_cloth_per_world))
        self._particles_per_world = max(1, int(particles_per_world))
        self._total_cloth = self._n_worlds * self._n_cloth_per_world
        self._device = vbd_model.device
        self._vs_in = vbd_model.state()
        self._vs_out = vbd_model.state()
        self._vbd_ctrl = vbd_model.control()
        self._vbd_contacts = vbd_pipeline.contacts() if vbd_pipeline is not None else None

    def enrich_state(self, state: Any) -> None:
        del state

    def support_contact_source(self) -> tuple | None:
        """Rigid-soft contacts of the last VBD step in the packed cloth-only numbering (see
        ``SolverCoupledN._support_contact_sources``): packed ids ``w * n_c + lc`` map to ``w * particles_per_world + lc``."""
        if self._vbd_contacts is None:
            return None
        return (
            self._vbd_contacts,
            self.vbd_model,
            self._vs_out.particle_q,
            self._vs_out.body_q,
            max(1, self._n_cloth_per_world),
            self._particles_per_world,
        )

    def step_domain(self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float) -> None:
        import warp as wp
        from .coupled_n_kernels import (
            gather_world_cloth_particles_kernel,
            scatter_world_cloth_particles_kernel,
        )

        del control, contacts
        if state_in.body_q is not None and self._vs_in.body_q is not None:
            wp.copy(self._vs_in.body_q, state_in.body_q)
        if state_in.body_qd is not None and self._vs_in.body_qd is not None:
            wp.copy(self._vs_in.body_qd, state_in.body_qd)
        if state_in.body_f is not None and self._vs_in.body_f is not None:
            wp.copy(self._vs_in.body_f, state_in.body_f)
        if self._total_cloth > 0 and state_in.particle_q is not None and self._vs_in.particle_q is not None:
            wp.launch(
                gather_world_cloth_particles_kernel,
                dim=self._total_cloth,
                inputs=[
                    self._n_cloth_per_world,
                    self._particles_per_world,
                    state_in.particle_q,
                    state_in.particle_qd,
                    state_in.particle_f,
                    self._vs_in.particle_q,
                    self._vs_in.particle_qd,
                    self._vs_in.particle_f,
                ],
                device=self._device,
            )

        if self.vbd_pipeline is not None and self._vbd_contacts is not None:
            self.vbd_pipeline.collide(self._vs_in, self._vbd_contacts)
        self.solver.step(self._vs_in, self._vs_out, self._vbd_ctrl, self._vbd_contacts, dt)

        if state_out.body_q is not None and self._vs_out.body_q is not None:
            wp.copy(state_out.body_q, self._vs_out.body_q)
        if state_out.body_qd is not None and self._vs_out.body_qd is not None:
            wp.copy(state_out.body_qd, self._vs_out.body_qd)
        if self._total_cloth > 0 and state_out.particle_q is not None and self._vs_out.particle_q is not None:
            wp.launch(
                scatter_world_cloth_particles_kernel,
                dim=self._total_cloth,
                inputs=[
                    self._n_cloth_per_world,
                    self._particles_per_world,
                    self._vs_out.particle_q,
                    self._vs_out.particle_qd,
                    state_out.particle_q,
                    state_out.particle_qd,
                ],
                device=self._device,
            )
