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


class MPMDomainAdapter:
    """Zero-copy adapter wrapping ``SolverImplicitMPM`` for slow-domain macro stepping."""

    domain_kind = "mpm"

    def __init__(self, solver: Any, name: str = "mpm") -> None:
        self.solver = solver
        self.name = name
        self.graph_mode: GraphMode = infer_solver_graph_mode(solver)

    def enrich_state(self, state: Any) -> None:
        if hasattr(self.solver, "enrich_state"):
            self.solver.enrich_state(state)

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
        from .coupled_n_kernels import (
            harvest_mpm_wrenches_zerocopy_kernel,
            inject_analytic_seal_reaction_kernel,
        )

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
            wp.launch(
                harvest_mpm_wrenches_zerocopy_kernel,
                dim=collider_ids.shape[0],
                inputs=[
                    1.0 / float(H),
                    collider_ids,
                    impulses,
                    positions,
                    self.solver.collider_body_index,
                    model.body_com,
                    body_q,
                    model.body_inv_mass,
                    raw_body_wrench,
                ],
                device=model.device,
            )
        # Fold AnalyticSDFSealGPU residual reaction force into momentum-conserving coupling wrench
        seal = getattr(self.solver, "_analytic_seal", None)
        if (
            seal is not None
            and getattr(seal.config, "piston_body_idx", -1) >= 0
            and bool(getattr(seal.config, "piston_reaction_enabled", True))
        ):
            wp.launch(
                inject_analytic_seal_reaction_kernel,
                dim=1,
                inputs=[
                    int(seal.config.piston_body_idx),
                    seal.piston_reaction_fz,
                    model.body_inv_mass,
                    raw_body_wrench,
                ],
                device=model.device,
            )

    @staticmethod
    def copy_skipped_particle_state(model: Any, state_in: Any, state_out: Any) -> None:
        import warp as wp
        from .coupled_n_kernels import copy_particle_kinematics_kernel

        n_p = int(getattr(model, "particle_count", 0) or 0)
        if n_p > 0 and state_in.particle_q is not None and state_out.particle_q is not None:
            wp.launch(
                copy_particle_kinematics_kernel,
                dim=n_p,
                inputs=[state_in.particle_q, state_in.particle_qd, state_out.particle_q, state_out.particle_qd],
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

    def __init__(self, solver: Any, name: str = "elastic") -> None:
        self.solver = solver
        self.name = name
        self.graph_mode: GraphMode = infer_solver_graph_mode(solver)

    def enrich_state(self, state: Any) -> None:
        del state

    def step_domain(self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float) -> None:
        self.solver.step(state_in, state_out, control, contacts, dt)
