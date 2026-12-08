# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage 2 (Layer 4): Declarative ExecutionPlan compiler (PolicySynthesizer).

Maps ``(SceneDescriptor, UserPreference)`` to an immutable, JSON-serializable
``ExecutionPlan`` governing discretization, native-hierarchy preconditioners, 3-tier
coupling protocol, dynamic buffer capacities, and single-owner CUDA Graph execution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Dict, Literal, Optional

from ..solvers.coupled.interface_coupling import select_coupling_tier
from .introspector import SceneDescriptor

PriorityMode = Literal["realtime", "balanced", "high_fidelity"]

__all__ = [
    "PriorityMode",
    "UserPreference",
    "DiscretizationPlan",
    "PreconditionerPlan",
    "CouplingPlan",
    "BufferPlan",
    "ExecutionPlan",
    "PolicySynthesizer",
]


@dataclass(frozen=True)
class UserPreference:
    """High-level semantic intent and compute budget supplied by a user or upstream AI Agent.

    Attributes:
        priority: ``"realtime"``, ``"balanced"`` or ``"high_fidelity"``.
        require_determinism: Explicit run-to-run determinism request.
        conservation_tol: Coupling momentum-residual tolerance before tier escalation.
        vram_budget_gb: Optional device-memory budget.
        substep_dt_s: Requested substep size [s].
        substeps_per_frame: Requested substeps per output frame.
        max_iters: Iteration budget per substep (solver-family neutral).
        resolution_scale: Spatial resolution request (> 1 refines continuum grids).
        allow_cuda_graph: Whether multi-substep CUDA graph replay may be used.
        capacity_scale: Requested over-allocation factor for contact / grid capacities (>= 1).
        capacity_override: Explicit capacity requests (``max_contacts``, ``max_particles``,
            ``max_constraints``, ``nconmax``, ``njmax``).
        iteration_scale: Multiplier on the engine-chosen rigid iteration count (>= 1 refines).
        pressure_vcycle: Opt-in contact-aware pressure V-cycle on the MPM Gauss-Seidel route (every scale). Its step is
            bounded by the one-sided wall curvature (v1.3 Phase 1.5 Track B: the bilateral wall projection had read
            almost no curvature along pulling wall modes, and the rigid-liquid scenes of P1.2 R3 exploded with it; none
            does now). Still off by default: on, a hidden dam-break split falls to FAIL (volume inflation) and the
            multi-scale floating-body split stays FAIL (Phase 1.5 B R2, ARC 9633898 / 9634211; KNOWN_ISSUES C2).
    """

    priority: PriorityMode = "balanced"
    require_determinism: bool = False
    conservation_tol: float = 1.0e-3
    vram_budget_gb: Optional[float] = None
    substep_dt_s: float = 1.0 / 240.0
    substeps_per_frame: int = 4
    max_iters: int = 10
    resolution_scale: float = 1.0
    allow_cuda_graph: bool = True
    capacity_scale: float = 1.0
    capacity_override: Optional[Dict[str, Any]] = None
    iteration_scale: float = 1.0
    pressure_vcycle: bool = False


@dataclass(frozen=True)
class DiscretizationPlan:
    elastic_element: str  # "sri_hex8" | "p1_tet" | "discrete_shell" | "none"
    mpm_p2g_mode: str  # "fem_gather" | "none"


@dataclass(frozen=True)
class PreconditionerPlan:
    mpm_solver: str  # "coarse_voxel_vcycle_pcg" | "colored_gs" | "colored_gs_vcycle" (opt-in) | "none"
    elastic_precond: str  # "morton_sa_amg_gpu" | "mas_rbm_gpu" | "none"
    elastic_sa_omega: float
    elastic_max_precond_reuse: int
    rigid_pgs_mode: str  # "smem_tiled" | "edge_colored_global_gs" | "none"
    rigid_deterministic_sort: bool
    world_pruning_mode: str = "off"  # "off" | "world" | "world_island"


@dataclass(frozen=True)
class CouplingPlan:
    tier: str  # "none" | "tier_a_explicit_substep" | "tier_b_robin_anderson" | "tier_c_local_schur"
    initial_substeps_M: int
    mpm_stride: int
    extrap_beta: float
    robin_impedance_gain: float
    anderson_window: int


@dataclass(frozen=True)
class BufferPlan:
    rigid_contact_max: int
    free_body_constraint_max: int
    lazy_vdb_enabled: bool
    lazy_vdb_halo: int
    max_cfl_safe_skip: int
    allow_dynamic_resize: bool = True


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable, serializable execution plan compiled by PolicySynthesizer."""

    discretization: DiscretizationPlan
    preconditioner: PreconditionerPlan
    coupling: CouplingPlan
    buffers: BufferPlan
    graph_ownership: dict[str, str]
    rationale: dict[str, str] = field(default_factory=dict)
    backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


class PolicySynthesizer:
    """Pure-function declarative policy compiler driven solely by dimensionless invariants."""

    @staticmethod
    def synthesize(
        desc: SceneDescriptor,
        pref: UserPreference | None = None,
        *,
        metadata: Any = None,
    ) -> ExecutionPlan:
        """Compile the frozen plan; ``metadata`` (``ModelMetadata``) refines the backend routing."""
        p = pref or UserPreference()
        domains = set(desc.domains_present)
        rationale: dict[str, str] = {}

        # 1. Discretization selection (eliminate locking at the source; continuum walls are handled in the MPM step)
        if "elastic" in domains:
            if desc.max_aspect_ratio >= 3.0 or desc.max_poissons_ratio >= 0.42:
                el_elem = "sri_hex8"
                rationale["discretization.elastic"] = (
                    f"High aspect ratio ({desc.max_aspect_ratio:.1f}) or near-incompressible "
                    f"(nu={desc.max_poissons_ratio:.2f}) -> SRI-Hex8 prevents shear/volumetric locking."
                )
            else:
                el_elem = "p1_tet"
                rationale["discretization.elastic"] = "Well-conditioned bulk geometry -> P1 tetrahedral FEM."
        elif "cloth" in domains:
            el_elem = "discrete_shell"
            rationale["discretization.elastic"] = "Thin surface manifold -> Wardetzky quadratic discrete shell."
        else:
            el_elem = "none"

        if "mpm" in domains:
            # One transfer route at every scale (no particle-count switch): warp.fem integrates the P2G linear forms
            # per grid node over its particles (a gather, no float atomics), so transfers are order-independent.
            p2g_mode = "fem_gather"
            rationale["discretization.mpm_p2g"] = (
                "warp.fem per-node gather P2G (order-independent); with the IDP sums gathered per cell and every "
                "fluid-rigid sum in a fixed order (no float atomics) the liquid and rigid-liquid steps are "
                "order-independent (same-seed repeats identical)."
            )
        else:
            p2g_mode = "none"

        # 2. Native-hierarchy preconditioner selection (the label selects the iteration-cap formula of the Gauss-Seidel
        #    route; the particle-count switch is KNOWN_ISSUES C2, kept until the opt-in V-cycle replaces it)
        if "mpm" in domains:
            if p.pressure_vcycle:
                mpm_solver = "colored_gs_vcycle"
                rationale["preconditioner.mpm"] = (
                    "Opt-in: projected colored Gauss-Seidel + contact-aware pressure V-cycle (2x2x2 aggregation of the "
                    "P0 strain cells, levels from the fluid extent) at every scale."
                )
            else:
                large = desc.num_particles >= 10_000 or p.priority == "high_fidelity"
                mpm_solver = "coarse_voxel_vcycle_pcg" if large else "colored_gs"
                rationale["preconditioner.mpm"] = (
                    "Coarse-Voxel 2-Level V-Cycle PCG exploits native 1^3->2^3 voxel hierarchy."
                    if mpm_solver == "coarse_voxel_vcycle_pcg"
                    else "Small grid -> local Colored GS smoother."
                )
        else:
            mpm_solver = "none"

        if "elastic" in domains or "cloth" in domains:
            use_sa = desc.max_aspect_ratio >= 3.0 or desc.stiffness_contrast >= 10.0 or p.priority == "high_fidelity"
            el_precond = "morton_sa_amg_gpu" if use_sa else "mas_rbm_gpu"
            sa_omega = 0.50 if use_sa else 0.0
            reuse_steps = 4 if p.priority == "realtime" else (2 if p.priority == "balanced" else 0)
            rationale["preconditioner.elastic"] = (
                f"PCA isotropic Morton + GPU SA-AMG (omega={sa_omega}) for high aspect/stiffness contrast."
                if use_sa
                else "PCA isotropic Morton + GPU 6-DOF RBM MAS preconditioner."
            )
        else:
            el_precond = "none"
            sa_omega = 0.0
            reuse_steps = 0

        if "rigid" in domains:
            if desc.num_dynamic_bodies >= 400:
                if desc.expected_max_contact_degree <= 2:
                    rigid_pgs = "parallel_global_jacobi"
                    rationale["preconditioner.rigid"] = (
                        f"N_bodies={desc.num_dynamic_bodies} >= 400 with sparse contact degree "
                        f"(d_max={desc.expected_max_contact_degree} <= 2, pf={desc.packing_fraction:.4f}) -> "
                        "low-launch global parallel Jacobi PGS (zero coloring overhead)."
                    )
                else:
                    rigid_pgs = "edge_colored_global_gs"
                    rationale["preconditioner.rigid"] = (
                        f"N_bodies={desc.num_dynamic_bodies} >= 400 exceeds SMEM staging -> "
                        "Edge-Colored omega=1.0 global parallel GS."
                    )
            else:
                rigid_pgs = "smem_tiled"
                rationale["preconditioner.rigid"] = "Fits in CUDA shared memory -> tiled SMEM Gauss-Seidel."
            rigid_det = bool(p.require_determinism or desc.num_worlds > 1)
        else:
            rigid_pgs = "none"
            rigid_det = False

        # World / island pruning: only batched rigid-only worlds under gravity without prescribed motion can come to
        # rest; high fidelity freezes whole quiet worlds only, otherwise quiet free-body islands freeze too.
        actuated = metadata is not None and (int(metadata.num_actuators) > 0 or bool(metadata.kinematic_bodies))
        if domains != {"rigid"} or desc.gravity_mag <= 0.0 or actuated or desc.num_worlds <= 1:
            pruning_mode = "off"
        elif p.priority == "high_fidelity":
            pruning_mode = "world"
        else:
            pruning_mode = "world_island"
        if pruning_mode != "off":
            rationale["preconditioner.pruning"] = (
                f"{desc.num_worlds} rigid worlds under gravity without prescribed motion -> deterministic "
                f"{'world' if pruning_mode == 'world' else 'world/island'} pruning of quiet bodies."
            )

        # 3. 3-Tier asynchronous coupling selection
        if len(domains) > 1:
            tier, tier_reason = select_coupling_tier(
                impedance_ratio_Z=desc.impedance_ratio_Z,
                interface_dofs=desc.interface_dofs,
                timescale_ratio_T=desc.timescale_ratio_T,
                is_nonsmooth=desc.has_nonsmooth_contact_or_plasticity,
                exact_schur_available=int(getattr(desc, "rigid_block_dofs", 0)) > 0,
            )
            rationale["coupling.tier"] = tier_reason
            init_M = int(min(8, max(1, 2 ** round(math.log2(max(1.0, desc.timescale_ratio_T))))))
            if p.priority == "realtime" and tier != "tier_c_local_schur":
                mpm_stride = 2 if "mpm" in domains else 1
            else:
                mpm_stride = 1
            extrap_beta = 0.5 if mpm_stride > 1 or init_M > 1 else 0.0
            robin_gain = 15.0 if tier == "tier_b_robin_anderson" else 0.0
            anderson_w = 6 if tier == "tier_b_robin_anderson" else 0
        else:
            tier = "none"
            init_M = 1
            mpm_stride = 1
            extrap_beta = 0.0
            robin_gain = 0.0
            anderson_w = 0

        # 4. Topology-driven dynamic buffer capacities (eliminating silent contact & row truncation!)
        if desc.expected_max_contact_degree <= 2:
            contact_max = max(
                256,
                int(math.ceil(1.5 * max(desc.estimated_contacts, desc.num_dynamic_bodies * 2 * desc.num_worlds))),
            )
        elif desc.contact_gap_m <= 0.005:
            # Tight physical detection gap (<= 5 mm): keep multi-world small stacks compact in SMEM
            # (with RuntimeGovernor dynamic resize fallback) while avoiding N>=1024 peak overflow.
            per_body_c = 8 if (desc.num_worlds >= 16 and desc.num_dynamic_bodies <= 32) else 24
            contact_max = max(
                256,
                int(math.ceil(1.5 * max(desc.estimated_contacts, desc.num_dynamic_bodies * per_body_c * desc.num_worlds))),
            )
        else:
            contact_max = max(
                4096,
                int(math.ceil(1.5 * max(desc.estimated_contacts, desc.num_dynamic_bodies * 24 * desc.num_worlds))),
            )
        # Each contact generates 3 constraint rows (1 normal + 2 friction tangents) per world
        per_world_contacts = max(64, int(math.ceil(contact_max / max(1, desc.num_worlds))))
        fb_max = max(256, min(786432, int(3 * per_world_contacts)))
        lazy_vdb = "mpm" in domains
        lazy_halo = 3 if p.priority == "realtime" else 2
        cfl_skip = 16 if p.priority == "realtime" else (8 if p.priority == "balanced" else 2)
        rationale["buffers"] = (
            f"Estimated {desc.estimated_contacts} contacts (d_max~{desc.expected_max_contact_degree}) "
            f"-> rigid_contact_max={contact_max}, CFL safe-skip={cfl_skip}."
        )

        # 5. Single-owner CUDA Graph ownership plan
        graph_own: dict[str, str] = {}
        if "rigid" in domains:
            graph_own["rigid"] = "recordable" if rigid_pgs != "none" else "dynamic"
        if "elastic" in domains or "cloth" in domains:
            graph_own["elastic"] = "recordable"
        if "mpm" in domains:
            graph_own["mpm"] = "dynamic"
        fast_modes = [v for k, v in graph_own.items() if k != "mpm"]
        graph_own["coordinator_fast_graph"] = (
            "enabled" if (fast_modes and all(m == "recordable" for m in fast_modes)) else "delegated_or_eager"
        )

        # 6. Backend routing (concrete solver stack owned by WillSimEngine)
        from .builders.routing import select_backend  # noqa: PLC0415

        backend = select_backend(desc, tier, metadata)

        return ExecutionPlan(
            discretization=DiscretizationPlan(
                elastic_element=el_elem,
                mpm_p2g_mode=p2g_mode,
            ),
            preconditioner=PreconditionerPlan(
                mpm_solver=mpm_solver,
                elastic_precond=el_precond,
                elastic_sa_omega=sa_omega,
                elastic_max_precond_reuse=reuse_steps,
                rigid_pgs_mode=rigid_pgs,
                rigid_deterministic_sort=rigid_det,
                world_pruning_mode=pruning_mode,
            ),
            coupling=CouplingPlan(
                tier=tier,
                initial_substeps_M=init_M,
                mpm_stride=mpm_stride,
                extrap_beta=extrap_beta,
                robin_impedance_gain=robin_gain,
                anderson_window=anderson_w,
            ),
            buffers=BufferPlan(
                rigid_contact_max=contact_max,
                free_body_constraint_max=fb_max,
                lazy_vdb_enabled=lazy_vdb,
                lazy_vdb_halo=lazy_halo,
                max_cfl_safe_skip=cfl_skip,
                allow_dynamic_resize=True,
            ),
            graph_ownership=graph_own,
            rationale=rationale,
            backend=backend,
        )
