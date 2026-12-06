# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage 3 (Layer 4): Closed-loop RuntimeGovernor monitoring 5 universal scalar signals.

Provides hysteresis-protected adaptation of multi-rate sub-cycling, lazy preconditioner
refactorization, dynamic buffer expansion, and coupling tier escalation without
per-step host stalls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .policy import ExecutionPlan

__all__ = [
    "RuntimeTelemetrySample",
    "GovernorAction",
    "RuntimeGovernor",
]


@dataclass
class RuntimeTelemetrySample:
    """The 5 universal physics/numerical telemetry scalars monitored at runtime."""

    step: int = 0
    max_contact_degree: int = 0
    active_contacts: int = 0
    contraction_rate: float = 0.0  # linear/nonlinear residual contraction rho_k
    hotspot_cfl_ratio: float = 0.0  # eta = max(v*H/L, pen/d_safe)
    interface_momentum_err: float = 0.0  # relative momentum residual across coupling window
    contact_buffer_occupancy: float = 0.0  # active_contacts / capacity in [0, 1+]
    max_body_speed_m_s: float = 0.0  # max rigid body speed over the window (dynamic CFL)
    min_feature_thickness_m: float = 0.0  # thinnest body / obstacle feature (dynamic CFL); 0 = unknown
    active_world_count: int = 0  # worlds with non-sleeping islands; 0 = unknown


@dataclass
class GovernorAction:
    """Closed-loop adjustment emitted by RuntimeGovernor for the upcoming window."""

    new_substeps_M: int
    refactor_preconditioner: bool = False
    resize_contact_buffer_to: int | None = None
    recommended_coupling_tier: str | None = None
    health_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RuntimeGovernor:
    """Hysteresis-stabilized closed-loop controller for multi-physics execution."""

    def __init__(
        self,
        plan: ExecutionPlan,
        *,
        conservation_tol: float = 1.0e-3,
        rho_refactor_threshold: float = 0.65,
        hotspot_up: float = 0.75,
        hotspot_down: float = 0.35,
        hysteresis_steps: int = 4,
        buffer_high_watermark: float = 0.80,
        min_M: int = 1,
        max_M: int = 8,
    ) -> None:
        self.plan = plan
        self.conservation_tol = float(conservation_tol)
        self.rho_refactor_threshold = float(rho_refactor_threshold)
        self.hotspot_up = float(hotspot_up)
        self.hotspot_down = float(hotspot_down)
        self.hysteresis_steps = max(1, int(hysteresis_steps))
        self.buffer_high_watermark = float(buffer_high_watermark)
        self.min_M = max(1, int(min_M))
        self.max_M = max(self.min_M, int(max_M))

        self.current_M: int = int(plan.coupling.initial_substeps_M)
        self.current_contact_cap: int = int(plan.buffers.rigid_contact_max)
        self.current_tier: str = str(plan.coupling.tier)
        self._low_hotspot_streak: int = 0
        self.signals_log: list[str] = []
        self.last_cfl_sample: RuntimeTelemetrySample | None = None
        self.cfl_substeps: int = 0

    def observe_cfl(self, sample: RuntimeTelemetrySample, substeps: int) -> None:
        """Record a frame's dynamic-CFL telemetry (max body speed, thinnest feature, hotspot ratio) and level."""
        self.last_cfl_sample = sample
        substeps = int(substeps)
        if self.cfl_substeps and substeps != self.cfl_substeps:
            self.signals_log.append("dynamic_cfl_refined" if substeps > self.cfl_substeps else "dynamic_cfl_relaxed")
        self.cfl_substeps = substeps

    def update(self, sample: RuntimeTelemetrySample) -> GovernorAction:
        """Process one amortized telemetry sample and emit safe closed-loop actions."""
        signals: list[str] = []

        # 1. Local CFL / hotspot-driven multi-rate M with hysteresis
        if sample.hotspot_cfl_ratio > self.hotspot_up:
            self.current_M = min(self.max_M, self.current_M * 2)
            self._low_hotspot_streak = 0
            signals.append("hotspot_substep_refined")
        elif sample.hotspot_cfl_ratio < self.hotspot_down:
            self._low_hotspot_streak += 1
            if self._low_hotspot_streak >= self.hysteresis_steps:
                self.current_M = max(self.min_M, self.current_M // 2)
                self._low_hotspot_streak = 0
        else:
            self._low_hotspot_streak = 0

        # 2. Contraction-rate-driven preconditioner refactor vs reuse
        refactor = sample.contraction_rate > self.rho_refactor_threshold
        if refactor:
            signals.append("precond_contraction_slow")

        # 3. Non-silent buffer watermark expansion (never silently drop contacts!)
        resize_to: int | None = None
        if sample.contact_buffer_occupancy >= self.buffer_high_watermark and self.plan.buffers.allow_dynamic_resize:
            target = max(int(self.current_contact_cap * 1.75), int(sample.active_contacts * 1.5) + 1024)
            self.current_contact_cap = target
            resize_to = target
            signals.append("contact_buffer_resized")

        # 4. Interface momentum conservation escalation
        rec_tier: str | None = None
        if sample.interface_momentum_err > self.conservation_tol and self.current_tier != "none":
            signals.append("interface_conservation_drift")
            if self.current_tier == "tier_a_explicit_substep":
                self.current_tier = "tier_b_robin_anderson"
                rec_tier = self.current_tier

        # 5. High contact-degree warning for dense 3D piles
        if sample.max_contact_degree >= 16 and self.plan.preconditioner.rigid_pgs_mode == "smem_tiled":
            signals.append("high_contact_degree_detected")

        self.signals_log.extend(signals)
        return GovernorAction(
            new_substeps_M=self.current_M,
            refactor_preconditioner=refactor,
            resize_contact_buffer_to=resize_to,
            recommended_coupling_tier=rec_tier,
            health_signals=signals,
        )
