# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage 4 (Layer 4): Structured AgentDiagnosticsContract for upstream AI Agent workflows.

Produces a clean, self-describing JSON diagnostic packet exposing:
  - ``scene_descriptor``: extracted dimensionless physical & topological invariants
  - ``chosen_plan`` & ``rationale``: why each discretization/preconditioner/tier was chosen
  - ``time_breakdown_ms``: orthogonal timing split (collision / P2G / coarse solve / coupling)
  - ``health_signals``: explicit attribution of numerical or geometric bottlenecks
  - ``actionable_knobs``: high-level semantic levers & modeling suggestions for Agents
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

from .introspector import SceneDescriptor
from .policy import ExecutionPlan

__all__ = [
    "TimeBreakdownMs",
    "AgentDiagnosticsReport",
    "AgentDiagnosticsContract",
]


@dataclass
class TimeBreakdownMs:
    collision_ms: float = 0.0
    p2g_transfer_ms: float = 0.0
    coarse_solve_ms: float = 0.0
    coupling_sync_ms: float = 0.0
    other_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.collision_ms + self.p2g_transfer_ms + self.coarse_solve_ms + self.coupling_sync_ms + self.other_ms

    def to_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["total_ms"] = round(self.total_ms, 4)
        return d


@dataclass
class AgentDiagnosticsReport:
    """Structured JSON-serializable report consumed by upstream AI Agents."""

    scene_descriptor: dict[str, Any]
    chosen_plan: dict[str, Any]
    time_breakdown_ms: dict[str, float]
    health_signals: list[str]
    metrics_summary: dict[str, float]
    actionable_knobs: dict[str, Any] = field(default_factory=dict)
    error_source: str = "none"
    """Failure attribution: "none" | "scene_or_param_error" | "solver_internal_error" | "unsupported_channel"."""
    error_detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


class AgentDiagnosticsContract:
    """Builds actionable, attributable diagnostic reports for Agent-in-the-loop physics."""

    @staticmethod
    def build_report(
        desc: SceneDescriptor,
        plan: ExecutionPlan,
        *,
        timing: TimeBreakdownMs | None = None,
        governor_signals: list[str] | None = None,
        metrics: dict[str, float] | None = None,
        error_source: str = "none",
        error_detail: dict[str, Any] | None = None,
    ) -> AgentDiagnosticsReport:
        t_brk = timing or TimeBreakdownMs()
        sigs = list(dict.fromkeys(governor_signals or []))
        met = dict(metrics or {})

        # Emit proactive geometric/physical attribution signals directly from SceneDescriptor
        if desc.impedance_ratio_Z >= 5.0 and "impedance_ratio_high" not in sigs:
            sigs.append("impedance_ratio_high")

        # Synthesize concrete high-level knobs & upstream modeling recommendations
        suggestions: list[str] = []
        if "precond_contraction_slow" in sigs:
            suggestions.append(
                "Slow solver contraction: raise priority='high_fidelity' to enable SA-AMG / deeper V-Cycle smoothing."
            )
        if "contact_buffer_resized" in sigs:
            suggestions.append(
                "Contact buffer crossed 80% watermark and auto-expanded; increase initial capacity for zero-allocation capture."
            )
        if "interface_conservation_drift" in sigs:
            suggestions.append(
                "Coupling momentum residual exceeded conservation_tol: tighten conservation_tol or reduce mpm_stride to 1."
            )

        knobs = {
            "priority_options": ["realtime", "balanced", "high_fidelity"],
            "require_determinism": "bool (per-world rigid contact sort; MPM transfers are order-independent at every scale)",
            "conservation_tol": "float (triggers Tier A -> Tier B/C escalation when exceeded)",
            "recommended_actions": suggestions,
        }

        return AgentDiagnosticsReport(
            scene_descriptor=desc.to_dict(),
            chosen_plan=plan.to_dict(),
            time_breakdown_ms=t_brk.to_dict(),
            health_signals=sigs,
            metrics_summary=met,
            actionable_knobs=knobs,
            error_source=str(error_source),
            error_detail=dict(error_detail or {}),
        )
