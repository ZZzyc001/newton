# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Layer 4: Topology- & Physics-Driven Adaptive Runtime and Agent Diagnostics Contract.

Provides a clean 4-stage pipeline decoupled from specific benchmark names:
  1. ``SceneIntrospector`` -> ``SceneDescriptor`` (dimensionless physics + topology invariants)
  2. ``PolicySynthesizer`` -> ``ExecutionPlan`` (immutable JSON-serializable execution plan)
  3. ``RuntimeGovernor`` -> ``GovernorAction`` (5-scalar hysteresis closed-loop control)
  4. ``AgentDiagnosticsContract`` -> ``AgentDiagnosticsReport`` (Agent-actionable JSON report)
"""

from .diagnostics import (
    AgentDiagnosticsContract,
    AgentDiagnosticsReport,
    TimeBreakdownMs,
)
from .governor import (
    GovernorAction,
    RuntimeGovernor,
    RuntimeTelemetrySample,
)
from .introspector import (
    SceneDescriptor,
    SceneIntrospector,
    estimate_packing_fraction,
    estimate_pca_aspect_ratio,
)
from .policy import (
    BufferPlan,
    CouplingPlan,
    DiscretizationPlan,
    ExecutionPlan,
    PolicySynthesizer,
    PreconditionerPlan,
    PriorityMode,
    UserPreference,
)

__all__ = [
    "AgentDiagnosticsContract",
    "AgentDiagnosticsReport",
    "BufferPlan",
    "CouplingPlan",
    "DiscretizationPlan",
    "ExecutionPlan",
    "GovernorAction",
    "PolicySynthesizer",
    "PreconditionerPlan",
    "PriorityMode",
    "RuntimeGovernor",
    "RuntimeTelemetrySample",
    "SceneDescriptor",
    "SceneIntrospector",
    "TimeBreakdownMs",
    "UserPreference",
    "estimate_packing_fraction",
    "estimate_pca_aspect_ratio",
]
