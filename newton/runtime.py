# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Public API for Layer 4 Topology- and Physics-Driven Adaptive Runtime & Agent Contract."""

from ._src.runtime import (
    AgentDiagnosticsContract,
    AgentDiagnosticsReport,
    BufferPlan,
    CouplingPlan,
    DiscretizationPlan,
    ExecutionPlan,
    GovernorAction,
    PolicySynthesizer,
    PreconditionerPlan,
    PriorityMode,
    RuntimeGovernor,
    RuntimeTelemetrySample,
    SceneDescriptor,
    SceneIntrospector,
    TimeBreakdownMs,
    UserPreference,
    estimate_packing_fraction,
    estimate_pca_aspect_ratio,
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
