# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Layer 4: Topology- & Physics-Driven Adaptive Runtime and Agent Diagnostics Contract.

Provides a clean 4-stage pipeline decoupled from specific benchmark names:
  1. ``SceneIntrospector`` -> ``SceneDescriptor`` (dimensionless physics + topology invariants)
  2. ``PolicySynthesizer`` -> ``ExecutionPlan`` (immutable JSON-serializable execution plan incl. backend)
  3. ``RuntimeGovernor`` -> ``GovernorAction`` (5-scalar hysteresis closed-loop control)
  4. ``AgentDiagnosticsContract`` -> ``AgentDiagnosticsReport`` (Agent-actionable JSON report)

``WillSimEngine`` composes the four stages with the Layer 3 assemblers in ``builders``: it takes a
``newton.Model`` plus neutral ``ModelMetadata`` and a ``UserPreference``, and owns solver construction,
stepping, CUDA graphs and diagnostics. Importing this package does not import Warp.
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
from .engine import (
    PlannedScene,
    StepHooks,
    StepReport,
    WillSimEngine,
    continuum_clearance_gap_m,
    plan_scene,
    prepare_builder,
)
from .introspector import (
    SceneDescriptor,
    SceneIntrospector,
    estimate_packing_fraction,
    estimate_pca_aspect_ratio,
)
from .builders.mpm_builder import inflow_pool_box
from .exports import ExportOptions, ExportRecorder, FrameSample
from .metadata import (
    DeformableEntityMeta,
    FluidEntityMeta,
    JointMeta,
    ModelMetadata,
    PrimitiveMeta,
    SpringMeta,
)
from .snapshot import EngineSnapshot
from .validation import (
    ERROR_SOURCES,
    SceneValidationError,
    UnsupportedChannelError,
    ValidationIssue,
    validate_metadata,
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
    "ERROR_SOURCES",
    "AgentDiagnosticsContract",
    "AgentDiagnosticsReport",
    "BufferPlan",
    "CouplingPlan",
    "DeformableEntityMeta",
    "DiscretizationPlan",
    "EngineSnapshot",
    "ExecutionPlan",
    "ExportOptions",
    "ExportRecorder",
    "FluidEntityMeta",
    "FrameSample",
    "GovernorAction",
    "JointMeta",
    "ModelMetadata",
    "PlannedScene",
    "PolicySynthesizer",
    "PreconditionerPlan",
    "PrimitiveMeta",
    "PriorityMode",
    "RuntimeGovernor",
    "RuntimeTelemetrySample",
    "SceneDescriptor",
    "SceneIntrospector",
    "SceneValidationError",
    "SpringMeta",
    "StepHooks",
    "StepReport",
    "TimeBreakdownMs",
    "UnsupportedChannelError",
    "UserPreference",
    "ValidationIssue",
    "WillSimEngine",
    "continuum_clearance_gap_m",
    "estimate_packing_fraction",
    "estimate_pca_aspect_ratio",
    "inflow_pool_box",
    "plan_scene",
    "prepare_builder",
    "validate_metadata",
]
