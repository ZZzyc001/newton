# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental coupled-solver framework.

``SolverCoupledN`` is the production multi-physics coordinator used by
:class:`newton.runtime.WillSimEngine` (rigid + continuum, rigid + cloth + continuum; single-world and batched).
``SolverCoupled``, ``SolverCoupledProxy`` and ``SolverCoupledADMM`` are the upstream coordinators and stay
available unchanged.

.. experimental::
"""

from .domain_adapters import (
    BatchedElasticDomainAdapter,
    CouplingInterfaceV2,
    ElasticDomainAdapter,
    GraphMode,
    MPMDomainAdapter,
    RigidDomainAdapter,
    infer_solver_graph_mode,
)
from .interface import CouplingInterface
from .interface_coupling import (
    CompactLocalSchurSolver,
    ConservativeImpulseWindow,
    CouplingTier,
    InterfaceAndersonAccelerator,
    InterfaceExchangeSummary,
    select_coupling_tier,
)
from .model_view import ModelView
from .multirate_scheduler import (
    CouplingTelemetry,
    MultiRateConfig,
    MultiRateScheduler,
    update_multirate_factor,
)
from .solver_coupled import SolverCoupled
from .solver_coupled_admm import SolverCoupledADMM
from .solver_coupled_n import SolverCoupledN
from .solver_coupled_proxy import SolverCoupledProxy

__all__ = [
    "BatchedElasticDomainAdapter",
    "CompactLocalSchurSolver",
    "ConservativeImpulseWindow",
    "CouplingInterface",
    "CouplingInterfaceV2",
    "CouplingTelemetry",
    "CouplingTier",
    "ElasticDomainAdapter",
    "GraphMode",
    "InterfaceAndersonAccelerator",
    "InterfaceExchangeSummary",
    "MPMDomainAdapter",
    "ModelView",
    "MultiRateConfig",
    "MultiRateScheduler",
    "RigidDomainAdapter",
    "SolverCoupled",
    "SolverCoupledADMM",
    "SolverCoupledN",
    "SolverCoupledProxy",
    "infer_solver_graph_mode",
    "select_coupling_tier",
    "update_multirate_factor",
]
