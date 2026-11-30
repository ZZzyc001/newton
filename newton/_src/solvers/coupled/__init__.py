# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental coupled-solver framework.

.. experimental::
"""

from .domain_adapters import (
    CouplingInterfaceV2,
    ElasticDomainAdapter,
    MPMDomainAdapter,
    RigidDomainAdapter,
)
from .interface import CouplingInterface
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
    "CouplingInterface",
    "CouplingInterfaceV2",
    "CouplingTelemetry",
    "ElasticDomainAdapter",
    "MPMDomainAdapter",
    "ModelView",
    "MultiRateConfig",
    "MultiRateScheduler",
    "RigidDomainAdapter",
    "SolverCoupled",
    "SolverCoupledADMM",
    "SolverCoupledN",
    "SolverCoupledProxy",
    "update_multirate_factor",
]
