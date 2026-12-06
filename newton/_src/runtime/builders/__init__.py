# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Layer 3 assemblers used by :class:`newton.runtime.WillSimEngine`.

Submodules:

- ``legacy_calibration``: registry of ported numeric constants (provenance + retirement stage);
- ``routing``: Layer 2 backend routing from neutral metadata;
- ``rigid_builder``: ``SolverSteel`` / ``SolverMuJoCo`` + collision pipeline, explicit springs, contacts;
- ``elastic_builder``: ``SolverElasticOGC`` (incl. Tier C) and ``SolverVBD``;
- ``seal_builder``: analytic sub-voxel vessel seals;
- ``mpm_builder``: ``SolverImplicitMPM`` configuration and post-step projection;
- ``coupled_builder``: ``SolverCoupledN`` stacks and the legacy cloth + continuum proxy route.

Recipes are pure Python/NumPy; ``instantiate_*`` functions import Warp / Newton lazily, so importing this
package never imports Warp.
"""

__all__ = [
    "coupled_builder",
    "elastic_builder",
    "legacy_calibration",
    "mpm_builder",
    "rigid_builder",
    "routing",
    "seal_builder",
]
