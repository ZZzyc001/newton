# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Layer 3 assemblers used by :class:`newton.runtime.WillSimEngine`.

Submodules:

- ``legacy_calibration``: registry of ported numeric constants (provenance + retirement stage);
- ``routing``: Layer 2 backend routing from neutral metadata;
- ``rigid_builder``: ``SolverSteel`` / ``SolverMuJoCo`` + collision pipeline, explicit springs, contacts;
- ``elastic_builder``: ``SolverElasticOGC`` (incl. Tier C) and ``SolverVBD``;
- ``continuum_geometry``: continuum cavities, clearances and confined pistons from authored geometry;
- ``multirate``: B-invariant multi-rate coupling recipes (reference speed, added-mass ratios, time scales);
- ``mpm_builder``: ``SolverImplicitMPM`` configuration (pressure budget, wall push-back, density projection);
- ``coupled_builder``: ``SolverCoupledN`` stacks and the legacy cloth + continuum proxy route.

Recipes are pure Python/NumPy; ``instantiate_*`` functions import Warp / Newton lazily, so importing this
package never imports Warp.
"""

__all__ = [
    "continuum_geometry",
    "coupled_builder",
    "elastic_builder",
    "legacy_calibration",
    "mpm_builder",
    "multirate",
    "rigid_builder",
    "routing",
]
