# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Matrix-Free Implicit Elastic & Cloth Solver with Stiff-GIPC MAS Preconditioner & OGC."""

from .coarse_space_gpu import GPUCoarseSpace, build_rbm_basis_cpu
from .geometric_morton import build_geometric_morton_hierarchy_cpu, morton3d_codes_cpu
from .hex8_sri import (
    build_hex_box_cpu,
    edges_from_hexes,
    precompute_hex8_frames_cpu,
    precompute_hex8_sri_shape_grads_cpu,
)
from .mas_preconditioner import (
    MASLevelCPU,
    MASPreconditionerGPU,
    build_mas_hierarchy_cpu,
    edges_from_tets,
    edges_from_tris,
)
from .ogc_contact import OGCContactConfig, eval_ogc_cubic_barrier_cpu
from .rigid_block import RigidBlockBody, build_rigid_block_spec
from .solver_elastic_ogc import (
    ElasticOGCConfig,
    SolverElasticOGC,
    build_cloth_hinges_cpu,
    build_unique_edges_cpu,
)

__all__ = [
    "ElasticOGCConfig",
    "GPUCoarseSpace",
    "MASLevelCPU",
    "MASPreconditionerGPU",
    "OGCContactConfig",
    "RigidBlockBody",
    "SolverElasticOGC",
    "build_cloth_hinges_cpu",
    "build_hex_box_cpu",
    "build_mas_hierarchy_cpu",
    "build_rbm_basis_cpu",
    "build_rigid_block_spec",
    "build_unique_edges_cpu",
    "edges_from_hexes",
    "edges_from_tets",
    "edges_from_tris",
    "eval_ogc_cubic_barrier_cpu",
    "precompute_hex8_frames_cpu",
    "precompute_hex8_sri_shape_grads_cpu",
]
