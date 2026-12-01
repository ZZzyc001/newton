# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 (Layer 4): Pure physics- and topology-driven scene introspection.

Extracts dimensionless physical invariants and structural graph statistics from arbitrary
upstream models/arrays (USD, URDF, procedural meshes, Agent-generated scenes) with ZERO
dependency on scene names or benchmark identifiers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

__all__ = [
    "SceneDescriptor",
    "SceneIntrospector",
    "estimate_pca_aspect_ratio",
]


def estimate_pca_aspect_ratio(points: np.ndarray) -> tuple[float, float]:
    """Compute rotation-invariant geometric aspect ratio ``L / H`` and characteristic length.

    Uses principal-axis bounding extents of the 3D point cloud so slender beams, thin plates,
    and arbitrary oblique orientations are classified identically.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] != 3:
        return 1.0, 0.1
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    extents = np.sort(proj.max(axis=0) - proj.min(axis=0))  # ascending: [h_min, w_mid, L_max]
    L_max = max(float(extents[2]), 1.0e-9)
    # Use smallest non-degenerate thickness (2D shell has extents[0] == 0 -> use extents[1])
    h_ref = float(extents[0]) if extents[0] > 1.0e-7 * L_max else max(float(extents[1]), 1.0e-9)
    aspect = L_max / max(h_ref, 1.0e-9)
    return float(aspect), float(h_ref)


@dataclass(frozen=True)
class SceneDescriptor:
    """Dimensionless physical & topological summary of a simulation scene."""

    # Domains present (subset of {"rigid", "mpm", "elastic", "cloth"})
    domains_present: tuple[str, ...] = ("rigid",)
    # Geometry invariants
    max_aspect_ratio: float = 1.0
    min_clearance_to_voxel_ratio: float = 1.0  # < 0.5 signals sub-voxel thin gap
    char_length_m: float = 0.1
    # Material & coupling invariants
    stiffness_contrast: float = 1.0  # E_max / E_min
    max_poissons_ratio: float = 0.30
    impedance_ratio_Z: float = 0.0  # Z_slow / Z_fast
    timescale_ratio_T: float = 1.0  # tau_slow / tau_fast
    has_nonsmooth_contact_or_plasticity: bool = False
    # Topology & scale
    num_worlds: int = 1
    num_dynamic_bodies: int = 0
    num_articulations: int = 0
    max_joint_tree_depth: int = 0
    num_particles: int = 0
    num_elements: int = 0
    interface_dofs: int = 0
    expected_max_contact_degree: int = 4
    estimated_contacts: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["domains_present"] = list(self.domains_present)
        return d


class SceneIntrospector:
    """Extracts a ``SceneDescriptor`` purely from geometry, materials, and topology."""

    @staticmethod
    def inspect_arrays(
        *,
        domains_present: tuple[str, ...] = ("rigid",),
        deformable_verts: np.ndarray | None = None,
        youngs_moduli: list[float] | None = None,
        poissons_ratios: list[float] | None = None,
        body_masses: np.ndarray | None = None,
        fluid_density_kg_m3: float = 0.0,
        fluid_volume_m3: float = 0.0,
        voxel_size_m: float = 0.0,
        min_gap_m: float | None = None,
        slow_dt_s: float = 0.0,
        fast_dt_s: float = 0.0,
        num_worlds: int = 1,
        num_articulations: int = 0,
        max_joint_tree_depth: int = 0,
        num_particles: int = 0,
        num_elements: int = 0,
        interface_dofs: int | None = None,
        expected_max_contact_degree: int | None = None,
        has_nonsmooth_contact_or_plasticity: bool = False,
        barrier_stiffness_n_m: float = 0.0,
        support_stiffness_n_m: float = 0.0,
    ) -> SceneDescriptor:
        aspect, char_len = (
            estimate_pca_aspect_ratio(deformable_verts)
            if deformable_verts is not None
            else (1.0, 0.1)
        )

        # Stiffness contrast E_max / E_min
        moduli = [float(e) for e in (youngs_moduli or []) if e > 0.0]
        if len(moduli) >= 2:
            stiff_contrast = max(moduli) / max(min(moduli), 1.0e-12)
        else:
            stiff_contrast = 1.0

        max_nu = max((float(nu) for nu in (poissons_ratios or [0.30])), default=0.30)

        # Sub-voxel clearance ratio delta / dx
        if min_gap_m is not None and voxel_size_m > 0.0:
            clearance_ratio = float(min_gap_m) / float(voxel_size_m)
        else:
            clearance_ratio = 1.0

        masses = np.asarray(body_masses, dtype=np.float64) if body_masses is not None else np.zeros(0)
        dyn_masses = masses[masses > 0.0]
        n_dyn = int(len(dyn_masses))

        # Dimensionless impedance ratio Z = Z_slow / Z_fast
        Z_ratio = 0.0
        if barrier_stiffness_n_m > 0.0 and support_stiffness_n_m > 0.0:
            Z_ratio = max(Z_ratio, float(barrier_stiffness_n_m) / float(support_stiffness_n_m))
        if fluid_density_kg_m3 > 0.0 and fluid_volume_m3 > 0.0 and n_dyn > 0:
            m_fluid_displaced = float(fluid_density_kg_m3) * float(fluid_volume_m3)
            m_body_min = max(float(dyn_masses.min()), 1.0e-9)
            Z_ratio = max(Z_ratio, m_fluid_displaced / m_body_min)

        # Time-scale ratio T = tau_slow / tau_fast
        if slow_dt_s > 0.0 and fast_dt_s > 0.0:
            T_ratio = max(1.0, float(slow_dt_s) / float(fast_dt_s))
        else:
            T_ratio = 1.0

        # Topology-based contact & interface DOF estimates
        if expected_max_contact_degree is None:
            # Dense 3D packing grows toward ~16–24 contacts per body; sparse small scenes <= 8
            est_deg = 24 if n_dyn >= 256 else (12 if n_dyn >= 32 else 6)
        else:
            est_deg = max(1, int(expected_max_contact_degree))

        est_contacts = max(0, int(round(0.5 * n_dyn * est_deg * max(1, int(num_worlds)))))
        # In 3D box piles, each contacting face yields up to 4 manifold points
        if n_dyn >= 128:
            est_contacts = max(est_contacts, n_dyn * 75 * max(1, int(num_worlds)))

        n_iface = int(interface_dofs) if interface_dofs is not None else (n_dyn * 6 if len(domains_present) > 1 else 0)

        return SceneDescriptor(
            domains_present=tuple(dict.fromkeys(domains_present)),
            max_aspect_ratio=round(aspect, 4),
            min_clearance_to_voxel_ratio=round(clearance_ratio, 4),
            char_length_m=round(char_len, 5),
            stiffness_contrast=round(stiff_contrast, 4),
            max_poissons_ratio=round(max_nu, 4),
            impedance_ratio_Z=round(Z_ratio, 4),
            timescale_ratio_T=round(T_ratio, 4),
            has_nonsmooth_contact_or_plasticity=bool(has_nonsmooth_contact_or_plasticity),
            num_worlds=max(1, int(num_worlds)),
            num_dynamic_bodies=n_dyn,
            num_articulations=max(0, int(num_articulations)),
            max_joint_tree_depth=max(0, int(max_joint_tree_depth)),
            num_particles=max(0, int(num_particles)),
            num_elements=max(0, int(num_elements)),
            interface_dofs=max(0, n_iface),
            expected_max_contact_degree=est_deg,
            estimated_contacts=est_contacts,
        )

    @classmethod
    def inspect_model(cls, model: Any, **overrides: Any) -> SceneDescriptor:
        """Inspect a live ``newton.Model`` object directly."""
        domains: list[str] = []
        n_bodies = int(getattr(model, "body_count", 0) or 0)
        n_particles = int(getattr(model, "particle_count", 0) or 0)
        n_tets = int(getattr(model, "tet_count", 0) or 0)
        n_tris = int(getattr(model, "tri_count", 0) or 0)
        n_worlds = int(getattr(model, "world_count", 1) or 1)
        n_arts = int(getattr(model, "articulation_count", 0) or 0)

        if n_bodies > 0:
            domains.append("rigid")
        if n_particles > 0 and n_tets == 0 and n_tris == 0:
            domains.append("mpm")
        if n_tets > 0:
            domains.append("elastic")
        if n_tris > 0:
            domains.append("cloth")
        if not domains:
            domains.append("rigid")

        body_masses = None
        bm = getattr(model, "body_mass", None)
        if bm is not None and hasattr(bm, "numpy"):
            body_masses = bm.numpy()

        verts = None
        if (n_tets > 0 or n_tris > 0) and getattr(model, "particle_q", None) is not None:
            pq = model.particle_q
            if hasattr(pq, "numpy"):
                verts = pq.numpy()

        kwargs: dict[str, Any] = dict(
            domains_present=tuple(domains),
            deformable_verts=verts,
            body_masses=body_masses,
            num_worlds=n_worlds,
            num_articulations=n_arts,
            num_particles=n_particles,
            num_elements=n_tets + n_tris,
        )
        kwargs.update(overrides)
        return cls.inspect_arrays(**kwargs)
