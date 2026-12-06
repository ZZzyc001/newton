# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 (Layer 4): Pure physics- and topology-driven scene introspection.

Extracts dimensionless physical invariants and structural graph statistics from arbitrary
upstream models/arrays (USD, URDF, procedural meshes, Agent-generated scenes) with ZERO
dependency on scene names or benchmark identifiers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from .builders import legacy_calibration as LC

__all__ = [
    "SceneDescriptor",
    "SceneIntrospector",
    "deformable_geometry_points",
    "estimate_packing_fraction",
    "estimate_pca_aspect_ratio",
]


def estimate_packing_fraction(body_positions: np.ndarray, body_extents: np.ndarray) -> float:
    """Compute rotation- and name-agnostic solid volume fraction of dynamic bodies.

    Distinguishes dense 3D piles (``pf >= 0.05``) from sparse ballistic clouds
    (``pf < 0.02``) purely from body positions and characteristic extents.
    """
    pos = np.asarray(body_positions, dtype=np.float64)
    ext = np.asarray(body_extents, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] < 2 or pos.shape[1] != 3:
        return 0.25
    if ext.ndim == 1:
        ext = np.repeat(ext[:, None], 3, axis=1)
    if ext.shape != pos.shape:
        return 0.25
    ext_pos = np.maximum(ext, 1.0e-4)
    vol_solid = float(np.sum(np.prod(ext_pos, axis=1)))
    med_ext = np.median(ext_pos, axis=0)
    span = np.maximum(pos.max(axis=0) - pos.min(axis=0) + med_ext, med_ext)
    vol_bbox = float(np.prod(span))
    return float(np.clip(vol_solid / max(vol_bbox, 1.0e-12), 0.0, 1.0))


def estimate_pca_aspect_ratio(points: np.ndarray) -> tuple[float, float]:
    """Compute rotation-invariant geometric aspect ratio ``L / H`` and characteristic length.

    Uses principal-axis bounding extents of the 3D point cloud, with a 2D minimum-width
    sweep in the minor cross-section plane whenever the two smaller eigenvalues are nearly
    degenerate (e.g., square-section beams), so arbitrary rotations and repeated eigenvalues
    never artificially inflate ``H`` by ``sqrt(2)``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] != 3:
        return 1.0, 0.1
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    ext0 = float(proj[:, 0].max() - proj[:, 0].min())
    ext1 = float(proj[:, 1].max() - proj[:, 1].min())
    ext2 = float(proj[:, 2].max() - proj[:, 2].min())

    # If the two minor axes are nearly degenerate, sweep the cross-section plane to find true min width
    if eigvals[1] > 1.0e-12 and (eigvals[1] - eigvals[0]) <= 0.15 * eigvals[1]:
        u = proj[:, 0]
        v = proj[:, 1]
        best_min = min(ext0, ext1)
        for k in range(1, 18):
            th = (0.5 * np.pi) * (k / 18.0)
            c_th = float(np.cos(th))
            s_th = float(np.sin(th))
            p0 = c_th * u + s_th * v
            p1 = -s_th * u + c_th * v
            w0 = float(p0.max() - p0.min())
            w1 = float(p1.max() - p1.min())
            if w0 < best_min:
                best_min = w0
            if w1 < best_min:
                best_min = w1
        ext0 = best_min

    extents = np.sort(np.array([ext0, ext1, ext2], dtype=np.float64))
    L_max = max(float(extents[2]), 1.0e-9)
    # Use smallest non-degenerate thickness (2D shell has extents[0] == 0 -> use extents[1])
    h_ref = float(extents[0]) if extents[0] > 1.0e-7 * L_max else max(float(extents[1]), 1.0e-9)
    aspect = L_max / max(h_ref, 1.0e-9)
    return float(aspect), float(h_ref)


def deformable_geometry_points(metadata: Any) -> np.ndarray | None:
    """Representative bounding points of the highest-aspect-ratio deformable (authored geometry only)."""
    if not metadata.deformables:
        return None
    best_aspect = 0.0
    best_pts = None
    for df in metadata.deformables:
        p = df.params or {}
        if df.geometry == "box":
            sz = p.get("size_m")
            if sz is None:
                continue  # no authored size: geometry unknown at Layer 1
            lx, ly, lz = (
                (float(sz), float(sz), float(sz))
                if isinstance(sz, (int, float))
                else (float(sz[0]), float(sz[1]), float(sz[2]))
            )
            if min(lx, ly, lz) <= 0.0:
                continue
            hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
            pts = np.array(
                [[sx * hx, sy * hy, sz_i * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz_i in (-1.0, 1.0)],
                dtype=np.float64,
            )
            dims = sorted([lx, ly, lz])
            aspect = dims[2] / dims[0]
        elif df.geometry == "sphere":
            r = float(p.get("radius_m", 0.0))
            if r <= 0.0:
                continue
            pts = np.array(
                [[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]],
                dtype=np.float64,
            )
            aspect = 1.0
        elif df.geometry in ("sheet", "chain", "rod"):
            sz = p.get("size_m", [LC.DEFAULT_CLOTH_SIZE_M, LC.DEFAULT_CLOTH_SIZE_M])
            lx, ly = (float(sz), float(sz)) if isinstance(sz, (int, float)) else (float(sz[0]), float(sz[1]))
            hx, hy = 0.5 * lx, 0.5 * ly
            if min(lx, ly) <= 0.0:
                continue
            pts = np.array([[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]], dtype=np.float64)
            aspect = max(lx, ly) / min(lx, ly)
        else:
            continue
        if best_pts is None or aspect > best_aspect:
            best_aspect = aspect
            best_pts = pts
    return best_pts


@dataclass(frozen=True)
class SceneDescriptor:
    """Dimensionless physical & topological summary of a simulation scene."""

    # Domains present (subset of {"rigid", "mpm", "elastic", "cloth"})
    domains_present: tuple[str, ...] = ("rigid",)
    # Geometry invariants
    max_aspect_ratio: float = 1.0
    min_clearance_to_voxel_ratio: float = 0.0  # min_feature / (r_s dx); 0 < ratio <= 1 needs a seal (0: none)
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
    max_support_chain: int = 0  # bodies in the longest support chain (stack, pile layers or articulated path)
    chain_mass_ratio: float = 1.0  # heaviest / lightest body along that chain
    num_particles: int = 0
    num_elements: int = 0
    interface_dofs: int = 0
    expected_max_contact_degree: int = 4
    estimated_contacts: int = 0
    packing_fraction: float = 0.25
    gravity_mag: float = 9.81
    contact_gap_m: float = 0.1
    # Elastic / OGC invariants
    rigid_block_dofs: int = 0  # generalized coordinates of a rigid joint forest coupled monolithically (exact Schur)
    load_rotation_rad: float = 0.0  # largest load-induced rotation theta_L of the deformables
    step_rotation_rad: float = 0.0  # per-step rotation increment Delta = theta_L min(1, omega_1 h)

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
        body_positions: np.ndarray | None = None,
        body_extents: np.ndarray | None = None,
        packing_fraction: float | None = None,
        gravity_mag: float = 9.81,
        has_static_enclosure: bool = False,
        contact_gap_m: float | None = None,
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
        max_support_chain: int = 0,
        chain_mass_ratio: float = 1.0,
        rigid_block_dofs: int = 0,
        load_rotation_rad: float = 0.0,
        step_rotation_rad: float = 0.0,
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

        # Seal feature ratio min_feature / (r_s dx) (0 without a feature)
        if min_gap_m is not None and voxel_size_m > 0.0:
            clearance_ratio = float(min_gap_m) / float(voxel_size_m)
        else:
            clearance_ratio = 0.0

        masses = np.asarray(body_masses, dtype=np.float64) if body_masses is not None else np.zeros(0)
        dyn_masses = masses[masses > 0.0]
        n_dyn = int(len(dyn_masses))

        # Geometric packing fraction (defaults to conservative 0.25 when positions unavailable)
        if packing_fraction is not None:
            pf = float(np.clip(packing_fraction, 0.0, 1.0))
        elif body_positions is not None and body_extents is not None and len(body_positions) >= 2:
            pf = estimate_packing_fraction(body_positions, body_extents)
        else:
            pf = 0.25
        g_mag = max(0.0, float(gravity_mag))
        is_sparse_ballistic = pf < 0.02 and g_mag < 0.1 and not bool(has_static_enclosure)
        gap_eff = 0.1 if contact_gap_m is None else max(0.0, float(contact_gap_m))
        tight_contact_gap = contact_gap_m is not None and gap_eff <= 0.005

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

        # Topology-based contact & interface DOF estimates (strictly per-world n_dyn * num_worlds)
        if expected_max_contact_degree is None:
            if is_sparse_ballistic:
                est_deg = 2
            elif tight_contact_gap:
                # Touching-neighbor regime (gap <= 5 mm): max ~16 manifold contacts/body in 3D piles
                est_deg = 16 if n_dyn >= 32 else 8
            else:
                # Default wide speculative gap (~0.1 m) produces dense multi-layer neighbor cliques
                est_deg = 24 if n_dyn >= 256 else (12 if n_dyn >= 32 else 6)
        else:
            est_deg = max(1, int(expected_max_contact_degree))

        nw = max(1, int(num_worlds))
        est_contacts = max(0, int(round(0.5 * n_dyn * est_deg * nw)))
        if not is_sparse_ballistic:
            if tight_contact_gap:
                # Dense 3D piles peak near ~24 manifold contacts/body; small multi-world stacks
                # stay well within ~8 contacts/body (with RuntimeGovernor dynamic resize fallback).
                per_body_c = 8 if (nw >= 16 and n_dyn <= 32) else 24
                est_contacts = max(est_contacts, n_dyn * per_body_c * nw)
            else:
                if n_dyn >= 128:
                    est_contacts = max(est_contacts, n_dyn * 80 * nw)
                elif n_dyn >= 32:
                    est_contacts = max(est_contacts, n_dyn * 32 * nw)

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
            num_worlds=nw,
            num_dynamic_bodies=n_dyn,
            num_articulations=max(0, int(num_articulations)),
            max_joint_tree_depth=max(0, int(max_joint_tree_depth)),
            max_support_chain=max(0, int(max_support_chain)),
            chain_mass_ratio=round(max(1.0, float(chain_mass_ratio)), 4),
            num_particles=max(0, int(num_particles)),
            num_elements=max(0, int(num_elements)),
            interface_dofs=max(0, n_iface),
            expected_max_contact_degree=est_deg,
            estimated_contacts=est_contacts,
            packing_fraction=round(pf, 6),
            gravity_mag=round(g_mag, 4),
            contact_gap_m=round(gap_eff, 6),
            rigid_block_dofs=max(0, int(rigid_block_dofs)),
            load_rotation_rad=round(float(load_rotation_rad), 6),
            step_rotation_rad=round(float(step_rotation_rad), 6),
        )

    @classmethod
    def inspect(cls, metadata: Any, model: Any = None, preference: Any = None) -> SceneDescriptor:
        """Layer 1 entry point: descriptor from neutral ``ModelMetadata`` (no Warp required).

        Args:
            metadata: ``ModelMetadata`` of the scene; when ``None``, falls back to :meth:`inspect_model`.
            model: Optional ``newton.Model``; only consulted when ``metadata`` is ``None``.
            preference: ``UserPreference`` supplying the substep and resolution requests (defaults apply
                when ``None``).
        """
        if metadata is None:
            if model is None:
                raise ValueError("SceneIntrospector.inspect requires metadata or a model")
            return cls.inspect_model(model)
        from .builders import elastic_builder, mpm_builder, rigid_builder, rigid_conditioning, routing, seal_builder  # noqa: PLC0415
        from .policy import UserPreference  # noqa: PLC0415

        md = metadata
        pref = preference if preference is not None else UserPreference()
        eff_media = routing.effective_media(md)
        domains: list[str] = []
        has_dyn_rigid = any(not p.is_static for p in md.primitives)
        if "rigid" in eff_media or has_dyn_rigid:
            domains.append("rigid")
        if "fluid" in eff_media or "granular" in eff_media:
            domains.append("mpm")
        if "deformable" in eff_media:
            domains.append("elastic")
        if "cloth" in eff_media:
            domains.append("cloth")
        if not domains:
            domains.append("rigid")

        dyn = [p for p in md.primitives if not p.is_static]
        masses = np.array([max(p.resolved_mass_kg(), LC.INTROSPECT_MASS_FLOOR_KG) for p in dyn], dtype=np.float64)
        positions = (
            np.array([[float(p.pos[0]), float(p.pos[1]), float(p.pos[2])] for p in dyn], dtype=np.float64) if dyn else None
        )
        extents = np.array([p.char_extents() for p in dyn], dtype=np.float64) if dyn else None

        g_mag = md.gravity_magnitude
        has_static_enclosure = any(
            p.is_static and p.kind in ("open_box", "compound", "plane", "tri_ground", "box") for p in md.primitives
        )

        # Continuum invariants
        f_rho = 0.0
        f_vol = 0.0
        voxel_size = 0.0
        n_fluid_particles = 0
        for fl in md.fluids:
            f_rho = max(f_rho, float(fl.density_kg_m3))
            dx = max(float(fl.particle_spacing_m), LC.INTROSPECT_SPACING_FLOOR_M)
            voxel_size = max(voxel_size, LC.INTROSPECT_VOXEL_PER_SPACING * dx)
            bmin = fl.init_box_min
            bmax = fl.init_box_max
            vol_box = max(0.0, (bmax[0] - bmin[0]) * (bmax[1] - bmin[1]) * (bmax[2] - bmin[2]))
            f_vol += vol_box
            n_fluid_particles += int(round(vol_box / max(dx ** 3, LC.INTROSPECT_PARTICLE_VOLUME_FLOOR_M3)))
        if routing.uses_mpm_grid(md):
            voxel_size = float(mpm_builder.voxel_size_m(md, pref))

        min_gap = seal_builder.estimate_subvoxel_clearance_m(md, voxel_size)

        # Deformable invariants (authored geometry + material constants)
        def_verts = deformable_geometry_points(md)
        youngs = [float(df.youngs_modulus_pa) for df in md.deformables if float(df.youngs_modulus_pa) > 0.0]
        nus = [float(df.poissons_ratio) for df in md.deformables]
        support_k = max((float(j.stiffness) for j in md.joints if float(j.stiffness) > 0.0), default=0.0)

        # OGC route: rigid DOFs eliminated by the exact monolithic Schur complement (smooth interface)
        ogc_ok, n_q = routing.ogc_capability(md)
        rb_dofs = n_q if ogc_ok else 0
        barrier_k_n_m = 0.0
        if rb_dofs > 0 and support_k > 0.0:
            barrier_k_n_m = support_k * elastic_builder.contact_impedance_ratio(md, pref, rb_dofs)
        iface_dofs = rb_dofs if rb_dofs > 0 else None
        has_nonsmooth = False if rb_dofs > 0 else ("mpm" in domains or len(md.joints) > 0)
        theta_l, delta = elastic_builder.scene_rotation_estimate(md, pref) if (ogc_ok and md.deformables) else (0.0, 0.0)

        n_worlds = max(1, int(md.num_worlds))
        n_joints = len(md.joints)
        rigid_gap_m = rigid_builder.contact_gap_m(md, pref) if domains == ["rigid"] else None
        chain = rigid_conditioning.support_chain(md) if "rigid" in domains else None

        return cls.inspect_arrays(
            domains_present=tuple(domains),
            deformable_verts=def_verts,
            youngs_moduli=youngs or None,
            poissons_ratios=nus or None,
            body_masses=masses,
            body_positions=positions,
            body_extents=extents,
            gravity_mag=g_mag,
            has_static_enclosure=has_static_enclosure,
            contact_gap_m=rigid_gap_m,
            fluid_density_kg_m3=f_rho,
            fluid_volume_m3=f_vol,
            voxel_size_m=voxel_size * LC.SEAL_RESOLUTION_VOXELS,
            min_gap_m=min_gap,
            slow_dt_s=float(pref.substep_dt_s),
            fast_dt_s=float(pref.substep_dt_s),
            num_worlds=n_worlds,
            num_articulations=1 if n_joints > 0 else 0,
            max_joint_tree_depth=rigid_conditioning.joint_tree_depth(md),
            num_particles=n_fluid_particles,
            interface_dofs=iface_dofs,
            has_nonsmooth_contact_or_plasticity=has_nonsmooth,
            barrier_stiffness_n_m=barrier_k_n_m,
            support_stiffness_n_m=support_k,
            max_support_chain=int(chain["length"]) if chain is not None else 0,
            chain_mass_ratio=float(chain["mass_ratio"]) if chain is not None else 1.0,
            rigid_block_dofs=rb_dofs,
            load_rotation_rad=theta_l,
            step_rotation_rad=delta,
        )

    @classmethod
    def inspect_model(cls, model: Any, **overrides: Any) -> SceneDescriptor:
        """Inspect a live ``newton.Model`` object directly (no metadata available)."""
        domains: list[str] = []
        n_bodies = int(getattr(model, "body_count", 0) or 0)
        n_particles = int(getattr(model, "particle_count", 0) or 0)
        n_tets = int(getattr(model, "tet_count", 0) or 0)
        n_tris = int(getattr(model, "tri_count", 0) or 0)
        n_worlds = int(getattr(model, "world_count", 1) or 1)
        n_arts = int(getattr(model, "articulation_count", 0) or 0)

        # Continuum particles are those not referenced by any tet / tri element (they may coexist with cloth)
        n_element_particles = 0
        if n_particles > 0 and (n_tets > 0 or n_tris > 0):
            referenced: list[np.ndarray] = []
            for attr in ("tet_indices", "tri_indices"):
                arr = getattr(model, attr, None)
                if arr is not None and hasattr(arr, "numpy") and len(arr) > 0:
                    referenced.append(np.asarray(arr.numpy()).reshape(-1))
            n_element_particles = int(len(np.unique(np.concatenate(referenced)))) if referenced else n_particles

        if n_bodies > 0:
            domains.append("rigid")
        if n_particles > n_element_particles:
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
