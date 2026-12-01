# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dirty-check lazy NanoVDB topology cache and plain-sparse domain mask for SolverImplicitMPM."""

from __future__ import annotations

import math
import os
from typing import Any

import warp as wp


def compute_cfl_safe_skip(
    halo: int,
    voxel_size: float,
    v_max: float,
    dt: float,
    *,
    safety_margin: float = 0.5,
    max_skip: int = 16,
) -> int:
    """Compute conservative zero-sync skip count ``K_safe = floor((halo - margin) * dx / (v_max * dt))``.

    Guarantees that no particle moving at speed ``<= v_max`` can traverse the padded halo
    within ``K_safe`` consecutive steps, allowing the host-device dirty check to be skipped
    safely with zero synchronization.
    """
    eff_halo = float(halo) - float(safety_margin)
    if eff_halo <= 0.0 or voxel_size <= 0.0 or dt <= 0.0:
        return 0
    step_disp = max(float(v_max), 0.0) * float(dt)
    if step_disp <= 1.0e-12:
        return int(max_skip)
    k = int(math.floor((eff_halo * float(voxel_size)) / step_disp))
    return max(0, min(int(max_skip), k))


@wp.kernel
def max_active_speed_sq_kernel(
    velocities: wp.array[wp.vec3],
    flags: wp.array[wp.int32],
    out_max_v2: wp.array[float],
):
    """Compute maximum squared speed among active finite particles on GPU."""
    tid = wp.tid()
    if (flags[tid] & wp.int32(1)) == 0:
        return
    v = velocities[tid]
    if not wp.isfinite(v[0]) or not wp.isfinite(v[1]) or not wp.isfinite(v[2]):
        return
    v2 = wp.dot(v, v)
    wp.atomic_max(out_max_v2, 0, v2)


@wp.kernel
def check_particles_in_volume_kernel(
    vol_id: wp.uint64,
    positions: wp.array[wp.vec3],
    flags: wp.array[wp.int32],
    max_coord: float,
    dirty: wp.array[wp.int32],
):
    """Set ``dirty[0] = 1`` if any active in-domain particle's Q1 support leaves ``vol_id``."""
    tid = wp.tid()
    if (flags[tid] & wp.int32(1)) == 0:
        return
    p = positions[tid]
    if not wp.isfinite(p[0]) or not wp.isfinite(p[1]) or not wp.isfinite(p[2]):
        return
    if max_coord > 0.0 and (
        wp.abs(p[0]) > max_coord or wp.abs(p[1]) > max_coord or wp.abs(p[2]) > max_coord
    ):
        return
    ijk = wp.volume_world_to_index(vol_id, p)
    i0 = int(wp.floor(ijk[0]))
    j0 = int(wp.floor(ijk[1]))
    k0 = int(wp.floor(ijk[2]))
    if (
        wp.volume_lookup_index(vol_id, i0, j0, k0) < 0
        or wp.volume_lookup_index(vol_id, i0 + 1, j0, k0) < 0
        or wp.volume_lookup_index(vol_id, i0, j0 + 1, k0) < 0
        or wp.volume_lookup_index(vol_id, i0, j0, k0 + 1) < 0
        or wp.volume_lookup_index(vol_id, i0 - 1, j0, k0) < 0
        or wp.volume_lookup_index(vol_id, i0, j0 - 1, k0) < 0
        or wp.volume_lookup_index(vol_id, i0, j0, k0 - 1) < 0
    ):
        dirty[0] = 1


@wp.kernel
def build_bounded_particle_mask_kernel(
    positions: wp.array[wp.vec3],
    flags: wp.array[wp.int32],
    max_coord: float,
    out_mask: wp.array[wp.int32],
):
    """Mark active, finite, in-domain particles with 1 and escaped/inactive particles with 0."""
    tid = wp.tid()
    if (flags[tid] & wp.int32(1)) == 0:
        out_mask[tid] = 0
        return
    p = positions[tid]
    if not wp.isfinite(p[0]) or not wp.isfinite(p[1]) or not wp.isfinite(p[2]):
        out_mask[tid] = 0
        return
    if max_coord > 0.0 and (
        wp.abs(p[0]) > max_coord or wp.abs(p[1]) > max_coord or wp.abs(p[2]) > max_coord
    ):
        out_mask[tid] = 0
        return
    out_mask[tid] = 1


class LazyVDBCache:
    """Encapsulates dirty-check lazy NanoVDB topology caching and plain-sparse domain masking.

    When enabled on plain sparse MPM grids, checks on GPU whether all active in-domain particles
    and their Q1 stencils still reside inside the previous step's padded NanoVDB volume. On a
    cache hit, ``SolverImplicitMPM`` skips ``allocate_by_voxels``, function-space partition
    rebuilds, and strain-node coloring.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        halo: int = 2,
        domain_max_coord: float = 0.0,
        max_cfl_safe_skip: int = 16,
    ) -> None:
        env_enabled = os.environ.get("NEWTON_MPM_LAZY_VDB")
        if env_enabled is not None and env_enabled != "":
            enabled = env_enabled == "1"
        env_halo = os.environ.get("NEWTON_MPM_LAZY_HALO")
        if env_halo is not None and env_halo != "":
            halo = int(env_halo)
        env_max = os.environ.get("NEWTON_MPM_DOMAIN_MAX_COORD")
        if env_max is not None and env_max != "":
            domain_max_coord = float(env_max)

        self.enabled: bool = bool(enabled)
        self.halo: int = max(1, int(halo))
        self.domain_max_coord: float = float(domain_max_coord)
        self.max_cfl_safe_skip: int = max(0, int(max_cfl_safe_skip))

        self.hit: bool = False
        self.hits: int = 0
        self.misses: int = 0
        self.syncs_saved: int = 0
        self._safe_skip_remaining: int = 0

        self._dirty_dev: wp.array | None = None
        self._dirty_host: wp.array | None = None
        self._max_v2_dev: wp.array | None = None
        self._max_v2_host: wp.array | None = None
        self._volume: Any = None
        self._color_indices: wp.array | None = None
        self._color_offsets: wp.array | None = None

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def effective_padding(self, base_padding: int, *, sparse_plain: bool) -> int:
        if self.enabled and sparse_plain:
            return max(base_padding, self.halo)
        return base_padding

    def record_volume(self, volume: Any) -> None:
        self._volume = volume

    def invalidate(self) -> None:
        self.hit = False
        self._safe_skip_remaining = 0
        self._color_indices = None
        self._color_offsets = None

    def try_reuse_grid(
        self,
        cached_grid: Any,
        positions: wp.array,
        flags: wp.array,
        *,
        eligible: bool,
        velocities: wp.array | None = None,
        dt: float = 0.0,
        voxel_size: float = 0.0,
    ) -> bool:
        """Return True if ``cached_grid`` still covers all active in-domain particles.

        When ``velocities``, ``dt``, and ``voxel_size`` are supplied, uses a conservative
        CFL safe-skip window ``K_safe`` so host-device dirty checks are skipped entirely
        while particles remain provably inside the padded halo.
        """
        self.hit = False
        if (
            not self.enabled
            or not eligible
            or cached_grid is None
            or self._volume is None
            or positions.device.is_capturing
        ):
            if self.enabled:
                self.misses += 1
                self.invalidate()
            return False

        # Zero-sync fast path: still inside CFL-certified conservative halo window
        if self._safe_skip_remaining > 0:
            self._safe_skip_remaining -= 1
            self.hit = True
            self.hits += 1
            self.syncs_saved += 1
            return True

        if self._dirty_dev is None:
            self._dirty_dev = wp.zeros(1, dtype=wp.int32, device=positions.device)
            self._dirty_host = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=positions.device.is_cuda)
            self._max_v2_dev = wp.zeros(1, dtype=float, device=positions.device)
            self._max_v2_host = wp.zeros(1, dtype=float, device="cpu", pinned=positions.device.is_cuda)

        self._dirty_dev.zero_()
        wp.launch(
            check_particles_in_volume_kernel,
            dim=positions.shape[0],
            inputs=[self._volume.id, positions, flags, self.domain_max_coord, self._dirty_dev],
            device=positions.device,
        )
        measure_cfl = (
            self.max_cfl_safe_skip > 0
            and velocities is not None
            and velocities.shape[0] == flags.shape[0]
            and dt > 0.0
            and voxel_size > 0.0
        )
        if measure_cfl and self._max_v2_dev is not None and self._max_v2_host is not None:
            self._max_v2_dev.zero_()
            wp.launch(
                max_active_speed_sq_kernel,
                dim=velocities.shape[0],
                inputs=[velocities, flags, self._max_v2_dev],
                device=positions.device,
            )
            wp.copy(self._max_v2_host, self._max_v2_dev)

        wp.copy(self._dirty_host, self._dirty_dev)
        wp.synchronize_stream()
        if int(self._dirty_host.numpy()[0]) == 0:
            self.hit = True
            self.hits += 1
            if measure_cfl and self._max_v2_host is not None:
                v_max = math.sqrt(max(0.0, float(self._max_v2_host.numpy()[0])))
                # Conservative 0.5x safety factor on v_max margin for gravity/impulses during skip window
                k_safe = compute_cfl_safe_skip(
                    self.halo,
                    voxel_size,
                    max(v_max, 0.5 * 9.81 * dt * float(self.max_cfl_safe_skip)) * 1.25,
                    dt,
                    safety_margin=0.75,
                    max_skip=self.max_cfl_safe_skip,
                )
                # Leave 1 step for the check we just performed
                self._safe_skip_remaining = max(0, k_safe - 1)
            return True

        self.misses += 1
        self.invalidate()
        return False

    def build_domain_mask(
        self,
        positions: wp.array,
        flags: wp.array,
        existing_mask: wp.array | None,
    ) -> wp.array | None:
        """Build bounded particle mask when ``domain_max_coord > 0``."""
        if self.domain_max_coord <= 0.0:
            return None
        mask = existing_mask
        if mask is None or mask.shape != flags.shape:
            mask = wp.empty(shape=flags.shape, dtype=wp.int32, device=flags.device)
        wp.launch(
            build_bounded_particle_mask_kernel,
            dim=flags.shape[0],
            inputs=[positions, flags, self.domain_max_coord, mask],
            device=flags.device,
        )
        return mask

    def try_reuse_coloring(self, color_indices: wp.array, color_offsets: wp.array) -> bool:
        """Copy cached coloring arrays on a VDB cache hit; returns True if reused."""
        if (
            self.hit
            and self._color_indices is not None
            and self._color_offsets is not None
            and self._color_indices.shape == color_indices.shape
            and self._color_offsets.shape == color_offsets.shape
        ):
            wp.copy(color_indices, self._color_indices)
            wp.copy(color_offsets, self._color_offsets)
            return True
        return False

    def store_coloring(self, color_indices: wp.array, color_offsets: wp.array, *, eligible: bool) -> None:
        if self.enabled and eligible:
            self._color_indices = wp.clone(color_indices)
            self._color_offsets = wp.clone(color_offsets)
