# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python multi-rate scheduler, configuration, and telemetry for SolverCoupledN.

Kept free of GPU/Warp imports so scheduling logic is fast and trivial to unit-test on CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass
class MultiRateConfig:
    """Configuration for SolverCoupledN multi-rate scheduling and added-mass stabilization."""

    initial_substeps: int = 2
    min_substeps: int = 1
    max_substeps: int = 8
    dynamic_multirate: bool = True
    hotspot_up_threshold: float = 0.75
    hotspot_down_threshold: float = 0.35
    hysteresis_steps: int = 4
    char_length_m: float = 0.05
    # Added-mass Schur/Aitken relaxation factor omega in (0, 1]
    added_mass_omega: float = 0.65
    # Optional per-body max linear acceleration clamp [m/s^2] for coupling impulse safety (0 = disabled)
    max_coupling_accel: float = 0.0
    # Macro-step stride for slow continuum domains (mpm_stride=2 runs MPM once every 2 calls with H=2*dt)
    mpm_stride: int = 1
    # Enable pre-captured CUDA Graph replay per sub-cycle factor M for fast domains
    enable_fast_graph: bool = False
    # Layer 3 coupling tier ("auto" | "tier_a_explicit_substep" | "tier_b_robin_anderson" | "tier_c_local_schur")
    coupling_tier: str = "auto"
    # Dimensionless physical invariants for automatic Layer 3 tier routing (select_coupling_tier)
    impedance_ratio_Z: float = 0.0
    interface_dofs: int = 0
    timescale_ratio_T: float = 1.0
    is_nonsmooth: bool = True
    # Centered 2nd-order zero-mean wrench extrapolation factor in [0, 1] (0 = zero-order hold)
    extrap_beta: float = 0.5
    # Local Robin impedance damping gain [1/s] stabilizing fast sub-steps under added mass (0 = off)
    robin_impedance_gain: float = 0.0
    # Matrix-free IQN-ILS Anderson history window & safeguards for Tier B interface coupling
    anderson_window: int = 6
    anderson_ridge: float = 1.0e-4
    anderson_max_step_ratio: float = 2.0
    # Optional conservation telemetry
    audit_conservation: bool = False
    # Tri-media particle slice isolation & deformable-MPM coupling parameters
    cloth_particle_count: int = 0
    fluid_particle_start: int = 0
    # Explicit global indices of the deformable (cloth) vertices coupled to the slow continuum, in any layout
    # (e.g. interleaved worlds ``w * particles_per_world + local``). ``None``: the prefix ``[0, cloth_particle_count)``.
    deformable_particle_ids: Sequence[int] | None = None
    particle_coupling_omega: float = 0.50
    # Continuum mass per coupled deformable vertex [kg] (vertex kinematic in the continuum solve). Positive: per-vertex
    # relaxation m_N / (m_N + share) at the centre of the stable range, m_N = vertex mass + h^2 / 4 * normal Hessian
    # of its active support contacts; zero: the scalar particle_coupling_omega
    particle_fluid_share_kg: float = 0.0
    max_particle_coupling_accel: float = 0.0
    # Lagged-velocity rewind flags (disable on constrained/cloth-supported interfaces to avoid
    # phantom velocity amplification when m_fluid >> m_cloth or elastic/contact forces cancel F_eff)
    rewind_bodies: bool = True
    rewind_particles: bool = False
    # In-step rigid coupling: the slow (MPM) window starts from the body velocity advanced by the previous window's
    # non-fluid acceleration (gravity, springs, joints, contacts of the fast domain), so the implicit MPM solve meets the
    # body's whole motion and its impulse carries the added-mass reaction to it; the impulse is then applied unrelaxed,
    # without cross-step history (no Anderson, no Robin) and without host synchronization
    external_predictor: bool = False


@dataclass
class CouplingTelemetry:
    """Runtime telemetry collected by SolverCoupledN."""

    macro_steps: int = 0
    mpm_steps: int = 0
    rigid_substeps: int = 0
    elastic_substeps: int = 0
    current_M: int = 1
    active_tier: str = "tier_a_explicit_substep"
    tier_reason: str = ""
    anderson_updates: int = 0
    m_history: list[int] = field(default_factory=list)
    hotspot_history: list[float] = field(default_factory=list)
    max_linear_impulse_err: float = 0.0
    max_angular_impulse_err: float = 0.0
    interface_residual: float = 0.0
    fast_graph_captures: int = 0
    fast_graph_hits: int = 0


def update_multirate_factor(
    current_M: int,
    hotspot_ratio: float,
    low_streak: int,
    cfg: MultiRateConfig,
) -> tuple[int, int]:
    """OGC/Hotspot-driven multi-rate sub-cycling scheduler with hysteresis.

    Returns ``(new_M, new_low_streak)``.
    """
    if not cfg.dynamic_multirate:
        return current_M, 0
    if hotspot_ratio > cfg.hotspot_up_threshold:
        return min(cfg.max_substeps, current_M * 2), 0
    if hotspot_ratio < cfg.hotspot_down_threshold:
        new_streak = low_streak + 1
        if new_streak >= cfg.hysteresis_steps:
            return max(cfg.min_substeps, current_M // 2), 0
        return current_M, new_streak
    return current_M, 0


class MultiRateScheduler:
    """Stateful multi-rate scheduler tracking sub-cycle factor ``M`` and slow-domain stride."""

    def __init__(self, config: MultiRateConfig) -> None:
        self.config = config
        self.telemetry = CouplingTelemetry(current_M=int(config.initial_substeps))
        self._low_streak: int = 0
        self._step_counter: int = 0

    @property
    def current_M(self) -> int:
        return self.telemetry.current_M

    def reset(self) -> None:
        self._low_streak = 0
        self._step_counter = 0
        self.telemetry.current_M = int(self.config.initial_substeps)

    def should_run_slow_domain(self) -> tuple[bool, int]:
        """Return ``(run_slow_now, stride)`` and advance the macro-step counter."""
        stride = max(1, int(self.config.mpm_stride))
        run_now = (self._step_counter % stride) == 0
        self._step_counter += 1
        return run_now, stride

    def observe_hotspot(self, eta: float) -> int:
        """Update sub-cycling factor ``M`` from measured hotspot ratio ``eta``."""
        new_M, self._low_streak = update_multirate_factor(
            self.telemetry.current_M, eta, self._low_streak, self.config
        )
        self.telemetry.current_M = new_M
        self.telemetry.m_history.append(new_M)
        self.telemetry.hotspot_history.append(round(float(eta), 4))
        return new_M
