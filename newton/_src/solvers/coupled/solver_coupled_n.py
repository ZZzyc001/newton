# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy, multi-rate, momentum-conserving multiphysics coordinator (SolverCoupledN)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .domain_adapters import (
    CouplingInterfaceV2,
    ElasticDomainAdapter,
    MPMDomainAdapter,
    RigidDomainAdapter,
    _ParticleSliceStateView,
)
from .interface_coupling import (
    ConservativeImpulseWindow,
    InterfaceAndersonAccelerator,
    select_coupling_tier,
)
from .multirate_scheduler import (
    CouplingTelemetry,
    MultiRateConfig,
    MultiRateScheduler,
    update_multirate_factor,
)

__all__ = [
    "CouplingInterfaceV2",
    "CouplingTelemetry",
    "MultiRateConfig",
    "MultiRateScheduler",
    "SolverCoupledN",
    "update_multirate_factor",
]


class SolverCoupledN:
    """Thin, domain-agnostic coordinator for zero-copy multi-rate multiphysics coupling.

    Accepts either explicit ``slow_domains`` / ``fast_domains`` implementing
    :class:`CouplingInterfaceV2`, or convenience ``mpm_solver`` / ``rigid_solver`` /
    ``elastic_solver`` keyword arguments.

    Integrates Layer 3 dimensionless 3-tier coupling:
      - ``select_coupling_tier`` routing from ``(Z, n_gamma, T, is_nonsmooth)``
      - Tier B local Robin impedance stabilization + matrix-free IQN-ILS Anderson
        acceleration (``InterfaceAndersonAccelerator``) for high added-mass ratios
      - Centered 2nd-order zero-mean impulse extrapolation and conservation auditing
    """

    @staticmethod
    def resolve_coupling_tier(
        config: MultiRateConfig,
        n_dyn_bodies: int = 0,
    ) -> tuple[str, str]:
        """Resolve active Layer 3 coupling tier purely from config invariants (CPU-safe)."""
        req = str(getattr(config, "coupling_tier", "auto") or "auto").strip().lower()
        if req != "auto":
            return req, "explicit config override"
        n_gamma = int(config.interface_dofs) if int(config.interface_dofs) > 0 else max(0, int(n_dyn_bodies) * 6)
        return select_coupling_tier(
            impedance_ratio_Z=float(config.impedance_ratio_Z),
            interface_dofs=n_gamma,
            timescale_ratio_T=float(config.timescale_ratio_T),
            is_nonsmooth=bool(config.is_nonsmooth),
        )

    def __init__(
        self,
        model: Any,
        *,
        rigid_solver: Any | None = None,
        mpm_solver: Any | None = None,
        elastic_solver: Any | None = None,
        slow_domains: list[CouplingInterfaceV2] | None = None,
        fast_domains: list[CouplingInterfaceV2] | None = None,
        rigid_collision_pipeline: Any | None = None,
        config: MultiRateConfig | None = None,
    ) -> None:
        import warp as wp

        self.model = model
        self.device = model.device
        self.rigid_solver = rigid_solver
        self.mpm_solver = mpm_solver
        self.elastic_solver = elastic_solver
        self.rigid_collision_pipeline = rigid_collision_pipeline
        self.config = config or MultiRateConfig()
        self.scheduler = MultiRateScheduler(self.config)
        self.telemetry = self.scheduler.telemetry

        # Build modular domain lists (supports arbitrary N domains)
        self.slow_domains: list[Any] = list(slow_domains or [])
        if mpm_solver is not None:
            self.slow_domains.append(
                MPMDomainAdapter(
                    mpm_solver,
                    fluid_particle_start=int(self.config.fluid_particle_start),
                )
            )

        self.fast_domains: list[Any] = list(fast_domains or [])
        if rigid_solver is not None:
            self.fast_domains.append(RigidDomainAdapter(rigid_solver))
        if elastic_solver is not None:
            self.fast_domains.append(
                ElasticDomainAdapter(
                    elastic_solver,
                    particle_count_limit=(
                        int(self.config.cloth_particle_count)
                        if int(self.config.cloth_particle_count) > 0
                        else None
                    ),
                )
            )

        # Deformable/cloth particle coupling buffers (zero per-step allocation). The coupled vertices are an explicit
        # index set (any layout, e.g. B interleaved worlds); ``_n_cloth`` is the prefix extent covering all of them.
        n_total_p = int(getattr(model, "particle_count", 0) or 0)
        cfg_ids = self.config.deformable_particle_ids
        if cfg_ids is not None:
            ids_np = np.asarray(list(cfg_ids), dtype=np.int64).reshape(-1)
            ids_np = ids_np[(ids_np >= 0) & (ids_np < n_total_p)]
        else:
            cfg_cloth = max(0, int(self.config.cloth_particle_count))
            ids_np = np.arange(min(cfg_cloth, n_total_p), dtype=np.int64)
        self._n_cloth_ids = int(ids_np.shape[0])
        self._n_cloth = int(ids_np.max()) + 1 if self._n_cloth_ids > 0 else 0
        self._cloth_ids = (
            wp.array(ids_np.astype(np.int32), dtype=wp.int32, device=self.device) if self._n_cloth_ids > 0 else None
        )
        self._collide_particle_limit: int | None = (
            self._n_cloth
            if (
                self._n_cloth > 0
                and any(getattr(d, "particle_count_limit", None) is not None for d in self.fast_domains)
            )
            else None
        )
        if self._n_cloth > 0:
            self._raw_particle_f = wp.zeros(self._n_cloth, dtype=wp.vec3, device=self.device)
            self._eff_particle_f = wp.zeros(self._n_cloth, dtype=wp.vec3, device=self.device)
            self._saved_ext_particle_f = wp.zeros(self._n_cloth, dtype=wp.vec3, device=self.device)
            # Normal stiffness of the active support contacts per vertex (per-vertex relaxation, see
            # relax_and_apply_particle_force_kernel)
            self._support_ke = wp.zeros(self._n_cloth, dtype=float, device=self.device)
        else:
            self._raw_particle_f = None
            self._eff_particle_f = None
            self._saved_ext_particle_f = None
            self._support_ke = None

        # Persistent device buffers (allocated ONCE — zero per-step allocation)
        n_bodies = int(getattr(model, "body_count", 0) or 0)
        self._dyn_body_indices = np.zeros(0, dtype=np.int64)
        self._dyn_body_masses = np.zeros(0, dtype=np.float64)
        if n_bodies > 0:
            self._raw_body_wrench = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._eff_body_wrench = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._prev_eff_body_wrench = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._ref_body_qd = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._saved_ext_body_f = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            inv_m_wp = getattr(model, "body_inv_mass", None)
            m_wp = getattr(model, "body_mass", None)
            if inv_m_wp is not None and hasattr(inv_m_wp, "numpy"):
                inv_m_np = np.asarray(inv_m_wp.numpy(), dtype=np.float64)
                dyn_idx = np.nonzero(inv_m_np > 0.0)[0].astype(np.int64)
                self._dyn_body_indices = dyn_idx
                if m_wp is not None and hasattr(m_wp, "numpy"):
                    self._dyn_body_masses = np.asarray(m_wp.numpy(), dtype=np.float64)[dyn_idx]
                else:
                    self._dyn_body_masses = 1.0 / np.maximum(inv_m_np[dyn_idx], 1.0e-12)
        else:
            self._raw_body_wrench = None
            self._eff_body_wrench = None
            self._prev_eff_body_wrench = None
            self._ref_body_qd = None
            self._saved_ext_body_f = None

        # Layer 3 dimensionless coupling tier selection (select_coupling_tier)
        self.active_tier, self.tier_reason = self.resolve_coupling_tier(
            self.config, n_dyn_bodies=int(len(self._dyn_body_indices))
        )
        self.telemetry.active_tier = self.active_tier
        self.telemetry.tier_reason = self.tier_reason

        # In-step coupling (external predictor): the window's implicit impulse is final, no cross-step history
        self._external_predictor = bool(self.config.external_predictor) and n_bodies > 0
        self._ext_accel = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device) if self._external_predictor else None
        self._window_body_qd = (
            wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device) if self._external_predictor else None
        )

        # Tier B Robin impedance gain (respect explicit config; activate safe default on Tier B)
        if self._external_predictor:
            self._base_robin_gain = 0.0
        elif float(self.config.robin_impedance_gain) > 0.0:
            self._base_robin_gain = float(self.config.robin_impedance_gain)
        elif self.active_tier == "tier_b_robin_anderson":
            self._base_robin_gain = 15.0
        else:
            self._base_robin_gain = 0.0

        # Tier B matrix-free IQN-ILS Anderson accelerator on compact rigid interface DOFs
        n_gamma = int(len(self._dyn_body_indices)) * 6
        if (
            self.active_tier == "tier_b_robin_anderson"
            and not self._external_predictor
            and int(self.config.anderson_window) > 0
            and 0 < n_gamma <= 256
        ):
            self._anderson: InterfaceAndersonAccelerator | None = InterfaceAndersonAccelerator(
                window=int(self.config.anderson_window),
                omega0=float(self.config.added_mass_omega),
                ridge=float(self.config.anderson_ridge),
            )
        else:
            self._anderson = None

        # Optional momentum-conservation auditor
        if bool(self.config.audit_conservation) and n_gamma > 0:
            self._impulse_window: ConservativeImpulseWindow | None = ConservativeImpulseWindow(
                n_dofs=n_gamma,
                extrap_beta=float(self.config.extrap_beta),
            )
        else:
            self._impulse_window = None

        self._hotspot_dev = wp.zeros(1, dtype=float, device=self.device)
        self._hotspot_host = wp.zeros(1, dtype=float, device="cpu", pinned=self.device.is_cuda)

        # Two ping-pong scratch states for alias-free multi-rate fast sub-cycles
        self._sub_state_a = model.state()
        self._sub_state_b = model.state()
        for dom in self.slow_domains:
            dom.enrich_state(self._sub_state_a)
            dom.enrich_state(self._sub_state_b)

        if rigid_collision_pipeline is not None and hasattr(rigid_collision_pipeline, "contacts"):
            self._sub_contacts = rigid_collision_pipeline.contacts()
        else:
            self._sub_contacts = None

        # Pre-captured CUDA Graph Pool keyed by (M, round(H, 8), id(state_in), id(state_out))
        self._fast_graph_pool: dict[tuple[int, float, int, int], Any] = {}

    def resolve_graph_ownership(self) -> dict[str, str]:
        """Resolve single-owner CUDA Graph execution plan across all registered domains."""
        domain_modes: dict[str, str] = {}
        for dom in self.slow_domains + self.fast_domains:
            domain_modes[str(getattr(dom, "name", dom.domain_kind))] = str(
                getattr(dom, "graph_mode", "dynamic")
            )
        fast_recordable = bool(self.fast_domains) and all(
            getattr(dom, "graph_mode", "dynamic") == "recordable" for dom in self.fast_domains
        )
        domain_modes["coordinator_fast_graph"] = (
            "enabled" if (self.config.enable_fast_graph and fast_recordable) else "delegated_or_eager"
        )
        return domain_modes

    def enrich_state(self, state: Any) -> None:
        for dom in self.slow_domains:
            dom.enrich_state(state)

    def reset_coupling_state(self) -> None:
        if self._raw_body_wrench is not None:
            self._raw_body_wrench.zero_()
        if self._eff_body_wrench is not None:
            self._eff_body_wrench.zero_()
        if self._prev_eff_body_wrench is not None:
            self._prev_eff_body_wrench.zero_()
        if self._ref_body_qd is not None:
            self._ref_body_qd.zero_()
        if self._raw_particle_f is not None:
            self._raw_particle_f.zero_()
        if self._eff_particle_f is not None:
            self._eff_particle_f.zero_()
        self._hotspot_dev.zero_()
        if self._anderson is not None:
            self._anderson.reset()
        if self._impulse_window is not None:
            self._impulse_window.reset()
        self.scheduler.reset()

    def _rewind_particles(self, state_in: Any, scale_dt: float) -> bool:
        import warp as wp
        from .coupled_n_kernels import rewind_restore_particle_qd_kernel

        if (
            self._n_cloth_ids <= 0
            or self._eff_particle_f is None
            or state_in.particle_qd is None
            or getattr(self.model, "particle_inv_mass", None) is None
        ):
            return False
        wp.launch(
            rewind_restore_particle_qd_kernel,
            dim=self._n_cloth_ids,
            inputs=[
                self._cloth_ids,
                float(scale_dt),
                self._eff_particle_f,
                self.model.particle_inv_mass,
                state_in.particle_qd,
            ],
            device=self.device,
        )
        return True

    def _support_contact_sources(self, state_in: Any) -> list[tuple]:
        """Rigid-soft contact sets of the fast domains, as ``(contacts, model, particle_q, body_q, n_per_world,
        particles_per_world)`` in their own particle numbering (last fast step)."""
        sources = []
        for dom in self.fast_domains:
            src = dom.support_contact_source() if hasattr(dom, "support_contact_source") else None
            prefix_view = getattr(dom, "particle_count_limit", None) is not None
            if src is None and prefix_view and self._sub_contacts is not None:
                # Prefix view of the coupled model: contacts of the coordinator's collision pipeline, model numbering
                n_p = int(getattr(self.model, "particle_count", 0) or 0)
                src = (self._sub_contacts, self.model, state_in.particle_q, state_in.body_q, max(1, n_p), max(1, n_p))
            if src is not None:
                sources.append(src)
        return sources

    def _accumulate_support_stiffness(self, state_in: Any) -> None:
        """Per-vertex normal stiffness of the active support contacts of the last fast step (device, no sync)."""
        import warp as wp
        from .coupled_n_kernels import accumulate_support_stiffness_kernel

        self._support_ke.zero_()
        for source in self._support_contact_sources(state_in):
            contacts, model, particle_q, body_q, n_per_world, particles_per_world = source
            arrays = [getattr(contacts, name, None) for name in (
                "soft_contact_count", "soft_contact_indices", "soft_contact_shape", "soft_contact_body_pos",
                "soft_contact_normal")]
            if any(a is None for a in arrays) or arrays[1].shape[0] == 0 or particle_q is None:
                continue
            if body_q is None:
                body_q = wp.empty(0, dtype=wp.transform, device=self.device)
            wp.launch(
                accumulate_support_stiffness_kernel,
                dim=arrays[1].shape[0],
                inputs=[
                    *arrays,
                    model.shape_body,
                    model.shape_margin,
                    model.shape_material_ke,
                    float(model.soft_contact_ke),
                    model.particle_radius,
                    particle_q,
                    body_q,
                    int(n_per_world),
                    int(particles_per_world),
                ],
                outputs=[self._support_ke],
                device=self.device,
            )

    def _relax_particle_forces(self, state_in: Any = None, h_fast: float = 0.0) -> None:
        import warp as wp
        from .coupled_n_kernels import relax_and_apply_particle_force_kernel

        if self._n_cloth_ids <= 0 or self._raw_particle_f is None or self._eff_particle_f is None:
            return
        share = float(self.config.particle_fluid_share_kg)
        if share > 0.0 and state_in is not None:
            self._accumulate_support_stiffness(state_in)
        wp.launch(
            relax_and_apply_particle_force_kernel,
            dim=self._n_cloth_ids,
            inputs=[
                self._cloth_ids,
                float(self.config.particle_coupling_omega),
                share if state_in is not None else 0.0,
                float(h_fast) * float(h_fast),
                float(self.config.max_particle_coupling_accel),
                self.model.particle_mass,
                self.model.particle_inv_mass,
                self._support_ke,
                self._raw_particle_f,
                self._eff_particle_f,
            ],
            device=self.device,
        )

    def _predict_bodies(self, state_in: Any, scale_dt: float) -> bool:
        """In-step coupling: shift the dynamic bodies' velocities by ``scale_dt`` times the previous window's non-fluid
        acceleration (``+H`` before the slow step, ``-H`` after it); device only."""
        import warp as wp
        from .coupled_n_kernels import shift_body_velocity_kernel

        if not self._external_predictor or state_in.body_qd is None:
            return False
        wp.launch(
            shift_body_velocity_kernel,
            dim=self._ext_accel.shape[0],
            inputs=[float(scale_dt), self._ext_accel, self.model.body_inv_mass],
            outputs=[state_in.body_qd],
            device=self.device,
        )
        return True

    def _rewind_bodies(self, state_in: Any, scale_dt: float) -> bool:
        import warp as wp
        from .coupled_n_kernels import rewind_restore_body_qd_kernel

        n_bodies = int(getattr(self.model, "body_count", 0) or 0)
        if (
            n_bodies <= 0
            or self._eff_body_wrench is None
            or state_in.body_q is None
            or state_in.body_qd is None
        ):
            return False
        wp.launch(
            rewind_restore_body_qd_kernel,
            dim=n_bodies,
            inputs=[
                float(scale_dt),
                self._eff_body_wrench,
                state_in.body_q,
                self.model.body_inv_inertia,
                self.model.body_inv_mass,
                state_in.body_qd,
            ],
            device=self.device,
        )
        return True

    @staticmethod
    def safeguarded_iqn_update(
        anderson: InterfaceAndersonAccelerator,
        x_k: np.ndarray,
        g_k: np.ndarray,
        omega0: float,
        *,
        min_omega: float = 0.05,
    ) -> np.ndarray:
        """Apply IQN-ILS inside the monotone dissipative relaxation cone between ``x_k`` and ``g_k``.

        For passive added-mass FSI operators, the true residual Jacobian ``-(I + A)`` is
        negative definite so valid secant updates lie along ``r_k = g_k - x_k`` with effective
        damping in ``[min_omega, 1.0]``. During transient impact or step-force ramps where
        ``g(t)`` grows across time steps, a raw cross-step secant can have positive slope and
        reverse the force sign; detecting non-monotone secants resets stale history and falls
        back cleanly to the monotone Picard step ``x_k + omega0 * r_k``.
        """
        x = np.asarray(x_k, dtype=np.float64).ravel()
        g = np.asarray(g_k, dtype=np.float64).ravel()
        r = g - x
        x_picard = x + float(omega0) * r
        x_iqn = np.asarray(anderson.step(x, g), dtype=np.float64).ravel()

        if not np.all(np.isfinite(x_iqn)):
            anderson.reset()
            return x_picard

        dx = x_iqn - x
        r_sq = float(np.dot(r, r))
        if r_sq <= 1.0e-24:
            return x_picard

        # Global dissipative alignment check: dx . r > 0 and ||dx|| <= ||r||
        proj = float(np.dot(dx, r))
        dx_sq = float(np.dot(dx, dx))
        if proj <= 0.0 or dx_sq > 1.0001 * r_sq:
            anderson.reset()
            return x_picard

        # Componentwise monotone-cone clamping: each DOF stays strictly between x_k and g_k
        # (prevents any single force/torque channel from flipping sign under cross-step transients)
        lo = np.minimum(x, g)
        hi = np.maximum(x, g)
        # Ensure at least min_omega progress along r so IQN-ILS never stalls at dx=0
        x_min_step = x + float(min_omega) * r
        lo_eff = np.minimum(x_min_step, g)
        hi_eff = np.maximum(x_min_step, g)
        x_safe = np.clip(x_iqn, lo_eff, hi_eff)
        return np.clip(x_safe, lo, hi)

    def _relax_wrenches(self, H_slow: float = 0.0) -> None:
        import warp as wp
        from .coupled_n_kernels import relax_and_apply_wrench_kernel

        if self._raw_body_wrench is None or self._eff_body_wrench is None:
            return
        if self._prev_eff_body_wrench is not None:
            wp.copy(self._prev_eff_body_wrench, self._eff_body_wrench)

        # Tier B matrix-free IQN-ILS Anderson acceleration with monotone dissipative cone guard
        if (
            self._anderson is not None
            and len(self._dyn_body_indices) > 0
            and not self.device.is_capturing
        ):
            raw_np = self._raw_body_wrench.numpy()
            eff_np = self._eff_body_wrench.numpy().copy()
            idx = self._dyn_body_indices
            x_k = eff_np[idx].astype(np.float64).ravel()
            g_k = raw_np[idx].astype(np.float64).ravel()

            if not np.all(np.isfinite(g_k)):
                g_k = np.nan_to_num(g_k, nan=0.0, posinf=0.0, neginf=0.0)

            omega0 = float(self.config.added_mass_omega)
            x_next = self.safeguarded_iqn_update(self._anderson, x_k, g_k, omega0)
            self.telemetry.interface_residual = float(self._anderson.last_residual_norm)
            self.telemetry.anderson_updates += 1

            w_new = x_next.reshape(len(idx), 6)
            max_acc = float(self.config.max_coupling_accel)
            if max_acc > 0.0:
                for k in range(len(idx)):
                    fn = float(np.linalg.norm(w_new[k, 0:3]))
                    fmax = max_acc * float(self._dyn_body_masses[k])
                    if fn > fmax and fn > 1.0e-12:
                        w_new[k] *= fmax / fn

            eff_np.fill(0.0)
            eff_np[idx] = w_new.astype(eff_np.dtype, copy=False)
            self._eff_body_wrench.assign(eff_np)

            if self._impulse_window is not None and H_slow > 0.0:
                # Audit impulse consistency between raw slow-domain wrench and applied effective wrench
                j_eff = (w_new * float(H_slow)).ravel()
                j_slow_lin = (raw_np[idx, 0:3].astype(np.float64) * float(H_slow)).ravel()
                j_eff_lin = (w_new[:, 0:3] * float(H_slow)).ravel()
                denom_lin = max(float(np.linalg.norm(j_slow_lin)), float(np.linalg.norm(j_eff_lin)), 1.0e-12)
                self.telemetry.max_linear_impulse_err = max(
                    self.telemetry.max_linear_impulse_err,
                    float(np.linalg.norm(j_slow_lin - j_eff_lin)) / denom_lin,
                )
                j_slow_ang = (raw_np[idx, 3:6].astype(np.float64) * float(H_slow)).ravel()
                j_eff_ang = (w_new[:, 3:6] * float(H_slow)).ravel()
                denom_ang = max(float(np.linalg.norm(j_slow_ang)), float(np.linalg.norm(j_eff_ang)), 1.0e-12)
                self.telemetry.max_angular_impulse_err = max(
                    self.telemetry.max_angular_impulse_err,
                    float(np.linalg.norm(j_slow_ang - j_eff_ang)) / denom_ang,
                )
                del j_eff
            return

        wp.launch(
            relax_and_apply_wrench_kernel,
            dim=self._raw_body_wrench.shape[0],
            inputs=[
                float(self.config.added_mass_omega),
                float(self.config.max_coupling_accel),
                self.model.body_mass,
                self.model.body_inv_mass,
                self._raw_body_wrench,
                self._eff_body_wrench,
            ],
            device=self.device,
        )

    def _step_slow_domains(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> bool:
        if not self.slow_domains:
            return False
        run_now, stride = self.scheduler.should_run_slow_domain()
        if run_now:
            H_slow = float(dt) * float(stride)
            predicted = self._predict_bodies(state_in, H_slow)
            rewound_b = (
                self._rewind_bodies(state_in, -H_slow)
                if bool(self.config.rewind_bodies) and not self._external_predictor
                else False
            )
            rewound_p = self._rewind_particles(state_in, -H_slow) if bool(self.config.rewind_particles) else False
            try:
                for dom in self.slow_domains:
                    if dom.domain_kind == "mpm" and self._n_cloth > 0 and hasattr(dom, "sync_deformable_colliders"):
                        dom.sync_deformable_colliders(state_in)
                    dom.step_domain(state_in, state_out, control, contacts, H_slow)
                    if dom.domain_kind == "mpm":
                        self.telemetry.mpm_steps += 1
                        if self._raw_body_wrench is not None:
                            dom.harvest_wrenches(
                                self.model,
                                state_out,
                                H_slow,
                                self._raw_body_wrench,
                                body_q_override=state_in.body_q,
                            )
                        if self._raw_particle_f is not None and hasattr(dom, "harvest_particle_forces"):
                            dom.harvest_particle_forces(
                                self.model,
                                state_out,
                                H_slow,
                                self._raw_particle_f,
                            )
            finally:
                if predicted:
                    self._predict_bodies(state_in, -H_slow)
                if rewound_b:
                    self._rewind_bodies(state_in, H_slow)
                if rewound_p:
                    self._rewind_particles(state_in, H_slow)
            self._relax_wrenches(H_slow=H_slow)
            # The relaxed force acts on the fast substeps h = dt / M (implicit vertex blocks of that step)
            self._relax_particle_forces(state_in, float(dt) / float(max(1, self.scheduler.current_M)))
        else:
            # Carry every particle forward; the fast domains then overwrite their own (deformable) vertices, so the
            # continuum state is advanced exactly once per window whatever the particle layout.
            MPMDomainAdapter.copy_skipped_particle_state(self.model, state_in, state_out)
        return bool(run_now)

    def _step_fast_domains(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        H: float,
        M: int,
    ) -> None:
        import warp as wp
        from .coupled_n_kernels import (
            add_coupling_force_to_particle_f_kernel,
            add_coupling_wrench_to_body_f_kernel,
            add_extrapolated_robin_wrench_kernel,
        )

        if not self.fast_domains:
            return
        h = float(H) / float(M)
        n_bodies = int(getattr(self.model, "body_count", 0) or 0)
        # Bound explicit Robin impedance gain so h * gain <= 0.5 (unconditionally stable)
        eff_robin_gain = (
            min(self._base_robin_gain, 0.5 / max(h, 1.0e-6))
            if self._base_robin_gain > 0.0
            else 0.0
        )
        use_extrap_robin = (
            self._prev_eff_body_wrench is not None
            and self._ref_body_qd is not None
            and (self.config.extrap_beta > 0.0 or eff_robin_gain > 0.0)
        )
        use_cloth_f = (
            self._n_cloth > 0
            and self._saved_ext_particle_f is not None
            and self._eff_particle_f is not None
            and getattr(state_in, "particle_f", None) is not None
        )

        def _run_fast_body() -> None:
            if self._saved_ext_body_f is not None and state_in.body_f is not None:
                wp.copy(self._saved_ext_body_f, state_in.body_f)
            if use_cloth_f:
                wp.copy(self._saved_ext_particle_f, state_in.particle_f, dest_offset=0, src_offset=0, count=self._n_cloth)
            if use_extrap_robin and state_in.body_qd is not None:
                wp.copy(self._ref_body_qd, state_in.body_qd)

            cur_in = state_in
            for sub in range(M):
                cur_out = state_out if (sub == M - 1) else (self._sub_state_a if sub % 2 == 0 else self._sub_state_b)

                if self._saved_ext_body_f is not None and cur_in.body_f is not None:
                    wp.copy(cur_in.body_f, self._saved_ext_body_f)
                    if self._eff_body_wrench is not None:
                        if use_extrap_robin and cur_in.body_qd is not None:
                            # Centered normalized offset in (-0.5, +0.5): strictly zero-mean over M substeps
                            tau_c = ((sub + 0.5) / float(M) - 0.5) if M > 1 else 0.0
                            wp.launch(
                                add_extrapolated_robin_wrench_kernel,
                                dim=n_bodies,
                                inputs=[
                                    self._eff_body_wrench,
                                    self._prev_eff_body_wrench,
                                    float(tau_c),
                                    float(self.config.extrap_beta),
                                    float(eff_robin_gain),
                                    cur_in.body_qd,
                                    self._ref_body_qd,
                                    self.model.body_mass,
                                    self.model.body_inv_mass,
                                    cur_in.body_f,
                                ],
                                device=self.device,
                            )
                        else:
                            wp.launch(
                                add_coupling_wrench_to_body_f_kernel,
                                dim=n_bodies,
                                inputs=[self._eff_body_wrench, self.model.body_inv_mass, cur_in.body_f],
                                device=self.device,
                            )

                if use_cloth_f and cur_in.particle_f is not None:
                    wp.copy(
                        cur_in.particle_f,
                        self._saved_ext_particle_f,
                        dest_offset=0,
                        src_offset=0,
                        count=self._n_cloth,
                    )
                    wp.launch(
                        add_coupling_force_to_particle_f_kernel,
                        dim=self._n_cloth_ids,
                        inputs=[self._cloth_ids, self._eff_particle_f, self.model.particle_inv_mass, cur_in.particle_f],
                        device=self.device,
                    )

                step_contacts = contacts
                if self.rigid_collision_pipeline is not None and self._sub_contacts is not None:
                    c_state = (
                        _ParticleSliceStateView(cur_in, self._collide_particle_limit)
                        if self._collide_particle_limit is not None
                        else cur_in
                    )
                    self.rigid_collision_pipeline.collide(c_state, self._sub_contacts)
                    step_contacts = self._sub_contacts

                for idx, dom in enumerate(self.fast_domains):
                    in_s = cur_in if idx == 0 else cur_out
                    dom.step_domain(in_s, cur_out, control, step_contacts, h)

                cur_in = cur_out

            if self._saved_ext_body_f is not None and state_in.body_f is not None:
                wp.copy(state_in.body_f, self._saved_ext_body_f)
            if use_cloth_f:
                wp.copy(state_in.particle_f, self._saved_ext_particle_f, dest_offset=0, src_offset=0, count=self._n_cloth)

        # Account telemetry for M fast substeps
        for dom in self.fast_domains:
            if dom.domain_kind == "rigid":
                self.telemetry.rigid_substeps += M
            elif dom.domain_kind == "elastic":
                self.telemetry.elastic_substeps += M
                if getattr(dom, "handles_rigid_bodies", False):
                    self.telemetry.rigid_substeps += M

        # Explicit single-owner CUDA Graph contract: outer capture only wraps "recordable" domains
        fast_all_recordable = all(
            getattr(dom, "graph_mode", "dynamic") == "recordable" for dom in self.fast_domains
        )
        if self.config.enable_fast_graph and self.device.is_cuda and M in (1, 2, 4) and fast_all_recordable:
            key = (int(M), round(float(H), 8), id(state_in), id(state_out))
            graph = self._fast_graph_pool.get(key)
            if graph is not None:
                wp.capture_launch(graph)
                self.telemetry.fast_graph_hits += 1
                return
            # Warmup once eagerly, then capture on next invocation or immediately if already warmed
            _run_fast_body()
            if (key, "warmed") in self._fast_graph_pool:
                try:
                    with wp.ScopedCapture(device=self.device) as cap:
                        _run_fast_body()
                    self._fast_graph_pool[key] = cap.graph
                    self.telemetry.fast_graph_captures += 1
                except Exception:
                    # Fallback gracefully if a fast domain allocates during capture
                    self.config.enable_fast_graph = False
            else:
                self._fast_graph_pool[(key, "warmed")] = True
            return

        _run_fast_body()

    def _snapshot_window(self, state_in: Any) -> None:
        import warp as wp

        if self._external_predictor and state_in.body_qd is not None:
            wp.copy(self._window_body_qd, state_in.body_qd)

    def _update_external_acceleration(self, state_out: Any, H: float) -> None:
        """Non-fluid acceleration of the window: the fast domain's velocity change minus the applied coupling wrench."""
        import warp as wp
        from .coupled_n_kernels import external_acceleration_kernel

        if not self._external_predictor or state_out.body_qd is None or H <= 0.0:
            return
        wp.launch(
            external_acceleration_kernel,
            dim=self._ext_accel.shape[0],
            inputs=[
                1.0 / float(H),
                self._window_body_qd,
                state_out.body_qd,
                self._eff_body_wrench,
                state_out.body_q,
                self.model.body_inv_mass,
                self.model.body_inv_inertia,
            ],
            outputs=[self._ext_accel],
            device=self.device,
        )

    def _update_hotspot_and_M(self, state_out: Any, H: float) -> None:
        import warp as wp
        from .coupled_n_kernels import eval_rigid_hotspot_ratio_kernel

        if not self.config.dynamic_multirate or self.device.is_capturing:
            return
        n_bodies = int(getattr(self.model, "body_count", 0) or 0)
        if n_bodies <= 0 or state_out.body_qd is None:
            return
        self._hotspot_dev.zero_()
        wp.launch(
            eval_rigid_hotspot_ratio_kernel,
            dim=n_bodies,
            inputs=[
                state_out.body_qd,
                self.model.body_inv_mass,
                float(H),
                1.0 / max(1.0e-4, float(self.config.char_length_m)),
                self._hotspot_dev,
            ],
            device=self.device,
        )
        wp.copy(self._hotspot_host, self._hotspot_dev)
        wp.synchronize_stream()
        self.scheduler.observe_hotspot(float(self._hotspot_host.numpy()[0]))

    def step(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> None:
        """Advance all coupled domains by one step ``dt``."""
        H = float(dt)
        M = self.scheduler.current_M
        # Continuum walls (rigid and deformable) are handled inside the MPM step by the swept push-back; there is no
        # post-step projection of the continuum
        self._step_slow_domains(state_in, state_out, control, contacts, H)
        self._snapshot_window(state_in)
        self._step_fast_domains(state_in, state_out, control, contacts, H, M)
        self._update_external_acceleration(state_out, H)
        self.telemetry.macro_steps += 1
        self._update_hotspot_and_M(state_out, H)
