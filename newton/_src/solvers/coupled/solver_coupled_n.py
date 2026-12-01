# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy, multi-rate, momentum-conserving multiphysics coordinator (SolverCoupledN)."""

from __future__ import annotations

from typing import Any

from .domain_adapters import (
    CouplingInterfaceV2,
    ElasticDomainAdapter,
    MPMDomainAdapter,
    RigidDomainAdapter,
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
    """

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
            self.slow_domains.append(MPMDomainAdapter(mpm_solver))

        self.fast_domains: list[Any] = list(fast_domains or [])
        if rigid_solver is not None:
            self.fast_domains.append(RigidDomainAdapter(rigid_solver))
        if elastic_solver is not None:
            self.fast_domains.append(ElasticDomainAdapter(elastic_solver))

        # Persistent device buffers (allocated ONCE — zero per-step allocation)
        n_bodies = int(getattr(model, "body_count", 0) or 0)
        if n_bodies > 0:
            self._raw_body_wrench = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._eff_body_wrench = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._prev_eff_body_wrench = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._ref_body_qd = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
            self._saved_ext_body_f = wp.zeros(n_bodies, dtype=wp.spatial_vector, device=self.device)
        else:
            self._raw_body_wrench = None
            self._eff_body_wrench = None
            self._prev_eff_body_wrench = None
            self._ref_body_qd = None
            self._saved_ext_body_f = None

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
        self._hotspot_dev.zero_()
        self.scheduler.reset()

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

    def _relax_wrenches(self) -> None:
        import warp as wp
        from .coupled_n_kernels import relax_and_apply_wrench_kernel

        if self._raw_body_wrench is None or self._eff_body_wrench is None:
            return
        if self._prev_eff_body_wrench is not None:
            wp.copy(self._prev_eff_body_wrench, self._eff_body_wrench)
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
    ) -> None:
        if not self.slow_domains:
            return
        run_now, stride = self.scheduler.should_run_slow_domain()
        if run_now:
            H_slow = float(dt) * float(stride)
            rewound = self._rewind_bodies(state_in, -H_slow)
            for dom in self.slow_domains:
                dom.step_domain(state_in, state_out, control, contacts, H_slow)
                if dom.domain_kind == "mpm":
                    self.telemetry.mpm_steps += 1
                    if self._raw_body_wrench is not None:
                        dom.harvest_wrenches(self.model, state_out, H_slow, self._raw_body_wrench)
            if rewound:
                self._rewind_bodies(state_in, H_slow)
            self._relax_wrenches()
        else:
            MPMDomainAdapter.copy_skipped_particle_state(self.model, state_in, state_out)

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
            add_coupling_wrench_to_body_f_kernel,
            add_extrapolated_robin_wrench_kernel,
        )

        if not self.fast_domains:
            return
        h = float(H) / float(M)
        n_bodies = int(getattr(self.model, "body_count", 0) or 0)
        use_extrap_robin = (
            self._prev_eff_body_wrench is not None
            and self._ref_body_qd is not None
            and (self.config.extrap_beta > 0.0 or self.config.robin_impedance_gain > 0.0)
        )

        def _run_fast_body() -> None:
            if self._saved_ext_body_f is not None and state_in.body_f is not None:
                wp.copy(self._saved_ext_body_f, state_in.body_f)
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
                                    float(self.config.robin_impedance_gain),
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

                step_contacts = contacts
                if self.rigid_collision_pipeline is not None and self._sub_contacts is not None:
                    self.rigid_collision_pipeline.collide(cur_in, self._sub_contacts)
                    step_contacts = self._sub_contacts

                for idx, dom in enumerate(self.fast_domains):
                    in_s = cur_in if idx == 0 else cur_out
                    dom.step_domain(in_s, cur_out, control, step_contacts, h)

                cur_in = cur_out

            if self._saved_ext_body_f is not None and state_in.body_f is not None:
                wp.copy(state_in.body_f, self._saved_ext_body_f)

        # Account telemetry for M fast substeps
        for dom in self.fast_domains:
            if dom.domain_kind == "rigid":
                self.telemetry.rigid_substeps += M
            elif dom.domain_kind == "elastic":
                self.telemetry.elastic_substeps += M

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
        self._step_slow_domains(state_in, state_out, control, contacts, H)
        self._step_fast_domains(state_in, state_out, control, contacts, H, M)
        self.telemetry.macro_steps += 1
        self._update_hotspot_and_M(state_out, H)
