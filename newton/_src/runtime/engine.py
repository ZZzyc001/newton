# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""WillSimEngine: single owner of solver construction, stepping, CUDA graphs and runtime adaptation.

Pipeline::

    (newton.Model, UserPreference, ModelMetadata)
        -> SceneIntrospector.inspect(metadata)            (Layer 1, pure NumPy)
        -> PolicySynthesizer.synthesize(desc, pref, md)   (Layer 2, frozen ExecutionPlan incl. backend)
        -> builders.<backend>.instantiate_*               (Layer 3, concrete solver stack)
        -> RuntimeGovernor / AgentDiagnosticsContract     (Layer 4)

Front-ends supply scenario forcing and measurement callbacks through :class:`StepHooks` and read back
states, contacts and diagnostics; they never construct or step solvers themselves. Importing this module
does not import Warp (Layers 1-2 run on CPU hosts).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .builders import coupled_builder, elastic_builder, mpm_builder, rigid_builder, routing, seal_builder
from .builders import legacy_calibration as LC
from .diagnostics import AgentDiagnosticsContract, TimeBreakdownMs
from .governor import RuntimeGovernor, RuntimeTelemetrySample
from .introspector import SceneDescriptor, SceneIntrospector
from .metadata import ModelMetadata
from .policy import ExecutionPlan, PolicySynthesizer, UserPreference

__all__ = [
    "PlannedScene",
    "StepHooks",
    "StepReport",
    "WillSimEngine",
    "plan_scene",
    "prepare_builder",
]


@dataclass
class StepHooks:
    """Scenario callbacks invoked by :meth:`WillSimEngine.step` around every solver substep.

    Attributes:
        host_forcing: ``(state, t, dt)`` host-side scenario forces / prescribed kinematics applied after
            ``state.clear_forces()``; not graph-capturable. Used when ``device_forcing`` is ``None``.
        device_forcing: ``(state, dt)`` graph-capturable device-side scenario forcing (replaces
            ``host_forcing`` and engine-side explicit springs when given).
        device_post: Graph-capturable callback after every solver substep (e.g. device step counter).
        host_post: ``(t)`` measurement probe after every substep and engine post-processing; disables
            the generic multi-step CUDA graph path.
        host_kinematics: ``(t)`` prescribed-kinematics snap right after the solver substep (before
            engine post-processing such as MPM projection).
    """

    host_forcing: Optional[Callable[[Any, float, float], None]] = None
    device_forcing: Optional[Callable[[Any, float], None]] = None
    device_post: Optional[Callable[[], None]] = None
    host_post: Optional[Callable[[float], None]] = None
    host_kinematics: Optional[Callable[[float], None]] = None


@dataclass
class StepReport:
    """Counters accumulated by the engine since the previous report was consumed."""

    steps: int = 0
    buffer_overflow_count: int = 0
    unconverged_step_count: int = 0
    contact_resize_count: int = 0
    crashed: bool = False
    crash_reason: Optional[str] = None
    has_nan_or_inf: bool = False
    exploded_step: Optional[int] = None
    polled: bool = False
    s4_unavailable: bool = False


@dataclass(frozen=True)
class PlannedScene:
    """Layer 1 + 2 result for a scene: descriptor, frozen plan, backend and legacy architecture label."""

    descriptor: SceneDescriptor
    plan: ExecutionPlan
    backend: str
    legacy_arch: str
    preference: UserPreference


def plan_scene(metadata: ModelMetadata, preference: Optional[UserPreference] = None) -> PlannedScene:
    """Run Layers 1-2 on neutral metadata (pure NumPy; no Warp)."""
    pref = preference or UserPreference()
    desc = SceneIntrospector.inspect(metadata, preference=pref)
    # Batched worlds always request run-to-run determinism from the policy layer.
    policy_pref = dataclasses.replace(
        pref, require_determinism=bool(pref.require_determinism) or int(desc.num_worlds) > 1
    )
    plan = PolicySynthesizer.synthesize(desc, policy_pref, metadata=metadata)
    return PlannedScene(
        descriptor=desc,
        plan=plan,
        backend=plan.backend,
        legacy_arch=routing.BACKEND_TO_LEGACY[plan.backend],
        preference=pref,
    )


def prepare_builder(builder: Any, metadata: ModelMetadata, planned: PlannedScene) -> None:
    """Backend-specific model conditioning applied to a single-world builder before ``finalize()``."""
    backend = planned.backend
    if backend == "steel":
        rigid_builder.prepare_steel_builder(builder, metadata, planned.preference)
    elif backend == "coupled_rigid_mpm":
        if bool(planned.plan.discretization.use_analytic_subvoxel_seal):
            min_gap = seal_builder.estimate_subvoxel_clearance_m(metadata)
            if min_gap is not None and min_gap > 0.0:
                # Keep the narrow-phase gap below the sub-voxel clearance (no speculative wall-to-piston contacts)
                tight_gap = float(min(LC.SEAL_RIGID_GAP_MAX_M, LC.SEAL_RIGID_GAP_FRACTION * min_gap))
                if hasattr(builder, "rigid_gap"):
                    builder.rigid_gap = tight_gap
                if hasattr(builder, "shape_gap") and isinstance(builder.shape_gap, list):
                    builder.shape_gap = [min(float(g), tight_gap) for g in builder.shape_gap]
    elif backend == "coupled_trimedia":
        coupled_builder.filter_suspended_container_planes(builder, metadata)
        if hasattr(builder, "color"):
            builder.color()


class WillSimEngine:
    """Owns solver construction, stepping, CUDA graphs, contact capacity and diagnostics for one scene.

    Args:
        model: Finalized ``newton.Model``.
        preference: User / budget request (``UserPreference``).
        metadata: Neutral scene IR (``ModelMetadata``).
        device: Device override (defaults to ``model.device``).
        volume_recovery_time_s: User-requested continuum volume-recovery time [s] (``None`` disables).

    Attributes:
        descriptor, plan, backend, legacy_arch: Layer 1-2 decisions (``backend`` reflects runtime fallbacks).
        state_0, state_1, control, contacts: Engine-owned buffers (allocated on :meth:`start` when not
            provided beforehand); ``state_0`` always holds the latest state.
        solver, pipe: Primary solver and engine-level collision pipeline (opaque to front-ends).
        extra: Diagnostic key/values for reporting.
    """

    plan_scene = staticmethod(plan_scene)
    prepare_builder = staticmethod(prepare_builder)

    def __init__(
        self,
        model: Any,
        preference: Optional[UserPreference],
        metadata: ModelMetadata,
        *,
        device: Any = None,
        volume_recovery_time_s: Optional[float] = None,
    ) -> None:
        self.model = model
        self.metadata = metadata
        self.preference = preference or UserPreference()
        self.device = device if device is not None else getattr(model, "device", None)
        self.volume_recovery_time_s = volume_recovery_time_s

        planned = plan_scene(metadata, self.preference)
        self.descriptor: SceneDescriptor = planned.descriptor
        self.plan: ExecutionPlan = planned.plan
        self.backend: str = planned.backend
        self.governor = RuntimeGovernor(self.plan, buffer_high_watermark=LC.GOVERNOR_BUFFER_HIGH_WATERMARK)

        self.extra: Dict[str, Any] = {}
        self.report = StepReport()
        self.state_0: Any = None
        self.state_1: Any = None
        self.control: Any = None
        self.contacts: Any = None
        self.step_index: int = 0
        self.sim_time: float = 0.0
        self.last_raw_contact_count: Optional[int] = None
        self.prev_body_q_np: Any = None
        self.steel_cfg: Dict[str, Any] = {}
        self.steel_cfl_substeps: int = 1
        self.steel_observables: Any = None
        self.capacity_override_initial: Optional[int] = None
        self.contact_resize_count: int = 0
        self.mujoco_cfg: Optional[Dict[str, Any]] = None
        self.mpm_recipe: Optional[Dict[str, Any]] = None
        self.mpm_projection_state: Any = None
        self.device_springs_launched: bool = False
        self.profile_stages: bool = False
        self._device_springs: Optional[Dict[str, Any]] = None
        self._solver_owns_springs: bool = False
        self._steel_graphs: Dict[Tuple[int, int, float], Any] = {}
        self._step_graph: Any = None
        self._step_graph_dt: float = 0.0
        self._step_graph_s0_id: int = 0
        self._step_graph_steps: int = 0
        self._graph_failed: bool = False
        self._stage_ms: Dict[str, float] = {"collision": 0.0, "solve": 0.0}
        self._started = False

        self.solver, self.pipe = self._instantiate()
        self.legacy_arch: str = routing.BACKEND_TO_LEGACY[self.backend]

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _instantiate(self) -> Tuple[Any, Any]:
        b = self.backend
        if b == "steel":
            built = rigid_builder.instantiate_steel(self)
            if built is not None:
                return built
            # Joint topology not implemented by SolverSteel: engine-internal MuJoCo fallback
            self.backend = "mujoco"
            return rigid_builder.instantiate_mujoco(self)
        if b == "mujoco":
            return rigid_builder.instantiate_mujoco(self)
        if b == "vbd":
            return elastic_builder.instantiate_vbd(self)
        if b == "elastic_ogc":
            return elastic_builder.instantiate_elastic_ogc(self, coupled_rigid=False)
        if b == "coupled_rigid_elastic":
            return elastic_builder.instantiate_elastic_ogc(self, coupled_rigid=True)
        if b == "implicit_mpm":
            return mpm_builder.instantiate_implicit_mpm(self)
        if b == "coupled_rigid_mpm":
            return coupled_builder.instantiate_coupled_rigid_mpm(self)
        if b == "coupled_trimedia":
            return coupled_builder.instantiate_coupled_trimedia(self)
        if b == "coupled_cloth_mpm":
            if not LC.CLOTH_MPM_PROXY_ROUTE:
                raise NotImplementedError("cloth + continuum coupling without the legacy proxy route")
            return coupled_builder.instantiate_coupled_cloth_mpm(self)
        raise ValueError(f"unknown engine backend {b!r}")

    def _ensure_states(self) -> None:
        if self.state_0 is None:
            self.state_0 = self.model.state()
        if self.state_1 is None:
            self.state_1 = self.model.state()
        if self.control is None:
            self.control = self.model.control()
        if self.contacts is None and self.pipe is not None:
            self.contacts = self.pipe.contacts()

    def start(self) -> None:
        """Finish setup once initial conditions are written to ``state_0`` (idempotent).

        Packs explicit spring buffers, binds contact-force observables, runs the initial collision pass
        with capacity check, and enriches coupled states.
        """
        if self._started:
            return
        self._started = True
        self._ensure_states()
        # Solvers integrating their rigid bodies (OGC rigid block) own the spring joints
        owns_springs = bool(getattr(self.solver, "owns_body_springs", False))
        self._device_springs = None if owns_springs else rigid_builder.pack_device_springs(self)
        self._solver_owns_springs = owns_springs
        if self.backend in ("elastic_ogc", "coupled_rigid_elastic"):
            elastic_builder.bind_initial_state(self)
        if self.backend == "steel":
            self._init_steel_observables()
            if self.pipe is not None and self.contacts is not None:
                try:
                    self.pipe.collide(self.state_0, self.contacts)
                    self._maybe_resize_rigid_contacts(recollide_if_overflow=True)
                    if getattr(self.state_0, "body_q", None) is not None and len(self.state_0.body_q) > 0:
                        self.prev_body_q_np = self.state_0.body_q.numpy().copy()
                except Exception:
                    pass
        elif self.backend in ("coupled_rigid_mpm", "coupled_trimedia"):
            if hasattr(self.solver, "enrich_state"):
                self.solver.enrich_state(self.state_0)
                self.solver.enrich_state(self.state_1)

    def _init_steel_observables(self) -> None:
        self.steel_observables = None
        if self.solver is None or self.contacts is None or self.backend != "steel":
            return
        import newton  # noqa: PLC0415

        try:
            self.steel_observables = self.solver.observables(
                [newton.solvers.SolverBase.ObservableKind.CONTACT_F],
                contacts=self.contacts,
            )
        except Exception as exc:
            self.steel_observables = None
            self.report.s4_unavailable = True
            self.extra["observables_init_error"] = str(exc)[:180]

    # ------------------------------------------------------------------
    # Public properties / reports
    # ------------------------------------------------------------------

    @property
    def dt(self) -> float:
        return float(self.preference.substep_dt_s)

    @property
    def device_springs_active(self) -> bool:
        return self._device_springs is not None

    @property
    def steel_capacity_override(self) -> Optional[int]:
        return self.capacity_override_initial

    def consume_report(self) -> StepReport:
        rep = self.report
        self.report = StepReport()
        return rep

    def observables(self) -> Dict[str, Any]:
        """Cumulative solver counters (steps, contact capacity, coupling telemetry)."""
        out: Dict[str, Any] = {
            "step_count": int(self.step_index),
            "sim_time_s": float(self.sim_time),
            "contact_resize_count": int(self.contact_resize_count),
            "last_raw_contact_count": self.last_raw_contact_count,
            "rigid_contact_max": int(getattr(self.contacts, "rigid_contact_max", 0) or 0),
            "steel_cfl_substeps": int(self.steel_cfl_substeps),
        }
        tel = getattr(self.solver, "telemetry", None)
        if tel is not None:
            for key in ("mpm_steps", "rigid_substeps", "anderson_updates", "fast_graph_hits", "fast_graph_captures"):
                if hasattr(tel, key):
                    out[f"coupled_{key}"] = getattr(tel, key)
        return out

    def stage_breakdown_ms(self) -> Dict[str, float]:
        """Per-stage wall time [ms] accumulated while ``profile_stages`` is enabled (empty otherwise)."""
        if not self.profile_stages:
            return {}
        return {f"{k}_ms": round(v, 4) for k, v in self._stage_ms.items()}

    def readback_view(self) -> Any:
        """Read-only handles for measurement code (primary solver, contacts, MPM solver, model)."""
        from types import SimpleNamespace  # noqa: PLC0415

        mpm = None
        if self.backend == "implicit_mpm":
            mpm = self.solver
        elif self.backend == "coupled_cloth_mpm" and callable(getattr(self.solver, "solver", None)):
            try:
                mpm = self.solver.solver("mpm")
            except Exception:
                mpm = None
        return SimpleNamespace(
            solver=self.solver,
            mpm_solver=mpm,
            contacts=self.contacts,
            model=self.model,
            mjw_model=getattr(self.solver, "mjw_model", None),
            mjw_data=getattr(self.solver, "mjw_data", None),
        )

    def diagnostics_report(self, metrics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Layer 4 ``AgentDiagnosticsReport`` (as a dict) for the current run."""
        timing_brk = TimeBreakdownMs(
            collision_ms=round(self._stage_ms["collision"], 4),
            coarse_solve_ms=round(self._stage_ms["solve"], 4),
        )
        met: Dict[str, float] = {
            "contact_resize_count": float(self.contact_resize_count),
            "step_count": float(self.step_index),
            "effective_rigid_contact_max": float(
                getattr(self.contacts, "rigid_contact_max", 0) or self.plan.buffers.rigid_contact_max
            ),
        }
        tel = getattr(self.solver, "telemetry", None)
        if tel is not None:
            if hasattr(tel, "mpm_steps"):
                met["coupled_mpm_steps"] = float(tel.mpm_steps)
            if hasattr(tel, "rigid_substeps"):
                met["coupled_rigid_substeps"] = float(tel.rigid_substeps)
            if hasattr(tel, "anderson_updates"):
                met["coupled_anderson_updates"] = float(tel.anderson_updates)
            if hasattr(tel, "interface_residual"):
                met["coupled_interface_residual"] = float(tel.interface_residual)
            if hasattr(tel, "active_tier"):
                self.extra["coupled_active_tier"] = str(tel.active_tier)
            if hasattr(tel, "fast_graph_hits"):
                met["coupled_fast_graph_hits"] = float(tel.fast_graph_hits)
                self.extra["coupled_fast_graph_hits"] = int(tel.fast_graph_hits)
            if hasattr(tel, "fast_graph_captures"):
                met["coupled_fast_graph_captures"] = float(tel.fast_graph_captures)
        if metrics:
            met.update(metrics)
        report = AgentDiagnosticsContract.build_report(
            self.descriptor,
            self.plan,
            timing=timing_brk,
            governor_signals=list(self.governor.signals_log),
            metrics=met,
        )
        return report.to_dict()

    # ------------------------------------------------------------------
    # Contact capacity (RuntimeGovernor watermark)
    # ------------------------------------------------------------------

    def resize_contact_buffers(self, new_cap: int) -> None:
        """Rebuild the steel pipeline, contacts and solver at a new contact capacity (zero dropped contacts)."""
        if self.model is None or self.backend != "steel":
            return
        nworld = max(1, int(self.steel_cfg.get("nworld", 1)))
        self.steel_cfg["contact_max"] = int(new_cap)
        self.steel_cfg["fb_max"] = int(rigid_builder.resized_free_body_constraint_max(int(new_cap), nworld))
        self.solver, self.pipe = rigid_builder.build_steel_pipeline_and_solver(self.model, self.steel_cfg)
        self.contacts = self.pipe.contacts()
        self._init_steel_observables()
        self._step_graph = None
        self._steel_graphs = {}
        self._step_graph_s0_id = 0
        self._step_graph_steps = 0
        self.contact_resize_count += 1
        self.report.contact_resize_count += 1
        self.extra["effective_rigid_contact_max"] = int(new_cap)
        self.extra["contact_resize_count"] = int(self.contact_resize_count)

    def _maybe_resize_rigid_contacts(self, *, recollide_if_overflow: bool) -> bool:
        if (
            self.contacts is None
            or self.pipe is None
            or self.backend != "steel"
            or not self.plan.buffers.allow_dynamic_resize
        ):
            return False
        rc_cnt = getattr(self.contacts, "rigid_contact_count", None)
        rc_max = int(getattr(self.contacts, "rigid_contact_max", 0) or 0)
        if rc_cnt is None or rc_max <= 0:
            return False

        raw_ncon = int(rc_cnt.numpy().reshape(-1)[0])
        self.last_raw_contact_count = max(0, raw_ncon)
        occupancy = float(raw_ncon) / float(max(rc_max, 1))
        if occupancy < LC.CONTACT_RESIZE_OCCUPANCY and raw_ncon <= rc_max:
            return False

        self.governor.current_contact_cap = rc_max
        action = self.governor.update(
            RuntimeTelemetrySample(
                step=int(self.step_index),
                active_contacts=raw_ncon,
                contact_buffer_occupancy=occupancy,
            )
        )
        new_cap = rigid_builder.contact_growth_target(action.resize_contact_buffer_to, raw_ncon, rc_max)
        if new_cap <= rc_max:
            return False

        overflowed = raw_ncon > rc_max
        self.resize_contact_buffers(new_cap)
        if overflowed and recollide_if_overflow and self.state_0 is not None:
            self.pipe.collide(self.state_0, self.contacts)
            # Verify once more in case the actual count was far above the initial cap
            raw2 = int(self.contacts.rigid_contact_count.numpy().reshape(-1)[0])
            rc2 = int(getattr(self.contacts, "rigid_contact_max", 0) or 0)
            if raw2 > rc2:
                self.resize_contact_buffers(
                    max(int(raw2 * LC.CONTACT_REGROWTH_FACTOR) + LC.CONTACT_REGROWTH_PAD, rc2 * LC.CONTACT_REGROWTH_FACTOR)
                )
                self.pipe.collide(self.state_0, self.contacts)
        return True

    def ensure_contact_capacity(self) -> bool:
        """Grow the contact capacity now if the last collision pass crossed the watermark (steel backend)."""
        return self._maybe_resize_rigid_contacts(recollide_if_overflow=True)

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def _poll(self) -> None:
        if self.backend == "steel":
            rigid_builder.steel_poll(self)
        elif self.backend in ("elastic_ogc", "coupled_rigid_elastic"):
            elastic_builder.ogc_poll(self)
        else:
            rigid_builder.mujoco_poll(self)
        self.report.polled = True

    def _record_crash(self, exc: BaseException) -> None:
        rep = self.report
        rep.crashed = True
        rep.crash_reason = str(exc)
        if "nan" in str(exc).lower() or "inf" in str(exc).lower():
            rep.has_nan_or_inf = True
            if rep.exploded_step is None:
                rep.exploded_step = self.step_index

    def _apply_forcing(self, state: Any, dt_force: float, hooks: StepHooks) -> None:
        if hooks.device_forcing is not None:
            hooks.device_forcing(state, dt_force)
            return
        self.device_springs_launched = False
        if (
            self._device_springs is not None
            and getattr(state, "body_f", None) is not None
            and getattr(state, "body_q", None) is not None
            and getattr(state, "body_qd", None) is not None
        ):
            rigid_builder.launch_device_springs(
                self._device_springs,
                state,
                bodies_per_world=int(self.metadata.bodies_per_world),
                nworld=max(1, int(self.metadata.num_worlds)),
            )
            self.device_springs_launched = True
        elif self._solver_owns_springs:
            # The solver integrates the spring joints itself (rigid block): host forcing must not add them again
            self.device_springs_launched = True
        if hooks.host_forcing is not None:
            hooks.host_forcing(state, self.sim_time, dt_force)

    def _swap(self) -> None:
        self.state_0, self.state_1 = self.state_1, self.state_0

    def _solver_step(self, s_in: Any, s_out: Any, dt: float, observables: Any = None) -> None:
        if self.profile_stages:
            import warp as wp  # noqa: PLC0415

            wp.synchronize_device()
            t0 = time.perf_counter()
        if observables is not None:
            self.solver.step(s_in, s_out, self.control, self.contacts, dt, observables=observables)
        else:
            self.solver.step(s_in, s_out, self.control, self.contacts, dt)
        if self.profile_stages:
            wp.synchronize_device()
            self._stage_ms["solve"] += 1000.0 * (time.perf_counter() - t0)

    def _collide(self, state: Any) -> None:
        if self.profile_stages:
            import warp as wp  # noqa: PLC0415

            wp.synchronize_device()
            t0 = time.perf_counter()
        self.pipe.collide(state, self.contacts)
        if self.profile_stages:
            wp.synchronize_device()
            self._stage_ms["collision"] += 1000.0 * (time.perf_counter() - t0)

    def step(self, n_steps: int, hooks: Optional[StepHooks] = None, *, timing_mode: bool = False) -> StepReport:
        """Advance ``n_steps`` substeps of ``preference.substep_dt_s``.

        Args:
            n_steps: Number of substeps.
            hooks: Scenario forcing / measurement callbacks.
            timing_mode: Pure-timing run (no observables, polling or eager capacity checks).

        Returns:
            Counters accumulated during the call (overflows, unconverged steps, resizes, crash info).
        """
        if not self._started:
            self.start()
        hooks = hooks or StepHooks()
        n = int(n_steps)
        if n > 0:
            if self.backend == "steel":
                self._step_steel(n, hooks, timing_mode)
            else:
                self._step_generic(n, hooks, timing_mode)
        rep = self.consume_report()
        rep.steps = max(0, n)
        return rep

    def _single_device_substep(self, dt: float, hooks: StepHooks) -> None:
        self.state_0.clear_forces()
        if hooks.device_forcing is not None:
            hooks.device_forcing(self.state_0, dt)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
        if hooks.device_forcing is not None and hooks.device_post is not None:
            hooks.device_post()
        self._swap()
        self.step_index += 1
        self.sim_time += dt

    def _step_generic(self, n: int, hooks: StepHooks, timing: bool) -> None:
        dt = self.dt
        md = self.metadata
        dev = hooks.device_forcing is not None
        has_actuators = int(md.num_actuators) > 0
        can_graph = bool(
            (self.preference.allow_cuda_graph or dev)
            and self.pipe is None
            and (not has_actuators or dev)
        )
        if (
            n >= 2
            and can_graph
            and not md.kinematic_bodies
            and hooks.host_post is None
            and not timing
            and not self._graph_failed
        ):
            try:
                import warp as wp  # noqa: PLC0415

                if wp.get_device().is_cuda:
                    # >= 2 ungraphed warmup substeps JIT-compile all kernels before capture
                    rem = n
                    if self.step_index < 2:
                        warm = min(rem, 2 - self.step_index)
                        for _ in range(warm):
                            self._single_device_substep(dt, hooks)
                        rem -= warm
                    if rem >= 2:
                        graph_pairs = LC.GRAPH_PAIRS_LARGE if rem >= LC.GRAPH_PAIRS_LARGE_MIN_STEPS else (
                            LC.GRAPH_PAIRS_MEDIUM if rem >= LC.GRAPH_PAIRS_MEDIUM_MIN_STEPS else 1
                        )
                        graph_steps = 2 * graph_pairs
                        solver_key = self.solver.graph_key() if hasattr(self.solver, "graph_key") else None
                        if (
                            self._step_graph is None
                            or abs(self._step_graph_dt - dt) > LC.GRAPH_DT_MATCH_TOL_S
                            or self._step_graph_s0_id != id(self.state_0)
                            or self._step_graph_steps != graph_steps
                            or getattr(self, "_step_graph_solver_key", None) != solver_key
                        ):
                            wp.synchronize()
                            with wp.ScopedCapture() as cap:
                                for _ in range(graph_pairs):
                                    self.state_0.clear_forces()
                                    if dev:
                                        hooks.device_forcing(self.state_0, dt)
                                    self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
                                    if dev and hooks.device_post is not None:
                                        hooks.device_post()
                                    self.state_1.clear_forces()
                                    if dev:
                                        hooks.device_forcing(self.state_1, dt)
                                    self.solver.step(self.state_1, self.state_0, self.control, self.contacts, dt)
                                    if dev and hooks.device_post is not None:
                                        hooks.device_post()
                            self._step_graph = cap.graph
                            self._step_graph_dt = dt
                            self._step_graph_s0_id = id(self.state_0)
                            self._step_graph_steps = graph_steps
                            self._step_graph_solver_key = solver_key
                        chunks = rem // graph_steps
                        for _ in range(chunks):
                            wp.capture_launch(self._step_graph)
                        self.step_index += graph_steps * chunks
                        self.sim_time += (graph_steps * chunks) * dt
                        rem -= graph_steps * chunks
                    for _ in range(rem):
                        self._single_device_substep(dt, hooks)
                    self._poll()
                    return
            except Exception:
                self._step_graph = None
                self._step_graph_s0_id = 0
                self._step_graph_steps = 0
                self._graph_failed = True

        for s_i in range(n):
            self.state_0.clear_forces()
            self._apply_forcing(self.state_0, dt, hooks)
            if self.pipe is not None and self.contacts is not None:
                self._collide(self.state_0)
            try:
                self._solver_step(self.state_0, self.state_1, dt)
            except Exception as exc:
                self._record_crash(exc)
                raise
            if dev and hooks.device_post is not None:
                hooks.device_post()
            self._swap()
            self.step_index += 1
            self.sim_time += dt
            if md.kinematic_bodies and hooks.host_kinematics is not None:
                hooks.host_kinematics(self.sim_time)
            mpm_builder.project_outside(self, dt)
            if hooks.host_post is not None:
                hooks.host_post(self.sim_time)
            # Poll per substep only for short chunks (no adapter-injected syncs in pure timing)
            if (not timing) and (n <= LC.POLL_EVERY_SUBSTEP_MAX_CHUNK or s_i == n - 1):
                self._poll()

    def _step_steel(self, n: int, hooks: StepHooks, timing: bool) -> None:
        dt = self.dt
        md = self.metadata
        dev = hooks.device_forcing is not None
        rc_max_cur = int(getattr(self.contacts, "rigid_contact_max", 0) or 0)
        plan_cap = int(self.plan.buffers.rigid_contact_max)
        need_eager_resize_guard = (
            (not timing)
            and self.plan.buffers.allow_dynamic_resize
            and (rc_max_cur < plan_cap or self.step_index < LC.STEEL_EAGER_RESIZE_WARMUP_STEPS)
        )

        # Multi-substep CUDA graph chunks; an even observable tail keeps s0/s1 parity (no recapture)
        obs = None if timing else self.steel_observables
        tail_obs = LC.STEEL_OBSERVABLE_TAIL_STEPS if (obs is not None and n >= LC.STEEL_GRAPH_CHUNK_MIN_STEPS) else (0 if obs is None else n)
        can_graph = bool(
            (n - tail_obs) >= 2
            and self.steel_cfl_substeps == 1
            and (self.preference.allow_cuda_graph or dev)
            and (int(md.num_actuators) == 0 or dev)
            and not md.kinematic_bodies
            and not timing
            and not self._graph_failed
            and not need_eager_resize_guard
        )
        if can_graph:
            try:
                import warp as wp  # noqa: PLC0415

                if wp.get_device().is_cuda:
                    rem = n - tail_obs
                    if self.step_index < 2:
                        warm = min(rem, 2 - self.step_index)
                        for _ in range(warm):
                            self._step_steel_single(dt, hooks, use_obs=False, check_resize=True)
                        rem -= warm
                    if rem >= 2:
                        graph_pairs = LC.GRAPH_PAIRS_LARGE if rem >= LC.GRAPH_PAIRS_LARGE_MIN_STEPS else (
                            LC.GRAPH_PAIRS_MEDIUM if rem >= LC.GRAPH_PAIRS_MEDIUM_MIN_STEPS else 1
                        )
                        graph_steps = 2 * graph_pairs
                        g_key = (id(self.state_0), graph_steps, round(float(dt), 10))
                        g_cur = self._steel_graphs.get(g_key)
                        if g_cur is None:
                            wp.synchronize()
                            with wp.ScopedCapture() as cap:
                                for _ in range(graph_pairs):
                                    self.state_0.clear_forces()
                                    if dev:
                                        hooks.device_forcing(self.state_0, dt)
                                    if self.pipe is not None and self.contacts is not None:
                                        self.pipe.collide(self.state_0, self.contacts)
                                    self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
                                    if dev and hooks.device_post is not None:
                                        hooks.device_post()
                                    self.state_1.clear_forces()
                                    if dev:
                                        hooks.device_forcing(self.state_1, dt)
                                    if self.pipe is not None and self.contacts is not None:
                                        self.pipe.collide(self.state_1, self.contacts)
                                    self.solver.step(self.state_1, self.state_0, self.control, self.contacts, dt)
                                    if dev and hooks.device_post is not None:
                                        hooks.device_post()
                            g_cur = cap.graph
                            if len(self._steel_graphs) >= LC.STEEL_GRAPH_CACHE_SIZE:
                                self._steel_graphs.clear()
                            self._steel_graphs[g_key] = g_cur
                            self._step_graph = g_cur
                            self._step_graph_dt = dt
                            self._step_graph_s0_id = id(self.state_0)
                            self._step_graph_steps = graph_steps
                        chunks = rem // graph_steps
                        for _ in range(chunks):
                            wp.capture_launch(g_cur)
                        self.step_index += graph_steps * chunks
                        self.sim_time += (graph_steps * chunks) * dt
                        rem -= graph_steps * chunks
                    for _ in range(rem):
                        self._step_steel_single(dt, hooks, use_obs=False, check_resize=False)
                    for t_i in range(tail_obs):
                        is_last = t_i == tail_obs - 1
                        if is_last and getattr(self.state_0, "body_q", None) is not None and len(self.state_0.body_q) > 0:
                            self.prev_body_q_np = self.state_0.body_q.numpy().copy()
                        self._step_steel_single(dt, hooks, use_obs=is_last, check_resize=False)
                    self._maybe_resize_rigid_contacts(recollide_if_overflow=False)
                    self._poll()
                    return
            except Exception:
                self._step_graph = None
                self._steel_graphs = {}
                self._step_graph_s0_id = 0
                self._step_graph_steps = 0
                self._graph_failed = True

        use_obs = not timing
        for s_i in range(n):
            is_last = s_i == n - 1
            if (not timing) and is_last:
                if getattr(self.state_0, "body_q", None) is not None and len(self.state_0.body_q) > 0:
                    self.prev_body_q_np = self.state_0.body_q.numpy().copy()
            check_r = need_eager_resize_guard or ((not timing) and is_last)
            self._step_steel_single(dt, hooks, use_obs=use_obs, check_resize=check_r)
            if (not timing) and (n <= LC.POLL_EVERY_SUBSTEP_MAX_CHUNK or is_last):
                self._poll()

    def _step_steel_single(self, dt: float, hooks: StepHooks, *, use_obs: bool, check_resize: bool) -> None:
        k_cfl = max(1, int(self.steel_cfl_substeps))
        dt_sub = float(dt) / float(k_cfl)
        dev = hooks.device_forcing is not None
        for sub_i in range(k_cfl):
            is_last_sub = sub_i == k_cfl - 1
            self.state_0.clear_forces()
            self._apply_forcing(self.state_0, dt_sub, hooks)
            if self.pipe is not None and self.contacts is not None:
                self._collide(self.state_0)
                if check_resize and is_last_sub:
                    self._maybe_resize_rigid_contacts(recollide_if_overflow=True)
            # Fetch observables AFTER any resize so the handle is never stale
            obs_cur = self.steel_observables if (use_obs and is_last_sub) else None
            try:
                self._solver_step(self.state_0, self.state_1, dt_sub, observables=obs_cur)
            except Exception as exc:
                self._record_crash(exc)
                raise
            self._swap()
        if dev and hooks.device_post is not None:
            hooks.device_post()
        self.step_index += 1
        self.sim_time += dt
        if self.metadata.kinematic_bodies and hooks.host_kinematics is not None:
            hooks.host_kinematics(self.sim_time)

    # ------------------------------------------------------------------
    # Pure-timing CUDA graphs
    # ------------------------------------------------------------------

    def capture_timing_graph(self, hooks: Optional[StepHooks], *, coupled_probe: bool = False) -> Tuple[Any, int]:
        """Capture a multi-substep ping-pong CUDA graph for pure timing.

        Returns:
            ``(graph, substeps_per_launch)``; ``graph`` is ``None`` when capture failed (reason in ``extra``).
        """
        import warp as wp  # noqa: PLC0415

        hooks = hooks or StepHooks()
        dev = hooks.device_forcing is not None
        dt = self.dt
        if self.backend == "steel":
            k_cfl = max(1, int(self.steel_cfl_substeps))
            dt_sub = float(dt) / float(k_cfl)
            graph_pairs = LC.TIMING_GRAPH_PAIRS if k_cfl == 1 else 1
            graph_substeps = 2 * graph_pairs
            try:
                with wp.ScopedCapture() as capture:
                    for _ in range(graph_pairs):
                        for _half in range(2):
                            for _sub in range(k_cfl):
                                self.state_0.clear_forces()
                                if dev:
                                    hooks.device_forcing(self.state_0, dt_sub)
                                if self.pipe is not None and self.contacts is not None:
                                    self.pipe.collide(self.state_0, self.contacts)
                                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt_sub)
                                self._swap()
                            if dev and hooks.device_post is not None:
                                hooks.device_post()
                return capture.graph, graph_substeps
            except Exception as exc:
                self.extra["cuda_graph_capture_error"] = str(exc)[:220]
                return None, graph_substeps

        graph_pairs = 1 if coupled_probe else LC.TIMING_GRAPH_PAIRS
        graph_substeps = 2 * graph_pairs
        try:
            with wp.ScopedCapture() as capture:
                for _ in range(graph_pairs):
                    self.state_0.clear_forces()
                    if dev:
                        hooks.device_forcing(self.state_0, dt)
                    if self.pipe is not None and self.contacts is not None:
                        self.pipe.collide(self.state_0, self.contacts)
                    self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
                    if dev and hooks.device_post is not None:
                        hooks.device_post()
                    if coupled_probe:
                        self._swap()
                        mpm_builder.project_outside(self, dt)
                        self._swap()
                    self.state_1.clear_forces()
                    if dev:
                        hooks.device_forcing(self.state_1, dt)
                    if self.pipe is not None and self.contacts is not None:
                        self.pipe.collide(self.state_1, self.contacts)
                    self.solver.step(self.state_1, self.state_0, self.control, self.contacts, dt)
                    if dev and hooks.device_post is not None:
                        hooks.device_post()
                    if coupled_probe:
                        mpm_builder.project_outside(self, dt)
            return capture.graph, graph_substeps
        except Exception as exc:
            self.extra["cuda_graph_capture_error"] = str(exc)[:180]
            return None, graph_substeps

    def launch_graph(self, graph: Any) -> None:
        import warp as wp  # noqa: PLC0415

        wp.capture_launch(graph)

    # ------------------------------------------------------------------
    # Contacts / reset
    # ------------------------------------------------------------------

    def extract_contacts(self) -> Optional[List[Dict[str, Any]]]:
        """World-0 contact records: local body indices (``-1`` world), point, normal, normal force, gap."""
        if self.backend == "steel":
            return rigid_builder.steel_extract_contacts(self)
        return rigid_builder.mujoco_extract_contacts(self)

    def reset(self) -> None:
        """Clear solver warm-starts / histories and the generic graph cache; rewinds the step counter."""
        mjw_data = getattr(self.solver, "mjw_data", None)
        if mjw_data is not None:
            qacc_ws = getattr(mjw_data, "qacc_warmstart", None)
            if qacc_ws is not None and hasattr(qacc_ws, "zero_"):
                try:
                    qacc_ws.zero_()
                except Exception:
                    pass
        if self.solver is not None and hasattr(self.solver, "reset"):
            self.solver.reset()
        self._step_graph = None
        self._step_graph_s0_id = 0
        self._step_graph_steps = 0
        self.step_index = 0
        self.sim_time = 0.0

