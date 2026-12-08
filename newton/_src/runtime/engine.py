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

from .builders import continuum_geometry, coupled_builder, elastic_builder, mpm_builder, rigid_builder, routing
from .builders import legacy_calibration as LC
from .builders import rigid_conditioning as RC
from .builders.rigid_device import SLICE_HOLD_FAST, SLICE_HOLD_SLOW, SLICE_NONE
from .diagnostics import AgentDiagnosticsContract, TimeBreakdownMs
from .exports import ExportOptions, ExportRecorder, FrameSample
from .governor import RuntimeGovernor, RuntimeTelemetrySample
from .introspector import SceneDescriptor, SceneIntrospector
from .metadata import ModelMetadata
from .policy import ExecutionPlan, PolicySynthesizer, UserPreference
from .snapshot import EngineSnapshot, apply_param_overrides, restore_state, take_snapshot
from .validation import SceneValidationError, classify_error, validate_metadata

__all__ = [
    "PlannedScene",
    "StepHooks",
    "StepReport",
    "WillSimEngine",
    "continuum_clearance_gap_m",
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


def continuum_clearance_gap_m(metadata: ModelMetadata, preference: UserPreference) -> Optional[float]:
    """Rigid narrow-phase gap bound [m] of a rigid + continuum scene (``None`` when the scene has no clearance).

    Half the smallest positive authored clearance between a dynamic body inside a continuum cavity and the
    particle-colliding geometry around it (:func:`continuum_geometry.min_continuum_clearance_m`, evaluated at t0;
    touching pairs are ignored). Two surfaces across a clearance ``c`` whose per-shape gaps add up to at most ``c``
    form no speculative contact before they actually meet, so a body sliding in a bore is not braked by the far wall.
    """
    c = continuum_geometry.min_continuum_clearance_m(metadata, mpm_builder.voxel_size_m(metadata, preference))
    return None if c is None else 0.5 * float(c)


def prepare_builder(builder: Any, metadata: ModelMetadata, planned: PlannedScene) -> None:
    """Backend-specific model conditioning applied to a single-world builder before ``finalize()``.

    Rigid + MPM: every narrow-phase gap the builder carries is capped by :func:`continuum_clearance_gap_m`; the cap is
    applied only where it is smaller than the gap already assigned (the front-end's gap on this route; the Stage 3.1
    contact gap is derived for the Steel route).
    """
    backend = planned.backend
    if backend == "steel":
        rigid_builder.prepare_steel_builder(builder, metadata, planned.preference)
    elif backend == "coupled_rigid_mpm":
        bound = continuum_clearance_gap_m(metadata, planned.preference)
        if bound is not None:
            if hasattr(builder, "rigid_gap") and bound < float(builder.rigid_gap):
                builder.rigid_gap = bound
            if hasattr(builder, "shape_gap") and isinstance(builder.shape_gap, list):
                builder.shape_gap = [min(float(g), bound) for g in builder.shape_gap]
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
        exports: On-demand Agent exports (:class:`ExportOptions`; all off by default: no sampling, no host reads).

    Raises:
        SceneValidationError: The metadata fails compile-time validation (missing fields, unit conflicts, severe initial
            penetration); nothing is built.
        UnsupportedChannelError: The media mix needs a coupler the engine does not implement.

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
        exports: Optional[ExportOptions] = None,
    ) -> None:
        self.model = model
        self.metadata = metadata
        self.preference = preference or UserPreference()
        self.device = device if device is not None else getattr(model, "device", None)
        self.volume_recovery_time_s = volume_recovery_time_s

        # Compile-time validation: stop with an attributed error before any solver is built
        issues = validate_metadata(metadata)
        if any(i.severity == "error" for i in issues):
            raise SceneValidationError(issues)
        # A media mix without a coupler raises UnsupportedChannelError (routing.base_architecture)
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
        # Dynamic CFL (steel): bound from the recipe, current sub-cycling factor and world slicing
        self.cfl_bound: Optional[Dict[str, Any]] = None
        self.cfl_K: int = 1
        self.cfl_any_slow: bool = False
        self._cfl_frame_step: int = -1
        # CFL diagnostics (host side, from the frame readback): substeps run per level, largest ratio read back
        self._cfl_k_hist: Dict[int, int] = {}
        self._cfl_eta_seen: Optional[float] = None
        self._cfl_tally: bool = False
        # Device pruning / CFL sampling state (rigid_device.RigidRuntime), owned by the steel assembler
        self.rigid_rt: Any = None
        self.steel_observables: Any = None
        # Sub-cycled calls of fast worlds step a second solver with its own history (None: one solver)
        self.solver_fast: Any = None
        self.steel_observables_fast: Any = None
        self.steel_observables_last: Any = None
        self.capacity_override_initial: Optional[int] = None
        self.contact_resize_count: int = 0
        self.row_resize_count: int = 0
        self.mujoco_cfg: Optional[Dict[str, Any]] = None
        self.mpm_recipe: Optional[Dict[str, Any]] = None
        self.mpm_projection_state: Any = None
        self.device_springs_launched: bool = False
        self.profile_stages: bool = False
        self._device_springs: Optional[Dict[str, Any]] = None
        self._solver_owns_springs: bool = False
        self._steel_graphs: Dict[Tuple[int, int, float, int, bool], Tuple[Any, bool]] = {}
        self._step_graph: Any = None
        self._step_graph_dt: float = 0.0
        self._step_graph_s0_id: int = 0
        self._step_graph_steps: int = 0
        self._graph_failed: bool = False
        self._stage_ms: Dict[str, float] = {"collision": 0.0, "solve": 0.0}
        self._started = False
        self.validation_warnings: List[Dict[str, Any]] = [i.to_dict() for i in issues]
        self.last_error: Optional[BaseException] = None
        self._crashed_ever = False
        self.exports = ExportOptions()
        self._recorder: Optional[ExportRecorder] = None
        self.configure_exports(exports)

        self.solver, self.pipe = self._instantiate()
        if self.backend == "steel":
            self._init_fast_solver()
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
            # Cloth + continuum without a dynamic body: the tri-media coordinator (no wrench buffers, no rigid-soft
            # stiffness, cloth prefix view, kinematic liner), adopted by the v1.1 Step 3 A/B over the proxy route
            return coupled_builder.instantiate_coupled_trimedia(self)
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
        elif self.backend in ("coupled_rigid_mpm", "coupled_trimedia") or self._coupled_n_continuum():
            if hasattr(self.solver, "enrich_state"):
                self.solver.enrich_state(self.state_0)
                self.solver.enrich_state(self.state_1)

    def _init_fast_solver(self) -> None:
        """Second solver for the sub-cycled calls of world-sliced batches (dynamic CFL over several worlds).

        A call advancing only the fast worlds still runs the solver over every world and the hold restores the slow
        ones, but the solver's step history (persistent friction patches, limit rebounds) would record the discarded
        motion. Stepping those calls with their own solver leaves the slow worlds' history to the calls that advance
        them, exactly as in a batch that never sub-cycles.
        """
        self.solver_fast = None
        rt = self.rigid_rt
        if rt is None or not rt.cfl_active or int(self.metadata.num_worlds) <= 1 or self.solver is None:
            return
        try:
            self.solver_fast = rigid_builder.build_steel_solver(self.model, self.steel_cfg)
        except Exception as exc:  # one solver for every call: slices then share the step history
            self.extra["steel_fast_solver_error"] = str(exc)[:180]

    def _init_steel_observables(self) -> None:
        self.steel_observables = None
        self.steel_observables_fast = None
        self.steel_observables_last = None
        if self.solver is None or self.contacts is None or self.backend != "steel":
            return
        import newton  # noqa: PLC0415

        try:
            self.steel_observables = self.solver.observables(
                [newton.solvers.SolverBase.ObservableKind.CONTACT_F],
                contacts=self.contacts,
            )
            if self.solver_fast is not None:
                self.steel_observables_fast = self.solver_fast.observables(
                    [newton.solvers.SolverBase.ObservableKind.CONTACT_F],
                    contacts=self.contacts,
                )
        except Exception as exc:
            self.steel_observables = None
            self.steel_observables_fast = None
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
            "steel_cfl_substeps": int(self.cfl_K),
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

    def _coupled_n_continuum(self) -> bool:
        """Cloth + continuum scene running the SolverCoupledN tri-media coordinator."""
        return self.backend == "coupled_cloth_mpm" and getattr(self.solver, "mpm_solver", None) is not None

    def readback_view(self) -> Any:
        """Read-only handles for measurement code (primary solver, contacts, MPM solver, model)."""
        from types import SimpleNamespace  # noqa: PLC0415

        mpm = None
        if self.backend == "implicit_mpm":
            mpm = self.solver
        elif getattr(self.solver, "mpm_solver", None) is not None:
            # SolverCoupledN routes (rigid + MPM, tri-media, cloth + MPM)
            mpm = self.solver.mpm_solver
        return SimpleNamespace(
            solver=self.solver,
            mpm_solver=mpm,
            contacts=self.contacts,
            model=self.model,
            mjw_model=getattr(self.solver, "mjw_model", None),
            mjw_data=getattr(self.solver, "mjw_data", None),
        )

    def emitted_particle_counts(self) -> Dict[int, int]:
        """Particles each inflow emitter has released per world, keyed by its first pool particle.

        The released particles are the prefix ``[begin, begin + count)`` of the pool. Host read of two integers per
        emitter: for measurement between steps (never called while stepping).
        """
        mpm = self.readback_view().mpm_solver
        return {int(em.begin): int(em.released_count()) for em in getattr(mpm, "particle_emitters", ())}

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
        detail: Dict[str, Any] = {}
        if self.last_error is not None:
            lines = str(self.last_error).splitlines()
            detail["error"] = f"{type(self.last_error).__name__}: {lines[0] if lines else ''}"
        if self.validation_warnings:
            detail["validation_warnings"] = self.validation_warnings
        report = AgentDiagnosticsContract.build_report(
            self.descriptor,
            self.plan,
            timing=timing_brk,
            governor_signals=list(self.governor.signals_log),
            metrics=met,
            error_source=self.error_source(),
            error_detail=detail,
        )
        return report.to_dict()

    # ------------------------------------------------------------------
    # Agent interface: on-demand exports, snapshots and forks, error attribution
    # ------------------------------------------------------------------

    def configure_exports(self, options: Optional[ExportOptions]) -> None:
        """(Re)configure the on-demand exports (:class:`ExportOptions`); ``None`` or all-off removes the recorder."""
        self.exports = options or ExportOptions()
        self._recorder = ExportRecorder(self.exports) if self.exports.any_enabled else None
        if self.exports.time_breakdown:
            # Stage timers synchronize around each stage: only when this export is requested
            self.profile_stages = True

    def export_report(self) -> Dict[str, Any]:
        """JSON-serializable exports recorded so far (empty dict when every export is off)."""
        if self._recorder is None:
            return {}
        return self._recorder.report(self.stage_breakdown_ms() if self.exports.time_breakdown else None)

    def export_trajectory(self, npz_path: Optional[str] = None) -> Dict[str, Any]:
        """``trajectory_4d`` arrays (frame axis first); written to ``npz_path`` when given."""
        if self._recorder is None or not self.exports.trajectory_4d:
            return {}
        if npz_path:
            self._recorder.save_trajectory(npz_path)
        return self._recorder.trajectory()

    def _continuum_cavities(self) -> List[Optional[Tuple[Any, Any]]]:
        """Inner volume of the static open container each continuum entity starts in (overflow events)."""
        import numpy as np  # noqa: PLC0415

        boxes = []
        for p in self.metadata.primitives:
            if not (p.is_static and p.kind == "open_box"):
                continue
            d = p.dims or {}
            ins = d.get("inner_size_m")
            if not ins:
                continue
            lx, ly, lz = (float(v) for v in ins[:3])
            z0 = float(p.pos[2]) if bool(d.get("origin_bottom", True)) else float(p.pos[2]) - 0.5 * lz
            lo = np.array([float(p.pos[0]) - 0.5 * lx, float(p.pos[1]) - 0.5 * ly, z0])
            hi = np.array([float(p.pos[0]) + 0.5 * lx, float(p.pos[1]) + 0.5 * ly, z0 + lz])
            boxes.append((lo, hi))
        out: List[Optional[Tuple[Any, Any]]] = []
        for fl in self.metadata.fluids:
            c = 0.5 * (np.asarray(fl.init_box_min[:3], dtype=float) + np.asarray(fl.init_box_max[:3], dtype=float))
            out.append(next(((lo, hi) for lo, hi in boxes if np.all(c >= lo) and np.all(c <= hi)), None))
        return out

    def _export_sample(self) -> FrameSample:
        """Host frame of the latest state for the recorder (export path only: synchronizes once)."""
        import numpy as np  # noqa: PLC0415

        s = self.state_0
        m = self.model

        def host(arr):
            return None if arr is None else np.asarray(arr.numpy())

        g = self.metadata.gravity
        sample = FrameSample(t=float(self.sim_time), gravity=np.asarray(g[:3], dtype=np.float64))
        if getattr(s, "body_q", None) is not None and len(s.body_q) > 0:
            sample.body_q = host(s.body_q)
            sample.body_qd = host(getattr(s, "body_qd", None))
            sample.body_mass = host(getattr(m, "body_mass", None))
        if getattr(s, "particle_q", None) is not None and len(s.particle_q) > 0:
            sample.particle_q = host(s.particle_q)
            sample.particle_qd = host(getattr(s, "particle_qd", None))
            sample.particle_mass = host(getattr(m, "particle_mass", None))
            flags = host(getattr(m, "particle_flags", None))
            sample.particle_active = None if flags is None else (flags & 1) != 0
            mpm_state = getattr(s, "mpm", None)
            stress = getattr(mpm_state, "particle_stress", None) if mpm_state is not None else None
            if stress is not None and len(stress) == len(s.particle_q):
                st = host(stress).reshape(len(s.particle_q), -1)
                sample.particle_stress_norm = np.linalg.norm(st, axis=1)
        for i, df in enumerate(self.metadata.deformables):
            a, b = int(df.particle_range[0]), int(df.particle_range[1])
            tris = None if df.tris is None else np.asarray(df.tris, dtype=np.int64).reshape(-1, 3)
            if tris is not None and tris.size and int(tris.max()) >= b - a:
                tris = tris - a  # global indices -> local
            sample.deformables.append((f"deformable[{i}]", a, b, tris))
        for i, (fl, cav) in enumerate(zip(self.metadata.fluids, self._continuum_cavities())):
            a, b = int(fl.particle_range[0]), int(fl.particle_range[1])
            sample.continua.append((f"continuum[{i}]", a, b, float(fl.density_kg_m3), cav))
        if self.backend in ("steel", "mujoco") and (self.exports.spatial_hotspots or self.exports.event_timeline):
            try:
                recs = self.extract_contacts()
            except Exception:
                recs = None
            if recs is not None:
                sample.contacts = [dict(r) for r in recs]
        return sample

    def _snapshot_roots(self) -> Dict[str, Any]:
        return {
            "state_0": self.state_0,
            "state_1": self.state_1,
            "control": self.control,
            "contacts": self.contacts,
            "model": self.model,
            "solver": self.solver,
            "solver_fast": self.solver_fast,
        }

    def save_snapshot(self) -> EngineSnapshot:
        """Host copy of the full mutable state (states, control, contacts, model arrays and solver internals)."""
        if not self._started:
            self.start()
        return take_snapshot(self._snapshot_roots(), sim_time=self.sim_time, step_index=self.step_index, backend=self.backend)

    def restore_snapshot(self, snapshot: EngineSnapshot) -> Dict[str, List[str]]:
        """Write a snapshot back in place (same backend); captured step graphs are rebuilt on the next step.

        Returns the restored and skipped keys (arrays reallocated since the snapshot are skipped).
        """
        if snapshot.backend != self.backend:
            raise ValueError(f"snapshot of backend {snapshot.backend!r} cannot restore a {self.backend!r} engine")
        if not self._started:
            self.start()
        out = restore_state(self._snapshot_roots(), snapshot)
        self.sim_time = float(snapshot.sim_time)
        self.step_index = int(snapshot.step_index)
        self._step_graph = None
        self._step_graph_s0_id = 0
        self._step_graph_steps = 0
        self._steel_graphs = {}
        return out

    def fork_from_snapshot(self, snapshot: EngineSnapshot, param_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Continue from a snapshot with changed parameters (in place; save the parent's results first).

        ``param_overrides`` keys: ``"model.<array>"`` (broadcast into a model array, the solver is notified with the
        model's update flags) and ``"preference.<field>"`` (:class:`UserPreference`; the plan and the solver stack are
        rebuilt before the snapshot is restored, internals of changed shape are skipped). Returns the restore report.
        """
        overrides = dict(param_overrides or {})
        unknown = [k for k in overrides if not (k.startswith("model.") or k.startswith("preference."))]
        if unknown:
            raise KeyError(f"unsupported override keys {unknown}: use 'model.<array>' or 'preference.<field>'")
        pref_over = {k.split(".", 1)[1]: v for k, v in overrides.items() if k.startswith("preference.")}
        if pref_over:
            self.preference = dataclasses.replace(self.preference, **pref_over)
            planned = plan_scene(self.metadata, self.preference)
            self.descriptor, self.plan, self.backend = planned.descriptor, planned.plan, planned.backend
            self.solver, self.pipe = self._instantiate()
            if self.backend == "steel":
                self._init_fast_solver()
            self.legacy_arch = routing.BACKEND_TO_LEGACY[self.backend]
            self.contacts = None
            self._started = False
            self._ensure_states()
            self.start()
        out = self.restore_snapshot(snapshot)
        changed = apply_param_overrides(self.model, {k: v for k, v in overrides.items() if k.startswith("model.")})
        notify = getattr(self.solver, "notify_model_changed", None)
        if changed and callable(notify):
            flags = 0
            get_flags = getattr(self.model, "get_attribute_update_flags", None)
            for name in changed:
                flags |= int(get_flags(name)) if callable(get_flags) else -1
            notify(flags)
        out["model_overrides"] = changed
        out["preference_overrides"] = sorted(pref_over)
        return out

    def error_source(self) -> str:
        """Failure attribution of the run so far (:data:`validation.ERROR_SOURCES`)."""
        return classify_error(self.last_error, crashed=self._crashed_ever)

    # ------------------------------------------------------------------
    # Contact capacity (RuntimeGovernor watermark)
    # ------------------------------------------------------------------

    def _rebuild_steel(self) -> None:
        """Rebuild the steel pipeline, contacts and solver(s) from ``steel_cfg`` (captured graphs are dropped)."""
        self.solver, self.pipe = rigid_builder.build_steel_pipeline_and_solver(self.model, self.steel_cfg)
        if self.solver_fast is not None:
            self.solver_fast = rigid_builder.build_steel_solver(self.model, self.steel_cfg)
        self.contacts = self.pipe.contacts()
        self._init_steel_observables()
        self._step_graph = None
        self._steel_graphs = {}
        self._step_graph_s0_id = 0
        self._step_graph_steps = 0

    def resize_contact_buffers(self, new_cap: int) -> None:
        """Rebuild the steel pipeline, contacts and solver at a new contact capacity (zero dropped contacts).

        Only the global contact buffer grows: the per-world free-body rows follow the scene's contacts (see
        :meth:`_maybe_grow_free_body_rows`), so the sweep's shared memory does not depend on the buffer capacity.
        """
        if self.model is None or self.backend != "steel":
            return
        self.steel_cfg["contact_max"] = int(new_cap)
        self._rebuild_steel()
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

    def _maybe_grow_free_body_rows(self) -> bool:
        """Grow the per-world free-body rows after a world requested more than allocated (dynamic resize).

        Runs at host polls only (the overflow itself was counted by the poll); the rebuilt solver holds the demand
        with geometric headroom.
        """
        if self.solver is None or self.model is None or self.backend != "steel":
            return False
        if not self.plan.buffers.allow_dynamic_resize:
            return False
        demands = [rigid_builder.steel_row_demand(s) for s in (self.solver, self.solver_fast) if s is not None]
        demand = max((d for d in demands if d is not None), default=None)
        if demand is None:
            return False
        self.steel_cfg["fb_max"] = int(rigid_builder.grown_free_body_constraint_max(demand, int(self.steel_cfg["fb_max"])))
        self._rebuild_steel()
        self.row_resize_count += 1
        self.extra["steel_free_body_constraint_max"] = int(self.steel_cfg["fb_max"])
        self.extra["steel_row_resize_count"] = int(self.row_resize_count)
        return True

    def ensure_contact_capacity(self) -> bool:
        """Grow the contact capacity now if the last collision pass crossed the watermark (steel backend)."""
        return self._maybe_resize_rigid_contacts(recollide_if_overflow=True)

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def _poll(self) -> None:
        if self.backend == "steel":
            overflows = int(self.report.buffer_overflow_count)
            rigid_builder.steel_poll(self)
            if int(self.report.buffer_overflow_count) > overflows:
                # Only a flagged poll reads the per-world row requests (no extra readback otherwise)
                self._maybe_grow_free_body_rows()
        elif self.backend in ("elastic_ogc", "coupled_rigid_elastic"):
            elastic_builder.ogc_poll(self)
        else:
            rigid_builder.mujoco_poll(self)
        self.report.polled = True

    def _record_crash(self, exc: BaseException) -> None:
        self.last_error = exc
        self._crashed_ever = True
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

    @staticmethod
    def _sync_device() -> None:
        """Device synchronization of the stage timers (a no-op on hosts without Warp)."""
        try:
            import warp as wp  # noqa: PLC0415
        except ImportError:
            return
        wp.synchronize_device()

    def _solver_step(self, s_in: Any, s_out: Any, dt: float, observables: Any = None, solver: Any = None) -> None:
        solver = self.solver if solver is None else solver
        if self.profile_stages:
            self._sync_device()
            t0 = time.perf_counter()
        if observables is not None:
            solver.step(s_in, s_out, self.control, self.contacts, dt, observables=observables)
        else:
            solver.step(s_in, s_out, self.control, self.contacts, dt)
        if self.profile_stages:
            self._sync_device()
            self._stage_ms["solve"] += 1000.0 * (time.perf_counter() - t0)

    def _collide(self, state: Any) -> None:
        if self.profile_stages:
            self._sync_device()
            t0 = time.perf_counter()
        self.pipe.collide(state, self.contacts)
        if self.profile_stages:
            self._sync_device()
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
        rec = self._recorder
        if rec is not None and not timing_mode and self.exports.any_sampled and rec.due(self.sim_time):
            rec.observe(self._export_sample())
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
            if hooks.host_post is not None:
                hooks.host_post(self.sim_time)
            # Poll per substep only for short chunks (no adapter-injected syncs in pure timing)
            if (not timing) and (n <= LC.POLL_EVERY_SUBSTEP_MAX_CHUNK or s_i == n - 1):
                self._poll()

    # ------------------------------------------------------------------
    # Steel substeps: dynamic CFL sub-cycling, world slicing, pruning
    # ------------------------------------------------------------------

    def _frame_substeps(self) -> int:
        return max(1, int(self.preference.substeps_per_frame))

    def _cfl_live(self, timing: bool) -> bool:
        """Frame-boundary CFL readback runs (CUDA sampling active, not a pure-timing run)."""
        rt = self.rigid_rt
        return bool(rt is not None and rt.cfl_active and not timing)

    def _steel_calls(self, dt: float) -> List[Tuple[float, int, int]]:
        """Solver calls ``(dt_call, slice_mode, K)`` of one substep at the current CFL level.

        With slow and fast worlds in one batch, the slow worlds advance in one call at ``dt`` (fast worlds held) and the
        fast worlds in ``K`` calls at ``dt / K`` (slow worlds held), so every world keeps its own step.
        """
        k = max(1, int(self.cfl_K))
        if k == 1:
            return [(dt, SLICE_NONE, 1)]
        if self.cfl_any_slow:
            return [(dt, SLICE_HOLD_FAST, 1)] + [(dt / k, SLICE_HOLD_SLOW, k)] * k
        return [(dt / k, SLICE_NONE, k)] * k

    def _cfl_boundary(self, live: bool) -> None:
        """At a frame boundary: publish this frame's CFL summary and read it back (previous frame's event only)."""
        spf = self._frame_substeps()
        if not live or self.step_index <= 0 or self.step_index % spf != 0 or self._cfl_frame_step == self.step_index:
            return
        self._cfl_frame_step = self.step_index
        rt = self.rigid_rt
        rt.publish_frame()
        got = rt.read_frame()
        if got is None or self.cfl_bound is None:
            return
        eta_max, v_max, any_slow = got
        self._cfl_eta_seen = max(self._cfl_eta_seen or 0.0, float(eta_max))
        k_new = max(1, min(int(self.cfl_bound["k_max"]), RC.cfl_level(eta_max)))
        self.cfl_any_slow = bool(any_slow and k_new > 1 and int(self.metadata.num_worlds) > 1)
        self.cfl_K = k_new
        self.steel_cfl_substeps = k_new
        self.governor.observe_cfl(
            RuntimeTelemetrySample(
                step=int(self.step_index),
                hotspot_cfl_ratio=float(eta_max),
                max_body_speed_m_s=float(v_max),
                min_feature_thickness_m=float(self.cfl_bound["min_feature_thickness_m"]),
            ),
            k_new,
        )

    def _steel_substep(
        self, dt: float, hooks: StepHooks, *, capture: bool, use_obs: bool = False, check_resize: bool = False
    ) -> None:
        """One substep: forcing, collision and solve per sub-cycle call, then pruning / CFL sampling (capturable)."""
        dev = hooks.device_forcing is not None
        calls = self._steel_calls(dt)
        rt = self.rigid_rt
        if rt is not None:
            rt.begin_substep()
        for c_i, (dt_c, mode, k) in enumerate(calls):
            last = c_i == len(calls) - 1
            self.state_0.clear_forces()
            if capture:
                if dev:
                    hooks.device_forcing(self.state_0, dt_c)
            else:
                self._apply_forcing(self.state_0, dt_c, hooks)
            if self.pipe is not None and self.contacts is not None:
                if capture:
                    self.pipe.collide(self.state_0, self.contacts)
                else:
                    self._collide(self.state_0)
                    if check_resize and last:
                        self._maybe_resize_rigid_contacts(recollide_if_overflow=True)
            if rt is not None and c_i == 0:
                # Islands from the substep's start state, whatever the sub-cycling schedule of the batch
                rt.label_islands(self.contacts, self.model.shape_body)
            # Sub-cycled calls (fast worlds) step the second solver when there is one
            fast = k > 1 and self.solver_fast is not None
            solver = self.solver_fast if fast else self.solver
            if self.cfl_bound is not None:
                # Speculative allowance of this call: base gap plus the bounded sweep of one call
                solver.contact_gap_gate = RC.cfl_gap_gate(self.cfl_bound, k)
            # Fetch observables AFTER any resize so the handle is never stale
            obs_cur = None
            if use_obs and last:
                obs_cur = self.steel_observables_fast if fast else self.steel_observables
                self.steel_observables_last = obs_cur
            if capture:
                solver.step(self.state_0, self.state_1, self.control, self.contacts, dt_c)
            else:
                try:
                    self._solver_step(self.state_0, self.state_1, dt_c, observables=obs_cur, solver=solver)
                except Exception as exc:
                    self._record_crash(exc)
                    raise
            if rt is not None:
                rt.post_solve(self.state_0, self.state_1, dt_c, mode)
            self._swap()
        if dev and hooks.device_post is not None:
            hooks.device_post()
        if rt is not None:
            rt.end_substep(self.state_0)
        if not capture:
            self._tally_cfl(1)
        self.step_index += 1
        self.sim_time += dt
        if (not capture) and self.metadata.kinematic_bodies and hooks.host_kinematics is not None:
            hooks.host_kinematics(self.sim_time)

    def _steel_graph(self, steps: int, dt: float, hooks: StepHooks) -> Tuple[Any, bool]:
        """Captured graph of ``steps`` substeps at the current CFL level (cached).

        ``flips`` marks graphs that end on the other ping-pong buffer.
        """
        import warp as wp  # noqa: PLC0415

        key = (id(self.state_0), int(steps), round(float(dt), 10), int(self.cfl_K), bool(self.cfl_any_slow))
        entry = self._steel_graphs.get(key)
        if entry is None:
            s0, s1, idx, t = self.state_0, self.state_1, self.step_index, self.sim_time
            wp.synchronize()
            try:
                with wp.ScopedCapture() as cap:
                    for _ in range(int(steps)):
                        self._steel_substep(dt, hooks, capture=True)
                flips = self.state_0 is not s0
            finally:
                # Capture records without executing: restore the host-side buffer and step bookkeeping
                self.state_0, self.state_1, self.step_index, self.sim_time = s0, s1, idx, t
            entry = (cap.graph, flips)
            self._steel_graphs[key] = entry
            self._step_graph = cap.graph
            self._step_graph_dt = dt
            self._step_graph_s0_id = id(s0)
            self._step_graph_steps = int(steps)
        return entry

    def _launch_steel_graph(self, entry: Tuple[Any, bool], steps: int, dt: float) -> None:
        import warp as wp  # noqa: PLC0415

        graph, flips = entry
        wp.capture_launch(graph)
        if flips:
            self._swap()
        self._tally_cfl(int(steps))
        self.step_index += int(steps)
        self.sim_time += int(steps) * dt

    def _run_steel_chunk_graphed(self, m: int, dt: float, hooks: StepHooks) -> None:
        """Advance ``m`` substeps (within one CFL frame) through cached CUDA graphs."""
        rem = int(m)
        if len(self._steel_calls(dt)) == 1:
            # One call per substep: even ping-pong chunks keep the s0/s1 parity (no recapture)
            if rem >= 2:
                graph_pairs = LC.GRAPH_PAIRS_LARGE if rem >= LC.GRAPH_PAIRS_LARGE_MIN_STEPS else (
                    LC.GRAPH_PAIRS_MEDIUM if rem >= LC.GRAPH_PAIRS_MEDIUM_MIN_STEPS else 1
                )
                graph_steps = 2 * graph_pairs
                entry = self._steel_graph(graph_steps, dt, hooks)
                for _ in range(rem // graph_steps):
                    self._launch_steel_graph(entry, graph_steps, dt)
                rem -= graph_steps * (rem // graph_steps)
            for _ in range(rem):
                self._steel_substep(dt, hooks, capture=False)
            return
        # Sub-cycled substeps: one graph per substep (two when a substep ends on the other buffer)
        for _ in range(rem):
            self._launch_steel_graph(self._steel_graph(1, dt, hooks), 1, dt)

    def _tally_cfl(self, steps: int) -> None:
        """Count ``steps`` substeps at the current CFL level (scoring runs only; host bookkeeping, no device read)."""
        if self._cfl_tally:
            k = int(self.cfl_K)
            self._cfl_k_hist[k] = self._cfl_k_hist.get(k, 0) + int(steps)

    def _publish_cfl_diagnostics(self) -> None:
        """``steel_cfl_k_hist`` (substeps per sub-cycling factor) and, once a frame was read back, ``steel_cfl_eta_max``
        (largest CFL ratio read back at a frame boundary) in ``extra``."""
        if self.cfl_bound is None or not self._cfl_k_hist:
            return
        self.extra["steel_cfl_k_hist"] = {str(k): int(v) for k, v in sorted(self._cfl_k_hist.items())}
        if self._cfl_eta_seen is not None:
            self.extra["steel_cfl_eta_max"] = round(float(self._cfl_eta_seen), 6)

    def _step_steel(self, n: int, hooks: StepHooks, timing: bool) -> None:
        self._cfl_tally = not timing
        try:
            self._step_steel_chunks(n, hooks, timing)
        finally:
            self._cfl_tally = False
            self._publish_cfl_diagnostics()

    def _step_steel_chunks(self, n: int, hooks: StepHooks, timing: bool) -> None:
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
        live = self._cfl_live(timing)
        spf = self._frame_substeps()
        start_index = self.step_index

        # Multi-substep CUDA graph chunks (frame-aligned while the CFL level is read back); an even observable tail
        obs = None if timing else self.steel_observables
        tail_obs = LC.STEEL_OBSERVABLE_TAIL_STEPS if (obs is not None and n >= LC.STEEL_GRAPH_CHUNK_MIN_STEPS) else (0 if obs is None else n)
        can_graph = bool(
            (n - tail_obs) >= 2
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
                            self._cfl_boundary(live)
                            self._steel_substep(dt, hooks, capture=False, check_resize=True)
                        rem -= warm
                    while rem > 0:
                        self._cfl_boundary(live)
                        chunk = min(rem, spf - self.step_index % spf) if live else rem
                        self._run_steel_chunk_graphed(chunk, dt, hooks)
                        rem -= chunk
                    for t_i in range(tail_obs):
                        self._cfl_boundary(live)
                        is_last = t_i == tail_obs - 1
                        if is_last and getattr(self.state_0, "body_q", None) is not None and len(self.state_0.body_q) > 0:
                            self.prev_body_q_np = self.state_0.body_q.numpy().copy()
                        self._steel_substep(dt, hooks, capture=False, use_obs=is_last)
                    self._maybe_resize_rigid_contacts(recollide_if_overflow=False)
                    self._poll()
                    return
            except Exception:
                self._step_graph = None
                self._steel_graphs = {}
                self._step_graph_s0_id = 0
                self._step_graph_steps = 0
                self._graph_failed = True

        # Eager substeps (also the remainder after a failed graph capture)
        use_obs = not timing
        n_left = max(0, n - (self.step_index - start_index))
        for s_i in range(n_left):
            self._cfl_boundary(live)
            is_last = s_i == n_left - 1
            if (not timing) and is_last:
                if getattr(self.state_0, "body_q", None) is not None and len(self.state_0.body_q) > 0:
                    self.prev_body_q_np = self.state_0.body_q.numpy().copy()
            check_r = need_eager_resize_guard or ((not timing) and is_last)
            self._step_steel_single(dt, hooks, use_obs=use_obs, check_resize=check_r)
            if (not timing) and (n_left <= LC.POLL_EVERY_SUBSTEP_MAX_CHUNK or is_last):
                self._poll()

    def _step_steel_single(self, dt: float, hooks: StepHooks, *, use_obs: bool, check_resize: bool) -> None:
        self._steel_substep(dt, hooks, capture=False, use_obs=use_obs, check_resize=check_resize)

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
            # One call per substep: the usual ping-pong pairs; sub-cycled substeps: one pair (fixed CFL level)
            graph_pairs = LC.TIMING_GRAPH_PAIRS if len(self._steel_calls(dt)) == 1 else 1
            graph_substeps = 2 * graph_pairs
            s0, s1, idx, t = self.state_0, self.state_1, self.step_index, self.sim_time
            try:
                with wp.ScopedCapture() as capture:
                    for _ in range(graph_substeps):
                        self._steel_substep(dt, hooks, capture=True)
                graph = capture.graph
            except Exception as exc:
                self.extra["cuda_graph_capture_error"] = str(exc)[:220]
                graph = None
            # The capture records an even number of ping-pong calls; keep the host-side bookkeeping unchanged
            self.state_0, self.state_1, self.step_index, self.sim_time = s0, s1, idx, t
            return graph, graph_substeps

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
                    self.state_1.clear_forces()
                    if dev:
                        hooks.device_forcing(self.state_1, dt)
                    if self.pipe is not None and self.contacts is not None:
                        self.pipe.collide(self.state_1, self.contacts)
                    self.solver.step(self.state_1, self.state_0, self.control, self.contacts, dt)
                    if dev and hooks.device_post is not None:
                        hooks.device_post()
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
        for solver in (self.solver, self.solver_fast):
            if solver is not None and hasattr(solver, "reset"):
                solver.reset()
        if self.rigid_rt is not None:
            self.rigid_rt.reset()
        if self.cfl_bound is not None:
            self.cfl_K = int(self.cfl_bound["k0"])
            self.cfl_any_slow = (
                rigid_builder.initial_any_slow(self.cfl_bound, int(self.metadata.num_worlds))
                if self.rigid_rt is not None
                else False
            )
            self.steel_cfl_substeps = self.cfl_K
            self._cfl_frame_step = -1
            self._cfl_k_hist = {}
            self._cfl_eta_seen = None
        self._step_graph = None
        self._step_graph_s0_id = 0
        self._step_graph_steps = 0
        self.step_index = 0
        self.sim_time = 0.0

