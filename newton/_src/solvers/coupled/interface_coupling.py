# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material-agnostic 3-Tier Asynchronous Coupling operators for SolverCoupledN (Layer 3).

Provides physics-invariant routing and numerical operators governed strictly by dimensionless
invariants (impedance ratio ``Z``, time-scale ratio ``T``, interface DOFs ``n_gamma``):
  - Tier A (``Z << 1``): Explicit momentum-conserving sub-cycling + 2nd-order predictor.
  - Tier B (``Z ~ O(1)`` or high-DOF/non-smooth): Local Robin impedance stabilization +
    Matrix-Free low-rank Interface Quasi-Newton / Anderson acceleration (IQN-ILS).
  - Tier C (``Z >> 1`` and compact ``n_gamma <= 64``): Exact compact local Schur complement.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

CouplingTier = Literal[
    "tier_a_explicit_substep",
    "tier_b_robin_anderson",
    "tier_c_local_schur",
]

__all__ = [
    "MAX_SCHUR_DOFS",
    "CouplingTier",
    "InterfaceExchangeSummary",
    "select_coupling_tier",
    "InterfaceAndersonAccelerator",
    "CompactLocalSchurSolver",
    "ConservativeImpulseWindow",
]


#: Largest interface dimension handled by a dense exact local Schur complement.
MAX_SCHUR_DOFS = 64


def select_coupling_tier(
    impedance_ratio_Z: float,
    interface_dofs: int,
    timescale_ratio_T: float = 1.0,
    *,
    is_nonsmooth: bool = False,
    z_low: float = 0.15,
    z_high: float = 5.0,
    max_schur_dofs: int = MAX_SCHUR_DOFS,
    exact_schur_available: bool = False,
) -> tuple[CouplingTier, str]:
    """Select coupling tier purely from dimensionless physical invariants and interface dimension.

    Respects the strict mathematical validity boundary of exact Schur complements:
    dense/exact Schur is chosen *only* when impedance contrast is high, interface DOFs are
    compact (``n_gamma <= max_schur_dofs``), and the inner operator is smooth/SPD.
    With ``exact_schur_available`` (a monolithic solver eliminates the interface exactly every
    Newton iteration), Tier C applies to any compact smooth interface regardless of ``Z``.
    """
    Z = max(float(impedance_ratio_Z), 0.0)
    n_g = max(int(interface_dofs), 0)
    T = max(float(timescale_ratio_T), 1.0)

    if exact_schur_available and 0 < n_g <= max_schur_dofs and not is_nonsmooth:
        return (
            "tier_c_local_schur",
            f"Exact monolithic local Schur available on a compact smooth interface (n_gamma={n_g} <= {max_schur_dofs}, Z={Z:.3g}).",
        )

    if Z < z_low:
        return (
            "tier_a_explicit_substep",
            f"Weak impedance reaction (Z={Z:.3g} < {z_low}, T={T:.2g}); 1-pass conservative sub-cycling suffices.",
        )
    if Z >= z_high and 0 < n_g <= max_schur_dofs and not is_nonsmooth:
        return (
            "tier_c_local_schur",
            f"High impedance contrast (Z={Z:.3g} >= {z_high}) on compact smooth interface (n_gamma={n_g} <= {max_schur_dofs}); exact local Schur complement.",
        )
    reason_bits = [f"Z={Z:.3g}"]
    if n_g > max_schur_dofs:
        reason_bits.append(f"diffuse interface n_gamma={n_g} > {max_schur_dofs}")
    if is_nonsmooth:
        reason_bits.append("non-smooth contact/plasticity")
    return (
        "tier_b_robin_anderson",
        "Robin impedance stabilization + matrix-free IQN-ILS Anderson (" + ", ".join(reason_bits) + ").",
    )


class InterfaceAndersonAccelerator:
    """Matrix-free low-rank Interface Quasi-Newton / Anderson accelerator (IQN-ILS, m=4..8).

    Constructs a low-rank secant approximation to the inverse interface Schur complement
    ``S^{-1}`` directly from the last ``window`` fixed-point residual pairs ``(x_k, r_k)``
    where ``r_k = G(x_k) - x_k``. Works in ``O(m^2 * n_gamma)`` time with zero inner-domain
    Jacobian assembly and full compatibility with non-smooth friction/plasticity.
    """

    def __init__(
        self,
        *,
        window: int = 6,
        omega0: float = 0.5,
        ridge: float = 1.0e-8,
    ) -> None:
        self.window = max(1, int(window))
        self.omega0 = float(np.clip(omega0, 0.05, 1.0))
        self.ridge = max(float(ridge), 1.0e-14)
        self._x_hist: deque[np.ndarray] = deque(maxlen=self.window + 1)
        self._r_hist: deque[np.ndarray] = deque(maxlen=self.window + 1)
        self.last_residual_norm: float = 0.0

    def reset(self) -> None:
        self._x_hist.clear()
        self._r_hist.clear()
        self.last_residual_norm = 0.0

    def step(self, x_k: np.ndarray, g_k: np.ndarray) -> np.ndarray:
        """Given iterate ``x_k`` and partitioned map output ``g_k = G(x_k)``, return ``x_{k+1}``."""
        x = np.asarray(x_k, dtype=np.float64).ravel()
        g = np.asarray(g_k, dtype=np.float64).ravel()
        r = g - x
        self.last_residual_norm = float(np.linalg.norm(r))

        self._x_hist.append(x.copy())
        self._r_hist.append(r.copy())

        m = len(self._r_hist) - 1
        if m == 0 or self.last_residual_norm < 1.0e-15:
            return (x + self.omega0 * r).reshape(np.asarray(x_k).shape)

        # Build secant difference matrices V = [dR_1, ..., dR_m], W = [dX_1, ..., dX_m]
        V = np.column_stack([self._r_hist[i + 1] - self._r_hist[i] for i in range(m)])
        W = np.column_stack([self._x_hist[i + 1] - self._x_hist[i] for i in range(m)])

        # Damped normal equations: (V^T V + ridge * trace_scale * I) c = V^T r
        VtV = V.T @ V
        scale = max(float(np.trace(VtV)) / max(m, 1), 1.0e-12)
        rhs = V.T @ r
        try:
            c = np.linalg.solve(VtV + (self.ridge * scale) * np.eye(m), rhs)
        except np.linalg.LinAlgError:
            c = np.linalg.lstsq(V, r, rcond=1.0e-6)[0]

        # IQN-ILS update: x_{k+1} = x_k + omega0 * (r_k - V c) - W c
        r_proj = r - V @ c
        x_next = x + self.omega0 * r_proj - W @ c
        return x_next.reshape(np.asarray(x_k).shape)


class CompactLocalSchurSolver:
    """Exact compact Schur complement solver for Tier C high-impedance interfaces (n_gamma <= 64).

    Solves the coupled 2-block system:
        [ A11  A12 ] [ dx1 ] = -[ g1 ]
        [ A21  A22 ] [ dx2 ]    [ g2 ]
    by forming the exact Schur complement ``S = A22 - A21 A11^{-1} A12``.
    """

    def __init__(self, reg_rel: float = 1.0e-10) -> None:
        self.reg_rel = float(reg_rel)

    def solve_block(
        self,
        A11: np.ndarray,
        A12: np.ndarray,
        A21: np.ndarray,
        A22: np.ndarray,
        g1: np.ndarray,
        g2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Eliminate block 1 and solve exact condensed Schur system on compact interface block 2."""
        A11_f = np.asarray(A11, dtype=np.float64)
        A12_f = np.asarray(A12, dtype=np.float64)
        A21_f = np.asarray(A21, dtype=np.float64)
        A22_f = np.asarray(A22, dtype=np.float64)
        g1_f = np.asarray(g1, dtype=np.float64)
        g2_f = np.asarray(g2, dtype=np.float64)

        n1 = A11_f.shape[0]
        n2 = A22_f.shape[0]

        # Solve A11 * [Y | y_g] = [A12 | g1] in one batched factorization (unbiased exact solve first)
        rhs_1 = np.column_stack([A12_f, g1_f])
        try:
            sol_1 = np.linalg.solve(A11_f, rhs_1)
        except np.linalg.LinAlgError:
            reg1 = self.reg_rel * max(1.0, float(np.max(np.abs(np.diag(A11_f)))))
            sol_1 = np.linalg.solve(A11_f + reg1 * np.eye(n1), rhs_1)
        Y = sol_1[:, :n2]
        y_g = sol_1[:, n2]

        S = A22_f - A21_f @ Y
        rhs_2 = -(g2_f - A21_f @ y_g)
        try:
            dx2 = np.linalg.solve(S, rhs_2)
        except np.linalg.LinAlgError:
            reg2 = self.reg_rel * max(1.0, float(np.max(np.abs(np.diag(S)))))
            dx2 = np.linalg.solve(S + reg2 * np.eye(n2), rhs_2)
        dx1 = -(y_g + Y @ dx2)
        return dx1, dx2


@dataclass
class InterfaceExchangeSummary:
    """Momentum conservation and impedance summary for one macro coupling window ``[t_n, t_n+H]``."""

    slow_impulse: np.ndarray
    fast_impulse: np.ndarray
    momentum_rel_err: float
    effective_impedance: float


class ConservativeImpulseWindow:
    """Momentum-conserving impulse accumulator, 2nd-order force predictor, and Robin stabilizer.

    Eliminates zero-order force hold drift in asynchronous multi-rate stepping by:
      1. Extrapolating slow-domain wrenches to 2nd order across fast sub-steps ``k = 0..M-1``
         while preserving the exact macro impulse integral ``sum_k h * f_pred_k == H * f_n``
         (zero net momentum bias from the predictor!).
      2. Applying local Robin impedance stabilization ``M_eff = M_F + h * Z_gamma`` so fast
         sub-steps remain stable even under strong added-mass ratios.
      3. Auditing window-end momentum balance ``||J_slow + J_fast|| / max(||J||, eps)``.
    """

    def __init__(self, n_dofs: int, *, extrap_beta: float = 0.5) -> None:
        self.n_dofs = int(n_dofs)
        self.extrap_beta = float(np.clip(extrap_beta, 0.0, 1.0))
        self._f_prev: np.ndarray | None = None
        self._j_fast_accum = np.zeros(self.n_dofs, dtype=np.float64)
        self.max_momentum_rel_err: float = 0.0

    def reset(self) -> None:
        self._f_prev = None
        self._j_fast_accum.fill(0.0)
        self.max_momentum_rel_err = 0.0

    def predict_substep_forces(self, f_curr: np.ndarray, H: float, M: int) -> list[np.ndarray]:
        """Generate ``M`` sub-step forces with 2nd-order slope AND exact impulse conservation.

        Because ``sum_{k=0}^{M-1} ((k + 0.5)/M - 0.5) == 0``, adding a zero-mean linear ramp
        improves midpoint accuracy from O(H) to O(H^2) while guaranteeing ``sum_k (H/M) f_k == H f_curr``.
        """
        fc = np.asarray(f_curr, dtype=np.float64)
        M_i = max(1, int(M))
        if self._f_prev is None or M_i == 1 or self.extrap_beta == 0.0:
            slope = np.zeros_like(fc)
        else:
            slope = self.extrap_beta * (fc - self._f_prev)
        self._f_prev = fc.copy()

        forces: list[np.ndarray] = []
        for k in range(M_i):
            # Centered normalized time in (-0.5, +0.5) -> strictly zero mean over k = 0..M-1!
            tau = (k + 0.5) / float(M_i) - 0.5
            forces.append(fc + tau * slope)
        return forces

    @staticmethod
    def robin_stabilized_delta_v(
        f_gamma: np.ndarray,
        mass_F: np.ndarray,
        Z_gamma: np.ndarray,
        v_F: np.ndarray,
        v_S_ref: np.ndarray,
        h: float,
    ) -> np.ndarray:
        """Compute Robin-stabilized fast velocity increment ``dv = (M_F + h Z)^{-1} h (f - Z (v_F - v_S))``."""
        m = np.maximum(np.asarray(mass_F, dtype=np.float64), 1.0e-12)
        Z = np.maximum(np.asarray(Z_gamma, dtype=np.float64), 0.0)
        f = np.asarray(f_gamma, dtype=np.float64)
        v_rel = np.asarray(v_F, dtype=np.float64) - np.asarray(v_S_ref, dtype=np.float64)
        return (float(h) * (f - Z * v_rel)) / (m + float(h) * Z)

    def begin_window(self) -> None:
        self._j_fast_accum.fill(0.0)

    def record_fast_substep_impulse(self, impulse_on_fast: np.ndarray) -> None:
        self._j_fast_accum += np.asarray(impulse_on_fast, dtype=np.float64)

    def finalize_window(
        self,
        impulse_on_slow: np.ndarray,
        delta_v_interface: np.ndarray | None = None,
        H: float = 1.0,
    ) -> InterfaceExchangeSummary:
        j_s = np.asarray(impulse_on_slow, dtype=np.float64)
        j_f = self._j_fast_accum.copy()
        denom = max(float(np.linalg.norm(j_s)), float(np.linalg.norm(j_f)), 1.0e-12)
        rel_err = float(np.linalg.norm(j_s + j_f)) / denom
        self.max_momentum_rel_err = max(self.max_momentum_rel_err, rel_err)
        z_eff = 0.0
        if delta_v_interface is not None and H > 0.0:
            dv_n = float(np.linalg.norm(delta_v_interface))
            if dv_n > 1.0e-12:
                z_eff = float(np.linalg.norm(j_f)) / (float(H) * dv_n)
        return InterfaceExchangeSummary(
            slow_impulse=j_s,
            fast_impulse=j_f,
            momentum_rel_err=rel_err,
            effective_impedance=z_eff,
        )
