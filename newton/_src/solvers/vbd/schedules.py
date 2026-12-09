# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python schedules and update rules of the VBD solver options (no Warp; mirrored by the kernels).

Decoupled rigid iterations (``SolverVBD(rigid_iterations=R)``): the rigid-body block runs on ``R`` of the ``N`` VBD
iterations, spread evenly (iteration ``i`` runs it when ``floor((i + 1) R / N) > floor(i R / N)``), always including the
last iteration, while the particle block runs every iteration. Cloth graphs need many Gauss-Seidel sweeps to move
information across the sheet; rigid bodies settle their own block in far fewer.

AVBD soft contacts (``SolverVBD(soft_contact_avbd=True)``, Augmented Vertex Block Descent, Giles et al. 2025): every
particle-vs-body contact record carries a normal dual ``lambda`` and a penalty ``k``; the normal force is
``max(0, k C + lambda)`` for the penetration ``C`` (an explicit term of the shared force law: the contact point, the
friction arm and the relative motion stay geometric, so particle and body read one force). After each iteration ``lambda <- max(0, k C + lambda)`` and,
while the contact penetrates, ``k <- min(k + beta C, k_max)``. Between steps the duals are carried per particle and
decayed by the solver's AVBD ``gamma`` (warm start). Derived constants (no tuning):

- ``k_start``: the contact's material penalty (the existing soft-contact stiffness);
- ``beta = k_start / r_c``: a residual penetration of one contact radius ``r_c`` doubles the penalty in one iteration;
- ``k_inertia = min(m_p, M_b / n_b) / dt^2`` (:func:`avbd_inertial_stiffness`): the lighter side's inertial stiffness, the
  body's inertia shared by its ``n_b`` records (static / kinematic bodies: the particle). It bounds the dual-ascent
  step, and the penalty ramp stops at ``k_max = max(k_start, k_inertia)``. Duals ascend only on iterations that ran
  both blocks; a record whose force law vanishes (separated) restarts from ``(0, k_start)``.

AVBD stretch duals (``SolverVBD(stretch_avbd=True)``, :mod:`.avbd_stretch`): the SVK membrane of a triangle is three
quadratic Green-strain rows ``e_i`` (:func:`svk_strain_rows`) of stiffness ``K_i`` (:func:`svk_row_stiffness`); each row is
a compliant augmented-Lagrangian row with penalty ``rho = K_i``: stress ``(K_i e_i + lambda_i) / 2``
(:func:`avbd_stretch_row_stress`), dual update ``lambda_i <- (lambda_i + K_i e_i) / 2`` after every particle sweep
(:func:`avbd_stretch_dual_update`). The fixed point ``lambda_i = K_i e_i`` gives the material stress ``K_i e_i``.
"""

from __future__ import annotations

import math

__all__ = [
    "avbd_begin",
    "avbd_dual_update",
    "avbd_inertial_stiffness",
    "avbd_k_max",
    "avbd_stretch_dual_update",
    "avbd_stretch_row_stress",
    "rigid_iteration_count",
    "rigid_iteration_due",
    "svk_row_stiffness",
    "svk_strain_rows",
]


def rigid_iteration_due(i: int, n_rigid: int, n_iter: int) -> bool:
    """Whether VBD iteration ``i`` (0-based) of ``n_iter`` runs the rigid block when it runs ``n_rigid`` times."""
    if n_rigid >= n_iter:
        return True
    return ((i + 1) * n_rigid) // n_iter > (i * n_rigid) // n_iter


def rigid_iteration_count(n_rigid: int, n_iter: int) -> int:
    return sum(1 for i in range(n_iter) if rigid_iteration_due(i, n_rigid, n_iter))


def avbd_inertial_stiffness(
    particle_mass: float, dt: float, body_mass: float | None = None, body_records: int = 1
) -> float:
    """Inertial stiffness of the lighter side of a particle-body record: ``min(m, M / n) / dt^2`` (dynamic bodies share
    their inertia over their ``n`` records; static / kinematic bodies: the particle). It bounds the dual-ascent step."""
    if dt <= 0.0:
        return math.inf
    inertia = particle_mass
    if body_mass is not None and body_mass > 0.0:
        inertia = min(inertia, body_mass / max(1, int(body_records)))
    return inertia / (dt * dt)


def avbd_k_max(
    k_start: float, particle_mass: float, dt: float, body_mass: float | None = None, body_records: int = 1
) -> float:
    """Penalty cap of a particle-body contact: the smaller inertial stiffness of the two sides (never below the start).

    Block Gauss-Seidel between a particle (inertia ``m / dt^2``) and a body (``M / dt^2``) contracts by
    ``K^2 / ((M / dt^2 + K) (m / dt^2 + K))``; for ``K`` above the smaller inertia the factor tends to 1, the primal
    iterate stops converging and the per-iteration dual ascent ``lambda += K C`` over-accumulates. A dynamic body
    carrying ``n`` particle records sees their penalties add up (all records pump it in phase), so its side counts
    ``M / n`` per record: ``K <= min(m, M / n) / dt^2`` keeps every factor below 1 / 2 and the sum below the body's
    inertia; static / kinematic bodies (``body_mass`` None) bound only the particle side.
    """
    if dt <= 0.0:
        return k_start
    inertia = particle_mass
    if body_mass is not None and body_mass > 0.0:
        inertia = min(inertia, body_mass / max(1, int(body_records)))
    return max(k_start, inertia / (dt * dt))


def avbd_begin(lam_prev: float, k_prev: float, k_start: float, k_max: float, gamma: float) -> tuple[float, float]:
    """Warm start of one record from its particle's carried dual / penalty (decayed by ``gamma``)."""
    lam = max(0.0, gamma * lam_prev)
    k = k_start if k_prev <= 0.0 else min(max(gamma * k_prev, k_start), k_max)
    return lam, k


def avbd_dual_update(
    lam: float, k: float, c: float, k_start: float, k_max: float, r_c: float, k_inertia: float = math.inf
) -> tuple[float, float]:
    """Dual ascent and penalty ramp after one iteration (``c``: penetration, positive when penetrating). A separated
    contact, whose force ``max(0, k c + lambda)`` vanishes, restarts from ``(0, k_start)`` (no stale dual or penalty
    outlives the contact)."""
    # One Gauss-Seidel sweep per update: the ascent step is bounded by the lighter side's inertial stiffness (a larger
    # step overshoots the primal response and pumps the dual)
    lam_new = min(k, k_inertia) * c + lam
    if lam_new <= 0.0:
        return 0.0, k_start
    k_new = k
    if c > 0.0 and r_c > 0.0:
        k_new = min(k + (k_start / r_c) * c, k_max)
    return lam_new, k_new


def avbd_normal_force(lam: float, k: float, c: float) -> float:
    """Normal force magnitude ``max(0, k C + lambda)``."""
    return max(0.0, k * c + lam)


def offset_from_dual(lam: float, k: float) -> float:  # equivalent distance shift of the explicit dual (twin)
    """Outward shift of the body-side contact point that turns the penalty law into ``k C + lambda``."""
    return lam / k if k > 0.0 and math.isfinite(lam) else 0.0


def svk_strain_rows(e00: float, e11: float, e01: float) -> tuple[float, float, float]:
    """Green strain ``(E00, E11, E01)`` in the orthonormal row basis ``(e_a, e_d, e_s)`` of symmetric 2x2 tensors."""
    r = math.sqrt(0.5)
    return (e00 + e11) * r, (e00 - e11) * r, 2.0 * e01 * r


def svk_row_stiffness(mu: float, lmbd: float) -> tuple[float, float, float]:
    """``(K_a, K_d, K_d) = (2 (mu + lambda), 2 mu, 2 mu)``: ``sum_i K_i e_i^2 / 2 = mu E:E + lambda tr(E)^2 / 2``."""
    return 2.0 * (mu + lmbd), 2.0 * mu, 2.0 * mu


def avbd_stretch_row_stress(lam: float, e: float, K: float) -> float:
    """Row stress of a compliant stretch row at penalty ``rho = K``: ``k e + s lambda = (K e + lambda) / 2``."""
    return 0.5 * (K * e + lam)


def avbd_stretch_dual_update(lam: float, e: float, K: float) -> float:
    """Relaxed ascent ``lambda <- s (lambda + rho e)`` at ``rho = K`` (``s = 1/2``): half way to the material stress."""
    return 0.5 * (lam + K * e)
