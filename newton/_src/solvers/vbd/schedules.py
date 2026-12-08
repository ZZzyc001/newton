# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python schedules and update rules of the VBD solver options (no Warp; mirrored by the kernels).

Decoupled rigid iterations (``SolverVBD(rigid_iterations=R)``): the rigid-body block runs on ``R`` of the ``N`` VBD
iterations, spread evenly (iteration ``i`` runs it when ``floor((i + 1) R / N) > floor(i R / N)``), always including the
last iteration, while the particle block runs every iteration. Cloth graphs need many Gauss-Seidel sweeps to move
information across the sheet; rigid bodies settle their own block in far fewer.

AVBD soft contacts (``SolverVBD(soft_contact_avbd=True)``, Augmented Vertex Block Descent, Giles et al. 2025): every
particle-vs-body contact record carries a normal dual ``lambda`` and a penalty ``k``; the normal force is
``max(0, k C + lambda)`` for the penetration ``C`` (the penalty law with the body-side contact point moved out along the
normal by ``lambda / k``, so particle and body read one force). After each iteration ``lambda <- max(0, k C + lambda)`` and,
while the contact penetrates, ``k <- min(k + beta C, k_max)``. Between steps the duals are carried per particle and
decayed by the solver's AVBD ``gamma`` (warm start). Derived constants (no tuning):

- ``k_start``: the contact's material penalty (the existing soft-contact stiffness);
- ``beta = k_start / r_c``: a residual penetration of one contact radius ``r_c`` doubles the penalty in one iteration;
- ``k_max = k_start max(1, M_b / m_p)``: the stiffness may grow by the inertia ratio of the contacted body to the
  particle (a heavy body on a light vertex: the case that converges slowly), not at all against static shapes.
"""

from __future__ import annotations

import math

__all__ = ["avbd_begin", "avbd_dual_update", "avbd_k_max", "rigid_iteration_due", "rigid_iteration_count"]


def rigid_iteration_due(i: int, n_rigid: int, n_iter: int) -> bool:
    """Whether VBD iteration ``i`` (0-based) of ``n_iter`` runs the rigid block when it runs ``n_rigid`` times."""
    if n_rigid >= n_iter:
        return True
    return ((i + 1) * n_rigid) // n_iter > (i * n_rigid) // n_iter


def rigid_iteration_count(n_rigid: int, n_iter: int) -> int:
    return sum(1 for i in range(n_iter) if rigid_iteration_due(i, n_rigid, n_iter))


def avbd_k_max(k_start: float, light_mass: float, dt: float) -> float:
    """Penalty cap of a particle-body contact: the light side's inertial stiffness ``m / dt^2`` (never below the start).

    Block Gauss-Seidel between a light particle (inertia ``m / dt^2``) and a heavy body contracts by
    ``K^2 / ((M / dt^2 + K) (m / dt^2 + K))``; for ``K >> m / dt^2`` the factor tends to 1, the primal iterate stops
    converging and the per-iteration dual ascent ``lambda += K C`` over-accumulates (the dual then ejects the body).
    With ``K <= m / dt^2`` the factor stays below 1 / 2 and the dual ``lambda`` carries the remaining force.
    """
    if dt <= 0.0:
        return k_start
    return max(k_start, light_mass / (dt * dt))


def avbd_begin(lam_prev: float, k_prev: float, k_start: float, k_max: float, gamma: float) -> tuple[float, float]:
    """Warm start of one record from its particle's carried dual / penalty (decayed by ``gamma``)."""
    lam = max(0.0, gamma * lam_prev)
    k = k_start if k_prev <= 0.0 else min(max(gamma * k_prev, k_start), k_max)
    return lam, k


def avbd_dual_update(lam: float, k: float, c: float, k_start: float, k_max: float, r_c: float) -> tuple[float, float]:
    """Dual ascent and penalty ramp after one iteration (``c``: penetration, positive when penetrating)."""
    lam_new = max(0.0, k * c + lam)
    k_new = k
    if c > 0.0 and r_c > 0.0:
        k_new = min(k + (k_start / r_c) * c, k_max)
    return lam_new, k_new


def avbd_normal_force(lam: float, k: float, c: float) -> float:
    """Normal force magnitude ``max(0, k C + lambda)``."""
    return max(0.0, k * c + lam)


def offset_from_dual(lam: float, k: float) -> float:
    """Outward shift of the body-side contact point that turns the penalty law into ``k C + lambda``."""
    return lam / k if k > 0.0 and math.isfinite(lam) else 0.0
