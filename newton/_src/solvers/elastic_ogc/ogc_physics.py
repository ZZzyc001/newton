# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Physics-derived numerics for :class:`SolverElasticOGC` (pure NumPy, importable without Warp).

Every quantity is derived from continuum / contact mechanics, time-integration theory, float32 resolution
or the user tolerance ``tol`` (``UserPreference.conservation_tol``):

- exact beam / section constants (computed from their defining equations, no tabulated literals);
- generalized-alpha (Chung-Hulbert) coefficients, the unified incremental-potential integrator
  coefficients and the single-DOF amplification matrix used to verify them;
- load-induced rotation estimates ``theta_L`` and the Newton-template selection rule;
- OGC barrier parameters (``d_hat``, ``k``, ``gamma``, ``eps_v``, ``r_min``), Hertz / barrier contact times
  and the ``rho_inf`` they imply;
- Rayleigh stiffness damping from the lowest admissible mode;
- the per-element inversion guard ``alpha_e`` (largest step keeping ``det F >= s det F_0``);
- boundary-vertex extraction from tetrahedra / hexahedra / triangles.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "CLAMPED_FREE_BEAM_ROOT",
    "FLOAT32_EPS",
    "FREE_FREE_BEAM_ROOT",
    "HERTZ_DURATION_COEFF",
    "RECT_SECTION_INERTIA_DIVISOR",
    "amplification_matrix",
    "barrier_contact_time",
    "barrier_stiffness",
    "boundary_vertices",
    "cloth_contact_offsets",
    "combine_friction",
    "contact_gamma",
    "contact_iteration_bound",
    "friction_eps_v",
    "gen_alpha_coefficients",
    "hertz_contact_time",
    "integrator_coefficients",
    "inversion_step_fraction",
    "lame_parameters",
    "load_rotation_clamped_free",
    "load_rotation_impact",
    "load_rotation_membrane",
    "load_rotation_prescribed",
    "load_rotation_simply_supported",
    "load_rotation_torsion",
    "lowest_mode_box",
    "lowest_mode_sheet",
    "lowest_mode_sphere",
    "min_clearance",
    "newton_iteration_bound",
    "pow2_ceil",
    "rayleigh_beta",
    "rect_torsion_constant",
    "rho_inf_from_contact_time",
    "rigid_support_points",
    "select_newton_template",
    "snh_first_piola",
    "snh_psd_tangent_apply",
    "solid_barrier_distance",
    "solid_inertia",
    "step_rotation",
    "support_vertex_count",
]


# ---------------------------------------------------------------------------
# Exact constants (computed from their defining equations)
# ---------------------------------------------------------------------------


def _bisect(f, lo: float, hi: float) -> float:
    """Bisection to float64 resolution on a bracket with a sign change."""
    flo = f(lo)
    for _ in range(int(np.finfo(np.float64).nmant) + 1):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0.0) == (flo > 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


#: First root of ``cos(x) cosh(x) + 1 = 0`` (clamped-free Euler-Bernoulli beam, ``beta_1 L``).
CLAMPED_FREE_BEAM_ROOT = _bisect(lambda x: math.cos(x) * math.cosh(x) + 1.0, 0.5 * math.pi, math.pi)
#: First non-zero root of ``cos(x) cosh(x) - 1 = 0`` (free-free Euler-Bernoulli beam, ``beta_1 L``).
FREE_FREE_BEAM_ROOT = _bisect(lambda x: math.cos(x) * math.cosh(x) - 1.0, math.pi, 2.0 * math.pi)
#: ``I = b h^3 / 12`` for a rectangular section (exact second moment of area; also plate ``D``).
RECT_SECTION_INERTIA_DIVISOR = 12.0
#: Hertz impact duration ``t_c = C delta_max / v``, ``C = 2 B(2/5, 1/2) / (5/2)`` (Johnson 1985, eq. 11.24).
HERTZ_DURATION_COEFF = 2.0 * math.gamma(0.4) * math.gamma(0.5) / (2.5 * math.gamma(0.9))
#: float32 machine epsilon (device arithmetic resolution).
FLOAT32_EPS = float(np.finfo(np.float32).eps)


def lame_parameters(youngs: float, nu: float) -> Tuple[float, float]:
    """``(mu, lambda)`` from Young's modulus and Poisson's ratio."""
    E, v = float(youngs), float(nu)
    return E / (2.0 * (1.0 + v)), E * v / ((1.0 + v) * (1.0 - 2.0 * v))


def rect_torsion_constant(a: float, b: float) -> float:
    """Saint-Venant torsion constant of an ``a x b`` rectangle (exact series, summed to float64 resolution)."""
    a, b = max(float(a), float(b)), min(float(a), float(b))
    if b <= 0.0:
        return 0.0
    s = 0.0
    n = 1
    while True:
        term = math.tanh(n * math.pi * a / (2.0 * b)) / float(n) ** 5
        s += term
        if term <= np.finfo(np.float64).eps * s:
            break
        n += 2
    return (a * b ** 3 / 3.0) * (1.0 - (192.0 / math.pi ** 5) * (b / a) * s)


# ---------------------------------------------------------------------------
# Time integration: generalized-alpha in incremental-potential form
# ---------------------------------------------------------------------------


def gen_alpha_coefficients(rho_inf: float) -> Dict[str, float]:
    """Chung-Hulbert generalized-alpha parameters for spectral radius ``rho_inf`` in ``[0, 1]``.

    Weights are on the *old* state: ``a_{n+1-am} = (1-am) a_{n+1} + am a_n``, forces at
    ``x_{n+1-af} = (1-af) x_{n+1} + af x_n``. ``rho_inf = 1`` gives ``am = af = 1/2``, ``beta = 1/4``,
    ``gamma = 1/2`` (non-dissipative; same trajectories as average-acceleration Newmark).
    """
    r = float(np.clip(rho_inf, 0.0, 1.0))
    am = (2.0 * r - 1.0) / (r + 1.0)
    af = r / (r + 1.0)
    gamma = 0.5 - am + af
    beta = 0.25 * (1.0 - am + af) ** 2
    return {"alpha_m": am, "alpha_f": af, "gamma": gamma, "beta": beta}


def integrator_coefficients(kind: str, h: float, rho_inf: float = 1.0) -> Dict[str, float]:
    """Linear coefficients shared by the GPU predictor / update kernels and the CPU twins.

    Residual ``r(x) = c_m M (x - x_hat) + f_int(x_a) + f_damp(x_a, v_a) + f_contact(x) - f_ext`` with
    ``x_hat = x_n + p_v v_n + p_a a_n``, ``x_a = (1-af) x + af x_n``, ``v_a = (1-af) v + af v_n``;
    after convergence ``v = c_v (x - x_n) + q_v v_n + q_a a_n`` and ``a = c_a (x - x_n) + r_v v_n + r_a a_n``.
    The tangent is ``c_m M + s_f (1 + beta_k c_v) K + H_contact`` with ``s_f = 1 - af``.
    ``kind`` is ``"bdf1"`` (implicit Euler), ``"newmark"`` (average acceleration), ``"gen_alpha"`` or
    ``"quasi_static"`` (no inertia).
    """
    h = float(h)
    k = str(kind).lower()
    if k == "quasi_static":
        return dict(c_m=0.0, p_v=0.0, p_a=0.0, c_v=0.0, q_v=0.0, q_a=0.0, c_a=0.0, r_v=0.0, r_a=0.0,
                    alpha_f=0.0, s_f=1.0, alpha_m=0.0, beta=0.0, gamma=0.0)
    if k == "bdf1":
        return dict(c_m=1.0 / (h * h), p_v=h, p_a=0.0, c_v=1.0 / h, q_v=0.0, q_a=0.0, c_a=0.0, r_v=0.0, r_a=0.0,
                    alpha_f=0.0, s_f=1.0, alpha_m=0.0, beta=0.0, gamma=0.0)
    if k == "newmark":
        am, af, beta, gamma = 0.0, 0.0, 0.25, 0.5
    elif k == "gen_alpha":
        ga = gen_alpha_coefficients(rho_inf)
        am, af, beta, gamma = ga["alpha_m"], ga["alpha_f"], ga["beta"], ga["gamma"]
    else:
        raise ValueError(f"unknown integrator {kind!r}")
    c_m = (1.0 - am) / (beta * h * h)
    # x_hat = x_tilde - am beta h^2 a_n / (1 - am),  x_tilde = x_n + h v_n + h^2 (1/2 - beta) a_n
    p_a = h * h * (0.5 - beta) - am * beta * h * h / (1.0 - am)
    return dict(
        c_m=c_m,
        p_v=h,
        p_a=p_a,
        c_v=gamma / (beta * h),
        q_v=1.0 - gamma / beta,
        q_a=h * (1.0 - gamma / (2.0 * beta)),
        c_a=1.0 / (beta * h * h),
        r_v=-1.0 / (beta * h),
        r_a=1.0 - 1.0 / (2.0 * beta),
        alpha_f=af,
        s_f=1.0 - af,
        alpha_m=am,
        beta=beta,
        gamma=gamma,
    )


def amplification_matrix(kind: str, h: float, omega: float, rho_inf: float = 1.0, zeta: float = 0.0) -> np.ndarray:
    """Single-DOF amplification matrix of the scheme on the state ``(x, v, a)`` (``m = 1``, ``k = omega^2``).

    Built by stepping the three unit initial states through exactly the update the solver performs
    (solve the scalar residual of :func:`integrator_coefficients`, then the velocity / acceleration update).
    Stiffness-proportional damping ``beta_k = 2 zeta / omega`` acts at the alpha level as on the GPU.
    """
    co = integrator_coefficients(kind, h, rho_inf)
    kk = float(omega) ** 2
    beta_k = (2.0 * float(zeta) / float(omega)) if omega > 0.0 else 0.0
    af = co["alpha_f"]
    A = np.zeros((3, 3), dtype=np.float64)
    for col in range(3):
        s0 = np.zeros(3)
        s0[col] = 1.0
        x_n, v_n, a_n = s0
        x_hat = x_n + co["p_v"] * v_n + co["p_a"] * a_n
        lin = co["c_m"] + kk * (1.0 - af) * (1.0 + beta_k * co["c_v"])
        const = (
            -co["c_m"] * x_hat
            + kk * af * x_n
            + beta_k * kk * ((1.0 - af) * (-co["c_v"] * x_n + co["q_v"] * v_n + co["q_a"] * a_n) + af * v_n)
        )
        x = -const / lin
        v = co["c_v"] * (x - x_n) + co["q_v"] * v_n + co["q_a"] * a_n
        a = co["c_a"] * (x - x_n) + co["r_v"] * v_n + co["r_a"] * a_n
        A[:, col] = (x, v, a)
    return A


def rho_inf_from_contact_time(tol: float, h: float, tau_c: float) -> float:
    """High-frequency spectral radius ``rho_inf = tol^(h / tau_c)`` (contact-resolving dissipation).

    Over one contact duration ``tau_c`` the unresolved (``omega h >> 1``) content decays by ``tol``.
    """
    if tau_c <= 0.0:
        return 0.0
    return float(np.clip(float(tol) ** (float(h) / float(tau_c)), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Load-induced rotation and Newton templates
# ---------------------------------------------------------------------------


def load_rotation_clamped_free(P: float, q: float, L: float, EI: float) -> float:
    """End rotation of a clamped-free beam: tip load ``P L^2 / 2EI`` + distributed load ``q L^3 / 6EI``."""
    if EI <= 0.0:
        return 0.0
    return abs(P) * L * L / (2.0 * EI) + abs(q) * L ** 3 / (6.0 * EI)


def load_rotation_simply_supported(P: float, q: float, L: float, EI: float) -> float:
    """End rotation of a simply-supported beam: ``P L^2 / 16EI + q L^3 / 24EI``."""
    if EI <= 0.0:
        return 0.0
    return abs(P) * L * L / (16.0 * EI) + abs(q) * L ** 3 / (24.0 * EI)


def load_rotation_torsion(m: float, T: float, L: float, GJ: float) -> float:
    """Twist of a clamped shaft: distributed torque ``m L^2 / 2GJ`` + end torque ``T L / GJ``."""
    if GJ <= 0.0:
        return 0.0
    return abs(m) * L * L / (2.0 * GJ) + abs(T) * L / GJ


def load_rotation_membrane(q: float, L: float, E: float, t: float) -> float:
    """Slope of a membrane under transverse pressure ``q``: ``(q L / E t)^(1/3)``."""
    if E <= 0.0 or t <= 0.0:
        return 0.0
    return (abs(q) * L / (E * t)) ** (1.0 / 3.0)


def load_rotation_impact(v_n: float, c_p: float) -> float:
    """Impact strain / rotation ``v_n / c_p`` (particle velocity over the dilatational wave speed)."""
    if c_p <= 0.0:
        return 0.0
    return abs(v_n) / c_p


def load_rotation_prescribed(delta: float, H: float) -> float:
    """Rotation imposed by a prescribed displacement ``delta`` over a lever / height ``H``."""
    if H <= 0.0:
        return 0.0
    return abs(delta) / H


def step_rotation(theta_L: float, omega1: float, h: float, omega_rb: float = 0.0) -> float:
    """Per-step rotation increment ``Delta = theta_L min(1, omega_1 h) + |omega_rb| h``."""
    return float(theta_L) * min(1.0, float(omega1) * float(h)) + abs(float(omega_rb)) * float(h)


def newton_iteration_bound(delta: float, tol: float) -> int:
    """Newton iterations for quadratic convergence from an initial error ``Delta^2`` down to ``tol``.

    ``1`` when ``Delta^2 <= tol``, else ``1 + ceil(log2(ln tol / ln Delta^2))``; ``-1`` (unbounded) when
    ``Delta >= 1`` (no contraction guarantee; callers take the largest template).
    """
    d2 = float(delta) ** 2
    if d2 <= float(tol):
        return 1
    if d2 >= 1.0:
        return -1
    return 1 + int(math.ceil(math.log2(math.log(float(tol)) / math.log(d2))))


def contact_iteration_bound(tol: float, gamma: float) -> int:
    """Clamped OGC iterations closing a gap down to ``sqrt(tol)``: ``ceil(ln sqrt(tol) / ln(1 - gamma))``."""
    g = float(gamma)
    if g <= 0.0:
        return -1
    if g >= 1.0:
        return 1
    return max(1, int(math.ceil(math.log(math.sqrt(float(tol))) / math.log(1.0 - g))))


def select_newton_template(k_needed: int, templates: Sequence[int]) -> int:
    """Smallest captured-graph template ``>= k_needed`` (the largest template when none suffices)."""
    ts = sorted(int(t) for t in templates)
    if k_needed < 0:
        return ts[-1]
    for t in ts:
        if t >= k_needed:
            return t
    return ts[-1]


def pow2_ceil(n: int) -> int:
    """Smallest power of two ``>= max(n, 1)``."""
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


# ---------------------------------------------------------------------------
# Modal estimates and Rayleigh damping
# ---------------------------------------------------------------------------


def lowest_mode_box(size: Sequence[float], E: float, nu: float, rho: float, *, clamped: bool) -> float:
    """Lowest admissible angular frequency of a rectangular solid: bending about the weakest axis
    (clamped-free when pinned, free-free otherwise) and the quarter-wave shear mode along the longest side."""
    L, W, H = sorted((float(s) for s in size), reverse=True)
    if min(L, W, H) <= 0.0 or E <= 0.0 or rho <= 0.0:
        return 0.0
    root = CLAMPED_FREE_BEAM_ROOT if clamped else FREE_FREE_BEAM_ROOT
    w_bend = (root / L) ** 2 * math.sqrt(E * H * H / (RECT_SECTION_INERTIA_DIVISOR * rho))
    G = E / (2.0 * (1.0 + nu))
    w_shear = (math.pi / (2.0 * L)) * math.sqrt(G / rho)
    return min(w_bend, w_shear)


def lowest_mode_sphere(radius: float, E: float, nu: float, rho: float) -> float:
    """Quarter-wave shear estimate of the lowest spheroidal mode ``(pi / 2r) sqrt(G / rho)``."""
    if radius <= 0.0 or E <= 0.0 or rho <= 0.0:
        return 0.0
    G = E / (2.0 * (1.0 + nu))
    return (math.pi / (2.0 * radius)) * math.sqrt(G / rho)


def lowest_mode_sheet(size: Sequence[float], thickness: float, E: float, nu: float, rho: float, *, clamped: bool,
                      areal_mass: Optional[float] = None, g_mag: float = 0.0) -> float:
    """Lowest admissible mode of a sheet: Kirchhoff plate bending (``D = E t^3 / 12 (1 - nu^2)``) or the
    in-plane quarter-wave membrane mode; ``areal_mass`` overrides ``rho t`` (e.g. with lumped end masses).

    Under self-weight (``g_mag > 0``) the bending mode is admissible only when bending carries the weight at
    least as stiffly as membrane action (self-weight rotation ``q L^3 / 6D`` or ``q L^3 / 24D`` no larger than
    the membrane slope ``(q L / E t)^(1/3)``); a limp sheet hangs on its membrane, whose mode then governs.
    """
    lx, ly = float(size[0]), float(size[1])
    L = max(lx, ly)
    t = float(thickness)
    if L <= 0.0 or t <= 0.0 or E <= 0.0:
        return 0.0
    mu_a = float(areal_mass) if areal_mass is not None and areal_mass > 0.0 else rho * t
    if mu_a <= 0.0:
        return 0.0
    D = E * t ** 3 / (RECT_SECTION_INERTIA_DIVISOR * (1.0 - nu * nu))
    root = CLAMPED_FREE_BEAM_ROOT if clamped else FREE_FREE_BEAM_ROOT
    w_bend = (root / L) ** 2 * math.sqrt(D / mu_a)
    w_mem = (math.pi / (2.0 * L)) * math.sqrt(E * t / ((1.0 - nu * nu) * mu_a))
    q = mu_a * float(g_mag)
    if q > 0.0:
        bend = load_rotation_clamped_free if clamped else load_rotation_simply_supported
        if bend(0.0, q, L, D) > load_rotation_membrane(q, L, E, t):
            return w_mem
    return min(w_bend, w_mem)


def rayleigh_beta(zeta: float, omega1: float) -> float:
    """Stiffness-proportional damping ``beta_k = 2 zeta / omega_1`` (``0`` when undefined)."""
    if zeta <= 0.0 or omega1 <= 0.0:
        return 0.0
    return 2.0 * float(zeta) / float(omega1)


# ---------------------------------------------------------------------------
# OGC contact parameters
# ---------------------------------------------------------------------------


def contact_gamma(tol: float, *, two_sided: bool) -> float:
    """Trust-region fraction: ``1 - sqrt(tol)`` one-sided, ``(1 - sqrt(tol)) / 2`` two-sided."""
    g = 1.0 - math.sqrt(float(tol))
    return 0.5 * g if two_sided else g


def solid_barrier_distance(g_mag: float, h: float, length_scale: float, tol: float, v_kin: float, gamma: float) -> float:
    """Solid barrier width ``max(|g| h^2, eps32 L / tol, v_kin h / gamma)``.

    Resolves one step of gravitational sag, stays above float32 position noise at scale ``L`` and lets a
    moving obstacle advance at most a fraction ``gamma`` of the layer per step.
    """
    return max(float(g_mag) * h * h, FLOAT32_EPS * float(length_scale) / float(tol), float(v_kin) * h / max(gamma, FLOAT32_EPS))


def cloth_contact_offsets(thickness: float) -> Dict[str, float]:
    """Cloth offsets: obstacle ``t / 2``, cloth-cloth ``t``; barrier width ``d_hat = t / 2``."""
    t = float(thickness)
    return {"obstacle_offset": 0.5 * t, "self_offset": t, "d_hat": 0.5 * t}


def barrier_stiffness(tol: float, g_mag: float, m_support: float, n_contact: int, p_imp: float = 0.0,
                      tau_c: float = 0.0) -> float:
    """Cubic-barrier stiffness ``k = F_v / tol`` with ``F_v = max(|g| M_sup, p_imp / tau_c) / N_c``.

    The resting / impact force per contact vertex is carried at barrier compression ``s = sqrt(tol)``.
    """
    f_imp = float(p_imp) / float(tau_c) if tau_c > 0.0 else 0.0
    F_v = max(float(g_mag) * float(m_support), f_imp) / float(max(1, int(n_contact)))
    return F_v / float(tol)


def friction_eps_v(tol: float, d_hat: float, h: float) -> float:
    """Mollified-Coulomb slip velocity ``sqrt(tol) d_hat / h``."""
    return math.sqrt(float(tol)) * float(d_hat) / float(h)


def min_clearance(tol: float, d_hat: float) -> float:
    """Safety-radius floor ``r_min = tol d_hat``."""
    return float(tol) * float(d_hat)


def combine_friction(mu_a: float, mu_b: float) -> float:
    """Pairwise Coulomb coefficient ``sqrt(mu_a mu_b)`` (geometric mean, as Newton's VBD contacts)."""
    return math.sqrt(max(0.0, float(mu_a)) * max(0.0, float(mu_b)))


def hertz_contact_time(m_eff: float, R_eff: float, E_eff: float, v: float) -> float:
    """Hertz impact duration ``C delta_max / v``, ``delta_max = (15 m v^2 / (16 E* sqrt(R)))^(2/5)``."""
    if m_eff <= 0.0 or R_eff <= 0.0 or E_eff <= 0.0 or v <= 0.0:
        return 0.0
    delta = (15.0 * m_eff * v * v / (16.0 * E_eff * math.sqrt(R_eff))) ** 0.4
    return HERTZ_DURATION_COEFF * delta / v


def barrier_contact_time(k: float, d_hat: float, tol: float, m_support: float, n_contact: int) -> float:
    """Half-period ``pi / omega_b`` of the barrier spring at its resting compression ``s = sqrt(tol)``."""
    if k <= 0.0 or d_hat <= 0.0 or m_support <= 0.0:
        return 0.0
    k_eq = 2.0 * float(k) * math.sqrt(float(tol)) / float(d_hat) * float(max(1, int(n_contact)))
    return math.pi / math.sqrt(k_eq / float(m_support))


def support_vertex_count(verts: np.ndarray, boundary: np.ndarray, down: Sequence[float], layer: float) -> int:
    """Boundary vertices within ``layer`` of the lowest boundary vertex along ``down`` (contact patch size)."""
    b = np.asarray(boundary, dtype=np.int64).reshape(-1)
    if b.size == 0:
        return 1
    d = np.asarray(down, dtype=np.float64)
    nd = float(np.linalg.norm(d))
    if nd <= 0.0:
        return int(b.size)
    depth = np.asarray(verts, dtype=np.float64)[b] @ (d / nd)
    return max(1, int(np.count_nonzero(depth >= depth.max() - float(layer))))


def solid_inertia(shape: str, dims: Sequence[float], mass: float) -> np.ndarray:
    """Body-frame inertia about the centroid of a uniform solid: box (half extents), sphere (radius) or
    capsule (radius, cylinder half length; cylinder + two hemispheres, axis local z)."""
    m = float(mass)
    d = [float(v) for v in dims]
    if shape == "box":
        a, b, c = (2.0 * d[0]) ** 2, (2.0 * d[1]) ** 2, (2.0 * d[2]) ** 2
        return np.diag([b + c, a + c, a + b]) * (m / RECT_SECTION_INERTIA_DIVISOR)
    if shape == "sphere":
        return np.eye(3) * (0.4 * m * d[0] * d[0])
    if shape == "capsule":
        r, hl = d[0], d[1]
        v_cyl = math.pi * r * r * 2.0 * hl
        v_sph = 4.0 / 3.0 * math.pi * r ** 3
        m_cyl = m * v_cyl / (v_cyl + v_sph)
        m_sph = m - m_cyl
        L = 2.0 * hl
        i_axial = 0.5 * m_cyl * r * r + 0.4 * m_sph * r * r
        # hemispheres: own inertia 2/5 m r^2 about their centers (3/8 r centroid offset), shifted by L/2
        i_sph_t = m_sph * (0.4 * r * r + 0.25 * L * L + 0.375 * L * r)
        i_trans = m_cyl * (3.0 * r * r + L * L) / RECT_SECTION_INERTIA_DIVISOR + i_sph_t
        return np.diag([i_trans, i_trans, i_axial])
    return np.zeros((3, 3))


def rigid_support_points(shape: str) -> int:
    """Rigid sample points carrying a resting body: box face corners (4), capsule ends (2), sphere (1)."""
    return {"box": 4, "capsule": 2, "sphere": 1}.get(shape, 1)


# ---------------------------------------------------------------------------
# Stable Neo-Hookean tangent: analytic eigensystem and its PSD projection
# ---------------------------------------------------------------------------


def snh_first_piola(F: np.ndarray, mu: float, lam: float) -> np.ndarray:
    """Stable Neo-Hookean ``P = mu F + (lam_snh (J - 1) - mu) cof F`` with ``lam_snh = lam + mu`` (rest-consistent)."""
    F = np.asarray(F, dtype=np.float64)
    lam_snh = float(lam) + float(mu)
    return float(mu) * F + (lam_snh * (np.linalg.det(F) - 1.0) - float(mu)) * _cof(F)


def _rotation_variant_svd(F: np.ndarray):
    U, s, Vt = np.linalg.svd(np.asarray(F, dtype=np.float64))
    V = Vt.T
    if np.linalg.det(U) < 0.0:
        U[:, 2] = -U[:, 2]
        s[2] = -s[2]
    if np.linalg.det(V) < 0.0:
        V[:, 2] = -V[:, 2]
        s[2] = -s[2]
    return U, s, V


def snh_psd_tangent_apply(F: np.ndarray, dF: np.ndarray, mu: float, lam: float) -> np.ndarray:
    """CPU twin of the device clamped tangent: ``H+ : dF`` with ``H = d2 Psi_SNH / dF2`` projected onto its PSD part.

    In ``D = U^T dF V`` (rotation-variant SVD ``F = U diag(s) V^T``, ``a = lam_snh (J - 1) - mu``) the Hessian is block
    diagonal: twist (skew part of the off-diagonal pair opposite axis k) ``mu + a s_k``, flip (symmetric part)
    ``mu - a s_k``, and the scaling block ``mu I + lam_snh g g^T + a M`` on ``diag(D)`` with ``g = (s1 s2, s0 s2, s0 s1)``,
    ``M_ij = s_k`` (i != j). Negative eigenvalues are clamped to zero.
    """
    U, s, V = _rotation_variant_svd(F)
    mu = float(mu)
    lam_snh = float(lam) + mu
    a = lam_snh * (s[0] * s[1] * s[2] - 1.0) - mu
    tw = np.maximum(mu + a * s, 0.0)
    fl = np.maximum(mu - a * s, 0.0)
    g = np.array([s[1] * s[2], s[0] * s[2], s[0] * s[1]])
    M = np.array([[0.0, s[2], s[1]], [s[2], 0.0, s[0]], [s[1], s[0], 0.0]])
    w, Q = np.linalg.eigh(mu * np.eye(3) + lam_snh * np.outer(g, g) + a * M)
    As = (Q * np.maximum(w, 0.0)) @ Q.T
    D = U.T @ np.asarray(dF, dtype=np.float64) @ V
    O = np.diag(As @ np.diag(D))
    for (i, j, k) in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
        t = 0.5 * (D[i, j] - D[j, i])
        f = 0.5 * (D[i, j] + D[j, i])
        O[i, j] = tw[k] * t + fl[k] * f
        O[j, i] = -tw[k] * t + fl[k] * f
    return U @ O @ V.T


# ---------------------------------------------------------------------------
# Inversion guard and boundary extraction
# ---------------------------------------------------------------------------


def _cof(A: np.ndarray) -> np.ndarray:
    return np.stack([np.cross(A[:, 1], A[:, 2]), np.cross(A[:, 2], A[:, 0]), np.cross(A[:, 0], A[:, 1])], axis=1)


def det_polynomial(F: np.ndarray, G: np.ndarray) -> Tuple[float, float, float, float]:
    """Coefficients of ``det(F + a G) = d0 + d1 a + d2 a^2 + d3 a^3``."""
    F = np.asarray(F, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    return float(np.linalg.det(F)), float(np.sum(_cof(F) * G)), float(np.sum(F * _cof(G))), float(np.linalg.det(G))


def inversion_step_fraction(F: np.ndarray, G: np.ndarray, s: float) -> float:
    """Largest ``alpha in (0, 1]`` with ``det(F + a G) >= s det F`` for every ``a in [0, alpha]``.

    Mirrors the device guard: ``p(a) = det(F + a G) - s det F`` is positive at ``0``; its first sign change
    in ``(0, 1]`` is bracketed through the critical points of the cubic and refined by bisection to float32
    resolution. Returns ``1`` when ``det F <= 0`` (already inverted: no guard possible).
    """
    d0, d1, d2, d3 = det_polynomial(F, G)
    if d0 <= 0.0:
        return 1.0
    c0 = d0 * (1.0 - float(s))

    def p(a):
        return c0 + a * (d1 + a * (d2 + a * d3))

    qa, qb, qc = 3.0 * d3, 2.0 * d2, d1
    crit = []
    if qa != 0.0:
        disc = qb * qb - 4.0 * qa * qc
        if disc >= 0.0:
            sq = math.sqrt(disc)
            crit = [(-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa)]
    elif qb != 0.0:
        crit = [-qc / qb]
    pts = [0.0] + sorted(c for c in crit if 0.0 < c < 1.0) + [1.0]
    for lo, hi in zip(pts[:-1], pts[1:]):
        if p(hi) < 0.0:
            for _ in range(int(np.finfo(np.float32).nmant) + 1):
                mid = 0.5 * (lo + hi)
                if p(mid) >= 0.0:
                    lo = mid
                else:
                    hi = mid
            return lo
    return 1.0


_TET_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
_HEX_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def boundary_vertices(n_verts: int, *, tets: Optional[np.ndarray] = None, hexes: Optional[np.ndarray] = None,
                      tris: Optional[np.ndarray] = None) -> np.ndarray:
    """Sorted vertex ids on the boundary: faces of tets / hexes used once, plus every cloth vertex."""
    on = np.zeros(int(n_verts), dtype=bool)
    for elems, faces in ((tets, _TET_FACES), (hexes, _HEX_FACES)):
        if elems is None or len(elems) == 0:
            continue
        arr = np.asarray(elems, dtype=np.int64).reshape(len(elems), -1)
        count: Dict[Tuple[int, ...], int] = {}
        for e in arr:
            for f in faces:
                key = tuple(sorted(int(e[i]) for i in f))
                count[key] = count.get(key, 0) + 1
        for key, c in count.items():
            if c == 1:
                on[list(key)] = True
    if tris is not None and len(tris) > 0:
        on[np.asarray(tris, dtype=np.int64).reshape(-1)] = True
    return np.nonzero(on)[0].astype(np.int32)
