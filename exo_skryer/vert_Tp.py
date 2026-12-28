"""Temperature-pressure profiles, ``(p_lev, params) -> (T_lev, T_lay)``. Pressure in dyne cm^-2, bottom first."""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp

from .data_constants import bar

# Hopf function, rational fit in log10 tau
FIT_P = jnp.asarray([0.6162, -0.3799, 2.395, -2.041, 2.578])
FIT_Q = jnp.asarray([-0.9799, 3.917, -3.17, 3.69])

__all__ = [
    "hopf_function",
    "isothermal",
    "Barstow",
    "strat_rcb",
    "STRAT_RCB_PARAMS",
    "Milne",
    "Modified_Milne",
    "Guillot",
    "Modified_Guillot",
    "MandS",
    "Line",
    "picket_fence",
]


def hopf_function(tau: jnp.ndarray) -> jnp.ndarray:
    """Hopf function q(tau)."""
    tau = jnp.asarray(tau)
    tiny = jnp.finfo(tau.dtype).tiny
    tau_safe = jnp.maximum(tau, tiny)

    x = jnp.log10(tau_safe)

    # Rational fit, Horner
    p0, p1, p2, p3, p4 = FIT_P
    q0, q1, q2, q3 = FIT_Q
    num = ((((p0 * x + p1) * x + p2) * x + p3) * x + p4)
    den = ((((1.0 * x + q0) * x + q1) * x + q2) * x + q3)
    mid = num / den

    # Linear in tau for low tau
    low = 0.577351 + (tau_safe - 0.0) * (0.588236 - 0.577351) / (0.01 - 0.0)

    # Linear in log10 tau for high tau
    x0 = jnp.log10(5.0)
    x1 = jnp.log10(10000.0)
    high = 0.710398 + (x - x0) * (0.710446 - 0.710398) / (x1 - x0)

    out = jnp.where(tau_safe < 0.01, low, mid)
    out = jnp.where(tau_safe > 5.0, high, out)
    return out

def isothermal(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Isothermal profile at ``T_iso`` [K]."""
    nlev = jnp.size(p_lev)
    T_iso = params["T_iso"]
    T_lev = jnp.full((nlev,), T_iso)
    T_lay = jnp.full((nlev-1,), T_iso)
    return T_lev, T_lay

def Barstow(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Barstow et al. (2020) profile: isothermal at ``T_strat`` [K] above 0.1 bar, adiabat to 1 bar, isothermal below."""
    T_strat = params["T_strat"]
    kappa = 2.0 / 7.0
    p1 = 0.1 * bar
    p2 = 1.0 * bar
    p_for_adiabat = jnp.maximum(p_lev, p1)
    T_adiabat = T_strat * (p_for_adiabat / p1) ** kappa
    T_deep = T_strat * (p2 / p1) ** kappa
    T_lev = jnp.where(p_lev <= p1, T_strat, jnp.where(p_lev <= p2, T_adiabat, T_deep))
    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay

STRAT_RCB_PARAMS = ("T_strat", "T_deep", "log_10_p_strat", "log_10_p_rcb")


def strat_rcb(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Isothermal stratosphere joined to a deep adiabat at the radiative-convective boundary (RCB).

    - p <= p_strat: ``T_strat``
    - p_strat < p < p_rcb: linear in log p, from ``T_strat`` to ``T_deep``
    - p >= p_rcb: T_deep (p / p_rcb)^kappa

    Parameters
    ----------
    params : dict
        ``T_strat`` [K], ``T_deep`` [K] at the RCB, ``log_10_p_strat`` [bar], ``log_10_p_rcb`` [bar], optional
        ``kappa_ad`` (R / c_p, default 2/7).
    """
    T_strat, T_deep = params["T_strat"], params["T_deep"]
    lp1, lp2 = params["log_10_p_strat"], params["log_10_p_rcb"]
    kappa = params.get("kappa_ad", 2.0 / 7.0)
    lp = jnp.log10(jnp.maximum(p_lev / bar, 1e-300))
    # p_rcb <= p_strat gives a step, not 0/0
    x = jnp.clip((lp - lp1) / jnp.maximum(lp2 - lp1, 1e-6), 0.0, 1.0)
    T_ramp = T_strat + x * (T_deep - T_strat)
    T_adiabat = T_deep * 10.0 ** (kappa * jnp.maximum(lp - lp2, 0.0))
    T_lev = jnp.where(lp >= lp2, T_adiabat, T_ramp)
    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay

def Modified_Milne(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Milne profile with a stretched exponential change to a skin temperature at low pressure.

    Parameters
    ----------
    params : dict
        ``T_int`` [K], ``log_10_k_ir`` [cm2 g-1], ``log_10_g`` [cm s-2], ``T_ratio`` (T_skin / T_int),
        ``log_10_p_t`` transition pressure [bar], ``beta`` stretching exponent.
    """

    # Parameters
    g = 10.0**params["log_10_g"]
    T_int = params["T_int"]
    k_ir = 10.0**params["log_10_k_ir"]
    T_ratio = params["T_ratio"]
    p_t = (10.0**params["log_10_p_t"]) * bar
    beta = params["beta"]

    # Optical depth
    tau_ir = k_ir / g * p_lev

    # Hopf function, from its value at the top to the deep limit
    q_inf = 0.710446
    q0 = (4.0 / 3.0) * (T_ratio**4)

    sig = jnp.exp(-((p_lev / p_t) ** beta))
    q = q_inf + (q0 - q_inf) * sig

    # T-p profile
    T_lev = (0.75 * T_int**4 * (q + tau_ir)) ** 0.25

    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay


def Milne(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Milne profile for internal heating only.

    Parameters
    ----------
    params : dict
        ``T_int`` [K], ``log_10_k_ir`` [cm2 g-1], ``log_10_g`` [cm s-2].
    """
    # Parameters
    g = 10.0**params["log_10_g"]
    T_int = params["T_int"]
    k_ir = 10.0**params["log_10_k_ir"]
    # Optical depth
    tau_ir = k_ir / g * p_lev
    # T-p profile
    T_lev = (0.75 * T_int**4 * (hopf_function(tau_ir) + tau_ir)) ** 0.25
    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay


def Guillot(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Guillot (2010) semi-grey profile.

    Parameters
    ----------
    params : dict
        ``T_int`` [K], ``T_eq`` [K], ``log_10_k_ir`` [cm2 g-1], ``log_10_gam_v`` visible / infrared opacity,
        ``log_10_g`` [cm s-2], ``f_hem`` redistribution factor.
    """
    # Parameters
    T_int = params["T_int"]
    T_eq = params["T_eq"]
    k_ir = 10.0**params["log_10_k_ir"]
    gam = 10.0**params["log_10_gam_v"]
    g = 10.0**params["log_10_g"]
    f = params["f_hem"]
    # Optical depth
    tau_ir = k_ir / g * p_lev
    sqrt3 = jnp.sqrt(3.0)
    # Internal and irradiated parts
    milne = 0.75 * T_int**4 * (2.0 / 3.0 + tau_ir)
    guillot = 0.75 * T_eq**4 * 4.0*f * (
        2.0 / 3.0
        + 1.0 / (gam * sqrt3)
        + (gam / sqrt3 - 1.0 / (gam * sqrt3)) * jnp.exp(-gam * tau_ir * sqrt3)
    )
    # T-p profile
    T_lev = (milne + guillot) ** 0.25
    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay


def Modified_Guillot(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Guillot (2010) profile with a pressure-dependent Hopf term for the irradiation.

    The irradiated Hopf term goes from ``q_irr_0`` at low pressure to 2/3 at depth.

    Parameters
    ----------
    params : dict
        As ``Guillot``, and ``q_irr_0``, ``log_10_p_t`` transition pressure [bar], ``beta`` stretching exponent.
    """
    # Parameters
    T_int = params["T_int"]
    T_eq = params["T_eq"]
    k_ir = 10.0 ** params["log_10_k_ir"]
    gam = 10.0 ** params["log_10_gam_v"]
    g = 10.0 ** params["log_10_g"]
    f = params["f_hem"]
    q_irr_0 = params["q_irr_0"]
    p_t = (10.0 ** params["log_10_p_t"]) * bar
    beta = params["beta"]

    # Optical depth
    tau_ir = (k_ir / g) * p_lev
    sqrt3 = jnp.sqrt(3.0)

    # Internal Hopf term in the Eddington limit
    q_int = 2.0 / 3.0

    # Irradiated Hopf term, 2/3 at depth
    q_irr_inf = 2.0/3.0
    sig = jnp.exp(-((p_lev / p_t) ** beta))
    q_irr = q_irr_inf + (q_irr_0 - q_irr_inf) * sig

    # Internal and irradiated parts
    internal = 0.75 * T_int**4 * (q_int + tau_ir)
    irradiated = 0.75 * T_eq**4 * 4.0 * f * (
        q_irr
        + 1.0 / (gam * sqrt3)
        + (gam / sqrt3 - 1.0 / (gam * sqrt3)) * jnp.exp(-gam * tau_ir * sqrt3)
    )

    # T-p profile
    T_lev = jnp.maximum(internal + irradiated, 0.0) ** 0.25
    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay


# Width of the box-car in MandS [dex]
_MS_SMOOTH_DEX = 0.7


def MandS(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Three-layer profile of Madhusudhan & Seager (2009), Eqs. 1-2 with beta = 0.5.

    - P0 < P < P1: P = P0 exp(a1 (T - T0)^0.5)
    - P1 < P < P3: P = P2 exp(a2 (T - T2)^0.5), inverted for P2 > P1
    - P > P3: T = T3

    P0 is the top of the grid, T2 and T3 follow from continuity. The kinks are smoothed with a box-car of 0.7 dex,
    10 of the 100 layers in the paper. NaN if P1 is above the grid, P3 < P1 or a temperature is not positive.

    Parameters
    ----------
    params : dict
        ``a1``, ``a2`` [K^-1/2], ``log_10_P1``, ``log_10_P2``, ``log_10_P3`` [bar], ``T_ref`` [K], T0 in the paper.
    """
    # ln P [bar] of the levels and layer boundaries
    ln10 = jnp.log(10.0)
    x = jnp.log(jnp.asarray(p_lev) / bar)
    x0 = jnp.min(x)
    x1, x2, x3 = (params[k] * ln10 for k in ("log_10_P1", "log_10_P2", "log_10_P3"))

    # T = T_ref + (ln(P / P_ref) / a)^2
    T0 = params["T_ref"]
    c1 = 1.0 / jnp.maximum(params["a1"] ** 2, 1e-24)
    c2 = 1.0 / jnp.maximum(params["a2"] ** 2, 1e-24)

    # Continuity at P1 and P3
    T1 = T0 + c1 * (x1 - x0) ** 2
    T2 = T1 - c2 * (x1 - x2) ** 2
    T3 = T2 + c2 * (x3 - x2) ** 2

    def T_integral(xx):
        """Integral of T over ln P, from the top."""
        y1 = jnp.clip(xx, x0, x1)
        y2 = jnp.clip(xx, x1, x3)
        layer_1 = T0 * (y1 - x0) + c1 * (y1 - x0) ** 3 / 3.0
        layer_2 = T2 * (y2 - x1) + c2 * ((y2 - x2) ** 3 - (x1 - x2) ** 3) / 3.0
        layer_3 = T3 * jnp.maximum(xx - x3, 0.0)
        return layer_1 + layer_2 + layer_3

    # Box-car average of the profile
    half = 0.5 * _MS_SMOOTH_DEX * ln10
    lo, hi = jnp.maximum(x - half, x0), x + half
    T_lev = (T_integral(hi) - T_integral(lo)) / (hi - lo)

    # Reject profiles that are not possible
    valid = (x1 >= x0) & (x3 >= x1) & jnp.all(T_lev > 0.0)
    T_lev = jnp.where(valid, T_lev, jnp.nan)
    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay


def Line(p_lev: jnp.ndarray,params: Dict[str, jnp.ndarray],) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Line et al. (2013) profile with two visible channels.

    Parameters
    ----------
    params : dict
        ``T_int`` [K], ``T_eq`` [K], ``f_hem`` redistribution factor, ``log_10_k_ir`` [cm2 g-1], ``log_10_g`` [cm s-2],
        ``log_10_gam_v1`` and ``log_10_gam_v2`` visible / infrared opacity, ``alpha`` share of the second channel.
    """
    # Parameters
    T_int = params["T_int"]
    T_eq = params["T_eq"]
    f = params["f_hem"]

    k_ir = 10.0 ** params["log_10_k_ir"]
    g = 10.0 ** params["log_10_g"]

    gam1 = 10.0 ** params["log_10_gam_v1"]
    gam2 = 10.0 ** params["log_10_gam_v2"]
    alpha = params["alpha"]

    # Optical depth
    tau = (k_ir / g) * p_lev

    T_irr4 = (4.0 * f) * (T_eq**4)

    def xi_gamma(tau_: jnp.ndarray, gamma: jnp.ndarray) -> jnp.ndarray:
        """Absorption term of one visible band."""
        x = gamma * tau_
        # Exponential integral E2
        E2 = jsp.special.expn(2, x)

        term0 = 2.0 / 3.0
        term1 = (2.0 / (3.0 * gamma)) * (1.0 + (x / 2.0 - 1.0) * jnp.exp(-x))
        term2 = (2.0 * gamma / 3.0) * (1.0 - (tau_**2) / 2.0) * E2
        return term0 + term1 + term2

    # Line et al. (2013), Eq. 13
    T4 = (3.0 * T_int**4 / 4.0) * (2.0 / 3.0 + tau)
    T4 += (3.0 * T_irr4 / 4.0) * (1.0 - alpha) * xi_gamma(tau, gam1)
    T4 += (3.0 * T_irr4 / 4.0) * alpha * xi_gamma(tau, gam2)

    T_lev = T4 ** 0.25
    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay

# Half-width in log10 R around the grey limit R = 1, where the closed form is 0/0
_PF_GREY_DELTA = 1.0e-3


def picket_fence(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Picket fence profile (Parmentier & Guillot 2014; Parmentier et al. 2015).

    Close to the grey limit R = 1, where the closed form is 0/0, a cubic Hermite in log10 R joins the two sides.

    Parameters
    ----------
    params : dict
        ``T_int`` [K], ``T_eq`` [K], ``log_10_k_ir`` [cm2 g-1], ``log_10_gam_v`` visible / infrared opacity,
        ``log_10_R``, ``Beta``, ``log_10_g`` [cm s-2], ``f_hem`` redistribution factor.
    """

    x = jnp.asarray(params["log_10_R"])
    delta = _PF_GREY_DELTA
    near_grey = jnp.abs(x) < delta
    T_far = _picket_fence_T_lev(p_lev, params, jnp.where(near_grey, delta, x))

    # Cubic Hermite with the value and slope at both edges
    def _T_and_slope(x0):
        x0 = jnp.asarray(x0, dtype=x.dtype)
        return jax.jvp(lambda xx: _picket_fence_T_lev(p_lev, params, xx), (x0,), (jnp.ones_like(x0),))

    T_lo, dT_lo = _T_and_slope(-delta)
    T_hi, dT_hi = _T_and_slope(delta)
    # Cubic Hermite polynomial between them
    h = 2.0 * delta
    t = jnp.clip((x + delta) / h, 0.0, 1.0)
    t2, t3 = t * t, t * t * t
    T_bridge = ((2.0 * t3 - 3.0 * t2 + 1.0) * T_lo + (t3 - 2.0 * t2 + t) * h * dT_lo
                + (-2.0 * t3 + 3.0 * t2) * T_hi + (t3 - t2) * h * dT_hi)
    # Use it only near the grey limit
    T_lev = jnp.where(near_grey, T_bridge, T_far)

    T_lay = 0.5 * (T_lev[:-1] + T_lev[1:])
    return T_lev, T_lay


def _picket_fence_T_lev(p_lev: jnp.ndarray, params: Dict[str, jnp.ndarray], log_10_R) -> jnp.ndarray:
    """Picket fence T_lev for a given log10 R (Parmentier & Guillot 2014, Eqs. 76-81)."""
    # Parameters
    T_int = params["T_int"]
    T_eq = params["T_eq"]
    k_ir = 10.0**params["log_10_k_ir"]
    gam_v = 10.0**params["log_10_gam_v"]
    R = 10.0**log_10_R
    B = params["Beta"]
    g = 10.0**params["log_10_g"]
    f = params["f_hem"]

    # Optical depth
    tau_ir = k_ir / g * p_lev

    mu = 1.0/jnp.sqrt(3.0)

    gv = gam_v / mu

    # Ratios of the two opacities to the Rosseland mean
    s = B + R - B * R
    gam_p = s + s / R - (s * s) / R
    gam_1 = s
    gam_2 = s / R

    # Optical depth where the two bands become coupled
    tau_lim = (jnp.sqrt(R) * jnp.sqrt(B * (1.0 - B) * (R - 1.0) ** 2 + R)) / (jnp.sqrt(3.0) * s ** 2)

    # Logarithmic terms
    At1 = gam_1**2 * jnp.log(1.0 + 1.0 / (tau_lim * gam_1))
    At2 = gam_2**2 * jnp.log(1.0 + 1.0 / (tau_lim * gam_2))
    Av1 = gam_1**2 * jnp.log(1.0 + gv / gam_1)
    Av2 = gam_2**2 * jnp.log(1.0 + gv / gam_2)

    # Coefficients a and b
    a0 = 1.0 / gam_1 + 1.0 / gam_2

    a1 = -(1.0 / (3.0 * tau_lim**2)) * (
        (gam_p / (1.0 - gam_p)) * ((gam_1 + gam_2 - 2.0) / (gam_1 + gam_2))
        + (gam_1 + gam_2) * tau_lim
        - (At1 + At2) * tau_lim**2
    )

    # Coefficients a2 and a3, from the visible heating
    den_v = (1.0 - (gv**2) * (tau_lim**2))

    num_a2 = (
        (3.0 * gam_1**2 - gv**2) * (3.0 * gam_2**2 - gv**2) * (gam_1 + gam_2)
        - 3.0 * gv * (6.0 * gam_1**2 * gam_2**2 - gv**2 * (gam_1**2 + gam_2**2))
    )

    a2 = (tau_lim**2 / (gam_p * gv**2)) * (num_a2 / den_v)

    a3 = -(
        tau_lim**2
        * (3.0 * gam_1**2 - gv**2)
        * (3.0 * gam_2**2 - gv**2)
        * (Av2 + Av1)
    ) / (gam_p * gv**3 * den_v)

    # Coefficients b
    term_b0 = (
        (gam_1 * gam_2 / (gam_1 - gam_2)) * (At1 - At2) / 3.0
        - (gam_1 * gam_2) ** 2 / jnp.sqrt(3.0 * gam_p)
        - (gam_1 * gam_2) ** 3 / ((1.0 - gam_1) * (1.0 - gam_2) * (gam_1 + gam_2))
    )
    b0 = 1.0 / term_b0

    b1 = (
        gam_1 * gam_2
        * (3.0 * gam_1**2 - gv**2)
        * (3.0 * gam_2**2 - gv**2)
        * tau_lim**2
    ) / (gam_p * gv**2 * (gv**2 * tau_lim**2 - 1.0))

    b2 = (3.0 * (gam_1 + gam_2) * gv**3) / (
        (3.0 * gam_1**2 - gv**2) * (3.0 * gam_2**2 - gv**2)
    )

    b3 = (Av2 - Av1) / (gv * (gam_1 - gam_2))

    # Eqs. 77-81
    A_pf = (a0 + a1 * b0) / 3.0
    B_pf = -(1.0 / 3.0) * ((gam_1 * gam_2) ** 2 / gam_p) * b0
    C_pf = -(1.0 / 3.0) * (b0 * b1 * (1.0 + b2 + b3) * a1 + a2 + a3)
    D_pf = (1.0 / 3.0) * ((gam_1 * gam_2) ** 2 / gam_p) * b0 * b1 * (1.0 + b2 + b3)
    E_pf = (
        (3.0 - (gv / gam_1) ** 2) * (3.0 - (gv / gam_2) ** 2)
    ) / (9.0 * gv * ((gv * tau_lim) ** 2 - 1.0))

    # Eq. 76
    T_lev = (3.0 * T_int**4 / 4.0) * (tau_ir + A_pf + B_pf * jnp.exp(-tau_ir / tau_lim)) \
        + (3.0 * T_eq**4 / 4.0) * 4.0*f * (C_pf + D_pf * jnp.exp(-tau_ir / tau_lim) + E_pf * jnp.exp(-gv * tau_ir))
    return T_lev**0.25
