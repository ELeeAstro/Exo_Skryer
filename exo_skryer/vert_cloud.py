"""Vertical cloud profiles, ``(p_lay, T_lay, mu_lay, rho_lay, nd_lay, params) -> q_c_lay`` [g of cloud per g of gas].

Pressures in dyne cm^-2, bottom first. With ``p_lev`` a layer holding a cloud edge is filled by the fraction of its mass
inside the cloud. ``return_cover`` also returns the fraction of each layer inside the cloud.
"""

from typing import Dict, Optional
import jax
import jax.numpy as jnp

from .data_constants import bar

__all__ = [
    "no_cloud",
    "f_sed_profile",
    "f_sed_beta_profile",
    "slab_profile",
    "const_profile",
]


def _layer_overlap(p_lev: jnp.ndarray, p_top: jnp.ndarray, p_bot: jnp.ndarray) -> jnp.ndarray:
    """Fraction of the mass of each layer inside [p_top, p_bot]. ``p_lev`` (nlay+1,) is bottom first."""
    p_hi = p_lev[:-1]
    p_lo = p_lev[1:]
    overlap = jnp.minimum(p_hi, p_bot) - jnp.maximum(p_lo, p_top)
    return jnp.clip(overlap / (p_hi - p_lo), 0.0, 1.0)


def no_cloud(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    rho_lay: jnp.ndarray,
    nd_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    """No cloud."""
    nlay = T_lay.shape[0]
    return jnp.zeros(nlay)


def f_sed_profile(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    rho_lay: jnp.ndarray,
    nd_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    p_lev: Optional[jnp.ndarray] = None,
    return_cover: bool = False,
):
    """Power law above the cloud base, with f_sed as the exponent (Ackerman & Marley 2001).

        q_c(P) = q_c_0 (P / P_base)^f_sed   for P < P_base
        q_c(P) = 0                          for P >= P_base

    Parameters
    ----------
    params : dict
        ``log_10_q_c`` mass mixing ratio at the base, ``log_10_f_sed``, ``log_10_p_base`` [bar].
    """
    q_c_0 = 10.0 ** params["log_10_q_c"]
    f_sed = 10.0 ** params["log_10_f_sed"]

    p_base = 10.0 ** params["log_10_p_base"] * bar

    if p_lev is None:
        # Whole layers above the base
        cover = (p_lay < p_base).astype(p_lay.dtype)
        p_eval = p_lay
    else:
        # Fraction of each layer's mass above the base
        cover = _layer_overlap(p_lev, jnp.zeros_like(p_base), p_base)
        p_eval = jnp.minimum(p_lay, p_base)

    q_c_lay = q_c_0 * (p_eval / jnp.maximum(p_base, 1e-30)) ** f_sed * cover
    return (q_c_lay, cover) if return_cover else q_c_lay


def f_sed_beta_profile(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    rho_lay: jnp.ndarray,
    nd_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    p_lev: Optional[jnp.ndarray] = None,
    return_cover: bool = False,
):
    """Power law with an exponential drop-off above the base, and a steep power law below.

        q_c(P) = q_c_base (P/P_base)^alpha_top exp[beta_0 (P/P_base - 1)]   for P <= P_base
        q_c(P) = q_c_base (P/P_base)^(-alpha_bot)                           for P >  P_base

    beta_0 -> 0 is ``f_sed_profile`` with alpha_top = f_sed. The tail below the base is for evaporating particles.

    Parameters
    ----------
    params : dict
        ``log_10_q_c`` mass mixing ratio at the base, ``log_10_p_base`` [bar], ``log_10_alpha_top``, ``log_10_beta_0``,
        optional ``alpha_bot`` (default 20).
    """
    del T_lay, mu_lay, rho_lay, nd_lay, p_lev
    # Cloud parameters
    q_c_base = 10.0 ** params["log_10_q_c"]
    p_base = 10.0 ** params["log_10_p_base"] * bar
    alpha_top = 10.0 ** params["log_10_alpha_top"]
    beta_0 = 10.0 ** params["log_10_beta_0"]
    alpha_bot = params.get("alpha_bot", 20.0)

    # Pressure relative to the cloud base
    x = p_lay / jnp.maximum(p_base, 1e-30)
    # Keep each branch on its own side, so the other one cannot overflow
    x_top = jnp.minimum(x, 1.0)
    x_bot = jnp.maximum(x, 1.0)
    q_top = x_top ** alpha_top * jnp.exp(beta_0 * (x_top - 1.0))
    q_bot = x_bot ** (-alpha_bot)
    q_c_lay = q_c_base * jnp.where(x <= 1.0, q_top, q_bot)
    cover = jnp.ones_like(p_lay)
    return (q_c_lay, cover) if return_cover else q_c_lay


# Condensation curves

# log10 p_vap[bar] = B - A / T - C log10(p[bar]) - D [M/H], vapour abundance x_solar 10^[M/H]
# Mg2SiO4: Visscher, Lodders & Fegley (2010), as in virga (x_solar 3.063e-5 by number, Morley et al. 2024)
CONDENSATES = {
    "Mg2SiO4": {"A": 32488.0, "B": 14.88, "C": 0.2, "D": 1.4, "x_solar": 3.063e-5},
}


def condensation_temperature(species: str, p_bar, MH=0.0):
    """Condensation temperature [K] at total pressure ``p_bar`` [bar] and [M/H] [dex], as virga ``condensation_t``.

    From p_vap(T, p) = x_solar 10^[M/H] p.
    """
    c = CONDENSATES[species]
    return c["A"] / (c["B"] - jnp.log10(c["x_solar"]) - (1.0 + c["C"]) * jnp.log10(p_bar) - (1.0 + c["D"]) * MH)


def condensation_fraction(species: str, p_lay, T_lay, MH=0.0, width: float = 20.0):
    """sigmoid((T_cond(p) - T) / width), 1 where the condensate is stable. ``p_lay`` [dyne cm^-2], ``width`` [K]."""
    return jax.nn.sigmoid((condensation_temperature(species, p_lay / bar, MH) - T_lay) / width)


def slab_profile(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    rho_lay: jnp.ndarray,
    nd_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    p_lev: Optional[jnp.ndarray] = None,
    return_cover: bool = False,
):
    """Constant q_c between P_top and P_top + dP, zero outside.

    Parameters
    ----------
    params : dict
        ``log_10_p_top_slab`` [bar], ``log_10_dp_slab`` pressure width [bar], ``log_10_q_c`` mass mixing ratio, not
        needed for grey clouds that only use the cover.
    """
    # Grey clouds only use the cover
    q_c_slab = 10.0 ** params["log_10_q_c"] if "log_10_q_c" in params else 1.0

    P_top = 10.0 ** params["log_10_p_top_slab"] * bar
    Delta_p = 10.0 ** params["log_10_dp_slab"] * bar
    P_bot = P_top + Delta_p

    if p_lev is None:
        # Whole layers inside the slab
        cover = jnp.logical_and(p_lay >= P_top, p_lay <= P_bot).astype(p_lay.dtype)
    else:
        # Fraction of each layer's mass inside [P_top, P_bot]
        cover = _layer_overlap(p_lev, P_top, P_bot)

    q_c_lay = q_c_slab * cover
    return (q_c_lay, cover) if return_cover else q_c_lay


def const_profile(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    rho_lay: jnp.ndarray,
    nd_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    """Constant mass mixing ratio ``log_10_q_c``."""
    q_c = 10.0 ** params["log_10_q_c"]

    nlay = T_lay.shape[0]
    return jnp.full(nlay, q_c)
