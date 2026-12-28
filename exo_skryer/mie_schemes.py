"""Mie theory approximations: efficiencies from n, k and the size parameter x."""

from typing import Tuple
import math

import jax.numpy as jnp

__all__ = [
    "rayleigh",
    "madt",
    "lxmie",
]


def rayleigh(n: jnp.ndarray, k: jnp.ndarray, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Rayleigh limit, for small particles (x << 1), Bohren & Huffman (1983).

    Parameters
    ----------
    n, k : `~jax.numpy.ndarray`
        Real and imaginary refractive index.
    x : `~jax.numpy.ndarray`
        Size parameter 2 pi r / wl.

    Returns
    -------
    Q_ext, Q_sca, g : `~jax.numpy.ndarray`
        Extinction and scattering efficiency, asymmetry parameter.
    """
    # Complex refractive index and polarizability
    m = n + 1j * k
    m2 = m * m
    alp = (m2 - 1.0) / (m2 + 2.0)

    # Small particle expansion
    term = 1.0 + (x**2 / 15.0) * alp * ((m2 * m2 + 27.0 * m2 + 38.0) / (2.0 * m2 + 3.0))
    Q_ext_ray = 4.0 * x * jnp.imag(alp * term) + (8.0 / 3.0) * x**4 * jnp.real(alp**2)
    Q_sca_ray = (8.0 / 3.0) * x**4 * jnp.real(alp * jnp.conj(alp))

    # Isotropic
    g_ray = 0.0

    return Q_ext_ray, Q_sca_ray, g_ray


# Series coefficients of the MADT absorption for small z = 4 k x (z^1 to z^8):
# c_n = 2 (-1)^(n+1) (n+1) / (n+2)!
_MADT_QABS_SERIES = tuple(2.0 * (-1) ** (n + 1) * (n + 1) / math.factorial(n + 2) for n in range(1, 9))


def madt(n: jnp.ndarray, k: jnp.ndarray, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Modified anomalous diffraction theory (MADT), for x >~ 1 and soft particles (n <~ 3).

    Parameters
    ----------
    n, k : `~jax.numpy.ndarray`
        Real and imaginary refractive index.
    x : `~jax.numpy.ndarray`
        Size parameter 2 pi r / wl.

    Returns
    -------
    Q_ext, Q_sca, g : `~jax.numpy.ndarray`
        Extinction and scattering efficiency, asymmetry parameter.
    """
    # Avoid division by zero
    k_min = 1e-12
    k_eff = jnp.maximum(k, k_min)

    dn = n - 1.0
    dn_safe = jnp.where(jnp.abs(dn) < 1e-12, jnp.sign(dn + 1e-30) * 1e-12, dn)

    # Phase shift parameter and absorption angle
    rho = 2.0 * x * dn_safe
    rho_safe = jnp.where(jnp.abs(rho) < 1e-12, jnp.sign(rho + 1e-30) * 1e-12, rho)

    beta = jnp.arctan2(k_eff, dn_safe)
    tan_b = jnp.tan(beta)

    # Anomalous diffraction extinction
    exp_arg = -rho_safe * tan_b
    exp_arg = jnp.clip(exp_arg, -80.0, 80.0)
    exp_rho = jnp.exp(exp_arg)

    cosb_over_rho = jnp.cos(beta) / rho_safe

    Q_ext_madt = (
        2.0
        - 4.0 * exp_rho * cosb_over_rho * jnp.sin(rho - beta)
        - 4.0 * exp_rho * (cosb_over_rho**2) * jnp.cos(rho - 2.0 * beta)
        + 4.0 * (cosb_over_rho**2) * jnp.cos(2.0 * beta)
    )

    # Anomalous diffraction absorption
    z = 4.0 * k_eff * x
    z_safe = jnp.maximum(z, 1e-30)
    exp_z = jnp.exp(jnp.clip(-z_safe, -80.0, 80.0))

    # 1 + 2 e^-z / z + 2 (e^-z - 1) / z^2, use the series for small z to avoid cancellation
    small = z_safe < 0.05
    z_big = jnp.where(small, 1.0, z_safe)
    exp_zb = jnp.where(small, 1.0, exp_z)
    Q_abs_closed = 1.0 + 2.0 * (exp_zb / z_big) + 2.0 * ((exp_zb - 1.0) / (z_big * z_big))
    zs = jnp.where(small, z_safe, 0.0)
    c = _MADT_QABS_SERIES
    Q_abs_series = zs * (
        c[0] + zs * (c[1] + zs * (c[2] + zs * (c[3] + zs * (c[4] + zs * (c[5] + zs * (c[6] + zs * c[7]))))))
    )
    Q_abs_madt = jnp.where(small, Q_abs_series, Q_abs_closed)

    # Correction for internal reflection
    C1 = 0.25 * (1.0 + jnp.exp(-1167.0 * k_eff)) * (1.0 - Q_abs_madt)

    # Correction for the tunnelling (resonance) term
    eps = 0.25 + 0.61 * (1.0 - jnp.exp(-(8.0 * jnp.pi / 3.0) * k_eff)) ** 2
    C2 = (
        jnp.sqrt(2.0 * eps * (x / jnp.pi))
        * jnp.exp(0.5 - eps * (x / jnp.pi))
        * (0.79393 * n - 0.6069)
    )

    # Corrected efficiencies, with the edge term
    Q_abs_madt = (1.0 + C1 + C2) * Q_abs_madt

    Q_edge = (1.0 - jnp.exp(-0.06 * x)) * x ** (-2.0 / 3.0)
    Q_ext_madt = (1.0 + 0.5 * C2) * Q_ext_madt + Q_edge
    Q_sca_madt = Q_ext_madt - Q_abs_madt

    # Asymmetry parameter from the Rayleigh expansion
    numerator = (
        -2.0 * k**6
        + k**4 * (13.0 - 2.0 * n**2)
        + k**2 * (2.0 * n**4 + 2.0 * n**2 - 27.0)
        + 2.0 * n**6 + 13.0 * n**4 + 27.0 * n**2 + 18.0
    )
    denominator = 15.0 * (
        4.0 * k**4
        + 4.0 * k**2 * (2.0 * n**2 - 3.0)
        + (2.0 * n**2 + 3.0)**2
    )
    Cm = numerator / jnp.maximum(denominator, 1e-30)

    # Limit to 0.9 for large particles
    g_madt = jnp.minimum(Cm * x**2, 0.9)

    return Q_ext_madt, Q_sca_madt, g_madt


def lxmie(
    n: jnp.ndarray, k: jnp.ndarray, x: jnp.ndarray, nmax: int = 4096, cf_max_terms: int = 4096, cf_eps: float = 1e-10
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Full Mie theory with LX-MIE (Kitzmann & Heng 2018).

    Parameters
    ----------
    n, k : `~jax.numpy.ndarray`
        Real and imaginary refractive index.
    x : `~jax.numpy.ndarray`
        Size parameter 2 pi r / wl.
    nmax : int
        Number of Mie coefficients.
    cf_max_terms : int
        Maximum number of continued fraction terms.
    cf_eps : float
        Convergence tolerance of the continued fraction.

    Returns
    -------
    Q_ext, Q_sca, g : `~jax.numpy.ndarray`
        Extinction and scattering efficiency, asymmetry parameter.
    """
    from .lxmie_mod import lxmie_jax

    # LX-MIE uses m = n - ik
    m = n - 1j * k

    Q_ext, Q_sca, Q_abs, g = lxmie_jax(m, x, nmax=nmax, cf_max_terms=cf_max_terms, cf_eps=cf_eps)

    return Q_ext, Q_sca, g
