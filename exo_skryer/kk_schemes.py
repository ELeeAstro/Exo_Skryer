"""Kramers-Kronig relation: real refractive index n from the imaginary part k."""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp

from .registry_cloud import KKGridCache, get_or_create_kk_cache

__all__ = [
    "kk_n_from_k_wavenumber_cached",
    "kk_n_from_k_wavenumber_fast",
    "kk_n_from_k_wavenumber",
    "kk_n_from_k_wavelength_um",
]


def kk_n_from_k_wavenumber_cached(
    nu: jnp.ndarray,
    k_nu: jnp.ndarray,
    nu_ref: jnp.ndarray,
    n_ref: jnp.ndarray,
    cache: KKGridCache,
) -> jnp.ndarray:
    """n(nu) from k(nu) with the singly subtracted Kramers-Kronig relation.

    Parameters
    ----------
    nu : `~jax.numpy.ndarray`, shape (N,)
        Wavenumber [cm-1], increasing.
    k_nu : `~jax.numpy.ndarray`, shape (N,)
        Imaginary refractive index.
    nu_ref : `~jax.numpy.ndarray`
        Reference wavenumber [cm-1].
    n_ref : `~jax.numpy.ndarray`
        Real refractive index at nu_ref.
    cache : `~exo_skryer.registry_cloud.KKGridCache`
        Trapezoid weights of the nu grid.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (N,)
        Real refractive index.
    """
    k_nu = jnp.maximum(k_nu, 0.0)

    trap_weights = cache.trap_weights

    # Not cached, the (N, N) array is large
    nu_i = nu[:, None]  # (N,1)
    nu_j = nu[None, :]  # (1,N)
    alpha = nu_j**2 - nu_i**2  # (N,N)
    alpha_inv = jnp.where(alpha != 0.0, 1.0 / alpha, 0.0)

    # k at the reference wavenumber
    k_ref = jnp.interp(nu_ref, nu, k_nu)

    v = nu * k_nu  # (N,)

    # (v[j] - v[i]) / (nu[j]^2 - nu[i]^2)
    v_diff = v[None, :] - v[:, None]  # (N,N)
    y1 = v_diff * alpha_inv

    # (v[j] - v_ref) / (nu[j]^2 - nu_ref^2)
    beta = nu**2 - nu_ref**2
    beta_inv = jnp.where(beta != 0.0, 1.0 / beta, 0.0)
    v_ref = nu_ref * k_ref
    y2 = (v[None, :] - v_ref) * beta_inv[None, :]

    y = y1 - y2  # (N,N)

    # Trapezoid integration
    integ = jnp.sum(y * trap_weights[None, :], axis=1)  # (N,)

    n_nu = n_ref + (2.0 / jnp.pi) * integ
    return n_nu


def kk_n_from_k_wavenumber_fast(
    nu: jnp.ndarray,
    k_nu: jnp.ndarray,
    nu_ref: jnp.ndarray,
    n_ref: jnp.ndarray,
    cache: Optional[KKGridCache] = None,
) -> jnp.ndarray:
    """As kk_n_from_k_wavenumber_cached, the grid weights are looked up if cache is None."""
    nu = jnp.asarray(nu)
    k_nu = jnp.maximum(jnp.asarray(k_nu), 0.0)
    nu_ref = jnp.asarray(nu_ref)
    n_ref = jnp.asarray(n_ref)

    # Weights of this wavenumber grid
    if cache is None:
        cache = get_or_create_kk_cache(nu)

    return kk_n_from_k_wavenumber_cached(nu, k_nu, nu_ref, n_ref, cache)


def kk_n_from_k_wavenumber(
    nu: jnp.ndarray,
    k_nu: jnp.ndarray,
    nu_ref: jnp.ndarray,
    n_ref: jnp.ndarray,
) -> jnp.ndarray:
    """As kk_n_from_k_wavenumber_cached, with the grid weights looked up."""
    return kk_n_from_k_wavenumber_fast(nu, k_nu, nu_ref, n_ref, cache=None)


def kk_n_from_k_wavelength_um(
    wl_um: jnp.ndarray,
    k_wl: jnp.ndarray,
    wl_ref_um: jnp.ndarray,
    n_ref: jnp.ndarray,
    cache: Optional[KKGridCache] = None,
) -> jnp.ndarray:
    """n(wl) from k(wl), on a wavelength grid.

    Parameters
    ----------
    wl_um : `~jax.numpy.ndarray`, shape (N,)
        Wavelength [um].
    k_wl : `~jax.numpy.ndarray`, shape (N,)
        Imaginary refractive index.
    wl_ref_um : `~jax.numpy.ndarray`
        Reference wavelength [um].
    n_ref : `~jax.numpy.ndarray`
        Real refractive index at wl_ref_um.
    cache : `~exo_skryer.registry_cloud.KKGridCache`, optional
        Trapezoid weights of the wavenumber grid.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (N,)
        Real refractive index.
    """
    wl_um = jnp.asarray(wl_um)
    k_wl = jnp.maximum(jnp.asarray(k_wl), 0.0)

    wl_um = jnp.maximum(wl_um, 1e-12)

    # Wavenumber [cm-1]
    nu = 1e4 / wl_um
    nu_ref = 1e4 / jnp.maximum(jnp.asarray(wl_ref_um), 1e-12)

    # Wavenumber must increase
    rev = nu[0] > nu[-1]
    nu_inc = jnp.where(rev, nu[::-1], nu)
    k_inc  = jnp.where(rev, k_wl[::-1], k_wl)

    n_inc = kk_n_from_k_wavenumber_fast(nu_inc, k_inc, nu_ref=nu_ref, n_ref=n_ref, cache=cache)

    # Back to the input order
    n_wl = jnp.where(rev, n_inc[::-1], n_inc)
    return n_wl