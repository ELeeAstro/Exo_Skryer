"""Hydrostatic altitudes, ``(p_lev, T_lay, mu_lay, params) -> (z_lev, z_lay, dz)`` in cm, bottom first."""

from __future__ import annotations

from typing import Dict, Tuple

import jax.numpy as jnp

from .data_constants import amu, kb, R_jup, bar

__all__ = [
    "hypsometric",
    "g_at_z",
    "hypsometric_variable_g",
    "hypsometric_variable_g_pref"
]


def hypsometric(
    p_lev: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Hypsometric equation with constant gravity ``log_10_g`` [cm s-2], z = 0 at the bottom level."""
    # Scale height and layer thickness
    g_ref = 10.0**params["log_10_g"]
    H = (kb * T_lay) / (mu_lay * amu * g_ref)
    dlnp = jnp.log(p_lev[:-1] / p_lev[1:])
    dz = H * dlnp
    z0 = jnp.zeros_like(p_lev[:1])

    # Add up from the bottom
    z_lev = jnp.concatenate([z0, jnp.cumsum(dz)])
    z_lay = (z_lev[:-1] + z_lev[1:]) / 2.0

    return z_lev, z_lay, dz


def g_at_z(R0: jnp.ndarray, z: jnp.ndarray, g_ref: jnp.ndarray) -> jnp.ndarray:
    """Gravity [cm s-2] at altitude z [cm] above R0 [cm]."""
    return g_ref * (R0 / (R0 + z)) ** 2


def hypsometric_variable_g(
    p_lev: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Hypsometric equation with g = g_ref (R0 / r)^2, z = 0 at the bottom level.

    Exact for constant T and mu in each layer. ``log_10_g`` [cm s-2] is the gravity at R0 = ``R_p`` [R_jup].
    """
    g_ref = 10.0**params["log_10_g"]
    R0 = params["R_p"] * R_jup

    dlnp = jnp.log(p_lev[:-1] / p_lev[1:])

    # The step in 1/r of each layer is exact: 1/r_j = 1/R0 - sum_{i<j} dlnp_i / A_i,
    # A_i = mu_i amu g_ref R0^2 / (kb T_i)
    inv_A = (kb * T_lay) / (mu_lay * amu * g_ref * R0 * R0)              # (nlay,)
    seg = dlnp * inv_A  # step in 1/r of each layer
    C = jnp.concatenate([jnp.zeros((1,), dtype=seg.dtype), jnp.cumsum(seg)])   # (nlev,)
    inv_r = 1.0 / R0 - C
    # Unbound atmospheres would give 1/r <= 0
    inv_r = jnp.maximum(inv_r, jnp.finfo(p_lev.dtype).tiny)
    # z = R0 C / inv_r and dz_i = seg_i / (inv_r_i inv_r_{i+1}), without small differences of radii
    z_lev = R0 * C / inv_r
    dz = seg / (inv_r[:-1] * inv_r[1:])
    z_lay = 0.5 * (z_lev[:-1] + z_lev[1:])
    return z_lev, z_lay, dz

def hypsometric_variable_g_pref(
    p_lev: jnp.ndarray,
    T_lay: jnp.ndarray,
    mu_lay: jnp.ndarray,
    params,
):
    """As ``hypsometric_variable_g``, with z = 0 at ``log_10_p_ref`` [bar].

    z is negative below p_ref. ``p_ref`` is kept inside the pressure grid.
    """
    # Gravity and radius at p_ref
    g_ref = 10.0**params["log_10_g"]
    R0 = params["R_p"] * R_jup
    p_ref = 10.0**params["log_10_p_ref"] * bar

    # Keep p_ref inside the grid
    nlev = p_lev.shape[0]
    dlnp = jnp.log(p_lev[:-1] / p_lev[1:])

    p_ref = jnp.clip(p_ref, p_lev[-1], p_lev[0])

    # Layer k holds p_ref
    k = jnp.searchsorted(-p_lev, -p_ref, side="right", method="compare_all") - 1
    k = jnp.clip(k, 0, nlev - 2)

    # As hypsometric_variable_g, with C_ref the sum up to p_ref
    inv_A = (kb * T_lay) / (mu_lay * amu * g_ref * R0 * R0)              # (nlay,)
    seg = dlnp * inv_A  # step in 1/r of each layer
    C = jnp.concatenate([jnp.zeros((1,), dtype=seg.dtype), jnp.cumsum(seg)])  # (nlev,)
    C_ref = C[k] + jnp.log(p_lev[k] / p_ref) * inv_A[k]
    inv_r = 1.0 / R0 - (C - C_ref)
    # Unbound atmospheres would give 1/r <= 0
    inv_r = jnp.maximum(inv_r, jnp.finfo(p_lev.dtype).tiny)
    # z = R0 (C - C_ref) / inv_r and dz_i = seg_i / (inv_r_i inv_r_{i+1}), without small differences of radii
    z_lev = R0 * (C - C_ref) / inv_r
    dz = seg / (inv_r[:-1] * inv_r[1:])
    z_lay = 0.5 * (z_lev[:-1] + z_lev[1:])
    return z_lev, z_lay, dz
