"""Rayleigh scattering opacity."""

from __future__ import annotations
from typing import Dict

import jax.numpy as jnp
from jax import lax
from . import registry_ray as XR
from .aux_functions import opac_dtype

__all__ = [
    "zero_ray_opacity",
    "compute_ray_opacity"
]


def zero_ray_opacity(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Zero Rayleigh opacity (nlay, nwl), when Rayleigh scattering is off."""
    shape = (state["nlay"], state["nwl"])
    return jnp.zeros(shape)


def compute_ray_opacity(
    state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> jnp.ndarray:
    """Rayleigh scattering mass opacity, summed over species.

    k_ray = sum_i vmr_i sigma_i n / rho

    Parameters
    ----------
    state : dict
        wl [um], nd_lay [cm-3], rho_lay [g cm-3] and vmr_lay (keys as in the Rayleigh species list).
    opac : dict
        Opacity cache with the Rayleigh cross sections.
    params : dict
        Not used.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass opacity [cm2 g-1].
    """
    # Atmosphere
    wavelengths = state["wl"]
    number_density = state["nd_lay"]
    density = state["rho_lay"]
    layer_vmr = state["vmr_lay"]
    layer_count = number_density.shape[0]

    # Tables must be on the model wavelengths
    master_wavelength = opac["ray_master_wavelength"]
    if master_wavelength.shape != wavelengths.shape:
        raise ValueError("Rayleigh wavelength grid must match forward-model grid.")

    sigma_values = opac["ray_sigma_linear_table"]  # (n_species, nwl)
    species_names = XR.ray_runtime_species_order()
    mixing_ratios = jnp.stack(
        [jnp.broadcast_to(layer_vmr[name], (layer_count,)) for name in species_names],
        axis=0,
    )  # (n_species, nlay)
    if opac_dtype(state) == jnp.float32:
        # float32 RT: vmr n / rho in float64 first
        w = (mixing_ratios * (number_density / density)[None, :]).astype(jnp.float32)
        return jnp.einsum("sl,sw->lw", w, sigma_values.astype(jnp.float32), precision=lax.Precision.HIGHEST)
    sigma_weighted = jnp.einsum("sl,sw->lw", mixing_ratios, sigma_values)
    return (number_density[:, None] * sigma_weighted) / density[:, None]
