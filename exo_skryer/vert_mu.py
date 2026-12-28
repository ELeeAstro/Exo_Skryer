"""Mean molecular weight [g mol-1]."""

from __future__ import annotations

from typing import Callable, Dict

import jax.numpy as jnp

from .data_constants import CHEM_SPECIES_DATA


_SPECIES_MASS = {entry["symbol"]: float(entry["molecular_weight"]) for entry in CHEM_SPECIES_DATA}

__all__ = [
    "constant_mu",
    "compute_mu",
    "build_compute_mu",
]


def constant_mu(params: Dict[str, jnp.ndarray], nlay: int) -> jnp.ndarray:
    """Constant mean molecular weight ``mu`` [g mol-1] (nlay,)."""
    if "mu" not in params:
        raise ValueError("vert_mu='constant' requires a 'mu' parameter.")
    mu_const = params["mu"]
    return jnp.full((nlay,), mu_const)


def compute_mu(vmr_lay: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Mean molecular weight [g mol-1] (nlay,) from the VMR profiles."""
    # Electrons are left out
    species_list = sorted(
        species for species in vmr_lay.keys() if species in _SPECIES_MASS and species != "e-"
    )
    if not species_list:
        raise ValueError("No valid species provided to compute mean molecular weight.")

    vmr_arrays = [vmr_lay[sp] for sp in species_list]
    masses = jnp.array([_SPECIES_MASS[sp] for sp in species_list])
    vmr_stack = jnp.stack(vmr_arrays, axis=0)
    mu_profile = jnp.sum(vmr_stack * masses[:, None], axis=0)
    return mu_profile


def build_compute_mu(species_order: tuple[str, ...]) -> Callable[[Dict[str, jnp.ndarray]], jnp.ndarray]:
    """``compute_mu`` for a fixed list of species."""
    # Species with a known mass
    valid_species = tuple(
        species for species in species_order
        if species in _SPECIES_MASS and species != "e-"
    )
    if not valid_species:
        raise ValueError("No valid non-electron species were provided for mean molecular weight.")

    # Masses [g mol-1]
    masses = jnp.asarray([_SPECIES_MASS[species] for species in valid_species])

    def _compute_mu_fixed(vmr_lay: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        vmr_stack = jnp.stack([vmr_lay[species] for species in valid_species], axis=0)
        return jnp.sum(vmr_stack * masses[:, None], axis=0)

    return _compute_mu_fixed
