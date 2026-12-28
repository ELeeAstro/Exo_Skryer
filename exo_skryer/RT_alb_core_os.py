"""Reflected light (albedo) spectra with opacity sampling. Not implemented yet."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import jax.numpy as jnp

from .aux_functions import sum_present

__all__ = ["compute_albedo_spectrum_1d_os"]

_COMPONENTS = ("line", "rayleigh", "cia", "special", "cloud")


def _sum_opacity_components_os(
    state: Dict[str, jnp.ndarray],
    opacity_components: Mapping[str, jnp.ndarray],
) -> jnp.ndarray:
    """Total opacity (nlay, nwl) [cm2 g-1]."""
    total = sum_present(opacity_components, _COMPONENTS) if opacity_components else None
    if total is None:
        return jnp.zeros((state["rho_lay"].shape[0], state["wl"].shape[0]))
    return total


def compute_albedo_spectrum_1d_os(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    opacity_components: Mapping[str, jnp.ndarray],
    opac: Mapping[str, jnp.ndarray] | None = None,
    albedo_solver=None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Not implemented yet."""
    raise NotImplementedError(
        "compute_albedo_spectrum_1d_os is a stub. Implement a shortwave solver in RT_alb_solvers "
        "and define the albedo convention."
    )
