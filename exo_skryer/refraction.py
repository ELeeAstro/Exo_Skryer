"""Refraction in transmission: rays below a refractive boundary are opaque, without tracing curved rays."""

from __future__ import annotations

from typing import Dict

import jax.numpy as jnp
from jax import lax

from . import registry_ray as XR
from .aux_functions import positive_floor
from .data_constants import AU, kb, amu

__all__ = ["refraction_cutoff_mask", "maybe_refraction_cutoff_mask", "refraction_extra_tau"]


def _blocked_fraction(alpha: jnp.ndarray, theta_star: jnp.ndarray) -> jnp.ndarray:
    """Fraction of the annulus of each ray below the refractive boundary.

    ``alpha`` (nlay, nwl) is the bending angle at the layer midpoints, bottom first. The boundary is where
    log(alpha / theta_star) = 0, linear in the layer index between midpoints, so it moves smoothly through the grid.
    """
    nlay = alpha.shape[0]
    floor = positive_floor(1e-300, alpha.dtype)
    q = jnp.log(jnp.maximum(alpha, floor)) - jnp.log(jnp.maximum(theta_star, floor))
    count = jnp.sum(q > 0.0, axis=0)                      # blocked rays per wavelength
    # Layers around the boundary
    k = jnp.clip(count - 1, 0, nlay - 2)
    q_lo = jnp.take_along_axis(q, k[None, :], axis=0)[0]
    q_hi = jnp.take_along_axis(q, (k + 1)[None, :], axis=0)[0]
    den = q_lo - q_hi
    ok = den > 0.0
    # Position of the boundary, by linear interpolation
    s = jnp.where(ok, k + q_lo / jnp.where(ok, den, 1.0), count - 0.5)
    j = jnp.arange(nlay, dtype=alpha.dtype)[:, None]
    return jnp.clip(s[None, :] - j + 0.5, 0.0, 1.0)


def refraction_extra_tau(blocked: jnp.ndarray) -> jnp.ndarray:
    """Optical depth to add, so that exp(-(tau + extra)) = (1 - blocked) exp(-tau). 1e30 for fully blocked rays."""
    full = blocked >= 1.0
    part = jnp.where(full, 0.0, blocked)
    return jnp.where(full, 1.0e30, -jnp.log1p(-part))


def refraction_cutoff_mask(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    opac: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    """Fraction of each ray blocked by refraction (nlay, nwl).

    Blocked where alpha > theta_star = asin(R_s / a), with the bending angle of an exponential atmosphere
    alpha = (n - 1) sqrt(2 pi b / H). Needs ``log_10_g`` [cm s-2] and ``a_sm`` [AU].
    """
    nwl = state["wl"].shape[0]
    nlay = state["nd_lay"].shape[0]

    if "ray_refractivity_coeff_table" not in opac:
        raise RuntimeError("Refraction requested but Rayleigh refractivity tables are missing from opac cache.")

    # Angular radius of the star seen from the planet
    a_cm = params["a_sm"] * AU
    theta_star = jnp.arcsin(jnp.clip(state["R_s"] / a_cm, 0.0, 1.0))

    # Scale height with gravity at b
    R0 = state["R0"]
    z_lay = state["z_lay"]
    b = R0 + z_lay  # (nlay,)

    g0 = 10.0 ** params["log_10_g"]
    g_z = g0 * (R0 / b) ** 2
    H = (kb * state["T_lay"]) / (state["mu_lay"] * amu * g_z)  # (nlay,)

    # n - 1 from the STP refractivities, scaled with the number density
    refractivity_coeff = opac["ray_refractivity_coeff_table"]  # (nspec, nwl)
    species_names = XR.ray_runtime_species_order()
    vmr_lay = state["vmr_lay"]
    nd_lay = state["nd_lay"]  # (nlay,)
    mixing_ratios = jnp.stack(
        [jnp.broadcast_to(vmr_lay[name], (nlay,)) for name in species_names],
        axis=0,
    )  # (n_species, nlay)
    nm1_coeff = jnp.einsum("sl,sw->lw", mixing_ratios, refractivity_coeff)

    nm1_layer = nd_lay[:, None] * nm1_coeff  # (nlay, nwl)
    nm1_layer = jnp.maximum(nm1_layer, 0.0)

    # Bending angle of an exponential atmosphere
    alpha = nm1_layer * jnp.sqrt(2.0 * jnp.pi * b[:, None] / jnp.maximum(H[:, None], 1.0))

    return _blocked_fraction(alpha, theta_star)


def maybe_refraction_cutoff_mask(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    opac: Dict[str, jnp.ndarray] | None,
) -> jnp.ndarray:
    """``refraction_cutoff_mask``, or zeros when refraction is off."""
    # Number of layers and wavelengths
    if "z_lay" in state:
        nlay = state["z_lay"].shape[0]
    elif "dz" in state:
        nlay = state["dz"].shape[0]
    else:
        nlay = int(state["nlay"])

    if "wl" in state:
        nwl = state["wl"].shape[0]
    else:
        nwl = int(state["nwl"])

    zeros = jnp.zeros((nlay, nwl), dtype=jnp.float64)

    # No cutoff without the refractivity tables or parameters
    if opac is None:
        return zeros
    if "ray_refractivity_coeff_table" not in opac:
        return zeros
    required_state = ("wl", "T_lay", "mu_lay", "nd_lay", "vmr_lay", "z_lay", "R0", "R_s")
    required_params = ("log_10_g", "a_sm")
    if any(name not in state for name in required_state):
        return zeros
    if any(name not in params for name in required_params):
        return zeros

    # Cutoff if switched on
    refraction_mode = jnp.asarray(state.get("refraction_mode", 0))
    return lax.cond(
        refraction_mode == 1,
        lambda _: refraction_cutoff_mask(state, params, opac),
        lambda _: zeros,
        operand=None,
    )
