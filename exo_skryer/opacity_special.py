"""H- bound-free and free-free opacity."""

from __future__ import annotations

from typing import Dict

import jax.numpy as jnp

from .aux_functions import interp_table_axis, t_interp_scheme

# exp(_LN10 * x) is faster than 10.0 ** x on large arrays
_LN10 = 2.302585092994046

__all__ = [
    "zero_special_opacity",
    "compute_hminus_bf_opacity",
    "compute_hminus_ff_opacity",
    "compute_special_opacity"
]


def zero_special_opacity(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Zero special opacity (nlay, nwl)."""
    del params
    shape = (state["nlay"], state["nwl"])
    return jnp.zeros(shape)


def _interpolate_logsigma_1d(
    sigma_log: jnp.ndarray,
    log_temperature_grid: jnp.ndarray,
    temperature_grid: jnp.ndarray,
    layer_temperatures: jnp.ndarray,
    t_interp: str = "linear",
) -> jnp.ndarray:
    """log10 cross section (nlay, nwl) at the layer temperatures, zero opacity below the table."""
    # Interpolate in temperature
    s_interp = interp_table_axis(
        jnp.log10(layer_temperatures), log_temperature_grid, lambda t_idx: sigma_log[t_idx, :], t_interp
    )

    # No opacity below the table
    min_temp = temperature_grid[0]
    below_min = layer_temperatures < min_temp
    tiny = jnp.array(-199.0, dtype=s_interp.dtype)
    return jnp.where(below_min[:, None], tiny, s_interp)


def compute_hminus_bf_opacity(
    state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> jnp.ndarray:
    """H- bound-free mass opacity, vmr(H-) sigma_bf n / rho. Zero without "H-" in vmr_lay.

    Parameters
    ----------
    state : dict
        wl [um], T_lay [K], nd_lay [cm-3], rho_lay [g cm-3] and vmr_lay.
    opac : dict
        Opacity cache with the log10 H- bound-free table [cm2].
    params : dict
        Not used.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass opacity [cm2 g-1].
    """
    # Skip if the tables are not loaded
    required = (
        "hminus_master_wavelength",
        "hminus_temperature_grid",
        "hminus_log10_temperature_grid",
        "hminus_bf_log10_sigma",
    )
    if any(k not in opac for k in required):
        return zero_special_opacity(state, params)

    # Tables must be on the model wavelengths
    wavelengths = state["wl"]
    master_wavelength = opac["hminus_master_wavelength"]
    if master_wavelength.shape != wavelengths.shape:
        raise ValueError("H- special wavelength grid must match the forward-model master grid.")

    # Atmosphere
    layer_temperatures = state["T_lay"]
    number_density = state["nd_lay"]
    density = state["rho_lay"]
    layer_vmr = state["vmr_lay"]
    layer_count = state["nlay"]

    if "H-" not in layer_vmr:
        return zero_special_opacity(state, params)

    # Cross section at the layer temperatures
    sigma_log = opac["hminus_bf_log10_sigma"]
    log_temperature_grid = opac["hminus_log10_temperature_grid"]
    temperature_grid = opac["hminus_temperature_grid"]
    sigma_values = 10.0 ** _interpolate_logsigma_1d(
        sigma_log, log_temperature_grid, temperature_grid, layer_temperatures,
        t_interp_scheme(state),
    ).astype(jnp.float64)

    # Opacity per gram of atmosphere
    vmr_hm = jnp.broadcast_to(layer_vmr["H-"], (layer_count,))
    normalization = vmr_hm * (number_density / density)
    return normalization[:, None] * sigma_values


def compute_hminus_ff_opacity(
    state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> jnp.ndarray:
    """H- free-free mass opacity, vmr(e-) vmr(H) sigma_ff n^2 / rho.

    Parameters
    ----------
    state : dict
        wl [um], T_lay [K], nd_lay [cm-3], rho_lay [g cm-3] and vmr_lay (with "H", and "e-" if available).
    opac : dict
        Opacity cache with the log10 H- free-free table [cm5].
    params : dict
        log_10_ne_over_ntot, if "e-" is not in vmr_lay.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass opacity [cm2 g-1].
    """
    # Skip if the tables are not loaded
    required = (
        "hminus_master_wavelength",
        "hminus_temperature_grid",
        "hminus_log10_temperature_grid",
        "hminus_ff_log10_sigma",
    )
    if any(k not in opac for k in required):
        return zero_special_opacity(state, params)

    # Tables must be on the model wavelengths
    wavelengths = state["wl"]
    master_wavelength = opac["hminus_master_wavelength"]
    if master_wavelength.shape != wavelengths.shape:
        raise ValueError("H- special wavelength grid must match the forward-model master grid.")

    # Atmosphere
    layer_temperatures = state["T_lay"]
    number_density = state["nd_lay"]
    density = state["rho_lay"]
    layer_vmr = state["vmr_lay"]
    layer_count = state["nlay"]

    if "H" not in layer_vmr:
        raise ValueError(
            "H- free-free requires atomic hydrogen VMR key 'H' in state['vmr_lay']. "
            "For constant_vmr/constant_vmr_clr you can provide parameter "
            "'log_10_H_over_H2' to derive H from the filler."
        )

    # Cross section at the layer temperatures
    sigma_log = opac["hminus_ff_log10_sigma"]
    log_temperature_grid = opac["hminus_log10_temperature_grid"]
    temperature_grid = opac["hminus_temperature_grid"]
    log_sigma = _interpolate_logsigma_1d(
        sigma_log, log_temperature_grid, temperature_grid, layer_temperatures,
        t_interp_scheme(state),
    )

    # Electrons from the chemistry or the parameter
    if "e-" in layer_vmr:
        vmr_e = jnp.broadcast_to(layer_vmr["e-"], (layer_count,))
        vmr_e = jnp.clip(vmr_e, 0.0, 1.0)
    else:
        if "log_10_ne_over_ntot" not in params:
            raise ValueError(
                "H- free-free requires either electron VMR key 'e-' in state['vmr_lay'] "
                "or parameter 'log_10_ne_over_ntot' (log10 of ne/n_tot)."
            )
        vmr_e = jnp.broadcast_to(10.0 ** params["log_10_ne_over_ntot"], (layer_count,))
        vmr_e = jnp.clip(vmr_e, 0.0, 1.0)
    vmr_h = jnp.broadcast_to(layer_vmr["H"], (layer_count,))
    # Exponent in log10, sigma and n^2 are outside the float32 range
    log_nd2_over_rho = 2.0 * jnp.log10(number_density) - jnp.log10(density)   # (nlay,)
    x = log_sigma.astype(log_nd2_over_rho.dtype) + log_nd2_over_rho[:, None]
    return (vmr_e * vmr_h)[:, None] * jnp.exp(_LN10 * x)


def compute_special_opacity(
    state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> jnp.ndarray:
    """Sum of the H- bound-free and free-free mass opacity (nlay, nwl) [cm2 g-1]."""
    kappa = compute_hminus_bf_opacity(state, opac, params)
    kappa = kappa + compute_hminus_ff_opacity(state, opac, params)
    return kappa
