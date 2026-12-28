"""Collision-induced absorption (CIA) opacity."""

from typing import Dict

import jax.numpy as jnp
from jax import lax

from . import build_opacities as XS
from .aux_functions import interp_table_axis, opac_dtype, t_interp_scheme

# exp(_LN10 * x) is faster than 10.0 ** x on large arrays
_LN10 = 2.302585092994046

__all__ = [
    "compute_cia_opacity",
    "zero_cia_opacity"
]


def zero_cia_opacity(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Zero CIA opacity (nlay, nwl), when CIA is off."""
    shape = (state["nlay"], state["nwl"])
    return jnp.zeros(shape)
def compute_cia_opacity(state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """CIA mass opacity, summed over pairs.

    k_cia = sum_ij vmr_i vmr_j sigma_ij(T) n^2 / rho

    Parameters
    ----------
    state : dict
        wl [um], T_lay [K], nd_lay [cm-3], rho_lay [g cm-3] and vmr_lay.
    opac : dict
        Opacity cache with the log10 CIA tables [cm5].
    params : dict
        Not used.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass opacity [cm2 g-1].
    """
    layer_count = state["nlay"]
    wavelengths = state["wl"]
    layer_temperatures = state["T_lay"]
    number_density = state["nd_lay"]   # (nlay,)
    density = state["rho_lay"]         # (nlay,)
    layer_vmr = state["vmr_lay"]

    # Tables must be on the model wavelengths
    master_wavelength = opac["cia_master_wavelength"]
    if master_wavelength.shape != wavelengths.shape:
        raise ValueError("CIA wavelength grid must match the forward-model master grid.")

    # No pairs
    species_order = XS.cia_runtime_species_order()
    if not species_order:
        return zero_cia_opacity(state, params)

    # Tables and the layer temperatures
    sigma_cube = opac["cia_retained_sigma_cube"]  # (npairs, nT, nwl) in log10
    log_temperature_grids = opac["cia_retained_log10_temperature_grids"]
    temperature_grids = opac["cia_retained_temperature_grids"]
    pair_i = opac["cia_pair_species_i"]
    pair_j = opac["cia_pair_species_j"]
    log_t_layers = jnp.log10(layer_temperatures)
    t_interp = t_interp_scheme(state)

    # n^2 / rho in log10, n^2 is outside the float32 range
    log_nd2_over_rho = 2.0 * jnp.log10(number_density) - jnp.log10(density)   # (nlay,)
    low = opac_dtype(state) == jnp.float32  # float32 RT (physics.rt_precision)
    # VMR of each species, (n_species, nlay)
    out = jnp.zeros((layer_count, wavelengths.shape[0]), dtype=jnp.float32 if low else jnp.float64)

    vmr_stack = jnp.stack(
        [jnp.broadcast_to(layer_vmr[species], (layer_count,)) for species in species_order],
        axis=0,
    )

    def _accumulate_one(i: jnp.ndarray, acc: jnp.ndarray) -> jnp.ndarray:
        """Add one pair."""
        # Interpolate in temperature
        sigma_log_table = sigma_cube[i]               # (nT, nwl)
        log_temp_grid = log_temperature_grids[i]      # (nT,)
        temp_grid = temperature_grids[i]              # (nT,)

        # Limited to the T range of the pair, zero below it
        s_interp = interp_table_axis(
            log_t_layers, log_temp_grid, lambda t_idx: sigma_log_table[t_idx, :], t_interp
        )

        # No opacity below the table
        min_temp = temp_grid[0]
        below_min = layer_temperatures < min_temp
        tiny = jnp.array(-199.0, dtype=s_interp.dtype)
        s_interp = jnp.where(below_min[:, None], tiny, s_interp)

        # Exponent in log10, the VMRs multiply linearly so that a zero VMR gives zero opacity
        pair_weight = vmr_stack[pair_i[i]] * vmr_stack[pair_j[i]]  # (nlay,)
        if low:
            x = (s_interp.astype(log_nd2_over_rho.dtype) + log_nd2_over_rho[:, None]).astype(jnp.float32)
            return acc + pair_weight.astype(jnp.float32)[:, None] * jnp.exp(_LN10 * x)
        x = s_interp.astype(log_nd2_over_rho.dtype) + log_nd2_over_rho[:, None]
        return acc + pair_weight[:, None] * jnp.exp(_LN10 * x)

    # Loop unrolled at trace time, the barrier keeps the pairs sequential to save memory
    for i in range(sigma_cube.shape[0]):
        out = lax.optimization_barrier(_accumulate_one(i, out))

    return out
