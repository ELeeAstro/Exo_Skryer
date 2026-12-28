"""Opacity sampling line opacity of all absorbers."""

from typing import Dict

import jax.numpy as jnp
from jax import lax

from . import build_opacities as XS
from .aux_functions import interp_table_axis, opac_dtype, t_interp_scheme
from .data_constants import amu, bar

# exp(_LN10 * x) is faster than 10.0 ** x on large arrays
_LN10 = 2.302585092994046

__all__ = [
    "zero_line_opacity",
    "compute_line_opacity"
]

def zero_line_opacity(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Zero line opacity (nlay, nwl), when line opacities are off."""
    shape = (state["nlay"], state["nwl"])
    return jnp.zeros(shape)


def compute_line_opacity(
    state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> jnp.ndarray:
    """Line mass opacity, summed over species.

    k_line = sum_i vmr_i sigma_i(T, p) / (mu amu)

    Parameters
    ----------
    state : dict
        p_lay [dyne cm-2], T_lay [K], mu_lay [g mol-1] and vmr_lay (keys as in the opacity tables).
    opac : dict
        Opacity cache with the log10 cross section tables.
    params : dict
        Not used.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass opacity [cm2 g-1].
    """
    layer_pressures = state["p_lay"]
    layer_temperatures = state["T_lay"]
    layer_mu = state["mu_lay"]
    layer_vmr = state["vmr_lay"]

    # Mixing ratios (n_species, nlay), names must match the tables
    species_names = XS.line_runtime_species_order()
    layer_count = layer_pressures.shape[0]
    sigma_cube = opac["line_sigma_cube"]
    log_p_grid = opac["line_log10_pressure_grid"]
    log_temperature_grids = opac["line_log10_temperature_grids"]
    t_interp = t_interp_scheme(state)

    # VMR of each species, (n_species, nlay)
    mixing_ratios = jnp.stack(
        [jnp.broadcast_to(layer_vmr[name], (layer_count,)) for name in species_names],
        axis=0,
    )

    # log10 of the layer pressures and temperatures
    layer_pressures_bar = layer_pressures / bar
    log_p_layers = jnp.log10(layer_pressures_bar)
    log_t_layers = jnp.log10(layer_temperatures)

    # Pressure interval and weight
    p_idx = jnp.searchsorted(log_p_grid, log_p_layers, method="compare_all") - 1
    p_idx = jnp.clip(p_idx, 0, log_p_grid.shape[0] - 2)
    p_weight = (log_p_layers - log_p_grid[p_idx]) / (log_p_grid[p_idx + 1] - log_p_grid[p_idx])
    p_weight = jnp.clip(p_weight, 0.0, 1.0)
    # Table precision (float32) up to the cross section, float64 for the species sum
    p_weight = p_weight.astype(sigma_cube.dtype)

    n_species = sigma_cube.shape[0]
    n_wl = sigma_cube.shape[-1]

    def _sigma(i: int) -> jnp.ndarray:
        """Cross section (nlay, nwl) [cm2] of species i, in the table precision."""
        sigma_3d = sigma_cube[i]  # (nT, nP, nwl), log10 [cm2]
        log_temp_grid = log_temperature_grids[i]  # (nT,)

        # Linear in log p, then along log T, limited to the T range of the species
        def _at_t(t_idx):
            return ((1.0 - p_weight)[:, None] * sigma_3d[t_idx, p_idx, :]
                    + p_weight[:, None] * sigma_3d[t_idx, p_idx + 1, :])  # (nlay, nwl)

        s_interp = interp_table_axis(log_t_layers, log_temp_grid, _at_t, t_interp)  # log10 sigma
        return jnp.exp(_LN10 * s_interp)

    # Loop unrolled at trace time, the barrier keeps the species sequential to save memory
    if opac_dtype(state) == jnp.float32:
        # float32 RT: vmr / (mu amu) in float64 first, avoids subnormal sigma * vmr
        coef = (mixing_ratios / (layer_mu[None, :] * amu)).astype(jnp.float32)    # (nspec, nlay)
        kappa = jnp.zeros((layer_count, n_wl), dtype=jnp.float32)
        for i in range(n_species):
            kappa = lax.optimization_barrier(kappa + _sigma(i).astype(jnp.float32) * coef[i, :, None])
        return kappa

    # Sum over the species, then per gram of atmosphere
    weighted_sigma = jnp.zeros((layer_count, n_wl), dtype=jnp.float64)
    for i in range(n_species):
        weighted_sigma = lax.optimization_barrier(
            weighted_sigma + _sigma(i).astype(jnp.float64) * mixing_ratios[i, :, None])

    return weighted_sigma / (layer_mu[:, None] * amu)
