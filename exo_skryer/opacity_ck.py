"""Correlated-k line opacity, with species mixing."""

from typing import Dict

import jax
import jax.numpy as jnp
from jax import lax

from . import build_opacities as XS
from .data_constants import amu, bar
from .ck_mix_RORR import mix_k_tables_rorr
from .ck_mix_PRAS import mix_k_tables_pras
from .aux_functions import interp_table_axis, opac_dtype, t_interp_scheme

# exp(_LN10 * x) is faster than 10.0 ** x on large arrays
_LN10 = 2.302585092994046

__all__ = [
    "zero_ck_opacity",
    "compute_ck_opacity",
    "compute_ck_opacity_perspecies"
]


def _interp_species_log(sigma_4d, log_temp_grid, p_idx, p_weight, log_t, t_interp="linear"):
    """log10 k-table (nT, nP, nwl, ng) of one species at one layer, linear in log p, then t_interp in log T."""
    # Interpolate in the table precision (float32)
    p_weight = jnp.asarray(p_weight).astype(sigma_4d.dtype)

    def _at_t(t_idx):
        return (1.0 - p_weight) * sigma_4d[t_idx, p_idx, :, :] + p_weight * sigma_4d[t_idx, p_idx + 1, :, :]

    return interp_table_axis(log_t, log_temp_grid, _at_t, t_interp)


def _interpolate_sigma_log(layer_pressures_bar: jnp.ndarray, layer_temperatures: jnp.ndarray,
                           t_interp: str = "linear") -> jnp.ndarray:
    """log10 cross sections [cm2] (n_species, nlay, nwl, ng) of all species, from the loaded tables.

    Parameters
    ----------
    layer_pressures_bar : `~jax.numpy.ndarray`, shape (nlay,)
        Layer pressure [bar].
    layer_temperatures : `~jax.numpy.ndarray`, shape (nlay,)
        Layer temperature [K].
    t_interp : str
        "linear" or "pchip".
    """
    # Tables
    sigma_cube = XS.ck_sigma_cube()
    log_p_grid = XS.ck_log10_pressure_grid()
    log_temperature_grids = XS.ck_log10_temperature_grids()

    # log10 of the layer pressures and temperatures
    log_p_layers = jnp.log10(layer_pressures_bar)
    log_t_layers = jnp.log10(layer_temperatures)

    def _interp_one_layer(log_p: jnp.ndarray, log_t: jnp.ndarray) -> jnp.ndarray:
        """All species in one layer."""
        # Pressure index and weight, same for all species
        p_idx = jnp.searchsorted(log_p_grid, log_p, method="compare_all") - 1
        p_idx = jnp.clip(p_idx, 0, log_p_grid.shape[0] - 2)
        p_weight = (log_p - log_p_grid[p_idx]) / (log_p_grid[p_idx + 1] - log_p_grid[p_idx])
        p_weight = jnp.clip(p_weight, 0.0, 1.0)

        def _interp_one_species(sigma_4d: jnp.ndarray, log_temp_grid: jnp.ndarray) -> jnp.ndarray:
            return _interp_species_log(sigma_4d, log_temp_grid, p_idx, p_weight, log_t, t_interp)

        sigma_log_layer = jax.vmap(_interp_one_species)(sigma_cube, log_temperature_grids)  # (nspec, nwl, ng)
        return sigma_log_layer

    return jax.vmap(_interp_one_layer)(log_p_layers, log_t_layers)

def _get_ck_quadrature(opac: Dict[str, jnp.ndarray]) -> tuple[jnp.ndarray, jnp.ndarray]:
    """g-points and quadrature weights (ng,)."""
    return opac["g_points"], opac["g_weights"]


def zero_ck_opacity(
    state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> jnp.ndarray:
    """Zero correlated-k opacity (nlay, nwl, ng), when line opacities are off."""
    layer_pressures = state["p_lay"]
    wavelengths = state["wl"]
    layer_count = layer_pressures.shape[0]
    wavelength_count = wavelengths.shape[0]

    g_weights = opac["g_weights"]
    n_g = g_weights.shape[-1]

    return jnp.zeros((layer_count, wavelength_count, n_g))


def compute_ck_opacity(
    state: Dict[str, jnp.ndarray], opac: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> jnp.ndarray:
    """Correlated-k mass opacity, with the species mixed by RORR or PRAS.

    Parameters
    ----------
    state : dict
        p_lay [dyne cm-2], T_lay [K], mu_lay [g mol-1], vmr_lay (keys as in the k-tables) and
        ck_mix ("RORR" or 1, "PRAS" or 2).
    opac : dict
        Opacity cache with the log10 k-tables, g-points and weights.
    params : dict
        Not used.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl, ng)
        Mass opacity [cm2 g-1].
    """
    layer_pressures = state["p_lay"]
    layer_temperatures = state["T_lay"]
    layer_mu = state["mu_lay"]
    layer_count = layer_pressures.shape[0]

    # Mixing ratios (n_species, nlay), names must match the tables
    species_names = XS.ck_runtime_species_order()
    layer_vmr = state["vmr_lay"]

    mixing_ratios = jnp.stack(
        [jnp.broadcast_to(layer_vmr[name], (layer_count,)) for name in species_names],
        axis=0,
    )

    g_points, g_weights = _get_ck_quadrature(opac)

    # Mixing rule, RORR by default
    ck_mix_raw = state.get("ck_mix", 1)
    if isinstance(ck_mix_raw, str):
        ck_mix_code = 2 if ck_mix_raw.upper() == "PRAS" else 1
    else:
        ck_mix_code = ck_mix_raw

    # Interpolate and mix layer by layer, to save memory
    sigma_cube = opac["ck_sigma_cube"]
    log_p_grid = opac["ck_log10_pressure_grid"]
    log_temperature_grids = opac["ck_log10_temperature_grids"]
    t_interp = t_interp_scheme(state)

    # log10 of the layer pressures and temperatures
    log_p_layers = jnp.log10(layer_pressures / bar)
    log_t_layers = jnp.log10(layer_temperatures)

    n_species = sigma_cube.shape[0]
    n_wl = sigma_cube.shape[-2]
    n_g = sigma_cube.shape[-1]

    def _interp_sigma_log_layer(log_p: jnp.ndarray, log_t: jnp.ndarray) -> jnp.ndarray:
        """Cross sections of all species in one layer."""
        # Pressure interval and weight
        p_idx = jnp.searchsorted(log_p_grid, log_p, method="compare_all") - 1
        p_idx = jnp.clip(p_idx, 0, log_p_grid.shape[0] - 2)
        p_weight = (log_p - log_p_grid[p_idx]) / (log_p_grid[p_idx + 1] - log_p_grid[p_idx])
        p_weight = jnp.clip(p_weight, 0.0, 1.0)

        def _interp_one_species(sigma_4d: jnp.ndarray, log_temp_grid: jnp.ndarray) -> jnp.ndarray:
            return _interp_species_log(sigma_4d, log_temp_grid, p_idx, p_weight, log_t, t_interp)

        return jax.vmap(_interp_one_species)(sigma_cube, log_temperature_grids)

    def _mix_one_layer(layer_idx: jnp.ndarray, out: jnp.ndarray) -> jnp.ndarray:
        """Mix the species of one layer."""
        log_p = log_p_layers[layer_idx]
        log_t = log_t_layers[layer_idx]
        sigma_log_layer = _interp_sigma_log_layer(log_p, log_t)  # (nspec, nwl, ng)
        vmr_layer = mixing_ratios[:, layer_idx]                  # (nspec,)

        # PRAS or RORR mixing
        if ck_mix_code == 2:
            mixed = mix_k_tables_pras(
                sigma_log_layer[:, None, :, :],
                vmr_layer[:, None],
                g_points,
                g_weights,
                layer_offset=layer_idx,
            )[0]
        else:
            mixed = mix_k_tables_rorr(
                # exp in the table precision, mixing in float64
                jnp.exp(_LN10 * sigma_log_layer[:, None, :, :]).astype(jnp.float64),
                vmr_layer[:, None],
                g_points,
                g_weights,
            )[0]

        out = out.at[layer_idx].set(mixed)
        return out

    # Loop over the layers to save memory
    mixed_sigma = lax.fori_loop(
        0,
        layer_count,
        _mix_one_layer,
        jnp.zeros((layer_count, n_wl, n_g), dtype=jnp.float64),
    )

    # Mass opacity [cm2 g-1]
    total_opacity = mixed_sigma / (layer_mu[:, None, None] * amu)

    return total_opacity


def compute_ck_opacity_perspecies(
    state: Dict[str, jnp.ndarray],
    opac: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray]
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Correlated-k mass opacity of each species, not mixed (ck_mix: TRANS, mixed in the RT).

    Parameters
    ----------
    state : dict
        p_lay [dyne cm-2], T_lay [K], mu_lay [g mol-1] and vmr_lay (keys as in the k-tables).
    opac : dict
        Opacity cache with the log10 k-tables.
    params : dict
        Not used.

    Returns
    -------
    sigma_perspecies : `~jax.numpy.ndarray`, shape (n_species, nlay, nwl, ng)
        Mass opacity [cm2 g-1] of each species, without the VMR.
    vmr_perspecies : `~jax.numpy.ndarray`, shape (n_species, nlay)
        Volume mixing ratios.
    """
    # Atmosphere
    layer_pressures = state["p_lay"]
    layer_temperatures = state["T_lay"]
    layer_mu = state["mu_lay"]
    layer_count = layer_pressures.shape[0]

    species_names = XS.ck_runtime_species_order()
    layer_vmr = state["vmr_lay"]

    # Mixing ratios, names must match the tables
    mixing_ratios = jnp.stack(
        [jnp.broadcast_to(layer_vmr[name], (layer_count,)) for name in species_names],
        axis=0,
    )  # (n_species, nlay)

    # Tables
    sigma_cube = opac["ck_sigma_cube"]
    log_p_grid = opac["ck_log10_pressure_grid"]
    log_temperature_grids = opac["ck_log10_temperature_grids"]
    t_interp = t_interp_scheme(state)

    # log10 of the layer pressures and temperatures
    log_p_layers = jnp.log10(layer_pressures / bar)
    log_t_layers = jnp.log10(layer_temperatures)

    def _interp_sigma_log_layer(log_p: jnp.ndarray, log_t: jnp.ndarray) -> jnp.ndarray:
        """log10 cross sections of all species at one layer."""
        # Pressure interval and weight
        p_idx = jnp.searchsorted(log_p_grid, log_p, method="compare_all") - 1
        p_idx = jnp.clip(p_idx, 0, log_p_grid.shape[0] - 2)
        p_weight = (log_p - log_p_grid[p_idx]) / (log_p_grid[p_idx + 1] - log_p_grid[p_idx])
        p_weight = jnp.clip(p_weight, 0.0, 1.0)

        def _interp_one_species(sigma_4d: jnp.ndarray, log_temp_grid: jnp.ndarray) -> jnp.ndarray:
            return _interp_species_log(sigma_4d, log_temp_grid, p_idx, p_weight, log_t, t_interp)

        return jax.vmap(_interp_one_species)(sigma_cube, log_temperature_grids)

    # (nlay, n_species, nwl, ng) to (n_species, nlay, nwl, ng)
    sigma_log_all = jax.vmap(_interp_sigma_log_layer)(log_p_layers, log_t_layers)
    sigma_log_all = jnp.transpose(sigma_log_all, (1, 0, 2, 3))

    # exp in the table precision, then float64 (float32 if the RT is in float32)
    if opac_dtype(state) == jnp.float32:
        inv_m = (1.0 / (layer_mu * amu)).astype(jnp.float32)
        return jnp.exp(_LN10 * sigma_log_all).astype(jnp.float32) * inv_m[None, :, None, None], mixing_ratios
    sigma_linear = jnp.exp(_LN10 * sigma_log_all).astype(jnp.float64)

    # Mass opacity [cm2 g-1]
    sigma_perspecies = sigma_linear / (layer_mu[None, :, None, None] * amu)

    return sigma_perspecies, mixing_ratios
