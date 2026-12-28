"""Random sampling (PRAS) mixing of correlated-k tables."""

import jax
import jax.numpy as jnp

from .aux_functions import latin_hypercube, pchip_1d

__all__ = [
    "mix_k_tables_pras",
]


def _pras_mix_band(
    sigma_stack_log: jnp.ndarray,
    vmr_layer: jnp.ndarray,
    g_points: jnp.ndarray,
    base_weights: jnp.ndarray,
    key: jax.Array,
) -> jnp.ndarray:
    del base_weights

    n_samples = g_points.shape[0] * g_points.shape[0]
    n_species = sigma_stack_log.shape[0]

    gs_mat, _ = latin_hypercube(key, n_samples, n_species, scramble=True, dtype=jnp.float64)
    u_by_species = gs_mat.T  # (n_species, n_samples)

    sigma_stack_log = jnp.maximum(sigma_stack_log, -99.0)

    def _eval_one(log_sigma_g: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
        return pchip_1d(u, g_points, log_sigma_g)

    log_samp = jax.vmap(_eval_one, in_axes=(0, 0))(sigma_stack_log, u_by_species)  # (n_species, n_samples)
    cs_samp = vmr_layer[:, None] * (10.0 ** log_samp)
    cs_tot = jnp.sum(cs_samp, axis=0)
    cs_tot = jnp.maximum(cs_tot, 1e-99)

    cs_sorted = jnp.sort(cs_tot)
    g_mid = (jnp.arange(n_samples, dtype=jnp.float64) + 0.5) / jnp.asarray(n_samples, dtype=jnp.float64)
    # Monotone cubic onto the g-points
    return pchip_1d(g_points, g_mid, cs_sorted)


def mix_k_tables_pras(
    sigma_values_log: jnp.ndarray,
    mixing_ratios: jnp.ndarray,
    g_points: jnp.ndarray,
    base_weights: jnp.ndarray,
    layer_offset=0,
) -> jnp.ndarray:
    """Mix the k-tables of all species with PRAS.

    The random keys do not depend on the parameters, so the likelihood is deterministic.

    Parameters
    ----------
    sigma_values_log : `~jax.numpy.ndarray`, shape (n_species, nlay, nwl, ng)
        log10 cross sections [cm2].
    mixing_ratios : `~jax.numpy.ndarray`, shape (n_species, nlay) or (n_species,)
        Volume mixing ratios.
    g_points, base_weights : `~jax.numpy.ndarray`, shape (ng,)
        g-points and quadrature weights.
    layer_offset : int
        Index of the first layer in the full atmosphere, for calls with one layer at a time.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl, ng)
        Mixed cross section [cm2].
    """
    # No species
    n_species, n_layers, n_wl, n_g = sigma_values_log.shape
    dtype = sigma_values_log.dtype

    if n_species == 0:
        return jnp.zeros((n_layers, n_wl, n_g), dtype=dtype)

    # Same VMR in all layers
    if mixing_ratios.ndim == 1:
        mixing_ratios = jnp.broadcast_to(mixing_ratios[:, None], (n_species, n_layers))

    # Random keys
    base_key = jax.random.key(0)
    wl_indices = jnp.arange(n_wl)

    def _mix_one_layer(layer_index: jnp.ndarray) -> jnp.ndarray:
        """Mix all wavelengths of one layer."""
        vmr_layer = mixing_ratios[:, layer_index]
        key_layer = jax.random.fold_in(base_key, layer_index + layer_offset)

        def _mix_one_wl(wl_index):
            sigma_band = sigma_values_log[:, layer_index, wl_index, :]
            key = jax.random.fold_in(key_layer, wl_index)
            return _pras_mix_band(sigma_band, vmr_layer, g_points, base_weights, key)

        # Each layer and wavelength has its own key
        mixed_by_wl = jax.vmap(_mix_one_wl)(wl_indices)  # (nwl, ng)
        return mixed_by_wl

    layer_indices = jnp.arange(n_layers)
    return jax.vmap(_mix_one_layer, in_axes=0)(layer_indices)
