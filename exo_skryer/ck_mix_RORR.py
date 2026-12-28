"""Random overlap with resorting and rebinning (RORR) of correlated-k tables."""

import jax
import jax.numpy as jnp
from jax import lax


__all__ = ['mix_k_tables_rorr']

def _rom_mix_band(
    sigma_stack: jnp.ndarray,
    vmr_layer: jnp.ndarray,
    g_points: jnp.ndarray,
    base_weights: jnp.ndarray,
    rom_weights: jnp.ndarray,
) -> jnp.ndarray:
    """Mix all species at one layer and wavelength, one species at a time.

    Each step sorts the ng x ng sums and averages them over the g-bins, which conserves the band mean k.

    Parameters
    ----------
    sigma_stack : `~jax.numpy.ndarray`, shape (n_species, ng)
        Cross sections [cm2].
    vmr_layer : `~jax.numpy.ndarray`, shape (n_species,)
        Volume mixing ratios.
    g_points : `~jax.numpy.ndarray`, shape (ng,)
        Not used, the g-bins follow from the weights.
    base_weights : `~jax.numpy.ndarray`, shape (ng,)
        Quadrature weights.
    rom_weights : `~jax.numpy.ndarray`, shape (ng**2,)
        Outer product of the weights.
    """
    n_species = sigma_stack.shape[0]
    ng = sigma_stack.shape[-1]

    if n_species == 0:
        return jnp.zeros(ng, dtype=sigma_stack.dtype)

    # First species
    vmr_tot = vmr_layer[0]
    cs_mix = sigma_stack[0] * vmr_tot

    if n_species == 1:
        return cs_mix

    # g-bin edges from the quadrature weights
    g_edges = jnp.concatenate([jnp.zeros(1, dtype=base_weights.dtype), jnp.cumsum(base_weights)])
    g_edges = g_edges / g_edges[-1]
    bin_widths = jnp.diff(g_edges)

    def body(carry, inputs):
        """Add one species to the mixture."""
        cs_mix_prev, vmr_tot_prev = carry
        sigma_spec, vmr_spec = inputs

        def skip_species(_):
            vmr_tot = vmr_tot_prev + vmr_spec
            return (cs_mix_prev, vmr_tot), None

        def mix_species(_):
            """Random overlap with the species."""
            vmr_tot = vmr_tot_prev + vmr_spec

            # k_rom[i, j] = (cs_mix[i] + vmr sigma[j]) / vmr_tot
            k_rom_matrix = (cs_mix_prev[:, None] + vmr_spec * sigma_spec[None, :]) / jnp.maximum(vmr_tot, 1e-300)

            k_rom_flat = k_rom_matrix.ravel()

            # Sort k, with its weights
            k_rom_sorted, w_rom_sorted = lax.sort_key_val(k_rom_flat, rom_weights)

            # Average k over each g-bin, from the cumulative weight and weight * k
            w_cumsum = jnp.cumsum(w_rom_sorted)
            norm = w_cumsum[-1]
            zero = jnp.zeros(1, dtype=w_cumsum.dtype)
            c_w = jnp.concatenate([zero, w_cumsum]) / norm
            c_wk = jnp.concatenate([zero, jnp.cumsum(w_rom_sorted * k_rom_sorted)]) / norm
            # Interval of each bin edge
            idx = jnp.clip(jnp.searchsorted(c_w, g_edges, side="right", method="scan") - 1,
                           0, k_rom_sorted.size - 1)
            # Mean opacity in each bin
            wk_edges = c_wk[idx] + (g_edges - c_w[idx]) * k_rom_sorted[idx]
            cs_mix_new = vmr_tot * jnp.diff(wk_edges) / bin_widths

            return (cs_mix_new, vmr_tot), None

        # Skip species with negligible opacity
        return lax.cond(
            jnp.max(sigma_spec) < 1e-50,
            skip_species,
            mix_species,
            operand=None
        )

    # Add the other species
    (cs_mix_final, _), _ = lax.scan(
        body,
        (cs_mix, vmr_tot),
        (sigma_stack[1:], vmr_layer[1:])
    )

    return cs_mix_final


def mix_k_tables_rorr(
    sigma_values: jnp.ndarray,
    mixing_ratios: jnp.ndarray,
    g_points: jnp.ndarray,
    base_weights: jnp.ndarray,
) -> jnp.ndarray:
    """Mix the k-tables of all species with RORR.

    Parameters
    ----------
    sigma_values : `~jax.numpy.ndarray`, shape (n_species, nlay, nwl, ng)
        Cross sections [cm2].
    mixing_ratios : `~jax.numpy.ndarray`, shape (n_species, nlay) or (n_species,)
        Volume mixing ratios.
    g_points : `~jax.numpy.ndarray`, shape (ng,)
        Not used, the g-bins follow from the weights.
    base_weights : `~jax.numpy.ndarray`, shape (ng,)
        Quadrature weights.

    Returns
    -------
    `~jax.numpy.ndarray`, shape (nlay, nwl, ng)
        Mixed cross section [cm2].
    """
    n_species, n_layers, n_wl, n_g = sigma_values.shape
    dtype = sigma_values.dtype

    # No species
    if n_species == 0:
        return jnp.zeros((n_layers, n_wl, n_g), dtype=dtype)

    # Same VMR in all layers
    if mixing_ratios.ndim == 1:
        mixing_ratios = jnp.broadcast_to(mixing_ratios[:, None], (n_species, n_layers))

    # Weights of all pairs
    rom_weights = jnp.outer(base_weights, base_weights).reshape(-1)

    wl_indices = jnp.arange(n_wl)

    def _mix_one_layer(layer_idx: jnp.ndarray) -> jnp.ndarray:
        """Mix all wavelengths of one layer."""
        vmr_layer = mixing_ratios[:, layer_idx]

        def _mix_one_wl(wl_idx):
            sigma_band = sigma_values[:, layer_idx, wl_idx, :]
            return _rom_mix_band(sigma_band, vmr_layer, g_points, base_weights, rom_weights)

        mixed_by_wl = jax.vmap(_mix_one_wl)(wl_indices)  # (nwl, ng)
        return mixed_by_wl

    layer_indices = jnp.arange(n_layers)
    return jax.vmap(_mix_one_layer, in_axes=0)(layer_indices)
