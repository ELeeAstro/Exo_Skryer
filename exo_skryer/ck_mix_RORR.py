"""
ck_mix_RORR.py
==============
"""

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
    """Mix multiple species at one (layer, wavelength) using RORR.

    Implements random overlap with resampling and reordering (RORR): sequentially add
    species by forming the ROM matrix, sorting by k, and rebinning (averaging k
    over each g-bin) back onto the standard g-grid. Rebinning conserves the
    band-mean k; ``g_points`` is unused but kept for the common signature.

    Parameters
    ----------
    sigma_stack : `~jax.numpy.ndarray`
        Cross-sections for all species at this (layer, wavelength),
        shape `(n_species, n_g)`.
    vmr_layer : `~jax.numpy.ndarray`
        Volume mixing ratios for each species at this layer, shape `(n_species,)`.
    g_points : `~jax.numpy.ndarray`
        Standard g-points, shape `(n_g,)`; unused (the g-bins follow from the
        quadrature weights), kept for the common mixing signature.
    base_weights : `~jax.numpy.ndarray`
        Quadrature weights for each g-point, shape `(n_g,)`; their cumulative sums
        are the g-bin edges the mixture is averaged over.
    rom_weights : `~jax.numpy.ndarray`
        Pre-computed ROM weights (outer product of `base_weights`), shape `(n_g**2,)`.

    Returns
    -------
    `~jax.numpy.ndarray`
        Mixed cross-section at this (layer, wavelength), shape `(n_g,)`.
    """
    n_species = sigma_stack.shape[0]
    ng = sigma_stack.shape[-1]

    if n_species == 0:
        return jnp.zeros(ng, dtype=sigma_stack.dtype)

    # Initialize with first species
    vmr_tot = vmr_layer[0]
    cs_mix = sigma_stack[0] * vmr_tot

    if n_species == 1:
        return cs_mix

    # NOTE: rom_weights is pre-computed outside and passed in as parameter

    # g-bin edges from the quadrature weights: the mixture is bin-averaged onto
    # these bins (rebinning), which conserves the band-mean k exactly.
    g_edges = jnp.concatenate([jnp.zeros(1, dtype=base_weights.dtype), jnp.cumsum(base_weights)])
    g_edges = g_edges / g_edges[-1]
    bin_widths = jnp.diff(g_edges)

    def body(carry, inputs):
        cs_mix_prev, vmr_tot_prev = carry
        sigma_spec, vmr_spec = inputs

        def skip_species(_):
            """Skip species with negligible cross-section."""
            vmr_tot = vmr_tot_prev + vmr_spec
            return (cs_mix_prev, vmr_tot), None

        def mix_species(_):
            """Perform RORR mixing for this species."""
            vmr_tot = vmr_tot_prev + vmr_spec

            # Create ROM matrix: k_rom_matrix[i,j] = (cs_mix[i] + vmr*sigma[j]) / vmr_tot
            k_rom_matrix = (cs_mix_prev[:, None] + vmr_spec * sigma_spec[None, :]) / jnp.maximum(vmr_tot, 1e-300)

            # Flatten
            k_rom_flat = k_rom_matrix.ravel()

            # OPTIMIZATION: Sort pairs directly instead of argsort + fancy indexing
            k_rom_sorted, w_rom_sorted = lax.sort_key_val(k_rom_flat, rom_weights)

            # Rebin: average k over each g-bin using the cumulative weight and
            # cumulative weight*k of the sorted pairs (piecewise-constant k).
            w_cumsum = jnp.cumsum(w_rom_sorted)
            norm = w_cumsum[-1]
            zero = jnp.zeros(1, dtype=w_cumsum.dtype)
            c_w = jnp.concatenate([zero, w_cumsum]) / norm
            c_wk = jnp.concatenate([zero, jnp.cumsum(w_rom_sorted * k_rom_sorted)]) / norm
            idx = jnp.clip(jnp.searchsorted(c_w, g_edges, side="right", method="scan") - 1,
                           0, k_rom_sorted.size - 1)
            wk_edges = c_wk[idx] + (g_edges - c_w[idx]) * k_rom_sorted[idx]
            cs_mix_new = vmr_tot * jnp.diff(wk_edges) / bin_widths

            return (cs_mix_new, vmr_tot), None

        # Skip if max cross-section is negligible (< 1e-50)
        return lax.cond(
            jnp.max(sigma_spec) < 1e-50,
            skip_species,
            mix_species,
            operand=None
        )

    # Scan over species 1 onwards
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
    """Mix correlated-k tables across species using RORR.

    Parameters
    ----------
    sigma_values : `~jax.numpy.ndarray`
        Cross-sections for all species, shape `(n_species, n_layers, n_wavelength, n_g)`.
    mixing_ratios : `~jax.numpy.ndarray`
        Volume mixing ratios, shape `(n_species, n_layers)` or `(n_species,)`.
        If 1D, it is broadcast across layers.
    g_points : `~jax.numpy.ndarray`
        Standard g-points, shape `(n_g,)`; unused (the g-bins follow from the
        quadrature weights), kept for the common mixing signature.
    base_weights : `~jax.numpy.ndarray`
        Quadrature weights, shape `(n_g,)`.

    Returns
    -------
    `~jax.numpy.ndarray`
        Mixed cross-sections, shape `(n_layers, n_wavelength, n_g)`.
    """
    n_species, n_layers, n_wl, n_g = sigma_values.shape
    dtype = sigma_values.dtype

    if n_species == 0:
        return jnp.zeros((n_layers, n_wl, n_g), dtype=dtype)

    if mixing_ratios.ndim == 1:
        mixing_ratios = jnp.broadcast_to(mixing_ratios[:, None], (n_species, n_layers))

    # OPTIMIZATION: Pre-compute ROM weights ONCE (not n_layers * n_wl times!)
    rom_weights = jnp.outer(base_weights, base_weights).reshape(-1)

    wl_indices = jnp.arange(n_wl)

    def _mix_one_layer(layer_idx: jnp.ndarray) -> jnp.ndarray:
        vmr_layer = mixing_ratios[:, layer_idx]

        def _mix_one_wl(wl_idx):
            sigma_band = sigma_values[:, layer_idx, wl_idx, :]
            return _rom_mix_band(sigma_band, vmr_layer, g_points, base_weights, rom_weights)

        # Parallelize over wavelengths (independent). Species mixing inside _rom_mix_band
        # remains sequential (lax.scan) due to running mixture dependency.
        mixed_by_wl = jax.vmap(_mix_one_wl)(wl_indices)  # (nwl, ng)
        return mixed_by_wl

    layer_indices = jnp.arange(n_layers)
    return jax.vmap(_mix_one_layer, in_axes=0)(layer_indices)
