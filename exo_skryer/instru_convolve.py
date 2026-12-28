"""Binning of the high-resolution spectrum with the instrument response functions."""

from __future__ import annotations

import jax.numpy as jnp

from .registry_bandpass import (
    bandpass_num_bins,
    bandpass_indices_padded,
    bandpass_coefficients_padded,
)

__all__ = [
    "apply_response_functions",
    "get_bandpass_cache",
    "apply_response_functions_cached",
]


def _convolve_spectrum_core(
    spec: jnp.ndarray,
    idx_pad: jnp.ndarray,
    coeff_pad: jnp.ndarray,
) -> jnp.ndarray:
    """Weighted sum of ``spec`` over the points of each bin, with the padded coefficients of ``registry_bandpass``."""
    spec_pad = jnp.take(spec, idx_pad, axis=0)  # (nbin, max_len)
    return jnp.sum(spec_pad * coeff_pad, axis=1)


def get_bandpass_cache() -> dict[str, jnp.ndarray]:
    """Padded indices and coefficients of the bandpass registry."""
    # No bins
    n_bins = bandpass_num_bins()
    if n_bins == 0:
        empty_f = jnp.zeros((0, 0), dtype=jnp.float64)
        empty_i = jnp.zeros((0, 0), dtype=jnp.int32)
        return {
            "idx_pad": empty_i,
            "coeff_pad": empty_f,
        }

    return {
        "idx_pad": bandpass_indices_padded(),
        "coeff_pad": bandpass_coefficients_padded(),
    }


def apply_response_functions_cached(spectrum: jnp.ndarray, cache: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Bin the spectrum with a given bandpass cache."""
    coeff_pad = cache["coeff_pad"]
    if coeff_pad.size == 0:
        return jnp.zeros((0,), dtype=spectrum.dtype)

    return _convolve_spectrum_core(
        spec=spectrum,
        idx_pad=cache["idx_pad"],
        coeff_pad=coeff_pad,
    )


def apply_response_functions(spectrum: jnp.ndarray) -> jnp.ndarray:
    """Bin the spectrum (nwl_hi,) with the registered response functions (nbin,).

    Boxcar bins: F_bin = int F dl / int dl. Filter curves are photon weighted: F_bin = int F T l dl / int T l dl.
    """
    return apply_response_functions_cached(spectrum, get_bandpass_cache())
