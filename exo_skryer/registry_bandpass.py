"""Instrument response of each observed bin, as weights on the model wavelength grid.

Modes (response column of the observation file):

- ``boxcar``: average over the bin
- ``gauss:<f>``: Gaussian line spread function, FWHM = f pixels (one pixel = full bin width)
- ``gauss_R:<R>``: Gaussian line spread function, FWHM = wl / R
- filter name in ``_MODE_TO_FILE`` (e.g. ``S36``): photon weighted throughput curve
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Tuple, List

import numpy as np
import jax.numpy as jnp


__all__ = [
    "BinConvolutionEntry",
    "reset_bandpass_registry",
    "has_bandpass_data",
    "load_bandpass_registry",
    "bandpass_num_bins",
    "bandpass_bin_edges",
    "bandpass_wavelengths_padded",
    "bandpass_weights_padded",
    "bandpass_indices_padded",
    "bandpass_coefficients_padded",
    "bandpass_norms",
    "bandpass_valid_lengths",
    "bandpass_is_boxcar",
    "gaussian_sigma",
    "response_half_widths",
]


@dataclass(frozen=True)
class BinConvolutionEntry:
    """Response of one observed bin."""
    method: str
    wavelengths: np.ndarray         # model wavelengths in the bin [um]
    weights: np.ndarray             # response at these wavelengths
    norm: float                     # integral of the response
    indices: Tuple[int, int]        # start and end index in the cut wavelength grid
    bin_edges: Tuple[float, float]  # bin edges [um]


# Global entries and caches, padded to (n_bins, max_len)
_BAND_ENTRIES: Tuple[BinConvolutionEntry, ...] = ()

_BAND_WL_PAD_CACHE: jnp.ndarray | None = None
_BAND_W_PAD_CACHE: jnp.ndarray | None = None
_BAND_IDX_PAD_CACHE: jnp.ndarray | None = None
_BAND_COEFF_PAD_CACHE: jnp.ndarray | None = None
_BAND_NORM_CACHE: jnp.ndarray | None = None
_BAND_VALID_LENS_CACHE: jnp.ndarray | None = None  # number of valid points in each bin
_BAND_BOXCAR_CACHE: jnp.ndarray | None = None

# Filter files
_MODE_TO_FILE = {
    "S36": "Spitzer_irac1_bandpass.dat",
    "S45": "Spitzer_irac2_bandpass.dat",
    "MIRI_4A": "JWST_MIRI_F1800W.dat",
}


# Half width of the Gaussian response window, in sigma
GAUSS_NSIGMA = 4.0
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def gaussian_sigma(mode, center: float, half_width: float) -> float | None:
    """Gaussian sigma [um] for the gauss:<f> and gauss_R:<R> modes, None otherwise."""
    # Split in kind and value
    m = str(mode).strip().lower()
    if ":" not in m:
        return None
    kind, _, value = m.partition(":")
    if kind not in ("gauss", "gaussian", "gauss_r", "gaussian_r"):
        return None
    try:
        v = float(value)
    except ValueError:
        raise ValueError(f"Response mode {mode!r}: expected a number after ':' (e.g. gauss:2.2, gauss_R:100)")
    if not v > 0.0:
        raise ValueError(f"Response mode {mode!r}: the FWHM (pixels) or R must be positive")
    # FWHM from the resolving power, or in units of the bin width
    fwhm = center / v if kind.endswith("_r") else v * 2.0 * half_width
    return fwhm * _FWHM_TO_SIGMA


def response_half_widths(wl_obs, dwl_obs, response_modes) -> np.ndarray:
    """Half width [um] of the response window of each bin."""
    wl_obs = np.asarray(wl_obs, dtype=float)
    dwl_obs = np.asarray(dwl_obs, dtype=float)
    modes = np.asarray(response_modes) if response_modes is not None else np.array([])
    out = dwl_obs.copy()
    for i in range(wl_obs.size):
        sig = gaussian_sigma(modes[i], wl_obs[i], dwl_obs[i]) if modes.size else None
        if sig is not None:
            out[i] = max(dwl_obs[i], GAUSS_NSIGMA * sig)
    return out


def _is_energy_average(method: str) -> bool:
    """True for boxcar and Gaussian modes, which average F. Filter curves are photon weighted."""
    return method.lower() == "boxcar" or gaussian_sigma(method, 1.0, 1.0) is not None


def _clear_cache():
    """Clear the cached functions."""
    bandpass_num_bins.cache_clear()
    bandpass_bin_edges.cache_clear()
    bandpass_wavelengths_padded.cache_clear()
    bandpass_weights_padded.cache_clear()
    bandpass_indices_padded.cache_clear()
    bandpass_coefficients_padded.cache_clear()
    bandpass_norms.cache_clear()
    bandpass_valid_lengths.cache_clear()
    bandpass_is_boxcar.cache_clear()


def reset_bandpass_registry():
    """Reset the registry and caches."""
    global _BAND_ENTRIES, _BAND_WL_PAD_CACHE, _BAND_W_PAD_CACHE, _BAND_IDX_PAD_CACHE
    global _BAND_COEFF_PAD_CACHE, _BAND_NORM_CACHE, _BAND_VALID_LENS_CACHE, _BAND_BOXCAR_CACHE
    _BAND_ENTRIES = ()
    _BAND_WL_PAD_CACHE = None
    _BAND_W_PAD_CACHE = None
    _BAND_IDX_PAD_CACHE = None
    _BAND_COEFF_PAD_CACHE = None
    _BAND_NORM_CACHE = None
    _BAND_VALID_LENS_CACHE = None
    _BAND_BOXCAR_CACHE = None
    _clear_cache()


def has_bandpass_data() -> bool:
    """True if the registry is loaded."""
    return bool(_BAND_ENTRIES)

def get_filter_data(mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Wavelength [um] and throughput of a filter."""
    # Find the file
    base_dir = Path(__file__).resolve().parent.parent / "telescope_data"
    if mode not in _MODE_TO_FILE:
        raise FileNotFoundError(
            f"No transmission file is mapped for filter mode '{mode}'.\n"
            f"Solution: use 'boxcar' or one of {sorted(_MODE_TO_FILE)} in the response column of "
            "the observation file, or add this filter to _MODE_TO_FILE in registry_bandpass.py."
        )
    path = base_dir / _MODE_TO_FILE[mode]
    if not path.exists():
        raise FileNotFoundError(
            f"Transmission file for filter mode '{mode}' not found: {path}\n"
            "Solution: install Exo Skryer from a source checkout with 'pip install -e .' so that "
            f"telescope_data sits next to the package, or copy {_MODE_TO_FILE[mode]} into {base_dir}."
        )

    print(f"[info] Loading filter data for '{mode}' from {path}")

    # Read wavelength and throughput
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            if len(parts) < 2:
                continue

            try:
                wl = float(parts[0])
                throughput = float(parts[1])
                rows.append((wl, throughput))
            except ValueError:
                # Skip text header lines
                continue

    if not rows:
        raise ValueError(f"No valid transmission data found in {path}")

    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1]


def load_bandpass_registry(
    obs: dict,
    full_grid: np.ndarray,
    cut_grid: np.ndarray,
) -> None:
    """Calculate the response weights of each observed bin on the cut wavelength grid.

    Parameters
    ----------
    obs : dict
        wl and dwl (half width) of the bins [um], and response_mode.
    full_grid : `~numpy.ndarray`
        Not used.
    cut_grid : `~numpy.ndarray`
        Cut master wavelength grid [um].
    """
    global _BAND_ENTRIES, _BAND_WL_PAD_CACHE, _BAND_W_PAD_CACHE, _BAND_IDX_PAD_CACHE
    global _BAND_COEFF_PAD_CACHE, _BAND_NORM_CACHE, _BAND_VALID_LENS_CACHE, _BAND_BOXCAR_CACHE

    # Model grid and data
    wl_hi = np.asarray(cut_grid, dtype=float)
    wl_obs = np.asarray(obs["wl"], dtype=float)
    dwl_obs = np.asarray(obs["dwl"], dtype=float)
    response_modes = np.asarray(obs["response_mode"])

    nobs = wl_obs.shape[0]
    entries: List[BinConvolutionEntry] = []

    # Response of each bin
    for idx in range(nobs):
        if response_modes.size:
            mode = str(response_modes[idx]).strip()
        else:
            mode = "boxcar"

        final_method = "boxcar" if (not mode or mode.lower() == "boxcar") else mode

        # Bin edges
        center = wl_obs[idx]
        half_width = dwl_obs[idx]
        low, high = center - half_width, center + half_width
        sigma = gaussian_sigma(final_method, center, half_width)

        # Filter curve, a missing filter stops the run
        filter_wl = filter_throughput = None
        if final_method.lower() != "boxcar" and sigma is None:
            filter_wl, filter_throughput = get_filter_data(final_method)

        # Index range in the model grid, a Gaussian extends beyond the bin edges
        win_lo, win_hi = (
            (low, high) if sigma is None else (center - GAUSS_NSIGMA * sigma, center + GAUSS_NSIGMA * sigma)
        )
        start_idx = np.searchsorted(wl_hi, win_lo, side="left")
        end_idx = np.searchsorted(wl_hi, win_hi, side="right")

        # Use the nearest point if the bin is empty
        if start_idx >= end_idx:
            nearest = np.abs(wl_hi - center).argmin()
            start_idx = nearest
            end_idx = nearest + 1

        wl_slice = wl_hi[start_idx:end_idx]

        if wl_slice.size == 0:
            print(f"[warn] Empty wavelength slice for bin {idx}, using nearest grid point.")
            nearest = np.abs(wl_hi - center).argmin()
            wl_slice = wl_hi[nearest:nearest + 1]
            start_idx, end_idx = nearest, nearest + 1

        # Weights
        if final_method.lower() == "boxcar":
            weights_slice = np.ones_like(wl_slice)
        elif sigma is not None:
            weights_slice = np.exp(-0.5 * ((wl_slice - center) / sigma) ** 2)
            in_sigma = np.count_nonzero(np.abs(wl_slice - center) <= sigma)
            if in_sigma < 3:
                print(f"[warn] Bin {idx} ({center:.4f} um, {final_method}): only {in_sigma} model points within "
                      "1 sigma of the line-spread function; the model grid under-resolves it.")
        else:
            weights_slice = np.interp(
                wl_slice, filter_wl, filter_throughput, left=0.0, right=0.0
            )

        # Normalisation: int w dwl for boxcar and Gaussian, int T wl dwl for filter curves
        if wl_slice.size > 1:
            if _is_energy_average(final_method):
                norm = np.trapezoid(weights_slice, x=wl_slice)
            else:
                norm = np.trapezoid(weights_slice * wl_slice, x=wl_slice)
        else:
            norm = 1.0

        # Avoid division by zero
        if norm <= 0.0:
            print(
                f"[warn] Non-positive norm ({norm}) for bin {idx} with method "
                f"{final_method!r}. Falling back to norm=1.0."
            )
            norm = 1.0

        # Store the bin
        entry = BinConvolutionEntry(
            method=final_method,
            wavelengths=wl_slice.astype(np.float64),
            weights=weights_slice.astype(np.float64),
            norm=np.asarray(norm, dtype=np.float64),
            indices=(int(start_idx), int(end_idx)),
            bin_edges=(float(low), float(high)),
        )
        entries.append(entry)

    _BAND_ENTRIES = tuple(entries)

    if not _BAND_ENTRIES:
        reset_bandpass_registry()
        return

    # Pad to rectangular arrays
    n_bins = len(_BAND_ENTRIES)
    max_len = max(int(e.wavelengths.shape[0]) for e in _BAND_ENTRIES)

    padded_wl = np.zeros((n_bins, max_len), dtype=float)
    padded_w = np.zeros((n_bins, max_len), dtype=float)
    padded_idx = np.zeros((n_bins, max_len), dtype=int)
    padded_coeff = np.zeros((n_bins, max_len), dtype=float)
    norms_np = np.zeros((n_bins,), dtype=float)
    valid_lens_np = np.zeros((n_bins,), dtype=int)
    is_boxcar_np = np.zeros((n_bins,), dtype=bool)

    for i, e in enumerate(_BAND_ENTRIES):
        wl = np.asarray(np.array(e.wavelengths), dtype=float)
        w = np.asarray(np.array(e.weights), dtype=float)
        start, end = e.indices
        length = wl.size

        # Indices in the model grid
        idxs = np.arange(start, end, dtype=int)

        padded_wl[i, :length] = wl
        padded_w[i, :length] = w
        padded_idx[i, :length] = idxs
        if length == 1:
            # Single point: nearest value
            padded_coeff[i, 0] = 1.0
        else:
            # Trapezium weights times the response, normalised
            trap_weights = np.empty(length, dtype=float)
            trap_weights[0] = 0.5 * (wl[1] - wl[0])
            trap_weights[-1] = 0.5 * (wl[-1] - wl[-2])
            if length > 2:
                trap_weights[1:-1] = 0.5 * (wl[2:] - wl[:-2])
            lambda_weight = 1.0 if _is_energy_average(e.method) else wl
            padded_coeff[i, :length] = trap_weights * w * lambda_weight / max(float(e.norm), 1e-99)

        # Pad with zero weight, repeat the last index
        if length < max_len:
            padded_wl[i, length:] = wl[-1]
            padded_w[i, length:] = 0.0
            padded_idx[i, length:] = idxs[-1]

        # Norm and number of points
        norms_np[i] = float(e.norm)
        valid_lens_np[i] = length
        is_boxcar_np[i] = (e.method.lower() == "boxcar")

    # Move the index and weights to the device
    print(f"[Bandpass] Preparing {n_bins} bins...")

    _BAND_WL_PAD_CACHE = padded_wl
    _BAND_W_PAD_CACHE = padded_w
    _BAND_IDX_PAD_CACHE = jnp.asarray(padded_idx, dtype=jnp.int32)
    _BAND_COEFF_PAD_CACHE = jnp.asarray(padded_coeff, dtype=jnp.float64)
    _BAND_NORM_CACHE = norms_np
    _BAND_VALID_LENS_CACHE = valid_lens_np
    _BAND_BOXCAR_CACHE = is_boxcar_np

    print(f"[Bandpass] Wavelength cache: {_BAND_WL_PAD_CACHE.shape} (host dtype: {_BAND_WL_PAD_CACHE.dtype})")
    print(f"[Bandpass] Weights cache: {_BAND_W_PAD_CACHE.shape} (host dtype: {_BAND_W_PAD_CACHE.dtype})")
    print(f"[Bandpass] Index cache: {_BAND_IDX_PAD_CACHE.shape} (dtype: {_BAND_IDX_PAD_CACHE.dtype})")
    print(f"[Bandpass] Coeff cache: {_BAND_COEFF_PAD_CACHE.shape} (dtype: {_BAND_COEFF_PAD_CACHE.dtype})")
    print(f"[Bandpass] Norm cache: {_BAND_NORM_CACHE.shape} (dtype: {_BAND_NORM_CACHE.dtype})")
    print(f"[Bandpass] Valid lengths cache: {_BAND_VALID_LENS_CACHE.shape} (dtype: {_BAND_VALID_LENS_CACHE.dtype})")

    # Memory use
    wl_mb = padded_wl.size * padded_wl.itemsize / 1024**2
    w_mb = padded_w.size * padded_w.itemsize / 1024**2
    idx_mb = _BAND_IDX_PAD_CACHE.size * _BAND_IDX_PAD_CACHE.itemsize / 1024**2
    coeff_mb = _BAND_COEFF_PAD_CACHE.size * _BAND_COEFF_PAD_CACHE.itemsize / 1024**2
    total_device_mb = idx_mb + coeff_mb
    total_host_mb = (
        wl_mb
        + w_mb
        + norms_np.size * norms_np.itemsize / 1024**2
        + valid_lens_np.size * valid_lens_np.itemsize / 1024**2
    )
    print(
        f"[Bandpass] Estimated device memory: {total_device_mb:.3f} MB (idx: {idx_mb:.3f}, coeff: {coeff_mb:.3f}); "
        f"host legacy cache: {total_host_mb:.3f} MB"
    )

    # Arrays are read again at the next use
    _clear_cache()


@lru_cache(None)
def bandpass_num_bins() -> int:
    """Number of observed bins."""
    return len(_BAND_ENTRIES)


@lru_cache(None)
def bandpass_bin_edges() -> jnp.ndarray:
    """Bin edges [um], shape (n_bins, 2)."""
    if not _BAND_ENTRIES:
        raise RuntimeError("Bandpass registry empty; call load_bandpass_registry() first.")
    edges = np.array([e.bin_edges for e in _BAND_ENTRIES], dtype=float)
    return jnp.asarray(edges)


@lru_cache(None)
def bandpass_wavelengths_padded() -> jnp.ndarray:
    """Model wavelengths of each bin [um], shape (n_bins, max_len)."""
    if _BAND_WL_PAD_CACHE is None:
        raise RuntimeError("Bandpass padded arrays not built; call load_bandpass_registry() first.")
    return jnp.asarray(_BAND_WL_PAD_CACHE, dtype=jnp.float64)


@lru_cache(None)
def bandpass_weights_padded() -> jnp.ndarray:
    """Response of each bin, shape (n_bins, max_len)."""
    if _BAND_W_PAD_CACHE is None:
        raise RuntimeError("Bandpass padded arrays not built; call load_bandpass_registry() first.")
    return jnp.asarray(_BAND_W_PAD_CACHE, dtype=jnp.float64)


@lru_cache(None)
def bandpass_indices_padded() -> jnp.ndarray:
    """Indices of each bin in the cut wavelength grid, shape (n_bins, max_len)."""
    if _BAND_IDX_PAD_CACHE is None:
        raise RuntimeError("Bandpass padded arrays not built; call load_bandpass_registry() first.")
    return _BAND_IDX_PAD_CACHE


@lru_cache(None)
def bandpass_coefficients_padded() -> jnp.ndarray:
    """Weights of the trapezoid integration, shape (n_bins, max_len)."""
    if _BAND_COEFF_PAD_CACHE is None:
        raise RuntimeError("Bandpass coefficient arrays not built; call load_bandpass_registry() first.")
    return _BAND_COEFF_PAD_CACHE


@lru_cache(None)
def bandpass_norms() -> jnp.ndarray:
    """Integral of the response of each bin, shape (n_bins,)."""
    if _BAND_NORM_CACHE is None:
        raise RuntimeError("Bandpass norms not built; call load_bandpass_registry() first.")
    return jnp.asarray(_BAND_NORM_CACHE, dtype=jnp.float64)


@lru_cache(None)
def bandpass_valid_lengths() -> jnp.ndarray:
    """Number of valid points in each bin, shape (n_bins,)."""
    if _BAND_VALID_LENS_CACHE is None:
        raise RuntimeError("Bandpass valid lengths not built; call load_bandpass_registry() first.")
    return jnp.asarray(_BAND_VALID_LENS_CACHE, dtype=jnp.int32)


@lru_cache(None)
def bandpass_is_boxcar() -> jnp.ndarray:
    """True for bins with a boxcar response, shape (n_bins,)."""
    if _BAND_BOXCAR_CACHE is None:
        raise RuntimeError("Bandpass boxcar flags not built; call load_bandpass_registry() first.")
    return jnp.asarray(_BAND_BOXCAR_CACHE, dtype=jnp.bool_)
