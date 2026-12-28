"""Load the line opacity (opacity sampling) tables onto the model wavelength grid."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Tuple, Optional
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import h5py
import zarr


__all__ = [
    "runtime_cache",
    "LineRegistryEntry",
    "reset_registry",
    "has_line_data",
    "load_line_registry",
    "line_species_names",
    "line_master_wavelength",
    "line_pressure_grid",
    "line_temperature_grid",
    "line_temperature_grids",
    "line_sigma_cube",
    "line_log10_pressure_grid",
    "line_log10_temperature_grids",
    "line_runtime_species_order",
]


# Opacity table of one species
@dataclass(frozen=True)
class LineRegistryEntry:
    name: str
    idx: int
    pressures: np.ndarray       # [bar]
    temperatures: np.ndarray    # [K]
    wavelengths: np.ndarray     # [um]
    cross_sections: np.ndarray  # log10 [cm2], (nT, nP, nwl)


# Global caches
_LINE_SPECIES_NAMES: Tuple[str, ...] = ()
_LINE_SIGMA_CACHE: jnp.ndarray | None = None
_LINE_TEMPERATURE_CACHE: jnp.ndarray | None = None
_LINE_WAVELENGTH_CACHE: jnp.ndarray | None = None
_LINE_PRESSURE_CACHE: jnp.ndarray | None = None
_LINE_LOG10_TEMPERATURE_CACHE: jnp.ndarray | None = None
_LINE_LOG10_PRESSURE_CACHE: jnp.ndarray | None = None

def _clear_cache():
    line_species_names.cache_clear()
    line_runtime_species_order.cache_clear()
    line_master_wavelength.cache_clear()
    line_pressure_grid.cache_clear()
    line_temperature_grid.cache_clear()
    line_temperature_grids.cache_clear()
    line_sigma_cube.cache_clear()
    line_log10_pressure_grid.cache_clear()
    line_log10_temperature_grids.cache_clear()

def reset_registry() -> None:
    global _LINE_SPECIES_NAMES, _LINE_SIGMA_CACHE, _LINE_TEMPERATURE_CACHE, _LINE_WAVELENGTH_CACHE, _LINE_PRESSURE_CACHE
    global _LINE_LOG10_TEMPERATURE_CACHE, _LINE_LOG10_PRESSURE_CACHE
    _LINE_SPECIES_NAMES = ()
    _LINE_SIGMA_CACHE = None
    _LINE_TEMPERATURE_CACHE = None
    _LINE_WAVELENGTH_CACHE = None
    _LINE_PRESSURE_CACHE = None
    _LINE_LOG10_TEMPERATURE_CACHE = None
    _LINE_LOG10_PRESSURE_CACHE = None
    _clear_cache()

def has_line_data() -> bool:
    return _LINE_SIGMA_CACHE is not None

def _load_line_h5(index: int, path: str, target_wavelengths: np.ndarray) -> LineRegistryEntry:
    """Read a TauREx opacity table (.h5) and interpolate it to the target wavelengths.

    Contents: mol_name, p [bar], t [K], bin_edges [cm-1] (nwl+1,) and xsecarr [cm2] (nP, nT, nwl).
    """
    with h5py.File(path, 'r') as f:
        # Species name
        name = f["mol_name"][0]
        if isinstance(name, bytes):
            name = name.decode('utf-8')
        name = str(name)

        # Grids
        pressures = np.asarray(f["p"][:], dtype=float)  # [bar]
        temperatures = np.asarray(f["t"][:], dtype=float)  # [K]
        bin_edges = np.asarray(f["bin_edges"][:], dtype=float)  # [cm-1]
        native_xs = np.asarray(f["xsecarr"][:], dtype=float)  # [cm2], (nP, nT, nwl)

    n_pressures = pressures.size
    n_temperatures = temperatures.size

    # Bin centres, converted to wavelength [um]
    wavenumber_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    native_wavelengths = 10000.0 / wavenumber_centers

    sort_idx = np.argsort(native_wavelengths)
    native_wavelengths = native_wavelengths[sort_idx]

    # (nP, nT, nwl) to (nT, nP, nwl)
    native_xs_transposed = np.transpose(native_xs, (1, 0, 2))[:, :, sort_idx]

    # log10, with a minimum value
    min_xs = 1e-99
    native_xs_log = np.log10(np.maximum(native_xs_transposed, min_xs))

    wavelength_count = target_wavelengths.size

    # Interpolate to the target wavelengths
    xs_interp = np.empty((n_temperatures, n_pressures, wavelength_count), dtype=np.float64)
    for iT in range(n_temperatures):
        for iP in range(n_pressures):
            xs_interp[iT, iP, :] = np.interp(
                target_wavelengths,
                native_wavelengths,
                native_xs_log[iT, iP, :],
                left=-99.0,
                right=-99.0
            )

    return LineRegistryEntry(
        name=name,
        idx=index,
        pressures=pressures.astype(np.float64),
        temperatures=temperatures.astype(np.float64),
        wavelengths=target_wavelengths.astype(np.float64),
        cross_sections=xs_interp.astype(np.float64),
    )


def _load_line_zarr(index: int, path: str, target_wavelengths: np.ndarray) -> LineRegistryEntry:
    """Read an opacity table (.zarr or .zarr.zip) and interpolate it to the target wavelengths.

    Contents: attribute molecule, temperature [K], pressure [bar], wavelength [um]
    and cross_section, log10 [cm2] (nT, nP, nwl).
    """
    # Open the store
    if path.endswith(".zip"):
        from zarr.storage import ZipStore
        _store = ZipStore(path, mode="r")
        root = zarr.open_group(store=_store, mode="r")
    else:
        root = zarr.open_group(path, mode="r")

    # Read the axes
    name = str(root.attrs.get("molecule", f"line_{index}"))

    temperatures = np.asarray(root["temperature"][:], dtype=float)
    pressures = np.asarray(root["pressure"][:], dtype=float)
    native_wavelengths = np.asarray(root["wavelength"][:], dtype=float)
    xs_array = root["cross_section"]

    # Check the sizes
    if xs_array.ndim != 3:
        raise ValueError(f"Invalid cross_section shape {xs_array.shape} in {path}; expected 3D array.")

    n_temperatures, n_pressures, native_wl_count = xs_array.shape
    if native_wavelengths.size != native_wl_count:
        raise ValueError(
            f"Wavelength grid length {native_wavelengths.size} does not match cross-section axis "
            f"{native_wl_count} in {path}."
        )

    # Check the model grid
    target_wavelengths = np.asarray(target_wavelengths, dtype=float)
    if target_wavelengths.ndim != 1:
        raise ValueError("Target wavelength grid must be 1D.")

    # Read only the part of the table around the target wavelengths
    i0 = max(int(np.searchsorted(native_wavelengths, target_wavelengths.min(), side="right")) - 1, 0)
    i1 = min(int(np.searchsorted(native_wavelengths, target_wavelengths.max(), side="left")) + 1, native_wl_count)
    i1 = max(i1, i0 + 1)
    native_wavelengths = native_wavelengths[i0:i1]
    xs = np.asarray(xs_array[:, :, i0:i1], dtype=np.float32)

    # Target points on the table grid are used directly, otherwise linear interpolation
    pos = np.searchsorted(native_wavelengths, target_wavelengths)
    on_grid = (pos < native_wavelengths.size) & np.isclose(
        native_wavelengths[np.minimum(pos, native_wavelengths.size - 1)], target_wavelengths, rtol=1e-12, atol=0.0)
    if np.all(on_grid):
        xs_interp = xs[:, :, pos]
    else:
        # Otherwise interpolate linearly in log10
        j = np.clip(pos - 1, 0, max(native_wavelengths.size - 2, 0))
        x0, x1 = native_wavelengths[j], native_wavelengths[np.minimum(j + 1, native_wavelengths.size - 1)]
        w = np.where(x1 > x0, (target_wavelengths - x0) / np.where(x1 > x0, x1 - x0, 1.0), 0.0)
        y0 = xs[:, :, j].astype(np.float64)
        y1 = xs[:, :, np.minimum(j + 1, native_wavelengths.size - 1)].astype(np.float64)
        xs_interp = (1.0 - w) * y0 + w * y1
        outside = (target_wavelengths < native_wavelengths[0]) | (target_wavelengths > native_wavelengths[-1])
        xs_interp[:, :, outside] = -99.0
        # Exact table points
        xs_interp[:, :, on_grid] = xs[:, :, pos[on_grid]]
        xs_interp = xs_interp.astype(np.float32)

    return LineRegistryEntry(
        name=name,
        idx=index,
        pressures=pressures.astype(np.float64),
        temperatures=temperatures.astype(np.float64),
        wavelengths=target_wavelengths.astype(np.float64),
        cross_sections=xs_interp,
    )


def _load_line_npz(index: int, path: str, target_wavelengths: np.ndarray) -> LineRegistryEntry:
    """Read an opacity table (.npz) and interpolate it to the target wavelengths.

    Contents: molecule, temperature [K], pressure [bar], wavelength [um]
    and cross_section, log10 [cm2] (nT, nP, nwl).
    """
    # Read the table
    with np.load(path) as data:
        name_raw = data["molecule"]
        temperatures = np.asarray(data["temperature"], dtype=float)
        pressures = np.asarray(data["pressure"], dtype=float)
        native_wavelengths = np.asarray(data["wavelength"], dtype=float)
        xs = np.asarray(data["cross_section"], dtype=float)

    # Species name
    if isinstance(name_raw, np.ndarray):
        name = name_raw.tolist()
        if isinstance(name, list):
            name = name[0]
    else:
        name = name_raw
    if isinstance(name, bytes):
        name = name.decode("utf-8")
    name = str(name)

    # Check the sizes
    if xs.ndim != 3:
        raise ValueError(f"Invalid cross_section shape {xs.shape} in {path}; expected 3D array.")

    n_temperatures, n_pressures, native_wl_count = xs.shape
    if native_wavelengths.size != native_wl_count:
        raise ValueError(
            f"Wavelength grid length {native_wavelengths.size} does not match cross-section axis "
            f"{native_wl_count} in {path}."
        )

    # Check the model grid
    target_wavelengths = np.asarray(target_wavelengths, dtype=float)
    if target_wavelengths.ndim != 1:
        raise ValueError("Target wavelength grid must be 1D.")

    # Interpolate if the grids differ
    if native_wavelengths.shape == target_wavelengths.shape and np.allclose(native_wavelengths, target_wavelengths):
        xs_interp = xs
    else:
        xs_interp = np.empty((n_temperatures, n_pressures, target_wavelengths.size), dtype=np.float64)
        for iT in range(n_temperatures):
            for iP in range(n_pressures):
                xs_interp[iT, iP, :] = np.interp(
                    target_wavelengths,
                    native_wavelengths,
                    xs[iT, iP, :],
                    left=-99.0,
                    right=-99.0,
                )

    return LineRegistryEntry(
        name=name,
        idx=index,
        pressures=pressures.astype(np.float64),
        temperatures=temperatures.astype(np.float64),
        wavelengths=target_wavelengths.astype(np.float64),
        cross_sections=xs_interp.astype(np.float64),
    )

# Pad the temperature dimension so that all tables have the same shape
def _rectangularize_entries(entries: List[LineRegistryEntry]) -> Tuple[LineRegistryEntry, ...]:
    if not entries:
        return ()

    # Wavelength and pressure grids must be the same for all species
    base_wavelengths = entries[0].wavelengths
    base_pressures = entries[0].pressures
    expected_wavelengths = base_wavelengths.shape[0]
    for entry in entries[1:]:
        if entry.wavelengths.shape != base_wavelengths.shape or not np.allclose(entry.wavelengths, base_wavelengths):
            raise ValueError(f"Line opacity wavelength grids differ between {entries[0].name} and {entry.name}.")
        if entry.pressures.shape != base_pressures.shape or not np.allclose(entry.pressures, base_pressures):
            raise ValueError(f"Line opacity pressure grids differ between {entries[0].name} and {entry.name}.")

    # Largest size
    max_pressures = max(entry.pressures.shape[0] for entry in entries)
    max_temperatures = max(entry.temperatures.shape[0] for entry in entries)
    padded_entries: List[LineRegistryEntry] = []
    for entry in entries:
        pressures = entry.pressures
        temperatures = entry.temperatures
        xs = entry.cross_sections
        current_temperatures, current_pressures, wavelength_count = xs.shape
        if wavelength_count != expected_wavelengths:
            raise ValueError(
                f"Species {entry.name} has λ grid length {wavelength_count}, expected {expected_wavelengths}."
            )
        if current_pressures != max_pressures:
            raise ValueError(
                f"Species {entry.name} has nP={current_pressures}, expected {max_pressures} for common grid."
            )
        # Pad in temperature
        pad_temperatures = max_temperatures - current_temperatures
        if pad_temperatures > 0:
            temperatures = np.pad(temperatures, (0, pad_temperatures), mode="edge")
            xs = np.pad(xs, ((0, pad_temperatures), (0, 0), (0, 0)), mode="edge")
        padded_entries.append(
            LineRegistryEntry(
                name=entry.name,
                idx=entry.idx,
                pressures=pressures,
                temperatures=temperatures,
                wavelengths=base_wavelengths,
                cross_sections=xs,
            )
        )
    return tuple(padded_entries)


# Load all line opacity tables in the config
def load_line_registry(cfg, obs, lam_master: Optional[np.ndarray] = None, base_dir: Optional[Path] = None):
    """Read the line opacity tables and move them to the device."""
    global _LINE_SPECIES_NAMES, _LINE_SIGMA_CACHE, _LINE_TEMPERATURE_CACHE, _LINE_WAVELENGTH_CACHE, _LINE_PRESSURE_CACHE
    global _LINE_LOG10_TEMPERATURE_CACHE, _LINE_LOG10_PRESSURE_CACHE

    entries: List[LineRegistryEntry] = []

    # No line opacity
    config = getattr(cfg.opac, "line", None)
    if not config:
        reset_registry()
        return

    # Use the observed wavelengths if there is no master grid
    wavelengths = np.asarray(obs["wl"], dtype=float) if lam_master is None else np.asarray(lam_master, dtype=float)

    # Read every species
    for index, spec in enumerate(cfg.opac.line):
        # Path relative to the YAML file
        path = Path(spec.path).expanduser()
        if not path.is_absolute():
            if base_dir is not None:
                path = (Path(base_dir) / path).resolve()
            else:
                path = path.resolve()
        path_str = str(path)
        print("[Line] Reading line xs for", spec.species, "@", path_str)

        # Read npz, HDF5 or zarr
        if path_str.endswith(".npz"):
            entry = _load_line_npz(index, path_str, wavelengths)
        elif path_str.endswith('.h5') or path_str.endswith('.hdf5'):
            entry = _load_line_h5(index, path_str, wavelengths)
        elif path_str.endswith('.zarr') or path_str.endswith('.zarr.zip'):
            if path_str.endswith('.zarr') and not path.exists():
                zip_fallback = Path(path_str + '.zip')
                if zip_fallback.exists():
                    path_str = str(zip_fallback)
                    print(f"[Line] .zarr directory not found; using {zip_fallback.name}")
            entry = _load_line_zarr(index, path_str, wavelengths)
        else:
            raise ValueError(f"Unsupported file format for {path_str}. Expected .npz, .h5, .hdf5, .zarr or .zarr.zip")
        entries.append(entry)

    # Same size for all species
    rectangularized_entries = _rectangularize_entries(entries)
    if not rectangularized_entries:
        reset_registry()
        return

    # Move to the device, float32 for the cross sections
    print(f"[Line] Transferring {len(rectangularized_entries)} species to device...")

    # Stack the species
    sigma_stacked = np.stack([entry.cross_sections for entry in rectangularized_entries], axis=0)
    _LINE_SIGMA_CACHE = jnp.asarray(sigma_stacked, dtype=jnp.float32)

    temp_stacked = np.stack([entry.temperatures for entry in rectangularized_entries], axis=0)
    _LINE_TEMPERATURE_CACHE = jnp.asarray(temp_stacked, dtype=jnp.float64)

    _LINE_WAVELENGTH_CACHE = jnp.asarray(rectangularized_entries[0].wavelengths, dtype=jnp.float64)
    _LINE_PRESSURE_CACHE = jnp.asarray(rectangularized_entries[0].pressures, dtype=jnp.float64)

    # log10 grids for the interpolation
    _LINE_LOG10_PRESSURE_CACHE = jnp.log10(_LINE_PRESSURE_CACHE)
    _LINE_LOG10_TEMPERATURE_CACHE = jnp.log10(_LINE_TEMPERATURE_CACHE)

    print(f"[Line] Cross section cache: {_LINE_SIGMA_CACHE.shape} (dtype: {_LINE_SIGMA_CACHE.dtype})")
    print(f"[Line] Temperature cache: {_LINE_TEMPERATURE_CACHE.shape} (dtype: {_LINE_TEMPERATURE_CACHE.dtype})")
    print(f"[Line] Cached log10(P) and log10(T) grids for efficient interpolation")

    # Memory use
    sigma_mb = _LINE_SIGMA_CACHE.size * _LINE_SIGMA_CACHE.itemsize / 1024**2
    temp_mb = _LINE_TEMPERATURE_CACHE.size * _LINE_TEMPERATURE_CACHE.itemsize / 1024**2
    wl_mb = _LINE_WAVELENGTH_CACHE.size * _LINE_WAVELENGTH_CACHE.itemsize / 1024**2
    p_mb = _LINE_PRESSURE_CACHE.size * _LINE_PRESSURE_CACHE.itemsize / 1024**2
    total_mb = sigma_mb + temp_mb + wl_mb + p_mb
    print(
        f"[Line] Estimated device memory: {total_mb:.1f} MB (σ: {sigma_mb:.1f} MB, T: {temp_mb:.2f} MB, "
        f"λ: {wl_mb:.2f} MB, P: {p_mb:.2f} MB)"
    )

    # Species names
    _LINE_SPECIES_NAMES = tuple(entry.name for entry in rectangularized_entries)

    del rectangularized_entries, entries, sigma_stacked, temp_stacked
    print(f"[Line] Freed NumPy temporary arrays from CPU memory")

    _clear_cache()
@lru_cache(None)
def line_species_names() -> Tuple[str, ...]:
    if not _LINE_SPECIES_NAMES:
        raise RuntimeError("Line registry empty; call build_opacities() first.")
    return _LINE_SPECIES_NAMES


@lru_cache(None)
def line_runtime_species_order() -> Tuple[str, ...]:
    return line_species_names()


@lru_cache(None)
def line_master_wavelength() -> jnp.ndarray:
    if _LINE_WAVELENGTH_CACHE is None:
        raise RuntimeError("Line registry empty; call build_opacities() first.")
    return _LINE_WAVELENGTH_CACHE


@lru_cache(None)
def line_pressure_grid() -> jnp.ndarray:
    if _LINE_PRESSURE_CACHE is None:
        raise RuntimeError("Line registry empty; call build_opacities() first.")
    return _LINE_PRESSURE_CACHE


@lru_cache(None)
def line_temperature_grids() -> jnp.ndarray:
    if _LINE_TEMPERATURE_CACHE is None:
        raise RuntimeError("Line temperature grids not built; call build_opacities() first.")
    return _LINE_TEMPERATURE_CACHE


@lru_cache(None)
def line_temperature_grid() -> jnp.ndarray:
    return line_temperature_grids()[0]


@lru_cache(None)
def line_sigma_cube() -> jnp.ndarray:
    if _LINE_SIGMA_CACHE is None:
        raise RuntimeError("Line σ cube not built; call build_opacities() first.")
    return _LINE_SIGMA_CACHE


@lru_cache(None)
def line_log10_pressure_grid() -> jnp.ndarray:
    if _LINE_LOG10_PRESSURE_CACHE is None:
        raise RuntimeError("Line log10(P) grid not built; call build_opacities() first.")
    return _LINE_LOG10_PRESSURE_CACHE


@lru_cache(None)
def line_log10_temperature_grids() -> jnp.ndarray:
    if _LINE_LOG10_TEMPERATURE_CACHE is None:
        raise RuntimeError("Line log10(T) grids not built; call build_opacities() first.")
    return _LINE_LOG10_TEMPERATURE_CACHE


def runtime_cache() -> dict:
    """Arrays used by the forward model."""
    if not has_line_data():
        return {}
    return {
        "line_sigma_cube": line_sigma_cube(),
        "line_log10_pressure_grid": line_log10_pressure_grid(),
        "line_log10_temperature_grids": line_log10_temperature_grids(),
    }
