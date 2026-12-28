"""Load the opacity tables and set the model wavelength grid."""

from pathlib import Path
from typing import Optional
import numpy as np

from . import registry_line, registry_ck, registry_cia, registry_ray, registry_special, registry_cloud
# Used by the opacity kernels and analysis scripts
from .registry_line import (
    has_line_data,
    line_sigma_cube,
    line_species_names,
    line_log10_pressure_grid,
    line_log10_temperature_grids,
    line_runtime_species_order,
    load_line_registry,
    reset_registry as reset_line_registry,
)
from .registry_ck import (
    has_ck_data,
    ck_master_wavelength,
    ck_sigma_cube,
    ck_species_names,
    ck_log10_pressure_grid,
    ck_log10_temperature_grids,
    ck_runtime_species_order,
    ck_g_points,
    ck_g_weights,
    load_ck_registry,
    reset_registry as reset_ck_registry,
)
from .registry_cia import (
    has_cia_data,
    cia_sigma_cube,
    cia_species_names,
    cia_temperature_grids,
    cia_log10_temperature_grids,
    cia_runtime_species_order,
    load_cia_registry,
    reset_registry as reset_cia_registry,
)
from .registry_ray import (
    has_ray_data,
    load_ray_registry,
    reset_registry as reset_ray_registry,
)
from .registry_cloud import (
    has_cloud_nk_data,
    load_cloud_nk_data,
    clear_cloud_nk_data,
    load_cloud_optics_grid,
    clear_cloud_optics_data,
)
from .registry_special import (
    has_special_data,
    special_master_wavelength,
    hminus_temperature_grid,
    hminus_log10_temperature_grid,
    hminus_bf_log10_sigma_table,
    hminus_ff_log10_sigma_table,
    load_special_registry,
    reset_registry as reset_special_registry,
)

__all__ = [
    "build_opacities",
    "read_master_wl",
    "init_cut_master_wl",
    "master_wavelength",
    "master_wavelength_cut",
    "runtime_opacity_cache",
]

# Full and cut wavelength grids
_MASTER_WL: Optional[np.ndarray] = None
_MASTER_WL_CUT: Optional[np.ndarray] = None


def _load_wavelength_file(path: Path) -> np.ndarray:
    """Wavelengths [um] from a .npy or text file (one column, or the second of several)."""
    resolved = path.expanduser().resolve()
    if resolved.suffix == ".npy":
        return np.asarray(np.load(resolved), dtype=float)

    with resolved.open("r", encoding="utf-8") as handle:
        first = handle.readline().strip()

    # First line can be the number of wavelengths, a single integer
    n_expected = int(first) if first.isdigit() else None

    arr = np.loadtxt(resolved, comments="#", skiprows=0 if n_expected is None else 1, ndmin=2)

    # One column, or the second of several
    lam = np.asarray(arr[:, 0 if arr.shape[1] == 1 else 1], dtype=float)

    if n_expected is not None and lam.shape[0] != n_expected:
        raise ValueError(
            f"Wavelength file {resolved}: the first line gives {n_expected} wavelengths, but {lam.shape[0]} follow. "
            "If the first line is a wavelength, write it with a decimal point."
        )

    return lam


def read_master_wl(cfg, obs, exp_dir: Optional[Path] = None) -> np.ndarray:
    """Full master wavelength grid [um], from opac.wl_master or the observed wavelengths."""
    # Already loaded
    global _MASTER_WL
    if _MASTER_WL is not None:
        return _MASTER_WL

    opac_cfg = getattr(cfg, "opac", None)
    lam_master = getattr(opac_cfg, "wl_master", None) if opac_cfg is not None else None
    master: Optional[np.ndarray] = None

    # From a file or the YAML
    if lam_master is not None:
        if isinstance(lam_master, str):
            path = Path(lam_master)
            if not path.is_absolute():
                if exp_dir is None:
                    raise ValueError(
                        "cfg.opac.wl_master is a relative path but exp_dir was not provided."
                        " Provide exp_dir or use an absolute path."
                    )
                path = (exp_dir / path).resolve()
            print(f"[master_wl] loading wl_master from file: {path}")
            master = _load_wavelength_file(path)
        else:
            print("[master_wl] using wl_master array from YAML")
            master = np.asarray(lam_master, dtype=float)

    # Otherwise the wavelengths of the data
    if master is None:
        if "wl" not in obs:
            raise KeyError(
                "Could not determine master wavelength grid: cfg.opac.wl_master not set and obs['wl'] missing."
            )
        print("[master_wl] using obs['wl'] as master grid")
        master = np.asarray(obs["wl"], dtype=float)

    # Check the grid
    if master.ndim != 1:
        raise ValueError(f"Master wavelength grid must be 1D, got shape {master.shape}.")
    if not np.all(np.isfinite(master)):
        raise ValueError("Master wavelength grid contains non-finite values.")
    if not np.all(np.diff(master) > 0):
        raise ValueError("Master wavelength grid must be strictly increasing.")

    _MASTER_WL = master
    return _MASTER_WL


def init_cut_master_wl(obs, lam_master: Optional[np.ndarray] = None, full_grid=False) -> np.ndarray:
    """Master wavelength grid [um] cut to the observed bins, or all of it with full_grid."""
    global _MASTER_WL_CUT
    if _MASTER_WL_CUT is not None:
        return _MASTER_WL_CUT

    # Default is the master grid
    if lam_master is None:
        if _MASTER_WL is None:
            raise RuntimeError("Full master wavelength grid not initialised; call read_master_wl() first.")
        lam_master = _MASTER_WL

    # Edges of each bin
    lam_array = np.asarray(lam_master, dtype=float)
    wl_obs = np.asarray(obs["wl"], dtype=float)
    dwl_obs = np.asarray(obs["dwl"], dtype=float)
    # Half width of the instrument response of each bin
    from .registry_bandpass import response_half_widths
    half = response_half_widths(wl_obs, dwl_obs, obs.get("response_mode"))
    left_edges = wl_obs - half
    right_edges = wl_obs + half

    # Keep the full grid, or only the wavelengths of the bins
    if full_grid:
        mask = np.ones_like(lam_array, dtype=bool)
        print(f"[info] doing full master wavelength grid calculation")
    else:
        mask = np.any(
            (lam_array[None, :] >= left_edges[:, None]) & (lam_array[None, :] <= right_edges[:, None]),
            axis=0,
        )
    if not np.any(mask):
        raise ValueError("No master wavelengths lie within any observation bins.")

    _MASTER_WL_CUT = lam_array[mask]
    return _MASTER_WL_CUT


def _set_master_wavelength_cut(lam: np.ndarray) -> np.ndarray:
    global _MASTER_WL_CUT
    _MASTER_WL_CUT = lam
    return lam


def master_wavelength() -> np.ndarray:
    """Full master wavelength grid [um]."""
    if _MASTER_WL is None:
        raise RuntimeError("Master wavelength grid not initialised; call read_master_wl() first.")
    return _MASTER_WL


def master_wavelength_cut() -> np.ndarray:
    """Cut master wavelength grid [um], the model grid."""
    if _MASTER_WL_CUT is None:
        raise RuntimeError(
            "Cut master wavelength grid not initialised; call build_opacities() or init_cut_master_wl()."
        )
    return _MASTER_WL_CUT


def build_opacities(cfg, obs, exp_dir: Optional[Path] = None):
    """Load all opacity tables in the config, on the cut master wavelength grid."""
    global _MASTER_WL, _MASTER_WL_CUT

    # Reset the registries and wavelength grids
    _MASTER_WL = None
    _MASTER_WL_CUT = None
    reset_line_registry()
    reset_ck_registry()
    reset_cia_registry()
    reset_ray_registry()
    reset_special_registry()
    clear_cloud_nk_data()
    clear_cloud_optics_data()

    # Wavelength grids
    lam_master_full = read_master_wl(cfg, obs, exp_dir=exp_dir)
    lam_master_cut = init_cut_master_wl(obs, lam_master_full, full_grid=cfg.opac.full_grid)

    opac_cfg = getattr(cfg, "opac", None)

    use_ck = cfg.opac.ck

    # Line opacity: correlated-k or opacity sampling
    if use_ck:
        print("[info] Using correlated-k (c-k) opacities")
        ck_species = getattr(opac_cfg, "line", None) if opac_cfg is not None else None
        if ck_species is not None and ck_species not in (None, "None", "none", True, False):
            load_ck_registry(cfg, obs, lam_master=lam_master_cut, base_dir=exp_dir)

        if not has_ck_data():
            raise RuntimeError(
                "cfg.opac.ck is enabled but no correlated-k tables were loaded. "
                "Check cfg.opac.line and ensure it lists at least one .h5/.hdf5/.npz k-table."
            )

        # k-tables cannot be interpolated in wavelength: the model grid is the k-table grid
        lam_master_cut = _set_master_wavelength_cut(np.asarray(ck_master_wavelength(), dtype=float))
    else:
        print("[info] Using opacity sampling (os) opacities")
        if opac_cfg is not None and getattr(opac_cfg, "line", None) not in (None, "None", "none"):
            load_line_registry(cfg, obs, lam_master=lam_master_cut, base_dir=exp_dir)

    # CIA and Rayleigh opacity
    if opac_cfg is not None and getattr(opac_cfg, "cia", None) not in (None, "None", "none"):
        load_cia_registry(cfg, obs, lam_master=lam_master_cut, base_dir=exp_dir)
    if opac_cfg is not None and getattr(opac_cfg, "ray", None) not in (None, "None", "none"):
        load_ray_registry(cfg, obs, lam_master=lam_master_cut)
    # H- opacity
    load_special_registry(cfg, obs, lam_master=lam_master_cut, base_dir=exp_dir)

    # Refractive index or optics grid of the cloud
    cloud_cfg = getattr(opac_cfg, "cloud", None) if opac_cfg is not None else None
    if cloud_cfg not in (None, "None", "none"):
        entry = cloud_cfg[0] if isinstance(cloud_cfg, list) else cloud_cfg
        path = getattr(entry, "path", None)
        if path is not None:
            path = Path(path)
            if not path.is_absolute():
                if exp_dir is None:
                    raise ValueError("cfg.opac.cloud path is relative but exp_dir was not provided.")
                path = (exp_dir / path).resolve()
            if path.suffix.lower() in (".h5", ".hdf5") or path.name.endswith(".zarr.zip"):
                # Size-averaged optics grid (opac_cloud: optics_grid)
                print(f"[cloud_optics] loading optics grid from file: {path}")
                load_cloud_optics_grid(path, wl_master=lam_master_cut)
            else:
                print(f"[cloud_nk] loading n,k from file: {path}")
                load_cloud_nk_data(path, wl_master=lam_master_cut)


def runtime_opacity_cache() -> dict:
    """Arrays of all loaded opacity tables, for the forward model."""
    from . import profile_io

    cache: dict = {}
    for registry in (registry_ck, registry_line, registry_cia, registry_ray, registry_cloud, registry_special,
                     profile_io):
        cache.update(registry.runtime_cache())
    return cache
