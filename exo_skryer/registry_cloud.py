"""Load the cloud refractive index or optics tables."""

from typing import Dict, NamedTuple
from pathlib import Path
import numpy as np
import jax.numpy as jnp


__all__ = [
    "runtime_cache",
    "compute_kk_grid_cache",
    "get_or_create_kk_cache",
    "clear_kk_cache",
    "get_kk_cache_stats",
    "set_cloud_nk_data",
    "get_cloud_nk_data",
    "clear_cloud_nk_data",
    "has_cloud_nk_data",
    "cloud_nk_wavelength",
    "cloud_nk_n",
    "cloud_nk_k",
    "load_cloud_nk_data",
    "CLOUD_OPTICS_CACHE",
    "has_cloud_optics_data",
    "clear_cloud_optics_data",
    "read_cloud_optics_grid",
    "load_cloud_optics_grid",
]


class KKGridCache(NamedTuple):
    """Wavenumber grid and trapezoid weights for the Kramers-Kronig relation."""
    nu: jnp.ndarray            # [cm-1]
    trap_weights: jnp.ndarray


# Grid caches, by array id
_KK_GRID_REGISTRY: Dict[int, KKGridCache] = {}


def compute_kk_grid_cache(nu: jnp.ndarray) -> KKGridCache:
    """Trapezoid weights for a wavenumber grid [cm-1], strictly increasing."""
    nu_np = np.asarray(nu, dtype=np.float64)

    # Trapezoid weights
    dnu = nu_np[1:] - nu_np[:-1]
    trap_weights_np = np.zeros(len(nu_np), dtype=np.float64)
    trap_weights_np[:-1] += 0.5 * dnu
    trap_weights_np[1:] += 0.5 * dnu

    nu_jax = jnp.asarray(nu_np, dtype=jnp.float64)
    trap_weights_jax = jnp.asarray(trap_weights_np, dtype=jnp.float64)

    return KKGridCache(
        nu=nu_jax,
        trap_weights=trap_weights_jax,
    )


def get_or_create_kk_cache(nu: jnp.ndarray) -> KKGridCache:
    """Cached weights for this wavenumber grid, calculated if new."""
    nu_id = id(nu)

    if nu_id not in _KK_GRID_REGISTRY:
        _KK_GRID_REGISTRY[nu_id] = compute_kk_grid_cache(nu)

    return _KK_GRID_REGISTRY[nu_id]


def clear_kk_cache() -> None:
    """Clear the Kramers-Kronig cache."""
    global _KK_GRID_REGISTRY
    _KK_GRID_REGISTRY.clear()


def get_kk_cache_stats() -> dict:
    """Number of cached grids, their ids and memory use [MB]."""
    # Memory of all grids
    num_grids = len(_KK_GRID_REGISTRY)

    memory_mb = 0.0
    if num_grids > 0:
        for cache in _KK_GRID_REGISTRY.values():
            N = len(cache.nu)
            memory_mb += (N + N) * 8 / 1024**2

    return {
        'num_cached_grids': num_grids,
        'cache_ids': list(_KK_GRID_REGISTRY.keys()),
        'memory_estimate_mb': round(memory_mb, 2),
    }


# Refractive index of the cloud
_CLOUD_NK_DATA: Dict[str, jnp.ndarray] = {}


def set_cloud_nk_data(wl: jnp.ndarray, n: jnp.ndarray, k: jnp.ndarray) -> None:
    """Store the refractive index (n, k) on the model wavelength grid [um]."""
    global _CLOUD_NK_DATA
    _CLOUD_NK_DATA['wl'] = jnp.asarray(wl)
    _CLOUD_NK_DATA['n'] = jnp.asarray(n)
    _CLOUD_NK_DATA['k'] = jnp.asarray(k)


def get_cloud_nk_data() -> Dict[str, jnp.ndarray]:
    """Refractive index data: wl [um], n, k and the conducting flag."""
    if not _CLOUD_NK_DATA:
        raise RuntimeError(
            "No cloud n,k data has been loaded. "
            "Call set_cloud_nk_data(wl, n, k) before using cached cloud n,k."
        )
    return _CLOUD_NK_DATA


def clear_cloud_nk_data() -> None:
    """Clear the refractive index data."""
    global _CLOUD_NK_DATA
    _CLOUD_NK_DATA.clear()


def has_cloud_nk_data() -> bool:
    """True if the refractive index is loaded."""
    return bool(_CLOUD_NK_DATA)


def cloud_nk_wavelength() -> jnp.ndarray:
    return get_cloud_nk_data()["wl"]


def cloud_nk_n() -> jnp.ndarray:
    return get_cloud_nk_data()["n"]


def cloud_nk_k() -> jnp.ndarray:
    return get_cloud_nk_data()["k"]


def load_cloud_nk_data(path: str | Path, wl_master: np.ndarray) -> None:
    """Read a refractive index table, interpolate it to wl_master and store it."""
    n_i, k_i, conducting = read_cloud_nk(path, wl_master)
    set_cloud_nk_data(jnp.asarray(np.asarray(wl_master, dtype=np.float64)), jnp.asarray(n_i), jnp.asarray(k_i))
    _CLOUD_NK_DATA["conducting"] = jnp.asarray(1 if conducting else 0, dtype=jnp.int32)


def read_cloud_nk(path: str | Path, wl_master: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read a refractive index table and interpolate it to wl_master [um], returns n, k, conducting.

    First line: number of wavelengths and conducting flag (.True. or .False.), then columns wl [um], n, k.

    - below the table: constant n, k
    - above the table: log-log extrapolation from 0.7 wl_max if conducting, else constant n and k ~ 1/wl
    """
    # Header: number of wavelengths and if the material conducts
    resolved = Path(path).expanduser().resolve()

    with resolved.open("r", encoding="utf-8") as f:
        header = f.readline().strip()

    parts = header.split()
    if len(parts) < 2:
        raise ValueError(
            f"Cloud n,k file {resolved} first line must be '<nwl> <.True./.False.>', got: {header!r}"
        )

    try:
        nwl_header = int(parts[0])
    except ValueError as e:
        raise ValueError(f"Cloud n,k file {resolved} invalid nwl in first line: {header!r}") from e

    cond_token = parts[1].strip().lower()
    if cond_token in (".true.", "true", "t", "1"):
        conducting = True
    elif cond_token in (".false.", "false", "f", "0"):
        conducting = False
    else:
        raise ValueError(
            f"Cloud n,k file {resolved} invalid conducting flag in first line: {header!r}"
        )

    # Read the table
    data = np.loadtxt(resolved, comments="#", skiprows=1)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"Cloud n,k file {resolved} must have at least 3 columns (wl, n, k).")

    wl = np.asarray(data[:, 0], dtype=np.float64)
    n = np.asarray(data[:, 1], dtype=np.float64)
    k = np.asarray(data[:, 2], dtype=np.float64)

    if nwl_header != wl.size:
        print(f"[warn] cloud nk header nwl={nwl_header} but read {wl.size} rows from {resolved}")

    # Sort in wavelength
    if not np.all(np.diff(wl) > 0):
        order = np.argsort(wl)
        wl = wl[order]
        n = n[order]
        k = k[order]

    # Average rows with the same wavelength
    wl, inv = np.unique(wl, return_inverse=True)
    if wl.size != n.size:
        counts = np.bincount(inv)
        n = np.bincount(inv, weights=n) / counts
        k = np.bincount(inv, weights=k) / counts

    # Model grid must increase
    wl_master = np.asarray(wl_master, dtype=np.float64)
    if wl_master.ndim != 1 or not np.all(np.diff(wl_master) > 0):
        raise ValueError("wl_master must be a 1D strictly-increasing wavelength grid.")

    # Range of the table
    nwl = wl.size
    wl_min = wl[0]
    wl_max = wl[-1]

    # Points below, inside and above the table
    n_i = np.empty_like(wl_master, dtype=np.float64)
    k_i = np.empty_like(wl_master, dtype=np.float64)

    mask_low = wl_master < wl_min
    mask_high = wl_master > wl_max
    mask_mid = ~(mask_low | mask_high)

    # Below the table
    if np.any(mask_low):
        n_i[mask_low] = n[0]
        k_i[mask_low] = k[0]

    # Inside the table
    if np.any(mask_mid):
        xlog = np.log10(wl)
        nlog = np.log10(np.maximum(n, 1e-99))
        klog = np.log10(np.maximum(k, 1e-99))  # some tables have k = 0
        x_m = np.log10(wl_master[mask_mid])
        # Monotone cubic (PCHIP) in log-log
        from scipy.interpolate import PchipInterpolator
        n_i[mask_mid] = 10.0 ** PchipInterpolator(xlog, nlog)(x_m)
        k_i[mask_mid] = 10.0 ** PchipInterpolator(xlog, klog)(x_m)

    # Above the table
    if np.any(mask_high):
        x = wl_master[mask_high]
        if not conducting:
            # Constant n, k ~ 1/wl
            n_i[mask_high] = n[-1]
            k_i[mask_high] = k[-1] * (wl_max / x)
        else:
            wl_ex = 0.7 * wl_max
            iwl_ex = np.searchsorted(wl, wl_ex, side="right") - 1
            # At least 3 points from the end
            if (iwl_ex > nwl - 4) or (iwl_ex < 0):
                iwl_ex = nwl - 4
            fac = np.log10(x / wl_max) / np.log10(wl[iwl_ex] / wl_max)
            n_i[mask_high] = 10.0 ** (np.log10(n[-1]) + fac * np.log10(n[iwl_ex] / n[-1]))
            k_i[mask_high] = 10.0 ** (np.log10(k[-1]) + fac * np.log10(k[iwl_ex] / k[-1]))

    # Keep positive
    n_i = np.maximum(n_i, 1e-99)
    k_i = np.maximum(k_i, 1e-99)

    return n_i, k_i, conducting


# Cloud optics table, averaged over the size distribution
CLOUD_OPTICS_CACHE = (
    "cloud_optics_log10_r_g",   # (nr,) log10 median radius [um]
    "cloud_optics_sigma_g",     # (ns,) geometric standard deviation
    "cloud_optics_table",       # (3, nr, ns, nwl_tab) log10(C_ext/<V>), log10(C_sca/<V>) [cm-1], g
    "cloud_optics_wl_idx",      # (nwl,) left table index
    "cloud_optics_wl_w",        # (nwl,) linear weight in log wavelength
    "cloud_optics_log10_wl",    # (nwl_tab,) log10 table wavelength [um]
    "cloud_optics_wl_herm",     # (4, nwl) cubic Hermite weights in log wavelength
)

_CLOUD_OPTICS_DATA: Dict[str, jnp.ndarray] = {}

_OPTICS_LOG_FLOOR = 1e-300


def has_cloud_optics_data() -> bool:
    """True if a cloud optics table is loaded."""
    return bool(_CLOUD_OPTICS_DATA)


def clear_cloud_optics_data() -> None:
    """Clear the cloud optics table."""
    _CLOUD_OPTICS_DATA.clear()


def read_cloud_optics_grid(path: str | Path, wl_master: np.ndarray) -> Dict[str, np.ndarray]:
    """Read a cloud optics table (.h5 or .zarr.zip), with weights for the model wavelength grid.

    Datasets: r_g_micron (nr,), sigma_g (ns,), wavelength_micron (nwl_tab,),
    c_ext_cm2, c_sca_cm2 and asymmetry_parameter (nr, ns, nwl_tab), mean_particle_volume_cm3 (nr, ns).

    Cross sections are divided by the mean particle volume, k_ext = q_c C_ext / (rho_d <V>).
    A .zarr.zip next to the .h5 file is used if it exists. Edge values are used outside the table.
    """
    # Use the zarr version if there is one
    resolved = Path(path).expanduser().resolve()
    if resolved.suffix.lower() in (".h5", ".hdf5"):
        zpath = resolved.with_name(resolved.stem + ".zarr.zip")
        if zpath.exists():
            print(f"[cloud_optics] using {zpath.name} (zarr version of {resolved.name})")
            resolved = zpath
    # Read the arrays
    keys = ("r_g_micron", "sigma_g", "wavelength_micron", "c_ext_cm2", "c_sca_cm2",
            "asymmetry_parameter", "mean_particle_volume_cm3")
    if resolved.name.endswith(".zarr.zip"):
        import zarr
        from zarr.storage import ZipStore
        grp = zarr.open_group(store=ZipStore(resolved, mode="r"), mode="r")
        arr = {k: np.asarray(grp[k][:], dtype=np.float64) for k in keys}
    else:
        import h5py
        with h5py.File(resolved, "r") as f:
            arr = {k: np.asarray(f[k][()], dtype=np.float64) for k in keys}
    r_g, sig, wl_tab = arr["r_g_micron"], arr["sigma_g"], arr["wavelength_micron"]
    c_ext, c_sca, g = arr["c_ext_cm2"], arr["c_sca_cm2"], arr["asymmetry_parameter"]
    vol = arr["mean_particle_volume_cm3"]

    # Check the sizes and axes
    nr, ns, nwl_tab = r_g.size, sig.size, wl_tab.size
    for name, arr in (("c_ext_cm2", c_ext), ("c_sca_cm2", c_sca), ("asymmetry_parameter", g)):
        if arr.shape != (nr, ns, nwl_tab):
            raise ValueError(f"{resolved}: {name} has shape {arr.shape}, expected {(nr, ns, nwl_tab)} "
                             "(r_g_micron, sigma_g, wavelength_micron).")
    if vol.shape != (nr, ns):
        raise ValueError(f"{resolved}: mean_particle_volume_cm3 has shape {vol.shape}, expected {(nr, ns)}.")
    for name, ax in (("r_g_micron", r_g), ("sigma_g", sig), ("wavelength_micron", wl_tab)):
        if ax.size < 2 or not np.all(np.diff(ax) > 0):
            raise ValueError(f"{resolved}: {name} must be strictly increasing with at least 2 points.")

    # Warn if the grid does not cover the model
    wl_master = np.asarray(wl_master, dtype=np.float64)
    if wl_master.min() < wl_tab[0] or wl_master.max() > wl_tab[-1]:
        print(f"[warn] cloud optics grid covers {wl_tab[0]:.3g}-{wl_tab[-1]:.3g} um but the model grid spans "
              f"{wl_master.min():.3g}-{wl_master.max():.3g} um; edge values are used outside.")

    # Cut the table to the model wavelengths, plus one point on each side for the PCHIP slopes
    lo = max(int(np.searchsorted(wl_tab, wl_master.min(), side="right")) - 2, 0)
    hi = min(int(np.searchsorted(wl_tab, wl_master.max(), side="left")) + 2, nwl_tab)
    hi = max(hi, lo + 2)
    wl_tab = wl_tab[lo:hi]
    sl = np.s_[:, :, lo:hi]

    # Interpolation weights in log wavelength
    x_tab = np.log10(wl_tab)
    x = np.clip(np.log10(wl_master), x_tab[0], x_tab[-1])
    idx = np.clip(np.searchsorted(x_tab, x, side="right") - 1, 0, x_tab.size - 2)
    w = (x - x_tab[idx]) / (x_tab[idx + 1] - x_tab[idx])
    from .aux_functions import hermite_weights
    idx_h, herm = hermite_weights(x_tab, x)
    assert np.array_equal(idx_h, idx)

    # Cross sections per particle volume, in log10
    table = np.stack([
        np.log10(np.maximum(c_ext[sl] / vol[:, :, None], _OPTICS_LOG_FLOOR)),
        np.log10(np.maximum(c_sca[sl] / vol[:, :, None], _OPTICS_LOG_FLOOR)),
        g[sl],
    ])
    return {
        "cloud_optics_log10_r_g": np.log10(r_g),
        "cloud_optics_sigma_g": sig,
        "cloud_optics_table": table,
        "cloud_optics_wl_idx": idx.astype(np.int32),
        "cloud_optics_wl_w": w,
        "cloud_optics_log10_wl": x_tab,
        "cloud_optics_wl_herm": herm,
    }


def load_cloud_optics_grid(path: str | Path, wl_master: np.ndarray) -> None:
    """Read a cloud optics table and move it to the device."""
    data = read_cloud_optics_grid(path, wl_master)
    _CLOUD_OPTICS_DATA.clear()
    _CLOUD_OPTICS_DATA.update({k: jnp.asarray(v) for k, v in data.items()})
    _, nr, ns, nwl_tab = data["cloud_optics_table"].shape
    r = 10.0 ** data["cloud_optics_log10_r_g"]
    s = data["cloud_optics_sigma_g"]
    print(f"[cloud_optics] {nr} r_g ({r[0]:.3g}-{r[-1]:.3g} um) x {ns} sigma_g ({s[0]:.3g}-{s[-1]:.3g}) "
          f"x {nwl_tab} wavelengths -> {len(data['cloud_optics_wl_idx'])} model wavelengths")


def runtime_cache() -> dict:
    """Arrays used by the forward model."""
    cache = dict(_CLOUD_OPTICS_DATA)
    if has_cloud_nk_data():
        cache["cloud_nk_n"] = cloud_nk_n()
        cache["cloud_nk_k"] = cloud_nk_k()
    return cache
