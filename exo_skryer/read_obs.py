"""Read the observational data."""

from pathlib import Path
from typing import Any, Optional
import numpy as np

__all__ = ['resolve_obs_path', 'read_obs_data', 'attach_obs_covariance']


def _is_missing_obs_path(value: Any) -> bool:
    """True if the path is not set."""
    if value is None:
        return True
    return str(value).strip().lower() in {"", "none", "null", "~"}


def resolve_obs_path(cfg: Any) -> Any:
    """Path of the data (data.obs), or {"east", "west"} for separate limb spectra (data.obs_east, data.obs_west)."""
    # Single spectrum
    data_cfg = getattr(cfg, "data", None)
    rel_obs_path: Optional[str] = None

    if data_cfg is not None:
        rel_obs_path = getattr(data_cfg, "obs", None)

    # Spectra of the two limbs, both are needed
    obs_east = getattr(data_cfg, "obs_east", None) if data_cfg is not None else None
    obs_west = getattr(data_cfg, "obs_west", None) if data_cfg is not None else None
    has_east = not _is_missing_obs_path(obs_east)
    has_west = not _is_missing_obs_path(obs_west)
    if has_east or has_west:
        if not has_east or not has_west:
            raise ValueError(
                "When using separate limb spectra, both cfg.data.obs_east and "
                "cfg.data.obs_west must be set."
            )
        return {"east": obs_east, "west": obs_west}

    if _is_missing_obs_path(rel_obs_path):
        raise ValueError(
            "No observational data path found. Set cfg.data.obs in the YAML config."
        )

    return rel_obs_path


def _load_columns(path: str) -> np.ndarray:
    """Read the columns of a text file as strings."""

    raw = np.genfromtxt(path, dtype=str, comments="#", autostrip=True)
    if raw.ndim == 1:
        raw = raw[None, :]

    return raw


def _resolve_path(path, base_dir=None) -> Path:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        if base_dir is not None:
            path_obj = (Path(base_dir) / path_obj).resolve()
        else:
            path_obj = path_obj.resolve()
    return path_obj


def _read_single_obs_data(path, base_dir=None):
    # Read the file
    path_obj = _resolve_path(path, base_dir=base_dir)
    print(f"[info] Reading observational data from: {path_obj}")

    raw = _load_columns(path_obj)
    if raw.shape[1] < 4:
        raise ValueError(f"[error] Observational file '{path}' must have at least four columns (wl,dwl,y,dy).")

    # Number of numeric columns, 4 or 5
    max_numeric = min(raw.shape[1], 5)
    floats = None
    for ncols in range(max_numeric, 3, -1):
        try:
            floats = raw[:, :ncols].astype(float)
            numeric_cols = ncols
            break
        except ValueError:
            continue
    if floats is None:
        raise ValueError(f"[error] Could not parse numeric columns from '{path}'.")

    # Wavelength, half width, depth or flux, and error
    wl = floats[:, 0]
    dwl = floats[:, 1]
    y = floats[:, 2]
    dy_plus = floats[:, 3]
    # Use the larger error if they are different
    if numeric_cols >= 5:
        dy_minus = floats[:, 4]
        dy_sym = np.maximum(dy_plus, dy_minus)
    else:
        dy_minus = dy_plus.copy()
        dy_sym = dy_plus.copy()
    # Response function of each bin
    if raw.shape[1] > numeric_cols:
        response_mode = raw[:, numeric_cols]
        print('[info] Using custom wavelength convolution functions for each band')
    else:
        response_mode = np.full(wl.shape, "boxcar", dtype="<U16")
        print('[info] All bands have been defaulted to boxcar convolution')

    # Offset group of each bin
    offset_group_col = numeric_cols + 1
    if raw.shape[1] > offset_group_col:
        offset_group = raw[:, offset_group_col].astype("<U32")
        unique_groups = np.unique(offset_group)
        print(f'[info] Found {len(unique_groups)} offset groups: {unique_groups.tolist()}')
        for grp in unique_groups:
            mask = offset_group == grp
            wl_min, wl_max = wl[mask].min(), wl[mask].max()
            n_pts = mask.sum()
            print(f'[info]   -> {grp}: {wl_min:.4f} - {wl_max:.4f} um ({n_pts} points)')
        print('[info] Define offset_<group> parameters in YAML to fit instrument offsets')
    else:
        offset_group = np.full(wl.shape, "__no_offset__", dtype="<U32")

    # Index of the group of each bin
    unique_groups, offset_group_idx = np.unique(offset_group, return_inverse=True)
    return {
        "wl": wl,
        "dwl": dwl,
        "y": y,
        "dy": dy_sym,
        "response_mode": response_mode,
        "offset_group": offset_group,
        "offset_group_idx": offset_group_idx,
        "offset_group_names": unique_groups,
    }


def _combine_limb_obs(east_obs: dict, west_obs: dict) -> dict:
    """Join the evening and morning spectra."""
    y = np.concatenate([east_obs["y"], west_obs["y"]])
    dy = np.concatenate([east_obs["dy"], west_obs["dy"]])
    wl = np.concatenate([east_obs["wl"], west_obs["wl"]])
    dwl = np.concatenate([east_obs["dwl"], west_obs["dwl"]])
    response_mode = np.concatenate([east_obs["response_mode"], west_obs["response_mode"]])
    offset_group = np.concatenate([east_obs["offset_group"], west_obs["offset_group"]]).astype("<U32")
    unique_groups, offset_group_idx = np.unique(offset_group, return_inverse=True)

    # Slices of each limb in the joined arrays
    n_east = east_obs["y"].shape[0]
    n_west = west_obs["y"].shape[0]

    # Joined data, and the data of each limb
    return {
        "wl": wl,
        "dwl": dwl,
        "y": y,
        "dy": dy,
        "response_mode": response_mode,
        "offset_group": offset_group,
        "offset_group_idx": offset_group_idx,
        "offset_group_names": unique_groups,
        "has_limb_observations": True,
        "wl_east": east_obs["wl"],
        "dwl_east": east_obs["dwl"],
        "y_east": east_obs["y"],
        "dy_east": east_obs["dy"],
        "response_mode_east": east_obs["response_mode"],
        "offset_group_east": east_obs["offset_group"],
        "wl_west": west_obs["wl"],
        "dwl_west": west_obs["dwl"],
        "y_west": west_obs["y"],
        "dy_west": west_obs["dy"],
        "response_mode_west": west_obs["response_mode"],
        "offset_group_west": west_obs["offset_group"],
        "east_slice": slice(0, n_east),
        "west_slice": slice(n_east, n_east + n_west),
    }


def read_obs_data(path, base_dir=None):
    """Read the observational data.

    Columns: wl [um], dwl (half width) [um], y, dy, optional lower dy, optional response mode, optional offset group.

    Parameters
    ----------
    path : str or dict
        Path to the data, or {"east", "west"} paths.
    base_dir : path, optional
        Folder of relative paths.

    Returns
    -------
    dict
        wl, dwl, y, dy, response_mode, offset_group, offset_group_idx, offset_group_names and has_limb_observations.
    """

    # Two limbs
    if isinstance(path, dict):
        if set(path.keys()) >= {"east", "west"}:
            east_obs = _read_single_obs_data(path["east"], base_dir=base_dir)
            west_obs = _read_single_obs_data(path["west"], base_dir=base_dir)
            print(
                f"[info] Using separate limb observations: east={len(east_obs['y'])} bins, "
                f"west={len(west_obs['y'])} bins"
            )
            return _combine_limb_obs(east_obs, west_obs)
        raise ValueError("Observational dict specs must contain 'east' and 'west' keys.")

    # One spectrum
    obs_dict = _read_single_obs_data(path, base_dir=base_dir)
    obs_dict["has_limb_observations"] = False
    return obs_dict


def _load_covariance(path_obj: Path) -> np.ndarray:
    if path_obj.suffix == ".npy":
        return np.load(path_obj)
    if path_obj.suffix in (".fits", ".fit"):
        from astropy.io import fits
        with fits.open(path_obj) as hdul:
            for hdu in hdul:
                if (
                    hdu.data is not None
                    and getattr(hdu.data, "ndim", 0) == 2
                    and hdu.data.shape[0] == hdu.data.shape[1]
                ):
                    return np.asarray(hdu.data, dtype=np.float64)
        raise ValueError(f"[error] No square image extension in '{path_obj}'.")
    return np.loadtxt(path_obj, comments="#")


def attach_obs_covariance(obs: dict, path, base_dir=None) -> dict:
    """Add the covariance matrix (data.obs_cov) to obs.

    C is (N, N) in the order of the data (east then west for limbs), in data units squared, from .npy, FITS or text.
    Independent blocks are diagonalised, C = V diag(lam) V^T. obs["dy"] becomes sqrt(diag C), the uncertainty of the
    data file is kept as obs["dy_file"].
    """
    from scipy.sparse.csgraph import connected_components

    # Read the covariance matrix and check it
    if _is_missing_obs_path(path):
        return obs
    path_obj = _resolve_path(path, base_dir=base_dir)
    print(f"[info] Reading data covariance from: {path_obj}")
    C = np.asarray(_load_covariance(path_obj), dtype=np.float64)
    n = len(obs["y"])
    if C.shape != (n, n):
        raise ValueError(f"[error] Covariance '{path}' has shape {C.shape}; the data have {n} points.")
    if not np.all(np.isfinite(C)):
        raise ValueError(f"[error] Covariance '{path}' has non-finite entries.")
    scale = np.max(np.abs(C))
    if np.max(np.abs(C - C.T)) > 1e-10 * scale:
        raise ValueError(f"[error] Covariance '{path}' is not symmetric.")
    C = 0.5 * (C + C.T)
    if np.any(np.diag(C) <= 0.0):
        raise ValueError(f"[error] Covariance '{path}' has non-positive variances on the diagonal.")

    # Eigenvalues of each independent block
    n_blocks, label = connected_components(C != 0.0, directed=False)
    V = np.zeros_like(C)
    lam = np.empty(n)
    for b in range(n_blocks):
        idx = np.flatnonzero(label == b)
        w, v = np.linalg.eigh(C[np.ix_(idx, idx)])
        if w.min() <= 0.0:
            raise ValueError(f"[error] Covariance '{path}' is not positive definite (block of points {idx.tolist()}).")
        V[np.ix_(idx, idx)] = v
        lam[idx] = w

    # Compare with the errors in the data file
    dy_cov = np.sqrt(np.diag(C))
    ratio = dy_cov / np.asarray(obs["dy"], dtype=np.float64)
    corr = C / np.outer(dy_cov, dy_cov)
    np.fill_diagonal(corr, 0.0)
    sizes = np.bincount(label)
    print(f"[info]   -> {n} points in {n_blocks} independent blocks (largest {sizes.max()}); "
          f"max |correlation| {np.max(np.abs(corr)):.3f}; eigenvalues {lam.min():.3e} - {lam.max():.3e}")
    print(f"[info]   -> sqrt(diag C) / file uncertainty: median {np.median(ratio):.3f}, "
          f"range {ratio.min():.3f} - {ratio.max():.3f}; the likelihood uses the covariance")

    # Errors from the covariance
    obs["dy_file"] = np.asarray(obs["dy"], dtype=np.float64)
    obs["dy"] = dy_cov
    if obs.get("has_limb_observations", False):
        obs["dy_east"] = dy_cov[obs["east_slice"]]
        obs["dy_west"] = dy_cov[obs["west_slice"]]
    obs["cov"] = C
    obs["cov_V"] = V
    obs["cov_lam"] = lam
    obs["cov_block"] = label
    return obs
