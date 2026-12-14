#!/usr/bin/env python3
"""
plot_model_band.py — plot median model and 95% credible band using the same
forward model as the retrieval, built via build_forward_model(cfg, obs).

Expected layout (experiment directory):
  - config.yaml           (YAML configuration)
  - posterior.nc          (ArviZ InferenceData with posterior group)
  - observed_data.csv     (optional; lam_um,dlam_um,depth,depth_sigma)

Source layout:
  - ../../exo_skryer/build_model.py with:
        def build_forward_model(cfg, obs, return_highres=False) -> predict_fn
  - ../../exo_skryer/build_opacities.py with:
        def build_opacities(cfg, obs, exp_dir)
        def master_wavelength_cut()
  - ../../exo_skryer/instru_bandpass.py with:
        def load_bandpass_registry(obs, full_grid, cut_grid)

Outputs (in experiment directory):
  - model_band.png / model_band.pdf
  - model_band_quantiles.npz (depth_p02_5, depth_p50, depth_p97_5, lam, dlam)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import arviz as az
from types import SimpleNamespace


# ---------------- YAML / cfg helpers ----------------


def _to_ns(x):
    if isinstance(x, list):
        return [_to_ns(v) for v in x]
    if isinstance(x, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in x.items()})
    return x


def _read_cfg(path: Path):
    with path.open("r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    return _to_ns(y)


def _configure_runtime_from_cfg(cfg) -> None:
    runtime_cfg = getattr(cfg, "runtime", None)
    if runtime_cfg is None:
        return

    # Set runtime environment FIRST, before any other imports or function calls
    # This MUST happen before JAX/CUDA initialization
    platform = str(getattr(runtime_cfg, "platform", "cpu")).lower()

    if platform == "cpu":
        # Leave CPU runtime environment to JAX defaults.
        print("[info] Platform: CPU (JAX defaults)")
    else:
        cuda_devices = str(getattr(runtime_cfg, "cuda_visible_devices", ""))
        if cuda_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
        tf_gpu_allocator = getattr(runtime_cfg, "tf_gpu_allocator", None)
        if tf_gpu_allocator:
            os.environ.setdefault("TF_GPU_ALLOCATOR", str(tf_gpu_allocator))

        xla_flags = (
            "--xla_gpu_enable_latency_hiding_scheduler=true "
            "--xla_gpu_enable_highest_priority_async_stream=true "
            "--xla_gpu_enable_fast_min_max=true "
            "--xla_gpu_deterministic_ops=false"
        )
        os.environ["XLA_FLAGS"] = xla_flags

        print(f"[info] Platform: GPU (CUDA_VISIBLE_DEVICES={cuda_devices})")
        print("[info] XLA GPU: latency hiding, async streams, fast math enabled")


def _resolve_path_relative(path_str: str, exp_dir: Path) -> Path:
    """Resolve relative paths against experiment directory and ancestors."""
    path_obj = Path(path_str)
    if path_obj.is_absolute():
        return path_obj

    base_dirs = [exp_dir]
    base_dirs.extend(exp_dir.parents)
    candidates: List[Path] = []
    for base in base_dirs:
        candidate = (base / path_obj).resolve()
        if candidate in candidates:
            continue
        candidates.append(candidate)
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else path_obj


def _is_fixed_param(p) -> bool:
    dist = str(getattr(p, "dist", "")).lower()
    return dist == "delta" or bool(getattr(p, "fixed", False))


def _fixed_value_param(p):
    val = getattr(p, "value", None)
    if val is not None:
        return float(val)
    init = getattr(p, "init", None)
    if init is not None:
        return float(init)
    return None


# ---------------- smoothing helpers ----------------

SmoothingSegment = Tuple[int, int, np.ndarray]


def _build_resolution_smoother(
    wavelengths: Sequence[float],
    resolving_power: float | None,
    *,
    window_sigma: float = 5.0,
) -> List[SmoothingSegment]:
    """
    Build Gaussian weights in log-wavelength space to approximate a constant
    resolving power (R = lambda / delta_lambda).
    """
    if resolving_power is None or resolving_power <= 0:
        return []
    wl = np.asarray(wavelengths, dtype=float)
    if wl.ndim != 1 or wl.size == 0:
        raise ValueError("Wavelength grid for smoothing must be 1D and non-empty.")
    if np.any(np.diff(wl) <= 0):
        raise ValueError("Wavelength grid must be strictly increasing for smoothing.")

    log_wl = np.log(wl)
    sigma_log = 1.0 / (resolving_power * 2.0 * np.sqrt(2.0 * np.log(2.0)))
    if sigma_log <= 0 or not np.isfinite(sigma_log):
        return []
    window = window_sigma * sigma_log
    segments: List[SmoothingSegment] = []

    for idx, center in enumerate(log_wl):
        lo = np.searchsorted(log_wl, center - window)
        hi = np.searchsorted(log_wl, center + window)
        lo = max(0, lo)
        hi = min(log_wl.size, max(hi, idx + 1))
        local = log_wl[lo:hi]
        weights = np.exp(-0.5 * ((local - center) / sigma_log) ** 2)
        weight_sum = weights.sum()
        if weight_sum <= 0:
            weights = np.ones_like(weights) / max(len(weights), 1)
        else:
            weights /= weight_sum
        segments.append((lo, hi, weights.astype(float, copy=True)))
    return segments


def _apply_resolution_smoother(values: np.ndarray, segments: Sequence[SmoothingSegment]) -> np.ndarray:
    if not segments:
        return values
    arr = np.asarray(values, dtype=float)
    smoothed = np.empty_like(arr)
    if arr.ndim == 1:
        for i, (lo, hi, weights) in enumerate(segments):
            smoothed[i] = np.dot(arr[lo:hi], weights)
    else:
        for i, (lo, hi, weights) in enumerate(segments):
            window = arr[..., lo:hi]
            reshape_dims = (1,) * (arr.ndim - 1) + (weights.size,)
            smoothed[..., i] = np.sum(window * weights.reshape(reshape_dims), axis=-1)
    return smoothed


# ---------------- observed data loading ----------------


def _load_observed(exp_dir: Path, cfg, out_dir: Path | None = None):
    """
    Return lam, dlam, y, dy, response_mode.

    Priority:
      1) observed_data.csv in the run's output folder (from save_observed_data_csv)
      2) cfg.data.obs (new) or legacy cfg.obs.path
    """
    csv_path = (out_dir or exp_dir) / "observed_data.csv"
    if csv_path.exists():
        arr = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=str)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] < 2:
            raise ValueError(
                f"{csv_path} must have at least lam_um,dlam_um columns."
            )
        lam = arr[:, 0].astype(float)
        dlam = arr[:, 1].astype(float)
        y = arr[:, 2].astype(float) if arr.shape[1] >= 3 else None
        dy = arr[:, 3].astype(float) if arr.shape[1] >= 4 else None
        resp = arr[:, 4] if arr.shape[1] >= 5 else np.full_like(lam, "boxcar", dtype=object)
        offset_group = arr[:, 5] if arr.shape[1] >= 6 else np.full(lam.shape, "__no_offset__", dtype=object)
        return lam, dlam, y, dy, resp, offset_group

    # Fall back to raw obs file from YAML
    data_cfg = getattr(cfg, "data", None)
    obs_path = getattr(data_cfg, "obs", None) if data_cfg is not None else None
    if obs_path is None:
        obs_cfg = getattr(cfg, "obs", None)
        obs_path = getattr(obs_cfg, "path", None) if obs_cfg is not None else None
    if obs_path is None:
        raise FileNotFoundError(
            "No observed_data.csv in experiment directory and cfg.data.obs/cfg.obs.path missing. "
            "Cannot load observed data."
        )

    data_path = _resolve_path_relative(obs_path, exp_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find data file: {data_path}")

    # Load data, skipping empty lines and comments
    arr = np.loadtxt(data_path, dtype=str, comments='#', ndmin=2)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(
            f"Unsupported data format in {data_path}. "
            "Need columns lam[, dlam, y, dy]."
        )

    lam = arr[:, 0].astype(float)
    if arr.shape[1] >= 5:
        dlam = arr[:, 1].astype(float)
        y = arr[:, 2].astype(float)
        dy = arr[:, 3].astype(float)
        resp = arr[:, 4]
    elif arr.shape[1] == 4:
        dlam = arr[:, 1].astype(float)
        y = arr[:, 2].astype(float)
        dy = arr[:, 3].astype(float)
        resp = np.full_like(lam, "boxcar", dtype=object)
    elif arr.shape[1] == 3:
        dlam = np.zeros_like(lam)
        y = arr[:, 1].astype(float)
        dy = arr[:, 2].astype(float)
        resp = np.full_like(lam, "boxcar", dtype=object)
    elif arr.shape[1] == 2:
        dlam = np.zeros_like(lam)
        y = arr[:, 1].astype(float)
        dy = None
        resp = np.full_like(lam, "boxcar", dtype=object)
    else:
        dlam = np.zeros_like(lam)
        y = None
        dy = None
        resp = np.full_like(lam, "boxcar", dtype=object)

    offset_group = arr[:, 5] if arr.shape[1] >= 6 else np.full(lam.shape, "__no_offset__", dtype=object)
    return lam, dlam, y, dy, resp, offset_group


# ---------------- chain handling (ArviZ posterior.nc) ----------------


def _flatten_param(a: np.ndarray) -> np.ndarray:
    """
    Flatten chains/draws to 1D (N,) vector.

    - 2D: (chain, draw) -> flatten
    - 1D: already flattened
    - >=3D: treat as vector/tensor param; take first component politely.
    """
    arr = np.asarray(a)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # (chain, draw)
        return arr.reshape(-1)
    if arr.ndim >= 3:
        # (chain, draw, *tail)
        tail = arr.shape[2:]
        if np.prod(tail) == 1:
            return arr.reshape(-1)
        # Collapse tail and take first component
        return arr.reshape(arr.shape[0], arr.shape[1], -1)[..., 0].reshape(-1)
    raise ValueError(f"Unsupported param shape {arr.shape} for flattening")


def _build_param_draws_from_idata(
    posterior_ds,
    params_cfg: List[SimpleNamespace],
) -> Dict[str, np.ndarray]:
    """
    Build dict name->(N_total,) samples for each param in cfg.params, filling
    fixed/delta params from their value/init if missing in posterior.

    posterior_ds: idata.posterior (xarray.Dataset)
    """
    out: Dict[str, np.ndarray] = {}

    # infer total draws from dims
    if "chain" not in posterior_ds.dims or "draw" not in posterior_ds.dims:
        raise ValueError("posterior.nc must have dims ('chain', 'draw').")
    n_chain = int(posterior_ds.sizes["chain"])
    n_draw = int(posterior_ds.sizes["draw"])
    N_total = n_chain * n_draw

    for p in params_cfg:
        name = getattr(p, "name", None)
        if not name:
            continue

        if name in posterior_ds.data_vars:
            arr = posterior_ds[name].values  # (chain, draw[, ...])
            out[name] = _flatten_param(arr)
        elif _is_fixed_param(p):
            val = _fixed_value_param(p)
            if val is None:
                raise ValueError(f"Fixed/delta param '{name}' needs value/init in YAML.")
            out[name] = np.full((N_total,), float(val), dtype=float)
        else:
            raise KeyError(f"Free parameter '{name}' not found in posterior.nc.")

    lengths = {k: v.shape[0] for k, v in out.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Inconsistent parameter lengths: {lengths}")
    return out, N_total


def _build_param_draws_from_csv(
    csv_path: Path,
    params_cfg: List[SimpleNamespace],
) -> Dict[str, np.ndarray]:
    """
    Build dict name->(N_total,) samples for each param from nested_samples.csv,
    filling fixed/delta params from their value/init if missing in CSV.

    CSV format (from anesthetic NestedSamples):
      Row 0: column names
      Row 1: labels (LaTeX)
      Row 2: "weights" header
      Row 3+: data rows
    """
    # Read CSV skipping first 2 rows (column names, labels)
    df = pd.read_csv(csv_path, skiprows=2)

    # Remove empty/unnamed columns and metadata columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    out: Dict[str, np.ndarray] = {}
    N_total = len(df)

    for p in params_cfg:
        name = getattr(p, "name", None)
        if not name:
            continue

        if name in df.columns:
            out[name] = df[name].values
        elif _is_fixed_param(p):
            val = _fixed_value_param(p)
            if val is None:
                raise ValueError(f"Fixed/delta param '{name}' needs value/init in YAML.")
            out[name] = np.full((N_total,), float(val), dtype=float)
        else:
            raise KeyError(f"Parameter '{name}' not found in CSV {csv_path}.")

    lengths = {k: v.shape[0] for k, v in out.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Inconsistent parameter lengths: {lengths}")
    return out, N_total


def _bump_opacity_paths_one_level(cfg, exp_dir: Path):
    """
    Prefix '../' to all *relative* cfg.opac.*.path entries.

    This leaves absolute paths unchanged.
    """
    opac = getattr(cfg, "opac", None)
    if opac is None:
        return

    for attr in dir(opac):
        if attr.startswith("_"):
            continue
        val = getattr(opac, attr)

        # Handle lists, e.g. cfg.opac.line, cfg.opac.cia, etc.
        if isinstance(val, list):
            for spec in val:
                if hasattr(spec, "path"):
                    p = getattr(spec, "path")
                    if not p:
                        continue
                    p_str = str(p)
                    # Only touch relative paths
                    path_obj = Path(p_str)
                    if path_obj.is_absolute():
                        continue
                    resolved = _resolve_path_relative(p_str, exp_dir)
                    setattr(spec, "path", str(resolved))

        # Handle single objects with .path (if present)
        elif hasattr(val, "path"):
            p = getattr(val, "path")
            if not p:
                continue
            p_str = str(p)
            path_obj = Path(p_str)
            if path_obj.is_absolute():
                continue
            resolved = _resolve_path_relative(p_str, exp_dir)
            setattr(val, "path", str(resolved))


# ---------------- offset handling ----------------


def _compute_offset_corrections(
    offset_group: np.ndarray,
    param_draws: Dict[str, np.ndarray],
) -> np.ndarray:
    """Compute median offset correction (fractional units) for each data point."""
    unique_groups = np.unique(offset_group)
    offset_params = {k: v for k, v in param_draws.items() if k.startswith("offset_")}
    if not offset_params:
        return np.zeros(len(offset_group))

    group_offsets = {}
    for group in unique_groups:
        param_name = f"offset_{group}"
        if param_name in param_draws:
            offset_ppm = np.median(param_draws[param_name])
            group_offsets[group] = offset_ppm / 1e6
            print(f"[plot] Applying median offset for {group}: {offset_ppm:.1f} ppm")
        else:
            group_offsets[group] = 0.0

    return np.array([group_offsets.get(g, 0.0) for g in offset_group])


# ---------------- plotting / main logic ----------------


def plot_model_band(
    config_path: str,
    outname: str = "model_band",
    max_samples: int | None = 2000,
    random_seed: int = 123,
    show_data: bool = True,
    show_plot: bool = True,
    csv_path: str | None = None,
    smooth_res: float | None = None,
):
    cfg_path = Path(config_path).resolve()
    exp_dir = cfg_path.parent
    # Run outputs: next to retrieval_config.yaml, or in <name>/ for retrieval_<name>.yaml
    out_dir = exp_dir if cfg_path.stem == "retrieval_config" else exp_dir / cfg_path.stem.removeprefix("retrieval_")

    # Add repository root to sys.path so we can import exo_skryer package
    # (nearest parent that contains the exo_skryer package, so nested run folders work)
    repo_root = next((p for p in exp_dir.parents if (p / "exo_skryer").is_dir()), (exp_dir / "../..").resolve())
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Load cfg as SimpleNamespace
    cfg = _read_cfg(cfg_path)

    _configure_runtime_from_cfg(cfg)
    from jax import config as jax_config
    jax_config.update("jax_enable_x64", True)

    try:
        from exo_skryer.build_model import build_forward_model
        from exo_skryer.build_opacities import build_opacities, master_wavelength_cut
        from exo_skryer.registry_bandpass import load_bandpass_registry
        from exo_skryer.build_chem import load_nasa9_if_needed
    except ImportError as e:
        raise ImportError(
            f"Could not import modeling helpers from exo_skryer package at {repo_root}."
        ) from e

    _bump_opacity_paths_one_level(cfg, exp_dir)

    # Load observed data
    lam, dlam, y_obs, dy_obs, response_mode, offset_group = _load_observed(exp_dir, cfg, out_dir)
    lam_arr = np.asarray(lam, dtype=float)
    dlam_arr = np.asarray(dlam, dtype=float)
    offset_group_arr = np.asarray(offset_group, dtype=object)

    # Build obs dict for forward model & bandpass
    obs = {
        "wl": lam_arr,
        "dwl": dlam_arr,
        "y": np.asarray(y_obs, dtype=float) if y_obs is not None else None,
        "dy": np.asarray(dy_obs, dtype=float) if dy_obs is not None else None,
        "response_mode": np.asarray(response_mode, dtype=object) if response_mode is not None else None,
    }

    # Ensure global opacity tables are populated (forward model relies on them)
    build_opacities(cfg, obs, exp_dir)
    load_nasa9_if_needed(cfg, exp_dir)

    # Build bandpass / response metadata on the same hi-res grid used by the forward model
    hi_wl = np.asarray(master_wavelength_cut(), dtype=float)
    # full_grid is currently unused, so we can safely pass hi_wl for both full_grid and cut_grid
    load_bandpass_registry(obs, hi_wl, hi_wl)
    smoother_segments: List[SmoothingSegment] = []
    if smooth_res is not None and smooth_res > 0:
        smoother_segments = _build_resolution_smoother(hi_wl, smooth_res)
        if smoother_segments:
            print(f"[model_band] Smoothing hi-res spectra to R≈{smooth_res:g}")

    # Build the *same* forward model used in the retrieval; we want hi-res + binned
    predict_fn = build_forward_model(cfg, obs, return_highres=True)

    # Build param draws (name -> (N_total,))
    params_cfg = getattr(cfg, "params", [])
    if not params_cfg:
        raise ValueError("cfg.params is empty or missing; cannot reconstruct parameters.")

    # Load samples from either CSV or NetCDF
    if csv_path is not None:
        csv_file = Path(csv_path).resolve()
        if not csv_file.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_file}")
        print(f"[model_band] Loading samples from CSV: {csv_file}")
        param_draws, N_total = _build_param_draws_from_csv(csv_file, params_cfg)
    else:
        # Load posterior from ArviZ NetCDF
        posterior_path = out_dir / "posterior.nc"
        if not posterior_path.exists():
            raise FileNotFoundError(f"Missing {posterior_path}. Run the retrieval and save InferenceData first.")
        print(f"[model_band] Loading samples from NetCDF: {posterior_path}")
        idata = az.from_netcdf(posterior_path)
        posterior_ds = idata.posterior
        param_draws, N_total = _build_param_draws_from_idata(posterior_ds, params_cfg)

    offset_corrections = _compute_offset_corrections(offset_group_arr, param_draws)
    if y_obs is not None:
        y_obs_corrected = np.asarray(y_obs, dtype=float) + offset_corrections
    else:
        y_obs_corrected = None

    # Sub-sample draws for model evaluation
    rng = np.random.default_rng(random_seed)
    if max_samples is not None and max_samples > 0 and max_samples < N_total:
        idx = np.sort(rng.choice(N_total, size=max_samples, replace=False))
    else:
        idx = np.arange(N_total)
    M = idx.size

    # Evaluate model for each selected draw
    depth_samples = np.empty((M, lam_arr.size), dtype=float)
    hires_samples = np.empty((M, hi_wl.size), dtype=float)

    for k, ii in enumerate(idx):
        pars: Dict[str, float] = {}
        for p in params_cfg:
            name = getattr(p, "name", None)
            if not name:
                continue
            pars[name] = float(param_draws[name][ii])
        result = predict_fn(pars)
        hires_samples[k, :] = np.asarray(result["hires"], dtype=float)
        depth_samples[k, :] = np.asarray(result["binned"], dtype=float)

    # Work in percent for plotting/exports
    depth_samples *= 100.0
    hires_samples *= 100.0
    if smoother_segments:
        hires_samples = _apply_resolution_smoother(hires_samples, smoother_segments)

    # Pointwise quantiles (binned + hi-res) — 1σ ≈ 68%
    q16 = np.quantile(depth_samples, 0.16, axis=0)
    q50 = np.quantile(depth_samples, 0.50, axis=0)
    q84 = np.quantile(depth_samples, 0.84, axis=0)
    hq16 = np.quantile(hires_samples, 0.16, axis=0)
    hq50 = np.quantile(hires_samples, 0.50, axis=0)
    hq84 = np.quantile(hires_samples, 0.84, axis=0)

    # Save quantiles
    np.savez_compressed(
        out_dir / f"{outname}_quantiles.npz",
        lam=lam_arr,
        dlam=dlam_arr,
        depth_p16=q16,
        depth_p50=q50,
        depth_p84=q84,
        draw_idx=idx,
        lam_hires=hi_wl,
        depth_hi_p16=hq16,
        depth_hi_p50=hq50,
        depth_hi_p84=hq84,
    )

    # Plot
    #sns.set_theme(style="white", rc={"axes.grid": False})
    palette = sns.color_palette("colorblind")
    fig, ax = plt.subplots(figsize=(8, 4.5))

    # hi-res median (optional overlay)
    ax.plot(hi_wl, hq50, lw=1.0, alpha=0.7, label="Median (hi-res)", color=palette[4], rasterized=True)
    # credible band (binned)
    ax.fill_between(lam_arr, q16, q84, alpha=0.3, color=palette[1])
    # median binned model
    ax.plot(lam_arr, q50, lw=2, label="Median", color=palette[1])

    # observations (if available)
    y_plot = y_obs_corrected * 100.0 if y_obs_corrected is not None else None
    dy_plot = dy_obs * 100.0 if dy_obs is not None else None
    if show_data and y_obs_corrected is not None:
        if dy_plot is not None:
            ax.errorbar(
                lam_arr,
                y_plot,
                xerr=dlam_arr,
                yerr=dy_plot,
                fmt="o",
                ms=3,
                lw=1,
                alpha=0.9,
                label="Observed",
                color=palette[0],
                ecolor=palette[0],
                capsize=2,
            )
        else:
            ax.errorbar(
                lam_arr,
                y_plot,
                xerr=dlam_arr,
                fmt="o",
                ms=3,
                alpha=1.0,
                label="Observed",
                color=palette[0],
                ecolor=palette[0],
                capsize=2,
            )

    ax.set_xlabel("Wavelength [µm]", fontsize=14)
    ax.set_ylabel("Transit Depth [%]", fontsize=14)
    #ax.set_xscale("log")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
    # Limits from the data (or the binned model band when there is no data), with a small margin
    lam_lo = np.min(lam_arr - dlam_arr)
    lam_hi = np.max(lam_arr + dlam_arr)
    ax.set_xlim(lam_lo - 0.02 * (lam_hi - lam_lo), lam_hi + 0.02 * (lam_hi - lam_lo))
    if show_data and y_plot is not None:
        err = dy_plot if dy_plot is not None else 0.0
        y_lo = min(np.min(y_plot - err), np.min(q16))
        y_hi = max(np.max(y_plot + err), np.max(q84))
    else:
        y_lo, y_hi = np.min(q16), np.max(q84)
    pad = 0.08 * (y_hi - y_lo)
    ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.grid(False)
    #ax.tick_params(axis="both", which="both", direction="out")
    ax.legend()
    fig.tight_layout()

    png = out_dir / f"{outname}.png"
    pdf = out_dir / f"{outname}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)

    # Zoomed-in linear-scale view on 7–12 µm
    zoom_min, zoom_max = 5.0, 15.0
    hi_mask = (hi_wl >= zoom_min) & (hi_wl <= zoom_max)
    bin_mask = (lam_arr >= zoom_min) & (lam_arr <= zoom_max)
    fig_zoom, ax_zoom = plt.subplots(figsize=(5, 5))
    if np.any(hi_mask):
        ax_zoom.plot(
            hi_wl[hi_mask],
            hq50[hi_mask],
            lw=1.0,
            alpha=0.7,
            label="Median (hi-res)",
            color=palette[4],
            rasterized=True,
        )
    if np.any(bin_mask):
        ax_zoom.fill_between(
            lam_arr[bin_mask],
            q16[bin_mask],
            q84[bin_mask],
            alpha=0.3,
            color=palette[1],
        )
        ax_zoom.plot(
            lam_arr[bin_mask],
            q50[bin_mask],
            lw=2,
            label="Median",
            color=palette[1],
        )
        if show_data and y_obs_corrected is not None:
            if dy_plot is not None:
                ax_zoom.errorbar(
                    lam_arr[bin_mask],
                    y_plot[bin_mask],
                    xerr=dlam_arr[bin_mask],
                    yerr=dy_plot[bin_mask],
                    fmt="o",
                    ms=3,
                    lw=1,
                    alpha=0.9,
                    label="Observed",
                    color=palette[0],
                    ecolor=palette[0],
                    capsize=2,
                )
            else:
                ax_zoom.errorbar(
                    lam_arr[bin_mask],
                    y_plot[bin_mask],
                    xerr=dlam_arr[bin_mask],
                    fmt="o",
                    ms=3,
                    alpha=1.0,
                    label="Observed",
                    color=palette[0],
                    ecolor=palette[0],
                    capsize=2,
                )
    ax_zoom.set_xlabel("Wavelength [µm]", fontsize=14)
    ax_zoom.set_ylabel("Transit Depth [%]", fontsize=14)
    ax_zoom.set_xlim(zoom_min, zoom_max)
    ax_zoom.tick_params(axis="x", labelsize=12)
    ax_zoom.tick_params(axis="y", labelsize=12)
    ax_zoom.legend()
    fig_zoom.tight_layout()
    zoom_pdf = out_dir / f"{outname}_zoom.pdf"
    fig_zoom.savefig(zoom_pdf)

    print(f"[model_band] saved:\n  {png}\n  {pdf}\n  {zoom_pdf}")

    if show_plot:
        plt.show()

    return fig, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", required=True,
        help="Path to YAML config used for the run (in the experiment directory).",
    )
    ap.add_argument(
        "--outname", type=str, default="model_band",
        help="Output filename stem (default: model_band)",
    )
    ap.add_argument(
        "--max-samples", type=int, default=2000,
        help="Evaluate model on at most this many posterior draws "
             "(<=0 means use all draws).",
    )
    ap.add_argument(
        "--seed", type=int, default=123,
        help="Random seed for subsampling posterior draws.",
    )
    ap.add_argument(
        "--no-data", action="store_true",
        help="Do not overlay observed data, even if available.",
    )
    ap.add_argument(
        "--no-show", action="store_true",
        help="Do not display the plot window (useful on headless systems).",
    )
    ap.add_argument(
        "--csv", type=str, default=None,
        help="Path to nested_samples.csv file (alternative to posterior.nc).",
    )
    ap.add_argument(
        "--smooth-res", type=float, default=None,
        help="If set (>0), smooth the high-res spectrum to this resolving power before plotting.",
    )
    args = ap.parse_args()

    max_samples = None if args.max_samples <= 0 else args.max_samples

    plot_model_band(
        args.config,
        outname=args.outname,
        max_samples=max_samples,
        random_seed=args.seed,
        show_data=not args.no_data,
        show_plot=not args.no_show,
        csv_path=args.csv,
        smooth_res=args.smooth_res,
    )


if __name__ == "__main__":
    main()
