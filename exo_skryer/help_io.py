"""Write the retrieval output: posterior, evidence and observed data."""

from __future__ import annotations
from pathlib import Path
from typing import Dict
import numpy as np
import arviz as az
import json


__all__ = [
    "to_inferencedata",
    "save_inferencedata",
    "save_observed_data_csv"
]


def run_output_dir(config_path) -> Path:
    """Output folder: next to retrieval_config.yaml, or <name>/ for retrieval_<name>.yaml."""
    config_path = Path(config_path).resolve()
    stem = config_path.stem
    if stem == "retrieval_config":
        return config_path.parent
    name = stem[len("retrieval_"):] if stem.startswith("retrieval_") and len(stem) > 10 else stem
    return config_path.parent / name


def _to_chains_draws(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr  # (chains, draws)
    if arr.ndim == 1:
        return arr[None, :]  # (1, draws)
    raise ValueError(f"Expected 1D/2D per-parameter array, got {arr.shape}")


def _is_fixed(p) -> bool:
    # dist: delta, or the old fixed: true
    return str(getattr(p, "dist", "")).lower() == "delta" or bool(getattr(p, "fixed", False))


def to_inferencedata(
    samples_dict: Dict[str, np.ndarray],
    cfg,
    include_fixed: bool = False,
    sample_stats: Dict[str, np.ndarray] | None = None,
) -> az.InferenceData:
    """Convert samples to ArviZ InferenceData.

    Parameters
    ----------
    samples_dict : dict
        Samples of each parameter, (draws,) or (chains, draws).
    cfg : namespace
        Config with params.
    include_fixed : bool
        Include the delta parameters.
    sample_stats : dict, optional
        Values of each sample (e.g. ``log_likelihood``), same shape as the samples.

    Returns
    -------
    az.InferenceData
        Posterior, and sample_stats if given.
    """
    posterior: Dict[str, np.ndarray] = {}

    params_cfg = getattr(cfg, "params", None)
    if params_cfg is None:
        raise ValueError("cfg.params must be defined in YAML configuration.")

    for p in params_cfg:
        name = p.name
        if name not in samples_dict:
            # Fixed parameters may not be in the samples
            if include_fixed and _is_fixed(p):
                val = getattr(p, "value", getattr(p, "init", None))
                if val is not None:

                    posterior[name] = np.asarray([[float(val)]], dtype=float)
            continue

        # Samples as (chain, draw)
        arr = _to_chains_draws(np.asarray(samples_dict[name], dtype=float))
        if (not include_fixed) and _is_fixed(p):
            continue

        posterior[name] = arr

    if not posterior:
        raise ValueError("No variables to export in posterior group.")

    # Posterior and statistics of each sample
    groups = {"posterior": posterior}
    if sample_stats:
        shape = next(iter(posterior.values())).shape
        stats = {}
        for key, val in sample_stats.items():
            arr = _to_chains_draws(np.asarray(val, dtype=float))
            if arr.shape != shape:
                raise ValueError(f"sample_stats['{key}'] has shape {arr.shape}, posterior has {shape}.")
            stats[key] = arr
        groups["sample_stats"] = stats
    idata = az.from_dict(groups)

    # Number of chains and draws
    c, d = next(iter(posterior.values())).shape
    idata.attrs["chains"] = int(c)
    idata.attrs["draws"] = int(d)

    # Model name and sampler
    model_name = getattr(cfg, "model_name", None)
    if model_name is None:
        phys = getattr(cfg, "physics", None)
        if phys is not None:
            model_name = getattr(phys, "vert_stuct", "unknown_model")
        else:
            model_name = "unknown_model"

    idata.attrs["model_name"] = model_name

    sampling = getattr(cfg, "sampling", None)
    if sampling is not None:
        engine = getattr(sampling, "engine", None)
        if engine is not None:
            idata.attrs["sampling_engine"] = engine

    return idata


def save_inferencedata(
    idata: "az.InferenceData",
    outdir: Path,
    stem: str = "posterior",
    make_summary_csv: bool = True,
    evidence: dict | None = None,
) -> Path:
    """Write posterior.nc, and optionally arviz_summary.csv and evidence.json."""
    # NetCDF attributes can only be numbers or strings
    if evidence is not None:
        for key, val in evidence.items():
            if val is None:
                continue
            try:
                idata.attrs[key] = float(val)
            except (TypeError, ValueError):
                idata.attrs[key] = str(val)

    # Save the posterior
    out_nc = outdir / f"{stem}.nc"
    idata.to_netcdf(out_nc)

    # Summary table
    if make_summary_csv:
        summ = az.summary(
            idata,
            var_names=list(idata.posterior.data_vars),
            round_to="none",
            kind="all",
        )
        csv_path = outdir / "arviz_summary.csv"
        summ.to_csv(csv_path)

    # Save the evidence
    if evidence is not None:
        evid_path = outdir / "evidence.json"
        with evid_path.open("w", encoding="utf-8") as f:
            json.dump(evidence, f, indent=2, default=str)

    return out_nc


def save_observed_data_csv(
    outdir: Path,
    lam: np.ndarray,
    dlam: np.ndarray,
    y: np.ndarray,
    dy: np.ndarray,
    response_mode: np.ndarray | None = None,
    offset_group: np.ndarray | None = None,
    stem: str = "observed_data",
) -> Path:
    """Write the observed data to CSV: lam_um, dlam_um, depth, depth_sigma, response_mode and offset_group (if any)."""
    import csv

    # Check the shapes
    lam  = np.asarray(lam)
    dlam = np.asarray(dlam)
    y    = np.asarray(y)
    dy   = np.asarray(dy)

    if not (lam.shape == dlam.shape == y.shape == dy.shape):
        raise ValueError(
            "Observed arrays must have identical shapes; got "
            f"{lam.shape}, {dlam.shape}, {y.shape}, {dy.shape}"
        )

    # Response function of each bin
    if response_mode is not None:
        response_mode = np.asarray(response_mode)
        if response_mode.shape != lam.shape:
            raise ValueError(
                "response_mode must match observed shapes; got "
                f"{response_mode.shape} vs {lam.shape}"
            )
    else:
        response_mode = np.full(lam.shape, "", dtype=object)

    # Offset group of each bin
    if offset_group is not None:
        offset_group = np.asarray(offset_group)
        if offset_group.shape != lam.shape:
            raise ValueError(
                "offset_group must match observed shapes; got "
                f"{offset_group.shape} vs {lam.shape}"
            )
        # Skip the column if no point has an offset group
        unique_groups = np.unique(offset_group)
        include_offset = not (len(unique_groups) == 1 and unique_groups[0] == "__no_offset__")
    else:
        offset_group = np.full(lam.shape, "", dtype=object)
        include_offset = False

    # Write the file
    out = outdir / f"{stem}.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        if include_offset:
            w.writerow(["lam_um", "dlam_um", "depth", "depth_sigma", "response_mode", "offset_group"])
            for a, b, c, d, m, g in zip(lam, dlam, y, dy, response_mode, offset_group):
                w.writerow([repr(float(a)), repr(float(b)), repr(float(c)), repr(float(d)), str(m), str(g)])
        else:
            w.writerow(["lam_um", "dlam_um", "depth", "depth_sigma", "response_mode"])
            for a, b, c, d, m in zip(lam, dlam, y, dy, response_mode):
                w.writerow([repr(float(a)), repr(float(b)), repr(float(c)), repr(float(d)), str(m)])
    return out
