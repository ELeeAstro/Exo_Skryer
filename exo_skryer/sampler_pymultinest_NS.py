"""
sampler_pymultinest_NS.py
==========================

PyMultiNest nested sampler driver with JAX forward model integration.

Key points:
- Prior transform: unit cube -> physical params (in-place modification)
- Identical likelihood to Dynesty/UltraNest (Gaussian + jitter)
- File-based output (PyMultiNest requirement)
- Results read via pymultinest.Analyzer

PyMultiNest is a Python wrapper around the MultiNest Fortran code.
Installation: pip install pymultinest (requires MultiNest library)
See: https://johannesbuchner.github.io/PyMultiNest/
"""

from __future__ import annotations
from typing import Dict, Any, Tuple, List, Callable
from pathlib import Path
import os
import pickle
import sys

import numpy as np
import jax
import jax.numpy as jnp

from .build_common import bind_runtime, runtime_args_of
from .limb_asymmetry import jitter_param_name
from .likelihood import (LOG_FLOOR, OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         marginal_specs)

# Without the MultiNest library, importing pymultinest calls sys.exit on Linux. On
# macOS the import succeeds with a handle to the Python process instead, so check
# that the library's entry point is really there.
try:
    import pymultinest
    PYMULTINEST_AVAILABLE = hasattr(sys.modules["pymultinest.run"].lib, "run")
except (ImportError, KeyError, SystemExit):
    PYMULTINEST_AVAILABLE = False
    pymultinest = None


__all__ = [
    "build_prior_transform_pymultinest",
    "build_loglikelihood_pymultinest",
    "run_nested_pymultinest",
]




_extract_offset_params = extract_offset_params   # shared: exo_skryer.likelihood


def _prior_center_theta0(cfg, param_names: List[str]) -> np.ndarray:
    """Compute prior-centered initial point for warmup compilation."""
    theta0 = np.zeros((len(param_names),), dtype=np.float64)
    name_to_param = {p.name: p for p in cfg.params}
    for i, name in enumerate(param_names):
        p = name_to_param[name]
        dist = str(getattr(p, "dist", "")).lower()
        if dist == "uniform":
            lo, hi = float(p.low), float(p.high)
            theta0[i] = 0.5 * (lo + hi)
        elif dist in ("gaussian", "normal"):
            theta0[i] = float(p.mu)
        elif dist == "lognormal":
            theta0[i] = float(np.exp(p.mu))
        else:
            raise ValueError(f"Unsupported distribution '{dist}' for warmup")
    return theta0


def _build_offset_pack_arrays(
    param_names: List[str],
    offset_param_names: List[str],
    delta_dict: Dict[str, float],
    optional_defaults_active: Dict[str, float],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Precompute sampled/fixed offset metadata for packed offset lookup."""
    name_to_idx = {name: i for i, name in enumerate(param_names)}
    sample_indices = []
    fixed_values = []
    for name in offset_param_names:
        sample_indices.append(name_to_idx.get(name, -1))
        if name in delta_dict:
            fixed_values.append(float(delta_dict[name]))
        elif name in optional_defaults_active:
            fixed_values.append(float(optional_defaults_active[name]))
        else:
            fixed_values.append(0.0)
    return (
        jnp.asarray(sample_indices, dtype=jnp.int32),
        jnp.asarray(fixed_values, dtype=jnp.float64),
    )


def build_prior_transform_pymultinest(cfg) -> Tuple[Callable, List[str]]:
    """
    Build PyMultiNest prior transform from cfg.params.

    PyMultiNest expects in-place transformation:
      - Input: cube (mutable np.ndarray), ndim (int), nparams (int)
      - Action: Transform cube[i] from [0,1] to physical parameter in-place
      - Return: None (modifies cube in-place)

    Supports:
      - uniform(low, high)
      - normal(mu, sigma)
      - lognormal(mu, sigma) where underlying normal is N(mu, sigma)
      - delta parameters are excluded (handled separately)

    Returns:
      prior_transform(cube, ndim, nparams), param_names
    """
    from scipy.special import ndtri  # inverse standard normal CDF

    params_cfg = [p for p in cfg.params if is_sampled(p)]
    param_names = [p.name for p in params_cfg]

    # Pre-extract parameter info to avoid closure issues and for efficiency
    param_info = []
    for p in params_cfg:
        dist_name = str(getattr(p, "dist", "")).lower()
        info = {"name": p.name, "dist": dist_name}

        if dist_name == "uniform":
            info["low"] = float(getattr(p, "low"))
            info["high"] = float(getattr(p, "high"))
        elif dist_name in ("gaussian", "normal"):
            info["mu"] = float(getattr(p, "mu"))
            info["sigma"] = float(getattr(p, "sigma"))
        elif dist_name == "lognormal":
            info["mu"] = float(getattr(p, "mu"))
            info["sigma"] = float(getattr(p, "sigma"))
        else:
            raise ValueError(f"Unsupported distribution '{dist_name}' for parameter '{p.name}'")

        param_info.append(info)

    def prior_transform(cube, ndim, nparams):
        """PyMultiNest prior callback (in-place transformation)."""
        # Avoid ndtri(0/1) -> +/- inf
        eps = 1e-12

        for i, info in enumerate(param_info):
            u = np.clip(cube[i], eps, 1.0 - eps)
            dist_name = info["dist"]

            if dist_name == "uniform":
                cube[i] = info["low"] + u * (info["high"] - info["low"])

            elif dist_name in ("gaussian", "normal"):
                cube[i] = info["mu"] + info["sigma"] * ndtri(u)

            elif dist_name == "lognormal":
                cube[i] = np.exp(info["mu"] + info["sigma"] * ndtri(u))

    return prior_transform, param_names


def build_loglikelihood_pymultinest(cfg, obs: dict, fm: Callable, param_names: List[str]) -> Callable:
    """
    Build PyMultiNest log-likelihood function that wraps a JAX-jitted loglike.

    PyMultiNest expects:
      - Input: cube (np.ndarray of transformed physical params), ndim, nparams
      - Return: float (log-likelihood value)

    Implements Gaussian + jitter model:
      - residual r = y_obs - mu
      - inflate via sigma_jit^2 = 10^(2c) (c in log10 space)
      - reject NaNs/Infs via -inf on device, and return LOG_FLOOR on host
    """

    # Extract offset parameters
    offset_param_names, offset_group_idx, has_offsets = _extract_offset_params(cfg, obs)

    # Collect delta params once
    delta_dict: Dict[str, float] = {}
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is not None:
                delta_dict[p.name] = float(val)

    # Silent defaults that only apply if the parameter is NOT present in YAML at all
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    OPTIONAL_DEFAULTS: Dict[str, float] = {
        jitter_key: -99.0,  # log10(sigma_jit): "effectively zero jitter"
    }
    cfg_names = {p.name for p in cfg.params}
    optional_defaults_active = {k: v for k, v in OPTIONAL_DEFAULTS.items() if k not in cfg_names}
    offset_sample_indices, offset_fixed_values = _build_offset_pack_arrays(
        param_names, offset_param_names, delta_dict, optional_defaults_active
    )

    # Make static-key dict builder for JIT: keys are fixed at trace time.
    # theta_vec is (D,) JAX array.
    def _vec_to_theta_dict(theta_vec: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        d = {name: theta_vec[i] for i, name in enumerate(param_names)}
        # Inject deltas as JAX scalars (static values)
        for k, v in delta_dict.items():
            d[k] = jnp.asarray(v, dtype=theta_vec.dtype)
        # Inject optional defaults only if not explicitly configured in YAML
        for k, v in optional_defaults_active.items():
            if k not in d:
                d[k] = jnp.asarray(v, dtype=theta_vec.dtype)
        if has_offsets:
            idx_safe = jnp.clip(offset_sample_indices, 0, max(len(param_names) - 1, 0))
            sampled = theta_vec[idx_safe]
            d[OFFSET_VECTOR_KEY] = jnp.where(
                offset_sample_indices >= 0,
                sampled,
                offset_fixed_values.astype(theta_vec.dtype),
            )
        return d

    # Jitter key is guaranteed present in the theta dict: in YAML or the injected default
    c_spec, o_spec = marginal_specs(cfg, obs)     # integrated out in the likelihood (None if nothing is)
    data_loglike = make_data_loglike(obs, jitter_key=jitter_key, offset_group_idx=offset_group_idx,
                                     has_offsets=has_offsets, c_spec=c_spec, o_spec=o_spec)

    @jax.jit
    def _loglike_jax(theta_vec: jnp.ndarray, runtime) -> jnp.ndarray:
        params = _vec_to_theta_dict(theta_vec)
        return data_loglike(bind_runtime(fm, runtime)(params), params)

    runtime_args = runtime_args_of(fm)

    def loglike_jax(theta_vec):
        return _loglike_jax(theta_vec, runtime_args)

    # Warmup compilation with prior-centered theta
    theta0 = _prior_center_theta0(cfg, param_names)
    _ = float(loglike_jax(jnp.asarray(theta0)))

    def loglikelihood(cube, ndim, nparams):
        """PyMultiNest log-likelihood callback.

        Note: cube already contains transformed physical parameters (after prior_transform).
        """
        # PyMultiNest passes numpy float array; cube[:ndim] to handle potential oversized array
        theta_vec = jnp.asarray(cube[:ndim], dtype=jnp.float64)
        ll = loglike_jax(theta_vec)
        val = float(ll)  # single device sync per call
        if not np.isfinite(val):
            return LOG_FLOOR
        return val

    return loglikelihood


def run_nested_pymultinest(
    cfg,
    obs: dict,
    fm: Callable,
    exp_dir: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Run PyMultiNest nested sampling and return (samples_dict, evidence_info).

    PyMultiNest creates many output files with basename prefix.
    Results are read using pymultinest.Analyzer after sampling completes.
    """
    if not PYMULTINEST_AVAILABLE:
        raise ImportError(
            "PyMultiNest cannot load the MultiNest library, which pip does not install.\n"
            "Use the pixi environment, which includes it, or in a conda environment run:\n"
            "  conda install -c conda-forge multinest\n"
            "Otherwise build it from source, see:\n"
            "  https://johannesbuchner.github.io/PyMultiNest/install.html"
        )

    pmn_cfg = getattr(cfg.sampling, "pymultinest", None)
    if pmn_cfg is None:
        raise ValueError("Missing cfg.sampling.pymultinest configuration.")

    # Extract configuration parameters
    n_live_points = int(getattr(pmn_cfg, "n_live_points", 400))
    evidence_tolerance = float(getattr(pmn_cfg, "evidence_tolerance", 0.5))
    sampling_efficiency = float(getattr(pmn_cfg, "sampling_efficiency", 0.8))
    n_iter_before_update = int(getattr(pmn_cfg, "n_iter_before_update", 100))
    null_log_evidence = float(getattr(pmn_cfg, "null_log_evidence", -1e90))
    max_modes = int(getattr(pmn_cfg, "max_modes", 100))
    mode_tolerance = float(getattr(pmn_cfg, "mode_tolerance", -1e90))
    seed = int(getattr(pmn_cfg, "seed", -1))
    verbose = bool(getattr(pmn_cfg, "verbose", True))
    resume = bool(getattr(pmn_cfg, "resume", False))
    outputfiles_basename_path = Path(
        getattr(pmn_cfg, "outputfiles_basename", "pymultinest_")
    )
    if not outputfiles_basename_path.is_absolute():
        outputfiles_basename_path = exp_dir / outputfiles_basename_path
    outputfiles_basename_path.parent.mkdir(parents=True, exist_ok=True)
    outputfiles_basename = str(outputfiles_basename_path)
    # MultiNest stores file names in 100-character Fortran buffers, so the
    # basename plus its longest suffix ("post_equal_weights.dat") must fit.
    max_basename = 100 - len("post_equal_weights.dat")
    if len(outputfiles_basename) > max_basename:
        relative = os.path.relpath(outputfiles_basename_path)
        if len(relative) > max_basename:
            raise ValueError(
                f"PyMultiNest output path is too long for MultiNest "
                f"({len(outputfiles_basename)} > {max_basename} characters): "
                f"{outputfiles_basename}. Run from a directory closer to the "
                "experiment or use a shorter outputfiles_basename."
            )
        outputfiles_basename = relative
    importance_nested_sampling = bool(getattr(pmn_cfg, "importance_nested_sampling", False))
    multimodal = bool(getattr(pmn_cfg, "multimodal", True))
    const_efficiency_mode = bool(getattr(pmn_cfg, "const_efficiency_mode", False))

    # Ensure the experiment directory exists.
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Build prior and likelihood
    prior_fn, param_names = build_prior_transform_pymultinest(cfg)
    loglike_fn = build_loglikelihood_pymultinest(cfg, obs, fm, param_names)

    ndim = len(param_names)

    print(f"[PyMultiNest] Running nested sampling...")
    print(f"[PyMultiNest] Free parameters: {ndim}")
    print(f"[PyMultiNest] Parameter names: {param_names}")
    print(f"[PyMultiNest] n_live_points: {n_live_points}")
    print(f"[PyMultiNest] evidence_tolerance: {evidence_tolerance}")
    print(f"[PyMultiNest] sampling_efficiency: {sampling_efficiency}")
    print(f"[PyMultiNest] multimodal: {multimodal}")
    print(f"[PyMultiNest] outputfiles_basename: {outputfiles_basename}")
    print(f"[PyMultiNest] resume: {resume}")

    # Run PyMultiNest
    pymultinest.run(
        LogLikelihood=loglike_fn,
        Prior=prior_fn,
        n_dims=ndim,
        n_params=ndim,  # same as n_dims for our case
        outputfiles_basename=outputfiles_basename,
        verbose=verbose,
        resume=resume,
        n_live_points=n_live_points,
        evidence_tolerance=evidence_tolerance,
        sampling_efficiency=sampling_efficiency,
        n_iter_before_update=n_iter_before_update,
        null_log_evidence=null_log_evidence,
        max_modes=max_modes,
        mode_tolerance=mode_tolerance,
        seed=seed,
        importance_nested_sampling=importance_nested_sampling,
        multimodal=multimodal,
        const_efficiency_mode=const_efficiency_mode,
    )

    if verbose:
        print(f"[PyMultiNest] Sampling complete. Reading results...")

    # Read results using Analyzer
    analyzer = pymultinest.Analyzer(
        n_params=ndim,
        outputfiles_basename=outputfiles_basename,
    )

    # Get statistics
    stats = analyzer.get_stats()

    # Extract evidence information
    logZ_ns = float(stats['nested sampling global log-evidence'])
    logZ_ns_err = float(stats['nested sampling global log-evidence error'])

    # Importance nested sampling uses every point, not just the dead ones, and is
    # the more accurate estimate. MultiNest only reports it when that mode is on.
    logZ_ins = stats.get('nested importance sampling global log-evidence')
    if logZ_ins is None:
        logZ, logZ_err = logZ_ns, logZ_ns_err
    else:
        logZ = float(logZ_ins)
        logZ_err = float(stats['nested importance sampling global log-evidence error'])

    # Extract posterior samples (equal-weighted)
    posterior = analyzer.get_equal_weighted_posterior()
    # posterior is array with shape (n_samples, ndim + 2)
    # columns: [params..., -2*logL, logL]
    samples = posterior[:, :ndim]  # extract parameter columns
    n_samples = samples.shape[0]

    # Kish effective sample size of the weighted posterior (<basename>.txt, first
    # column is the sample weight); fall back to the equal-weight sample count.
    try:
        wts = np.asarray(analyzer.get_data())[:, 0]
        wts = wts[wts > 0]
        ess = float(np.sum(wts) ** 2 / np.sum(wts ** 2))
    except Exception:  # noqa: BLE001
        ess = float(n_samples)

    # Get best fit
    best_fit = analyzer.get_best_fit()
    best_logL = float(best_fit['log_likelihood'])

    if verbose:
        print(f"[PyMultiNest] Evidence: {logZ:.3f} ± {logZ_err:.3f}")
        if logZ_ins is not None:
            print(f"[PyMultiNest] Evidence without importance sampling: {logZ_ns:.3f} ± {logZ_ns_err:.3f}")
        print(f"[PyMultiNest] Posterior samples: {n_samples}")
        print(f"[PyMultiNest] Best-fit log-likelihood: {best_logL:.3f}")

    # Build evidence_info dict
    evidence_info: Dict[str, Any] = {
        "logZ": logZ,
        "logZ_err": logZ_err,
        "logZ_ns": logZ_ns,
        "logZ_ns_err": logZ_ns_err,
        "ESS": ess,
        "H": np.nan,  # MultiNest doesn't report H directly
        "n_like": np.nan,  # Not easily accessible from PyMultiNest
        "n_samples": n_samples,
        "best_logL": best_logL,
        "sampler": "pymultinest",
        "n_live": n_live_points,
        "evidence_tolerance": evidence_tolerance,
        "outputfiles_basename": outputfiles_basename,
        "resumed": resume,
    }

    # Save stats to pickle for future reference
    stats_path = exp_dir / "pymultinest_stats.pkl"
    with open(stats_path, "wb") as f:
        pickle.dump(stats, f)
    evidence_info["stats_file"] = str(stats_path)

    if verbose:
        print(f"[PyMultiNest] Stats saved to {stats_path}")

    # Build samples_dict
    samples_dict: Dict[str, np.ndarray] = {}

    # Free parameters
    for i, name in enumerate(param_names):
        samples_dict[name] = samples[:, i]

    # Delta parameters
    for p in cfg.params:
        name = p.name
        if name not in samples_dict:
            if str(getattr(p, "dist", "")).lower() == "delta":
                val = getattr(p, "value", getattr(p, "init", None))
                if val is not None:
                    samples_dict[name] = np.full((n_samples,), float(val), dtype=np.float64)

    return samples_dict, evidence_info
