"""UltraNest nested sampling."""

from __future__ import annotations
from typing import Dict, Any, Tuple, List, Callable
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from .build_common import bind_runtime, runtime_args_of
from .limb_asymmetry import jitter_param_name
from .likelihood import (LOG_FLOOR, OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         marginal_specs)

try:
    from ultranest import ReactiveNestedSampler
    ULTRANEST_AVAILABLE = True
except ImportError:
    ULTRANEST_AVAILABLE = False
    ReactiveNestedSampler = None

__all__ = [
    "build_prior_transform_ultranest",
    "build_loglikelihood_ultranest",
    "run_nested_ultranest",
]


_extract_offset_params = extract_offset_params


def _prior_center_theta0(cfg, param_names: List[str]) -> np.ndarray:
    """Middle of the prior, used to compile the likelihood."""
    # Centre of each prior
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
    """Index in the sampled parameters (-1 if fixed) and fixed value of each offset."""
    # Index of each offset in the sampled parameters, or its fixed value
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


def build_prior_transform_ultranest(cfg) -> Tuple[Callable[[np.ndarray], np.ndarray], List[str]]:
    """Prior transform from the unit cube, for uniform, normal and lognormal priors, and the parameter names."""
    from scipy.special import ndtri  # inverse normal CDF

    # Sampled parameters
    params_cfg = [p for p in cfg.params if is_sampled(p)]
    param_names = [p.name for p in params_cfg]

    # Numbers of each prior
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

    def prior_transform(u: np.ndarray) -> np.ndarray:
        """Unit cube to parameters."""
        u = np.asarray(u, dtype=np.float64)

        # (n_samples, n_params) if vectorised, else (n_params,)
        is_batch = u.ndim == 2

        if is_batch:
            n_samples, n_params = u.shape
            if n_params != len(param_info):
                raise ValueError(
                    f"Dimension mismatch: got {n_params} parameters, expected {len(param_info)}. "
                    f"Parameter names: {[info['name'] for info in param_info]}"
                )
        else:
            n_params = len(u)
            if n_params != len(param_info):
                raise ValueError(
                    f"Dimension mismatch: got {n_params} parameters, expected {len(param_info)}. "
                    f"Parameter names: {[info['name'] for info in param_info]}"
                )

        # Avoid the limits of the inverse normal distribution
        theta = np.empty_like(u, dtype=np.float64)

        eps = 1e-300
        u_clipped = np.clip(u, eps, 1.0 - eps)

        # Transform each parameter
        for i, info in enumerate(param_info):
            dist_name = info["dist"]

            if is_batch:
                u_i = u_clipped[:, i]
            else:
                u_i = u_clipped[i]

            if dist_name == "uniform":
                theta_i = info["low"] + u_i * (info["high"] - info["low"])

            elif dist_name in ("gaussian", "normal"):
                theta_i = info["mu"] + info["sigma"] * ndtri(u_i)

            elif dist_name == "lognormal":
                theta_i = np.exp(info["mu"] + info["sigma"] * ndtri(u_i))

            if is_batch:
                theta[:, i] = theta_i
            else:
                theta[i] = theta_i

        return theta

    return prior_transform, param_names


def build_loglikelihood_ultranest(cfg, obs: dict, fm: Callable, param_names: List[str]) -> Callable[[np.ndarray], float]:
    """Log likelihood function for UltraNest."""

    offset_param_names, offset_group_idx, has_offsets = _extract_offset_params(cfg, obs)

    # Delta parameters
    delta_dict: Dict[str, float] = {}
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is not None:
                delta_dict[p.name] = float(val)

    # No error inflation if c is not in the config
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    OPTIONAL_DEFAULTS: Dict[str, float] = {jitter_key: -99.0}
    # Defaults of parameters that are not in the config
    cfg_names = {p.name for p in cfg.params}
    optional_defaults_active = {k: v for k, v in OPTIONAL_DEFAULTS.items() if k not in cfg_names}
    offset_sample_indices, offset_fixed_values = _build_offset_pack_arrays(
        param_names, offset_param_names, delta_dict, optional_defaults_active
    )

    def _vec_to_theta_dict(theta_vec: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Vector to dictionary, with the fixed parameters, defaults and offsets."""
        d = {name: theta_vec[i] for i, name in enumerate(param_names)}
        for k, v in delta_dict.items():
            d[k] = jnp.asarray(v, dtype=theta_vec.dtype)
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

    # Likelihood
    c_spec, o_spec = marginal_specs(cfg, obs)  # integrated out
    data_loglike = make_data_loglike(obs, jitter_key=jitter_key, offset_group_idx=offset_group_idx,
                                     has_offsets=has_offsets, c_spec=c_spec, o_spec=o_spec)

    @jax.jit
    def _loglike_jax(theta_vec: jnp.ndarray, runtime) -> jnp.ndarray:
        theta_map = _vec_to_theta_dict(theta_vec)

        return data_loglike(bind_runtime(fm, runtime)(theta_map), theta_map)

    # Arrays of the forward model
    runtime_args = runtime_args_of(fm)

    def loglike_jax(theta_vec):
        return _loglike_jax(theta_vec, runtime_args)

    # Compile the likelihood
    theta0 = _prior_center_theta0(cfg, param_names)
    _ = float(loglike_jax(jnp.asarray(theta0)))

    def loglikelihood(theta: np.ndarray) -> float:
        """Log-likelihood for the sampler, with a floor for failed models."""
        theta_vec = jnp.asarray(theta, dtype=jnp.float64)
        val = float(loglike_jax(theta_vec))
        if not np.isfinite(val):
            return LOG_FLOOR
        return val

    return loglikelihood


def run_nested_ultranest(
    cfg,
    obs: dict,
    fm: Callable,
    exp_dir: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run UltraNest, returns the samples and the evidence."""
    if not ULTRANEST_AVAILABLE:
        raise ImportError("UltraNest is not installed. Install with: pip install ultranest")

    # Settings
    un_cfg = getattr(cfg.sampling, "ultranest", None)
    if un_cfg is None:
        raise ValueError("Missing cfg.sampling.ultranest configuration.")

    n_live = int(getattr(un_cfg, "num_live_points", 500))
    dlogz = float(getattr(un_cfg, "dlogz", 0.5))
    max_iters = int(getattr(un_cfg, "max_iters", 0))
    min_num_live_points = int(getattr(un_cfg, "min_num_live_points", n_live))
    frac_remain = getattr(un_cfg, "frac_remain", None)
    show_status = bool(getattr(un_cfg, "show_status", True))
    verbose = bool(getattr(un_cfg, "verbose", True))
    resume = bool(getattr(un_cfg, "resume", False))
    # Output folder
    log_dir = Path(getattr(un_cfg, "log_dir", "ultranest_run"))
    if not log_dir.is_absolute():
        log_dir = exp_dir / log_dir
    # Step sampler
    use_stepsampler = bool(getattr(un_cfg, "use_stepsampler", False))
    stepsampler_nsteps = int(getattr(un_cfg, "stepsampler_nsteps", 30))
    stepsampler_direction = str(getattr(un_cfg, "stepsampler_direction", "mixture")).lower()

    exp_dir.mkdir(parents=True, exist_ok=True)

    # Prior and likelihood
    prior_fn, param_names = build_prior_transform_ultranest(cfg)
    loglike_fn = build_loglikelihood_ultranest(cfg, obs, fm, param_names)

    # Set up the sampler
    sampler = ReactiveNestedSampler(
        param_names,
        loglike_fn,
        prior_fn,
        vectorized=False,
        log_dir=str(log_dir),
        resume="resume" if resume else "overwrite",
    )

    # Print the settings
    print(f"[UltraNest] Running nested sampling...")
    print(f"[UltraNest] Free parameters: {len(param_names)}")
    print(f"[UltraNest] Parameter names: {param_names}")
    print(f"[UltraNest] num_live_points: {n_live}")
    print(f"[UltraNest] min_num_live_points: {min_num_live_points}")
    print(f"[UltraNest] dlogz: {dlogz}")
    print(f"[UltraNest] frac_remain: {frac_remain}")
    print(f"[UltraNest] log_dir: {log_dir}")
    print(f"[UltraNest] resume: {resume}")
    print(f"[UltraNest] use_stepsampler: {use_stepsampler}")

    # Options of the run
    run_kwargs = dict(
        min_num_live_points=min_num_live_points,
        dlogz=dlogz,
        show_status=show_status,
        viz_callback=None,
    )
    if frac_remain is not None:
        run_kwargs["frac_remain"] = float(frac_remain)
    if max_iters > 0:
        run_kwargs["max_iters"] = max_iters

    # Step sampler, for many parameters
    if use_stepsampler:
        try:
            from ultranest.stepsampler import (
                SliceSampler,
                generate_mixture_random_direction,
                generate_random_direction,
            )
        except ImportError as e:
            raise ImportError(
                "UltraNest stepsampler support is not available in this installation."
            ) from e

        # Direction of the steps
        if stepsampler_direction == "random":
            direction_fn = generate_random_direction
        elif stepsampler_direction == "mixture":
            direction_fn = generate_mixture_random_direction
        else:
            raise ValueError(
                f"Unknown stepsampler_direction={stepsampler_direction!r}. "
                f"Use 'mixture' or 'random'."
            )

        try:
            sampler.stepsampler = SliceSampler(
                nsteps=stepsampler_nsteps,
                generate_direction=direction_fn,
            )
        except TypeError:
            # Older versions
            sampler.stepsampler = SliceSampler(stepsampler_nsteps, direction_fn)

    results = sampler.run(**run_kwargs)
    sampler.print_results()

    # Save the results
    import pickle
    results_path = exp_dir / "ultranest_results.pkl"
    with open(results_path, "wb") as f:
        pickle.dump(results, f)

    if verbose:
        print(f"[UltraNest] Results saved to {results_path}")

    # Evidence
    logz = float(results.get("logz", np.nan))
    logzerr = float(results.get("logzerr", np.nan))

    evidence_info: Dict[str, Any] = {
        "logZ": logz,
        "logZ_err": logzerr,
        "ESS": float(results.get("ess", np.nan)),
        "H": float(results.get("H", np.nan)),
        "n_like": int(results.get("ncall", 0)),
        "sampler": "ultranest",
        "results_file": str(results_path),
        "n_live": min_num_live_points,
        "num_live_points_cfg": n_live,
        "min_num_live_points": min_num_live_points,
        "dlogz": dlogz,
        "log_dir": str(log_dir),
        "resumed": resume,
    }

    # Posterior samples
    if "samples" in results:
        samples = np.asarray(results["samples"], dtype=np.float64)
    elif "weighted_samples" in results and "points" in results["weighted_samples"]:
        samples = np.asarray(results["weighted_samples"]["points"], dtype=np.float64)
    else:
        raise RuntimeError("UltraNest results did not include posterior samples.")

    # Number of samples
    n_samples = samples.shape[0]

    evidence_info["n_samples"] = n_samples

    if verbose:
        print(f"[UltraNest] Posterior samples: {n_samples}")

    # Samples as a dictionary
    samples_dict: Dict[str, np.ndarray] = {name: samples[:, i] for i, name in enumerate(param_names)}

    # Delta parameters
    for param in cfg.params:
        name = param.name
        if name not in samples_dict:
            if str(getattr(param, "dist", "")).lower() == "delta":
                val = getattr(param, "value", getattr(param, "init", None))
                if val is not None:
                    samples_dict[name] = np.full((n_samples,), float(val), dtype=np.float64)

    return samples_dict, evidence_info
