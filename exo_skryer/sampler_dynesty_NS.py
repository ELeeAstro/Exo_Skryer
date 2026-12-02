"""
sampler_dynesty_NS.py
=====================

Dynesty nested sampling driver with JAX forward model integration.

Key points:
- Prior transform: unit cube -> physical params (no redundant "logit" handling)
- Gaussian likelihood + jitter (consistent with other samplers)
- Log-likelihood is JAX-jitted on-device; single host sync per call
- Delta parameters and optional defaults injected consistently
"""

from __future__ import annotations
from typing import Dict, Any, Tuple, List, Callable
from pathlib import Path
import pickle

import numpy as np
import jax
import jax.numpy as jnp
from .build_common import bind_runtime, runtime_args_of
from .limb_asymmetry import jitter_param_name
from .likelihood import (LOG_FLOOR, OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         marginal_specs)

try:
    import dynesty
    from dynesty import NestedSampler, DynamicNestedSampler
    from dynesty import utils as dyutils
    DYNESTY_AVAILABLE = True
except ImportError:
    DYNESTY_AVAILABLE = False
    dynesty = None
    NestedSampler = None
    DynamicNestedSampler = None


__all__ = [
    "build_prior_transform_dynesty",
    "build_loglikelihood_dynesty",
    "run_nested_dynesty",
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


def build_prior_transform_dynesty(cfg) -> Tuple[Callable[[np.ndarray], np.ndarray], List[str]]:
    """
    Build Dynesty prior transform from cfg.params.

    Supports:
      - uniform(low, high)
      - normal(mu, sigma)
      - lognormal(mu, sigma) where underlying normal is N(mu, sigma)
      - delta parameters are excluded (handled separately)

    Returns:
      prior_transform(u)->theta, param_names
    """
    from scipy.special import ndtri  # inverse standard normal CDF

    params_cfg = [p for p in cfg.params if is_sampled(p)]
    param_names = [p.name for p in params_cfg]

    def prior_transform(u: np.ndarray) -> np.ndarray:
        theta = np.empty_like(u, dtype=np.float64)

        # Avoid ndtri(0/1) -> +/- inf
        eps = 1e-300
        u = np.clip(u, eps, 1.0 - eps)

        for i, p in enumerate(params_cfg):
            dist_name = str(getattr(p, "dist", "")).lower()

            if dist_name == "uniform":
                low = float(getattr(p, "low"))
                high = float(getattr(p, "high"))
                # NOTE: dynesty already samples u ~ Uniform(0,1). Any "logit" field is irrelevant here.
                theta[i] = low + u[i] * (high - low)

            elif dist_name in ("gaussian", "normal"):
                mu = float(getattr(p, "mu"))
                sigma = float(getattr(p, "sigma"))
                theta[i] = mu + sigma * ndtri(u[i])

            elif dist_name == "lognormal":
                mu = float(getattr(p, "mu"))
                sigma = float(getattr(p, "sigma"))
                theta[i] = np.exp(mu + sigma * ndtri(u[i]))

            else:
                raise ValueError(f"Unsupported distribution '{dist_name}' for parameter '{p.name}'")

        return theta

    return prior_transform, param_names


def build_loglikelihood_dynesty(cfg, obs: dict, fm: Callable, param_names: List[str]) -> Callable[[np.ndarray], float]:
    """
    Build Dynesty log-likelihood function that wraps a JAX-jitted loglike.

    Implements Gaussian + jitter model:
      - residual r = y_obs - mu
      - inflate via sigma_jit^2 = 10^(2c) (c in log10 space)
      - reject NaNs/Infs via -inf on device, and return LOG_FLOOR on host
      - supports instrument offset parameters (offset_<group> in ppm)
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
        jitter_key: -99.0,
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

    # 'c' is guaranteed present in the theta dict: in YAML (sampled/delta) or the injected default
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

    def loglikelihood(theta: np.ndarray) -> float:
        # dynesty passes numpy float array
        theta_vec = jnp.asarray(theta, dtype=jnp.float64)
        ll = loglike_jax(theta_vec)
        val = float(ll)  # single device sync per call
        if not np.isfinite(val):
            return LOG_FLOOR
        return val

    return loglikelihood


def run_nested_dynesty(
    cfg,
    obs: dict,
    fm: Callable,
    exp_dir: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Run Dynesty nested sampling and return (samples_dict, evidence_info).
    """
    if not DYNESTY_AVAILABLE:
        raise ImportError("Dynesty is not installed. Install with: pip install dynesty")

    dy_cfg = cfg.sampling.dynesty

    nlive = int(getattr(dy_cfg, "nlive", 500))
    bound = str(getattr(dy_cfg, "bound", "multi"))
    sample = str(getattr(dy_cfg, "sample", "auto"))
    dlogz = float(getattr(dy_cfg, "dlogz", 0.5))
    maxiter = getattr(dy_cfg, "maxiter", None)
    maxcall = getattr(dy_cfg, "maxcall", None)
    bootstrap = int(getattr(dy_cfg, "bootstrap", 0))
    enlarge = getattr(dy_cfg, "enlarge", None)
    update_interval = getattr(dy_cfg, "update_interval", None)
    dynamic = bool(getattr(dy_cfg, "dynamic", False))
    print_progress = bool(getattr(dy_cfg, "print_progress", True))
    seed = int(getattr(dy_cfg, "seed", 42))

    exp_dir.mkdir(parents=True, exist_ok=True)

    prior_fn, param_names = build_prior_transform_dynesty(cfg)
    loglike_fn = build_loglikelihood_dynesty(cfg, obs, fm, param_names)
    ndim = len(param_names)

    print(f"[Dynesty] Running nested sampling...")
    print(f"[Dynesty] Free parameters: {ndim}")
    print(f"[Dynesty] Parameter names: {param_names}")
    print(f"[Dynesty] nlive: {nlive}")
    print(f"[Dynesty] bound: {bound}")
    print(f"[Dynesty] sample: {sample}")
    print(f"[Dynesty] dlogz: {dlogz}")
    print(f"[Dynesty] dynamic: {dynamic}")

    rstate = np.random.default_rng(seed)

    if dynamic:
        sampler = DynamicNestedSampler(
            loglike_fn,
            prior_fn,
            ndim,
            nlive=nlive,
            bound=bound,
            sample=sample,
            bootstrap=bootstrap,
            enlarge=enlarge,
            update_interval=update_interval,
            rstate=rstate,
        )
        sampler.run_nested(dlogz_init=dlogz, print_progress=print_progress)
    else:
        sampler = NestedSampler(
            loglike_fn,
            prior_fn,
            ndim,
            nlive=nlive,
            bound=bound,
            sample=sample,
            bootstrap=bootstrap,
            enlarge=enlarge,
            update_interval=update_interval,
            rstate=rstate,
        )
        sampler.run_nested(
            dlogz=dlogz,
            maxiter=maxiter,
            maxcall=maxcall,
            print_progress=print_progress,
        )

    results = sampler.results

    # Dynesty stores ncall per iteration; sum it for total likelihood calls.
    n_like = int(np.sum(results.ncall)) if hasattr(results, "ncall") else None

    # Kish effective sample size of the importance weights (dynesty does not store one).
    _w = np.exp(results.logwt - np.max(results.logwt))
    ess = float(np.sum(_w) ** 2 / np.sum(_w ** 2))

    evidence_info: Dict[str, Any] = {
        "logZ": float(results.logz[-1]),
        "logZ_err": float(results.logzerr[-1]),
        "ESS": ess,
        "H": float(results["information"][-1]) if "information" in results.keys() else np.nan,
        "n_like": n_like,
        "sampler": "dynesty",
        "n_live": nlive,
        "dynamic": dynamic,
    }

    print(f"[Dynesty] Evidence: {evidence_info['logZ']:.3f} ± {evidence_info['logZ_err']:.3f}")
    if n_like is not None:
        print(f"[Dynesty] Likelihood evaluations: {n_like}")
    print(f"[Dynesty] ESS: {evidence_info['ESS']}")

    # Save full results object
    results_path = exp_dir / "dynesty_results.pkl"
    with open(results_path, "wb") as f:
        pickle.dump(results, f)
    evidence_info["results_file"] = str(results_path)

    # Equal-weight posterior samples (numerically stable weights)
    logw = results.logwt - results.logz[-1]
    logw = logw - np.max(logw)
    w = np.exp(logw)
    w = w / np.sum(w)
    samples = dyutils.resample_equal(results.samples, w)
    n_samples = samples.shape[0]

    # Add n_samples to evidence_info
    evidence_info["n_samples"] = n_samples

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
