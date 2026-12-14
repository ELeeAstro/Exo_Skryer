"""
sampler_nautilus_NS.py
======================

Nautilus nested sampler driver with JAX forward-model integration.
"""

from __future__ import annotations
from typing import Dict, Any, Tuple, List, Callable
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy import stats as sps

from .build_common import bind_runtime, runtime_args_of
from .limb_asymmetry import jitter_param_name
from .likelihood import (LOG_FLOOR, OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         offset_marginal_spec)
from .likelihood_marginalise import c_marginal_spec

try:
    from nautilus import Prior, Sampler
    NAUTILUS_AVAILABLE = True
except ImportError:
    NAUTILUS_AVAILABLE = False
    Prior = None
    Sampler = None


__all__ = [
    "build_prior_nautilus",
    "build_loglikelihood_nautilus",
    "run_nested_nautilus",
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
        elif dist == "log_uniform":
            lo, hi = float(p.low), float(p.high)
            theta0[i] = float(np.sqrt(lo * hi))
        else:
            raise ValueError(f"Unsupported distribution '{dist}' for warmup")
    return theta0


def build_prior_nautilus(cfg) -> Tuple[Prior, List[str]]:
    """
    Build a Nautilus Prior from cfg.params and return (prior, free_param_names).
    """
    prior = Prior()
    param_names: List[str] = []

    for p in cfg.params:
        name = p.name
        dist = str(getattr(p, "dist", "")).lower()
        if not is_sampled(p):
            continue        # fixed, or integrated inside the likelihood (likelihood_marginalise)

        param_names.append(name)

        if dist == "uniform":
            prior.add_parameter(name, dist=(float(p.low), float(p.high)))
        elif dist in ("gaussian", "normal"):
            prior.add_parameter(name, dist=sps.norm(loc=float(p.mu), scale=float(p.sigma)))
        elif dist == "lognormal":
            prior.add_parameter(
                name,
                dist=sps.lognorm(s=float(p.sigma), scale=float(np.exp(float(p.mu)))),
            )
        elif dist == "log_uniform":
            prior.add_parameter(name, dist=sps.reciprocal(float(p.low), float(p.high)))
        else:
            raise ValueError(f"Unsupported distribution '{dist}' for parameter '{name}'")

    return prior, param_names


def build_loglikelihood_nautilus(cfg, obs: dict, fm: Callable, param_names: List[str],
                                vectorized: bool = False, batch_size: int = 32) -> Callable:
    """
    Build Nautilus log-likelihood callback: likelihood(theta_dict) -> float, or, with vectorized=True,
    likelihood(dict of 1-D arrays) -> 1-D array, evaluated with a jitted vmap in chunks of batch_size.
    """
    y_obs = jnp.asarray(obs["y"])

    offset_param_names, offset_group_idx, has_offsets = _extract_offset_params(cfg, obs)

    delta_dict: Dict[str, float] = {}
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is not None:
                delta_dict[p.name] = float(val)

    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    OPTIONAL_DEFAULTS: Dict[str, float] = {jitter_key: -99.0}
    cfg_names = {p.name for p in cfg.params}
    optional_defaults_active = {k: v for k, v in OPTIONAL_DEFAULTS.items() if k not in cfg_names}
    c_spec = c_marginal_spec(cfg, jitter_key)     # None unless the jitter has `marginalise: true`
    o_spec = offset_marginal_spec(cfg, obs)       # None unless an offset has `marginalise: true | analytic`
    if c_spec is not None:
        print(f"[Nautilus] {c_spec.name} ({c_spec.model} jitter) marginalised on a {c_spec.c_grid.size}-point grid over "
              f"[{c_spec.low:g}, {c_spec.high:g}] (not sampled)")
    if o_spec is not None:
        print(f"[Nautilus] offsets {', '.join(o_spec.names)} marginalised analytically (not sampled)")

    def _dict_to_theta_dict(theta_in: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
        dtype = y_obs.dtype
        d = {name: jnp.asarray(theta_in[name], dtype=dtype) for name in param_names}
        for k, v in delta_dict.items():
            d[k] = jnp.asarray(v, dtype=dtype)
        for k, v in optional_defaults_active.items():
            if k not in d:
                d[k] = jnp.asarray(v, dtype=dtype)
        if has_offsets:
            d[OFFSET_VECTOR_KEY] = jnp.stack([d[name] for name in offset_param_names])
        return d

    data_loglike = make_data_loglike(obs, jitter_key=jitter_key, offset_group_idx=offset_group_idx,
                                     has_offsets=has_offsets, c_spec=c_spec, o_spec=o_spec)

    @jax.jit
    def _loglike_jax(theta_map: Dict[str, jnp.ndarray], runtime) -> jnp.ndarray:
        return data_loglike(bind_runtime(fm, runtime)(theta_map), theta_map)

    runtime_args = runtime_args_of(fm)

    def loglike_jax(theta_map):
        return _loglike_jax(theta_map, runtime_args)

    theta0 = _prior_center_theta0(cfg, param_names)
    theta0_map = {name: jnp.asarray(theta0[i], dtype=y_obs.dtype) for i, name in enumerate(param_names)}
    theta0_map.update({k: jnp.asarray(v, dtype=y_obs.dtype) for k, v in delta_dict.items()})
    theta0_map.update({k: jnp.asarray(v, dtype=y_obs.dtype) for k, v in optional_defaults_active.items()})
    if has_offsets:
        theta0_map[OFFSET_VECTOR_KEY] = jnp.stack([theta0_map[name] for name in offset_param_names])
    _ = float(loglike_jax(theta0_map))

    if vectorized:
        # Nautilus passes a dict of 1-D arrays (one entry per point). Evaluate in fixed-size, padded chunks with a
        # jitted vmap, so the model compiles once whatever the batch length.
        _loglike_batch = jax.jit(jax.vmap(_loglike_jax, in_axes=(0, None)))
        chunk = int(batch_size)

        def loglikelihood_batch(theta_dict: Dict[str, Any]) -> np.ndarray:
            n = int(np.shape(theta_dict[param_names[0]])[0])
            out = np.empty(n, dtype=np.float64)
            for start in range(0, n, chunk):
                stop = min(start + chunk, n)
                m = stop - start
                rows = {}
                for name in param_names:
                    a = np.asarray(theta_dict[name][start:stop], dtype=np.float64)
                    if m < chunk:
                        a = np.concatenate([a, np.repeat(a[-1:], chunk - m)])
                    rows[name] = a
                d = {name: jnp.asarray(rows[name], dtype=y_obs.dtype) for name in param_names}
                for k, v in delta_dict.items():
                    d[k] = jnp.full((chunk,), v, dtype=y_obs.dtype)
                for k, v in optional_defaults_active.items():
                    if k not in d:
                        d[k] = jnp.full((chunk,), v, dtype=y_obs.dtype)
                if has_offsets:
                    d[OFFSET_VECTOR_KEY] = jnp.stack([d[name] for name in offset_param_names], axis=-1)
                out[start:stop] = np.asarray(_loglike_batch(d, runtime_args))[:m]
            out[~np.isfinite(out)] = LOG_FLOOR
            return out

        # Compile the batched likelihood now, so the first sampler call is not counted as sampling time.
        _ = loglikelihood_batch({name: np.full(1, theta0[i]) for i, name in enumerate(param_names)})
        return loglikelihood_batch

    def loglikelihood(theta_dict: Dict[str, Any]) -> float:
        theta_map = _dict_to_theta_dict(theta_dict)
        val = float(loglike_jax(theta_map))
        if not np.isfinite(val):
            return LOG_FLOOR
        return val

    return loglikelihood


def run_nested_nautilus(
    cfg,
    obs: dict,
    fm: Callable,
    exp_dir: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Run Nautilus nested sampling and return (samples_dict, evidence_info).
    """
    if not NAUTILUS_AVAILABLE:
        raise ImportError("Nautilus is not installed. Install with: pip install nautilus-sampler")

    ncfg = getattr(cfg.sampling, "nautilus", None)
    if ncfg is None:
        raise ValueError("Missing cfg.sampling.nautilus configuration.")

    exp_dir.mkdir(parents=True, exist_ok=True)

    prior, param_names = build_prior_nautilus(cfg)
    vectorized = bool(getattr(ncfg, "vectorized", False))
    # CPU worker processes for nautilus' own work (network training, sampling the bounds). The likelihood always
    # stays in this process (GPU), so the pool is passed as (likelihood pool, sampler pool) = (None, n).
    pool_sampler = getattr(ncfg, "pool", None)
    pool_sampler = int(pool_sampler) if pool_sampler not in (None, 0, 1) else None
    batch_size = int(getattr(ncfg, "batch_size", None) or 32)
    loglike_fn = build_loglikelihood_nautilus(cfg, obs, fm, param_names, vectorized=vectorized, batch_size=batch_size)

    n_live = int(getattr(ncfg, "n_live", 1000))
    n_update = getattr(ncfg, "n_update", None)
    if n_update is not None:
        n_update = int(n_update)
    split_threshold = int(getattr(ncfg, "split_threshold", 100))
    n_networks = int(getattr(ncfg, "n_networks", 4))
    n_batch = getattr(ncfg, "n_batch", None)
    if n_batch is not None:
        n_batch = int(n_batch)
    n_like_new_bound = getattr(ncfg, "n_like_new_bound", None)
    if n_like_new_bound is not None:
        n_like_new_bound = int(n_like_new_bound)
    seed = getattr(ncfg, "seed", None)
    if seed is not None:
        seed = int(seed)
    filepath = getattr(ncfg, "filepath", None)
    resume = bool(getattr(ncfg, "resume", False))
    verbose = bool(getattr(ncfg, "verbose", True))

    f_live = float(getattr(ncfg, "f_live", 0.01))
    n_shell = int(getattr(ncfg, "n_shell", 1))
    n_eff = getattr(ncfg, "n_eff", None)
    if n_eff is not None:
        n_eff = float(n_eff)
    n_like_max = getattr(ncfg, "n_like_max", None)
    if n_like_max is not None:
        n_like_max = int(n_like_max)
    discard_exploration = bool(getattr(ncfg, "discard_exploration", False))
    timeout = getattr(ncfg, "timeout", None)
    if timeout is not None:
        timeout = float(timeout)
    equal_weight = bool(getattr(ncfg, "equal_weight", True))

    if filepath is None:
        filepath_use = str(exp_dir / "nautilus_checkpoint.hdf5")
    else:
        filepath_path = Path(filepath)
        if not filepath_path.is_absolute():
            filepath_path = (exp_dir / filepath_path)
        filepath_use = str(filepath_path)
    Path(filepath_use).parent.mkdir(parents=True, exist_ok=True)

    print(f"[Nautilus] Running nested sampling...")
    print(f"[Nautilus] Free parameters: {len(param_names)}")
    print(f"[Nautilus] Parameter names: {param_names}")
    print(f"[Nautilus] n_live: {n_live}")
    print(f"[Nautilus] f_live: {f_live}")
    print(f"[Nautilus] n_shell: {n_shell}")
    print(f"[Nautilus] checkpoint_file: {filepath_use}")
    print(f"[Nautilus] resume: {resume}")
    print(f"[Nautilus] vectorized: {vectorized}" + (f" (batch_size {batch_size}, n_batch {n_batch})" if vectorized else ""))
    print(f"[Nautilus] sampler pool: {pool_sampler or 'none (single process)'}")

    sampler_kwargs: Dict[str, Any] = dict(
        prior=prior,
        likelihood=loglike_fn,
        n_live=n_live,
        n_update=n_update,
        split_threshold=split_threshold,
        n_networks=n_networks,
        n_batch=n_batch,
        n_like_new_bound=n_like_new_bound,
        vectorized=vectorized,
        pass_dict=True,
        pool=None if pool_sampler is None else (None, pool_sampler),
        seed=seed,
        filepath=filepath_use,
        resume=resume,
    )
    checkpoint_existed = Path(filepath_use).exists()
    try:
        sampler = Sampler(**sampler_kwargs)
    except TypeError:
        # Compatibility fallback for versions without pass_dict.
        sampler_kwargs.pop("pass_dict", None)
        sampler = Sampler(**sampler_kwargs)
    # Calls in the loaded checkpoint (> 0 only if one was loaded)
    n_like_resumed = int(getattr(sampler, "n_like", 0) or 0)
    resumed = bool(resume and checkpoint_existed and n_like_resumed > 0)
    print(f"[Nautilus] {'resumed from checkpoint at ' + format(n_like_resumed, ',') + ' calls' if resumed else 'fresh start'}")

    run_kwargs: Dict[str, Any] = dict(
        f_live=f_live,
        n_shell=n_shell,
        discard_exploration=discard_exploration,
        verbose=verbose,
    )
    if n_eff is not None:
        run_kwargs["n_eff"] = n_eff
    if n_like_max is not None:
        run_kwargs["n_like_max"] = n_like_max
    if timeout is not None:
        run_kwargs["timeout"] = timeout

    _ = sampler.run(**run_kwargs)

    # Extract posterior samples. nautilus' equal-weight output keeps each point with probability
    # w / max(w), i.e. ~sum(w) / max(w) samples, which one heavy point can collapse to a few hundred
    # even at n_eff ~ 1e4. equal_weight_boost (default: n_eff / that count) resamples to ~n_eff
    # equal-weight samples (with repeats), as dynesty's resample_equal does.
    post_kwargs: Dict[str, Any] = {}
    if equal_weight:
        _, log_w_all, _ = sampler.posterior(equal_weight=False)
        n_plain = float(np.sum(np.exp(log_w_all - np.max(log_w_all))))
        boost = getattr(ncfg, "equal_weight_boost", None)
        boost = float(boost) if boost is not None else max(1.0, float(sampler.n_eff) / n_plain)
        post_kwargs["equal_weight_boost"] = boost
        print(f"[Nautilus] equal-weight resampling: boost {boost:.1f} (~{n_plain * boost:.0f} samples, "
              f"n_eff {float(sampler.n_eff):.0f})")
    try:
        points, log_w, log_l = sampler.posterior(return_as_dict=True, equal_weight=equal_weight, **post_kwargs)
    except TypeError:
        # Compatibility fallback for older versions lacking return_as_dict.
        points, log_w, log_l = sampler.posterior(equal_weight=equal_weight)
        if not isinstance(points, dict):
            arr = np.asarray(points, dtype=np.float64)
            points = {name: arr[:, i] for i, name in enumerate(param_names)}

    n_samples = len(next(iter(points.values()))) if len(points) > 0 else 0

    samples_dict: Dict[str, np.ndarray] = {}
    for name in param_names:
        samples_dict[name] = np.asarray(points[name], dtype=np.float64)

    # Add fixed/delta parameters
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is not None:
                samples_dict[p.name] = np.full((n_samples,), float(val), dtype=np.float64)

    # Add optional defaults if active
    cfg_names = {p.name for p in cfg.params}
    if "c" not in cfg_names and "c" not in samples_dict:
        samples_dict["c"] = np.full((n_samples,), -99.0, dtype=np.float64)

    evidence_info: Dict[str, Any] = {
        "logZ": float(getattr(sampler, "log_z", np.nan)),
        "logZ_err": np.nan,
        "ESS": float(getattr(sampler, "n_eff", np.nan)),
        "n_like": int(getattr(sampler, "n_like", 0)) if hasattr(sampler, "n_like") else np.nan,
        "n_samples": int(n_samples),
        "sampler": "nautilus",
        "n_live": n_live,
        "f_live": f_live,
        "n_shell": n_shell,
        "checkpoint_file": filepath_use,
        "resume_requested": resume,
        "resumed": resumed,                   # checkpoint loaded
        "n_like_resumed": n_like_resumed,     # calls in checkpoint (included in n_like)
    }

    if verbose:
        print(f"[Nautilus] Evidence: {evidence_info['logZ']:.3f}")
        print(f"[Nautilus] Posterior samples: {n_samples}")

    return samples_dict, evidence_info
