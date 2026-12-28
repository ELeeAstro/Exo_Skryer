"""nessai nested sampling (normalising flow proposals)."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Tuple
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from .build_common import bind_runtime, runtime_args_of
from .limb_asymmetry import jitter_param_name
from .likelihood import (LOG_FLOOR, OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         marginal_specs)
from .retrieval_target import _prior_and_bounds

try:
    from nessai.flowsampler import FlowSampler
    from nessai.model import Model
    from nessai.utils import configure_logger
    NESSAI_AVAILABLE = True
except ImportError:
    NESSAI_AVAILABLE = False
    FlowSampler = None
    Model = object
    configure_logger = None


__all__ = [
    "build_loglikelihood_nessai",
    "build_model_nessai",
    "run_nested_nessai",
]


def _fixed_params(cfg) -> Dict[str, float]:
    """Values of the delta parameters."""
    fixed: Dict[str, float] = {}
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is None:
                raise ValueError(f"Delta parameter '{p.name}' needs 'value' or 'init'.")
            fixed[p.name] = float(val)
    return fixed


def build_loglikelihood_nessai(cfg, obs: dict, fm: Callable, theta0: Dict[str, float]) -> Callable:
    """Log likelihood function for nessai, compiled at theta0."""
    offset_param_names, offset_group_idx, has_offsets = extract_offset_params(cfg, obs)

    # Fixed parameters, and no error inflation if c is not in the config
    fixed = _fixed_params(cfg)
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    if jitter_key not in {p.name for p in cfg.params}:
        fixed[jitter_key] = -99.0

    # Likelihood
    c_spec, o_spec = marginal_specs(cfg, obs)  # integrated out
    data_loglike = make_data_loglike(obs, jitter_key=jitter_key, offset_group_idx=offset_group_idx,
                                     has_offsets=has_offsets, c_spec=c_spec, o_spec=o_spec)

    @jax.jit
    def _loglike_jax(theta_map: Dict[str, jnp.ndarray], runtime) -> jnp.ndarray:
        return data_loglike(bind_runtime(fm, runtime)(theta_map), theta_map)

    # Arrays of the forward model
    runtime_args = runtime_args_of(fm)

    def loglikelihood(theta: Dict[str, float]) -> float:
        """Log-likelihood of one point, with a floor for failed models."""
        d = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in {**theta, **fixed}.items()}
        if has_offsets:
            d[OFFSET_VECTOR_KEY] = jnp.stack([d[name] for name in offset_param_names])
        val = float(_loglike_jax(d, runtime_args))
        return val if np.isfinite(val) else LOG_FLOOR

    # Compile the likelihood
    _ = loglikelihood(theta0)

    return loglikelihood


class _RetrievalModel(Model):
    """Prior and likelihood for nessai."""

    # One point at a time
    allow_vectorised = False

    def __init__(self, priors: Dict[str, Any], bounds: Dict[str, Tuple[float, float]], loglike: Callable):
        self.names = list(priors)
        self.bounds = bounds
        self._priors = priors
        self._loglike = loglike

    def log_prior(self, x):
        """Log prior, minus infinity outside the limits."""
        with np.errstate(divide="ignore"):
            log_p = np.log(self.in_bounds(x), dtype="float")
        for name, prior in self._priors.items():
            log_p = log_p + prior.logpdf(x[name])
        return log_p

    def log_likelihood(self, x):
        return self._loglike({name: float(np.squeeze(x[name])) for name in self.names})


def build_model_nessai(cfg, obs: dict, fm: Callable) -> Tuple[_RetrievalModel, List[str]]:
    """Build the nessai model, and the parameter names."""
    priors: Dict[str, Any] = {}
    bounds: Dict[str, Tuple[float, float]] = {}
    for p in cfg.params:
        if not is_sampled(p):
            continue
        priors[p.name], bounds[p.name] = _prior_and_bounds(p)

    param_names = list(priors)
    theta0 = {name: float(prior.median()) for name, prior in priors.items()}
    loglike = build_loglikelihood_nessai(cfg, obs, fm, theta0)
    return _RetrievalModel(priors, bounds, loglike), param_names


def run_nested_nessai(
    cfg,
    obs: dict,
    fm: Callable,
    exp_dir: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run nessai, returns the samples and the evidence."""
    if not NESSAI_AVAILABLE:
        raise ImportError('nessai is not installed, but it is a required dependency: reinstall Exo Skryer '
                          '(pixi install, or python -m pip install -e .)')

    # Settings
    ncfg = getattr(cfg.sampling, "nessai", None)
    if ncfg is None:
        raise ValueError("Missing cfg.sampling.nessai configuration.")

    nlive = int(getattr(ncfg, "nlive", 2000))
    stopping = float(getattr(ncfg, "stopping", 0.1))
    seed = int(getattr(ncfg, "seed", 42))
    max_iteration = getattr(ncfg, "max_iteration", None)
    resume = bool(getattr(ncfg, "resume", False))
    checkpointing = bool(getattr(ncfg, "checkpointing", True))
    checkpoint_interval = int(getattr(ncfg, "checkpoint_interval", 600))
    pytorch_threads = int(getattr(ncfg, "pytorch_threads", 1))
    plot = bool(getattr(ncfg, "plot", False))
    log_level = str(getattr(ncfg, "log_level", "INFO")).upper()

    # Output folder
    output = Path(getattr(ncfg, "output", "nessai_run"))
    if not output.is_absolute():
        output = exp_dir / output
    output.mkdir(parents=True, exist_ok=True)

    # Prior and likelihood
    model, param_names = build_model_nessai(cfg, obs, fm)

    # Print the settings
    print(f"[nessai] Running nested sampling...")
    print(f"[nessai] Free parameters: {len(param_names)}")
    print(f"[nessai] Parameter names: {param_names}")
    print(f"[nessai] nlive: {nlive}")
    print(f"[nessai] stopping: {stopping}")
    print(f"[nessai] output: {output}")
    print(f"[nessai] resume: {resume}")

    configure_logger(output=str(output), log_level=log_level)

    # Run
    sampler_kwargs: Dict[str, Any] = dict(
        output=str(output),
        resume=resume,
        nlive=nlive,
        stopping=stopping,
        seed=seed,
        checkpointing=checkpointing,
        checkpoint_interval=checkpoint_interval,
        pytorch_threads=pytorch_threads,
        plot=plot,
    )
    if max_iteration is not None:
        sampler_kwargs["max_iteration"] = int(max_iteration)

    sampler = FlowSampler(model, **sampler_kwargs)
    sampler.run(plot=plot)

    # Posterior samples
    posterior = sampler.posterior_samples
    n_samples = int(posterior.size)

    samples_dict: Dict[str, np.ndarray] = {
        name: np.asarray(posterior[name], dtype=np.float64) for name in param_names
    }

    # Delta parameters
    for name, val in _fixed_params(cfg).items():
        samples_dict[name] = np.full((n_samples,), val, dtype=np.float64)

    # No error inflation if c is not in the config
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    if jitter_key not in {p.name for p in cfg.params}:
        samples_dict[jitter_key] = np.full((n_samples,), -99.0, dtype=np.float64)

    # ESS from the weights
    log_w = np.asarray(sampler.ns.state.log_posterior_weights, dtype=np.float64)
    ess = float(np.exp(2.0 * logsumexp(log_w) - logsumexp(2.0 * log_w)))

    # Evidence
    evidence_info: Dict[str, Any] = {
        "logZ": float(sampler.log_evidence),
        "logZ_err": float(sampler.log_evidence_error),
        "ESS": ess,
        "n_samples": n_samples,
        "sampler": "nessai",
        "nlive": nlive,
        "stopping": stopping,
        "output": str(output),
        "resumed": resume,
    }

    print(f"[nessai] ESS: {int(ess)}")
    print(f"[nessai] logZ estimate: {evidence_info['logZ']:.2f} ± {evidence_info['logZ_err']:.2f}")
    print(f"[nessai] Posterior samples: {n_samples}")

    return samples_dict, evidence_info
