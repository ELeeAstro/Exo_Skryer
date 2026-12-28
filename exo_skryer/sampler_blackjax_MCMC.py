"""BlackJAX NUTS sampler, in unconstrained (u) space."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List

import jax
import jax.numpy as jnp
import blackjax
from .build_common import bind_runtime
from .limb_asymmetry import jitter_param_name
from .likelihood import (OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         marginal_specs)

__all__ = [
    "run_nuts_blackjax"
]

@dataclass(frozen=True)
class Bijector:
    forward: Callable[[jnp.ndarray], jnp.ndarray]
    inverse: Callable[[jnp.ndarray], jnp.ndarray]
    log_abs_det_jac: Callable[[jnp.ndarray], jnp.ndarray]


def _identity_bijector() -> Bijector:
    return Bijector(
        forward=lambda u: u,
        inverse=lambda x: x,
        log_abs_det_jac=lambda u: jnp.zeros_like(u),
    )


def _log_bijector() -> Bijector:
    return Bijector(
        forward=lambda u: jnp.exp(u),
        inverse=lambda x: jnp.log(x),
        log_abs_det_jac=lambda u: u,
    )


def _logit_bijector(low: float, high: float) -> Bijector:
    """Map low to high onto the real line."""
    lower = float(low)
    upper = float(high)
    width = upper - lower
    if not width > 0:
        raise ValueError("logit bounds must satisfy high > low")

    # u to parameter
    def forward(u):
        s = jax.nn.sigmoid(u)
        return lower + width * s

    # Parameter to u, not exactly at the limits
    def inverse(x):
        y = (x - lower) / width
        y = jnp.clip(y, 1e-12, 1 - 1e-12)
        return jnp.log(y) - jnp.log1p(-y)

    # log of the derivative
    def log_det(u):
        s = jax.nn.sigmoid(u)
        s = jnp.clip(s, 1e-12, 1 - 1e-12)
        return jnp.log(width) + jnp.log(s) + jnp.log1p(-s)

    return Bijector(forward=forward, inverse=inverse, log_abs_det_jac=log_det)


def _logit_log_bijector(low: float, high: float) -> Bijector:
    """Map u to [low, high], logit in log(theta). The limits are reached smoothly."""
    lower = float(low)
    upper = float(high)
    if not (upper > lower > 0):
        raise ValueError("log bounds must satisfy 0 < low < high")

    # Limits in log space
    log_low = jnp.log(lower)
    width = jnp.log(upper) - log_low

    # u to parameter
    def forward(u):
        return jnp.exp(log_low + width * jax.nn.sigmoid(u))

    # Parameter to u, not exactly at the limits
    def inverse(theta):
        y = (jnp.log(theta) - log_low) / width
        y = jnp.clip(y, 1e-12, 1 - 1e-12)
        return jnp.log(y) - jnp.log1p(-y)

    # log of the derivative
    def log_det(u):
        s = jax.nn.sigmoid(u)
        return jnp.log(width) + jax.nn.log_sigmoid(u) + jax.nn.log_sigmoid(-u) + log_low + width * s

    return Bijector(forward=forward, inverse=inverse, log_abs_det_jac=log_det)


def _normal_logpdf(x, mu, sigma):
    z = (x - mu) / sigma
    return -0.5 * (z * z + jnp.log(2 * jnp.pi) + 2 * jnp.log(sigma))


def _lognormal_logpdf(x, mu, sigma):
    return jnp.where(
        x > 0,
        _normal_logpdf(jnp.log(x), mu, sigma) - jnp.log(x),
        -jnp.inf,
    )


def _uniform_logpdf(x, low, high):
    inside = (x >= low) & (x <= high)
    return jnp.where(inside, -jnp.log(high - low), -jnp.inf)


def _log_uniform_logpdf(x, low, high):
    inside = (x >= low) & (x <= high) & (x > 0)
    norm = jnp.log(jnp.log(high) - jnp.log(low))
    return jnp.where(inside, -jnp.log(x) - norm, -jnp.inf)


def _evaluate_prior_logpdf(dist: str, theta, params: dict) -> jnp.ndarray:
    selector = dist.lower()
    if selector in ("gaussian", "normal"):
        return _normal_logpdf(theta, params["mu"], params["sigma"])
    if selector == "lognormal":
        return _lognormal_logpdf(theta, params["mu"], params["sigma"])
    if selector == "uniform":
        return _uniform_logpdf(theta, params["low"], params["high"])
    if selector == "log_uniform":
        return _log_uniform_logpdf(theta, params["low"], params["high"])
    if selector == "delta":
        return jnp.array(0.0)
    return jnp.array(-jnp.inf)


def _infer_transform(dist: str, param) -> str:
    requested = getattr(param, "transform", None)
    if requested is not None:
        value = str(requested).lower()
        if value in {"identity", "log", "logit"}:
            return value
        raise ValueError(f"Unknown transform '{requested}' for param '{getattr(param,'name','?')}'")
    selector = dist.lower()
    if selector in {"uniform", "truncnormal"}:
        return "logit"
    if selector == "log_uniform":
        return "log"
    return "identity"


def _default_init(dist: str, param) -> float:
    """Starting value, from init or the centre of the prior."""
    if getattr(param, "init", None) is not None:
        return float(param.init)
    selector = dist.lower()
    if selector in {"gaussian", "normal"}:
        return float(getattr(param, "mu"))
    if selector in {"uniform"}:
        low = float(getattr(param, "low"))
        high = float(getattr(param, "high"))
        return 0.5 * (low + high)
    if selector == "log_uniform":
        low = float(getattr(param, "low"))
        high = float(getattr(param, "high"))
        return float(jnp.sqrt(low * high))
    if selector == "delta":
        value = getattr(param, "value", getattr(param, "init", None))
        if value is None:
            raise ValueError(f"delta param '{getattr(param,'name','?')}' needs 'value' or 'init'")
        return float(value)
    if selector == "lognormal":
        return float(jnp.exp(getattr(param, "mu")))
    raise ValueError(f"Param '{getattr(param,'name','?')}' requires 'init' or an inferable default for dist '{dist}'")


def _canonical_prior_params(dist: str, param) -> dict:
    selector = dist.lower()
    if selector in {"gaussian", "normal"}:
        return {"mu": float(param.mu), "sigma": float(param.sigma)}
    if selector in {"uniform", "log_uniform"}:
        return {"low": float(param.low), "high": float(param.high)}
    if selector == "lognormal":
        return {"mu": float(param.mu), "sigma": float(param.sigma)}
    if selector == "delta":
        return {}
    raise ValueError(f"Unsupported dist '{dist}' for param '{getattr(param,'name','?')}'")


def _extract_params(cfg):
    """Sampled parameters, and values of the delta parameters."""
    sampled = []
    delta_dict = {}
    for p in cfg.params:
        dist = str(getattr(p, "dist", "")).lower()
        if dist == "delta":
            value = getattr(p, "value", getattr(p, "init", None))
            if value is None:
                raise ValueError(f"delta param '{p.name}' needs 'value' or 'init'")
            delta_dict[p.name] = float(value)
        elif is_sampled(p):
            sampled.append(p)
    return sampled, delta_dict


_extract_offset_params = extract_offset_params


def _build_bijector(dist: str, param) -> Bijector:
    """Transform between u and the parameter."""
    # Choose the transform
    transform = _infer_transform(dist, param)
    if transform == "identity":
        return _identity_bijector()
    elif transform == "log":
        low = getattr(param, "low", None)
        high = getattr(param, "high", None)
        if low is not None and high is not None:
            return _logit_log_bijector(float(low), float(high))
        else:
            return _log_bijector()
    elif transform == "logit":
        low = float(getattr(param, "low"))
        high = float(getattr(param, "high"))
        return _logit_bijector(low, high)
    else:
        raise ValueError(f"Unknown transform '{transform}' for param '{getattr(param,'name','?')}'")


def _compute_init_u(param, bijector: Bijector) -> float:
    """Initial value in u space."""
    dist = str(getattr(param, "dist", "")).lower()
    init_theta = _default_init(dist, param)
    # The gradient is zero on a prior limit, so start inside it
    transform = _infer_transform(dist, param)
    low = getattr(param, "low", None)
    high = getattr(param, "high", None)
    if transform in ("logit", "log") and low is not None and high is not None:
        low = float(low)
        high = float(high)
        if transform == "logit":
            margin = 1e-3 * (high - low)
            clipped = min(max(init_theta, low + margin), high - margin)
        else:
            margin = (high / low) ** 1e-3
            clipped = min(max(init_theta, low * margin), high / margin)
        if clipped != init_theta:
            print(
                f"[warn] init={init_theta} for '{getattr(param, 'name', '?')}' is on "
                f"or outside its bounds [{low}, {high}]; starting at {clipped:.6g}."
            )
            init_theta = clipped
    # Parameter to u
    init_arr = jnp.asarray(init_theta)
    return float(bijector.inverse(init_arr))


def _build_logprior_u(sampled_params, bijectors, priors_tuple):
    """Log prior in u space, with the Jacobian."""
    def logprior_u(u_vec: jnp.ndarray) -> jnp.ndarray:
        logp = 0.0
        for i, (dist_i, params_i) in enumerate(priors_tuple):
            theta_i = bijectors[i].forward(u_vec[i])
            logp += _evaluate_prior_logpdf(dist_i, theta_i, params_i)
            logp += bijectors[i].log_abs_det_jac(u_vec[i])
        return logp
    return logprior_u


def _build_loglik_u(sampled_names, bijectors, delta_dict, optional_defaults_active, obs, fm,
                    offset_param_names, offset_group_idx, has_offsets, jitter_key, c_spec=None, o_spec=None):
    """Log likelihood in u space."""
    data_loglike = make_data_loglike(obs, jitter_key=jitter_key, offset_group_idx=offset_group_idx,
                                     has_offsets=has_offsets, c_spec=c_spec, o_spec=o_spec)

    def loglik_u(u_vec: jnp.ndarray, runtime=None) -> jnp.ndarray:
        """Log-likelihood in the transformed parameters."""
        # Transform and add the fixed parameters
        theta_map = {sampled_names[i]: bijectors[i].forward(u_vec[i]) for i in range(len(sampled_names))}
        theta_map.update(delta_dict)
        # Defaults and offsets
        for k, v in optional_defaults_active.items():
            if k not in theta_map:
                theta_map[k] = jnp.asarray(v)
        if has_offsets:
            theta_map[OFFSET_VECTOR_KEY] = jnp.stack([theta_map[name] for name in offset_param_names])

        return data_loglike(bind_runtime(fm, runtime)(theta_map), theta_map)

    return loglik_u


def _run_blackjax_single_chain(
    logprob: Callable,
    init_u: jnp.ndarray,
    sampled_names: List[str],
    bijectors: List[Bijector],
    delta_dict: Dict[str, float],
    warmup: int,
    draws: int,
    seed: int,
) -> Dict[str, jnp.ndarray]:
    """Run one NUTS chain in u space, returns the samples of each parameter."""
    warmup_key, sample_key = jax.random.split(jax.random.key(int(seed)))

    # Compile logprob before the progress bar, which adds a callback to every lax.scan it finds
    logprob = jax.jit(logprob)
    jax.block_until_ready(jax.value_and_grad(logprob)(init_u))

    # Step size and mass matrix
    wa = blackjax.window_adaptation(blackjax.nuts, logprob)
    with blackjax.progress_bar(label="NUTS warmup", print_rate=1):
        (state, parameters), _ = wa.run(warmup_key, init_u, num_steps=int(warmup))

    # Compile one step
    step_fn = blackjax.nuts(logprob, **parameters).step
    kernel = jax.jit(step_fn)

    @jax.jit
    def one_step(st, rng):
        st, info = kernel(rng, st)
        return st, (st.position, info.acceptance_rate, info.is_divergent, info.num_integration_steps)

    # Sampling
    keys = jax.random.split(sample_key, int(draws))

    with blackjax.progress_bar(label="NUTS sampling", print_rate=1):
        _, (u, accept, divergent, n_steps) = jax.lax.scan(one_step, state, keys)  # u: (draws, dim_free)

    print(
        f"[blackjax_nuts] step size: {float(parameters['step_size']):.3g}, "
        f"mean acceptance: {float(accept.mean()):.3f}, "
        f"divergences: {int(divergent.sum())}/{int(draws)}, "
        f"mean leapfrog steps: {float(n_steps.mean()):.1f}"
    )

    # u to parameter
    out: Dict[str, jnp.ndarray] = {}
    for i, name in enumerate(sampled_names):
        out[name] = bijectors[i].forward(u[:, i])  # (draws,)

    # Delta parameters
    for k, v in delta_dict.items():
        out[k] = jnp.full((int(draws),), v)

    return out


def run_nuts_blackjax(cfg, obs: dict, fm: Callable, exp_dir) -> Dict[str, jnp.ndarray]:
    """BlackJAX NUTS sampler (sampling.nuts), one chain.

    Parameters
    ----------
    cfg : namespace
        Config with sampling.nuts and params.
    obs : dict
        Observational data.
    fm : callable
        Forward model, fm(theta) -> spectrum.
    exp_dir : path
        Not used.

    Returns
    -------
    dict
        Samples (draws,) of each parameter.
    """
    # Settings
    nuts_cfg = cfg.sampling.nuts
    warmup = int(nuts_cfg.warmup)
    draws = int(nuts_cfg.draws)
    seed = int(nuts_cfg.seed)
    chains = int(getattr(nuts_cfg, "chains", 1))

    if chains != 1:
        raise NotImplementedError("BlackJAX driver currently supports chains=1 only.")

    # Parameters
    sampled_params, delta_dict = _extract_params(cfg)
    sampled_names = [p.name for p in sampled_params]

    offset_param_names, offset_group_idx, has_offsets = _extract_offset_params(cfg, obs)

    # No error inflation if c is not in the config
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    OPTIONAL_DEFAULTS: Dict[str, float] = {jitter_key: -99.0}
    cfg_names = {p.name for p in cfg.params}
    optional_defaults_active = {k: v for k, v in OPTIONAL_DEFAULTS.items() if k not in cfg_names}

    # Transforms and priors
    bijectors = [_build_bijector(str(getattr(p, "dist", "")).lower(), p) for p in sampled_params]

    priors_tuple = tuple([
        (str(getattr(p, "dist", "")).lower(), _canonical_prior_params(str(getattr(p, "dist", "")).lower(), p))
        for p in sampled_params
    ])

    # Initial values
    init_u = jnp.array([_compute_init_u(p, bij) for p, bij in zip(sampled_params, bijectors)])

    # Prior and likelihood
    logprior_u = _build_logprior_u(sampled_params, bijectors, priors_tuple)
    c_spec, o_spec = marginal_specs(cfg, obs)
    loglik_u = _build_loglik_u(sampled_names, bijectors, delta_dict, optional_defaults_active, obs, fm,
                               offset_param_names, offset_group_idx, has_offsets, jitter_key,
                               c_spec=c_spec, o_spec=o_spec)

    def logprob(u):
        return loglik_u(u) + logprior_u(u)

    # Run the chain
    samples = _run_blackjax_single_chain(
        logprob=logprob,
        init_u=init_u,
        sampled_names=sampled_names,
        bijectors=bijectors,
        delta_dict=delta_dict,
        warmup=warmup,
        draws=draws,
        seed=seed,
    )

    return samples
