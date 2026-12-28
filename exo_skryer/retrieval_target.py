"""Retrieval likelihood and prior in unconstrained (u) space, for the SMC samplers and evidence_post.

logprior_u includes the Jacobian, so that the integral of exp(loglik_u + logprior_u) over u is the evidence.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy import stats as sps
import jax
import jax.numpy as jnp

from .build_common import runtime_args_of
from .limb_asymmetry import jitter_param_name
from .likelihood import LOG_FLOOR
from .sampler_blackjax_MCMC import (
    _build_bijector,
    _build_loglik_u,
    _build_logprior_u,
    _canonical_prior_params,
    _extract_offset_params,
    _extract_params,
)

__all__ = [
    "LOG_FLOOR",
    "RetrievalTarget",
    "batched",
    "build_target",
]


# Range of the normal and lognormal priors for samplers that need limits [sigma]
_TRUNCATION_SIGMA = 6.0


def _prior_and_bounds(p) -> Tuple[Any, Tuple[float, float]]:
    """Prior distribution and limits of a parameter."""
    dist = str(getattr(p, "dist", "")).lower()
    # Prior and limits for each kind
    if dist == "uniform":
        low, high = float(p.low), float(p.high)
        return sps.uniform(loc=low, scale=high - low), (low, high)
    if dist == "log_uniform":
        low, high = float(p.low), float(p.high)
        return sps.reciprocal(low, high), (low, high)
    if dist in ("gaussian", "normal"):
        mu, sigma = float(p.mu), float(p.sigma)
        width = _TRUNCATION_SIGMA * sigma
        return sps.norm(loc=mu, scale=sigma), (mu - width, mu + width)
    if dist == "lognormal":
        mu, sigma = float(p.mu), float(p.sigma)
        width = _TRUNCATION_SIGMA * sigma
        return sps.lognorm(s=sigma, scale=float(np.exp(mu))), (
            float(np.exp(mu - width)),
            float(np.exp(mu + width)),
        )
    raise ValueError(f"Unsupported distribution '{dist}' for parameter '{p.name}'")


@dataclass(frozen=True)
class RetrievalTarget:
    names: List[str]
    bijectors: List[Any]
    priors: List[Any]  # scipy distributions, in the order of names
    loglik_u: Callable[..., jnp.ndarray]  # (u, runtime=None)
    logprior_u: Callable[[jnp.ndarray], jnp.ndarray]
    fixed: Dict[str, float]  # delta parameters and default c
    runtime: Any = None  # forward model arrays

    def logprob_u(self, u: jnp.ndarray, runtime: Any = None) -> jnp.ndarray:
        return self.loglik_u(u, runtime) + self.logprior_u(u)

    def theta_to_u(self, theta: np.ndarray) -> np.ndarray:
        theta = jnp.asarray(theta)
        return np.stack(
            [np.asarray(b.inverse(theta[:, i])) for i, b in enumerate(self.bijectors)], axis=1
        )

    def u_to_theta(self, u: np.ndarray) -> np.ndarray:
        u = jnp.asarray(u)
        return np.stack(
            [np.asarray(b.forward(u[:, i])) for i, b in enumerate(self.bijectors)], axis=1
        )

    def sample_prior_theta(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.stack([p.rvs(size=n, random_state=rng) for p in self.priors], axis=1)

    def samples_dict(self, theta: np.ndarray) -> Dict[str, np.ndarray]:
        """Samples of each parameter, including the fixed ones."""
        samples = {name: np.asarray(theta[:, i], dtype=np.float64) for i, name in enumerate(self.names)}
        for name, value in self.fixed.items():
            samples[name] = np.full((theta.shape[0],), value, dtype=np.float64)
        return samples


def build_target(cfg, obs: dict, fm: Callable) -> RetrievalTarget:
    """Build the likelihood and prior from the config."""
    # Parameters
    sampled_params, delta_dict = _extract_params(cfg)
    names = [p.name for p in sampled_params]
    offset_names, offset_idx, has_offsets = _extract_offset_params(cfg, obs)

    # Noise parameters that are integrated out
    from .likelihood import marginal_specs
    c_spec, o_spec = marginal_specs(cfg, obs)
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    defaults = {} if jitter_key in {p.name for p in cfg.params} else {jitter_key: -99.0}

    # Transforms and priors
    dists = [str(getattr(p, "dist", "")).lower() for p in sampled_params]
    bijectors = [_build_bijector(d, p) for d, p in zip(dists, sampled_params)]
    priors_tuple = tuple((d, _canonical_prior_params(d, p)) for d, p in zip(dists, sampled_params))

    return RetrievalTarget(
        names=names,
        bijectors=bijectors,
        priors=[_prior_and_bounds(p)[0] for p in sampled_params],
        loglik_u=_build_loglik_u(names, bijectors, delta_dict, defaults, obs, fm,
                                 offset_names, offset_idx, has_offsets, jitter_key,
                                 c_spec=c_spec, o_spec=o_spec),
        logprior_u=_build_logprior_u(sampled_params, bijectors, priors_tuple),
        fixed={**delta_dict, **defaults},
        runtime=runtime_args_of(fm),
    )


def batched(fn: Callable, chunk: int, runtime: Any = None) -> Callable[[np.ndarray], np.ndarray]:
    """Evaluate fn(row, runtime) on the rows of an array in batches of one size, so that it compiles once."""
    # Compile for a batch
    vectorised = jax.jit(jax.vmap(fn, in_axes=(0, None)))

    def call(x: np.ndarray) -> np.ndarray:
        """Run in batches of a fixed size, repeat the last row to fill."""
        x = np.asarray(x, dtype=np.float64)
        out = np.empty(x.shape[0], dtype=np.float64)
        for start in range(0, x.shape[0], chunk):
            rows = x[start:start + chunk]
            n = rows.shape[0]
            if n < chunk:
                rows = np.concatenate([rows, np.repeat(rows[-1:], chunk - n, axis=0)])
            out[start:start + n] = np.asarray(vectorised(rows, runtime))[:n]
        return out

    return call


def posterior_log_likelihood(
    cfg, obs: dict, fm: Callable, samples: Dict[str, np.ndarray], batch_size: int = 1
) -> np.ndarray:
    """ln L of every posterior sample, with the likelihood of the samplers. Same shape as the samples."""
    # Check that all parameters are there
    target = build_target(cfg, obs, fm)
    missing = [n for n in target.names if n not in samples]
    if missing:
        raise KeyError(f"posterior samples are missing sampled parameters {missing}")
    # Samples as rows
    if target.names:
        shape = np.shape(samples[target.names[0]])
    else:
        shape = np.shape(next(iter(samples.values())))
    theta = np.stack([np.asarray(samples[n], dtype=np.float64).reshape(-1) for n in target.names], axis=1) \
        if target.names else np.zeros((int(np.prod(shape)), 0))
    u = target.theta_to_u(theta) if target.names else theta
    # Samples on a prior limit are at infinite u
    u = np.where(np.isposinf(u), 40.0, np.where(np.isneginf(u), -40.0, u))
    n = theta.shape[0]
    ll = batched(target.loglik_u, max(1, min(int(batch_size), n)), target.runtime)(u)
    return ll.reshape(shape)
