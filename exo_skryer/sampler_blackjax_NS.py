"""BlackJAX nested sampling (nested slice sampling)."""

from __future__ import annotations
from functools import partial
from typing import Dict, Any, Tuple, List
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
import blackjax
from blackjax.ns.base import init_state_strategy
from blackjax.ns.nss import init as ns_init, live_covariance_factor
from anesthetic import NestedSamples
import distrax
from .build_common import bind_runtime, runtime_args_of
from .limb_asymmetry import jitter_param_name
from .likelihood import (OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         marginal_specs)

__all__ = [
    "build_joint_prior_distrax",
    "run_nested_blackjax",
]

_extract_offset_params = extract_offset_params


def _collect_delta_and_defaults(cfg) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Fixed parameters and defaults."""
    # Delta parameters
    delta_dict: Dict[str, float] = {}
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is None:
                raise ValueError(f"Delta parameter '{p.name}' needs 'value' or 'init'.")
            delta_dict[p.name] = float(val)

    # No error inflation if c is not in the config
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    OPTIONAL_DEFAULTS: Dict[str, float] = {jitter_key: -99.0}
    cfg_names = {p.name for p in cfg.params}
    defaults_active = {k: v for k, v in OPTIONAL_DEFAULTS.items() if k not in cfg_names}

    return delta_dict, defaults_active


def build_joint_prior_distrax(cfg) -> Tuple[distrax.Distribution, List[str]]:
    """Prior of all sampled parameters, and their names.

    transform: logit samples z from Logistic(0, 1) with theta = low + (high - low) sigmoid(z), also a uniform prior.
    """
    # Prior of each sampled parameter
    distributions: Dict[str, distrax.Distribution] = {}
    param_names: List[str] = []

    for param in cfg.params:
        dist = str(getattr(param, "dist", "")).lower()
        if not is_sampled(param):
            continue

        # Name, in the order of the config
        name = param.name
        param_names.append(name)

        # Distribution
        if dist == "uniform":
            low = float(param.low)
            high = float(param.high)
            transform = str(getattr(param, "transform", "identity")).lower()

            if transform == "logit":
                # distrax.Chain applies the last bijector first
                bijector = distrax.Chain([
                    distrax.ScalarAffine(shift=low, scale=(high - low)),
                    distrax.Sigmoid(),
                ])
                distributions[name] = distrax.Transformed(
                    distrax.Logistic(loc=0.0, scale=1.0),
                    bijector,
                )
            else:
                distributions[name] = distrax.Uniform(low=low, high=high)

        elif dist in ("normal", "gaussian"):
            distributions[name] = distrax.Normal(loc=float(param.mu), scale=float(param.sigma))

        elif dist == "lognormal":
            # x = exp(N(mu, sigma))
            distributions[name] = distrax.Transformed(
                distrax.Normal(loc=float(param.mu), scale=float(param.sigma)),
                distrax.Exp(),
            )

        elif dist == "beta":
            distributions[name] = distrax.Beta(
                concentration1=float(param.alpha),
                concentration0=float(param.beta),
            )

        elif dist == "gamma":
            distributions[name] = distrax.Gamma(
                concentration=float(param.concentration),
                rate=float(param.rate),
            )

        else:
            raise ValueError(f"Unknown distribution: {dist} for parameter {name}")

    prior = distrax.Joint(distributions)
    return prior, param_names


def _chunked_update(constrained_mcmc_step_fn, num_mcmc_steps, num_delete, batch_size):
    """update_with_mcmc_take_last of BlackJAX, with the vmap over particles in batches to limit the memory."""

    def update_function(rng_key, state, loglikelihood_0, **step_parameters):
        choice_key, sample_key = jax.random.split(rng_key)
        particles = state.particles

        # Start from the surviving particles
        weights = (particles.loglikelihood > loglikelihood_0).astype(jnp.float32)
        weights = jnp.where(weights.sum() > 0.0, weights, jnp.ones_like(weights))
        start_idx = jax.random.choice(
            choice_key,
            len(weights),
            shape=(num_delete,),
            p=weights / weights.sum(),
            replace=True,
        )
        start_state = jax.tree.map(lambda x: x[start_idx], particles)

        # MCMC steps of one particle
        def step(particle, key):
            return constrained_mcmc_step_fn(
                key, particle, loglikelihood_0=loglikelihood_0, **step_parameters
            )

        def mcmc_kernel(inputs):
            key, particle = inputs
            return jax.lax.scan(step, particle, jax.random.split(key, num_mcmc_steps))

        # All new particles, in batches
        sample_keys = jax.random.split(sample_key, num_delete)
        new_particles, infos = jax.lax.map(mcmc_kernel, (sample_keys, start_state), batch_size=batch_size)
        new_particles = new_particles._replace(
            loglikelihood_birth=jnp.full_like(new_particles.loglikelihood_birth, loglikelihood_0)
        )
        return new_particles, infos

    return update_function


def run_nested_blackjax(cfg, obs: dict, fm, exp_dir: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run nested sampling with blackjax."""
    # Settings
    ns_cfg = getattr(cfg.sampling, "blackjax_ns", None)
    if ns_cfg is None:
        raise ValueError("Missing cfg.sampling.blackjax_ns configuration.")

    num_live = int(getattr(ns_cfg, "num_live_points", 500))
    num_inner_steps = int(getattr(ns_cfg, "num_inner_steps", 20))
    num_delete = int(getattr(ns_cfg, "num_delete", max(1, num_live // 2)))
    seed = int(getattr(ns_cfg, "seed", 0))
    # Stop when log(1 + Z_live / Z) is below this
    dlogz_stop = float(getattr(ns_cfg, "dlogz_stop", 0.1))
    if not dlogz_stop > 0.0:
        raise ValueError(f"sampling.blackjax_ns.dlogz_stop must be positive, got {dlogz_stop}.")
    jit_enable = bool(getattr(ns_cfg, "jit", True))
    # Particles evaluated together, 0 is all of them
    batch_size = int(getattr(ns_cfg, "batch_size", 32))
    posterior_samples = int(getattr(ns_cfg, "posterior_samples", 5000))

    exp_dir.mkdir(parents=True, exist_ok=True)

    # Parameters and prior
    delta_dict, defaults_active = _collect_delta_and_defaults(cfg)
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))

    prior, param_names = build_joint_prior_distrax(cfg)

    # Print the settings
    print(f"[blackjax_ns] Running nested sampling...")
    print(f"[blackjax_ns] Free parameters: {len(param_names)}")
    print(f"[blackjax_ns] Parameter names: {param_names}")
    print(f"[blackjax_ns] num_live_points: {num_live}")
    print(f"[blackjax_ns] num_inner_steps: {num_inner_steps}")
    print(f"[blackjax_ns] num_delete: {num_delete}")
    print(f"[blackjax_ns] dlogz_stop: {dlogz_stop}")
    print(f"[blackjax_ns] jit: {jit_enable}")
    print(f"[blackjax_ns] batch_size: {batch_size}")

    if bool(getattr(cfg.opac, "full_grid", False)):
        print(
            "[blackjax_ns][warning] cfg.opac.full_grid=True can make BlackJAX NS very memory-hungry, "
            "because likelihoods are vectorised over the live points; consider full_grid=False if you hit OOM."
        )

    # Live points from the prior
    rng_key = jax.random.key(seed)
    rng_key, prior_key = jax.random.split(rng_key)

    particles = prior.sample(seed=prior_key, sample_shape=(num_live,))

    offset_param_names, offset_group_idx, has_offsets = _extract_offset_params(cfg, obs)

    # Fixed parameters are added here and not to the particles, zero variance breaks the covariance factor
    def with_fixed(params: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """Add the fixed parameters, defaults and offsets."""
        out = dict(params)
        for k, v in delta_dict.items():
            out[k] = jnp.asarray(v)
        for k, v in defaults_active.items():
            out.setdefault(k, jnp.asarray(v))
        if has_offsets:
            out[OFFSET_VECTOR_KEY] = jnp.stack([out[name] for name in offset_param_names])
        return out

    # Likelihood
    c_spec, o_spec = marginal_specs(cfg, obs)  # integrated out
    data_loglike = make_data_loglike(obs, jitter_key=jitter_key, offset_group_idx=offset_group_idx,
                                     has_offsets=has_offsets, c_spec=c_spec, o_spec=o_spec)

    def loglikelihood_fn_impl(particle: Dict[str, jnp.ndarray], runtime) -> jnp.ndarray:
        """Log likelihood of one particle."""
        params = with_fixed(particle)
        return data_loglike(bind_runtime(fm, runtime)(params), params)

    def logprior_fn_impl(particle: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        return prior.log_prob(particle)

    # Built inside jit so that the forward model arrays are arguments
    def build_sampler(runtime):
        """Nested sampler with this likelihood."""
        update = {"update_strategy": partial(_chunked_update, batch_size=batch_size)} if batch_size else {}
        return blackjax.nss(
            logprior_fn=logprior_fn_impl,
            loglikelihood_fn=partial(loglikelihood_fn_impl, runtime=runtime),
            num_delete=num_delete,
            num_inner_steps=num_inner_steps,
            **update,
        )

    def init_impl(positions, key, runtime):
        """Likelihood of the first live points, in batches."""
        if not batch_size:
            return build_sampler(runtime).init(positions, key)
        init_state = partial(
            init_state_strategy,
            logprior_fn=logprior_fn_impl,
            loglikelihood_fn=partial(loglikelihood_fn_impl, runtime=runtime),
        )
        return ns_init(
            positions,
            init_state_fn=lambda p: jax.lax.map(init_state, p, batch_size=batch_size),
            update_inner_kernel_params_fn=live_covariance_factor,
            rng_key=key,
        )

    # One step of the sampler
    def step_impl(key, state, runtime):
        return build_sampler(runtime).step(key, state)

    # Compile
    init_fn = jax.jit(init_impl) if jit_enable else init_impl
    step_fn = jax.jit(step_impl) if jit_enable else step_impl
    runtime = runtime_args_of(fm)

    # First live points
    print(f"[blackjax_ns] Initializing with {num_live} live points...")
    rng_key, init_key = jax.random.split(rng_key)
    live = init_fn(particles, init_key, runtime)

    # Sample until the remaining evidence is small
    dead = []
    with tqdm.tqdm(desc="Dead points", unit=" dead points") as pbar:
        while True:
            # dlogz = log(1 + Z_live / Z)
            dlogz = float(np.logaddexp(0.0, jax.device_get(live.integrator.logZ_live - live.integrator.logZ)))

            if np.isnan(dlogz):
                raise RuntimeError("[blackjax_ns] Evidence became NaN; stopping the run.")
            if dlogz <= dlogz_stop:
                break

            # Replace num_delete points
            rng_key, subkey = jax.random.split(rng_key, 2)
            live, dead_info = step_fn(subkey, live, runtime)
            dead.append(dead_info)
            pbar.update(num_delete)

    # Join the dead and live points
    dead = blackjax.ns.utils.finalise(live, dead)

    # Posterior samples, evidence and ESS
    rng_key, weight_key, sample_key = jax.random.split(rng_key, 3)
    re_samples = blackjax.ns.utils.sample(sample_key, dead, shape=posterior_samples).position
    log_w = blackjax.ns.utils.log_weights(weight_key, dead, shape=100)
    ns_ess = blackjax.ns.utils.ess(sample_key, dead)
    logzs = jax.scipy.special.logsumexp(log_w, axis=0)

    # Mean and scatter of the evidence
    logZ_mean = float(logzs.mean())
    logZ_std = float(logzs.std())
    ess_val = float(ns_ess)

    print(f"[blackjax_ns] ESS: {int(ess_val)}")
    print(f"[blackjax_ns] logZ estimate: {logZ_mean:.2f} ± {logZ_std:.2f}")

    # Labels for anesthetic
    def make_latex_label(name: str) -> str:
        """Parameter name as a latex label."""
        parts = name.split("_")
        if len(parts) == 1:
            return rf"${name}$"
        elif len(parts) == 2:
            return rf"${parts[0]}_{{{parts[1]}}}$"
        base = parts[0]
        subscript = ",".join(parts[1:])
        return rf"${base}_{{{subscript}}}$"

    labels = {name: make_latex_label(name) for name in param_names}

    # Initial particles have a NaN birth likelihood, anesthetic needs -inf
    logL_birth = np.asarray(dead.particles.loglikelihood_birth)
    logL_birth = np.where(np.isnan(logL_birth), -np.inf, logL_birth)
    samples = NestedSamples(
        dead.particles.position,
        logL=dead.particles.loglikelihood,
        logL_birth=logL_birth,
        labels=labels,
    )

    # Save the points
    csv_path = exp_dir / "nested_samples.csv"
    samples.to_csv(csv_path)
    print(f"[blackjax_ns] Saved nested samples to {csv_path}")

    # Evidence
    evidence_info: Dict[str, Any] = {
        "logZ": logZ_mean,
        "logZ_err": logZ_std,
        "ESS": ess_val,
        "sampler": "blackjax_ns",
        "n_live": num_live,
        "num_inner_steps": num_inner_steps,
        "num_delete": num_delete,
        "dlogz_stop": dlogz_stop,
    }

    # Posterior samples
    samples_dict: Dict[str, np.ndarray] = {}
    for name in param_names:
        samples_dict[name] = np.asarray(re_samples[name])

    # Delta parameters
    n_samples = len(next(iter(re_samples.values())))
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is not None:
                samples_dict[p.name] = np.full((n_samples,), float(val), dtype=np.float64)

    # Defaults
    for k, v in defaults_active.items():
        if k not in samples_dict:
            samples_dict[k] = np.full((n_samples,), float(v), dtype=np.float64)

    return samples_dict, evidence_info
