"""JAXNS nested sampling."""

from __future__ import annotations

from typing import Dict, Any, Tuple
from pathlib import Path
import math

import jax
import jax.numpy as jnp
import numpy as np
import tensorflow_probability.substrates.jax as tfp
from jaxns.constrained_sampler import UniDimSliceSampler
from jaxns.core import NestedSampler
from jaxns.depth_condition import DepthCondition
from jaxns.model import Model
from jaxns.priors import Prior
from .limb_asymmetry import jitter_param_name
from .likelihood import (OFFSET_VECTOR_KEY, extract_offset_params, is_sampled, make_data_loglike,
                         marginal_specs)

tfpd = tfp.distributions

# Options of jaxns 2 only, ignored
_V2_ONLY_OPTIONS = (
    "difficult_model",
    "parameter_estimation",
    "shell_fraction",
    "gradient_guided",
    "init_efficiency_threshold",
)

__all__ = [
    "make_jaxns_model",
    "run_nested_jaxns",
]


# jaxns saves the model in its checkpoints, but the forward model cannot be pickled. The checkpoint stores
# _prior_model by name, set to the model of this run by make_jaxns_model
_active_prior_model = None


def _prior_model() -> jnp.ndarray:
    return _active_prior_model()


_extract_offset_params = extract_offset_params


def _sigmoid(x):
    """1 / (1 + exp(-x))"""
    return 1.0 / (1.0 + jnp.exp(-x))


def make_jaxns_model(cfg, obs: dict, fm) -> Model:
    """Build the JAXNS model.

    transform: logit samples z from Logistic(0, 1) with theta = low + (high - low) sigmoid(z), also a uniform prior.
    """
    offset_param_names, offset_group_idx, has_offsets = _extract_offset_params(cfg, obs)

    # Delta parameters
    delta_dict: Dict[str, float] = {}
    for p in cfg.params:
        dist_name = str(getattr(p, "dist", "")).lower()
        if dist_name == "delta":
            val = getattr(p, "value", getattr(p, "init", None))
            if val is None:
                raise ValueError(f"Delta parameter '{p.name}' needs 'value' or 'init'.")
            delta_dict[p.name] = float(val)

    # Sampled parameters
    params_cfg = [p for p in cfg.params if is_sampled(p)]

    # No error inflation if c is not in the config
    jitter_key = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    OPTIONAL_DEFAULTS: Dict[str, float] = {
        jitter_key: -99.0,
    }
    # Defaults of parameters that are not in the config
    cfg_names = {p.name for p in cfg.params}
    optional_defaults_active = {k: v for k, v in OPTIONAL_DEFAULTS.items() if k not in cfg_names}

    # A parameter cannot be both sampled and fixed
    sampled_names = {p.name for p in params_cfg}
    overlap = sampled_names.intersection(delta_dict.keys())
    if overlap:
        raise ValueError(f"Parameter(s) appear both as sampled and delta: {sorted(overlap)}")

    def realise_params() -> Dict[str, Any]:
        """Draw the sampled parameters and add the fixed ones."""
        params: Dict[str, Any] = {}

        # Prior of each sampled parameter
        for p in params_cfg:
            name = getattr(p, "name", None)
            if not name:
                raise ValueError("Each param in cfg.params needs a 'name'.")

            dist_name = str(getattr(p, "dist", "")).lower()
            if not dist_name:
                raise ValueError(f"Parameter '{name}' needs a 'dist' field.")

            # Distribution
            if dist_name == "uniform":
                low = float(getattr(p, "low"))
                high = float(getattr(p, "high"))
                transform = str(getattr(p, "transform", "identity")).lower()

                if transform == "logit":
                    z = Prior(tfpd.Logistic(loc=0.0, scale=1.0), name=f"{name}__z").realise()
                    t = _sigmoid(z)
                    theta = low + (high - low) * t
                else:
                    theta = Prior(tfpd.Uniform(low=low, high=high), name=name).realise()

            elif dist_name in ("gaussian", "normal"):
                mu = float(getattr(p, "mu"))
                sigma = float(getattr(p, "sigma"))
                theta = Prior(tfpd.Normal(loc=mu, scale=sigma), name=name).realise()

            elif dist_name == "lognormal":
                mu = float(getattr(p, "mu"))
                sigma = float(getattr(p, "sigma"))
                theta = Prior(tfpd.LogNormal(loc=mu, scale=sigma), name=name).realise()

            else:
                raise ValueError(f"Unsupported dist '{dist_name}' for param '{name}' in JAXNS model.")

            params[name] = theta

        # Delta parameters
        for k, v in delta_dict.items():
            params[k] = jnp.asarray(v)

        # Defaults and offsets
        for k, v in optional_defaults_active.items():
            if k not in params:
                params[k] = jnp.asarray(v)

        if has_offsets:
            params[OFFSET_VECTOR_KEY] = jnp.stack([params[name] for name in offset_param_names])

        return params

    # Likelihood
    c_spec, o_spec = marginal_specs(cfg, obs)  # integrated out
    data_loglike = make_data_loglike(obs, jitter_key=jitter_key, offset_group_idx=offset_group_idx,
                                     has_offsets=has_offsets, c_spec=c_spec, o_spec=o_spec)

    @jax.jit
    def log_likelihood(theta_map: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        return data_loglike(fm(theta_map), theta_map)

    def prior_model() -> jnp.ndarray:
        return log_likelihood(realise_params())

    # Set the global used by the model, so that the checkpoint can be read again
    global _active_prior_model
    _active_prior_model = prior_model
    return Model(prior_model=_prior_model)


def run_nested_jaxns(
    cfg,
    obs: dict,
    fm,
    exp_dir: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run JAXNS, returns the samples and the evidence."""
    jcfg = cfg.sampling.jaxns

    # Sampler options
    max_samples = getattr(jcfg, "max_samples", None)
    if max_samples is not None:
        max_samples = int(max_samples)
    num_live_points = getattr(jcfg, "num_live_points", None)
    s = getattr(jcfg, "s", None)
    k = int(getattr(jcfg, "k", None) or 0)
    c = getattr(jcfg, "c", None)
    verbose = bool(getattr(jcfg, "verbose", False))
    allocation_target = str(getattr(jcfg, "allocation_target", None) or "uniform")
    replacement_width = getattr(jcfg, "replacement_width", None)
    if replacement_width is not None:
        replacement_width = int(replacement_width)

    # Resumes from a checkpoint in this folder
    checkpoint_dir = getattr(jcfg, "checkpoint_dir", None)
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        if not checkpoint_dir.is_absolute():
            checkpoint_dir = exp_dir / checkpoint_dir
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cadence = float(getattr(jcfg, "checkpoint_cadence", None) or 3600.0)

    # Posterior samples and seed
    posterior_samples = int(getattr(jcfg, "posterior_samples", 5000))
    seed = int(getattr(jcfg, "seed", 0))

    # Warn for old options
    ignored = [n for n in _V2_ONLY_OPTIONS if getattr(jcfg, n, None) is not None]
    if ignored:
        print(f"[JAXNS] Ignoring options removed in jaxns 3: {ignored}")

    # jaxns 2 options: c is now root_allocation_degree, with c = num_live_points // (k + 1) by default
    if c is not None:
        root_degree = int(c)
    elif num_live_points is not None:
        root_degree = max(1, int(num_live_points) // (k + 1))
    else:
        root_degree = None  # jaxns default, 30 per dimension

    model = make_jaxns_model(cfg, obs, fm)

    param_names = [p.name for p in cfg.params if is_sampled(p)]

    # Slices per dimension
    sampler = None
    if s is not None:
        sampler = UniDimSliceSampler(num_slices=max(1, int(s) * len(param_names)))

    # Stopping conditions
    term_cfg = getattr(jcfg, "termination", None)

    def _term(name):
        return getattr(term_cfg, name, None) if term_cfg is not None else None

    # dlogZ = log(1 + Z_live / Z), jaxns 3 uses Z_live / (Z + Z_live)
    depth_condition = None
    if _term("dlogZ") is not None:
        depth_condition = DepthCondition(dlogZ=-math.expm1(-float(_term("dlogZ"))))
    if _term("max_samples") is not None:
        term_max = int(_term("max_samples"))
        max_samples = term_max if max_samples is None else min(max_samples, term_max)
    ess_target = _term("ess")
    uncert_target = _term("evidence_uncert")
    max_like = _term("max_num_likelihood_evaluations")
    unsupported = [n for n in ("rtol", "atol") if _term(n) is not None]
    if unsupported:
        print(f"[JAXNS] Ignoring termination options removed in jaxns 3: {unsupported}")

    # Print the settings
    print(f"[JAXNS] Running nested sampling...")
    print(f"[JAXNS] Free parameters: {len(param_names)}")
    print(f"[JAXNS] Parameter names: {param_names}")
    print(f"[JAXNS] root_allocation_degree: {root_degree if root_degree is not None else 'default (30*D)'}")
    print(f"[JAXNS] max_samples: {max_samples}")
    print(f"[JAXNS] phantom samples: {k > 0}")
    print(f"[JAXNS] allocation_target: {allocation_target}")
    print(f"[JAXNS] replacement_width: {replacement_width if replacement_width is not None else 'default (10*D)'}")
    print(f"[JAXNS] checkpoint_dir: {checkpoint_dir}")

    # Set up the sampler
    ns = NestedSampler(
        model=model,
        root_allocation_degree=root_degree,
        max_samples=max_samples,
        sampler=sampler,
        depth_condition=depth_condition,
        collect_phantom_samples=k > 0,
        replacement_width=replacement_width,
        allocation_target=allocation_target,
        verbose=verbose,
    )
    # Checkpoints
    checkpoint = {"checkpoint_dir": checkpoint_dir, "checkpoint_cadence": checkpoint_cadence}

    def report(st) -> Any:
        """Current result, printed if verbose."""
        res = st.to_result()
        if verbose:
            print(
                f"[JAXNS] samples={int(st.num_samples)} "
                f"likelihood_evals={int(st.total_num_likelihood_evaluations)} "
                f"logZ={float(res.log_Z_mean):.3f}+-{float(res.log_Z_uncert):.3f} "
                f"ESS={float(res.ess):.0f}",
                flush=True,
            )
        return res

    # Run
    key = jax.random.key(seed)
    run_key, post_key = jax.random.split(key)
    state = ns.run(key=run_key, **checkpoint)

    # ESS, evidence uncertainty and likelihood call targets: run until they are met
    if ess_target is not None or uncert_target is not None or max_like is not None:

        def goal(st) -> bool:
            """Whether all targets are met."""
            if int(st.termination_reason) != 0:
                return True
            res = report(st)
            if max_like is not None and int(st.total_num_likelihood_evaluations) >= int(max_like):
                return True
            if ess_target is not None and float(res.ess) < float(ess_target):
                return False
            if uncert_target is not None and float(res.log_Z_uncert) > float(uncert_target):
                return False
            return True

        # Save the results
        # Go on until the targets are met
        if not goal(state):
            state = ns.resume_until_goal(state, goal, **checkpoint)
    else:
        # Evidence
        report(state)

    # Results
    results = state.to_result().trim()
    term_reason = int(results.termination_reason)

    print(f"JAXNS termination_reason: {term_reason}")
    if term_reason != 0:
        print(f"[JAXNS] Warning: stopped by max_samples ({max_samples}), before the termination targets were met.")

    # Save the results
    exp_dir.mkdir(parents=True, exist_ok=True)
    results_file = exp_dir / "jaxns_results.json"
    results.save(str(results_file))
    results.summary()

    evidence_info: Dict[str, Any] = {
        # Sampled parameters
        "logZ": float(results.log_Z_mean),
        "logZ_err": float(results.log_Z_uncert),
        "ESS": float(results.ess),
        "H_mean": float(results.H_mean),
        "n_samples": int(results.total_num_samples),
        "n_like": int(results.total_num_likelihood_evaluations),
        "termination_reason": str(term_reason),
        "results_file": str(results_file),
    # Logit parameters are sampled on the real line, map back
    }

    # Equal weight samples
    eq_samples = results.resample(posterior_samples, key=post_key).X_samples

    samples_dict: Dict[str, np.ndarray] = {}

    # Sampled parameters
    for p in cfg.params:
        name = p.name
        dist_name = str(getattr(p, "dist", "")).lower()
        transform = str(getattr(p, "transform", "identity")).lower()

        if not is_sampled(p):
            continue

        if transform == "logit" and dist_name == "uniform":
            low = float(getattr(p, "low"))
            high = float(getattr(p, "high"))
            latent_name = f"{name}__z"

            if latent_name in eq_samples:
                z = np.asarray(eq_samples[latent_name])
                t = 1.0 / (1.0 + np.exp(-z))
                t = np.clip(t, 1e-12, 1.0 - 1e-12)
                samples_dict[name] = low + (high - low) * t
            elif name in eq_samples:
                samples_dict[name] = np.asarray(eq_samples[name])
            else:
                print(f"[Warning] Parameter '{name}' not found in samples (checked '{name}' and '{latent_name}')")
        else:
            if name in eq_samples:
                samples_dict[name] = np.asarray(eq_samples[name])
            else:
                print(f"[Warning] Parameter '{name}' not found in samples")

    # Delta parameters
    for p in cfg.params:
        name = p.name
        if name not in samples_dict:
            dist_name = str(getattr(p, "dist", "")).lower()
            if dist_name == "delta":
                val = getattr(p, "value", getattr(p, "init", None))
                if val is not None:
                    samples_dict[name] = np.full(
                        (posterior_samples,),
                        float(val),
                        dtype=np.float64,
                    )

    return samples_dict, evidence_info
