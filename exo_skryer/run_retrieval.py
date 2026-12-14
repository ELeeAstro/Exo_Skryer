"""
run_retrieval.py
================
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # suppress XLA/Eigen bitcode warnings
import time
import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .help_print import format_duration


__all__ = [
    "main",
    "build_retrieval_inputs",
    "format_duration",
]


def build_retrieval_inputs(cfg, exp_dir: Path):
    """Load the data, opacities and chemistry, and return (obs, forward_model)."""
    # Load the observational data - return a dictionary obs
    from .read_obs import resolve_obs_path, read_obs_data, attach_obs_covariance
    from .read_stellar import read_stellar_spectrum
    obs_spec = resolve_obs_path(cfg)
    obs = read_obs_data(obs_spec, base_dir=exp_dir)
    obs = attach_obs_covariance(obs, getattr(getattr(cfg, "data", None), "obs_cov", None), base_dir=exp_dir)

    # Load the opacities (if present in YAML file)
    from .build_opacities import build_opacities, master_wavelength, master_wavelength_cut
    build_opacities(cfg, obs, exp_dir)
    full_grid = np.asarray(master_wavelength(), dtype=float)
    cut_grid = np.asarray(master_wavelength_cut(), dtype=float)
    print(
        f"[info] Master grid: N={full_grid.size}, range=[{full_grid.min():.5f}, {full_grid.max():.5f}]"
    )
    print(
        f"[info] Cut grid:    N={cut_grid.size}, range=[{cut_grid.min():.5f}, {cut_grid.max():.5f}]"
    )

    # Read and prepare any response functions and bandpasses for each observational band
    from .registry_bandpass import load_bandpass_registry
    load_bandpass_registry(obs, full_grid, cut_grid)

    # Load chemistry data (NASA-9, FastChem grid, ...) the vert_chem scheme needs.
    from .build_chem import init_chemistry
    init_chemistry(cfg, exp_dir)

    # Build the forward model from the YAML options - return a function that samplers can use
    from .build_model import build_forward_model
    stellar_flux = read_stellar_spectrum(cfg, cut_grid, bool(cfg.opac.ck), base_dir=exp_dir)

    fm_fnc = build_forward_model(cfg, obs, stellar_flux=stellar_flux, exp_dir=exp_dir)

    return obs, fm_fnc


def main() -> None:
    """Run a retrieval defined by a YAML configuration.

    This function coordinates reading configuration and data, preparing opacities
    and instrument responses, building the forward model, running the sampler,
    and saving outputs to the experiment directory.

    Returns
    -------
    None
    """

    # Start runtime counter
    t_start = time.perf_counter()

    # Parse YAML config file from command line
    # Format is --config /path/to/config.yaml
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to YAML config file")
    args = p.parse_args()

    # Print process ID (for easy kill)
    process_id = os.getpid()
    print("[info] Process ID: ", process_id)
 
    # Inputs resolve relative to the config file; outputs go to run_output_dir
    # (the config folder for retrieval_config.yaml, <config dir>/<name>/ for retrieval_<name>.yaml)
    from .help_io import run_output_dir
    config_path = Path(args.config).resolve()
    in_dir = config_path.parent
    exp_dir = run_output_dir(config_path)
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[info] Output folder: {exp_dir}")

    # Load YAML parameters - make into a dot namespace
    from .read_yaml import read_yaml
    cfg = read_yaml(config_path)

    # Configure the backend before importing JAX. In particular, ROCm must not
    # pass through the legacy ``gpu`` alias, which intentionally still means CUDA.
    from .help_runtime import apply_runtime_env, normalize_runtime_platform
    configured_platform = str(getattr(cfg.runtime, "platform", "cpu")).lower()
    platform = normalize_runtime_platform(configured_platform)
    apply_runtime_env(cfg)

    # jaxns and NUTS jit the likelihood inside the library, so the opacity tables
    # cannot be passed as arguments. This has JAX do it instead. JAX reads the flag
    # at import, so it must be an environment variable set before then. The flag
    # is transitional: once JAX drops it, this is the default behaviour.
    if cfg.sampling.engine in ("jaxns", "nuts"):
        os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "true")

    if platform == "cuda":
        visible = str(getattr(cfg.runtime, "cuda_visible_devices", ""))
        print(f"[info] Platform: CUDA (CUDA_VISIBLE_DEVICES={visible or 'all'})")
    elif platform == "rocm":
        visible = str(getattr(cfg.runtime, "rocm_visible_devices", ""))
        print(f"[info] Platform: ROCm (ROCR_VISIBLE_DEVICES={visible or 'all'})")
    else:
        print(f"[info] Platform: CPU (threads={getattr(cfg.runtime, 'threads', 1)})")

    # Print main yaml parameters to command line (after setting environment)
    from .help_print import print_cfg
    print_cfg(cfg)

    # Prepare JAX and numpyro JAX settings
    # On non-GPU platforms JAX still discovers and tries to initialise every
    # installed CUDA plugin, which logs a noisy ERROR when cuInit returns
    # CUDA_ERROR_NO_DEVICE.  Silence JAX's logger around backend
    # initialisation (the first jax.devices() call, not the import), then
    # restore the original level so nothing else is suppressed.
    import logging
    _jax_log = logging.getLogger("jax")
    _prev_jax_level = _jax_log.level
    if platform not in ("cuda", "rocm"):
        _jax_log.setLevel(logging.CRITICAL)

    from jax import config as jax_config
    jax_config.update("jax_enable_x64", True)
    #jax_config.update("jax_debug_nans", True)

    # import numpyro
    # numpyro.enable_x64(True)
    # numpyro.set_platform(platform)
    # if platform == "cpu":
    #     numpyro.set_host_device_count(cfg.runtime.threads)

    import jax

    # Print the JAX setup
    try:
        jax_backend = jax.default_backend()
        jax_devices = jax.devices()
    except (RuntimeError, AssertionError) as exc:
        if platform == "rocm":
            raise RuntimeError(
                "JAX could not initialize ROCm. Confirm that this APU is listed "
                "in AMD's ROCm compatibility matrix, the ROCm JAX plugin matches "
                "the installed JAX version, and /dev/kfd and /dev/dri are accessible."
            ) from exc
        if platform == "cuda":
            legacy_hint = (
                " runtime.platform='gpu' is a legacy CUDA alias; use "
                "runtime.platform='rocm' for an AMD GPU or APU."
                if configured_platform == "gpu"
                else ""
            )
            raise RuntimeError(
                "JAX could not initialize CUDA because no NVIDIA backend was "
                f"available.{legacy_hint}"
            ) from exc
        raise
    finally:
        _jax_log.setLevel(_prev_jax_level)
    print(f"[info] JAX backend: {jax_backend}")
    print(f"[info] JAX devices: {jax.local_device_count()} {jax_devices}")

    # One line per JIT compilation (start, and duration when done); runtime.log_compiles: false turns it off
    if bool(getattr(cfg.runtime, "log_compiles", True)):
        from .help_compile_log import enable_compile_log
        enable_compile_log(jax_backend)

    obs, fm_fnc = build_retrieval_inputs(cfg, in_dir)

    # All samplers are now self-contained - no build_prepared needed!
    t_start_2 = time.perf_counter()

    # Prepare the sampling schemes
    print(f"[info] Starting Sampling")

    # Dictionaries for the output of the samplers
    evidence_info: Dict[str, Any] = {}
    samples_dict: Dict[str, Any] = {}

    engine = cfg.sampling.engine

    # Jitter marginalised inside the likelihood (`marginalise: true` on the c parameter), for every engine.
    from .likelihood_marginalise import c_marginal_spec, check_jitter_model
    from .limb_asymmetry import jitter_param_name
    _jkey = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    check_jitter_model(cfg, _jkey)
    c_spec = c_marginal_spec(cfg, _jkey)
    # Offsets integrated out analytically (`marginalise` on offset_<group>); see exo_skryer/likelihood.py.
    from .likelihood import offset_marginal_spec
    o_spec = offset_marginal_spec(cfg, obs)
    # Every engine integrates them in its likelihood and the draws are recovered below (all engines verified
    # against a linear toy model with an exact answer).
    marg_names = ([c_spec.name] if c_spec is not None else []) + (list(o_spec.names) if o_spec is not None else [])
    if marg_names:
        print(f"[info] Integrated out in the likelihood (not sampled): {', '.join(marg_names)}")

    if engine == "nuts":
        # Extract backend driver
        backend = cfg.sampling.nuts.backend
        if backend == "blackjax":
            # Blackjax MCMC driver (self-contained)
            from .sampler_blackjax_MCMC import run_nuts_blackjax
            samples_dict = run_nuts_blackjax(cfg, obs, fm_fnc, exp_dir)
        elif backend == "numpyro":
            # Numpyro MCMC driver (self-contained)
            from .sampler_numpyro_MCMC import run_nuts_numpyro
            samples_dict = run_nuts_numpyro(cfg, obs, fm_fnc, exp_dir)
        else:
            raise ValueError(f"Unknown backend for NUTS: {backend!r}")

    elif engine == "jaxns":
        # jaxns nested-sampling driver (self-contained)
        from .sampler_jaxns_NS import run_nested_jaxns
        samples_dict, evidence_info = run_nested_jaxns(cfg, obs, fm_fnc, exp_dir)

    elif engine == "blackjax_ns":
        # BlackJAX nested-sampling driver (self-contained)
        from .sampler_blackjax_NS import run_nested_blackjax
        samples_dict, evidence_info = run_nested_blackjax(cfg, obs, fm_fnc, exp_dir)

    elif engine == "ultranest":
        # UltraNest nested-sampling driver (self-contained)
        from .sampler_ultranest_NS import run_nested_ultranest
        samples_dict, evidence_info = run_nested_ultranest(cfg, obs, fm_fnc, exp_dir)

    elif engine == "dynesty":
        # Dynesty nested-sampling driver (self-contained)
        from .sampler_dynesty_NS import run_nested_dynesty
        samples_dict, evidence_info = run_nested_dynesty(cfg, obs, fm_fnc, exp_dir)

    elif engine == "pymultinest":
        # PyMultiNest nested-sampling driver (self-contained)
        from .sampler_pymultinest_NS import run_nested_pymultinest
        samples_dict, evidence_info = run_nested_pymultinest(cfg, obs, fm_fnc, exp_dir)

    elif engine == "nautilus":
        # Nautilus nested-sampling driver (self-contained)
        from .sampler_nautilus_NS import run_nested_nautilus
        samples_dict, evidence_info = run_nested_nautilus(cfg, obs, fm_fnc, exp_dir)

    elif engine == "nessai":
        # nessai nested-sampling driver (self-contained)
        from .sampler_nessai_NS import run_nested_nessai
        samples_dict, evidence_info = run_nested_nessai(cfg, obs, fm_fnc, exp_dir)

    elif engine == "blackjax_smc":
        # BlackJAX persistent-sampling SMC driver (self-contained)
        from .sampler_blackjax_SMC import run_smc_blackjax
        samples_dict, evidence_info = run_smc_blackjax(cfg, obs, fm_fnc, exp_dir)

    elif engine == "pocomc":
        # pocoMC preconditioned Monte Carlo driver (self-contained)
        from .sampler_pocomc_SMC import run_smc_pocomc
        samples_dict, evidence_info = run_smc_pocomc(cfg, obs, fm_fnc, exp_dir)

    else:
        raise ValueError(f"Unknown sampling.engine: {engine!r}. Options: nuts, jaxns, blackjax_ns, blackjax_smc, ultranest, dynesty, pymultinest, nautilus, nessai, pocomc")

    print(f"[info] Finished Sampling")

    t_end_2 = time.perf_counter()
    print(f"[info] Sampling took:", format_duration(t_end_2 - t_start_2))
    from .help_compile_log import compile_summary
    if (summary := compile_summary()) is not None:
        print(summary)

    # Output
    from .help_io import to_inferencedata, save_inferencedata, save_observed_data_csv
    samples_np = {k: np.asarray(v) for k, v in samples_dict.items()}

    # Log-likelihood of every posterior sample, with the shared likelihood (same for all
    # engines), stored as sample_stats.log_likelihood in the .nc. A failure here must not
    # lose a finished run, so it only warns.
    sample_stats = None
    c_post = None
    try:
        from .retrieval_target import posterior_log_likelihood
        eng_cfg = getattr(cfg.sampling, str(engine), None)
        bs = int(getattr(eng_cfg, "batch_size", 0) or 0) if eng_cfg is not None else 0
        bs_use = bs if bs > 0 else 1
        n_post = int(np.size(next(iter(samples_np.values())))) if samples_np else 0
        print(f"[info] Computing the log-likelihood of all {n_post} posterior samples "
              f"(batch size {bs_use}) for posterior.nc (sample_stats.log_likelihood)...")
        t_ll = time.perf_counter()
        # Engines with a batch_size already ran the model at that batch size, so it fits
        # in memory. Otherwise evaluate one sample at a time: on CPU, vmapping gives no
        # speed-up and its memory grows with the batch.
        if marg_names:
            # c and/or offsets were integrated inside the likelihood: draw them from their conditional posterior for
            # every sample (one forward model each), and keep the profile (best-fit) and integrated ln L as well.
            from .likelihood import recover_marginalised
            c_post = recover_marginalised(cfg, obs, fm_fnc, samples_np, c_spec, o_spec, batch_size=bs_use)
            samples_np.update(c_post["params"])
            log_like = c_post["log_likelihood"]
        else:
            log_like = posterior_log_likelihood(cfg, obs, fm_fnc, samples_np, batch_size=bs_use)
        sample_stats = {"log_likelihood": log_like}
        print(f"[info] Posterior log-likelihood: {log_like.size} samples, max {np.max(log_like):.4f}, "
              f"median {np.median(log_like):.4f} ({format_duration(time.perf_counter() - t_ll)})")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Could not compute the posterior log-likelihood ({type(exc).__name__}: {exc}); "
              "the .nc is saved without it.")
    idata = to_inferencedata(samples_np, cfg, include_fixed=False, sample_stats=sample_stats)
    if sample_stats is not None and np.isfinite(sample_stats["log_likelihood"]).any():
        ll = sample_stats["log_likelihood"]
        idata.attrs["max_log_likelihood"] = float(np.max(ll[np.isfinite(ll)]))
        if evidence_info:
            # Also in the sampler's evidence summary (posterior.nc attrs + evidence.json).
            evidence_info["max_log_likelihood"] = idata.attrs["max_log_likelihood"]
            evidence_info["median_log_likelihood"] = float(np.median(ll[np.isfinite(ll)]))
    if c_post is not None:
        # Joint best fit over theta and the integrated-out parameters: the profile maximum, comparable with runs that
        # sampled them; the best-fit values are those at the sample with the highest profile ln L.
        prof = np.asarray(c_post["log_likelihood_profile"]).ravel(); i_best = int(np.nanargmax(prof))
        best = {k: float(np.asarray(v).ravel()[i_best]) for k, v in c_post["best"].items()}
        extra = {"marginalised": marg_names,
                 "max_log_likelihood_at_draws": idata.attrs.get("max_log_likelihood", float("nan")),
                 "max_log_likelihood": float(prof[i_best]),
                 "max_log_likelihood_marginal": float(np.nanmax(c_post["log_likelihood_marginal"]))}
        if c_spec is not None:   # keys of the c-only version, kept for compatibility
            extra.update({"c_marginalised": True, "c_marginalise_n": int(c_spec.c_grid.size),
                          "jitter_model": c_spec.model, "c_bestfit": best[c_spec.name],
                          "max_log_likelihood_at_c_draws": extra["max_log_likelihood_at_draws"]})
        if o_spec is not None:
            extra["offset_bestfit"] = {n: best[n] for n in o_spec.names}
        idata.attrs.update({k: (v if not isinstance(v, (dict, list)) else str(v)) for k, v in extra.items()})
        if evidence_info:
            evidence_info.update(extra)
        print(f"[info] marginalised {', '.join(marg_names)}: joint max lnL {extra['max_log_likelihood']:.3f} at "
              + ", ".join(f"{k} = {v:.4g}" for k, v in best.items())
              + f"; max marginal lnL {extra['max_log_likelihood_marginal']:.3f}")
    if not evidence_info:
        # MCMC (NUTS): no evidence, but store the autocorrelation ESS, the smallest
        # bulk and tail ESS over the sampled parameters.
        try:
            import arviz as az
            bulk = az.ess(idata, method="bulk")
            tail = az.ess(idata, method="tail")
            idata.attrs["ESS"] = float(min(float(bulk[v]) for v in bulk.data_vars))
            idata.attrs["ESS_tail"] = float(min(float(tail[v]) for v in tail.data_vars))
            idata.attrs["ESS_method"] = "arviz bulk ESS, minimum over parameters"
            print(f"[info] ESS (min over parameters): bulk {idata.attrs['ESS']:.0f}, "
                  f"tail {idata.attrs['ESS_tail']:.0f}, saved in posterior.nc attrs")
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Could not compute the ESS ({type(exc).__name__}: {exc}).")
    out_nc = save_inferencedata(idata, exp_dir, evidence=evidence_info or None)
    print(f"[info] ArviZ posterior -> {out_nc}")
    if sample_stats is not None:
        print("[info] Per-sample log-likelihood saved in posterior.nc (sample_stats.log_likelihood), "
              "maximum in the max_log_likelihood attribute"
              + (" and evidence.json" if evidence_info else ""))
    if evidence_info and "logZ" in evidence_info:
        print(f"[info] Evidence logZ = {float(evidence_info['logZ']):.3f} ± "
              f"{float(evidence_info.get('logZ_err', float('nan'))):.3f}, ESS = "
              f"{float(evidence_info.get('ESS', float('nan'))):.0f}, saved in posterior.nc attrs and evidence.json")

    # Save a copy of the observational data to a csv in the experiment directory
    save_observed_data_csv(
        exp_dir,
        lam=obs["wl"],
        dlam=obs["dwl"],
        y=obs["y"],
        dy=obs["dy"],
        response_mode=obs.get("response_mode"),
        offset_group=obs.get("offset_group"),
    )

    print(f"[info] Results saved to: {exp_dir.resolve()}")

    # Print overall runtime
    t_end = time.perf_counter()
    print(f"[done] Full model took:", format_duration(t_end - t_start))

# Calling function
if __name__ == "__main__":
    main()
