"""Command line entry point: run the retrieval set up in a YAML file."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # before the JAX import: hides XLA/Eigen warnings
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
    # Observations
    from .read_obs import resolve_obs_path, read_obs_data, attach_obs_covariance
    from .read_stellar import read_stellar_spectrum
    obs_spec = resolve_obs_path(cfg)
    obs = read_obs_data(obs_spec, base_dir=exp_dir)
    obs = attach_obs_covariance(obs, getattr(getattr(cfg, "data", None), "obs_cov", None), base_dir=exp_dir)

    # Opacities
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

    # Instrument response functions and bandpasses
    from .registry_bandpass import load_bandpass_registry
    load_bandpass_registry(obs, full_grid, cut_grid)

    # Chemistry data
    from .build_chem import init_chemistry
    init_chemistry(cfg, exp_dir)

    # Forward model
    from .build_model import build_forward_model
    stellar_flux = read_stellar_spectrum(cfg, cut_grid, bool(cfg.opac.ck), base_dir=exp_dir)

    fm_fnc = build_forward_model(cfg, obs, stellar_flux=stellar_flux, exp_dir=exp_dir)

    return obs, fm_fnc


def main() -> None:
    """Run a retrieval defined by a YAML configuration file."""

    t_start = time.perf_counter()

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to YAML config file")
    args = p.parse_args()

    # Process ID, to kill the run
    process_id = os.getpid()
    print("[info] Process ID: ", process_id)

    # Inputs are relative to the config file, outputs go to run_output_dir
    from .help_io import run_output_dir
    config_path = Path(args.config).resolve()
    in_dir = config_path.parent
    exp_dir = run_output_dir(config_path)
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[info] Output folder: {exp_dir}")

    # Read the config
    from .read_yaml import read_yaml
    cfg = read_yaml(config_path)

    # Set the backend before importing JAX. The legacy `gpu` platform means CUDA
    from .help_runtime import apply_runtime_env, normalize_runtime_platform
    configured_platform = str(getattr(cfg.runtime, "platform", "cpu")).lower()
    platform = normalize_runtime_platform(configured_platform)
    apply_runtime_env(cfg)

    # jaxns and NUTS jit the likelihood themselves, so the opacity tables cannot be passed as arguments.
    # This stops JAX compiling them in as constants, and must be set before the JAX import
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

    # Print the config
    from .help_print import print_cfg
    print_cfg(cfg)

    # Hide the CUDA plugin error on machines without a GPU, until the backend is initialised
    import logging
    _jax_log = logging.getLogger("jax")
    _prev_jax_level = _jax_log.level
    if platform not in ("cuda", "rocm"):
        _jax_log.setLevel(logging.CRITICAL)

    # float64
    from jax import config as jax_config
    jax_config.update("jax_enable_x64", True)
    #jax_config.update("jax_debug_nans", True)

    # import numpyro
    # numpyro.enable_x64(True)
    # numpyro.set_platform(platform)
    # if platform == "cpu":
    #     numpyro.set_host_device_count(cfg.runtime.threads)

    # Start JAX and check the backend
    import jax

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

    # One line per JIT compilation, off with runtime.log_compiles: false
    if bool(getattr(cfg.runtime, "log_compiles", True)):
        from .help_compile_log import enable_compile_log
        enable_compile_log(jax_backend)

    # Data and forward model
    obs, fm_fnc = build_retrieval_inputs(cfg, in_dir)

    t_start_2 = time.perf_counter()

    print(f"[info] Starting Sampling")

    # Sampler output
    evidence_info: Dict[str, Any] = {}
    samples_dict: Dict[str, Any] = {}

    engine = cfg.sampling.engine

    # Jitter integrated out in the likelihood (`marginalise: true` on c)
    from .likelihood_marginalise import c_marginal_spec, check_jitter_model
    from .limb_asymmetry import jitter_param_name
    _jkey = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    check_jitter_model(cfg, _jkey)
    c_spec = c_marginal_spec(cfg, _jkey)
    # Offsets integrated out in the likelihood (`marginalise: true` on offset_<group>)
    from .likelihood import offset_marginal_spec
    o_spec = offset_marginal_spec(cfg, obs)
    marg_names = ([c_spec.name] if c_spec is not None else []) + (list(o_spec.names) if o_spec is not None else [])
    if marg_names:
        print(f"[info] Integrated out in the likelihood (not sampled): {', '.join(marg_names)}")

    # Run the sampler
    if engine == "nuts":
        backend = cfg.sampling.nuts.backend
        if backend == "blackjax":
            from .sampler_blackjax_MCMC import run_nuts_blackjax
            samples_dict = run_nuts_blackjax(cfg, obs, fm_fnc, exp_dir)
        elif backend == "numpyro":
            from .sampler_numpyro_MCMC import run_nuts_numpyro
            samples_dict = run_nuts_numpyro(cfg, obs, fm_fnc, exp_dir)
        else:
            raise ValueError(f"Unknown backend for NUTS: {backend!r}")

    elif engine == "jaxns":
        from .sampler_jaxns_NS import run_nested_jaxns
        samples_dict, evidence_info = run_nested_jaxns(cfg, obs, fm_fnc, exp_dir)

    elif engine == "blackjax_ns":
        from .sampler_blackjax_NS import run_nested_blackjax
        samples_dict, evidence_info = run_nested_blackjax(cfg, obs, fm_fnc, exp_dir)

    elif engine == "ultranest":
        from .sampler_ultranest_NS import run_nested_ultranest
        samples_dict, evidence_info = run_nested_ultranest(cfg, obs, fm_fnc, exp_dir)

    elif engine == "dynesty":
        from .sampler_dynesty_NS import run_nested_dynesty
        samples_dict, evidence_info = run_nested_dynesty(cfg, obs, fm_fnc, exp_dir)

    elif engine == "pymultinest":
        from .sampler_pymultinest_NS import run_nested_pymultinest
        samples_dict, evidence_info = run_nested_pymultinest(cfg, obs, fm_fnc, exp_dir)

    elif engine == "nautilus":
        from .sampler_nautilus_NS import run_nested_nautilus
        samples_dict, evidence_info = run_nested_nautilus(cfg, obs, fm_fnc, exp_dir)

    elif engine == "nessai":
        from .sampler_nessai_NS import run_nested_nessai
        samples_dict, evidence_info = run_nested_nessai(cfg, obs, fm_fnc, exp_dir)

    elif engine == "blackjax_smc":
        from .sampler_blackjax_SMC import run_smc_blackjax
        samples_dict, evidence_info = run_smc_blackjax(cfg, obs, fm_fnc, exp_dir)

    elif engine == "pocomc":
        from .sampler_pocomc_SMC import run_smc_pocomc
        samples_dict, evidence_info = run_smc_pocomc(cfg, obs, fm_fnc, exp_dir)

    else:
        raise ValueError(
            f"Unknown sampling.engine: {engine!r}. Options: "
            "nuts, jaxns, blackjax_ns, blackjax_smc, ultranest, dynesty, pymultinest, nautilus, nessai, pocomc"
        )

    print(f"[info] Finished Sampling")

    # Time
    t_end_2 = time.perf_counter()
    print(f"[info] Sampling took:", format_duration(t_end_2 - t_start_2))
    from .help_compile_log import compile_summary
    if (summary := compile_summary()) is not None:
        print(summary)

    # Posterior samples
    from .help_io import to_inferencedata, save_inferencedata, save_observed_data_csv
    samples_np = {k: np.asarray(v) for k, v in samples_dict.items()}

    # Log-likelihood of every posterior sample, for the .nc. Only warn on failure, so the run is not lost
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
        # The batch size of the engine is known to fit in memory, otherwise one sample at a time
        if marg_names:
            # Draw c and the offsets from their conditional posterior, one forward model per sample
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
    # Best likelihood, stored with the posterior
    idata = to_inferencedata(samples_np, cfg, include_fixed=False, sample_stats=sample_stats)
    if sample_stats is not None and np.isfinite(sample_stats["log_likelihood"]).any():
        ll = sample_stats["log_likelihood"]
        idata.attrs["max_log_likelihood"] = float(np.max(ll[np.isfinite(ll)]))
        if evidence_info:
            # Also in evidence.json
            evidence_info["max_log_likelihood"] = idata.attrs["max_log_likelihood"]
            evidence_info["median_log_likelihood"] = float(np.median(ll[np.isfinite(ll)]))
    if c_post is not None:
        # Joint best fit over the sampled and integrated parameters, at the highest profile ln L
        prof = np.asarray(c_post["log_likelihood_profile"]).ravel(); i_best = int(np.nanargmax(prof))
        best = {k: float(np.asarray(v).ravel()[i_best]) for k, v in c_post["best"].items()}
        extra = {"marginalised": marg_names,
                 "max_log_likelihood_at_draws": idata.attrs.get("max_log_likelihood", float("nan")),
                 "max_log_likelihood": float(prof[i_best]),
                 "max_log_likelihood_marginal": float(np.nanmax(c_post["log_likelihood_marginal"]))}
        if c_spec is not None:  # older key names, kept for old scripts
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
        # MCMC has no evidence: store the smallest bulk and tail ESS of the sampled parameters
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
    # Save the posterior
    out_nc = save_inferencedata(idata, exp_dir, evidence=evidence_info or None)
    print(f"[info] ArviZ posterior -> {out_nc}")
    if sample_stats is not None:
        print("[info] Per-sample log-likelihood saved in posterior.nc (sample_stats.log_likelihood), "
              "maximum in the max_log_likelihood attribute"
              + (" and evidence.json" if evidence_info else ""))
    # Print the evidence
    if evidence_info and "logZ" in evidence_info:
        print(f"[info] Evidence logZ = {float(evidence_info['logZ']):.3f} ± "
              f"{float(evidence_info.get('logZ_err', float('nan'))):.3f}, ESS = "
              f"{float(evidence_info.get('ESS', float('nan'))):.0f}, saved in posterior.nc attrs and evidence.json")

    # Copy of the observational data, as csv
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

    t_end = time.perf_counter()
    print(f"[done] Full model took:", format_duration(t_end - t_start))

if __name__ == "__main__":
    main()
