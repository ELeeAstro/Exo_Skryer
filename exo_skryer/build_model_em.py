"""
build_model_em.py
=================

Forward model for emission spectra:

- ``emission_1d``: one column,
  ``atmosphere -> opacities -> emission RT (physics.em_scheme) -> instrument binning``.
- ``emission_1_5d``: two independent 1D columns ``c1`` / ``c2`` (e.g. hot / cold regions of
  a dayside, or patchy brown-dwarf surfaces), mixed by area with no viewing geometry:
  ``F = f_area F_c1 + (1 - f_area) F_c2``. Parameters are tagged ``_joint`` / ``_c1`` /
  ``_c2`` (``limb_asymmetry``; ``delta_<name>_c2`` gives an offset from c1) and
  ``f_area_joint`` is the area fraction of c1. Each column may itself use ``f_cloud``.
- ``emission_2d`` / ``emission_3d`` (planned): resolved columns with viewing geometry (phase curves).

Planet emission is normalised by the stellar spectrum (or an ``F_star`` parameter);
brown dwarfs (``physics.emission_mode: brown_dwarf``) are not.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Callable, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np

from . import build_opacities as XS
from .build_chem import prepare_chemistry_kernel, init_chemistry
from .build_common import (
    select_model,
    validate_model,
    extract_fixed_params,
    make_mu_kernel,
    make_atmosphere_fn,
    make_opacity_fn,
    check_model_traces,
    attach_runtime,
    parse_rt_precision,
)
from .instru_convolve import apply_response_functions_cached, get_bandpass_cache
from .RT_em_solvers import FLOAT32_EM_SCHEMES
from .limb_asymmetry import ANCHOR_TAGS, stack_anchor_params

__all__ = ['build_forward_model_em']


def build_forward_model_em(
    cfg,
    obs: Dict,
    stellar_flux: Optional[np.ndarray] = None,
    return_highres: bool = False,
    exp_dir: Optional[Path] = None,
) -> Callable[[Dict[str, jnp.ndarray]], Union[jnp.ndarray, Dict[str, jnp.ndarray]]]:
    """Build the JIT-compiled emission forward model.

    The model runs ``atmosphere -> opacities -> emission RT -> instrument binning``
    using the kernels named in ``cfg.physics`` (see :mod:`exo_skryer.kernel_registry`).

    Parameters
    ----------
    cfg : config object
        Configuration object containing physics settings (`cfg.physics`),
        opacity configuration (`cfg.opac`), and retrieval parameters (`cfg.params`).
    obs : dict
        Observational data dictionary (unused here; kept for the common builder signature).
    stellar_flux : `~numpy.ndarray`, optional
        Stellar flux on the high-resolution grid. Planet emission needs either
        this or an ``F_star`` parameter.
    return_highres : bool, optional
        If True, return ``{'hires': D_hires, 'binned': D_bin}`` (plus
        ``contrib_func`` and ``p_lay`` when contribution functions are on).
        Otherwise return only the binned spectrum.
    exp_dir : `~pathlib.Path`, optional
        Experiment directory used to resolve relative chemistry data paths
        (NASA-9, FastChem grid, atmodeller). Defaults to the current working
        directory when the data has not already been loaded.

    Returns
    -------
    forward_model : callable
        ``forward_model(params) -> spectrum`` (or dict, see ``return_highres``).
        Build-time checks raise if the config or loaded data are inconsistent.
    """
    rt_scheme = str(getattr(cfg.physics, "rt_scheme", "")).strip().lower()
    if rt_scheme in ("emission_2d", "emission_3d"):
        raise NotImplementedError(f"physics.rt_scheme: {rt_scheme} is planned; use emission_1d or emission_1_5d.")
    if rt_scheme not in ("emission_1d", "emission_1_5d"):
        raise ValueError(f"Unknown emission rt_scheme '{rt_scheme}'. Options: emission_1d | emission_1_5d")
    two_col = rt_scheme == "emission_1_5d"
    geometry = "1_5d" if two_col else "1d"
    spec = select_model(cfg, geometry)
    # Setup loaders first: user profiles set nlay and add cloud tables to the cache.
    init_chemistry(cfg, exp_dir)
    opac_cache = XS.runtime_opacity_cache()
    validate_model(cfg, spec, opac_cache)

    # Planet emission needs stellar normalisation up front (no fallback inside JIT).
    if not spec.is_brown_dwarf and stellar_flux is None:
        if not {"F_star", "F_star_joint"} & {p.name for p in cfg.params}:
            raise ValueError("Planet emission mode requires either stellar_flux input or parameter 'F_star'.")

    # Precision of the opacity sums, Planck function and solver (physics.rt_precision).
    low = parse_rt_precision(cfg, "float64") == "float32"
    em_scheme = str(getattr(cfg.physics, "em_scheme", "eaa")).strip().lower()
    if low and em_scheme not in FLOAT32_EM_SCHEMES:
        raise ValueError(f"physics.rt_precision: float32 is not accurate enough with em_scheme '{em_scheme}'; "
                         f"use float64, or em_scheme eaa, dda or sh4.")

    nlay = int(getattr(cfg.physics, "nlay", 99))
    wl_hi = jnp.asarray(np.asarray(XS.master_wavelength_cut(), dtype=float))
    has_stellar_flux = jnp.asarray(1 if stellar_flux is not None else 0, dtype=jnp.int32)
    if stellar_flux is not None:
        stellar_flux_arr = jnp.asarray(stellar_flux, dtype=jnp.float64)
    else:
        stellar_flux_arr = jnp.zeros_like(wl_hi, dtype=jnp.float64)
    bandpass_cache = get_bandpass_cache()

    chem, trace_species = prepare_chemistry_kernel(cfg, spec.chem, spec.opacity_schemes())
    mu = make_mu_kernel(cfg, spec, trace_species)
    atmosphere = make_atmosphere_fn(spec, chem, mu, nlay)
    opacities = make_opacity_fn(spec)
    fixed_params = extract_fixed_params(cfg, geometry)

    def column_spectrum(col_params, wl, stellar_flux_runtime, has_stellar_flux_runtime, opac):
        """One 1D column: (spectrum, contrib_func, state, opacity components)."""
        state, full_params = atmosphere(col_params, wl, opac)
        state["is_brown_dwarf"] = spec.is_brown_dwarf
        state["stellar_flux"] = stellar_flux_runtime
        state["has_stellar_flux"] = has_stellar_flux_runtime

        if low:
            state["opac_float32"] = 1                  # opacity sums in float32 (aux_functions.opac_dtype)
        components = opacities(state, full_params, opac)
        rt_state = state
        if low:
            rt_state = {**state, **{k: state[k].astype(jnp.float32) for k in ("wl", "T_lev", "rho_lay", "dz")}}
            components = {k: v.astype(jnp.float32) for k, v in components.items()}
        # RT kernels return (spectrum, contrib_func); contrib_func is zeros when off.
        D_hires, contrib_func = spec.rt(rt_state, full_params, components, opac)
        return D_hires, contrib_func, state, components

    def diagnostics(state, components):
        """The atmosphere and cloud optics the RT used, for checking against inputs."""
        atm = {k: state[k] for k in ("p_lev", "T_lev", "p_lay", "T_lay", "mu_lay", "q_c_lay", "Kzz_lay")
               if k in state}
        atm["vmr"] = {k: v for k, v in state["vmr_lay"].items() if not k.startswith("__")}
        cloud = ({k: components[k] for k in ("cloud", "cloud_ssa", "cloud_g")}
                 if spec.cloud is not None else None)
        return atm, cloud

    @jax.jit
    def _forward_model_1_5d(params, wl, stellar_flux_runtime, has_stellar_flux_runtime, opac, bandpass):
        joint, cols = stack_anchor_params({**fixed_params, **params}, ANCHOR_TAGS["emission_1_5d"])

        def one(p):
            D, cf, state, comps = column_spectrum(p, wl, stellar_flux_runtime, has_stellar_flux_runtime, opac)
            atm, cloud = diagnostics(state, comps)
            return D, cf, atm, cloud

        D_cols, cf_cols, atm, cloud = jax.vmap(one)(cols)          # (2, nwl), (2, nlay, nwl), ...
        f = jnp.clip(joint["f_area"], 0.0, 1.0)
        w = jnp.stack([f, 1.0 - f]).astype(D_cols.dtype)
        wD = w[:, None] * D_cols                                    # each column's share of the flux
        D_hires = jnp.sum(wD, axis=0)
        D_bin = apply_response_functions_cached(D_hires, bandpass)
        if not return_highres:
            return D_bin

        binned_cols = jax.vmap(lambda d: apply_response_functions_cached(d, bandpass))(D_cols)
        result = {
            "hires": D_hires, "binned": D_bin, "f_area": f,
            # Each column's spectrum as if it covered the whole disc, and its area-weighted share.
            "hires_c1": D_cols[0], "hires_c2": D_cols[1],
            "binned_c1": binned_cols[0], "binned_c2": binned_cols[1],
            "hires_c1_scaled": wD[0], "hires_c2_scaled": wD[1],
            "binned_c1_scaled": w[0] * binned_cols[0], "binned_c2_scaled": w[1] * binned_cols[1],
            "atm": atm,                                             # leading column axis (c1, c2)
        }
        if cloud is not None:
            result["cloud_optics"] = cloud
        if spec.contri_func:
            # Flux-weighted mix of the normalised column contribution functions.
            num = jnp.sum(wD[:, None, :] * cf_cols, axis=0)
            result["contrib_func"] = num / jnp.maximum(jnp.sum(num, axis=0, keepdims=True), 1e-30)
            result["contrib_func_columns"] = cf_cols
            result["p_lay"] = atm["p_lay"][0]
        return result

    @jax.jit
    def _forward_model_impl(params, wl, stellar_flux_runtime, has_stellar_flux_runtime, opac, bandpass):
        D_hires, contrib_func, state, components = column_spectrum(
            {**fixed_params, **params}, wl, stellar_flux_runtime, has_stellar_flux_runtime, opac)
        D_bin = apply_response_functions_cached(D_hires, bandpass)

        if return_highres:
            result = {"hires": D_hires, "binned": D_bin}
            atm, cloud = diagnostics(state, components)
            result["atm"] = atm
            if cloud is not None:
                result["cloud_optics"] = cloud
            if spec.contri_func:
                result["contrib_func"] = contrib_func
                result["p_lay"] = state["p_lay"]
            return result
        return D_bin

    if two_col:
        _forward_model_impl = _forward_model_1_5d
    runtime_args = (wl_hi, stellar_flux_arr, has_stellar_flux, opac_cache, bandpass_cache)
    check_model_traces(cfg, _forward_model_impl, *runtime_args)

    def forward_model(params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        return _forward_model_impl(params, *runtime_args)

    return attach_runtime(forward_model, _forward_model_impl, runtime_args)
