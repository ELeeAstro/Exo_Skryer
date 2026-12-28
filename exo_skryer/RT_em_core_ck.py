"""Emission spectra with correlated-k opacities (registry: emission_1d/ck)."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import jax.numpy as jnp

from .aux_functions import sum_present
from jax import lax

from .data_constants import pc
from .RT_em_solvers import solve_alpha_eaa
from .RT_em_core_os import _planck_lambda, _scale_flux_ratio

__all__ = ["compute_emission_spectrum_1d_ck"]


def _get_ck_weights(opac: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    g_weights = opac.get("g_weights")
    if g_weights is None:
        raise RuntimeError("Missing opac['g_weights'] for c-k integration.")
    return g_weights


def _sum_opacity_components_ck(
    state: Dict[str, jnp.ndarray],
    opacity_components: Mapping[str, jnp.ndarray],
    opac: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    nlay = state["rho_lay"].shape[0]
    nwl = state["wl"].shape[0]

    # No opacity, all zero
    if not opacity_components:
        g_weights = _get_ck_weights(opac)
        ng = g_weights.shape[-1]
        return jnp.zeros((nlay, nwl, ng))

    # Line opacity for each g-point, zero if there is none
    line_opacity = opacity_components.get("line")
    if line_opacity is None:
        g_weights = _get_ck_weights(opac)
        ng = g_weights.shape[-1]
        line_opacity = jnp.zeros((nlay, nwl, ng))

    # Add the grey-in-g opacities to every g-point
    summed_2d = sum_present(opacity_components, ("rayleigh", "cia", "special", "cloud"))
    if summed_2d is None:
        return line_opacity
    return line_opacity + summed_2d[:, :, None]


def _layer_optical_depth_ck(k_tot: jnp.ndarray, rho: jnp.ndarray, dz: jnp.ndarray) -> jnp.ndarray:
    return k_tot * rho[:, None, None] * dz[:, None, None]


def _compute_scattering_properties(
    opacity_components: Mapping[str, jnp.ndarray],
    state: Dict[str, jnp.ndarray],
    k_tot: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    nlay, nwl = k_tot.shape[:2]

    def _get_component(name, shape):
        arr = opacity_components.get(name)
        if arr is None:
            return jnp.zeros(shape)
        return arr

    # Scattering opacities
    base_shape = (nlay, nwl)
    k_ray = _get_component("rayleigh", base_shape)
    k_cloud_ext = _get_component("cloud", base_shape)
    cloud_ssa = _get_component("cloud_ssa", base_shape)
    cloud_g = _get_component("cloud_g", base_shape)

    # MADT can give a slightly negative Q_sca
    k_cloud_scat = jnp.maximum(cloud_ssa * k_cloud_ext, 0.0)
    k_tot_scat = k_ray + k_cloud_scat
    k_tot_safe = jnp.maximum(k_tot, 1.0e-30)

    # Scattering-weighted asymmetry, g = 0 for Rayleigh
    g = k_cloud_scat * cloud_g / jnp.maximum(k_tot_scat, 1.0e-30)
    g = jnp.broadcast_to(g[:, :, None], k_tot.shape)

    k_tot_scat = k_tot_scat[:, :, None]
    ssa = jnp.clip(k_tot_scat / k_tot_safe, 0.0, 0.99)
    return ssa, g


def compute_emission_spectrum_1d_ck(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    opacity_components: Mapping[str, jnp.ndarray],
    opac: Dict[str, jnp.ndarray],
    emission_solver=solve_alpha_eaa,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    # Column properties
    contri_func = state.get("contri_func", False)
    dtype = state["wl"].dtype
    wl_cm = jnp.asarray(state["wl"], dtype=dtype) * 1.0e-4
    T_lev = jnp.asarray(state["T_lev"], dtype=dtype)
    rho_lay = jnp.asarray(state["rho_lay"], dtype=dtype)
    dz = jnp.asarray(state["dz"], dtype=dtype)
    # Planck function at the levels, and of the internal temperature
    be_levels = _planck_lambda(wl_cm[None, :], T_lev[:, None])
    if "T_int" in params:
        T_int = jnp.asarray(params["T_int"], dtype=dtype)
        be_internal = _planck_lambda(wl_cm[None, :], T_int[None, None])[0]
    else:
        be_internal = jnp.zeros_like(be_levels[-1])

    if contri_func:

        def _olr_for_components(
            components: Mapping[str, jnp.ndarray], k_tot_local: jnp.ndarray
        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
            # Single scattering albedo, asymmetry and optical depth
            ssa_ck, g_ck = _compute_scattering_properties(
                components,
                state,
                k_tot_local,
            )
            dtau_ck = _layer_optical_depth_ck(k_tot_local, rho_lay, dz)
            # g-points first, for the scan
            g_weights = _get_ck_weights(opac)
            dtau_by_g = jnp.moveaxis(dtau_ck, -1, 0)
            ssa_by_g = jnp.moveaxis(ssa_ck, -1, 0)
            g_by_g = jnp.moveaxis(g_ck, -1, 0)
            g_weights = g_weights[: dtau_by_g.shape[0]]

            def _scan_body(carry, inputs):
                """Add the flux and contribution of one g-point."""
                olr_accum, contrib_accum = carry
                dtau_slice, ssa_slice, g_slice, weight = inputs
                olr_g, layer_contrib_g = emission_solver(
                    be_levels, dtau_slice, ssa_slice, g_slice, be_internal,
                    return_layer_contrib=True
                )
                weight_lw = weight.astype(olr_accum.dtype)
                weight_cf = weight.astype(contrib_accum.dtype)
                olr_accum = olr_accum + weight_lw * olr_g
                contrib_accum = contrib_accum + weight_cf * layer_contrib_g
                return (olr_accum, contrib_accum), None

            # Sum over the g-points
            olr_init = jnp.zeros_like(be_levels[0])
            contrib_init = jnp.zeros((state["dz"].shape[0], state["wl"].shape[0]), dtype=be_levels.dtype)
            (olr_out, contrib_out), _ = lax.scan(
                _scan_body, (olr_init, contrib_init), (dtau_by_g, ssa_by_g, g_by_g, g_weights)
            )
            return olr_out, contrib_out
    else:

        def _olr_for_components(
            components: Mapping[str, jnp.ndarray], k_tot_local: jnp.ndarray
        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
            # Single scattering albedo, asymmetry and optical depth
            ssa_ck, g_ck = _compute_scattering_properties(
                components,
                state,
                k_tot_local,
            )
            dtau_ck = _layer_optical_depth_ck(k_tot_local, rho_lay, dz)
            # g-points first, for the scan
            g_weights = _get_ck_weights(opac)
            dtau_by_g = jnp.moveaxis(dtau_ck, -1, 0)
            ssa_by_g = jnp.moveaxis(ssa_ck, -1, 0)
            g_by_g = jnp.moveaxis(g_ck, -1, 0)
            g_weights = g_weights[: dtau_by_g.shape[0]]

            def _scan_body(olr_accum, inputs):
                """Add the flux of one g-point."""
                dtau_slice, ssa_slice, g_slice, weight = inputs
                olr_g, _ = emission_solver(
                    be_levels, dtau_slice, ssa_slice, g_slice, be_internal,
                    return_layer_contrib=False
                )
                return olr_accum + weight.astype(olr_accum.dtype) * olr_g, None

            # Sum over the g-points
            olr_init = jnp.zeros_like(be_levels[0])
            olr_out, _ = lax.scan(_scan_body, olr_init, (dtau_by_g, ssa_by_g, g_by_g, g_weights))
            contrib_out = jnp.zeros((state["dz"].shape[0], state["wl"].shape[0]), dtype=be_levels.dtype)
            return olr_out, contrib_out

    # Flux of the cloudy column
    k_tot_cloud = _sum_opacity_components_ck(state, opacity_components, opac)
    olr_cloud, layer_contrib_cloud = _olr_for_components(opacity_components, k_tot_cloud)

    # Partial cloud cover, mix with the flux of the clear column
    if "f_cloud" in params and "cloud" in opacity_components:
        f_cloud = jnp.clip(params["f_cloud"], 0.0, 1.0)
        cloud_ext = opacity_components["cloud"]

        # Same opacities without the cloud
        zeros = jnp.zeros_like(cloud_ext)
        opacity_clear = dict(opacity_components)
        opacity_clear["cloud"] = zeros
        opacity_clear["cloud_ssa"] = zeros
        opacity_clear["cloud_g"] = zeros
        k_tot_clear = _sum_opacity_components_ck(state, opacity_clear, opac)

        # Flux of the clear column, and the average
        olr_clear, layer_contrib_clear = _olr_for_components(opacity_clear, k_tot_clear)
        olr = f_cloud * olr_cloud + (1.0 - f_cloud) * olr_clear
        layer_contrib_flux = f_cloud * layer_contrib_cloud + (1.0 - f_cloud) * layer_contrib_clear
    else:
        olr = olr_cloud
        layer_contrib_flux = layer_contrib_cloud

    # Dilution factor
    s_dilute = jnp.asarray(params.get("s_dilute", 1.0))
    top_flux = s_dilute * jnp.asarray(olr, dtype=float)  # float64: R^2 F_star is near the float32 limit
    # Flux at the distance of a brown dwarf, or planet to star flux ratio
    if state.get("is_brown_dwarf", False):
        R0 = jnp.asarray(state["R0"], dtype=top_flux.dtype)
        D = params["D"]
        f_p = 10.0 ** jnp.asarray(params.get("log_10_f_p", 0.0), dtype=top_flux.dtype)
        distance = D * pc
        final_spectrum = top_flux * f_p * (R0 / distance) ** 2
    else:
        final_spectrum = _scale_flux_ratio(top_flux, state, params)

    # Contribution function, normalised at each wavelength
    if contri_func:
        layer_contrib = jnp.clip(layer_contrib_flux, 0.0)
        contrib_func_norm = layer_contrib / jnp.maximum(layer_contrib.sum(axis=0, keepdims=True), 1e-30)
    else:
        contrib_func_norm = jnp.zeros((state["dz"].shape[0], final_spectrum.shape[0]), dtype=final_spectrum.dtype)

    return final_spectrum, contrib_func_norm
