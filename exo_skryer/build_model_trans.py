"""
build_model_trans.py
====================

Forward model for transmission spectra (``physics.rt_scheme``: ``transit_1d``, ``transit_1_5d``,
``transit_1_5d_map``, ``transit_2d``, ``transit_3d``).

1. Columns: a column scheme (``trans_schemes.select_column_scheme``) builds every column of the
   zone grid (azimuth sectors x zenith slices, sector-major):

   - limb (``trans_scheme_limb``; transit_1d / 1_5d): one atmosphere per limb;
   - field (``trans_scheme_field``; transit_1_5d_map / 2d / 3d): isothermal zone columns from a
     horizontal field (``physics.T_field``, default kelp; ``shallow_water``), or two reference
     atmospheres mixed by weight maps.

   Each column is a full 1D atmosphere built with the ``build_common`` kernels; columns are vmapped.

2. RT and output, shared by all schemes: multi-column core (``RT_trans_core_os.sector_dR2`` /
   ``RT_trans_core_ck.sector_dR2_ro``) on one ray grid (``RT_trans_geometry``); Iceberg clouds
   (``physics.iceberg_cloud``) and partial cloud cover (``f_cloud``, transit_1d / 1_5d / 1_5d_map).
   Limb scheme: east / west columns; field and Iceberg: evening / morning spectra from
   azimuthal weights (``RT_trans_geometry.azimuth_weights``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from . import build_opacities as XS
from .build_chem import prepare_chemistry_kernel, init_chemistry
from .build_common import (
    TRANSIT_GEOMETRY,
    CkMix,
    attach_runtime,
    check_model_traces,
    extract_fixed_params,
    make_atmosphere_fn,
    make_column_fn,
    make_mu_kernel,
    make_opacity_fn,
    make_profile_fn,
    select_model,
    validate_model,
)
from .data_constants import bar
from .instru_convolve import apply_response_functions_cached, get_bandpass_cache
from .RT_trans_core_ck import column_dtau_ck, column_dtau_ck_trans, sector_dR2_ro, _get_ck_weights
from .RT_trans_core_os import RT_PRECISIONS, column_dtau_os, sector_dR2
from .RT_trans_geometry import SECTOR_LOOPS, azimuth_weights, insert_zone_edge
from .trans_schemes import ColumnContext, select_column_scheme

__all__ = ["build_forward_model_trans"]

_PRECISION_ALIASES = {"f32": "float32", "single": "float32", "32": "float32",
                      "f64": "float64", "double": "float64", "64": "float64"}


def _flag(raw) -> bool:
    return str(raw).strip().lower() in ("true", "1", "yes", "on")


def iceberg_dtau(states, params):
    """Grey Iceberg-cloud optical depth (ncol, nlay) of every column (Eq. 47).

    kappa_cld = 10**log_10_k_cld [m^-1] fills P >= P_cld (P_cld = 10**log_10_p_cld bar).
    A layer cut by P_cld gets its fraction (in log P) below P_cld, so a P_cld on a level
    reproduces POSEIDON's layer-centre switch. Pressures in the state are dyne cm^-2,
    dz in cm (kappa converted to cm^-1).
    """
    kappa = 10.0 ** params["log_10_k_cld"] * 1.0e-2
    lp = jnp.log(states["p_lev"])                                       # (ncol, nlev), bottom first
    lp_cld = jnp.log(10.0 ** params["log_10_p_cld"] * bar)
    below = jnp.clip((lp[:, :-1] - lp_cld) / (lp[:, :-1] - lp[:, 1:]), 0.0, 1.0)
    return kappa * states["dz"] * below


def _cloud_tau(state, comps):
    """Cloud optical depth (nlay, nwl[, ng]) of one column from its cloud opacity [cm^2 g^-1]."""
    k = comps["cloud"]
    return k * (state["rho_lay"] * state["dz"]).reshape((-1,) + (1,) * (k.ndim - 1))


def build_forward_model_trans(
    cfg,
    obs: Dict,
    stellar_flux: Optional[np.ndarray] = None,
    return_highres: bool = False,
    exp_dir: Optional[Path] = None,
) -> Callable[[Dict[str, jnp.ndarray]], Union[jnp.ndarray, Dict[str, jnp.ndarray]]]:
    """Build the JIT-compiled transmission forward model (see module docstring).

    Returns ``forward_model(params)`` giving the binned spectrum the likelihood uses
    (for 1.5D with limb observations: the evening then morning half-annulus spectra), or
    with ``return_highres`` a dict of high-resolution and binned spectra and diagnostics.
    """
    del stellar_flux  # transmission does not use the stellar spectrum
    rt_scheme = str(cfg.physics.rt_scheme).strip().lower()
    geometry = TRANSIT_GEOMETRY.get(rt_scheme, "1d")
    spec = select_model(cfg, geometry)
    init_chemistry(cfg, exp_dir)
    opac_cache = XS.runtime_opacity_cache()
    validate_model(cfg, spec, opac_cache)

    # Column scheme (limb or field): sets the zone grid
    scheme = select_column_scheme(cfg, geometry, spec)
    n_sector, n_slice = scheme.n_sector, scheme.n_slice
    azimuth_output = scheme.azimuth_output
    iceberg = _flag(getattr(cfg.physics, "iceberg_cloud", False))
    # Iceberg cloud opacity: the POSEIDON grey deck (log_10_k_cld [m^-1], benchmarks) or, by default,
    # the column's own cloud scheme (e.g. vert_cloud: slab + opac_cloud: grey_profile) masked in angle.
    iceberg_deck = iceberg and any(q.name in ("log_10_k_cld", "log_10_k_cld_joint") for q in cfg.params)
    has_limb_obs = (geometry in ("1_5d", "3d") or azimuth_output) and bool(obs.get("has_limb_observations", False))
    mode = "os" if not spec.ck else ("ck_trans" if spec.ck_mix is CkMix.TRANS else "ck")
    want_contrib = spec.contri_func
    # Sectors in parallel (vmap, default) or one at a time (map, less memory).
    sector_loop = str(getattr(cfg.physics, "sector_loop", "vmap")).strip().lower()
    if sector_loop not in SECTOR_LOOPS:
        raise ValueError(f"physics.sector_loop must be one of {SECTOR_LOOPS}, got {sector_loop!r}.")
    # Precision of the opacity sums and the RT: float32 (default) or float64 (physics.rt_precision).
    raw_precision = str(getattr(cfg.physics, "rt_precision", "float32")).strip().lower()
    rt_precision = _PRECISION_ALIASES.get(raw_precision, raw_precision)
    if rt_precision not in RT_PRECISIONS:
        raise ValueError(f"physics.rt_precision must be float32 or float64 (or f32/f64, single/double, "
                         f"32/64), got {raw_precision!r}.")

    nlay = int(getattr(cfg.physics, "nlay", 99))
    # Diagnostics only: limb-average band full width [deg], capped at the scheme's band (None: scheme's).
    # Default 20 deg: slant tau is concentrated within ~sqrt(H / R) of the terminator (|theta| <~ 10 deg).
    raw_band = getattr(cfg.physics, "limb_band_deg", 20.0)
    limb_band_diag = (None if raw_band is None or str(raw_band).strip().lower() in ("none", "off", "false")
                      else float(raw_band))
    if limb_band_diag is not None and not 0.0 < limb_band_diag <= 180.0:
        raise ValueError(f"physics.limb_band_deg must be in (0, 180] degrees or None, got {raw_band!r}.")
    wl_hi = jnp.asarray(np.asarray(XS.master_wavelength_cut(), dtype=float))
    bandpass_cache = get_bandpass_cache()
    chem, trace_species = prepare_chemistry_kernel(cfg, spec.chem, spec.opacity_schemes())
    mu_kernel = make_mu_kernel(cfg, spec, trace_species)
    atmosphere = make_atmosphere_fn(spec, chem, mu_kernel, nlay)
    profiles = make_profile_fn(spec, chem, nlay)
    column = make_column_fn(spec, mu_kernel, nlay)
    opacities = make_opacity_fn(spec)
    fixed_params = extract_fixed_params(cfg, scheme.param_geometry)

    @jax.jit
    def _forward_model_impl(params, wl, opac, bandpass):
        all_params = {**fixed_params, **params}
        joint, anchors = scheme.split_params(all_params)

        # State and opacities in one vmapped function: static fields of the state (nlay, nwl,
        # flags) are traced once they leave a vmap, and the opacity kernels need them static.
        def with_opacities(state, p):
            if rt_precision == "float32":
                state = {**state, "opac_float32": 1}     # opacity sums in float32 (aux_functions.opac_dtype)
            return state, p, opacities(state, p, opac)

        ctx = ColumnContext(
            column=lambda prof, p: with_opacities(*column(prof, p, wl, opac)),
            atmosphere=None if atmosphere is None else (lambda p: with_opacities(*atmosphere(p, wl, opac))),
            profiles=profiles)
        cols = scheme.columns(all_params, joint, anchors, ctx)
        states, col_params, comps = cols.states, cols.col_params, cols.comps
        theta_edges, w_night, frac_all = cols.theta_edges, cols.w_night, cols.sector_frac

        # Columns are sector-major: (nsector * nslice, ...) -> (nsector, nslice, ...).
        grid = lambda x: x.reshape((n_sector, n_slice) + x.shape[1:])
        R_s = states["R_s"][0]
        r_low = grid(states["R0"][:, None] + states["z_lev"][:, :-1])
        r_up = grid(states["R0"][:, None] + states["z_lev"][:, 1:])
        g_weights = _get_ck_weights(opac)[: comps["line"].shape[-1]] if mode == "ck" else None
        partial_cloud = "f_cloud" in col_params and "cloud" in comps

        # With rt_precision float32 the RT inputs are built in float32 (half the memory traffic).
        rt_dtype = jnp.float32 if rt_precision == "float32" else None
        lowp = (lambda x: x) if rt_dtype is None else (lambda x: x.astype(rt_dtype))

        def column_dtau(clear: bool):
            """Vertical optical depths of every column on the (nsector, nslice, ...) grid."""
            if mode == "ck_trans":
                dcont, dspec = jax.vmap(lambda s, c: column_dtau_ck_trans(s, c, clear, rt_dtype))(states, comps)
                return grid(dcont), jnp.moveaxis(grid(dspec), 2, 1)          # (nsec, nspec, nslice, ...)
            if mode == "ck":
                return grid(jax.vmap(lambda s, c: lowp(column_dtau_ck(s, c, opac, clear)))(states, comps))
            return grid(jax.vmap(lambda s, c: lowp(column_dtau_os(s, c, clear)))(states, comps))

        def areas(dt, edges, zone=None, cloud=None, cloudy=None):
            """Per-sector absorbing area (nsector, nwl[, ng]), per-cell contribution, R_base.

            ``edges`` may be zone edges with ``zone`` (nslice',) the column of each zone (an
            inserted zone edge). With ``cloud`` (nsector, nslice, nlay[, nwl]), a per-column
            cloud optical depth present in the ``cloudy`` zones, the area is (nsector, 2, nwl[, ng]):
            clear and cloudy from one gas pass.
            """
            cloud_fn = None if cloud is None else (lambda j: cloud[j])
            if mode == "ck_trans":
                dcont, dspec = dt
                dR2, R_base = sector_dR2_ro(r_low, r_up, edges, lambda j: (dcont[j], dspec[j]),
                                            _get_ck_weights(opac), sector_loop, cloud_fn, rt_precision, zone, cloudy)
                return dR2, None, R_base
            return sector_dR2(r_low, r_up, edges, lambda j: dt[j], g_weights, want_contrib, sector_loop, cloud_fn,
                              rt_precision, zone, cloudy)

        # With an Iceberg mask on the column clouds the base columns are clear.
        dtau = column_dtau(clear=iceberg and not iceberg_deck)
        if iceberg:
            # Clear and cloudy areas of every sector from one gas pass on the zone grid with
            # theta_0 inserted; the cloud optical depth is added only in the cloudy zones.
            W = azimuth_weights(cols.phi_edges, jnp.deg2rad(joint.get("phi_0_cld", -90.0)),
                                joint.get("f_cld", 1.0), cloud=True)                  # (nsec, 2, 2)
            edges_c, zone_c, cloudy_zone = insert_zone_edge(
                theta_edges, jnp.deg2rad(joint.get("theta_0_cld", -90.0)))
            if iceberg_deck:
                tau = lowp(grid(iceberg_dtau(states, joint)))             # (nsec, nslice, nlay)
            else:
                tau = lowp(grid(jax.vmap(_cloud_tau)(states, comps)))     # (nsec, nslice, nlay, nwl)
            dR2_cs, _, R_base = areas(dtau, edges_c, zone_c, tau, cloudy_zone)
            dR2 = contrib = None
        else:
            dR2, contrib, R_base = areas(dtau, theta_edges)
        if partial_cloud:
            f = jnp.clip(grid(col_params["f_cloud"])[:, 0], 0.0, 1.0)            # (nsector,)
            dR2_clear, contrib_clear, _ = areas(column_dtau(clear=True), theta_edges)
            fb = f.reshape((-1,) + (1,) * (dR2.ndim - 1))
            dR2 = fb * dR2 + (1.0 - fb) * dR2_clear
            if want_contrib:
                fc = f.reshape((-1,) + (1,) * (contrib.ndim - 1))
                contrib = fc * contrib + (1.0 - fc) * contrib_clear

        def limb_block():
            """Per-column profiles and evening / morning limb weights (see ``limb_summary``).

            weights (ncol, 2): column share of each limb (sums to 1), azimuthal share x slice overlap
            with the terminator band (``cols.limb_band``, capped at ``physics.limb_band_deg``).
            cloud_cover (ncol, nlay): slab cover x condensation mask x maps.cloud amount x f_cloud.
            """
            if azimuth_output:
                a = azimuth_weights(cols.phi_edges)[:, 0, :]
            elif n_sector == 2:
                a = jnp.eye(2)                                                # east = evening, west = morning
            else:
                a = jnp.ones((1, 2))
            if n_slice == 1 or cols.limb_band is None:
                s = jnp.ones(n_slice)
            else:
                band = cols.limb_band if limb_band_diag is None else jnp.minimum(
                    cols.limb_band, jnp.deg2rad(limb_band_diag))
                b = 0.5 * band
                s = jnp.clip(jnp.minimum(theta_edges[1:], b) - jnp.maximum(theta_edges[:-1], -b), 0.0, None)
            w = (a[:, None, :] * s[None, :, None]).reshape(n_sector * n_slice, 2)
            w = w / jnp.sum(w, axis=0, keepdims=True)
            cover = states.get("cloud_cover_lay", jnp.zeros_like(states["T_lay"]))
            if cols.cloud_amount is not None:
                cover = cover * cols.cloud_amount[:, None]
            if partial_cloud:
                cover = cover * jnp.clip(col_params["f_cloud"], 0.0, 1.0)[:, None]
            return {"weights": w, "p_lay": states["p_lay"][0], "T_lay": states["T_lay"], "cloud_cover": cover,
                    "vmr": {k: v for k, v in states["vmr_lay"].items() if not k.startswith("__")}}

        def depth(dR2_s):
            """Full-circle-equivalent depth of each sector (nsector, nwl), g-weighted."""
            D = (R_base**2 + dR2_s) / (R_s**2)
            return jnp.sum(D * g_weights.astype(D.dtype), axis=-1) if g_weights is not None else D

        if azimuth_output or iceberg:
            # Shares of the full annulus per (sector, clear/cloudy, evening/morning).
            if iceberg:
                D_cs = depth(dR2_cs)                                          # (nsec, 2, nwl)
            else:
                W = azimuth_weights(cols.phi_edges)[:, :1]
                D_cs = depth(dR2)[:, None]
            D_limb = jnp.einsum("jce,jc...->e...", W, D_cs)                  # (2, nwl): evening, morning
            frac_all = jnp.sum(W, axis=(1, 2))
            D_hires = jnp.sum(D_limb, axis=0)
            if not azimuth_output and n_sector == 2:
                D_sector = D_limb                                             # east = evening, west = morning
        else:
            # Each sector's share of the transit depth; they sum to the total.
            frac = frac_all.reshape((-1,) + (1,) * (dR2.ndim - 1))
            D_sector = frac * (R_base**2 + dR2) / (R_s**2)                   # (nsector, nwl[, ng])
            if g_weights is not None:
                D_sector = jnp.sum(D_sector * g_weights.astype(D_sector.dtype), axis=-1)
            D_hires = jnp.sum(D_sector, axis=0)

        if geometry == "1d" and not azimuth_output:
            D_bin = apply_response_functions_cached(D_hires, bandpass)
            if not return_highres:
                return D_bin
            state0 = tree_util.tree_map(lambda x: x[0], states)
            comps0 = tree_util.tree_map(lambda x: x[0], comps)
            result = {"hires": D_hires, "binned": D_bin, "limb": limb_block()}
            atm = {k: state0[k] for k in ("p_lev", "T_lev", "p_lay", "T_lay", "mu_lay", "q_c_lay", "Kzz_lay")
                   if k in state0}
            atm["vmr"] = {k: v for k, v in state0["vmr_lay"].items() if not k.startswith("__")}
            result["atm"] = atm
            if spec.cloud is not None:
                result["cloud_optics"] = {k: comps0[k] for k in ("cloud", "cloud_ssa", "cloud_g")}
            if want_contrib:
                dR2_w = jnp.sum(dR2 * g_weights, axis=-1) if g_weights is not None else dR2
                result["contrib_func"] = contrib[0, 0] / jnp.maximum(dR2_w[0][None, :], 1e-30)
                result["p_lay"] = state0["p_lay"]
            return result

        if azimuth_output:
            # Evening / morning half-annulus shares (each a 1/2 of the annulus), like 1.5D east / west.
            binned_limb = jax.vmap(lambda d: apply_response_functions_cached(d, bandpass))(D_limb)
            D_bin = jnp.sum(binned_limb, axis=0)
            if has_limb_obs:
                likelihood = jnp.concatenate([binned_limb[0][obs["east_slice"]], binned_limb[1][obs["west_slice"]]])
            else:
                likelihood = D_bin
            if not return_highres:
                return likelihood
            diag = {"r_low_columns": r_low, "r_up_columns": r_up, "sector_frac": frac_all, "azimuth_weights": W}
            if mode == "os":
                diag["dtau_columns"] = dtau
            if iceberg_deck:
                diag["dtau_cloud_columns"] = grid(iceberg_dtau(states, all_params))
            diag.update(cols.diag)
            return {
                "hires": D_hires, "binned": D_bin, "binned_likelihood": likelihood,
                "hires_east": 2.0 * D_limb[0], "hires_west": 2.0 * D_limb[1],
                "hires_east_scaled": D_limb[0], "hires_west_scaled": D_limb[1],
                "binned_east": 2.0 * binned_limb[0], "binned_west": 2.0 * binned_limb[1],
                "binned_east_scaled": binned_limb[0], "binned_west_scaled": binned_limb[1],
                "theta_edges": theta_edges, "night_weight": w_night,
                "p_lay": states["p_lay"][0], "T_lay_columns": states["T_lay"],
                "z_lev_columns": states["z_lev"], "limb": limb_block(), **diag,
            }

        # 1.5D / 3D: sector j's depth is its half-annulus share (= 0.5 x its full-circle depth).
        binned_sector = jax.vmap(lambda d: apply_response_functions_cached(d, bandpass))(D_sector)
        binned_combined = jnp.sum(binned_sector, axis=0)
        if has_limb_obs:
            binned_likelihood = jnp.concatenate(
                [binned_sector[0][obs["east_slice"]], binned_sector[1][obs["west_slice"]]], axis=0)
        else:
            binned_likelihood = binned_combined
        if not return_highres:
            return binned_likelihood
        extra = {}
        if geometry == "3d":
            extra = {"theta_edges": theta_edges, "night_weight": w_night,
                     "T_lay_columns": grid(states["T_lay"]), "z_lev_columns": grid(states["z_lev"])}
        return {**extra,
            "hires_east": D_sector[0] / scheme.fracs[0], "hires_west": D_sector[1] / scheme.fracs[1],
            "hires_combined": D_hires,
            "hires_east_scaled": D_sector[0], "hires_west_scaled": D_sector[1],
            "binned_east": binned_sector[0] / scheme.fracs[0], "binned_west": binned_sector[1] / scheme.fracs[1],
            "binned_combined": binned_combined,
            "binned_east_scaled": binned_sector[0], "binned_west_scaled": binned_sector[1],
            "binned_likelihood": binned_likelihood,
            "p_lay_east": grid(states["p_lay"])[0, 0], "p_lay_west": grid(states["p_lay"])[1, 0],
            "T_lay_east": grid(states["T_lay"])[0, 0], "T_lay_west": grid(states["T_lay"])[1, 0],
            "limb": limb_block(),
        }

    runtime_args = (wl_hi, opac_cache, bandpass_cache)
    check_model_traces(cfg, _forward_model_impl, *runtime_args)

    def forward_model(params: Dict[str, jnp.ndarray]):
        return _forward_model_impl(params, *runtime_args)

    return attach_runtime(forward_model, _forward_model_impl, runtime_args)
