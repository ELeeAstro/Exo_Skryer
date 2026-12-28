"""Field column scheme: a horizontal field on the sphere (``physics.T_field``, see ``shallow_water``) sets the columns.

Zone grid: ``sw_n_phi`` (even) northern sectors in azimuth, mirrored to the south, and along the ray one day slice,
``n_slice_dn`` slices over ``sw_beta_dn`` and one night slice. Fields are averaged over ``sw_n_sub``^2 points per zone.

- ``transit_1_5d_map``: one full-chord column per limb, from the field averaged over |theta| <= ``sw_beta_dn`` / 2
- ``transit_2d``: one latitude bin per limb (``sw_n_phi: 2``), cut along the ray (orange slices)
- ``transit_3d``: as transit_2d with ``sw_n_phi`` sectors

``physics.T_field_mode``:

- ``isothermal``: each column is isothermal at the zone mean of the field, parameters are untagged.
  ``T_field_target: T_strat`` sets T_strat instead of T_iso. ``T_field_cloud: cold`` puts cloud where T < ``T_c`` [K],
  as f_cloud in transit_1_5d_map and as a cloud opacity factor in transit_2d and transit_3d. ``sh_fields`` gives a
  parameter its own spherical harmonic field.
- ``two_profile``: reference atmospheres ``_day`` (h = 1) and ``_night`` (h = 0) are mixed with weight maps
  (``physics.maps``, default h). T and parameters are linear, VMRs log-linear and renormalised, ``maps.cloud`` scales
  the cloud opacity. ``_east`` and ``_west`` pairs are set per limb and not mixed.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import shallow_water as SW
from .limb_asymmetry import EAST_TAG, WEST_TAG, split_limb_tag, stack_anchor_params
from .RT_trans_geometry import FULL_CHORD
from .trans_schemes import Columns, ColumnScheme, interp_columns

_LIMB_TAGS = (EAST_TAG, WEST_TAG)


def _is_limb_param(name: str) -> bool:
    """A parameter given per limb (``_east`` / ``_west``)."""
    return split_limb_tag(str(name))[1] in _LIMB_TAGS

__all__ = ["FieldScheme"]


class FieldScheme(ColumnScheme):
    """Columns from a horizontal field, isothermal or mixed from two reference atmospheres."""
    name = "field"
    azimuth_output = True

    def __init__(self, cfg, geometry: str, sw: SW.SWSettings):
        self.sw = sw
        self.two_profile = sw.mode == "two_profile"
        self.maps = SW.parse_maps(cfg.physics) if self.two_profile else None
        self.limb_map = geometry == "1_5d_map"     # one full-chord column per limb
        # two_profile uses _day, _night and _joint tags, isothermal is untagged
        self.param_geometry = ("1_5d_map" if self.limb_map else geometry) if self.two_profile else "1d"
        self.grid = SW.make_grid(sw.nlat, sw.nlon)
        self.phi_edges = jnp.linspace(-0.5 * jnp.pi, 0.5 * jnp.pi, sw.n_phi + 1)
        if self.limb_map:
            # Same samples as the transition slices of transit_3d, so the limb averages are equal
            self.n_sector, self.n_slice = sw.n_phi, 1
            self.n_band = max(sw.n_slice_dn, 1)
            half = 0.5 * jnp.deg2rad(sw.beta_deg)
            self.avg_theta_edges = jnp.linspace(-half, half, self.n_band + 1)
            self.theta_edges, self.theta_c = FULL_CHORD, None
        else:
            # Day, night and slices around the terminator
            self.n_sector, self.n_slice = sw.n_phi, 2 + sw.n_slice_dn
            self.theta_edges, self.theta_c = SW.zone_theta_edges(sw.n_slice_dn, sw.beta_deg)
            self.avg_theta_edges = self.theta_edges
            self.n_band = 1

    def split_params(self, all_params):
        # Reference atmospheres _day and _night
        if self.two_profile:
            # _east and _west are set per sector in columns()
            return stack_anchor_params({k: v for k, v in all_params.items() if not _is_limb_param(k)},
                                       ("day", "night"))
        return all_params, None

    def _limb_columns(self, all_params, n_col):
        """{base: (n_col,)} for every _east / _west pair."""
        # Parameters given for each limb
        bases = sorted({split_limb_tag(k)[0] for k in all_params if _is_limb_param(k)})
        if not bases:
            return {}
        phi_c = 0.5 * (self.phi_edges[:-1] + self.phi_edges[1:])
        east = jnp.repeat(phi_c < 0.0, n_col // self.n_sector)  # sector-major columns
        return {b: jnp.where(east, all_params[f"{b}_{EAST_TAG}"], all_params[f"{b}_{WEST_TAG}"]) for b in bases}

    def _band_mean(self, x):
        """Mean over the sub-bands: (n_sector * n_band, ...) -> (n_sector * n_slice, ...)."""
        if self.n_band == 1:
            return x
        return x.reshape((self.n_sector, self.n_band) + x.shape[1:]).mean(axis=1)

    def _zone_grid(self, x):
        return x.reshape((self.n_sector, self.n_slice) + x.shape[1:])

    def columns(self, all_params, joint, anchors, ctx):
        sw, diag, amount = self.sw, {}, None
        if self.two_profile:
            # Weight map per quantity, w = 1 is _day and w = 0 is _night
            T_grid, W_zone = SW.zone_maps(self.maps, sw, joint, self.grid, self.phi_edges, self.avg_theta_edges)
            # Average over the band
            W_zone = {k: self._band_mean(v) for k, v in W_zone.items()}
            T_zone = W_zone["__h__"]
            # Profiles of the two reference atmospheres
            anchor_prof = jax.vmap(ctx.profiles)(anchors)
            known = {"T", "cloud", "default"} | set(anchor_prof["vmr_lay"]) | set(anchors)
            unknown = sorted(set(self.maps) - known)
            if unknown:
                raise ValueError(f"physics.maps: unknown keys {unknown}; use T, cloud, default, a species "
                                 f"({sorted(k for k in anchor_prof['vmr_lay'] if not k.startswith('__'))}) "
                                 "or a per-column parameter base name.")
            col_prof, col_in = interp_columns(anchors, lambda k: 1.0 - W_zone.get(k, W_zone["default"]),
                                              anchor_prof, normalise=True)
            col_in = {**col_in, **self._limb_columns(all_params, T_zone.shape[0])}
            # physics.sh_fields replace the mixed value
            for tgt, pre in sw.sh_fields:
                v = self._band_mean(SW.zone_temperatures(SW.sh_field_function(pre, joint), self.phi_edges,
                                                         self.avg_theta_edges, sw.n_sub).reshape(-1))
                col_in = {**col_in, tgt: v}
                diag[f"sh_field_zone_{tgt}"] = self._zone_grid(v)
            cover = None
            if sw.cloud == "cold":
                # Cold trap: cover is the part of the zone with T < T_c
                tkey = "T_strat" if "T_strat" in anchors else "T_iso"
                T_d, T_n = anchors[tkey][0], anchors[tkey][1]
                h_fn, _ = SW.h_function(sw, joint, self.grid)
                w_fn = (h_fn if "T" not in self.maps
                        else SW.map_function(self.maps["T"], sw, joint, self.grid, h_fn))
                # Smooth step at T_c
                T_c = joint["T_c"]
                step = lambda la, lo: jax.nn.sigmoid((T_c - (T_n + w_fn(la, lo) * (T_d - T_n))) / sw.cloud_width)
                cover = jnp.clip(self._band_mean(SW.zone_temperatures(
                    step, self.phi_edges, self.avg_theta_edges, sw.n_sub).reshape(-1)), 0.0, 1.0)
                diag["cloud_cover_zone"] = self._zone_grid(cover)
                if self.limb_map:
                    col_in = {**col_in, "f_cloud": cover}  # mix of clear and cloudy area
            states, col_params, comps = jax.vmap(ctx.column)(col_prof, col_in)
            if "cloud" in W_zone:
                # Cloud opacity scaled by the map weight
                amount = W_zone["cloud"]
            if cover is not None and not self.limb_map:
                amount = cover if amount is None else amount * cover
            # Scale the cloud opacity
            if amount is not None:
                k = comps["cloud"]
                comps = {**comps, "cloud": k * amount.reshape((-1,) + (1,) * (k.ndim - 1))}
            diag["sw_map_zones"] = {k: self._zone_grid(v) for k, v in W_zone.items() if k != "__h__"}
        else:
            # Zone mean of the field as T_iso or T_strat
            T_fn, T_grid = SW.field_function(sw, all_params, self.grid)
            zone = lambda f: self._band_mean(
                SW.zone_temperatures(f, self.phi_edges, self.avg_theta_edges, sw.n_sub).reshape(-1))
            T_zone = zone(T_fn)
            cover = None
            if sw.cloud == "cold":
                # Cold trap: cover is the part of the zone with T < T_c
                T_c = all_params["T_c"]
                cover = jnp.clip(zone(lambda la, lo: jax.nn.sigmoid((T_c - T_fn(la, lo)) / sw.cloud_width)),
                                 0.0, 1.0)
                diag["cloud_cover_zone"] = self._zone_grid(cover)
            # Cover as f_cloud (transit_1_5d_map) or as a cloud opacity factor
            as_f_cloud = cover is not None and self.limb_map

            # physics.sh_fields, zone mean per column
            extra = {tgt: zone(SW.sh_field_function(pre, all_params)) for tgt, pre in sw.sh_fields}
            # Keep the fields for the output
            for tgt, v in extra.items():
                diag[f"sh_field_zone_{tgt}"] = self._zone_grid(v)

            def iso_column(T, f, ex):
                """Column with its own temperature."""
                p = {**all_params, sw.target: T, **ex}
                if as_f_cloud:
                    p["f_cloud"] = f
                return ctx.column(ctx.profiles(p), p)

            # Every column
            states, col_params, comps = jax.vmap(iso_column)(
                T_zone, cover if cover is not None else jnp.zeros_like(T_zone), extra)
            # Scale the cloud opacity
            if cover is not None and not as_f_cloud:
                k, amount = comps["cloud"], cover
                comps = {**comps, "cloud": k * amount.reshape((-1,) + (1,) * (k.ndim - 1))}
        # In two_profile mode sw_T_grid and sw_T_zone hold h
        diag.update(sw_T_grid=T_grid, sw_lat=self.grid[0], sw_lon=self.grid[1], sw_T_zone=self._zone_grid(T_zone),
                    sw_phi_edges=self.phi_edges)
        return Columns(states, col_params, comps, self.theta_edges, self.theta_c, self.phi_edges, None, diag,
                       limb_band=jnp.deg2rad(sw.beta_deg), cloud_amount=amount)
