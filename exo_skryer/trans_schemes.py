"""
trans_schemes.py
================

Column schemes of the transmission forward model: build the columns of the zone grid
(azimuth sectors x zenith slices). ``build_model_trans`` selects one, then does the shared RT.

- limb (``trans_scheme_limb``; transit_1d / 1_5d): one full 1D atmosphere per limb (``_east`` /
  ``_west`` in 1.5D).
- field (``trans_scheme_field``; transit_1_5d_map / 2d / 3d): a horizontal field (``physics.T_field``,
  default kelp; ``shallow_water``) giving isothermal zone columns, or (``two_profile``) two
  reference atmospheres mixed by weight maps h.

A scheme gives its layout (``n_sector``, ``n_slice``), the joint / per-anchor parameter split and,
inside the jitted model, a ``Columns`` record. The field scheme (``azimuth_output``) forms evening /
morning spectra from azimuthal weights; the limb scheme from its east / west columns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import jax.numpy as jnp

from .aux_functions import positive_floor

__all__ = ["Columns", "ColumnContext", "ColumnScheme", "interp_columns", "select_column_scheme"]

_VMR_FLOOR = 1e-300


@dataclass
class ColumnContext:
    """Column builders inside the jitted model (closures over wl and the opacity cache).

    column(prof, params): state, params and opacities from given T / VMR profiles.
    atmosphere(params): the same, profiles from the column's own parameters.
    profiles(params): T / VMR profiles only.
    """
    column: Callable
    atmosphere: Optional[Callable]
    profiles: Optional[Callable]


@dataclass
class Columns:
    """Columns of one model evaluation, sector-major (nsector * nslice, ...).

    theta_edges: zenith-slice edges; w_night: night weight per slice (None without day-night);
    phi_edges: northern sector edges; sector_frac: azimuthal fraction per sector (anchor scheme,
    else None); diag: diagnostics for the high-res output; limb_band: full width [rad] of the
    terminator band used for limb averages (None: every slice); cloud_amount: per-column
    cloud opacity weight (field maps.cloud).
    """
    states: Dict
    col_params: Dict
    comps: Dict
    theta_edges: jnp.ndarray
    w_night: Optional[jnp.ndarray]
    phi_edges: jnp.ndarray
    sector_frac: Optional[jnp.ndarray] = None
    diag: Dict = field(default_factory=dict)
    limb_band: Optional[jnp.ndarray] = None
    cloud_amount: Optional[jnp.ndarray] = None


class ColumnScheme:
    """Interface of a column scheme (see the module docstring)."""
    name: str = ""
    n_sector: int = 1
    n_slice: int = 1
    param_geometry: str = "1d"        # parameter naming for extract_fixed_params ("1d": untagged)
    azimuth_output: bool = False      # evening / morning spectra from azimuthal weights

    def split_params(self, all_params: Dict):
        """(joint parameters, per-anchor parameters stacked on a leading axis, or None)."""
        raise NotImplementedError

    def columns(self, all_params: Dict, joint: Dict, anchors, ctx: ColumnContext) -> Columns:
        raise NotImplementedError


def interp_columns(anchor: Dict, w, prof: Dict, normalise: bool = False):
    """Day (anchor 0) / night (anchor 1) interpolation to columns with night weights ``w``.

    T and scalar parameters linear in w, VMRs log-linear; integer parameters and pressure grid
    from the dayside. ``w``: one (ncol,) array, or ``key -> (ncol,)`` per quantity (``T``,
    species or parameter name). ``normalise``: rescale VMRs to sum to 1 per layer (needed when
    species have different maps).
    """
    w_of = w if callable(w) else (lambda key: w)
    n = w_of("T").shape[0]

    def lin(x, key):
        x = jnp.asarray(x)
        if not jnp.issubdtype(x.dtype, jnp.floating):
            return jnp.broadcast_to(x[0], (n,) + x.shape[1:])
        ww = w_of(key).reshape((n,) + (1,) * (x.ndim - 1))
        return (1.0 - ww) * x[0] + ww * x[1]

    def loglin(x, key):
        x = jnp.asarray(x)
        ww = w_of(key).reshape((n,) + (1,) * (x.ndim - 1))
        lx = jnp.log(jnp.maximum(x, positive_floor(_VMR_FLOOR, x.dtype)))
        return jnp.exp((1.0 - ww) * lx[0] + ww * lx[1])

    cols_prof = {
        "p_lev": jnp.broadcast_to(prof["p_lev"][0], (n,) + prof["p_lev"].shape[1:]),
        "p_lay": jnp.broadcast_to(prof["p_lay"][0], (n,) + prof["p_lay"].shape[1:]),
        "T_lev": lin(prof["T_lev"], "T"),
        "T_lay": lin(prof["T_lay"], "T"),
        "vmr_lay": {k: (lin(v, "T") if k.startswith("__") else loglin(v, k)) for k, v in prof["vmr_lay"].items()},
    }
    if normalise:
        vmr = cols_prof["vmr_lay"]
        total = sum(v for k, v in vmr.items() if not k.startswith("__"))
        cols_prof["vmr_lay"] = {k: (v if k.startswith("__") else v / total) for k, v in vmr.items()}
    return cols_prof, {k: lin(v, k) for k, v in anchor.items()}


def select_column_scheme(cfg, geometry: str, spec) -> ColumnScheme:
    """The column scheme of the config: limb (transit_1d / 1_5d) or field (multi-D, T_field default kelp)."""
    from . import shallow_water as SW
    sw = SW.sw_settings(cfg, geometry)         # raises for a T_field in 1d / 1_5d
    if sw is None:
        from .trans_scheme_limb import LimbScheme
        return LimbScheme(cfg, geometry)
    from .trans_scheme_field import FieldScheme
    return FieldScheme(cfg, geometry, sw)
