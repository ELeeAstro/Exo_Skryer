"""Column schemes of the transmission forward model, which set the atmosphere of every column.

- ``trans_scheme_limb`` (transit_1d, transit_1_5d): one atmosphere per limb
- ``trans_scheme_field`` (transit_1_5d_map, transit_2d, transit_3d): columns from a horizontal field

A scheme gives the grid (``n_sector``, ``n_slice``), the split of the parameters and the ``Columns``.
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
    """Column builders of the jitted model.

    column(prof, params): state, params and opacities from T and VMR profiles.
    atmosphere(params): the same, with the profiles from the parameters.
    profiles(params): T and VMR profiles only.
    """
    column: Callable
    atmosphere: Optional[Callable]
    profiles: Optional[Callable]


@dataclass
class Columns:
    """Columns of one model evaluation, sector-major (nsector * nslice, ...).

    theta_edges: zenith-slice edges. w_night: night weight per slice, or None. phi_edges: northern sector edges.
    sector_frac: azimuthal fraction per sector (limb scheme). diag: diagnostics for the high-resolution output.
    limb_band: full width [rad] of the terminator band for limb averages, None for every slice.
    cloud_amount: cloud opacity weight per column.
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
    """Interface of a column scheme."""
    name: str = ""
    n_sector: int = 1
    n_slice: int = 1
    param_geometry: str = "1d"  # "1d": untagged parameters
    azimuth_output: bool = False  # evening and morning spectra from azimuthal weights

    def split_params(self, all_params: Dict):
        """(joint parameters, parameters per anchor stacked on a leading axis, or None)."""
        raise NotImplementedError

    def columns(self, all_params: Dict, joint: Dict, anchors, ctx: ColumnContext) -> Columns:
        raise NotImplementedError


def interp_columns(anchor: Dict, w, prof: Dict, normalise: bool = False):
    """Interpolate between the day (0) and night (1) anchors to columns with night weight ``w``.

    T and parameters are linear in w, VMRs log-linear. Integer parameters and the pressure grid are from the day.
    ``w`` is one (ncol,) array, or a function key -> (ncol,) for a different map per quantity. ``normalise`` rescales
    the VMRs to sum to 1.
    """
    # Weight of the second atmosphere, can differ between quantities
    w_of = w if callable(w) else (lambda key: w)
    n = w_of("T").shape[0]

    def lin(x, key):
        """Linear mix of two atmospheres."""
        x = jnp.asarray(x)
        if not jnp.issubdtype(x.dtype, jnp.floating):
            return jnp.broadcast_to(x[0], (n,) + x.shape[1:])
        ww = w_of(key).reshape((n,) + (1,) * (x.ndim - 1))
        return (1.0 - ww) * x[0] + ww * x[1]

    # Mix in log space
    def loglin(x, key):
        x = jnp.asarray(x)
        ww = w_of(key).reshape((n,) + (1,) * (x.ndim - 1))
        lx = jnp.log(jnp.maximum(x, positive_floor(_VMR_FLOOR, x.dtype)))
        return jnp.exp((1.0 - ww) * lx[0] + ww * lx[1])

    # Mix the profiles
    cols_prof = {
        "p_lev": jnp.broadcast_to(prof["p_lev"][0], (n,) + prof["p_lev"].shape[1:]),
        "p_lay": jnp.broadcast_to(prof["p_lay"][0], (n,) + prof["p_lay"].shape[1:]),
        "T_lev": lin(prof["T_lev"], "T"),
        "T_lay": lin(prof["T_lay"], "T"),
        "vmr_lay": {k: (lin(v, "T") if k.startswith("__") else loglin(v, k)) for k, v in prof["vmr_lay"].items()},
    }
    # Normalise the VMRs to 1
    if normalise:
        vmr = cols_prof["vmr_lay"]
        total = sum(v for k, v in vmr.items() if not k.startswith("__"))
        cols_prof["vmr_lay"] = {k: (v if k.startswith("__") else v / total) for k, v in vmr.items()}
    return cols_prof, {k: lin(v, k) for k, v in anchor.items()}


def select_column_scheme(cfg, geometry: str, spec) -> ColumnScheme:
    """Limb or field scheme, depending on ``physics.rt_scheme`` and ``physics.T_field``."""
    from . import shallow_water as SW
    sw = SW.sw_settings(cfg, geometry)  # raises for a T_field in transit_1d and transit_1_5d
    if sw is None:
        from .trans_scheme_limb import LimbScheme
        return LimbScheme(cfg, geometry)
    from .trans_scheme_field import FieldScheme
    return FieldScheme(cfg, geometry, sw)
