"""
trans_scheme_limb.py
====================

Limb column scheme (transit_1d, transit_1_5d): each column is a full 1D atmosphere.

- ``transit_1d``: one column for the whole terminator (untagged parameters).
- ``transit_1_5d``: two half-annulus columns, ``_east`` (evening) and ``_west`` (morning);
  shared parameters ``_joint`` (``limb_asymmetry``).
"""

from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp
from jax import tree_util

from .limb_asymmetry import ANCHOR_TAGS, stack_anchor_params
from .RT_trans_geometry import FULL_CHORD
from .trans_schemes import Columns, ColumnScheme

__all__ = ["LimbScheme", "LAYOUTS", "limb_params"]

# Sector names and azimuthal fractions of the annulus
LAYOUTS = {
    "1d": (("all",), (1.0,)),
    "1_5d": (("east", "west"), (0.5, 0.5)),
}


def limb_params(geometry: str, params: Dict[str, jnp.ndarray]):
    """(joint params, parameters of every limb column stacked on a leading axis)."""
    if geometry == "1d":
        return params, tree_util.tree_map(lambda x: jnp.asarray(x)[None], params)
    return stack_anchor_params(params, ANCHOR_TAGS[f"transit_{geometry}"])


class LimbScheme(ColumnScheme):
    """One full-chord column per limb (one for transit_1d)."""
    name = "limb"
    azimuth_output = False

    def __init__(self, cfg, geometry: str):
        if geometry not in LAYOUTS:
            raise ValueError(f"The limb scheme is for transit_1d / transit_1_5d, got geometry {geometry!r}.")
        self.geometry = geometry
        names, self.fracs = LAYOUTS[geometry]
        self.n_sector, self.n_slice = len(names), 1
        self.param_geometry = geometry

    def split_params(self, all_params):
        return limb_params(self.geometry, all_params)

    def columns(self, all_params, joint, anchors, ctx):
        phi_edges = jnp.linspace(-0.5 * jnp.pi, 0.5 * jnp.pi, self.n_sector + 1)
        states, col_params, comps = jax.vmap(ctx.atmosphere)(anchors)
        return Columns(states, col_params, comps, FULL_CHORD, None, phi_edges, jnp.asarray(self.fracs))
