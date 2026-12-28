"""Ray geometry for transmission spectra in 1D, 1.5D, 2D and 3D, as in TRIDENT (MacDonald & Lewis 2022).

A sector of the terminator holds one or more zenith slices (columns). A slice covers angles [theta_lo, theta_hi]
from the terminator plane along the line of sight, negative on the dayside and positive on the nightside, and has
its own layer radii. A ray with impact parameter b is at radius r = b / cos(theta), so slice k only sees radii
[b / cos(theta_near), b / cos(theta_far)] of each half it covers.

``path_tensor`` gives P[i, k, l], the chord length of ray i in layer l of slice k over the layer thickness::

    tau_i = sum_kl P[i, k, l] * dtau_vert[k, l]       with dtau_vert = kappa * rho * dz

One slice over the whole chord is the 1D path matrix (MacDonald & Lewis 2022, Eq. 19).
"""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
from jax import lax

from .aux_functions import safe_sqrt

__all__ = [
    "FULL_CHORD",
    "layer_radii",
    "impact_parameters_1d",
    "path_tensor",
    "path_matrix_1d",
    "uniform_theta_edges",
    "uniform_sector_fractions",
    "shared_ray_grid",
    "azimuth_weights",
    "insert_zone_edge",
    "sector_geometry",
    "zoned_paths",
]

# One slice over the whole chord, the 1D case
FULL_CHORD = jnp.array([-0.5 * jnp.pi, 0.5 * jnp.pi])


def layer_radii(state: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Lower and upper layer radii (nlay,) of a column."""
    R0, z_lev = state["R0"], state["z_lev"]
    return R0 + z_lev[:-1], R0 + z_lev[1:]


def impact_parameters_1d(state: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Impact parameters b (one ray per layer midpoint), annulus weights 2 b db and the opaque base radius."""
    r_low, r_up = layer_radii(state)
    b = state["R0"] + state["z_lay"]
    return b, 2.0 * b * (r_up - r_low), r_low[0]


def _half_chord(b, r_low, r_up, r_near, r_far):
    """Chord length of rays b (nray, 1) through layers [r_low, r_up] (1, nlay), within the radii [r_near, r_far]
    (nray, 1) of one half of the line of sight."""
    lo = jnp.maximum(r_low, r_near)
    hi = jnp.minimum(r_up, r_far)
    # (r - b)(r + b) is exactly zero at the tangent point, r^2 - b^2 is not
    length = safe_sqrt((hi - b) * (hi + b)) - safe_sqrt((lo - b) * (lo + b))
    return jnp.where(hi > lo, length, 0.0)


def _window_radius(b, theta):
    """Radius b / cos(theta) reached by a ray at angle |theta| (inf at |theta| = pi/2)."""
    c = jnp.cos(theta)
    open_end = c <= 1e-12
    return jnp.where(open_end, jnp.inf, b / jnp.where(open_end, 1.0, c))


def path_tensor(
    b: jnp.ndarray,           # (nray,)
    r_low: jnp.ndarray,       # (nslice, nlay)
    r_up: jnp.ndarray,        # (nslice, nlay)
    theta_edges: jnp.ndarray, # (nslice + 1,), increasing, within [-pi/2, pi/2]
) -> jnp.ndarray:
    """P[i, k, l]: chord length of ray i in layer l of slice k, divided by that layer's dr.

    A slice across the terminator plane (theta = 0) gets both halves of its chord.
    """
    b2 = b[:, None, None]                      # (nray, 1, 1)
    rl, ru = r_low[None], r_up[None]           # (1, nslice, nlay)
    t_lo, t_hi = theta_edges[:-1], theta_edges[1:]

    def window(a, c):
        # radii [b / cos(a), b / cos(c)] for 0 <= a <= c
        return _window_radius(b2, a[None, :, None]), _window_radius(b2, c[None, :, None])

    # Nightside part: angles [max(t_lo, 0), t_hi] if t_hi > 0
    n_a = jnp.maximum(t_lo, 0.0)
    n_near, n_far = window(n_a, jnp.maximum(t_hi, 0.0))
    night = jnp.where((t_hi > 0.0)[None, :, None], _half_chord(b2, rl, ru, n_near, n_far), 0.0)

    # Dayside part: angles [max(-t_hi, 0), -t_lo] if t_lo < 0
    d_a = jnp.maximum(-t_hi, 0.0)
    d_near, d_far = window(d_a, jnp.maximum(-t_lo, 0.0))
    day = jnp.where((t_lo < 0.0)[None, :, None], _half_chord(b2, rl, ru, d_near, d_far), 0.0)

    return (night + day) / (ru - rl)


def path_matrix_1d(state: Dict[str, jnp.ndarray], b: jnp.ndarray) -> jnp.ndarray:
    """1D path matrix (nray, nlay): one column covering the whole chord."""
    r_low, r_up = layer_radii(state)
    return path_tensor(b, r_low[None], r_up[None], FULL_CHORD)[:, 0, :]


# Multi-column geometry (sectors x zenith slices)

def uniform_theta_edges(n_slice: int) -> jnp.ndarray:
    """Zenith-slice edges, equal widths from -pi/2 (dayside) to pi/2 (nightside)."""
    return jnp.linspace(-0.5 * jnp.pi, 0.5 * jnp.pi, n_slice + 1)


def uniform_sector_fractions(n_sector: int) -> jnp.ndarray:
    """Azimuthal fraction of the annulus covered by each sector (equal sectors)."""
    return jnp.full((n_sector,), 1.0 / n_sector)


def shared_ray_grid(r_low: jnp.ndarray, r_up: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Impact parameters b, full-annulus weights 2 b db and the opaque base radius, shared by all columns.

    ``r_low`` and ``r_up`` are the layer radii of every column (..., nlay). The rays span the lowest column bottom to
    the highest column top, with the layer spacing of the tallest column (as in TRIDENT). One column gives the 1D grid.
    """
    lo = r_low.reshape(-1, r_low.shape[-1])
    up = r_up.reshape(-1, r_up.shape[-1])
    bottom, top = jnp.min(lo[:, 0]), jnp.max(up[:, -1])
    ref_idx = jnp.argmax(up[:, -1] - lo[:, 0])
    ref = jnp.concatenate([lo[ref_idx], up[ref_idx, -1:]])  # (nlev,)
    edges = bottom + (ref - ref[0]) * ((top - bottom) / (ref[-1] - ref[0]))
    b = 0.5 * (edges[:-1] + edges[1:])
    return b, 2.0 * b * jnp.diff(edges), bottom


def sector_geometry(
    b: jnp.ndarray,           # (nray,)
    r_low: jnp.ndarray,       # (nslice, nlay) columns of one sector
    r_up: jnp.ndarray,        # (nslice, nlay)
    theta_edges: jnp.ndarray, # (nslice + 1,)
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Path tensor P (nray, nslice, nlay) and opaque-ray flags (nray,) for one sector.

    A ray is opaque if its lowest radius in any slice is below the bottom of that column.
    """
    P = path_tensor(b, r_low, r_up, theta_edges)
    t_lo, t_hi = theta_edges[:-1], theta_edges[1:]
    theta_near = jnp.where((t_lo <= 0.0) & (t_hi >= 0.0), 0.0, jnp.minimum(jnp.abs(t_lo), jnp.abs(t_hi)))
    r_near = _window_radius(b[:, None], theta_near[None, :])                # (nray, nslice)
    opaque = jnp.any(r_near < r_low[None, :, 0] * (1.0 - 1e-12), axis=1)
    return P, opaque


def zoned_paths(
    b: jnp.ndarray,             # (nray,)
    r_low: jnp.ndarray,         # (nslice, nlay) columns of one sector
    r_up: jnp.ndarray,          # (nslice, nlay)
    theta_edges: jnp.ndarray,   # (nslice' + 1,) zone edges
    zone=None,                  # (nslice',) column of each zone (None: zones are the slices)
    cloudy=None,                # (nslice',) bool, zones that hold the cloud (None: all)
):
    """Path tensors of one sector folded onto its columns: (P, P_cloud, opaque).

    Zones may split the slice of a column (``insert_zone_edge``). P sums the zones of each column and P_cloud only
    the cloudy ones, both (nray, nslice, nlay), so the optical depths stay per column.
    """
    # Slices are the columns, without extra zone edges
    if zone is None:
        P, opaque = sector_geometry(b, r_low, r_up, theta_edges)
        if cloudy is None:
            return P, P, opaque
        return P, P * cloudy[None, :, None].astype(P.dtype), opaque
    # Slices with extra edges, added up for each column
    P_ext, opaque = sector_geometry(b, r_low[zone], r_up[zone], theta_edges)
    onehot = (zone[:, None] == jnp.arange(r_low.shape[0])[None, :]).astype(P_ext.dtype)   # (nslice', nslice)
    fold = lambda Q: jnp.einsum("ikl,km->iml", Q, onehot)
    P_cld = P_ext if cloudy is None else P_ext * cloudy[None, :, None].astype(P_ext.dtype)
    return fold(P_ext), fold(P_cld), opaque


def azimuth_weights(
    phi_edges: jnp.ndarray,   # (nsector + 1,) northern-hemisphere sector edges, -pi/2 .. pi/2
    phi_0: jnp.ndarray = 0.0,  # cloud start [rad], clockwise from the north pole
    f_cloud: jnp.ndarray = 0.0,  # azimuthal cloud fraction of the full terminator
    cloud: bool = False,
) -> jnp.ndarray:
    """Share of the full terminator annulus in each (sector, clear/cloudy, evening/morning).

    phi is the angle clockwise from the north pole: phi < 0 is the evening limb and phi > 0 the morning limb. The
    northern sectors are mirrored to the south. With ``cloud``, a cloud wedge starts at ``phi_0`` and spans
    2 pi f_cloud clockwise (MacDonald & Lewis 2022, Eq. 47).

    Returns W (nsector, 2, 2), axis 1 (clear, cloudy), axis 2 (evening, morning). W sums to 1, each limb to 1/2.
    """
    two_pi, half = 2.0 * jnp.pi, 0.5 * jnp.pi
    # Full-circle angle Psi = pi/2 + phi in [0, 2 pi): 0 evening equator, pi/2 north pole
    north = half + phi_edges
    fixed = jnp.concatenate([north, two_pi - north, jnp.array([0.0, half, jnp.pi, 1.5 * jnp.pi, two_pi])])
    # Start and end of the cloud wedge
    psi0 = jnp.mod(half + phi_0, two_pi)
    span = two_pi * jnp.clip(f_cloud, 0.0, 1.0)
    psi_end = jnp.mod(psi0 + span, two_pi)
    # Split the circle at all edges
    edges = jnp.sort(jnp.concatenate([fixed, jnp.stack([psi0, psi_end])]) if cloud else fixed)
    width = jnp.diff(edges)
    centre = 0.5 * (edges[:-1] + edges[1:])
    # Sector of each segment, the south mirrored to the north
    phi = jnp.where(centre <= jnp.pi, centre, two_pi - centre) - half  # mirrored to the north
    nsec = phi_edges.shape[0] - 1
    j = jnp.clip(jnp.searchsorted(phi_edges, phi, side="right") - 1, 0, nsec - 1)
    # Segments inside the cloud wedge
    if cloud:
        wraps = psi0 + span >= two_pi
        cloudy = jnp.where(wraps, (centre <= psi_end) | (centre >= psi0), (centre >= psi0) & (centre <= psi_end))
    else:
        cloudy = jnp.zeros(centre.shape, dtype=bool)
    # Add up the widths by sector, cloud and limb
    morning = phi > 0.0
    W = jnp.zeros((nsec, 2, 2), dtype=width.dtype)
    return W.at[j, cloudy.astype(jnp.int32), morning.astype(jnp.int32)].add(width / two_pi)


def insert_zone_edge(theta_edges: jnp.ndarray, theta_0: jnp.ndarray):
    """Slice edges with ``theta_0`` inserted: (edges (nslice + 2,), column of each new slice (nslice + 1,),
    slice is at theta >= theta_0 (nslice + 1,)). The two parts of a split slice share a column."""
    edges = jnp.sort(jnp.concatenate([theta_edges, jnp.reshape(theta_0, (1,))]))
    centre = 0.5 * (edges[:-1] + edges[1:])
    k = jnp.clip(jnp.searchsorted(theta_edges, centre, side="right") - 1, 0, theta_edges.shape[0] - 2)
    return edges, k, centre >= theta_0


SECTOR_LOOPS = ("vmap", "map")


def loop_sectors(fn, n: int, loop: str = "vmap"):
    """Evaluate ``fn(j)`` for j = 0 .. n-1 and stack: all at once (vmap) or one after another (map, less memory)."""
    idx = jnp.arange(n)
    if loop == "map":
        return lax.map(fn, idx)
    if loop == "vmap":
        return jax.vmap(fn)(idx)
    raise ValueError(f"physics.sector_loop must be one of {SECTOR_LOOPS}, got {loop!r}.")
