"""Interpolation, integration and other shared numerical functions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
import functools
from typing import Optional, Literal


__all__ = [
    'positive_floor', 'safe_sqrt', 'pchip_1d', 'pchip_node_slopes', 'hermite_weights', 'interp_table_axis',
    't_interp_scheme', 'cloud_interp_scheme', 'latin_hypercube', 'simpson', 'simpson_padded',
]

T_INTERP_SCHEMES = ("linear", "pchip")  # the index is stored in the state


def positive_floor(value: float, dtype) -> float:
    """``value``, or the smallest normal number of ``dtype`` if that is larger (1e-300 is 0 in float32)."""
    return max(float(value), float(jnp.finfo(dtype).tiny))


def opac_dtype(state):
    """Precision of the opacity sums, float32 if the RT runs in float32 (``physics.rt_precision``)."""
    return jnp.float32 if int(state.get("opac_float32", 0)) else jnp.float64


def cloud_interp_scheme(state) -> str:
    """Name of the interpolation scheme of the cloud optics grid."""
    return T_INTERP_SCHEMES[int(state.get("opac_cloud_interp", 1))]


def t_interp_scheme(state) -> str:
    """Name of the temperature interpolation scheme, ``state`` holds an integer as pytrees cannot have strings."""
    return T_INTERP_SCHEMES[int(state.get("opac_T_interp", 0))]


def sum_present(components, keys):
    """Sum of ``components[k]`` over the keys that are present, None if there are none."""
    present = [components[k] for k in keys if components.get(k) is not None]
    if not present:
        return None
    total = present[0]
    for arr in present[1:]:
        total = total + arr
    return total


def safe_sqrt(x: jnp.ndarray) -> jnp.ndarray:
    """Square root, with zero value and gradient for x <= 0. ``sqrt(maximum(x, 0))`` has a NaN gradient there."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def _pchip_slopes(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """PCHIP slopes at the nodes, ``x`` ascending with at least 2 nodes."""
    x = jnp.asarray(x)
    y = jnp.asarray(y)

    # Interval widths and slopes
    N = x.shape[0]
    h = jnp.diff(x)
    delta = jnp.diff(y) / h

    def slopes_N2():
        m = jnp.full_like(y, delta[0])
        return m

    def slopes_Nge3():
        # Neighbouring intervals of each inner node
        h0 = h[:-1]
        h1 = h[1:]
        d0 = delta[:-1]
        d1 = delta[1:]

        # Weighted harmonic mean of the slopes, zero at an extremum
        w1 = 2.0 * h1 + h0
        w2 = 2.0 * h0 + h1

        same_sign = (d0 * d1) > 0.0

        denom = (w1 / jnp.where(jnp.abs(d0) > 0.0, d0, 1.0)
              + w2 / jnp.where(jnp.abs(d1) > 0.0, d1, 1.0))
        m_inner = (w1 + w2) / denom
        m_inner = jnp.where(same_sign, m_inner, 0.0)

        # End slopes, three-point formula limited to stay monotone
        m0 = ((2.0*h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
        m0 = jnp.where(jnp.sign(m0) != jnp.sign(delta[0]), 0.0, m0)
        m0 = jnp.where(
            (jnp.sign(delta[0]) != jnp.sign(delta[1])) & (jnp.abs(m0) > jnp.abs(3.0 * delta[0])),
            3.0 * delta[0],
            m0,
        )

        mN = ((2.0*h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
        mN = jnp.where(jnp.sign(mN) != jnp.sign(delta[-1]), 0.0, mN)
        mN = jnp.where(
            (jnp.sign(delta[-1]) != jnp.sign(delta[-2])) & (jnp.abs(mN) > jnp.abs(3.0 * delta[-1])),
            3.0 * delta[-1],
            mN,
        )

        # Join the slopes
        m = jnp.empty_like(y)
        m = m.at[0].set(m0)
        m = m.at[1:-1].set(m_inner)
        m = m.at[-1].set(mN)
        return m

    return jnp.where(N == 2, slopes_N2(), slopes_Nge3())


def pchip_1d(x: jnp.ndarray,
             x_nodes: jnp.ndarray,
             y_nodes: jnp.ndarray) -> jnp.ndarray:
    """PCHIP interpolation in 1D, held constant outside the nodes. ``x_nodes`` ascending."""
    # Limit x to the nodes
    x = jnp.asarray(x)
    x_nodes = jnp.asarray(x_nodes)
    y_nodes = jnp.asarray(y_nodes)
    x_min = x_nodes[0]
    x_max = x_nodes[-1]
    x_eval = jnp.clip(x, x_min, x_max)

    m_nodes = _pchip_slopes(x_nodes, y_nodes)  # (N,)

    # Interval of each x
    idx = jnp.searchsorted(x_nodes, x_eval, side="right", method="compare_all") - 1
    nseg = x_nodes.shape[0] - 1
    idx = jnp.clip(idx, 0, nseg - 1)

    # Values and slopes at both nodes
    x0 = x_nodes[idx]
    x1 = x_nodes[idx + 1]
    y0 = y_nodes[idx]
    y1 = y_nodes[idx + 1]
    m0 = m_nodes[idx]
    m1 = m_nodes[idx + 1]

    # Cubic Hermite polynomials
    h = x1 - x0
    t = (x_eval - x0) / jnp.maximum(h, 1e-30)

    h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
    h10 = t**3 - 2.0 * t**2 + t
    h01 = -2.0 * t**3 + 3.0 * t**2
    h11 = t**3 - t**2

    y = h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
    return y


def _pchip_harmonic_slope(d_left, d_right, h_left, h_right):
    """Slope at a node between two intervals (Fritsch-Carlson, as in SciPy)."""
    w1 = 2.0 * h_right + h_left
    w2 = h_right + 2.0 * h_left
    same_sign = (d_left * d_right) > 0.0
    dl = jnp.where(same_sign, d_left, 1.0)
    dr = jnp.where(same_sign, d_right, 1.0)
    return jnp.where(same_sign, (w1 + w2) / (w1 / dl + w2 / dr), 0.0)


def _pchip_edge_slope(d_near, d_far, h_near, h_far):
    """One-sided slope at the end of the grid, as in SciPy."""
    m = ((2.0 * h_near + h_far) * d_near - h_near * d_far) / (h_near + h_far)
    m = jnp.where(jnp.sign(m) != jnp.sign(d_near), 0.0, m)
    overshoot = (jnp.sign(d_near) != jnp.sign(d_far)) & (jnp.abs(m) > jnp.abs(3.0 * d_near))
    return jnp.where(overshoot, 3.0 * d_near, m)


def pchip_node_slopes(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """PCHIP slopes along the last axis of ``y`` (..., N), as SciPy ``PchipInterpolator``. ``x`` (N,) ascending."""
    n = x.shape[0]
    h = jnp.diff(x)
    d = jnp.diff(y, axis=-1) / h
    if n == 2:
        return jnp.broadcast_to(d, y.shape)
    inner = _pchip_harmonic_slope(d[..., :-1], d[..., 1:], h[:-1], h[1:])
    m0 = _pchip_edge_slope(d[..., 0], d[..., 1], h[0], h[1])
    mn = _pchip_edge_slope(d[..., -1], d[..., -2], h[-1], h[-2])
    return jnp.concatenate([m0[..., None], inner, mn[..., None]], axis=-1)


def hermite_weights(x_nodes, x):
    """Cubic Hermite weights at ``x``, held constant outside the nodes (NumPy, for the opacity loaders).

    Returns ``idx``, the node to the left, and ``W`` (4, len(x)), with node values y and slopes m:
    y(x) = W[0] y[idx] + W[1] y[idx + 1] + W[2] m[idx] + W[3] m[idx + 1].
    """
    import numpy as _np
    x_nodes = _np.asarray(x_nodes, dtype=_np.float64)
    x = _np.clip(_np.asarray(x, dtype=_np.float64), x_nodes[0], x_nodes[-1])
    idx = _np.clip(_np.searchsorted(x_nodes, x, side="right") - 1, 0, x_nodes.size - 2)
    h = x_nodes[idx + 1] - x_nodes[idx]
    s = (x - x_nodes[idx]) / h
    W = _np.stack([2 * s**3 - 3 * s**2 + 1, -2 * s**3 + 3 * s**2, h * (s**3 - 2 * s**2 + s), h * (s**3 - s**2)])
    return idx.astype(_np.int32), W


def interp_table_axis(x, x_grid, gather, scheme: str = "linear"):
    """Interpolate a table along one axis, gathering only the nodes that are needed.

    Parameters
    ----------
    x : scalar or (n,)
        Evaluation points, e.g. log10 T of each layer, kept inside the grid.
    x_grid : (N,)
        Ascending nodes. The last value may repeat, as padding for shorter grids.
    gather : callable
        ``gather(idx)`` returns the table at node ``idx``, with any trailing axes.
    scheme : {"linear", "pchip"}
        ``pchip`` is monotone cubic Hermite with the slopes of SciPy ``PchipInterpolator``.
    """
    n = x_grid.shape[0]
    # Interval of x and position in it
    x_c = jnp.clip(x, x_grid[0], x_grid[-1])
    i = jnp.clip(jnp.searchsorted(x_grid, x_c, method="compare_all") - 1, 0, n - 2)
    x0 = x_grid[i]
    h0 = x_grid[i + 1] - x0
    # t is already in [0, 1]. A clip would halve the gradient on a node
    t = (x_c - x0) / h0

    # Values at both nodes
    y0 = gather(i)
    y1 = gather(i + 1)

    def _bcast(a):
        # A float32 table is interpolated in float32
        a = jnp.asarray(a).astype(y0.dtype)
        return jnp.reshape(a, jnp.shape(a) + (1,) * (y0.ndim - jnp.ndim(a)))

    if scheme == "linear":
        t = _bcast(t)
        return (1.0 - t) * y0 + t * y1
    if scheme != "pchip":
        raise ValueError(f"Unknown interpolation scheme '{scheme}'. Options: {', '.join(T_INTERP_SCHEMES)}")

    # Neighbouring nodes, one-sided at the ends of the grid
    i_m = jnp.maximum(i - 1, 0)
    i_p = jnp.minimum(i + 2, n - 1)
    h_m = x0 - x_grid[i_m]  # 0 without a node below
    h_p = x_grid[i_p] - x_grid[i + 1]  # 0 at the top or on padding
    has_m = _bcast(h_m > 0.0)
    has_p = _bcast(h_p > 0.0)
    h0, h_m, h_p, t = _bcast(h0), _bcast(h_m), _bcast(h_p), _bcast(t)
    h_m_s = jnp.where(has_m, h_m, 1.0)
    h_p_s = jnp.where(has_p, h_p, 1.0)

    # Slopes of the neighbouring intervals
    y_m = gather(i_m)
    y_p = gather(i_p)
    d0 = (y1 - y0) / h0
    d_m = jnp.where(has_m, (y0 - y_m) / h_m_s, 0.0)
    d_p = jnp.where(has_p, (y_p - y1) / h_p_s, 0.0)

    # Node slopes, limited to stay monotone
    m0 = jnp.where(
        has_m,
        _pchip_harmonic_slope(d_m, d0, h_m_s, h0),
        jnp.where(has_p, _pchip_edge_slope(d0, d_p, h0, h_p_s), d0),
    )
    m1 = jnp.where(
        has_p,
        _pchip_harmonic_slope(d0, d_p, h0, h_p_s),
        jnp.where(has_m, _pchip_edge_slope(d0, d_m, h0, h_m_s), d0),
    )

    # Cubic Hermite polynomial
    t2 = t * t
    t3 = t2 * t
    return ((2.0 * t3 - 3.0 * t2 + 1.0) * y0
            + (t3 - 2.0 * t2 + t) * h0 * m0
            + (-2.0 * t3 + 3.0 * t2) * y1
            + (t3 - t2) * h0 * m1)


def latin_hypercube(
    key: jax.Array,
    n_samples: int,
    n_dim: int,
    *,
    scramble: bool = True,
    dtype=jnp.float64,
) -> tuple[jnp.ndarray, jax.Array]:
    """Latin hypercube samples in [0, 1)^n_dim, returns (samples (n_samples, n_dim), new key)."""
    dtype = jnp.dtype(dtype)
    key, key_u, key_perm = jax.random.split(key, 3)

    # Centre of each stratum
    base = (
        jnp.arange(n_samples, dtype=dtype)[:, None]
        + jax.random.uniform(key_u, (n_samples, n_dim), dtype=dtype)
    ) / jnp.asarray(n_samples, dtype=dtype)

    if not scramble:
        return base, key

    # Shuffle each dimension
    perm_keys = jax.random.split(key_perm, n_dim)

    def _permute_one(col: jnp.ndarray, k: jax.Array) -> jnp.ndarray:
        perm = jax.random.permutation(k, n_samples)
        return col[perm]

    cols = jax.vmap(_permute_one, in_axes=(0, 0))(base.T, perm_keys)  # (n_dim, n_samples)
    return cols.T, key


EvenMode = Optional[Literal["simpson", "avg", "first", "last"]]


def _as_last_axis(a: jnp.ndarray, axis: int) -> jnp.ndarray:
    return jnp.moveaxis(a, axis, -1)


def _trapz_last(y: jnp.ndarray, x: Optional[jnp.ndarray], dx: float) -> jnp.ndarray:
    # y shape (..., N>=2)
    y0 = y[..., -2]
    y1 = y[..., -1]
    if x is None:
        h = jnp.asarray(dx, dtype=y.dtype)
    else:
        h = x[..., -1] - x[..., -2]
    return 0.5 * h * (y0 + y1)


def _trapz_first(y: jnp.ndarray, x: Optional[jnp.ndarray], dx: float) -> jnp.ndarray:
    # y shape (..., N>=2)
    y0 = y[..., 0]
    y1 = y[..., 1]
    if x is None:
        h = jnp.asarray(dx, dtype=y.dtype)
    else:
        h = x[..., 1] - x[..., 0]
    return 0.5 * h * (y0 + y1)


def _simpson_odd_uniform(y: jnp.ndarray, dx: float) -> jnp.ndarray:
    # y shape (..., N) with N odd >= 3
    n = y.shape[-1]
    y0 = y[..., 0]
    yN = y[..., -1]
    odd_sum = jnp.sum(y[..., 1:n-1:2], axis=-1)
    even_sum = jnp.sum(y[..., 2:n-1:2], axis=-1)
    return (jnp.asarray(dx, dtype=y.dtype) / 3.0) * (y0 + yN + 4.0 * odd_sum + 2.0 * even_sum)


def _simpson_odd_unequal(y: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    # y, x shape (..., N) with N odd >= 3
    # Composite Simpson for irregular spacing, over pairs of intervals h0, h1:
    #  (h0+h1)/6 * [ (2 - h1/h0) y0 + ((h0+h1)^2/(h0*h1)) y1 + (2 - h0/h1) y2 ]
    # Intervals of zero width, from padding, are left out
    h = jnp.diff(x, axis=-1)              # (..., N-1)
    h0 = h[..., 0::2]                     # (..., (N-1)/2)
    h1 = h[..., 1::2]                     # (..., (N-1)/2)

    y0 = y[..., 0:-2:2]
    y1 = y[..., 1:-1:2]
    y2 = y[..., 2::2]

    hsum = h0 + h1

    # Zero width from repeated x
    eps = 1e-15
    h0_is_zero = jnp.abs(h0) < eps
    h1_is_zero = jnp.abs(h1) < eps

    safe_h0 = jnp.where(h0_is_zero, 1.0, h0)
    safe_h1 = jnp.where(h1_is_zero, 1.0, h1)

    # Simpson weights for uneven spacing
    term0 = (2.0 - (h1 / safe_h0)) * y0
    term1 = ((hsum * hsum) / (safe_h0 * safe_h1)) * y1
    term2 = (2.0 - (h0 / safe_h1)) * y2

    # Repeated x give no area
    interval_valid = ~(h0_is_zero | h1_is_zero)
    contribution = (hsum / 6.0) * (term0 + term1 + term2)
    contribution = jnp.where(interval_valid, contribution, 0.0)

    return jnp.sum(contribution, axis=-1)


def _simpson_odd(y: jnp.ndarray, x: Optional[jnp.ndarray], dx: float) -> jnp.ndarray:
    if x is None:
        return _simpson_odd_uniform(y, dx)
    return _simpson_odd_unequal(y, x)


def _simpson_even_cartwright_last_interval(y: jnp.ndarray, x: Optional[jnp.ndarray], dx: float) -> jnp.ndarray:
    # Even N: correction for the last interval from the last three points (Cartwright). For uniform spacing
    #   dx * (5/12*y[-1] + 2/3*y[-2] - 1/12*y[-3])
    if x is None:
        h = jnp.asarray(dx, dtype=y.dtype)
        return h * ((5.0/12.0) * y[..., -1] + (2.0/3.0) * y[..., -2] - (1.0/12.0) * y[..., -3])

    h0 = x[..., -2] - x[..., -3]
    h1 = x[..., -1] - x[..., -2]

    # Zero width from repeated x
    eps = 1e-15
    h0_is_zero = jnp.abs(h0) < eps
    h1_is_zero = jnp.abs(h1) < eps

    safe_h0 = jnp.where(h0_is_zero, 1.0, h0)
    safe_h1 = jnp.where(h1_is_zero, 1.0, h1)

    # Cartwright weights of the last three points
    alpha = (2.0 * safe_h1 * safe_h1 + 3.0 * safe_h0 * safe_h1) / (6.0 * (safe_h0 + safe_h1))
    beta  = (safe_h1 * safe_h1 + 3.0 * safe_h0 * safe_h1)       / (6.0 * safe_h0)
    eta   = (safe_h1 * safe_h1 * safe_h1)                       / (6.0 * safe_h0 * (safe_h0 + safe_h1))

    result = alpha * y[..., -1] + beta * y[..., -2] - eta * y[..., -3]

    result = jnp.where(h1_is_zero, 0.0, result)

    return result


@functools.partial(jax.jit, static_argnames=("axis", "even"))
def simpson(
    y,
    *,
    x: Optional[jnp.ndarray] = None,
    dx: float = 1.0,
    axis: int = -1,
    even: EvenMode = None,
):
    """Composite Simpson integration along ``axis``, as ``scipy.integrate.simpson``.

    ``even`` is the treatment of an even number of samples: 'simpson' (default), 'avg', 'first' or 'last'.
    """
    y = jnp.asarray(y)
    y = _as_last_axis(y, axis)
    n = y.shape[-1]

    # x with the integration axis last
    if x is not None:
        x = jnp.asarray(x)
        if x.ndim == 1:
            x = jnp.broadcast_to(x, y.shape)
        else:
            x = _as_last_axis(x, axis)
            x = jnp.broadcast_to(x, y.shape)

    # Too few points for Simpson
    if n == 0:
        return jnp.zeros(y.shape[:-1], dtype=y.dtype)
    if n == 1:
        return jnp.zeros(y.shape[:-1], dtype=y.dtype)
    if n == 2:
        # Trapezoid
        return _trapz_last(y, x, dx)

    # Odd number of samples
    if (n % 2) == 1:
        return _simpson_odd(y, x, dx)

    # Even number of samples
    mode = "simpson" if even is None else even

    if mode == "first":
        # Simpson on the first N-1 points, trapezoid on the last interval
        base = _simpson_odd(y[..., :-1], None if x is None else x[..., :-1], dx)
        return base + _trapz_last(y, x, dx)

    if mode == "last":
        # Trapezoid on the first interval, Simpson on the last N-1 points
        base = _simpson_odd(y[..., 1:], None if x is None else x[..., 1:], dx)
        return _trapz_first(y, x, dx) + base

    if mode == "avg":
        # Mean of 'first' and 'last'
        first = (
            _simpson_odd(y[..., :-1], None if x is None else x[..., :-1], dx) +
            _trapz_last(y, x, dx)
        )
        last = (
            _trapz_first(y, x, dx) +
            _simpson_odd(y[..., 1:], None if x is None else x[..., 1:], dx)
        )
        return 0.5 * (first + last)

    # Simpson on the first N-1 points and the Cartwright correction
    base = _simpson_odd(y[..., :-1], None if x is None else x[..., :-1], dx)
    corr = _simpson_even_cartwright_last_interval(y, x, dx)
    return base + corr


def _move_last(a: jnp.ndarray, axis: int) -> jnp.ndarray:
    return jnp.moveaxis(a, axis, -1)


def _take_last_axis(a: jnp.ndarray, idx: jnp.ndarray) -> jnp.ndarray:
    return jnp.take(a, idx, axis=-1, mode="clip")


@functools.partial(jax.jit, static_argnames=("axis", "even"))
def simpson_padded(
    y: jnp.ndarray,
    x: jnp.ndarray,
    n_valid: jnp.ndarray,
    *,
    axis: int = -1,
    even: str = "first",
):
    """Composite Simpson integration of padded arrays with irregular spacing.

    Parameters
    ----------
    y, x : arrays of the same shape
        Values and points, padded along ``axis``. x must increase over the first ``n_valid`` points, otherwise NaN.
    n_valid : int or array
        Number of valid points, at least 2.
    even : {'first', 'last', 'avg'}
        Treatment of an even number of points, as in ``simpson``.
    """

    # Integration axis last
    y = jnp.asarray(y)
    x = jnp.asarray(x)
    y = _move_last(y, axis)
    x = _move_last(x, axis)

    # Number of valid points
    Nmax = y.shape[-1]
    n = jnp.clip(n_valid, 2, Nmax)

    # x must increase over the valid points
    h_all = jnp.diff(x, axis=-1)  # (..., Nmax-1)
    idx_h = jnp.arange(Nmax - 1)
    h_mask = idx_h < (n - 1)
    grid_ok = jnp.all(jnp.where(h_mask, h_all > 0.0, True), axis=-1)

    # Simpson on the first n-1 points for even n
    m = jnp.where((n % 2) == 1, n, n - 1)  # odd, >= 3 unless n == 2

    def core_simpson(_):
        # n == 2
        def trap_only(_):
            """Trapezoid for two points."""
            i1 = n - 1
            i0 = n - 2
            h = _take_last_axis(x, i1) - _take_last_axis(x, i0)
            return 0.5 * h * (_take_last_axis(y, i0) + _take_last_axis(y, i1))

        def simpson_body(_):
            """Simpson panels over pairs of intervals."""
            n_pairs_max = (Nmax - 1) // 2
            j = jnp.arange(n_pairs_max)

            i0 = 2 * j
            i1 = i0 + 1
            i2 = i0 + 2

            # Panels inside the valid points
            pair_mask = i2 < m

            y0 = y[..., 0:-2:2]
            y1 = y[..., 1:-1:2]
            y2 = y[..., 2::2]

            # Interval widths
            h = jnp.diff(x, axis=-1)          # (..., Nmax-1)
            h0 = h[..., 0:-1:2]               # (..., n_pairs_max)
            h1 = h[..., 1::2]                 # (..., n_pairs_max)

            pair_mask = pair_mask & (h0 > 0.0) & (h1 > 0.0)

            # Simpson weights for uneven spacing
            hsum = h0 + h1

            r10 = jnp.where(pair_mask, h1 / h0, 0.0)
            r01 = jnp.where(pair_mask, h0 / h1, 0.0)
            mid = jnp.where(pair_mask, (hsum * hsum) / (h0 * h1), 0.0)

            # Area of each panel, zero outside the valid points
            term0 = (2.0 - r10) * y0
            term1 = mid * y1
            term2 = (2.0 - r01) * y2

            panel = (hsum / 6.0) * (term0 + term1 + term2)
            panel = jnp.where(pair_mask, panel, 0.0)

            simpson_part = jnp.sum(panel, axis=-1)

            # Even n
            def add_last_trap(_):
                """Trapezoid for the last interval."""
                i1 = n - 1
                i0 = n - 2
                hlast = _take_last_axis(x, i1) - _take_last_axis(x, i0)
                trap = 0.5 * hlast * (_take_last_axis(y, i0) + _take_last_axis(y, i1))
                return simpson_part + trap

            def add_first_trap(_):
                """Trapezoid for the first interval."""
                i0 = jnp.array(0, dtype=jnp.int32)
                i1 = jnp.array(1, dtype=jnp.int32)
                hfirst = _take_last_axis(x, i1) - _take_last_axis(x, i0)
                trap = 0.5 * hfirst * (_take_last_axis(y, i0) + _take_last_axis(y, i1))
                return trap + simpson_part

            def even_adjust(_):
                """Choose the extra interval for an even number of points."""
                if even == "last":
                    return add_first_trap(None)
                if even == "avg":
                    return 0.5 * (add_last_trap(None) + add_first_trap(None))
                return add_last_trap(None)

            return lax.cond((n % 2) == 0, even_adjust, lambda _: simpson_part, operand=None)

        return lax.cond(m <= 2, trap_only, simpson_body, operand=None)

    def bad_grid(_):
        """NaN if x does not increase."""
        return jnp.nan * jnp.ones(y.shape[:-1], dtype=y.dtype)

    return lax.cond(grid_ok, core_simpson, bad_grid, operand=None)
