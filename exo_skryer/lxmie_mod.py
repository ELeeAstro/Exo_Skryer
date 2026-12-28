"""LX-MIE Mie theory code in JAX (Kitzmann & Heng 2018)."""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp

_DEFAULT_CF_EPS = 1e-10
_RESCALE_THRESH = 1e150

__all__ = [
    "lxmie_jax",
    "lxmie_jax_vmap",
]


def _nb_from_x(x: jnp.ndarray) -> jnp.ndarray:
    x = jnp.maximum(x, 0.0)
    return (jnp.floor(x + 4.3 * jnp.cbrt(x)).astype(jnp.int32) + 2)


def _an(i: jnp.ndarray, nu: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    sign = jnp.where((i % 2) == 0, -1.0, 1.0)
    return (sign * 2.0 * (nu + (i.astype(jnp.float64) - 1.0))) / z


def _an_real(i: jnp.ndarray, nu: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    sign = jnp.where((i % 2) == 0, -1.0, 1.0)
    return (sign * 2.0 * (nu + (i.astype(jnp.float64) - 1.0))) / z


def _rescale_pair(num, den):
    s = jnp.maximum(jnp.abs(num), jnp.abs(den))
    do = s > _RESCALE_THRESH
    factor = jnp.where(do, s, 1.0)
    return num / factor, den / factor


def _starting_AN_cf(N: int, mx: jnp.ndarray, cf_max_terms: int, cf_eps: float) -> jnp.ndarray:
    nu = jnp.array(float(N) + 0.5, dtype=jnp.float64)

    f_num = jnp.array(1.0 + 1.0j, dtype=jnp.complex128)
    f_den = jnp.array(1.0 + 1.0j, dtype=jnp.complex128)

    # i = 1
    a_num = _an(jnp.int32(1), nu, mx)
    a_den = jnp.array(1.0 + 0.0j, dtype=jnp.complex128)
    f_num = f_num * a_num
    f_den = f_den * a_den
    f_num, f_den = _rescale_pair(f_num, f_den)

    # i = 2
    a2 = _an(jnp.int32(2), nu, mx)
    a_num = a2 + 1.0 / a_num
    a_den = a2
    f_num = f_num * a_num
    f_den = f_den * a_den
    f_num, f_den = _rescale_pair(f_num, f_den)

    def cond(state):
        i, a_num, a_den, f_num, f_den, con = state
        return jnp.logical_and(i <= cf_max_terms, con >= cf_eps)

    def body(state):
        """Next term of the continued fraction."""
        i, a_num, a_den, f_num, f_den, con = state
        ai = _an(i, nu, mx)
        a_num_new = ai + 1.0 / a_num
        a_den_new = ai + 1.0 / a_den

        f_num_new = f_num * a_num_new
        f_den_new = f_den * a_den_new
        f_num_new, f_den_new = _rescale_pair(f_num_new, f_den_new)

        con_new = jnp.abs((jnp.abs(a_num_new) - jnp.abs(a_den_new)) / jnp.abs(a_num_new))
        return (i + 1, a_num_new, a_den_new, f_num_new, f_den_new, con_new)

    # Until converged
    con0 = jnp.array(jnp.inf, dtype=jnp.float64)
    state0 = (jnp.int32(3), a_num, a_den, f_num, f_den, con0)
    _, _, _, f_num, f_den, _ = jax.lax.while_loop(cond, body, state0)

    return (f_num / f_den) - (jnp.array(float(N), dtype=jnp.float64) / mx)


def _starting_AN_cf_real(N: int, x: jnp.ndarray, cf_max_terms: int, cf_eps: float) -> jnp.ndarray:
    nu = jnp.array(float(N) + 0.5, dtype=jnp.float64)

    f_num = jnp.array(1.0, dtype=jnp.float64)
    f_den = jnp.array(1.0, dtype=jnp.float64)

    # i = 1
    a_num = _an_real(jnp.int32(1), nu, x)
    a_den = jnp.array(1.0, dtype=jnp.float64)
    f_num = f_num * a_num
    f_den = f_den * a_den
    f_num, f_den = _rescale_pair(f_num, f_den)

    # i = 2
    a2 = _an_real(jnp.int32(2), nu, x)
    a_num = a2 + 1.0 / a_num
    a_den = a2
    f_num = f_num * a_num
    f_den = f_den * a_den
    f_num, f_den = _rescale_pair(f_num, f_den)

    def cond(state):
        i, a_num, a_den, f_num, f_den, con = state
        return jnp.logical_and(i <= cf_max_terms, con >= cf_eps)

    def body(state):
        """Next term of the continued fraction."""
        i, a_num, a_den, f_num, f_den, con = state
        ai = _an_real(i, nu, x)
        a_num_new = ai + 1.0 / a_num
        a_den_new = ai + 1.0 / a_den

        f_num_new = f_num * a_num_new
        f_den_new = f_den * a_den_new
        f_num_new, f_den_new = _rescale_pair(f_num_new, f_den_new)

        con_new = jnp.abs((a_num_new - a_den_new) / a_num_new)
        return (i + 1, a_num_new, a_den_new, f_num_new, f_den_new, con_new)

    # Until converged
    con0 = jnp.array(jnp.inf, dtype=jnp.float64)
    state0 = (jnp.int32(3), a_num, a_den, f_num, f_den, con0)
    _, _, _, f_num, f_den, _ = jax.lax.while_loop(cond, body, state0)

    return (f_num / f_den) - (jnp.array(float(N), dtype=jnp.float64) / x)


def _compute_A_arrays(N: int, mx: jnp.ndarray, x: jnp.ndarray,
                      A_N_c: jnp.ndarray, A_N_r: jnp.ndarray):
    """Logarithmic derivatives A_n(mx) and A_n(x), by downward recurrence."""
    # Backward recurrence from n = N to 2, gives A_{n-1}
    ns = jnp.arange(N, 1, -1, dtype=jnp.int32)

    def step(carry, n):
        """One step down in n."""
        A_c, A_r = carry
        dn = n.astype(jnp.float64)
        A_c_new = dn/mx - 1.0/(dn/mx + A_c)
        A_r_new = dn/x  - 1.0/(dn/x  + A_r)
        return (A_c_new, A_r_new), (A_c_new, A_r_new)

    (_, _), outs = jax.lax.scan(step, (A_N_c, A_N_r), ns)
    A_c_rev, A_r_rev = outs  # A_{N-1} to A_1
    A_c = jnp.concatenate([A_c_rev[::-1], jnp.array([A_N_c], dtype=jnp.complex128)], axis=0)
    A_r = jnp.concatenate([A_r_rev[::-1], jnp.array([A_N_r], dtype=jnp.float64)], axis=0)
    return A_c, A_r


def _compute_mie_coeffs(N: int, m: jnp.ndarray, x: jnp.ndarray,
                        A_c: jnp.ndarray, A_r: jnp.ndarray):
    """Mie coefficients a_n and b_n."""
    x = jnp.maximum(x, 1e-300)
    sinx = jnp.sin(x)
    cosx = jnp.cos(x)

    # Starting ratios
    C = 1.0 + 1.0j * ((cosx + x*sinx) / (sinx - x*cosx))
    C = 1.0 / C
    D = -1.0j
    D = (-1.0/x) + 1.0/((1.0/x) - D)

    # n = 1
    A1 = A_c[0]
    A1r = A_r[0]
    a1 = C * ((A1/m) - A1r) / ((A1/m) - D)
    b1 = C * ((A1*m) - A1r) / ((A1*m) - D)

    ns = jnp.arange(2, N+1, dtype=jnp.int32)

    def step(carry, n):
        """Next coefficient."""
        C, D = carry
        dn = n.astype(jnp.float64)
        An = A_c[n-1]
        Anr = A_r[n-1]

        D = (-dn/x) + 1.0/((dn/x) - D)
        C = C * ((D + dn/x) / (Anr + dn/x))

        a = C * ((An/m) - Anr) / ((An/m) - D)
        b = C * ((An*m) - Anr) / ((An*m) - D)
        return (C, D), (a, b)

    (_, _), outs = jax.lax.scan(step, (C, D), ns)
    a_rest, b_rest = outs
    # Add n = 1
    a = jnp.concatenate([jnp.array([a1], dtype=jnp.complex128), a_rest], axis=0)
    b = jnp.concatenate([jnp.array([b1], dtype=jnp.complex128), b_rest], axis=0)
    return a, b


@partial(jax.jit, static_argnames=("nmax", "cf_max_terms"))
def lxmie_jax(ri, x, *, nmax: int = 2000, cf_max_terms: int = 2000, cf_eps: float = _DEFAULT_CF_EPS):
    """Mie efficiencies of a homogeneous sphere.

    nmax is fixed for JIT, nmax = 2000 is accurate up to around x = 1000.

    Parameters
    ----------
    ri : `~jax.numpy.ndarray`
        Complex refractive index m = n - ik, k >= 0.
    x : `~jax.numpy.ndarray`
        Size parameter 2 pi r / wl.
    nmax : int
        Number of Mie coefficients.
    cf_max_terms : int
        Maximum number of continued fraction terms.
    cf_eps : float
        Convergence tolerance of the continued fraction.

    Returns
    -------
    q_ext, q_sca, q_abs, g : `~jax.numpy.ndarray`
        Extinction, scattering and absorption efficiency, asymmetry parameter.
    """
    m = ri.astype(jnp.complex128)
    x = x.astype(jnp.float64)
    mx = m * x

    # Number of terms in the sums
    nb = jnp.minimum(_nb_from_x(x), jnp.int32(nmax))

    # Start values of the downward recurrence, no gradient needed as the recurrence forgets them
    A_N_c = _starting_AN_cf(nmax, jax.lax.stop_gradient(mx), cf_max_terms=cf_max_terms, cf_eps=cf_eps)
    A_N_r = _starting_AN_cf_real(nmax, jax.lax.stop_gradient(x), cf_max_terms=cf_max_terms, cf_eps=cf_eps)

    # A_n and the Mie coefficients
    A_c, A_r = _compute_A_arrays(nmax, mx, jnp.maximum(x, 1e-300), A_N_c, A_N_r)
    a, b = _compute_mie_coeffs(nmax, m, x, A_c, A_r)

    # Efficiencies, sum over n = 1 to nb
    n = jnp.arange(1, nmax + 1, dtype=jnp.float64)
    mask = (n <= nb.astype(jnp.float64)).astype(jnp.float64)

    w = (2.0 * n + 1.0) * mask
    q_sca = jnp.sum(w * ((jnp.abs(a) ** 2) + (jnp.abs(b) ** 2)))
    q_ext = jnp.sum(w * jnp.real(a + b))

    # Scale with the size parameter
    x2 = x * x
    q_sca = q_sca * (2.0 / x2)
    q_ext = q_ext * (2.0 / x2)
    q_abs = q_ext - q_sca

    # Asymmetry parameter, sum over n = 1 to nb - 1
    n_g = jnp.arange(1, nmax, dtype=jnp.float64)
    mask_g = (n_g < nb.astype(jnp.float64)).astype(jnp.float64)

    a_n = a[:-1]
    a_np1 = a[1:]
    b_n = b[:-1]
    b_np1 = b[1:]

    # Terms of the sum
    term1 = n_g * (n_g + 2.0) / (n_g + 1.0) * jnp.real(a_n * jnp.conj(a_np1) + b_n * jnp.conj(b_np1))
    term2 = (2.0 * n_g + 1.0) / (n_g * (n_g + 1.0)) * jnp.real(a_n * jnp.conj(b_n))

    g_num = jnp.sum((term1 + term2) * mask_g)
    g = jnp.where(q_sca > 0.0, g_num * (4.0 / (x2 * q_sca)), 0.0)

    return q_ext, q_sca, q_abs, g


def lxmie_jax_vmap(
    ri: jnp.ndarray,
    x: jnp.ndarray,
    *,
    nmax: int = 4096,
    cf_max_terms: int = 4096,
    cf_eps: float = _DEFAULT_CF_EPS,
):
    """lxmie_jax for arrays of refractive index and size parameter, shape (N,)."""
    return jax.vmap(
        lambda ri_i, x_i: lxmie_jax(
            ri_i,
            x_i,
            nmax=nmax,
            cf_max_terms=cf_max_terms,
            cf_eps=cf_eps,
        ),
        in_axes=(0, 0),
        out_axes=(0, 0, 0, 0),
    )(ri, x)
