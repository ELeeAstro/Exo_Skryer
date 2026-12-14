"""
likelihood_marginalise.py
=========================

Marginalisation of likelihood parameters that do not change the forward model: here the error-inflation
(jitter) parameter ``c``, integrated numerically on a grid; the instrument offsets, integrated analytically, are
in :mod:`exo_skryer.likelihood` and combine with it.

The Gaussian likelihood with jitter is

    ln L(theta, c) = -1/2 sum_i [ r_i^2 / s_i^2 + ln(2 pi s_i^2) ],   s_i^2 = dy_i^2 + 10^(2c),

with residuals r = y - mu(theta). ``c`` changes only the error bars, not the forward model, so the
integral over its prior

    Lbar(theta) = int L(theta, c) pi(c) dc

costs one forward model plus a sum over a fixed grid in ``c`` (``logsumexp`` over the grid intervals: the
trapezoid rule where ln L changes little across an interval, and the integral of a local exp(quadratic) where it is
steep, i.e. on a narrow peak's flanks or at a prior edge that the data push against).
The evidence is unchanged, because int int L pi(theta) pi(c) dtheta dc = int Lbar pi(theta) dtheta.
The sampler then explores theta only, which removes the curved (theta, c) ridge on which nautilus
can stall. After sampling, ``c`` is recovered exactly for every posterior
sample by drawing from p(c | theta, y), proportional to L(theta, c) pi(c) on the same grid.

Use it by adding ``marginalise: true`` to the ``c`` entry of ``cfg.params`` (its prior is kept);
optional ``marginalise_n`` sets the grid size (default 1024). Only parameters that do not change the
forward model can be treated like this. Every sampling engine supports it, also together with integrated-out
instrument offsets (:func:`exo_skryer.likelihood.offset_marginal_spec`).

Two noise models (``jitter_model`` on the ``c`` entry; default ``additive``):

- ``additive``:        s_i^2 = dy_i^2 + 10^(2c)     (Line et al. 2015; a constant floor in flux units)
- ``multiplicative``:  s_i^2 = (10^c dy_i)^2        (every error bar scaled by 10^c; Ruffio et al. 2019, ForMoSA)

The multiplicative model is available only marginalised (the sampled-c likelihoods elsewhere are additive). With a
uniform prior on c its integral has a closed form (``loglike_marginal_mult_analytic``), used as a cross-check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from scipy import stats as sps

__all__ = [
    "JITTER_MODELS",
    "CMarginal",
    "check_jitter_model",
    "loglike_marginal_mult_analytic",
    "c_marginal_spec",
    "is_marginalised",
    "loglike_c_grid",
    "loglike_marginal_c",
    "postprocess_marginal_c",
]

DEFAULT_NGRID = 1024
JITTER_MODELS = ("additive", "multiplicative")
_LOG_2PI = float(np.log(2.0 * np.pi))


_D_SWITCH = 1.0       # |Delta ln L| across a grid interval above which the curvature-corrected exp(quadratic) rule replaces the trapezoid
_RULE = "quad"        # "quad" (default; curvature-corrected exp(quadratic) per interval) | "hybrid" | "hybrid_linear" (tests compare them)


@dataclass(frozen=True)
class CMarginal:
    """Grid for the c integral: nodes, log prior density at the nodes, node spacing and prior bounds."""
    name: str
    c_grid: np.ndarray
    logprior: np.ndarray
    h: float
    low: float
    high: float
    model: str = "additive"


def is_marginalised(p) -> bool:
    """True if the cfg.params entry ``p`` asks to be marginalised rather than sampled."""
    return bool(getattr(p, "marginalise", False))


def _jitter_model(p) -> str:
    m = str(getattr(p, "jitter_model", "additive")).strip().lower()
    if m not in JITTER_MODELS:
        raise ValueError(f"{p.name}: jitter_model '{m}' unknown; options: {' | '.join(JITTER_MODELS)}")
    return m


def check_jitter_model(cfg, jitter_key: str) -> None:
    """Fail early if the jitter asks for a noise model that only the marginalised path implements."""
    for p in cfg.params:
        if p.name == jitter_key and _jitter_model(p) != "additive" and not is_marginalised(p):
            raise NotImplementedError(f"{p.name}: jitter_model '{_jitter_model(p)}' needs `marginalise: true` "
                                      "(the sampled-c likelihoods are additive only).")


def c_marginal_spec(cfg, jitter_key: str) -> Optional[CMarginal]:
    """The marginalisation grid for the jitter parameter, or None if it is sampled (or fixed) as usual."""
    for p in cfg.params:
        if p.name != jitter_key or not is_marginalised(p):
            continue
        dist = str(getattr(p, "dist", "")).lower()
        n = int(getattr(p, "marginalise_n", DEFAULT_NGRID))
        if n < 16:
            raise ValueError(f"{p.name}: marginalise_n = {n} is too small (use >= 16, default {DEFAULT_NGRID}).")
        if dist == "uniform":
            lo, hi = float(p.low), float(p.high)
            logprior = lambda c: np.full_like(c, -np.log(hi - lo))
        elif dist in ("gaussian", "normal"):
            mu, sig = float(p.mu), float(p.sigma)
            lo, hi = mu - 8.0 * sig, mu + 8.0 * sig
            logprior = lambda c: sps.norm(mu, sig).logpdf(c)
        else:
            raise ValueError(f"{p.name}: marginalise supports uniform or gaussian priors, not '{dist}'.")
        c = np.linspace(lo, hi, n)
        return CMarginal(name=p.name, c_grid=c, logprior=np.asarray(logprior(c), dtype=np.float64),
                         h=float(c[1] - c[0]), low=lo, high=hi, model=_jitter_model(p))
    return None


def _s2(dy2, c, model):
    """Effective variance: additive dy^2 + 10^(2c), multiplicative 10^(2c) dy^2 (broadcasting)."""
    return dy2 * 10.0 ** (2.0 * c) if model == "multiplicative" else dy2 + 10.0 ** (2.0 * c)


def loglike_c_grid(r: jnp.ndarray, dy: jnp.ndarray, c_grid: jnp.ndarray, model: str = "additive") -> jnp.ndarray:
    """ln L(theta, c_k) for every grid node: r, dy (npix,), c_grid (n,) -> (n,). Works for jnp and np."""
    xp = jnp if isinstance(r, jax.Array) else np
    s2 = _s2(dy[None, :] ** 2, c_grid[:, None], model)
    return -0.5 * xp.sum(r[None, :] ** 2 / s2 + xp.log(s2) + _LOG_2PI, axis=-1)


def loglike_marginal_mult_analytic(r: np.ndarray, dy: np.ndarray, low: float, high: float) -> float:
    """Closed form of ln int L pi(c) dc for the multiplicative model with c ~ U(low, high) (NumPy/SciPy; for tests).

    With t = 10^(-2c): int t^(N/2 - 1) exp(-chi2 t / 2) dt / (2 ln 10) = (2/chi2)^(N/2) Gamma(N/2) dP / (2 ln 10),
    dP the regularised lower incomplete gamma P(N/2, chi2 t/2) between t = 10^(-2 high) and 10^(-2 low)."""
    from scipy.special import gammaln, gammainc
    n = r.size; chi2 = float(np.sum((r / dy) ** 2)); k = 0.5 * n
    p_hi, p_lo = gammainc(k, 0.5 * chi2 * 10.0 ** (-2 * low)), gammainc(k, 0.5 * chi2 * 10.0 ** (-2 * high))
    return float(-0.5 * np.sum(np.log(2 * np.pi * dy ** 2)) + k * np.log(2.0 / chi2) + gammaln(k) + np.log(p_hi - p_lo)
                 - np.log(2.0 * np.log(10.0)) - np.log(high - low))


def _log_interval_masses(lp, h, xp, rule=None):
    """log of int over each grid interval of exp(lp), lp = ln L + ln pi at the nodes (..., n) -> (..., n-1).

    Within an interval lp is taken as quadratic: the line through both nodes plus the local curvature D2 (the mean
    second difference of the two nodes). Its integral, to first order in D2, is h e^a I0(d) exp(D2/2 R(d)) with
    d = b - a, I0 = (e^d - 1)/d and R = [e^d (2 - d) - (2 + d)] / [d^2 (e^d - 1)], exact for exponential (steep prior
    edge) and accurate to O(D2^2) on smooth peaks. Where |d| <= _D_SWITCH the plain trapezoid rule is used instead,
    whose errors cancel across a smooth interior peak (Euler-Maclaurin)."""
    rule = _RULE if rule is None else rule
    a, b = lp[..., :-1], lp[..., 1:]
    d = b - a
    trap = xp.logaddexp(0.0, d) - np.log(2.0)
    ad = xp.abs(d)
    small = ad < 1e-4
    dsafe = xp.where(small, 1.0, d)
    # log I0 = log|expm1(d)| - log|d| without overflow; series 1 + d/2 + d^2/6 near 0
    lexpm1 = xp.where(dsafe > 0, dsafe + xp.log1p(-xp.exp(-xp.abs(dsafe))), xp.log(-xp.expm1(-xp.abs(dsafe))))
    logI0 = xp.where(small, d / 2.0 + d * d / 24.0, lexpm1 - xp.log(xp.abs(dsafe)))
    # R(d) = [(2 - d) - (2 + d) e^-d] / [d^2 (1 - e^-d)] for d > 0 (and the same expression with e^d for d < 0)
    e = xp.exp(-xp.abs(dsafe))
    Rpos = ((2.0 - dsafe) - (2.0 + dsafe) * e) / (dsafe ** 2 * (1.0 - e))
    Rneg = ((2.0 - dsafe) * e - (2.0 + dsafe)) / (dsafe ** 2 * (e - 1.0))
    R = xp.where(small, -1.0 / 6.0 + d * d / 360.0, xp.where(dsafe > 0, Rpos, Rneg))
    # curvature per node (second difference; end nodes copy their neighbour), averaged over the interval's two nodes
    d2n = lp[..., 2:] - 2.0 * lp[..., 1:-1] + lp[..., :-2]
    d2n = xp.concatenate([d2n[..., :1], d2n, d2n[..., -1:]], axis=-1)
    D2 = 0.5 * (d2n[..., :-1] + d2n[..., 1:])
    quad = logI0 + 0.5 * D2 * R
    if rule == "hybrid_linear":            # trapezoid, or exp(linear) without curvature where steep
        body = xp.where(ad > _D_SWITCH, logI0, trap)
    elif rule == "quad":                   # curvature-corrected exp(quadratic) everywhere
        body = quad
    else:                                  # "hybrid": trapezoid where flat, exp(quadratic) where steep
        body = xp.where(ad > _D_SWITCH, quad, trap)
    return a + np.log(h) + body


def loglike_marginal_c(r: jnp.ndarray, dy: jnp.ndarray, spec: CMarginal) -> jnp.ndarray:
    """ln Lbar(theta) = ln int L(theta, c) pi(c) dc on the grid (JAX, differentiable)."""
    c = jnp.asarray(spec.c_grid, dtype=dy.dtype)
    lp = loglike_c_grid(r, dy, c, spec.model) + jnp.asarray(spec.logprior, dtype=dy.dtype)
    return logsumexp(_log_interval_masses(lp, spec.h, jnp))


def _refine_peak(c: np.ndarray, ll: np.ndarray) -> np.ndarray:
    """Parabolic refinement of the grid maximum of ll (rows) -> c_hat per row, clipped to the grid."""
    k = np.argmax(ll, axis=1)
    k = np.clip(k, 1, c.size - 2)
    rows = np.arange(ll.shape[0])
    y0, y1, y2 = ll[rows, k - 1], ll[rows, k], ll[rows, k + 1]
    den = y0 - 2.0 * y1 + y2
    h = c[1] - c[0]
    shift = np.where(den < 0, 0.5 * h * (y0 - y2) / np.where(den < 0, den, -1.0), 0.0)
    return np.clip(c[k] + np.clip(shift, -h, h), c[0], c[-1])


def _ll_at(r2: np.ndarray, dy2: np.ndarray, c: np.ndarray, model: str = "additive") -> np.ndarray:
    """Exact ln L at one c per row: r2 (m, npix) residuals squared, c (m,)."""
    s2 = _s2(dy2[None, :], c[:, None], model)
    return -0.5 * np.sum(r2 / s2 + np.log(s2) + _LOG_2PI, axis=1)


def postprocess_marginal_c(cfg, obs: dict, fm: Callable, samples: Dict[str, np.ndarray], spec: CMarginal,
                           batch_size: int = 1, seed: int = 0) -> Dict[str, np.ndarray]:
    """Recover c for posterior samples of a c-marginalised run (one forward model per sample).

    Returns per sample: ``c`` (a draw from p(c | theta, y), the c column of the joint posterior),
    ``log_likelihood`` (ln L at (theta, c_draw)), ``c_hat`` (the conditional best c, grid maximum refined
    with a parabola), ``log_likelihood_profile`` (ln L at (theta, c_hat), the joint best fit at that theta)
    and ``log_likelihood_marginal`` (ln Lbar(theta), what the sampler saw).
    """
    from .build_common import bind_runtime, runtime_args_of
    from .sampler_blackjax_MCMC import _extract_params

    sampled, delta = _extract_params(cfg)
    names = [p.name for p in sampled if p.name != spec.name]
    from .likelihood import noise_basis
    y = jnp.asarray(obs["y"])
    V, dy = noise_basis(obs)
    runtime = runtime_args_of(fm)
    shape = np.shape(samples[names[0]]) if names else (1,)
    theta = np.stack([np.asarray(samples[n], dtype=np.float64).reshape(-1) for n in names], axis=1)
    n_s = theta.shape[0]

    def resid(vec, rt):
        tm = {n: vec[i] for i, n in enumerate(names)}
        tm.update({k: jnp.asarray(v, dtype=y.dtype) for k, v in delta.items()})
        return y - bind_runtime(fm, rt)(tm)

    f = jax.jit(jax.vmap(resid, in_axes=(0, None)))
    bs = max(1, min(int(batch_size), n_s))
    rng = np.random.default_rng(seed)
    c_grid = spec.c_grid; h = spec.h; dy2 = dy ** 2
    out = {k: np.empty(n_s) for k in ("c", "log_likelihood", "c_hat", "log_likelihood_profile", "log_likelihood_marginal")}
    for s0 in range(0, n_s, bs):
        rows = theta[s0:s0 + bs]; m = rows.shape[0]
        if m < bs:
            rows = np.concatenate([rows, np.repeat(rows[-1:], bs - m, axis=0)])
        r = np.asarray(f(jnp.asarray(rows), runtime), dtype=np.float64)[:m]
        if V is not None:
            r = r @ V
        r2 = r ** 2
        ll = np.stack([loglike_c_grid(ri, dy, c_grid, spec.model) for ri in r])           # (m, n_grid)
        lp = ll + spec.logprior[None, :]
        lm = _log_interval_masses(lp, h, np)                                               # (m, n_grid - 1)
        lmax = lm.max(axis=1, keepdims=True)
        out["log_likelihood_marginal"][s0:s0 + m] = lmax[:, 0] + np.log(np.exp(lm - lmax).sum(axis=1))
        p = np.exp(lm - lmax); p /= p.sum(axis=1, keepdims=True)
        k = np.array([rng.choice(c_grid.size - 1, p=pi) for pi in p])                     # interval
        # position inside the interval: inverse CDF of exp(linear lp) (uniform where lp is flat)
        d = lp[np.arange(m), k + 1] - lp[np.arange(m), k]; u = rng.uniform(size=m)
        frac = np.where(np.abs(d) > 1e-6, np.log1p(u * np.expm1(np.clip(d, -700, 700))) / np.where(np.abs(d) > 1e-6, d, 1.0), u)
        c_draw = np.clip(c_grid[k] + h * np.clip(frac, 0.0, 1.0), spec.low, spec.high)
        c_hat = _refine_peak(c_grid, ll)
        out["c"][s0:s0 + m] = c_draw
        out["log_likelihood"][s0:s0 + m] = _ll_at(r2, dy2, c_draw, spec.model)
        out["c_hat"][s0:s0 + m] = c_hat
        out["log_likelihood_profile"][s0:s0 + m] = np.maximum(_ll_at(r2, dy2, c_hat, spec.model), ll.max(axis=1))
    return {k: v.reshape(shape) for k, v in out.items()}
