"""
likelihood.py
=============

The data likelihood shared by every sampler: residuals, instrument offsets, the error inflation (jitter) and the
guard against non-finite forward models. Each engine builds its own parameter dictionary and forward model call,
then scores the model with the function from :func:`make_data_loglike`.

Gaussian likelihood with jitter (Line et al. 2015):

    ln L = sum_i [ -ln s_i - 1/2 ln(2 pi) - 1/2 (r_i / s_i)^2 ],   s_i^2 = dy_i^2 + 10^(2c),   r = y + offsets - mu

Offsets are in ppm of the data (``offset_<group>``; ``obs["offset_group_idx"]`` maps each point to its group, -1 for
none) and shift the data up. ``c`` is the jitter parameter (``c`` or ``c_joint``, see ``jitter_param_name``); when it
is integrated out (``marginalise: true``, see :mod:`likelihood_marginalise`) the likelihood is the integral over its prior.

Data covariance C (``cfg.data.obs_cov``, see :func:`exo_skryer.read_obs.attach_obs_covariance`): multivariate
normal with covariance C + 10^(2c) I (additive jitter) or 10^(2c) C (multiplicative). With C = V diag(lam) V^T both
are diagonal in z = V^T r (variances lam + 10^(2c) or 10^(2c) lam), so the formulas above apply to (z, sqrt(lam)).
An integrated-out offset a_k adds a_k u_k to z, u_k = V^T 1_k; blocks of C must not span two such offset groups,
so the u_k have disjoint support.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr, logsumexp

from .aux_functions import positive_floor
from .likelihood_marginalise import CMarginal, _log_interval_masses, _refine_peak, _s2, is_marginalised, loglike_marginal_c
from .limb_asymmetry import parse_offset_group_name

__all__ = ["LOG_FLOOR", "log_floor", "OFFSET_VECTOR_KEY", "OFFSET_UNIT", "OffsetMarginal", "apply_offsets",
           "extract_offset_params", "is_sampled", "loglike_offsets_marginal", "make_data_loglike", "marginal_specs",
           "noise_basis", "offset_marginal_spec", "recover_marginalised"]

LOG_FLOOR = -1e300                      # finite "invalid" ln L (samplers need a finite number)
_LOG_FLOOR_32 = -1e30                   # float32 equivalent (-1e300 is -inf there)
OFFSET_VECTOR_KEY = "__offset_values__"  # theta-dict key holding the offset vector (ppm), ordered like the groups
OFFSET_UNIT = 1e-6                      # offsets are in ppm of the data
_LOG_2PI = float(np.log(2.0 * np.pi))


def log_floor(dtype) -> float:
    """The finite "invalid" ln L for ``dtype``: ``LOG_FLOOR`` where it is representable, else -1e30."""
    return LOG_FLOOR if float(jnp.finfo(dtype).max) > -LOG_FLOOR else _LOG_FLOOR_32


def is_sampled(p) -> bool:
    """True if the cfg.params entry ``p`` is drawn by the sampler: not fixed (``dist: delta``) and not integrated
    out in the likelihood (``marginalise``). Every engine's prior builder uses this one rule."""
    return str(getattr(p, "dist", "")).lower() != "delta" and not is_marginalised(p)


def apply_offsets(y_obs: jnp.ndarray, offset_values: jnp.ndarray, offset_group_idx: jnp.ndarray) -> jnp.ndarray:
    """Data shifted by the instrument offsets (ppm -> fraction); points with group index -1 are left as they are."""
    idx_safe = jnp.clip(offset_group_idx, 0, offset_values.shape[0] - 1)
    mask = (offset_group_idx >= 0).astype(y_obs.dtype)
    return y_obs + (offset_values[idx_safe] * OFFSET_UNIT) * mask   # positive offset shifts data UP


# --------------------------------------------------------------------------------------------------------------------
# Offset parameters: which data group each offset_<group> belongs to
# --------------------------------------------------------------------------------------------------------------------

def noise_basis(obs: dict) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """(V, dy): residual rotation (r @ V = V^T r) and per-component uncertainty; (None, obs["dy"]) without a covariance."""
    if obs.get("cov_V") is None:
        return None, np.asarray(obs["dy"], dtype=np.float64)
    return np.asarray(obs["cov_V"], dtype=np.float64), np.sqrt(np.asarray(obs["cov_lam"], dtype=np.float64))


def _offset_params_by_group(cfg) -> Dict[str, object]:
    rt_scheme = getattr(getattr(cfg, "physics", None), "rt_scheme", None)
    out = {}
    for p in cfg.params:
        g = parse_offset_group_name(p.name, rt_scheme)
        if g is not None:
            out[g] = p
    return out


def extract_offset_params(cfg, obs: dict) -> Tuple[List[str], jnp.ndarray, bool]:
    """Offsets applied as values (sampled or fixed): their names, and each data point's index into that list.

    Returns ``(names, group_idx, has_offsets)``: ``group_idx`` (N,) int32, -1 for points whose group has no such
    offset (no offset group, or an offset that is integrated out, see :func:`offset_marginal_spec`). Raises if the
    data have offset groups and offsets are configured, but a group has no ``offset_<group>`` parameter.
    """
    group_names = obs.get("offset_group_names", np.array(["__no_offset__"]))
    group_idx = obs.get("offset_group_idx", np.zeros(len(obs["y"]), dtype=int))
    params = _offset_params_by_group(cfg)
    real_groups = [g for g in group_names if g != "__no_offset__"]
    if real_groups and params:
        for g in real_groups:
            if g not in params:
                raise ValueError(f"Offset group '{g}' found in data but no 'offset_{g}' parameter defined in YAML")
    valued = {g: p.name for g, p in params.items() if not is_marginalised(p)}
    has_offsets = len(real_groups) > 0 and len(valued) > 0
    if not has_offsets:
        return [], jnp.full(len(obs["y"]), -1, dtype=jnp.int32), False
    names = [valued[g] for g in group_names if g in valued]
    name_to_idx = {valued[g]: i for i, g in enumerate(g for g in group_names if g in valued)}
    reindexed = np.full_like(group_idx, fill_value=-1)
    for i, g in enumerate(group_names):
        if g in valued:
            reindexed[group_idx == i] = name_to_idx[valued[g]]
    return names, jnp.asarray(reindexed, dtype=jnp.int32), True


# --------------------------------------------------------------------------------------------------------------------
# Offsets integrated out analytically
# --------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OffsetMarginal:
    """Offsets integrated out. Prior parameters in data units (ppm x OFFSET_UNIT).

    ``onehot`` (N, K): 1 where point i belongs to integrated-out group k (rotated V^T 1_k with a data covariance). ``uniform`` (K,) bool: uniform prior
    [lo, hi] if True, else normal (m, sig). ``numerical``: integrate on a per-group grid of ``n_grid`` nodes instead
    of the closed form (``marginalise: numerical``; a cross-check of the analytic form)."""
    names: Tuple[str, ...]
    onehot: np.ndarray
    uniform: np.ndarray
    m: np.ndarray
    sig: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    numerical: bool = False
    n_grid: int = 512


def _offset_method(p) -> str:
    v = getattr(p, "marginalise", False)
    m = "analytic" if v is True else str(v).strip().lower()
    if m not in ("analytic", "numerical"):
        raise ValueError(f"{p.name}: marginalise must be true, analytic or numerical for an offset, not {v!r}")
    return m


def offset_marginal_spec(cfg, obs: dict) -> Optional[OffsetMarginal]:
    """The integrated-out offsets (``marginalise: true | analytic | numerical`` on ``offset_<group>``), or None."""
    group_names = list(obs.get("offset_group_names", np.array(["__no_offset__"])))
    group_idx = np.asarray(obs.get("offset_group_idx", np.zeros(len(obs["y"]), dtype=int)))
    params = _offset_params_by_group(cfg)
    marg = [(g, p) for g, p in params.items() if is_marginalised(p)]
    if not marg:
        return None
    methods = {_offset_method(p) for _, p in marg}
    if len(methods) > 1:
        raise ValueError("integrated-out offsets must all use the same method (analytic or numerical), got "
                         + ", ".join(f"{p.name}: {_offset_method(p)}" for _, p in marg))
    n_grid = max(int(getattr(p, "marginalise_n", 512)) for _, p in marg)
    if n_grid < 32:
        raise ValueError(f"offset marginalise_n = {n_grid} is too small (use >= 32, default 512)")
    names, cols, uni, m, sig, lo, hi = [], [], [], [], [], [], []
    for g, p in marg:
        if g not in group_names:
            raise ValueError(f"{p.name}: no data point has offset group '{g}'")
        col = (group_idx == group_names.index(g)).astype(np.float64)
        dist = str(getattr(p, "dist", "")).lower()
        if dist == "uniform":
            uni.append(True); lo.append(float(p.low) * OFFSET_UNIT); hi.append(float(p.high) * OFFSET_UNIT)
            m.append(0.0); sig.append(1.0)
        elif dist in ("normal", "gaussian"):
            uni.append(False); m.append(float(p.mu) * OFFSET_UNIT); sig.append(float(p.sigma) * OFFSET_UNIT)
            lo.append(0.0); hi.append(1.0)
        else:
            raise ValueError(f"{p.name}: an integrated-out offset needs a uniform or normal prior, not '{dist}'")
        names.append(p.name); cols.append(col)
    G = np.stack(cols, axis=1)
    V, _ = noise_basis(obs)
    if V is not None:
        G = V.T @ G
        G[np.abs(G) < 1e-12] = 0.0
        if np.any(np.count_nonzero(G, axis=1) > 1):
            raise ValueError("The data covariance couples points of different integrated-out offset groups "
                             f"({', '.join(names)}); sample these offsets instead of integrating them out.")
    return OffsetMarginal(names=tuple(names), onehot=G, uniform=np.array(uni),
                          m=np.array(m), sig=np.array(sig), lo=np.array(lo), hi=np.array(hi),
                          numerical=methods == {"numerical"}, n_grid=n_grid)


def _xp(a):
    return jnp if isinstance(a, jax.Array) else np


def _log_ndtr_diff(u, l):
    """log(Phi(u) - Phi(l)) for u > l, stable in both tails (JAX or NumPy)."""
    xp = _xp(u)
    if xp is np:
        from scipy.special import log_ndtr as lnd
    else:
        lnd = log_ndtr
    flip = l > 0.0                                   # both in the upper tail: use Phi(-l) - Phi(-u)
    a = xp.where(flip, lnd(-l), lnd(u))
    b = xp.where(flip, lnd(-u), lnd(l))
    return a + xp.log(-xp.expm1(b - a))


def _offset_conditionals(r, s2, om: OffsetMarginal):
    """Per group: A0 = sum w g^2, b0 = -sum w g r (g the group column, 0/1 without a covariance), and the
    conditional posterior of each offset given the rest, N(mean, 1/A) (truncated to [lo, hi] for a uniform prior).
    JAX or NumPy, leading axes broadcast."""
    xp = _xp(r)
    G = xp.asarray(om.onehot, dtype=r.dtype)
    w = 1.0 / s2
    A0 = xp.matmul(xp.broadcast_to(w, xp.broadcast_shapes(w.shape, r.shape)), G * G)   # (..., K)
    b0 = -xp.matmul(w * r, G)
    m, sig, uni = xp.asarray(om.m, r.dtype), xp.asarray(om.sig, r.dtype), xp.asarray(om.uniform)
    A = xp.where(uni, A0, A0 + 1.0 / sig ** 2)
    mean = xp.where(uni, b0 / A0, (b0 + m / sig ** 2) / A)
    return A0, b0, A, mean


def _offsets_numerical_corr(A0, b0, A, a_star, om: OffsetMarginal, xp):
    """Per group: ln int exp(D(a)) pi(a) da on a grid, D(a) = ln L(a) - ln L(a*) = (b0 - A0 a*)(a - a*) - A0 (a - a*)^2 / 2.

    Grid of ``om.n_grid`` nodes over a* +- 12 sd (sd = A^-1/2) clipped to the prior (normal: m +- 12 sig). If a* lies
    beyond a uniform prior's edge, the integrand decays from that edge with length L = 1 / (A |a* - edge|) and the
    grid covers min(40 L, 24 sd) from the edge. Interval rule: the curvature-corrected one used for the c grid."""
    m, sig = xp.asarray(om.m, A0.dtype), xp.asarray(om.sig, A0.dtype)
    uni = xp.asarray(om.uniform)
    lo_p = xp.where(uni, xp.asarray(om.lo, A0.dtype), m - 12.0 * sig)
    hi_p = xp.where(uni, xp.asarray(om.hi, A0.dtype), m + 12.0 * sig)
    sd = 1.0 / xp.sqrt(A)
    gl = xp.clip(a_star - 12.0 * sd, lo_p, hi_p)
    gh = xp.clip(a_star + 12.0 * sd, lo_p, hi_p)
    below, above = a_star < lo_p, a_star > hi_p
    # distance of a* beyond each edge; sd where it is not beyond (a finite value keeps the gradient of the unused
    # branch finite: jnp.where differentiates both branches)
    d_lo = xp.where(below, lo_p - a_star, sd)
    d_hi = xp.where(above, a_star - hi_p, sd)
    span_lo = xp.minimum(40.0 / (A * d_lo), 24.0 * sd)
    span_hi = xp.minimum(40.0 / (A * d_hi), 24.0 * sd)
    gh = xp.where(below, xp.minimum(hi_p, lo_p + span_lo), gh)
    gl = xp.where(above, xp.maximum(lo_p, hi_p - span_hi), gl)
    t = xp.linspace(0.0, 1.0, om.n_grid, dtype=A0.dtype)
    a = gl[..., None] + (gh - gl)[..., None] * t                                       # (..., K, n)
    da = a - a_star[..., None]
    lp = (b0 - A0 * a_star)[..., None] * da - 0.5 * A0[..., None] * da ** 2
    lp = lp + xp.where(uni[:, None], -xp.log(hi_p - lo_p)[..., None],
                       -0.5 * ((a - m[:, None]) / sig[:, None]) ** 2 - xp.log(sig[:, None]) - 0.5 * _LOG_2PI)
    h = (gh - gl) / (om.n_grid - 1)
    lm = _log_interval_masses(lp, 1.0, xp) + xp.log(h)[..., None]
    if xp is np:
        from scipy.special import logsumexp as lse
    else:
        lse = logsumexp
    return lse(lm, axis=-1)


def loglike_offsets_marginal(r: jnp.ndarray, s2: jnp.ndarray, om: OffsetMarginal) -> jnp.ndarray:
    """ln int L(a) pi(a) da over the integrated-out offsets a (one per group), Gaussian likelihood.

    ``r`` (..., N): residuals y - mu with these offsets NOT applied; ``s2`` (..., N): the variances (broadcasting, e.g.
    one row per c-grid node). Groups separate (each point is in one group). Per group, with w = 1/s2, A0 = sum w,
    b0 = -sum w r: normal prior N(m, sig^2) -> A = A0 + 1/sig^2, a* = (b0 + m/sig^2)/A, and the integral is the
    Gaussian ln L at residuals r + a* minus (a* - m)^2 / (2 sig^2) and ln(A sig^2)/2; uniform [lo, hi] -> a* = b0/A0,
    plus ln(2 pi / A0)/2 - ln(hi - lo) + ln[Phi((hi - a*) sqrt A0) - Phi((lo - a*) sqrt A0)]. Evaluating ln L at the
    residuals shifted by a* avoids the cancellation of sum w r^2 against b0^2/A0.
    """
    xp = _xp(r)
    G = xp.asarray(om.onehot, dtype=r.dtype)
    A0, b0, A_n, a_star = _offset_conditionals(r, s2, om)
    m, sig = xp.asarray(om.m, r.dtype), xp.asarray(om.sig, r.dtype)
    lo, hi = xp.asarray(om.lo, r.dtype), xp.asarray(om.hi, r.dtype)
    uni = xp.asarray(om.uniform)
    a_u = b0 / A0
    corr_n = -0.5 * (a_star - m) ** 2 / sig ** 2 - 0.5 * xp.log((A0 + 1.0 / sig ** 2) * sig ** 2)
    sq = xp.sqrt(A0)
    corr_u = 0.5 * (_LOG_2PI - xp.log(A0)) - xp.log(hi - lo) + _log_ndtr_diff((hi - a_u) * sq, (lo - a_u) * sq)
    corr = xp.where(uni, corr_u, corr_n)
    if om.numerical:
        corr = _offsets_numerical_corr(A0, b0, A_n, a_star, om, xp)
    r_star = r + xp.matmul(a_star, G.T)                                               # (..., N)
    ll_star = -0.5 * xp.sum(r_star ** 2 / s2 + xp.log(s2) + _LOG_2PI, axis=-1)
    return ll_star + xp.sum(corr, axis=-1)


def marginal_specs(cfg, obs: dict):
    """(c_spec, o_spec): what the likelihood integrates out (None where nothing is). Checks the jitter model."""
    from .likelihood_marginalise import c_marginal_spec, check_jitter_model
    from .limb_asymmetry import jitter_param_name
    jkey = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    check_jitter_model(cfg, jkey)
    return c_marginal_spec(cfg, jkey), offset_marginal_spec(cfg, obs)


# --------------------------------------------------------------------------------------------------------------------
# The data likelihood
# --------------------------------------------------------------------------------------------------------------------

def make_data_loglike(
    obs: dict,
    *,
    jitter_key: str,
    offset_group_idx: Optional[jnp.ndarray] = None,
    has_offsets: bool = False,
    c_spec: Optional[CMarginal] = None,
    o_spec: Optional[OffsetMarginal] = None,
) -> Callable[[jnp.ndarray, Dict[str, jnp.ndarray]], jnp.ndarray]:
    """Return ``data_loglike(mu, theta_map) -> ln L`` (pure JAX; jit- and grad-safe).

    ``theta_map`` must hold ``jitter_key`` (sampled, fixed or the silent default -99) unless ``c_spec`` is given, and
    ``OFFSET_VECTOR_KEY`` when ``has_offsets`` (offsets applied as values). ``o_spec``: offsets integrated out
    analytically (their points have index -1 in ``offset_group_idx``). A non-finite forward model or ln L returns
    ``LOG_FLOOR``.
    """
    y_obs = jnp.asarray(obs["y"])
    V_np, dy_np = noise_basis(obs)
    dy_obs = jnp.asarray(dy_np, dtype=y_obs.dtype)
    V = None if V_np is None else jnp.asarray(V_np, dtype=y_obs.dtype)
    if has_offsets and offset_group_idx is None:
        raise ValueError("has_offsets is True but no offset_group_idx was given")

    def _floor(dtype):
        return jnp.asarray(log_floor(dtype), dtype=dtype)

    def _finite(ll):
        return jnp.where(jnp.isfinite(ll), ll, _floor(ll.dtype))

    def data_loglike(mu: jnp.ndarray, theta_map: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        valid_mu = jnp.all(jnp.isfinite(mu))

        def valid_ll(_):
            if has_offsets:
                y_shifted = apply_offsets(y_obs, theta_map[OFFSET_VECTOR_KEY], offset_group_idx)
            else:
                y_shifted = y_obs
            r = y_shifted - mu
            if V is not None:
                r = r @ V                                   # V^T r: independent, variance lam
            if c_spec is not None:
                if o_spec is None:
                    return _finite(loglike_marginal_c(r, dy_obs, c_spec))
                c = jnp.asarray(c_spec.c_grid, dtype=dy_obs.dtype)
                s2 = _s2(dy_obs[None, :] ** 2, c[:, None], c_spec.model)                  # (n_c, N)
                lp = loglike_offsets_marginal(r[None, :], s2, o_spec) + jnp.asarray(c_spec.logprior, dy_obs.dtype)
                return _finite(logsumexp(_log_interval_masses(lp, c_spec.h, jnp)))

            if jitter_key not in theta_map:
                raise ValueError(f"'{jitter_key}' is neither sampled, fixed nor defaulted. If it has `marginalise: true`, "
                                 "build the likelihood with marginal_specs(cfg, obs) so that it is integrated out.")
            c = theta_map[jitter_key]                       # log10(sigma_jit)
            if o_spec is not None:
                return _finite(loglike_offsets_marginal(r, dy_obs ** 2 + 10.0 ** (2.0 * c), o_spec))
            sig_eff = jnp.sqrt(dy_obs**2 + 10.0 ** (2.0 * c))
            sig_eff = jnp.clip(sig_eff, positive_floor(1e-300, sig_eff.dtype), jnp.inf)
            logC = -jnp.log(sig_eff) - 0.5 * jnp.log(2.0 * jnp.pi)
            ll = jnp.sum(logC - 0.5 * (r / sig_eff) ** 2)
            return _finite(ll)

        return jax.lax.cond(valid_mu, valid_ll, lambda _: _floor(dy_obs.dtype), operand=None)

    return data_loglike


# --------------------------------------------------------------------------------------------------------------------
# After sampling: draw the integrated-out parameters back into the posterior (any engine)
# --------------------------------------------------------------------------------------------------------------------

def _np_gauss_ll(r, s2):
    return -0.5 * np.sum(r ** 2 / s2 + np.log(s2) + _LOG_2PI, axis=-1)


def _draw_in_grid(lp: np.ndarray, grid: np.ndarray, h: float, lo: float, hi: float, rng) -> Tuple[float, float]:
    """One draw from exp(lp) on the grid (interval masses as in the likelihood; within an interval, the inverse CDF
    of exp(linear lp)); also returns the log integral."""
    lm = _log_interval_masses(lp[None, :], h, np)[0]
    lmax = lm.max(); p = np.exp(lm - lmax); tot = p.sum(); p /= tot
    k = rng.choice(grid.size - 1, p=p)
    d = lp[k + 1] - lp[k]; u = rng.uniform()
    frac = np.log1p(u * np.expm1(np.clip(d, -700, 700))) / d if abs(d) > 1e-6 else u
    return float(np.clip(grid[k] + h * np.clip(frac, 0.0, 1.0), lo, hi)), float(lmax + np.log(tot))


def _draw_offsets(r, s2, om: OffsetMarginal, rng) -> np.ndarray:
    """One draw of the integrated-out offsets (data units) from p(a | theta, c, y): Gaussian per group, truncated
    to [lo, hi] for a uniform prior."""
    from scipy.stats import truncnorm
    _, _, A, mean = _offset_conditionals(r, s2, om)
    sd = 1.0 / np.sqrt(A)
    a = rng.normal(mean, sd)
    if np.any(om.uniform):
        lo_z, hi_z = (om.lo - mean) / sd, (om.hi - mean) / sd
        a_t = truncnorm.rvs(lo_z, hi_z, loc=mean, scale=sd, random_state=rng)
        a = np.where(om.uniform, a_t, a)
    return a


def _offsets_ml(r, s2, om: OffsetMarginal) -> np.ndarray:
    """Maximum-likelihood offsets (data units, no prior), clipped to [lo, hi] for a uniform prior."""
    A0, b0, _, _ = _offset_conditionals(r, s2, om)
    a = b0 / A0
    return np.where(om.uniform, np.clip(a, om.lo, om.hi), a)


def recover_marginalised(cfg, obs: dict, fm: Callable, samples: Dict[str, np.ndarray],
                         c_spec: Optional[CMarginal], o_spec: Optional[OffsetMarginal],
                         batch_size: int = 1, seed: int = 0) -> Dict[str, object]:
    """Draw the integrated-out c and offsets back for every posterior sample, from any engine.

    One forward model per sample (batched). For each sample theta: c ~ p(c | theta, y) with the offsets integrated
    out (grid, as in the likelihood), then the offsets ~ p(a | theta, c, y) (Gaussian, truncated for a uniform
    prior). The joint posterior factorises exactly like this, so the columns are those of a run that sampled them.

    Returns ``{"params": {name: draws}, "best": {name: best fit at each sample}, "log_likelihood": ln L at the
    draws, "log_likelihood_profile": ln L maximised over c and the offsets, "log_likelihood_marginal": the
    integrated ln L the sampler saw}``; offsets in ppm, every array shaped like the input samples.
    """
    from .build_common import bind_runtime, runtime_args_of
    from .limb_asymmetry import jitter_param_name
    from .sampler_blackjax_MCMC import _extract_params

    if c_spec is None and o_spec is None:
        raise ValueError("recover_marginalised: nothing is integrated out")

    sampled, delta = _extract_params(cfg)
    names = [p.name for p in sampled]
    jkey = jitter_param_name(getattr(getattr(cfg, "physics", None), "rt_scheme", None))
    defaults = {} if jkey in {p.name for p in cfg.params} else {jkey: -99.0}
    off_names, off_idx, has_off = extract_offset_params(cfg, obs)
    y = jnp.asarray(obs["y"])
    V, dy_np = noise_basis(obs)
    dy2 = dy_np ** 2
    runtime = runtime_args_of(fm)
    shape = np.shape(samples[names[0]]) if names else np.shape(next(iter(samples.values())))
    theta = np.stack([np.asarray(samples[n], dtype=np.float64).reshape(-1) for n in names], axis=1) \
        if names else np.zeros((int(np.prod(shape)), 0))
    n_s = theta.shape[0]

    def resid(vec, rt):
        tm = {n: vec[i] for i, n in enumerate(names)}
        tm.update({k: jnp.asarray(v, dtype=y.dtype) for k, v in {**delta, **defaults}.items()})
        ys = apply_offsets(y, jnp.stack([tm[n] for n in off_names]), off_idx) if has_off else y
        c = tm[jkey] if c_spec is None else jnp.asarray(jnp.nan, dtype=y.dtype)
        return ys - bind_runtime(fm, rt)(tm), c

    f = jax.jit(jax.vmap(resid, in_axes=(0, None)))
    bs = max(1, min(int(batch_size), n_s))
    rng = np.random.default_rng(seed)
    G = None if o_spec is None else np.asarray(o_spec.onehot)
    K = 0 if o_spec is None else G.shape[1]
    out = {k: np.empty(n_s) for k in ("log_likelihood", "log_likelihood_profile", "log_likelihood_marginal")}
    c_draw_all, c_hat_all = np.full(n_s, np.nan), np.full(n_s, np.nan)
    a_draw_all, a_hat_all = np.full((n_s, K), np.nan), np.full((n_s, K), np.nan)
    if c_spec is not None:
        cg = np.asarray(c_spec.c_grid); s2_grid = _s2(dy2[None, :], cg[:, None], c_spec.model)
    for s0 in range(0, n_s, bs):
        rows = theta[s0:s0 + bs]; m = rows.shape[0]
        if m < bs:
            rows = np.concatenate([rows, np.repeat(rows[-1:], bs - m, axis=0)])
        rr, cc = f(jnp.asarray(rows), runtime)
        rr = np.asarray(rr, dtype=np.float64)[:m]; cc = np.asarray(cc, dtype=np.float64)[:m]
        if V is not None:
            rr = rr @ V
        for j in range(m):
            i, r = s0 + j, rr[j]
            if c_spec is not None:
                if o_spec is not None:
                    ll_c = loglike_offsets_marginal(r[None, :], s2_grid, o_spec)
                    a_ml = _offsets_ml(r[None, :], s2_grid, o_spec)
                    prof_c = _np_gauss_ll(r[None, :] + a_ml @ G.T, s2_grid)
                else:
                    ll_c = prof_c = _np_gauss_ll(r[None, :], s2_grid)
                c_d, marg = _draw_in_grid(ll_c + c_spec.logprior, cg, c_spec.h, c_spec.low, c_spec.high, rng)
                c_h = float(_refine_peak(cg, prof_c[None, :])[0])
                s2_d, s2_h = _s2(dy2, c_d, c_spec.model), _s2(dy2, c_h, c_spec.model)
                c_draw_all[i], c_hat_all[i] = c_d, c_h
                prof_grid_max = float(prof_c.max())
            else:
                s2_d = s2_h = dy2 + 10.0 ** (2.0 * cc[j])
                prof_grid_max = -np.inf
            if o_spec is not None:
                a_d = _draw_offsets(r, s2_d, o_spec, rng); a_h = _offsets_ml(r, s2_h, o_spec)
                ll_d = _np_gauss_ll(r + G @ a_d, s2_d); ll_h = _np_gauss_ll(r + G @ a_h, s2_h)
                a_draw_all[i], a_hat_all[i] = a_d, a_h
                if c_spec is None:
                    marg = float(loglike_offsets_marginal(r, s2_d, o_spec))
            else:
                ll_d, ll_h = _np_gauss_ll(r, s2_d), _np_gauss_ll(r, s2_h)
            out["log_likelihood"][i] = ll_d
            out["log_likelihood_profile"][i] = max(ll_h, prof_grid_max)
            out["log_likelihood_marginal"][i] = marg

    params, best = {}, {}
    if c_spec is not None:
        params[c_spec.name] = c_draw_all.reshape(shape); best[c_spec.name] = c_hat_all.reshape(shape)
    for k, name in enumerate(() if o_spec is None else o_spec.names):
        params[name] = (a_draw_all[:, k] / OFFSET_UNIT).reshape(shape)
        best[name] = (a_hat_all[:, k] / OFFSET_UNIT).reshape(shape)
    return {"params": params, "best": best, **{k: v.reshape(shape) for k, v in out.items()}}
