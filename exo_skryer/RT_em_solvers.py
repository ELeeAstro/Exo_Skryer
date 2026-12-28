"""
RT_em_solvers.py
================

Emission radiative transfer solvers, selected with ``physics.em_scheme``:

- ``eaa`` (:func:`solve_alpha_eaa`): extended absorption approximation, linear in tau
  (Exo-FMS lw_AA_L). Fastest; approximate scattering.
- ``toon89`` (:func:`solve_toon89`): Toon et al. (1989) two-stream source-function method
  (Exo-FMS lw_Toon89).
- ``dda`` (:func:`solve_dda`): four-stream discrete ordinates adding method (Zhang et al.
  2013; Exo-FMS lw_DDA).
- ``sh4`` (:func:`solve_sh4`): four-stream spherical harmonics with source-function
  fluxes (Rooney et al. 2024).
- ``adding_doubling`` / ``ad`` (:func:`make_adding_doubling_solver`): adding-doubling
  (matrix operator) method, 8 streams.

All solvers share the signature
``(be_levels, dtau_layers, ssa, g_phase, be_internal, return_layer_contrib) -> (olr, layer_contrib)``
with bottom-first inputs, and return only the upward TOA flux (OLR) needed for emission
spectra. The entry points that call them are in ``RT_em_core_os`` and ``RT_em_core_ck``.
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import List, Optional, Tuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

__all__ = ["solve_alpha_eaa", "solve_toon89", "solve_dda", "solve_adding_doubling",
           "make_adding_doubling_solver", "solve_sh4", "get_emission_solver", "FLOAT32_EM_SCHEMES"]



# ---------------------------------------------------------------------------
# Shared: Gauss-Jacobi-5 angular quadrature (Hogan 2024) and the layer intensity recursion
# ---------------------------------------------------------------------------

# Gauss-Jacobi-5 quadrature, 4 nodes (8 streams); weights for the measure 2 mu dmu (F = pi sum w I)
_MU_NODES = jnp.array([0.0454586727, 0.2322334416, 0.5740198775, 0.9030775973])
_MU_WEIGHTS = jnp.array([0.0092068785, 0.1285704278, 0.4323381850, 0.4298845087])


def _sweep(I0: jnp.ndarray, T: jnp.ndarray, S: jnp.ndarray, reverse: bool = False) -> jnp.ndarray:
    """Layer recursion ``I <- I * T + S`` over the leading (layer) axis; returns the end value only."""
    def step(I, x):
        return I * x[0] + x[1], None
    return lax.scan(step, I0, (T, S), reverse=reverse)[0]


def _tau_above(dtau: jnp.ndarray) -> jnp.ndarray:
    """Optical depth above each layer (top-first), summed without subtracting the layer itself."""
    return jnp.concatenate([jnp.zeros_like(dtau[:1]), jnp.cumsum(dtau[:-1], axis=0)], axis=0)


def _layer_contrib(w_q, src_up: jnp.ndarray, dtau: jnp.ndarray, mu) -> jnp.ndarray:
    """Upward layer sources attenuated to TOA, quadrature summed: (nlay, nwl), top-first."""
    tau_above = _tau_above(dtau)
    return jnp.einsum("m,lmw->lw", w_q, src_up * jnp.exp(-tau_above[:, None] / mu))


# ---------------------------------------------------------------------------
# EAA: extended absorption approximation (eaa)
# ---------------------------------------------------------------------------

_SMALL_TAU = 1.0e-3


def _eaa_layer_coeffs(dtau_a: jnp.ndarray, mu) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Linear-in-tau layer transmission and source weights (Exo-FMS lw_AA_L).

    Returns ``T, psi_0, psi_u``; Taylor expansions are used at small slant
    absorption optical depth.
    """
    d = dtau_a / mu
    small = d < _SMALL_TAU
    d_s = jnp.where(small, 1.0, d)  # keeps the unused branch finite for grads
    T_exact = jnp.exp(-d_s)
    psi_0_exact = (d_s - (1.0 - T_exact)) / d_s
    psi_0_small = d * (0.5 + d * (-1.0 / 6.0 + d / 24.0))
    psi_u_small = d * (0.5 + d * (-1.0 / 3.0 + d / 8.0))
    psi_0 = jnp.where(small, psi_0_small, psi_0_exact)
    psi_u = jnp.where(small, psi_u_small, (1.0 - T_exact) - psi_0_exact)
    T = jnp.where(small, 1.0 - psi_u_small - psi_0_small, T_exact)
    return T, psi_0, psi_u


def solve_alpha_eaa(
    be_levels: jnp.ndarray,
    dtau_layers: jnp.ndarray,
    ssa: jnp.ndarray,
    g_phase: jnp.ndarray,
    be_internal: jnp.ndarray,
    return_layer_contrib: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Extended absorption approximation, linear in tau (Li 2002; Exo-FMS lw_AA_L).

    Inputs are bottom-first, ``be_levels`` (nlev, nwl) and the rest (nlay, nwl).
    Returns the TOA upward flux ``olr`` (nwl,) and a bottom-first layer
    contribution (nlay, nwl), zeros unless ``return_layer_contrib``.
    """
    nlay = dtau_layers.shape[0]
    be_levels = jnp.asarray(be_levels)[::-1]
    dtau = jnp.asarray(dtau_layers)[::-1]
    w_in = jnp.clip(jnp.asarray(ssa)[::-1], 0.0, 1.0)
    g_in = jnp.asarray(g_phase)[::-1]

    # EAA modified co-albedo; no delta scaling needed (invariant under a consistent delta transform).
    eps = jnp.sqrt(jnp.maximum((1.0 - w_in) * (1.0 - g_in * w_in), 0.0))
    dtau_a = eps * dtau

    w_q = jnp.asarray(_MU_WEIGHTS, dtype=be_levels.dtype)

    if not return_layer_contrib:
        # One bottom-up scan with the exact lower boundary I_up = I_down + B_int (net flux = F_int):
        #   I_top = U + (I_down_bot + B_int) * Q
        # U is the upward sweep started from zero; I_down_bot = sum_i S_down_i * prod_{j>i} T_j is
        # accumulated with Q = transmission of the layers already passed, and Q at the end is the
        # column transmission. Each step forms its layer's coefficients from (dtau_a, B_top, B_bot),
        # so no (nlay, nmu, nwl) array is stored (~3.4x less temporary memory than precomputing them).
        mu1 = jnp.asarray(_MU_NODES, dtype=be_levels.dtype)[:, None]          # (nmu, 1)

        def step(carry, x):
            I_dn, Q, U = carry
            d_i, B_top, B_bot = x                                              # (nwl,) each
            T_i, p0, pu = _eaa_layer_coeffs(d_i[None, :], mu1)                 # (nmu, nwl)
            S_dn = pu * B_top + p0 * B_bot
            S_up = p0 * B_top + pu * B_bot
            return (I_dn + S_dn * Q, Q * T_i, U * T_i + S_up), None

        z = jnp.zeros((mu1.shape[0], be_levels.shape[1]), dtype=be_levels.dtype)
        (I_dn, Q, U), _ = lax.scan(step, (z, jnp.ones_like(z), z),
                                   (dtau_a, be_levels[:-1], be_levels[1:]), reverse=True)
        olr = jnp.pi * (w_q @ (U + (I_dn + be_internal) * Q))
        return olr, jnp.zeros((nlay, be_levels.shape[1]), dtype=be_levels.dtype)

    # Contribution functions need every layer's upward source, so form the coefficients for all
    # layers at once: layer axis leads, angles are an inner batch axis: (nlay, nmu, nwl).
    mu = jnp.asarray(_MU_NODES, dtype=be_levels.dtype)[None, :, None]
    T, psi_0, psi_u = _eaa_layer_coeffs(dtau_a[:, None], mu)
    src_down = psi_u * be_levels[:-1, None] + psi_0 * be_levels[1:, None]
    src_up = psi_0 * be_levels[:-1, None] + psi_u * be_levels[1:, None]

    # Downward sweep (only its bottom value is needed), then the lower
    # boundary F_int = F_up - F_down, then the upward sweep to TOA.
    I_bot = _sweep(jnp.zeros_like(src_down[0]), T, src_down)
    olr = jnp.pi * (w_q @ _sweep(I_bot + be_internal, T, src_up, reverse=True))
    return olr, jnp.pi * _layer_contrib(w_q, src_up, dtau_a, mu)[::-1]


# ---------------------------------------------------------------------------
# Toon et al. (1989) two-stream source-function method (toon89)
# ---------------------------------------------------------------------------

def _dtridgl(af: jnp.ndarray, bf: jnp.ndarray, cf: jnp.ndarray, df: jnp.ndarray) -> jnp.ndarray:
    """Tridiagonal solve ``af x[i-1] + bf x[i] + cf x[i+1] = df`` (Exo-FMS dtridgl).

    Upward elimination then downward substitution; arrays are (l, nwl).
    """
    as_l = af[-1] / bf[-1]
    ds_l = df[-1] / bf[-1]

    def elim(carry, x):
        as_n, ds_n = carry
        a_i, b_i, c_i, d_i = x
        xi = 1.0 / (b_i - c_i * as_n)
        as_i = a_i * xi
        ds_i = (d_i - c_i * ds_n) * xi
        return (as_i, ds_i), (as_i, ds_i)

    _, (as_, ds) = lax.scan(elim, (as_l, ds_l), (af[:-1], bf[:-1], cf[:-1], df[:-1]), reverse=True)
    as_ = jnp.concatenate([as_, as_l[None]], axis=0)
    ds = jnp.concatenate([ds, ds_l[None]], axis=0)

    def subst(x_prev, x):
        x_i = x[1] - x[0] * x_prev
        return x_i, x_i

    _, xk = lax.scan(subst, ds[0], (as_[1:], ds[1:]))
    return jnp.concatenate([ds[:1], xk], axis=0)


def solve_toon89(
    be_levels: jnp.ndarray,
    dtau_layers: jnp.ndarray,
    ssa: jnp.ndarray,
    g_phase: jnp.ndarray,
    be_internal: jnp.ndarray,
    return_layer_contrib: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Toon et al. (1989) two-stream source-function method (Exo-FMS lw_Toon89).

    Inputs are bottom-first, ``be_levels`` (nlev, nwl) and the rest (nlay, nwl).
    Returns the TOA upward flux ``olr`` (nwl,) and a bottom-first layer
    contribution (nlay, nwl), zeros unless ``return_layer_contrib``.

    Lower boundary: a reflecting surface emitting the internal flux,
    ``F_up = F_down + pi * B_int``, so the bottom net flux equals ``F_int`` for the
    given ``T_int`` (as in ``eaa`` and ``dda``). This replaces Exo-FMS's black
    surface at the bottom-level temperature, which ignored ``be_internal``. The
    upward source-function sweep starts from the matching isotropic intensity
    ``F_down(bottom) / pi + B_int``; ``F_down(bottom)`` comes from the two-stream
    solution, so no extra sweep is needed.
    """
    nlay = dtau_layers.shape[0]
    be = jnp.asarray(be_levels)[::-1]
    dtau_in = jnp.asarray(dtau_layers)[::-1]
    w_in = jnp.asarray(ssa)[::-1]
    g_in = jnp.asarray(g_phase)[::-1]
    dtype = be.dtype
    ubari = 0.5
    twopi = 2.0 * jnp.pi

    # Delta-Eddington scaling
    w0 = (1.0 - g_in**2) * w_in / (1.0 - w_in * g_in**2)
    dtau = (1.0 - w_in * g_in**2) * dtau_in
    hg = g_in / (1.0 + g_in)

    alp = jnp.sqrt((1.0 - w0) / (1.0 - w0 * hg))
    lam = alp * (1.0 - w0 * hg) / ubari
    gam = (1.0 - alp) / (1.0 + alp)
    term = ubari / (1.0 - w0 * hg)

    # Isothermal layers at low optical depth, else linear in tau
    iso = dtau <= 1.0e-6
    dtau_s = jnp.where(iso, 1.0, dtau)
    B1 = jnp.where(iso, 0.0, (be[1:] - be[:-1]) / dtau_s)
    B0 = jnp.where(iso, 0.5 * (be[1:] + be[:-1]), be[:-1])

    # C+/C- at the top (Cpm1, Cmm1) and bottom (Cp, Cm) of each layer
    Cpm1 = B0 + B1 * term
    Cmm1 = B0 - B1 * term
    Cp = B0 + B1 * dtau + B1 * term
    Cm = B0 + B1 * dtau - B1 * term

    tautop = dtau[0] * jnp.exp(-1.0)
    Btop = (1.0 - jnp.exp(-tautop / ubari)) * be[0]
    B_int = jnp.broadcast_to(jnp.asarray(be_internal, dtype=dtype), be[0].shape)

    exptrm = jnp.minimum(lam * dtau, 35.0)
    Ep = jnp.exp(exptrm)
    Em = 1.0 / Ep
    E1 = Ep + gam * Em
    E2 = Ep - gam * Em
    E3 = gam * Ep + Em
    E4 = gam * Ep - Em

    # Tridiagonal system; rows interleave even/odd layer interfaces. Last row is the
    # lower boundary with surface reflectivity 1 and emission B_int (Toon et al. 1989,
    # A = e1 - R e3, B = e2 - R e4, D = S - C+ + R C-):  F_up = F_down + B_int (flux/pi units)
    gm1, gp1 = gam[1:] - 1.0, gam[1:] + 1.0
    A_e = (E1[:-1] + E3[:-1]) * gm1
    B_e = (E2[:-1] + E4[:-1]) * gm1
    C_e = 2.0 * (1.0 - gam[1:] ** 2)
    D_e = gm1 * (Cpm1[1:] - Cp[:-1]) + (1.0 - gam[1:]) * (Cm[:-1] - Cmm1[1:])
    A_o = 2.0 * (1.0 - gam[:-1] ** 2)
    B_o = (E1[:-1] - E3[:-1]) * gp1
    C_o = (E1[:-1] + E3[:-1]) * gm1
    D_o = E3[:-1] * (Cpm1[1:] - Cp[:-1]) + E1[:-1] * (Cm[:-1] - Cmm1[1:])

    def rows(first, even, odd, last):
        mid = jnp.stack([even, odd], axis=1).reshape(-1, even.shape[-1])
        return jnp.concatenate([first[None], mid, last[None]], axis=0)

    zero = jnp.zeros_like(be[0])
    Af = rows(zero, A_e, A_o, E1[-1] - E3[-1])
    Bf = rows(gam[0] + 1.0, B_e, B_o, E2[-1] - E4[-1])
    Cf = rows(gam[0] - 1.0, C_e, C_o, zero)
    Df = rows(Btop - Cmm1[0], D_e, D_o, B_int - Cp[-1] + Cm[-1])

    xkk = _dtridgl(Af, Bf, Cf, Df)
    # Two-stream downward flux (flux/pi units) at the bottom of the lowest layer
    F_down_bot = xkk[-2] * E3[-1] + xkk[-1] * E4[-1] + Cm[-1]
    xk1 = xkk[0::2] + xkk[1::2]
    xk2 = xkk[0::2] - xkk[1::2]
    xk2 = jnp.where(jnp.abs(xk2) < 1.0e-30 * jnp.abs(xkk[0::2]), 0.0, xk2)

    # Source-function coefficients; pure absorption below w0 = 1e-4
    scat = w0 > 1.0e-4
    fac = twopi * w0 / (1.0 + alp)
    g = jnp.where(scat, fac * xk1 * (1.0 + hg * alp), 0.0)
    h = jnp.where(scat, fac * xk2 * (1.0 - hg * alp), 0.0)
    xj = jnp.where(scat, fac * xk1 * (1.0 - hg * alp), 0.0)
    xk = jnp.where(scat, fac * xk2 * (1.0 + hg * alp), 0.0)
    b_corr = jnp.where(scat, B1 * (ubari * w0 * hg / (1.0 - w0 * hg)), 0.0)
    alpha1 = twopi * (B0 + b_corr)
    sigma1 = twopi * (B0 - b_corr)
    alpha2 = sigma2 = twopi * B1

    def _safe(x):
        # lam*mu = 1 is a removable singularity; avoid 0/0 at exactly that point
        return jnp.where(jnp.abs(x) > 1.0e-12, x, 1.0e-12)

    # Upward sweep only (OLR); the downward sweep does not feed back.
    # Layer axis leads, angles are an inner batch axis: (nlay, nmu, nwl).
    mu = jnp.asarray(_MU_NODES, dtype=dtype)[None, :, None]
    wuarr = 0.5 * jnp.asarray(_MU_WEIGHTS, dtype=dtype)
    c = lambda x: x[:, None]
    em2 = jnp.exp(-c(dtau) / mu)
    lp, lm = c(lam) * mu + 1.0, _safe(c(lam) * mu - 1.0)
    src_up = ((c(g) / lm) * (c(Ep) * em2 - 1.0) + (c(h) / lp) * (1.0 - c(Em) * em2)
              + c(alpha1) * (1.0 - em2) + c(alpha2) * (mu - (c(dtau) + mu) * em2))
    # Isotropic upward intensity leaving the reflecting, internally heated lower boundary
    I_bot = twopi * jnp.broadcast_to(F_down_bot + B_int, src_up[0].shape)
    olr = wuarr @ _sweep(I_bot, em2, src_up, reverse=True)

    if return_layer_contrib:
        return olr, _layer_contrib(wuarr, src_up, dtau, mu)[::-1]
    return olr, jnp.zeros((nlay, be.shape[1]), dtype=dtype)


# ---------------------------------------------------------------------------
# Four-stream discrete ordinates adding method (dda)
# ---------------------------------------------------------------------------

# Double-Gauss quadrature (Gauss-Legendre on [0,1]), sum(w) = 1; flux = 2 pi sum(w mu I)
_MU = (0.2113248654051871, 0.7886751345948129)
_W = (0.5, 0.5)
_NMOM = 4
_W_MAX = 1.0 - 1.0e-6
_DTAU_MIN = 1.0e-10
# float32 only: thinner layers are taken as isothermal in Eu - Ed, an O(dtau^2) term below round-off
_DTAU_SLOPE_F32 = 3.0e-4
# float32 only: slowest-mode optical depth above which the layer transmission uses its product form
_KTAU_THICK = 1.0


def _phase_products() -> Tuple[np.ndarray, np.ndarray]:
    """PP[l, i, j] = w_j (2l+1) P_l(mu_i) P_l(mu_j) / 2, and the opposite-hemisphere version."""
    mu, w = np.array(_MU), np.array(_W)
    P = np.stack([np.ones(2), mu, 0.5 * (3.0 * mu**2 - 1.0), 0.5 * (5.0 * mu**3 - 3.0 * mu)])
    c2l = 2.0 * np.arange(_NMOM) + 1.0
    PP = 0.5 * w[None, None, :] * c2l[:, None, None] * P[:, :, None] * P[:, None, :]
    return PP, PP * ((-1.0) ** np.arange(_NMOM))[:, None, None]  # P_l(-mu) = (-1)^l P_l(mu)


_PP_S, _PP_D = _phase_products()


# 2x2 algebra with each element its own array: M = (m00, m01, m10, m11), v = (v0, v1).
# Keeps every operation a large elementwise op that XLA fuses.
def _mm(A, B):
    return (A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
            A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3])


def _mv(A, v):
    return (A[0] * v[0] + A[1] * v[1], A[2] * v[0] + A[3] * v[1])


def _inv(A):
    rdet = 1.0 / (A[0] * A[3] - A[1] * A[2])
    return (A[3] * rdet, -A[1] * rdet, -A[2] * rdet, A[0] * rdet)


def _add(A, B):
    return tuple(a + b for a, b in zip(A, B))


def _sub(A, B):
    return tuple(a - b for a, b in zip(A, B))


def _phase_matrix(chi, PP):
    """Quadrature-weighted phase matrix sum_l chi_l PP[l, i, j] (Python floats keep the dtype of chi)."""
    return tuple(sum(chi[l] * float(PP[l, i, j]) for l in range(_NMOM)) for i in range(2) for j in range(2))


def _scale_cols(A, a, b):
    """A diag(a, b)"""
    return (A[0] * a, A[1] * b, A[2] * a, A[3] * b)


def _thick_T(Gm, Gp, e1, e2):
    """Layer transmission (Gm - Gp Gm^-1 Gp) E (Gm - Gp E Gm^-1 Gp E)^-1 of the decaying modes
    (Gm along, Gp against the direction of incidence), E = diag(e1, e2): exponentially small with E."""
    GG = _mm(_inv(Gm), Gp)
    GpE = _scale_cols(Gp, e1, e2)
    return _mm(_scale_cols(_sub(Gm, _mm(Gp, GG)), e1, e2),
               _inv(_sub(Gm, _mm(GpE, _scale_cols(GG, e1, e2)))))


def _layer_rt(dtau, w0, B_top, B_bot, chi):
    """Analytic 4-stream solution of each homogeneous layer (Exo-FMS layer_RT).

    Returns R, T (2x2), equal from either side, and the thermal sources Eu
    (emitted up at the top) and Ed (emitted down at the bottom), (2,).

    Written without differences of nearly equal numbers in thin layers. With the modes'
    X = Gp + Gm, Y = Gm - Gp, E = exp(-k dtau) and F = 1 - E (expm1):
      S1 = 1 - (R + T) = Y F (Gm + Gp E)^-1,   S2 = 1 + (R - T) = X F (Gm F + Y E)^-1
      Eu + Ed = (B_top + B_bot) S1 1,          Eu - Ed = dB (2 S2 d / dtau - 2 + S2 1)
    In float32, T of thick layers comes from its product form (:func:`_thick_T`), so that an opaque layer
    transmits nothing of the emission below it, and
      Eu = B_top (1 - R 1) - B_bot T 1 + dB S2 d / dtau  (Ed with B_top, B_bot swapped).
    """
    tiny = jnp.finfo(dtau.dtype).tiny
    thin = dtau <= _DTAU_MIN
    dtau = jnp.where(thin, 1.0, dtau)
    r0, r1 = 1.0 / _MU[0], 1.0 / _MU[1]
    Ws, Wd = _phase_matrix(chi, _PP_S), _phase_matrix(chi, _PP_D)
    al = ((1.0 - w0 * Ws[0]) * r0, -w0 * Ws[1] * r0, -w0 * Ws[2] * r1, (1.0 - w0 * Ws[3]) * r1)
    bt = (w0 * Wd[0] * r0, w0 * Wd[1] * r0, w0 * Wd[2] * r1, w0 * Wd[3] * r1)
    # mu dI+/dtau = alpha I+ - beta I-,  dI-/dtau = beta I+ - alpha I-
    amb, apb = _sub(al, bt), _add(al, bt)
    Q = _mm(apb, amb)
    tr = Q[0] + Q[3]
    det = Q[0] * Q[3] - Q[1] * Q[2]
    # Eigenvalues k^2 of Q; smaller root via det/lam1 to avoid cancellation
    lam1 = 0.5 * (tr + jnp.sqrt(jnp.maximum((Q[0] - Q[3]) ** 2 + 4.0 * Q[1] * Q[2], tiny)))
    k1 = jnp.sqrt(lam1)
    k2 = jnp.sqrt(jnp.maximum(det / lam1, tiny))

    # Mode vectors X (unit norm) and Y = (alpha - beta) X / k
    def mode(k):
        lam = k * k
        v1, v2 = (Q[1], lam - Q[0]), (lam - Q[3], Q[2])
        n1, n2 = v1[0]**2 + v1[1]**2, v2[0]**2 + v2[1]**2
        use1 = n1 >= n2
        s1, s2 = 1.0 / jnp.sqrt(jnp.maximum(n1, tiny)), 1.0 / jnp.sqrt(jnp.maximum(n2, tiny))
        X = (jnp.where(use1, v1[0] * s1, v2[0] * s2), jnp.where(use1, v1[1] * s1, v2[1] * s2))
        Y = _mv(amb, X)
        return X, (Y[0] / k, Y[1] / k)

    (x1, y1), (x2, y2) = mode(k1), mode(k2)
    # Columns are the modes; decaying modes I+ = Gp e^{-k tau}, I- = Gm e^{-k tau}
    X = (x1[0], x2[0], x1[1], x2[1])
    Y = (y1[0], y2[0], y1[1], y2[1])
    Gp = tuple(0.5 * (a - b) for a, b in zip(X, Y))
    Gm = tuple(0.5 * (a + b) for a, b in zip(X, Y))
    F1, F2 = -jnp.expm1(-k1 * dtau), -jnp.expm1(-k2 * dtau)
    col = _scale_cols
    E1, E2 = 1.0 - F1, 1.0 - F2
    S1 = _mm(col(Y, F1, F2), _inv(_add(Gm, col(Gp, E1, E2))))
    S2 = _mm(col(X, F1, F2), _inv(_add(col(Gm, F1, F2), col(Y, E1, E2))))
    I = (1.0, 0.0, 0.0, 1.0)
    R = tuple(0.5 * (b - a) for a, b in zip(S1, S2))
    T = tuple(i - 0.5 * (a + b) for i, a, b in zip(I, S1, S2))
    low = dtau.dtype == jnp.float32
    if low:
        thick = k2 * dtau > _KTAU_THICK
        T = tuple(jnp.where(thick, a, b) for a, b in zip(_thick_T(Gm, Gp, jnp.exp(-k1 * dtau), jnp.exp(-k2 * dtau)), T))

    # Thermal particular solution, B linear in tau: I+/- = B(tau) +/- d dB/dtau, (E - w (Ws - Wd)) d = mu
    Wm = _sub(Ws, Wd)
    d = _mv(_inv((1.0 - w0 * Wm[0], -w0 * Wm[1], -w0 * Wm[2], 1.0 - w0 * Wm[3])), _MU)
    S2d = _mv(S2, d)
    dB = B_bot - B_top
    if low:
        dB = jnp.where(dtau < _DTAU_SLOPE_F32, 0.0, dB)
    Eu, Ed = [], []
    for i in range(2):
        sum_o = (B_top + B_bot) * (S1[2 * i] + S1[2 * i + 1])
        dif_o = dB * (2.0 * (S2d[i] / dtau) - 2.0 + S2[2 * i] + S2[2 * i + 1])
        eu, ed = 0.5 * (sum_o + dif_o), 0.5 * (sum_o - dif_o)
        if low:
            r1, t1, sl = 1.0 - R[2 * i] - R[2 * i + 1], T[2 * i] + T[2 * i + 1], dB * (S2d[i] / dtau)
            eu = jnp.where(thick, B_top * r1 - B_bot * t1 + sl, eu)
            ed = jnp.where(thick, B_bot * r1 - B_top * t1 - sl, ed)
        Eu.append(eu)
        Ed.append(ed)
    # Optically negligible layers are transparent
    R = tuple(jnp.where(thin, 0.0, x) for x in R)
    T = tuple(jnp.where(thin, i, x) for i, x in zip(I, T))
    return (R, T, tuple(jnp.where(thin, 0.0, x) for x in Eu), tuple(jnp.where(thin, 0.0, x) for x in Ed))


def solve_dda(
    be_levels: jnp.ndarray,
    dtau_layers: jnp.ndarray,
    ssa: jnp.ndarray,
    g_phase: jnp.ndarray,
    be_internal: jnp.ndarray,
    return_layer_contrib: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Four-stream discrete ordinates adding method (Zhang et al. 2013; Exo-FMS lw_DDA).

    Inputs are bottom-first, ``be_levels`` (nlev, nwl) and the rest (nlay, nwl).
    Returns the TOA upward flux ``olr`` (nwl,) and a bottom-first layer
    contribution (nlay, nwl), zeros unless ``return_layer_contrib``.
    """
    be = jnp.asarray(be_levels)
    dtype = be.dtype
    dtau = jnp.asarray(dtau_layers, dtype=dtype)
    g = jnp.asarray(g_phase, dtype=dtype)
    w0 = jnp.clip(jnp.asarray(ssa, dtype=dtype), 0.0, _W_MAX)

    # Henyey-Greenstein moments g^l, delta-M scaled with the first truncated moment f = g^4
    f = (g * g) ** 2
    f = jnp.where((w0 > 0.0) & (f > 1.0e-12) & (f < 1.0 - 1.0e-12), f, 0.0)
    rf = 1.0 / (1.0 - f)
    chi = (jnp.ones_like(g), (g - f) * rf, (g * g - f) * rf, (g * g * g - f) * rf)
    dtau = (1.0 - w0 * f) * dtau
    w0 = w0 * (1.0 - f) / (1.0 - w0 * f)

    # Bottom-first: the top of layer k is level k + 1
    R, T, Eu, Ed = _layer_rt(dtau, w0, be[1:], be[:-1], chi)

    # Upward adding from the bottom; lower boundary I_up = I_down + B_int in every stream.
    # Rb: reflection of the slab below, Su: upward intensity it emits.
    def add(carry, x):
        Rb, Su = carry
        R_k, T_k, Eu_k, Ed_k = x
        I_RR = _mm(Rb, R_k)
        A = _mm(T_k, _inv((1.0 - I_RR[0], -I_RR[1], -I_RR[2], 1.0 - I_RR[3])))
        src = _add(Eu_k, _mv(A, _mv(Rb, Ed_k)))
        carry = (_add(R_k, _mm(A, _mm(Rb, T_k))), _add(src, _mv(A, Su)))
        return carry, ((A, src) if return_layer_contrib else None)

    one, zero = jnp.ones_like(be[0]), jnp.zeros_like(be[0])
    b_int = jnp.broadcast_to(jnp.asarray(be_internal, dtype=dtype), be[0].shape)
    (_, Su_top), per_layer = lax.scan(add, ((one, zero, zero, one), (b_int, b_int)), (R, T, Eu, Ed))

    # No incident intensity at the top, so I_up(TOA) = Su_top
    wmu = tuple(2.0 * np.pi * w * m for w, m in zip(_W, _MU))
    olr = wmu[0] * Su_top[0] + wmu[1] * Su_top[1]

    if not return_layer_contrib:
        return olr, jnp.zeros_like(dtau)

    # Each layer's emission carried to TOA through the composite transfer of the layers above
    def to_top(u, x):
        A_k, s_k = x
        return (u[0] * A_k[0] + u[1] * A_k[2], u[0] * A_k[1] + u[1] * A_k[3]), u[0] * s_k[0] + u[1] * s_k[1]

    _, layer_contrib = lax.scan(to_top, (wmu[0] * one, wmu[1] * one), per_layer, reverse=True)
    return olr, layer_contrib


# ---------------------------------------------------------------------------
# Adding-doubling (physics.em_scheme: adding_doubling / ad)
# ---------------------------------------------------------------------------
#
# Adding-doubling (matrix operator) method with multiple scattering: N Gauss-Legendre points per
# hemisphere (default 4, i.e. 8 streams), a Henyey-Greenstein phase function truncated at 2N Legendre
# moments with delta-M scaling, and a thermal source linear in optical depth. Each layer's reflection,
# transmission and thermal sources come from doubling a thin starting layer (Plass, Hansen & Kattawar
# 1973); layers are added from the bottom up. Lower boundary: I_up = I_down + B_int in every stream.
#
# Ported from AddingDoublingRT by Daniel Kitzmann (GPL-3; src_jax/doubling.py and batch_solver.py):
# the thin-layer start, the row-wise energy renormalisation and the doubling-count rule are his.
#
# Implementation: N x N matrices are held as N^2 wavelength arrays and all products and LU solves
# are unrolled (no matmul, which also avoids XLA ROCm GEMM failures); wavelengths are processed in
# blocks with a doubling count per (layer, block); doubling and adding run in one scan. The doubling
# loop has a fixed length, so the solver is differentiable (reverse mode with loop="cond").

_TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# Static tables: quadrature and Legendre products
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _ad_quadrature(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1], ascending; sum(w) = 1, sum(w mu) = 1/2."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


@lru_cache(maxsize=None)
def _ad_phase_tables(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """PP[l, i, j] = (2l+1) P_l(mu_i) P_l(mu_j) / (2 pi) for l < 2n, and the
    opposite-hemisphere version (P_l(-mu) = (-1)^l P_l(mu))."""
    mu, _ = _ad_quadrature(n)
    L = 2 * n
    P = np.zeros((L, n))
    P[0] = 1.0
    if L > 1:
        P[1] = mu
    for l in range(2, L):
        P[l] = ((2 * l - 1) * mu * P[l - 1] - (l - 1) * P[l - 2]) / l
    PP = (2.0 * np.arange(L) + 1.0)[:, None, None] * P[:, :, None] * P[:, None, :] / _TWO_PI
    return PP, PP * ((-1.0) ** np.arange(L))[:, None, None]


# ---------------------------------------------------------------------------
# Unrolled N x N algebra on lists of arrays: M[i][j] and v[i] are wavelength arrays
# ---------------------------------------------------------------------------

Mat = List[List[jnp.ndarray]]
Vec = List[jnp.ndarray]


def _ad_mm(A: Mat, B: Mat) -> Mat:
    n = len(A)
    return [[sum(A[i][p] * B[p][j] for p in range(n)) for j in range(n)] for i in range(n)]


def _ad_mv(A: Mat, v: Vec) -> Vec:
    n = len(A)
    return [sum(A[i][p] * v[p] for p in range(n)) for i in range(n)]


def _ad_madd(A: Mat, B: Mat) -> Mat:
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def _ad_i_minus(A: Mat) -> Mat:
    n = len(A)
    return [[(1.0 if i == j else 0.0) - A[i][j] for j in range(n)] for i in range(n)]


def _ad_lu(A: Mat):
    """No-pivot Doolittle factorisation A = L U; returns (L multipliers, U, 1/diag(U))."""
    n = len(A)
    U = [row[:] for row in A]
    L = [[None] * n for _ in range(n)]
    for k in range(n):
        rp = 1.0 / U[k][k]
        for i in range(k + 1, n):
            L[i][k] = U[i][k] * rp
            for j in range(k + 1, n):
                U[i][j] = U[i][j] - L[i][k] * U[k][j]
    return L, U, [1.0 / U[k][k] for k in range(n)]


def _ad_right_solve(A: Mat, B: Mat) -> Mat:
    """X with X A = B (X = B A^-1), one LU of A for all rows of B."""
    L, U, rd = _ad_lu(A)
    n = len(A)
    X = []
    for b in B:
        w = [None] * n
        for j in range(n):                       # w U = b
            s = b[j]
            for i in range(j):
                s = s - w[i] * U[i][j]
            w[j] = s * rd[j]
        x = [None] * n
        for j in reversed(range(n)):             # x L = w
            s = w[j]
            for i in range(j + 1, n):
                s = s - x[i] * L[i][j]
            x[j] = s
        X.append(x)
    return X


def _ad_renormalize(R: Mat, T: Mat, y: Vec):
    """Rescale the rows of R and T so that sum_j (R + T)_ij + y_i = 1 (energy closure)."""
    Rn, Tn = [], []
    for i in range(len(R)):
        rows = sum(R[i]) + sum(T[i])
        ok = rows > 1e-6
        f = jnp.where(ok, jnp.maximum(1.0 - y[i], 0.0) / jnp.where(ok, rows, 1.0), 1.0)
        Rn.append([f * r for r in R[i]])
        Tn.append([f * t for t in T[i]])
    return Rn, Tn


# ---------------------------------------------------------------------------
# Doubling of one layer (batched over a wavelength block)
# ---------------------------------------------------------------------------

def _ad_phi(u):
    """expm1(u) / u with phi(0) = 1."""
    small = jnp.abs(u) < 1e-6
    safe = jnp.where(small, 1.0, u)
    return jnp.where(small, 1.0 + 0.5 * u, jnp.expm1(safe) / safe)


def _ad_path_integral(tau0, d: float, e_i, e_j):
    """int_0^tau0 exp(-(tau0-t)/mu_i) exp(-t/mu_j) dt = (e_j - e_i)/d, d = 1/mu_i - 1/mu_j."""
    u = tau0 * d
    small = jnp.abs(u) < 1.0
    return jnp.where(small, tau0 * e_i * _ad_phi(jnp.where(small, u, 0.0)),
                     (e_j - e_i) / (d if d != 0.0 else 1.0))


def _ad_doubling_start(tau0, omega, Spp: Mat, Spm: Mat, mu: np.ndarray):
    """Thin-layer start (AD ``doubling_start``, thermal part): exact extinction and single
    scattering, Taylor double scattering, Kirchhoff-consistent thermal source y, z."""
    n = len(mu)
    inv_mu = 1.0 / mu
    x = [tau0 * inv_mu[i] for i in range(n)]
    e = [jnp.exp(-xi) for xi in x]
    a = [-jnp.expm1(-xi) for xi in x]
    h = 0.5 * tau0 * tau0
    SS_T = _ad_madd(_ad_mm(Spp, Spp), _ad_mm(Spm, Spm))
    SS_R = _ad_madd(_ad_mm(Spp, Spm), _ad_mm(Spm, Spp))
    # int_T and int_R are symmetric in (i, j): evaluate each pair once
    int_T = [[None] * n for _ in range(n)]
    int_R = [[None] * n for _ in range(n)]
    for i in range(n):
        int_T[i][i] = tau0 * e[i]
        for j in range(i, n):
            int_R[i][j] = int_R[j][i] = tau0 * _ad_phi(-tau0 * (inv_mu[i] + inv_mu[j]))
            if j > i:
                int_T[i][j] = int_T[j][i] = _ad_path_integral(tau0, inv_mu[i] - inv_mu[j], e[i], e[j])
    T = [[(e[i] if i == j else 0.0) + Spp[i][j] * int_T[i][j] + h * SS_T[i][j] for j in range(n)] for i in range(n)]
    R = [[Spm[i][j] * int_R[i][j] + h * SS_R[i][j] for j in range(n)] for i in range(n)]
    om = 1.0 - omega
    small_x = 1e-3 if tau0.dtype == jnp.float64 else 3e-2
    y, z = [], []
    for i in range(n):
        d2 = sum((Spp[i][k] + Spm[i][k]) * inv_mu[k] for k in range(n))
        y.append(om * (a[i] + h * d2))
        xi = x[i]
        series = mu[i] * xi ** 3 * (-1.0 / 12.0 + xi * (1.0 / 24.0 - xi / 80.0))
        direct = mu[i] * a[i] - 0.5 * tau0 * (1.0 + e[i])
        z.append(om * jnp.where(xi < small_x, series, direct))
    R, T = _ad_renormalize(R, T, y)
    return R, T, y, z


def _ad_doubling_step(c):
    R, T, y, z, g = c
    TG = _ad_right_solve(_ad_i_minus(_ad_mm(R, R)), T)            # T (I - R^2)^-1
    TGR = _ad_mm(TG, R)
    R_new = _ad_madd(R, _ad_mm(TGR, T))
    T_new = _ad_mm(TG, T)
    zpgy = [zi + g * yi for zi, yi in zip(z, y)]
    a, b = _ad_mv(TG, zpgy), _ad_mv(TGR, zpgy)
    tg_y, tgr_y = _ad_mv(TG, y), _ad_mv(TGR, y)
    z_new = [ai - bi + zi - g * yi for ai, bi, zi, yi in zip(a, b, z, y)]
    y_new = [p + q + yi for p, q, yi in zip(tg_y, tgr_y, y)]
    R_new, T_new = _ad_renormalize(R_new, T_new, y_new)
    return R_new, T_new, y_new, z_new, 2.0 * g


def _ad_transpose(A: Mat) -> Mat:
    return [list(r) for r in zip(*A)]


def _ad_left_solve(A: Mat, B: Mat) -> Mat:
    """X with A X = B (X = A^-1 B), via (X^T) A^T = B^T."""
    return _ad_transpose(_ad_right_solve(_ad_transpose(A), _ad_transpose(B)))


def _ad_scale(s, A: Mat) -> Mat:
    return [[s * a for a in r] for r in A]


def _ad_series_start(tau0, Spp: Mat, Spm: Mat, mu: np.ndarray, n_terms: int):
    """Exact R, T of a homogeneous slab of thickness tau0 <~ mu_min (no thermal source).

    With alpha = D - S++, beta = S+-, P = alpha + beta and Q = alpha - beta, U = I+ + I- and
    V = I+ - I- obey U' = P V, V' = Q U, so the propagator involves only even powers of
    Z = tau0^2 P Q: g(Z) = sum Z^k / (2k+1)!, h(Z) = sum Z^k / (2k+2)! (Horner). The spectral
    radius of Z is <= (tau0 / mu_min)^2 <= 1, where n_terms = 6 reaches float64 round-off.
    R is formed from an O(tau0) numerator, so thin slabs lose no precision to cancellation.
    """
    from math import factorial
    n = len(mu)
    inv_mu = 1.0 / mu
    alpha = [[(inv_mu[i] if i == j else 0.0) - Spp[i][j] for j in range(n)] for i in range(n)]
    P = _ad_madd(alpha, Spm)
    Q = [[alpha[i][j] - Spm[i][j] for j in range(n)] for i in range(n)]
    t2 = tau0 * tau0
    PQ = _ad_mm(P, Q)
    Z = _ad_scale(t2, PQ)

    # Paterson-Stockmeyer: powers Z^1..Z^s once, then Horner in Z^s over chunks of s coefficients
    s = max(1, int(np.ceil(np.sqrt(n_terms))))
    pw = [None, Z]
    for _ in range(2, s + 1):
        pw.append(_ad_mm(pw[-1], Z))

    def series(off):
        cs = [1.0 / factorial(2 * k + off) for k in range(n_terms)]
        chunks = [cs[i:i + s] for i in range(0, n_terms, s)]

        def comb(ch):          # sum_m ch[m] Z^m, m < s
            return [[(ch[0] if i == j else 0.0) + sum(ch[m] * pw[m][i][j] for m in range(1, len(ch)))
                     for j in range(n)] for i in range(n)]
        S = comb(chunks[-1])
        for ch in reversed(chunks[:-1]):
            S = _ad_madd(comb(ch), _ad_mm(pw[s], S))
        return S

    gZ, hZ = series(1), series(2)
    Qh = _ad_mm(Q, hZ)
    QhP = _ad_mm(Qh, P)
    Cu = _ad_madd(_ad_mm(Z, hZ), [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])
    Su = _ad_scale(tau0, _ad_mm(gZ, P))
    Sv = _ad_scale(tau0, _ad_mm(Q, gZ))
    Cv = [[(1.0 if i == j else 0.0) + t2 * QhP[i][j] for j in range(n)] for i in range(n)]
    PQh = _ad_mm(PQ, hZ)
    num = [[-(t2 * (PQh[i][j] - QhP[i][j]) + Sv[i][j] - Su[i][j]) for j in range(n)] for i in range(n)]
    M = _ad_madd(_ad_madd(Cu, Su), _ad_madd(Sv, Cv))
    R = _ad_left_solve(M, num)
    CS = _ad_madd(Cu, Su)
    CSR = _ad_mm(CS, R)
    T = [[Cu[i][j] - Su[i][j] + CSR[i][j] for j in range(n)] for i in range(n)]
    return R, T, P


def _ad_doubling_step_rt(R: Mat, T: Mat):
    """One doubling of R and T only (sources come from the particular solution afterwards)."""
    TG = _ad_right_solve(_ad_i_minus(_ad_mm(R, R)), T)            # T (I - R^2)^-1
    return _ad_madd(R, _ad_mm(_ad_mm(TG, R), T)), _ad_mm(TG, T)


def _ad_thermal_sources(R: Mat, T: Mat, P: Mat, tau, n: int):
    """Exact y, z for a source linear in tau, from the particular solution I+-_p = B(tau) 1 +- B_d c,
    c = P^-1 1 (c = mu without scattering), with the Kirchhoff-consistent source (alpha - beta) 1 B:
    s_up = Ip+(0) - R Ip-(0) - T Ip+(tau) = y B_bar + z B_d,  s_dn = y B_bar - z B_d."""
    one = jnp.ones_like(tau)
    c = _ad_left_solve(P, [[one] for _ in range(n)])
    c = [ci[0] for ci in c]
    rR = [sum(R[i]) for i in range(n)]
    rT = [sum(T[i]) for i in range(n)]
    Rc, Tc = _ad_mv(R, c), _ad_mv(T, c)
    y = [1.0 - rR[i] - rT[i] for i in range(n)]
    z = [c[i] + Rc[i] - Tc[i] - 0.5 * tau * (1.0 - rR[i] + rT[i]) for i in range(n)]
    return y, z


def _ad_doubling_count(tau, omega, mu_min: float, f64: bool, weak_floor: bool = True, extra: int = 0):
    """Per-element doubling count (AD rule: float64 CPU or float32 CUDA). Elements without
    scattering get 1: the start is exact there for any tau0. ``weak_floor=False`` drops the
    log2(tau) + ipow0 floor for omega < 0.01, keeping only the omega-scaled start-error bound."""
    scat = (omega > 0.0) & (tau > 0.0)
    tau_s = jnp.where(scat, tau, 1.0)
    w_s = jnp.maximum(omega, 1e-8)
    log2tau = jnp.floor(jnp.log2(tau_s))
    if f64:
        ipow0 = jnp.where(omega < 0.01, 4, jnp.where(omega < 0.1, 10, 16))
        n_ext = jnp.ceil(jnp.log2(tau_s / mu_min) + 0.5 * jnp.log2(w_s) + 7.6)
    else:
        ipow0 = jnp.where(omega < 0.01, 2, jnp.where(omega < 0.1, 8, 12))
        n_ext = jnp.minimum(jnp.ceil(jnp.log2(tau_s / mu_min) + 0.5 * jnp.log2(w_s) + 6.6), log2tau + 12)
    floor = log2tau + ipow0
    if not weak_floor:
        floor = jnp.where(omega < 0.01, 1, floor)
    nn = jnp.maximum(1, jnp.maximum(floor, n_ext)) + extra
    return jnp.where(scat, nn, 1).astype(jnp.int32)


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def _ad_solve_block(be, dtau, w0, g, b_int, *, n_quad, max_doublings, lambertian, contrib,
                 thick_cap, weak_floor, extra_doublings, series_start=True, use_series=True, loop="mask"):
    """Adding-doubling for one wavelength block: be (nlev, nb), dtau/w0/g (nlay, nb), b_int (nb,)."""
    dtype = be.dtype
    f64 = dtype == jnp.float64
    n = n_quad
    L = 2 * n
    mu, wt = _ad_quadrature(n)
    PP, PPd = _ad_phase_tables(n)

    # Henyey-Greenstein moments g^l, l < L, delta-M scaled with f = g^L (AD: chi[2N])
    f = g ** L
    f = jnp.where((w0 > 0.0) & (f > 1e-12) & (f < 1.0 - 1e-12), f, 0.0)
    w0f = w0 * f
    dtau = (1.0 - w0f) * dtau
    w0 = jnp.where(f > 0.0, w0 * (1.0 - f) / (1.0 - w0f), w0)

    # Thick-layer cap: double only up to tau_cap, beyond which T < exp(-40) (slowest mode:
    # 1/mu_max without scattering, half the two-stream diffusion rate with it). The layer is
    # then opaque, R and y have converged and the source slope is shifted analytically.
    if thick_cap:
        chi1 = (g - f) / (1.0 - f)
        k_diff = jnp.sqrt(3.0 * jnp.maximum(1.0 - w0, 0.0) * jnp.maximum(1.0 - w0 * chi1, 0.0))
        k_slow = jnp.minimum(0.5 * k_diff, 1.0 / float(mu[-1]))
        tau_cap = 40.0 / jnp.maximum(k_slow, 1e-30)
        tau_d = jnp.minimum(dtau, tau_cap)
    else:
        tau_d = dtau

    if series_start:
        # Exact series start valid for tau0 <= mu_min: per-element count ceil(log2(tau / mu_min)).
        # Elements with negligible scattering (omega tau <= 1e-10) take the exact no-scattering
        # solution and do not count towards the layer's loop length.
        # Each element takes whichever start needs fewer doublings (AD's Taylor start is cheaper
        # and suffices for weakly scattering elements); the layer then doubles max(nn) times for
        # all elements, since a thinner start only makes either start more accurate.
        tau_sg, w_sg = lax.stop_gradient(tau_d), lax.stop_gradient(w0)
        scat = w_sg * tau_sg > 1e-10
        nn_ser = jnp.clip(jnp.ceil(jnp.log2(jnp.where(scat, tau_sg, 1.0) / float(mu[0]))), 0, None).astype(jnp.int32)
        nn_tay = _ad_doubling_count(tau_sg, w_sg, float(mu[0]), f64, weak_floor, 0)
        use_ser = scat & (nn_ser < nn_tay) & use_series
        nn_el = jnp.where(scat, jnp.where(use_ser, nn_ser, nn_tay) + extra_doublings, 0)
        nn_lay = jnp.minimum(jnp.max(nn_el, axis=1), max_doublings)
    else:
        # One doubling count per (layer, block); more doublings only shrink the start error
        nn_el = _ad_doubling_count(lax.stop_gradient(tau_d), lax.stop_gradient(w0), float(mu[0]), f64,
                                weak_floor, extra_doublings)
        nn_lay = jnp.minimum(jnp.max(nn_el, axis=1), max_doublings)
    n_terms = 6 if f64 else 4

    def scattering_matrices(w0_l, g_l, f_l):
        rf = 1.0 / (1.0 - f_l)
        chi = [jnp.ones_like(g_l)] + [(g_l ** l - f_l) * rf for l in range(1, L)]   # integer powers
        Ppp = [[sum(chi[l] * PP[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Ppm = [[sum(chi[l] * PPd[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Spp, Spm = [[None] * n for _ in range(n)], [[None] * n for _ in range(n)]
        for j in range(n):                                   # Hansen normalisation per column
            col = sum((Ppp[i][j] + Ppm[i][j]) * wt[i] for i in range(n))
            cj = _TWO_PI * w0_l * wt[j] * jnp.where(col > 0.0, 1.0 / (_TWO_PI * jnp.where(col > 0.0, col, 1.0)), 1.0)
            for i in range(n):
                Spp[i][j] = cj * Ppp[i][j] / mu[i]
                Spm[i][j] = cj * Ppm[i][j] / mu[i]
        return Spp, Spm

    def layer_rt_series(dtau_l, tau_d_l, w0_l, g_l, f_l, B_top, B_bot, nn_lay_l, use_ser_l):
        Spp, Spm = scattering_matrices(w0_l, g_l, f_l)
        sc = w0_l * tau_d_l > 1e-10
        tau0 = tau_d_l / jnp.exp2(nn_lay_l.astype(dtype))
        R, T, _, _ = _ad_doubling_start(tau0, w0_l, Spp, Spm, mu)

        def with_series(RT):
            t0 = jnp.where(use_ser_l, tau0, jnp.minimum(tau0, float(mu[0])))   # keep unused lanes finite
            Rs, Ts, _ = _ad_series_start(t0, Spp, Spm, mu, n_terms)
            pick = lambda A, B: [[jnp.where(use_ser_l, a, b) for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]
            return pick(Rs, RT[0]), pick(Ts, RT[1])

        R, T = lax.cond(jnp.any(use_ser_l), with_series, lambda RT: RT, (R, T))
        P = [[(1.0 / mu[i] if i == j else 0.0) - Spp[i][j] + Spm[i][j] for j in range(n)] for i in range(n)]

        if loop == "while":        # trip count = this layer's count (not reverse-differentiable)
            R, T = lax.fori_loop(0, nn_lay_l, lambda k, c: _ad_doubling_step_rt(*c), (R, T))
        elif loop == "mask":       # fixed length, no conditional: steps past the count are masked
            def body(k, c):
                Rn, Tn = _ad_doubling_step_rt(*c)
                m = k < nn_lay_l
                return ([[jnp.where(m, a, b) for a, b in zip(ra, rb)] for ra, rb in zip(Rn, c[0])],
                        [[jnp.where(m, a, b) for a, b in zip(ra, rb)] for ra, rb in zip(Tn, c[1])])
            R, T = lax.fori_loop(0, max_doublings, body, (R, T))
        else:                      # fixed length with a conditional per step
            def body(k, c):
                return lax.cond(k < nn_lay_l, lambda c: _ad_doubling_step_rt(*c), lambda c: c, c)
            R, T = lax.fori_loop(0, max_doublings, body, (R, T))
        capped = tau_d_l < dtau_l
        T = [[jnp.where(capped, 0.0, t) for t in row] for row in T]
        y, z = _ad_thermal_sources(R, T, P, dtau_l, n)

        # Exact no-scattering layer (R = 0, T = diag(exp(-tau/mu)), AD's thin-layer z series)
        e = [jnp.exp(-dtau_l / mu[i]) for i in range(n)]
        zero = jnp.zeros_like(dtau_l)
        R = [[jnp.where(sc, R[i][j], zero) for j in range(n)] for i in range(n)]
        T = [[jnp.where(sc, T[i][j], jnp.where(capped, zero, e[i]) if i == j else zero) for j in range(n)]
             for i in range(n)]
        small_x = 1e-3 if f64 else 3e-2
        for i in range(n):
            xi = dtau_l / mu[i]
            a = -jnp.expm1(-xi)
            series = mu[i] * xi ** 3 * (-1.0 / 12.0 + xi * (1.0 / 24.0 - xi / 80.0))
            z0 = jnp.where(xi < small_x, series, mu[i] * a - 0.5 * dtau_l * (1.0 + e[i]))
            y[i] = jnp.where(sc, y[i], a)
            z[i] = jnp.where(sc, z[i], z0)

        B_bar = 0.5 * (B_top + B_bot)
        B_d = jnp.where(dtau_l > 0.0, (B_bot - B_top) / jnp.where(dtau_l > 0.0, dtau_l, 1.0), 0.0)
        Eu = [yi * B_bar + zi * B_d for yi, zi in zip(y, z)]
        Ed = [yi * B_bar - zi * B_d for yi, zi in zip(y, z)]
        return R, T, Eu, Ed

    def layer_rt(dtau_l, tau_d_l, w0_l, g_l, f_l, B_top, B_bot, nn_l):
        rf = 1.0 / (1.0 - f_l)
        chi = [jnp.ones_like(g_l)] + [(g_l ** l - f_l) * rf for l in range(1, L)]   # integer powers
        Ppp = [[sum(chi[l] * PP[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Ppm = [[sum(chi[l] * PPd[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Spp, Spm = [[None] * n for _ in range(n)], [[None] * n for _ in range(n)]
        for j in range(n):                                   # Hansen normalisation per column
            col = sum((Ppp[i][j] + Ppm[i][j]) * wt[i] for i in range(n))
            cj = _TWO_PI * w0_l * wt[j] * jnp.where(col > 0.0, 1.0 / (_TWO_PI * jnp.where(col > 0.0, col, 1.0)), 1.0)
            for i in range(n):
                Spp[i][j] = cj * Ppp[i][j] / mu[i]
                Spm[i][j] = cj * Ppm[i][j] / mu[i]

        tau0 = tau_d_l / jnp.exp2(nn_l.astype(dtype))
        R, T, y, z = _ad_doubling_start(tau0, w0_l, Spp, Spm, mu)

        def body(k, c):
            return lax.cond(k < nn_l, _ad_doubling_step, lambda c: c, c)

        R, T, y, z, _ = lax.fori_loop(0, max_doublings, body, (R, T, y, z, 0.5 * tau0))
        # Capped (opaque) layers: T = 0, and s = y B_bar +/- z B_d needs y tau/2 + z fixed
        capped = tau_d_l < dtau_l
        T = [[jnp.where(capped, 0.0, t) for t in row] for row in T]
        z = [jnp.where(capped, zi + 0.5 * yi * (tau_d_l - dtau_l), zi) for zi, yi in zip(z, y)]

        B_bar = 0.5 * (B_top + B_bot)
        B_d = jnp.where(dtau_l > 0.0, (B_bot - B_top) / jnp.where(dtau_l > 0.0, dtau_l, 1.0), 0.0)
        Eu = [yi * B_bar + zi * B_d for yi, zi in zip(y, z)]
        Ed = [yi * B_bar - zi * B_d for yi, zi in zip(y, z)]
        return R, T, Eu, Ed

    @jax.checkpoint
    def add_layer(carry, x):
        """Put layer x on top of the slab below: Rb its reflection, Su its upward emission."""
        Rb, Su = carry
        R, T, Eu, Ed = layer_rt_series(*x) if series_start else layer_rt(*x)
        A = _ad_right_solve(_ad_i_minus(_ad_mm(Rb, R)), T)             # T (I - Rb R)^-1
        src = [e + a for e, a in zip(Eu, _ad_mv(A, _ad_mv(Rb, Ed)))]
        carry = (_ad_madd(R, _ad_mm(A, _ad_mm(Rb, T))), [s + a for s, a in zip(src, _ad_mv(A, Su))])
        return carry, ((A, src) if contrib else None)

    zero, one = jnp.zeros_like(b_int), jnp.ones_like(b_int)
    if lambertian:      # albedo-1 Lambertian reflector (only for validation against AD)
        Rb0 = [[2.0 * mu[j] * wt[j] * one for j in range(n)] for _ in range(n)]
    else:               # I_up = I_down + B_int in every stream (dda, Exo-FMS lw_AD)
        Rb0 = [[one if i == j else zero for j in range(n)] for i in range(n)]
    Su0 = [b_int for _ in range(n)]

    # Bottom-first: layer k spans level k (bottom) to level k + 1 (top)
    xs = (dtau, tau_d, w0, g, f, be[1:], be[:-1], nn_lay) + ((use_ser,) if series_start else ())
    (_, Su_top), per_layer = lax.scan(add_layer, (Rb0, Su0), xs)

    wmu = [_TWO_PI * wt[i] * mu[i] for i in range(n)]
    olr = sum(wmu[i] * Su_top[i] for i in range(n))
    if not contrib:
        return olr, None

    # Each layer's emission carried to TOA through the composite transfer of the layers above
    def to_top(u, x):
        A_k, s_k = x
        return [sum(u[i] * A_k[i][j] for i in range(n)) for j in range(n)], sum(u[i] * s_k[i] for i in range(n))

    _, layer_contrib = lax.scan(to_top, [w * one for w in wmu], per_layer, reverse=True)
    return olr, layer_contrib


def solve_adding_doubling(
    be_levels: jnp.ndarray,
    dtau_layers: jnp.ndarray,
    ssa: jnp.ndarray,
    g_phase: jnp.ndarray,
    be_internal: jnp.ndarray,
    return_layer_contrib: bool = False,
    *,
    n_quad: int = 4,
    max_doublings: Optional[int] = None,
    wl_block: int = 128,
    lambertian_bottom: bool = False,
    thick_cap: bool = True,
    weak_floor: bool = False,
    extra_doublings: int = 0,
    series_start: bool = True,
    loop: Optional[str] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Adding-doubling emission solver.

    Inputs are bottom-first, ``be_levels`` (nlev, nwl) and ``dtau_layers``, ``ssa``,
    ``g_phase`` (nlay, nwl); ``be_internal`` (nwl,). Returns the TOA upward flux
    ``olr`` (nwl,) and a bottom-first layer contribution (nlay, nwl), zeros unless
    ``return_layer_contrib``.

    ``n_quad``: Gauss-Legendre points per hemisphere (2 n_quad streams); the phase function
    keeps 2 n_quad Legendre moments. ``max_doublings`` caps the doubling count (layers
    needing more start from a thicker initial layer). ``wl_block``: wavelengths per block.
    ``lambertian_bottom``: albedo-1 Lambertian lower boundary instead of the per-stream
    reflector (for validation against AddingDoublingRT).
    ``series_start``: exact series start (doubling count ceil(log2(tau / mu_min))) and exact
    thermal sources from the particular solution; False restores AD's Taylor start and the
    doubled sources (the original port).
    ``max_doublings`` defaults to 24 with the series start (enough for omega ~ 1 layers to
    tau ~ 1e6) and 40 without.
    ``loop`` (series start only): "while" each layer's own count (GPU default, fastest; not
    reverse-differentiable); "cond" fixed length with a conditional per step (CPU default: each
    wavelength block skips the steps it does not need; slow on GPU); "mask" fixed length
    ``max_doublings`` with masked steps. "cond" and "mask" are differentiable; use the CPU for
    gradients of this solver.
    """
    if max_doublings is None:
        max_doublings = 24 if series_start else 40
    be = jnp.asarray(be_levels)
    dtype = be.dtype
    dtau = jnp.asarray(dtau_layers, dtype=dtype)
    g = jnp.asarray(g_phase, dtype=dtype)
    w0 = jnp.clip(jnp.asarray(ssa, dtype=dtype), 0.0, 1.0)
    nlay, nwl = dtau.shape
    b_int = jnp.broadcast_to(jnp.asarray(be_internal, dtype=dtype), (nwl,))
    contrib = bool(return_layer_contrib)

    # CPU: wavelength blocks of wl_block (cache-sized), spread over the CPU devices when
    # there are several (runtime.threads with em_scheme adding_doubling). GPU: one batch.
    on_cpu = jax.default_backend() == "cpu"
    if loop is None:
        loop = "cond" if on_cpu else "while"
    ndev = jax.local_device_count() if on_cpu else 1
    nb = int(min(wl_block, -(-nwl // ndev))) if (on_cpu and wl_block) else -(-nwl // ndev)
    nblk = -(-nwl // (nb * ndev))
    pad = nblk * nb * ndev - nwl

    run = partial(_ad_solve_block, n_quad=int(n_quad), max_doublings=int(max_doublings),
                  lambertian=bool(lambertian_bottom), contrib=contrib, thick_cap=bool(thick_cap),
                  weak_floor=bool(weak_floor), extra_doublings=int(extra_doublings),
                  series_start=bool(series_start), loop=str(loop))

    def solve_local(be, dtau, w0, g, b_int):
        """Blocks of the local wavelength slice: (..., nwl_local) -> (nblk, ..., nb)."""
        def blocks(x):
            return jnp.moveaxis(x.reshape(x.shape[:-1] + (-1, nb)), -2, 0)
        olr, cf = lax.map(lambda a: run(*a), (blocks(be), blocks(dtau), blocks(w0), blocks(g), blocks(b_int)))
        olr = olr.reshape(-1)
        cf = jnp.moveaxis(cf, 0, 1).reshape(nlay, -1) if contrib else jnp.zeros((nlay, olr.shape[0]), dtype)
        return olr, cf

    def padded(x):     # padding is transparent (dtau = 0)
        return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])

    args = tuple(padded(x) for x in (be, dtau, w0, g, b_int))
    if ndev > 1:
        from jax.sharding import Mesh, PartitionSpec as P
        from jax.experimental.shard_map import shard_map
        mesh = Mesh(np.array(jax.local_devices()), ("wl",))
        wl2, wl1 = P(None, "wl"), P("wl")
        solve_local = shard_map(solve_local, mesh=mesh, in_specs=(wl2, wl2, wl2, wl2, wl1),
                                out_specs=(wl1, wl2), check_rep=False)
    olr, cf = solve_local(*args)
    return olr[:nwl], cf[:, :nwl]


def make_adding_doubling_solver(n_quad: int = 4, max_doublings: Optional[int] = None, wl_block: int = 128,
                                series_start: bool = True, loop: Optional[str] = None):
    """``solve_adding_doubling`` with fixed options, in the common emission-solver signature."""
    return partial(solve_adding_doubling, n_quad=int(n_quad), max_doublings=max_doublings,
                   wl_block=int(wl_block), series_start=bool(series_start), loop=loop)


# ---------------------------------------------------------------------------
# Four-stream spherical harmonics (physics.em_scheme: sh4)
# ---------------------------------------------------------------------------
#
# Four-stream spherical harmonics with source-function fluxes (SH4 of Rooney et al. 2024, from
# PICASO; JAX port of Exo-FMS lw_SH4_mod.f90). Henyey-Greenstein phase function delta-M scaled with
# f = g^4; Planck function linear in tau. Two eigenvalue pairs per layer, with decaying and growing
# modes scaled at opposite layer edges (Stamnes & Conklin 1984). The mode coefficients come from the
# delta-4SDA layer operators (Wu et al. 2016) by adding (method="adding", default) or from the 4 x 4
# block-tridiagonal system (method="thomas"). Fluxes use the source-function technique on 4
# Gauss-Jacobi-5 angles (Hogan 2024). Boundaries: cold space at the top (top_iso=True adds an
# isothermal layer above the model top, as toon89); I_up = I_down + B_int at the bottom.

# 2 x 2 matrices as row-major tuples (A0 A1 / A2 A3), elementwise over wavelength
def _sh4_mm2(A, B):
    return ((A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
             A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]))


def _sh4_mv2(A, v):
    return (A[0] * v[0] + A[1] * v[1], A[2] * v[0] + A[3] * v[1])


def _sh4_inv2(A):
    rd = 1.0 / (A[0] * A[3] - A[1] * A[2])
    return (A[3] * rd, -A[1] * rd, -A[2] * rd, A[0] * rd)



_SH4_DTAU_ISO = 1.0e-6

# Gauss-Jacobi-5 quadrature, 4 nodes (Hogan 2024); w for the measure 2 mu dmu, intensities carry 2 pi
_SH4_U = np.array([0.0454586727, 0.2322334416, 0.5740198775, 0.9030775973])
_SH4_WQ = 0.5 * np.array([0.0092068785, 0.1285704278, 0.4323381850, 0.4298845087])


def _sh4_solve_pivot(A: List[list], B: List[list]):
    """Solve A X = B for small unrolled A (n x n lists of arrays) and B (n x m), partial pivoting.

    The pivot of column j is brought to row j by conditional row swaps (the largest |A[r][j]|,
    r >= j, as the Fortran maxloc); then elimination and back substitution, all elementwise."""
    n, m = len(A), len(B[0])
    A = [row[:] for row in A]
    B = [row[:] for row in B]
    for j in range(n):
        for r in range(j + 1, n):
            sw = jnp.abs(A[r][j]) > jnp.abs(A[j][j])
            for c in range(j, n):
                A[j][c], A[r][c] = jnp.where(sw, A[r][c], A[j][c]), jnp.where(sw, A[j][c], A[r][c])
            for c in range(m):
                B[j][c], B[r][c] = jnp.where(sw, B[r][c], B[j][c]), jnp.where(sw, B[j][c], B[r][c])
        rp = 1.0 / A[j][j]
        for i in range(j + 1, n):
            fac = A[i][j] * rp
            for c in range(j + 1, n):
                A[i][c] = A[i][c] - fac * A[j][c]
            for c in range(m):
                B[i][c] = B[i][c] - fac * B[j][c]
    X = [[None] * m for _ in range(n)]
    for i in reversed(range(n)):
        rp = 1.0 / A[i][i]
        for c in range(m):
            s = B[i][c]
            for jj in range(i + 1, n):
                s = s - A[i][jj] * X[jj][c]
            X[i][c] = s * rp
    return X


def _sh4_layer_rt(F, e1, e2, zd, zu):
    """Layer R, T (2 x 2 row-major tuples on (hemispheric flux, 2nd Marshak moment)) and the
    upward emission at the top (Eu) and downward at the bottom (Ed), from SH4's eigen-solution
    (the delta-4SDA layer operators, Wu et al. 2016), in the sum/difference basis:
    T, R = (X +/- Y) / 2 with X = S2 S1^-1, Y = D2 D1^-1."""
    Am = (F[0][0], F[0][2], F[1][0], F[1][2])           # downward moments of the modes
    Ap = (F[0][1], F[0][3], F[1][1], F[1][3])
    ee = (e1, e2, e1, e2)
    S1 = tuple(a + b * e for a, b, e in zip(Am, Ap, ee))
    D1 = tuple(a - b * e for a, b, e in zip(Am, Ap, ee))
    S2 = tuple(a * e + b for a, b, e in zip(Am, Ap, ee))
    D2 = tuple(a * e - b for a, b, e in zip(Am, Ap, ee))
    S1i, D1i = _sh4_inv2(S1), _sh4_inv2(D1)
    Xm = _sh4_mm2(S2, S1i)
    Ym = _sh4_mm2(D2, D1i)
    T = tuple(0.5 * (x + y) for x, y in zip(Xm, Ym))
    R = tuple(0.5 * (x - y) for x, y in zip(Xm, Ym))
    zs = (zd[0] + zu[2], zd[1] + zu[3])
    zdf = (zd[0] - zu[2], zd[1] - zu[3])
    sv, dv = _sh4_mv2(Xm, zs), _sh4_mv2(Ym, zdf)
    Ed = (zu[0] - 0.5 * (sv[0] + dv[0]), zu[1] - 0.5 * (sv[1] + dv[1]))
    Eu = (zd[2] - 0.5 * (sv[0] - dv[0]), zd[3] - 0.5 * (sv[1] - dv[1]))
    return R, T, Eu, Ed, (S1i, D1i)


def _sh4_coeffs_adding(F, e1, e2, zd, zu, dtau_in, w_in, g_in, be, b_int, Btop):
    """SH4 mode coefficients (top-first layers) from the interface moments of the adding method.

    Upward pass (bottom to top): reflection Rb and upward emission Su of everything below each
    interface. Downward pass: the downward moments d at each interface, and the upward moments
    u = Su + Rb d. Each layer's coefficients then satisfy its top-down and bottom-up moments."""
    R, T, Eu, Ed, inv = _sh4_layer_rt(F, e1, e2, zd, zu)
    one, zero = jnp.ones_like(be[0]), jnp.zeros_like(be[0])
    pi = np.pi

    def up(carry, x):
        Rb, Su = carry
        R_k, T_k, Eu_k, Ed_k = x
        RR = _sh4_mm2(Rb, R_k)
        A = _sh4_mm2(T_k, _sh4_inv2((1.0 - RR[0], -RR[1], -RR[2], 1.0 - RR[3])))
        RbEd = _sh4_mv2(Rb, Ed_k)
        AS = _sh4_mv2(A, (Su[0] + RbEd[0], Su[1] + RbEd[1]))
        Rb_new = tuple(r + q for r, q in zip(R_k, _sh4_mm2(A, _sh4_mm2(Rb, T_k))))
        return (Rb_new, (Eu_k[0] + AS[0], Eu_k[1] + AS[1])), (Rb, Su)

    carry0 = ((one, zero, zero, one), (pi * b_int, -0.25 * pi * b_int))
    _, (Rb, Su) = lax.scan(up, carry0, (R, T, Eu, Ed), reverse=True)

    def down(d, x):
        R_k, T_k, Ed_k, Rb_k, Su_k = x
        RR = _sh4_mm2(R_k, Rb_k)
        Td, RS = _sh4_mv2(T_k, d), _sh4_mv2(R_k, Su_k)
        d_bot = _sh4_mv2(_sh4_inv2((1.0 - RR[0], -RR[1], -RR[2], 1.0 - RR[3])),
                     (Td[0] + RS[0] + Ed_k[0], Td[1] + RS[1] + Ed_k[1]))
        return d_bot, d

    d_end, d_top = lax.scan(down, (pi * Btop, -0.25 * pi * Btop), (R, T, Ed, Rb, Su))
    d_bot = tuple(jnp.concatenate([x[1:], y[None]], axis=0) for x, y in zip(d_top, d_end))
    Rd = _sh4_mv2(Rb, d_bot)
    u_bot = (Su[0] + Rd[0], Su[1] + Rd[1])
    return _sh4_coeffs_from_moments(inv, zd, zu, d_top, u_bot)


def _sh4_coeffs_from_moments(inv, zd, zu, d_top, u_bot):
    """Each layer's mode coefficients from its top-down and bottom-up moments.

    With a = (X1, X3) (modes decaying from the top) and b = (X2, X4): Am a + Ap E b = r_t and
    Ap E a + Am b = r_b, so S1 (a + b) = r_t + r_b and D1 (a - b) = r_t - r_b (S1, D1 from the
    layer operators; no 4 x 4 solve)."""
    S1i, D1i = inv
    rt = (d_top[0] - zd[0], d_top[1] - zd[1])
    rb = (u_bot[0] - zu[2], u_bot[1] - zu[3])
    s = _sh4_mv2(S1i, (rt[0] + rb[0], rt[1] + rb[1]))
    dd = _sh4_mv2(D1i, (rt[0] - rb[0], rt[1] - rb[1]))
    return 0.5 * (s[0] + dd[0]), 0.5 * (s[0] - dd[0]), 0.5 * (s[1] + dd[1]), 0.5 * (s[1] - dd[1])


def solve_sh4(
    be_levels: jnp.ndarray,
    dtau_layers: jnp.ndarray,
    ssa: jnp.ndarray,
    g_phase: jnp.ndarray,
    be_internal: jnp.ndarray,
    return_layer_contrib: bool = False,
    *,
    top_iso: bool = False,
    method: str = "adding",
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """SH4 emission solver (Rooney et al. 2024; Exo-FMS lw_SH4).

    Inputs are bottom-first, ``be_levels`` (nlev, nwl) and the rest (nlay, nwl). Returns the TOA
    upward flux ``olr`` (nwl,) and a bottom-first layer contribution (nlay, nwl), zeros unless
    ``return_layer_contrib``.

    ``method``: "adding" (default) gets the interface moments from the 2 x 2 adding method
    (the SDA layer R, T, which share SH4's eigen-solution) and then each layer's four
    coefficients from an independent 4 x 4 solve; "thomas" solves the block-tridiagonal system
    as the Fortran. Both give the same solution; "adding" has only two short 2 x 2 scans.

    float32 inputs use :func:`_solve_sh4_f32`, the same method in a cancellation-free form.
    """
    if jnp.asarray(be_levels).dtype == jnp.float32:
        if top_iso or method != "adding":
            raise ValueError("solve_sh4 in float32 supports only method='adding' with top_iso=False")
        be32 = jnp.asarray(be_levels)
        bi32 = jnp.broadcast_to(jnp.asarray(be_internal, jnp.float32), be32[0].shape)
        return _solve_sh4_f32(be32, *(jnp.asarray(x, jnp.float32) for x in (dtau_layers, ssa, g_phase)),
                              bi32, return_layer_contrib)
    be = jnp.asarray(be_levels)[::-1]
    dtype = be.dtype
    nlay = be.shape[0] - 1
    dtau_in = jnp.asarray(dtau_layers, dtype=dtype)[::-1]
    w_in = jnp.clip(jnp.asarray(ssa, dtype=dtype)[::-1], 0.0, 1.0)
    g_in = jnp.asarray(g_phase, dtype=dtype)[::-1]
    b_int = jnp.broadcast_to(jnp.asarray(be_internal, dtype=dtype), be[0].shape)

    # Delta-M scaling, f = g^4 (guarded at f -> 0, 1 as dda)
    ff = (g_in * g_in) ** 2
    ff = jnp.where((w_in > 0.0) & (ff > 1.0e-12) & (ff < 1.0 - 1.0e-12), ff, 0.0)
    rf = 1.0 / (1.0 - ff)
    w0 = jnp.minimum(w_in * (1.0 - ff) / (1.0 - w_in * ff), _W_MAX)
    dtau = dtau_in * (1.0 - w_in * ff)
    wm1 = 3.0 * (g_in - ff) * rf
    wm2 = 5.0 * (g_in ** 2 - ff) * rf
    wm3 = 7.0 * (g_in ** 3 - ff) * rf
    a0 = 1.0 - w0
    a1 = 3.0 - w0 * wm1
    a2 = 5.0 - w0 * wm2
    a3 = 7.0 - w0 * wm3

    iso = dtau <= _SH4_DTAU_ISO
    B1 = jnp.where(iso, 0.0, (be[1:] - be[:-1]) / jnp.where(iso, 1.0, dtau))
    B0 = jnp.where(iso, 0.5 * (be[1:] + be[:-1]), be[:-1])

    # Eigenvalues
    beta = a0 * a1 + 4.0 * a0 * a3 / 9.0 + a2 * a3 / 9.0
    gama = a0 * a1 * a2 * a3 / 9.0
    disc = jnp.sqrt(jnp.maximum(beta ** 2 - 4.0 * gama, 0.0))
    lam1 = jnp.sqrt(0.5 * (beta + disc))
    lam2 = jnp.sqrt(2.0 * gama / (beta + disc))
    el1 = jnp.exp(-lam1 * dtau)
    el2 = jnp.exp(-lam2 * dtau)
    e1 = jnp.maximum(el1, np.exp(-35.0))        # exp(-min(lam dtau, 35)), as the Fortran
    e2 = jnp.maximum(el2, np.exp(-35.0))

    # Legendre moments of the homogeneous modes and their hemispheric moments
    R1, R2 = -a0 / lam1, -a0 / lam2
    Q1 = 0.5 * (a0 * a1 / lam1 ** 2 - 1.0)
    Q2 = 0.5 * (a0 * a1 / lam2 ** 2 - 1.0)
    S1 = -1.5 / a3 * (a0 * a1 / lam1 - lam1)
    S2 = -1.5 / a3 * (a0 * a1 / lam2 - lam2)
    p1pl = _TWO_PI * (0.5 + R1 + 0.625 * Q1)
    p2pl = _TWO_PI * (0.5 + R2 + 0.625 * Q2)
    q1pl = _TWO_PI * (-0.125 + 0.625 * Q1 + S1)
    q2pl = _TWO_PI * (-0.125 + 0.625 * Q2 + S2)
    p1mn = _TWO_PI * (0.5 - R1 + 0.625 * Q1)
    p2mn = _TWO_PI * (0.5 - R2 + 0.625 * Q2)
    q1mn = _TWO_PI * (-0.125 + 0.625 * Q1 - S1)
    q2mn = _TWO_PI * (-0.125 + 0.625 * Q2 - S2)

    # Rows (down 1st, down 2nd, up 1st, up 2nd) x modes (e^-lam1 t, e^+lam1 t, e^-lam2 t, e^+lam2 t)
    F = [[p1mn, p1pl, p2mn, p2pl],
         [q1mn, q1pl, q2mn, q2pl],
         [p1pl, p1mn, p2pl, p2mn],
         [q1pl, q1mn, q2pl, q2mn]]

    # Particular-solution moments at the layer top (zd) and bottom (zu)
    fa = _TWO_PI * (1.0 - w0) / a0
    zd = [fa * (0.5 * B0 - B1 / a1), -0.125 * fa * B0, fa * (0.5 * B0 + B1 / a1), -0.125 * fa * B0]
    Bb = B0 + B1 * dtau
    zu = [fa * (0.5 * Bb - B1 / a1), -0.125 * fa * Bb, fa * (0.5 * Bb + B1 / a1), -0.125 * fa * Bb]

    if top_iso:
        tautop = dtau[0] * np.exp(-1.0)
        Btop = (1.0 - jnp.exp(-tautop / 0.5)) * be[0]
    else:
        tautop = jnp.zeros_like(dtau[0])
        Btop = jnp.zeros_like(be[0])

    zero = jnp.zeros_like(be[0])
    one = jnp.ones_like(be[0])
    pi = np.pi
    if method == "adding":
        X1, X2, X3, X4 = _sh4_coeffs_adding(F, e1, e2, zd, zu, dtau_in, w_in, g_in, be, b_int, Btop)
    elif method == "thomas":
        # ---- Block-tridiagonal Thomas solve (Fortran sh4_block) -------------------------------
        def shift(x):           # layer k+1 quantities at step k (zeros past the bottom)
            return jnp.concatenate([x[1:], jnp.zeros_like(x[:1])], axis=0)

        is_first = jnp.arange(nlay) == 0
        is_last = jnp.arange(nlay) == nlay - 1
        xs = dict(F=F, e1=e1, e2=e2, zd=zd, zu=zu,
                  F3n=[shift(F[2][c]) for c in range(4)], F4n=[shift(F[3][c]) for c in range(4)],
                  e1n=shift(e1), e2n=shift(e2), zd3n=shift(zd[2]), zd4n=shift(zd[3]),
                  first=is_first, last=is_last)

        def fwd(carry, x):
            Lr, Cm, Ur, wv, zu1p, zu2p = carry          # from layer k - 1
            Fk, e1k, e2k = x["F"], x["e1"], x["e2"]
            sc_t = [one, e1k, one, e2k]                 # Gt = F * scale (top), Gb (bottom)
            sc_b = [e1k, one, e2k, one]
            Gt = [[Fk[r][c] * sc_t[c] for c in range(4)] for r in range(4)]
            Gb = [[Fk[r][c] * sc_b[c] for c in range(4)] for r in range(4)]
            first, last = x["first"], x["last"]

            # rows 1:2
            M = [[sum(Lr[i][p] * Cm[p][j] for p in range(4)) for j in range(2)] for i in range(2)]
            MU = [[sum(M[i][p] * Ur[p][j] for p in range(2)) for j in range(4)] for i in range(2)]
            Lw = [sum(Lr[i][p] * wv[p] for p in range(4)) for i in range(2)]
            D = [[jnp.where(first, Gt[i][j], -Gt[i][j] - MU[i][j]) for j in range(4)] for i in range(2)]
            r1 = jnp.where(first, pi * Btop - x["zd"][0], x["zd"][0] - zu1p - Lw[0])
            r2 = jnp.where(first, -0.25 * pi * Btop - x["zd"][1], x["zd"][1] - zu2p - Lw[1])

            # rows 3:4
            D += [[jnp.where(last, Gb[i][j] - Gb[i - 2][j], Gb[i][j]) for j in range(4)] for i in (2, 3)]
            r3 = jnp.where(last, pi * b_int - x["zu"][2] + x["zu"][0], x["zd3n"] - x["zu"][2])
            r4 = jnp.where(last, -0.25 * pi * b_int - x["zu"][3] + x["zu"][1], x["zd4n"] - x["zu"][3])
            sc_n = [one, x["e1n"], one, x["e2n"]]
            Ur_k = [[-x["F3n"][c] * sc_n[c] for c in range(4)], [-x["F4n"][c] * sc_n[c] for c in range(4)]]

            rhs = [[r1, zero, zero], [r2, zero, zero], [r3, one, zero], [r4, zero, one]]
            X = _sh4_solve_pivot(D, rhs)
            wv_k = [X[i][0] for i in range(4)]
            Cm_k = [[X[i][1], X[i][2]] for i in range(4)]
            Lr_k = [[Gb[i][j] for j in range(4)] for i in range(2)]
            return (Lr_k, Cm_k, Ur_k, wv_k, x["zu"][0], x["zu"][1]), (wv_k, Cm_k, Ur_k)

        z24 = [[zero] * 4 for _ in range(2)]
        carry0 = (z24, [[zero] * 2 for _ in range(4)], z24, [zero] * 4, zero, zero)
        _, (wv, Cm, Ur) = lax.scan(fwd, carry0, xs)

        def back(y_next, x):
            wv_k, Cm_k, Ur_k = x
            v = [sum(Ur_k[i][p] * y_next[p] for p in range(4)) for i in range(2)]
            y = [wv_k[i] - Cm_k[i][0] * v[0] - Cm_k[i][1] * v[1] for i in range(4)]
            return y, y

        _, Y = lax.scan(back, [zero] * 4, (wv, Cm, Ur), reverse=True)
        X1, X2, X3, X4 = Y
    else:
        raise ValueError(f"unknown SH4 method {method!r}")

    # ---- Source-function technique along the 4 angles --------------------------------------
    # The angles are unrolled (u, 1/u, P2(u), P3(u) are constants), so each angle is a fused
    # elementwise chain over (nlay, nwl) reduced over the layers; the down and up sweeps are sums
    # of the layer sources attenuated to the surface / TOA (no scan).
    # Angle-independent layer factors:
    w0X = [w0 * X for X in (X1, X2, X3, X4)]
    q1, q2 = wm2 * Q1, wm2 * Q2                      # ev = 1 + P2(u) q
    r1, r2 = wm1 * R1, wm1 * R2                      # od = u r + P3(u) s
    s1, s2 = wm3 * S1, wm3 * S2
    cT = w0 * (1.0 - w0) / a0 + (1.0 - w0)           # w0 * wa0 + (1 - w0): thermal term
    cc = w0 * wm1 * (1.0 - w0) / (a0 * a1) * B1      # w0 * wm1 * Ip1: linear-Planck correction
    tau_cum = jnp.cumsum(dtau, axis=0)
    tau_tot = tau_cum[-1]
    tau_above = tau_cum - dtau

    def e_alp(ex, ru, lam, el):
        return (1.0 - ex * el) / (ru + lam)

    def e_bet(ex, ru, lam, el):
        bet = ru - lam
        xx = bet * dtau
        small = jnp.abs(xx) < 1.0e-6
        return jnp.where(small, dtau * ex * (1.0 + 0.5 * xx + xx * xx / 6.0),
                         (el - ex) / jnp.where(small, 1.0, bet))

    olr = jnp.zeros_like(be[0])
    contrib = jnp.zeros_like(dtau) if return_layer_contrib else None
    for m in range(4):
        u = float(_SH4_U[m]); ru = 1.0 / u
        P2u = 0.5 * (3.0 * u * u - 1.0)
        P3u = 0.5 * (5.0 * u ** 3 - 3.0 * u)
        ex = jnp.exp(-dtau * ru)
        ea1, eb1 = e_alp(ex, ru, lam1, el1), e_bet(ex, ru, lam1, el1)
        ea2, eb2 = e_alp(ex, ru, lam2, el2), e_bet(ex, ru, lam2, el2)
        ev1, od1 = 1.0 + P2u * q1, u * r1 + P3u * s1
        ev2, od2 = 1.0 + P2u * q2, u * r2 + P3u * s2
        omx = 1.0 - ex
        T_up = u * (B0 * omx + B1 * (u - (dtau + u) * ex))
        T_dn = u * (B0 * omx + B1 * (dtau - u + u * ex))
        lin = cc * (u * u) * omx
        Aup = (w0X[0] * (ev1 + od1) * ea1 + w0X[1] * (ev1 - od1) * eb1
               + w0X[2] * (ev2 + od2) * ea2 + w0X[3] * (ev2 - od2) * eb2)
        Adn = (w0X[0] * (ev1 - od1) * eb1 + w0X[1] * (ev1 + od1) * ea1
               + w0X[2] * (ev2 - od2) * eb2 + w0X[3] * (ev2 + od2) * ea2)
        src_up = (_TWO_PI * ru) * (Aup + cT * T_up + lin)
        src_dn = (_TWO_PI * ru) * (Adn + cT * T_dn - lin)
        ex_tot = jnp.exp(-tau_tot * ru)
        if top_iso:
            I_top = _TWO_PI * (1.0 - jnp.exp(-tautop * ru)) * be[0]
        else:
            I_top = jnp.zeros_like(be[0])
        I_bot = (I_top * ex_tot + jnp.sum(src_dn * jnp.exp(-(tau_tot - tau_cum) * ru), axis=0)
                 + _TWO_PI * b_int)
        up_toa = src_up * jnp.exp(-tau_above * ru)
        olr = olr + float(_SH4_WQ[m]) * (I_bot * ex_tot + jnp.sum(up_toa, axis=0))
        if return_layer_contrib:
            contrib = contrib + float(_SH4_WQ[m]) * up_toa

    if not return_layer_contrib:
        return olr, jnp.zeros((nlay, be.shape[1]), dtype=dtype)
    return olr, contrib[::-1]


def _sh4_slope(be, dtau):
    """(iso mask, B0, B1, dB) for top-first levels."""
    iso = dtau <= _DTAU_SLOPE_F32
    dB = jnp.where(iso, 0.0, be[1:] - be[:-1])
    return jnp.where(iso, 0.5 * (be[1:] + be[:-1]), be[:-1]), dB / jnp.where(iso, 1.0, dtau), dB


def _sh4_h_up(x):
    """1 - (1 + x) exp(-x)"""
    s = x < 0.3
    y = jnp.where(s, x, 0.0)
    ser = y * y * (1/2 + y * (-1/3 + y * (1/8 + y * (-1/30 + y * (1/144 - y / 840)))))
    z = jnp.where(s, 1.0, x)
    return jnp.where(s, ser, 1.0 - (1.0 + z) * jnp.exp(-z))


def _sh4_h_dn(x):
    """x - 1 + exp(-x)"""
    s = x < 0.3
    y = jnp.where(s, x, 0.0)
    ser = y * y * (1/2 + y * (-1/6 + y * (1/24 + y * (-1/120 + y * (1/720 - y / 5040)))))
    z = jnp.where(s, 1.0, x)
    return jnp.where(s, ser, z - 1.0 + jnp.exp(-z))


def _sh4_exp_diff(lam, ru, dtau):
    """(exp(-lam dtau) - exp(-ru dtau)) / (ru - lam), positive, regular at lam = ru"""
    x = jnp.abs(ru - lam) * dtau
    s = x < 1.0e-3
    xs = jnp.where(s, 1.0, x)
    phi = jnp.where(s, 1.0 - 0.5 * x + x * x / 6.0, -jnp.expm1(-xs) / xs)
    return dtau * jnp.exp(-jnp.minimum(lam, ru) * dtau) * phi


def _solve_sh4_f32(be_levels, dtau_layers, ssa, g_phase, be_internal, return_layer_contrib=False):
    """:func:`solve_sh4` (adding, cold top) in a form that keeps its accuracy in float32.

    The layer operators are built from S1 = 1 - (T + R) and S2 = 1 - (T - R), both formed with
    expm1 rather than by subtraction, as in the dda ``_layer_rt``; the thermal sources and the
    source-function integrals are written so that the large slope dB/dtau of thin layers never
    has to cancel. Same inputs and outputs as :func:`solve_sh4`.
    """
    pi = float(np.pi)
    mm, mv, inv = _sh4_mm2, _sh4_mv2, _sh4_inv2
    be = be_levels[::-1]
    w_in, g = jnp.clip(ssa[::-1], 0.0, 1.0), g_phase[::-1]
    ff = (g * g) ** 2
    ff = jnp.where((w_in > 0.0) & (ff > 1.0e-12) & (ff < 1.0 - 1.0e-12), ff, 0.0)
    rf = 1.0 / (1.0 - ff)
    w0 = jnp.minimum(w_in * (1.0 - ff) / (1.0 - w_in * ff), _W_MAX)
    dtau = dtau_layers[::-1] * (1.0 - w_in * ff)
    wm1, wm2, wm3 = 3.0 * (g - ff) * rf, 5.0 * (g**2 - ff) * rf, 7.0 * (g**3 - ff) * rf
    a0, a1, a2, a3 = 1.0 - w0, 3.0 - w0 * wm1, 5.0 - w0 * wm2, 7.0 - w0 * wm3
    B0, B1, dB = _sh4_slope(be, dtau)

    beta = a0 * a1 + 4.0 * a0 * a3 / 9.0 + a2 * a3 / 9.0
    gama = a0 * a1 * a2 * a3 / 9.0
    disc = jnp.sqrt(jnp.maximum(beta**2 - 4.0 * gama, 0.0))
    lam1, lam2 = jnp.sqrt(0.5 * (beta + disc)), jnp.sqrt(2.0 * gama / (beta + disc))
    R1, R2 = -a0 / lam1, -a0 / lam2
    Q1, Q2 = 0.5 * (a0 * a1 / lam1**2 - 1.0), 0.5 * (a0 * a1 / lam2**2 - 1.0)
    L1, L2 = -1.5 / a3 * (a0 * a1 / lam1 - lam1), -1.5 / a3 * (a0 * a1 / lam2 - lam2)
    # Even / odd parts of the hemispheric mode moments: Ap = ev + od (up), Am = ev - od (down)
    ev = tuple(_TWO_PI * x for x in (0.5 + 0.625 * Q1, 0.5 + 0.625 * Q2, -0.125 + 0.625 * Q1, -0.125 + 0.625 * Q2))
    od = tuple(_TWO_PI * x for x in (R1, R2, L1, L2))
    Ap, Am = tuple(a + b for a, b in zip(ev, od)), tuple(a - b for a, b in zip(ev, od))
    F1, F2 = -jnp.expm1(-lam1 * dtau), -jnp.expm1(-lam2 * dtau)
    F, E = (F1, F2, F1, F2), (1.0 - F1, 1.0 - F2, 1.0 - F1, 1.0 - F2)
    Si = inv(tuple(a + b * e for a, b, e in zip(Am, Ap, E)))
    Di = inv(tuple(-2.0 * o + b * f for o, b, f in zip(od, Ap, F)))           # Am - Ap E
    S1 = mm(tuple(-2.0 * o * f for o, f in zip(od, F)), Si)                    # 1 - (R + T)
    S2 = mm(tuple(2.0 * e * f for e, f in zip(ev, F)), Di)
    # X = T + R = (Am E + Ap)(Am + Ap E)^-1 = 1 - S1;  Y = T - R = (Am E - Ap)(Am - Ap E)^-1 = 1 - S2
    I = (1.0, 0.0, 0.0, 1.0)
    el1, el2 = jnp.exp(-lam1 * dtau), jnp.exp(-lam2 * dtau)
    thick = lam2 * dtau > _KTAU_THICK
    T = tuple(jnp.where(thick, t, i - 0.5 * (a + b)) for t, i, a, b in zip(_thick_T(Am, Ap, el1, el2), I, S1, S2))
    R = tuple(0.5 * (b - a) for a, b in zip(S1, S2))
    # Particular solution: moments P(B) = 2 pi B (1/2, -1/8), slope part +/- v on the first moment
    vt = _TWO_PI / a1
    Bs = 2.0 * B0 + dB
    cP = (pi, -0.25 * pi)
    sm = [Bs * (S1[2*i] * cP[0] + S1[2*i+1] * cP[1]) for i in range(2)]
    df = [2.0 * B1 * S2[2*i] * vt - dB * (2.0 * cP[i] - S2[2*i] * cP[0] - S2[2*i+1] * cP[1]) for i in range(2)]
    # Thick layers: Eu = (1 - R) P_top - T P_bot + S2 v, Ed with top and bottom swapped (as in dda)
    Bt, Bb = B0, B0 + dB
    r1 = [cP[i] - R[2*i] * cP[0] - R[2*i+1] * cP[1] for i in range(2)]
    t1 = [T[2*i] * cP[0] + T[2*i+1] * cP[1] for i in range(2)]
    sl = [S2[2*i] * vt * B1 for i in range(2)]
    Eu = tuple(jnp.where(thick, Bt * r - Bb * t + v, 0.5 * (a + b)) for r, t, v, a, b in zip(r1, t1, sl, sm, df))
    Ed = tuple(jnp.where(thick, Bb * r - Bt * t - v, 0.5 * (a - b)) for r, t, v, a, b in zip(r1, t1, sl, sm, df))

    one, zero = jnp.ones_like(be[0]), jnp.zeros_like(be[0])
    ImI = lambda M: inv((1.0 - M[0], -M[1], -M[2], 1.0 - M[3]))
    add2 = lambda a, b: tuple(x + y for x, y in zip(a, b))

    def up(c, x):
        Rb, Su = c
        Rk, Tk, Euk, Edk = x
        A = mm(Tk, ImI(mm(Rb, Rk)))
        return (add2(Rk, mm(A, mm(Rb, Tk))), add2(Euk, mv(A, add2(Su, mv(Rb, Edk))))), (Rb, Su)
    _, (Rb, Su) = lax.scan(up, ((one, zero, zero, one), (pi * be_internal, -0.25 * pi * be_internal)),
                           (R, T, Eu, Ed), reverse=True)

    def down(d, x):
        Rk, Tk, Edk, Rbk, Suk = x
        db = mv(ImI(mm(Rk, Rbk)), add2(add2(mv(Tk, d), mv(Rk, Suk)), Edk))
        return db, (d, db)
    _, (dt, db) = lax.scan(down, (zero, zero), (R, T, Ed, Rb, Su))
    ub = add2(Su, mv(Rb, db))
    s = mv(Si, tuple(dt[i] + ub[i] - cP[i] * Bs for i in range(2)))
    q = mv(Di, tuple(dt[i] - ub[i] + cP[i] * dB + (2.0 * vt * B1 if i == 0 else 0.0) for i in range(2)))
    # Thick layers: the modes from the top (a) and from the bottom (b) nearly decouple,
    # a = Am^-1 (r_top - Ap E b), b = Am^-1 (r_bot - Ap E a)
    Ai = inv(Am)
    K = mm(Ai, _scale_cols(Ap, el1, el2))
    KK = ImI(mm(K, K))
    v1 = vt * B1
    rt = mv(Ai, (dt[0] - cP[0] * Bt + v1, dt[1] - cP[1] * Bt))
    rb = mv(Ai, (ub[0] - cP[0] * Bb - v1, ub[1] - cP[1] * Bb))
    Krt, Krb = mv(K, rt), mv(K, rb)
    at = mv(KK, (rt[0] - Krb[0], rt[1] - Krb[1]))
    bt = mv(KK, (rb[0] - Krt[0], rb[1] - Krt[1]))
    X1, X3 = (jnp.where(thick, at[i], 0.5 * (s[i] + q[i])) for i in range(2))
    X2, X4 = (jnp.where(thick, bt[i], 0.5 * (s[i] - q[i])) for i in range(2))

    cc = w0 * wm1 / a1 * B1
    above, below, tot = _tau_above(dtau), _tau_above(dtau[::-1])[::-1], jnp.sum(dtau, axis=0)
    olr = zero
    contrib = jnp.zeros_like(dtau)
    for u, wq in zip(_SH4_U.tolist(), _SH4_WQ.tolist()):
        ru = 1.0 / u
        P2, P3 = 0.5 * (3 * u * u - 1), 0.5 * (5 * u**3 - 3 * u)
        x = dtau * ru
        om = -jnp.expm1(-x)
        ea = [-jnp.expm1(-(ru + l) * dtau) / (ru + l) for l in (lam1, lam2)]
        eb = [_sh4_exp_diff(l, ru, dtau) for l in (lam1, lam2)]
        e = [1.0 + P2 * wm2 * q_ for q_ in (Q1, Q2)]
        o = [u * wm1 * r + P3 * wm3 * l for r, l in ((R1, L1), (R2, L2))]
        lin = cc * u * u * om
        Au = w0 * (X1*(e[0]+o[0])*ea[0] + X2*(e[0]-o[0])*eb[0] + X3*(e[1]+o[1])*ea[1] + X4*(e[1]-o[1])*eb[1])
        Ad = w0 * (X1*(e[0]-o[0])*eb[0] + X2*(e[0]+o[0])*ea[0] + X3*(e[1]-o[1])*eb[1] + X4*(e[1]+o[1])*ea[1])
        su = _TWO_PI * ru * (Au + u * (B0 * om + B1 * u * _sh4_h_up(x)) + lin)
        sd = _TWO_PI * ru * (Ad + u * (B0 * om + B1 * u * _sh4_h_dn(x)) - lin)
        Ib = jnp.sum(sd * jnp.exp(-below * ru), axis=0) + _TWO_PI * be_internal
        up_toa = su * jnp.exp(-above * ru)
        olr = olr + wq * (Ib * jnp.exp(-tot * ru) + jnp.sum(up_toa, axis=0))
        if return_layer_contrib:
            contrib = contrib + wq * up_toa
    return olr, contrib[::-1]


# ---------------------------------------------------------------------------
# Solver selection
# ---------------------------------------------------------------------------

solve_toon89_picaso = solve_toon89  # former name


# Solvers whose float32 form keeps its accuracy (physics.rt_precision: float32)
FLOAT32_EM_SCHEMES = ("eaa", "alpha_eaa", "dda", "4dda", "sh4")


def get_emission_solver(name: str):
    """Get emission RT solver function by name.

    Parameters
    ----------
    name : str
        Scheme name. Supported values:
        - "eaa", "alpha_eaa": Extended absorption approximation (linear in tau)
        - "toon89", "toon89_picaso": Toon et al. (1989) two-stream source-function method
        - "dda", "4dda": Four-stream discrete ordinates adding method
        - "adding_doubling", "ad": adding-doubling (matrix operator) method, 8 streams
        - "sh4": four-stream spherical harmonics, source-function fluxes (Rooney et al. 2024)

    Returns
    -------
    solver : callable
        Emission solver function with signature:
        (be_levels, dtau_layers, ssa, g_phase, be_internal, return_layer_contrib)
        -> (olr, layer_contrib_flux)

    Raises
    ------
    NotImplementedError
        If the scheme name is not recognized.
    """
    name = str(name).lower().strip()
    if name in ("eaa", "alpha_eaa"):
        return solve_alpha_eaa
    elif name in ("toon89", "toon89_picaso"):
        return solve_toon89
    elif name in ("dda", "4dda"):
        return solve_dda
    elif name in ("adding_doubling", "ad"):
        return make_adding_doubling_solver(n_quad=4)     # 8 streams
    elif name == "sh4":
        return solve_sh4
    raise NotImplementedError(f"Unknown emission scheme '{name}'")
