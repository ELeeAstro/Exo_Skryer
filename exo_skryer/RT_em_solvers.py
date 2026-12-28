"""Emission solvers, selected with ``physics.em_scheme``.

- ``eaa``: extended absorption approximation, linear in tau (Li 2002)
- ``toon89``: two-stream source-function method (Toon et al. 1989)
- ``dda``: four-stream discrete ordinates adding (Zhang et al. 2013)
- ``sh4``: four-stream spherical harmonics (Rooney et al. 2024)
- ``adding_doubling``, ``ad``: adding-doubling with 8 streams

All have the signature
``(be_levels, dtau_layers, ssa, g_phase, be_internal, return_layer_contrib) -> (olr, layer_contrib)``.
Inputs go from the bottom to the top, ``be_levels`` (nlev, nwl), ``be_internal`` (nwl,) and the rest (nlay, nwl).
``olr`` (nwl,) is the upward flux at the top and ``layer_contrib`` (nlay, nwl) the part of it from each layer, zero
unless ``return_layer_contrib``.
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


# Shared by the solvers

# Gauss-Jacobi-5 quadrature (Hogan 2024), 4 nodes, weights for 2 mu dmu, so F = pi sum(w I)
_MU_NODES = jnp.array([0.0454586727, 0.2322334416, 0.5740198775, 0.9030775973])
_MU_WEIGHTS = jnp.array([0.0092068785, 0.1285704278, 0.4323381850, 0.4298845087])


def _sweep(I0: jnp.ndarray, T: jnp.ndarray, S: jnp.ndarray, reverse: bool = False) -> jnp.ndarray:
    """I <- I T + S over the layers, returns the last value only."""
    def step(I, x):
        return I * x[0] + x[1], None
    return lax.scan(step, I0, (T, S), reverse=reverse)[0]


def _tau_above(dtau: jnp.ndarray) -> jnp.ndarray:
    """Optical depth above each layer, from the top. Summed without subtracting the layer itself."""
    return jnp.concatenate([jnp.zeros_like(dtau[:1]), jnp.cumsum(dtau[:-1], axis=0)], axis=0)


def _layer_contrib(w_q, src_up: jnp.ndarray, dtau: jnp.ndarray, mu) -> jnp.ndarray:
    """Layer sources attenuated to the top, summed over angle (nlay, nwl), from the top."""
    tau_above = _tau_above(dtau)
    return jnp.einsum("m,lmw->lw", w_q, src_up * jnp.exp(-tau_above[:, None] / mu))


# Extended absorption approximation (eaa)

# Optical depth below which the series are used
_SMALL_TAU = 1.0e-3


def _eaa_layer_coeffs(dtau_a: jnp.ndarray, mu) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Layer transmission T and source weights psi_0, psi_u, linear in tau (Exo-FMS lw_AA_L)."""
    # Exact coefficients
    d = dtau_a / mu
    small = d < _SMALL_TAU
    d_s = jnp.where(small, 1.0, d)  # keeps the gradient finite
    T_exact = jnp.exp(-d_s)
    psi_0_exact = (d_s - (1.0 - T_exact)) / d_s
    # Series for thin layers
    psi_0_small = d * (0.5 + d * (-1.0 / 6.0 + d / 24.0))
    psi_u_small = d * (0.5 + d * (-1.0 / 3.0 + d / 8.0))
    # Choose for each element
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
    """Extended absorption approximation, linear in tau (Li 2002; Exo-FMS lw_AA_L)."""
    # Order from the top, limit the inputs
    nlay = dtau_layers.shape[0]
    be_levels = jnp.asarray(be_levels)[::-1]
    dtau = jnp.asarray(dtau_layers)[::-1]
    w_in = jnp.clip(jnp.asarray(ssa)[::-1], 0.0, 1.0)
    g_in = jnp.asarray(g_phase)[::-1]

    # Modified co-albedo, delta scaling does not change it
    eps = jnp.sqrt(jnp.maximum((1.0 - w_in) * (1.0 - g_in * w_in), 0.0))
    dtau_a = eps * dtau

    w_q = jnp.asarray(_MU_WEIGHTS, dtype=be_levels.dtype)

    if not return_layer_contrib:
        # One scan from the bottom, with I_up = I_down + B_int at the lower boundary.
        # Q is the transmission of the layers passed so far, U the upward sweep started from zero
        mu1 = jnp.asarray(_MU_NODES, dtype=be_levels.dtype)[:, None]          # (nmu, 1)

        def step(carry, x):
            I_dn, Q, U = carry
            d_i, B_top, B_bot = x                                              # (nwl,) each
            T_i, p0, pu = _eaa_layer_coeffs(d_i[None, :], mu1)                 # (nmu, nwl)
            # Layer sources, down and up
            S_dn = pu * B_top + p0 * B_bot
            S_up = p0 * B_top + pu * B_bot
            return (I_dn + S_dn * Q, Q * T_i, U * T_i + S_up), None

        z = jnp.zeros((mu1.shape[0], be_levels.shape[1]), dtype=be_levels.dtype)
        (I_dn, Q, U), _ = lax.scan(step, (z, jnp.ones_like(z), z),
                                   (dtau_a, be_levels[:-1], be_levels[1:]), reverse=True)
        olr = jnp.pi * (w_q @ (U + (I_dn + be_internal) * Q))
        return olr, jnp.zeros((nlay, be_levels.shape[1]), dtype=be_levels.dtype)

    # Contribution functions need the source of every layer: (nlay, nmu, nwl)
    mu = jnp.asarray(_MU_NODES, dtype=be_levels.dtype)[None, :, None]
    T, psi_0, psi_u = _eaa_layer_coeffs(dtau_a[:, None], mu)
    src_down = psi_u * be_levels[:-1, None] + psi_0 * be_levels[1:, None]
    src_up = psi_0 * be_levels[:-1, None] + psi_u * be_levels[1:, None]

    # Downward sweep, lower boundary F_int = F_up - F_down, then the upward sweep
    I_bot = _sweep(jnp.zeros_like(src_down[0]), T, src_down)
    olr = jnp.pi * (w_q @ _sweep(I_bot + be_internal, T, src_up, reverse=True))
    return olr, jnp.pi * _layer_contrib(w_q, src_up, dtau_a, mu)[::-1]


# Toon et al. (1989) two-stream source-function method (toon89)

def _dtridgl(af: jnp.ndarray, bf: jnp.ndarray, cf: jnp.ndarray, df: jnp.ndarray) -> jnp.ndarray:
    """Tridiagonal solve af x[i-1] + bf x[i] + cf x[i+1] = df, arrays (l, nwl) (Exo-FMS dtridgl)."""
    # Bottom row
    as_l = af[-1] / bf[-1]
    ds_l = df[-1] / bf[-1]

    def elim(carry, x):
        """Elimination step, from the bottom."""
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
        """Substitution step, from the top."""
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
    """Two-stream source-function method (Toon et al. 1989; Exo-FMS lw_Toon89).

    The lower boundary is F_up = F_down + pi B_int, not the black surface of Exo-FMS, so the net flux at the bottom
    is the internal flux. The upward sweep starts from the isotropic intensity F_down / pi + B_int.
    """
    # Order from the top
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

    # Two-stream coefficients (Toon et al. 1989, Table 1, hemispheric mean)
    alp = jnp.sqrt((1.0 - w0) / (1.0 - w0 * hg))
    lam = alp * (1.0 - w0 * hg) / ubari
    gam = (1.0 - alp) / (1.0 + alp)
    term = ubari / (1.0 - w0 * hg)

    # Isothermal for thin layers, otherwise linear in tau
    iso = dtau <= 1.0e-6
    dtau_s = jnp.where(iso, 1.0, dtau)
    B1 = jnp.where(iso, 0.0, (be[1:] - be[:-1]) / dtau_s)
    B0 = jnp.where(iso, 0.5 * (be[1:] + be[:-1]), be[:-1])

    # C+/C- at the top (Cpm1, Cmm1) and bottom (Cp, Cm) of each layer
    Cpm1 = B0 + B1 * term
    Cmm1 = B0 - B1 * term
    Cp = B0 + B1 * dtau + B1 * term
    Cm = B0 + B1 * dtau - B1 * term

    # Boundary conditions: isothermal layer above the model top, internal flux at the bottom
    tautop = dtau[0] * jnp.exp(-1.0)
    Btop = (1.0 - jnp.exp(-tautop / ubari)) * be[0]
    B_int = jnp.broadcast_to(jnp.asarray(be_internal, dtype=dtype), be[0].shape)

    # Exponentials of the homogeneous solution, the exponent is limited
    exptrm = jnp.minimum(lam * dtau, 35.0)
    Ep = jnp.exp(exptrm)
    Em = 1.0 / Ep
    E1 = Ep + gam * Em
    E2 = Ep - gam * Em
    E3 = gam * Ep + Em
    E4 = gam * Ep - Em

    # Rows alternate even and odd layer interfaces. The last row is the lower boundary with surface reflectivity 1
    # and emission B_int, F_up = F_down + B_int in units of flux / pi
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
        """Interleave the even and odd rows between the first and last."""
        mid = jnp.stack([even, odd], axis=1).reshape(-1, even.shape[-1])
        return jnp.concatenate([first[None], mid, last[None]], axis=0)

    # Tridiagonal system for the two-stream fluxes
    zero = jnp.zeros_like(be[0])
    Af = rows(zero, A_e, A_o, E1[-1] - E3[-1])
    Bf = rows(gam[0] + 1.0, B_e, B_o, E2[-1] - E4[-1])
    Cf = rows(gam[0] - 1.0, C_e, C_o, zero)
    Df = rows(Btop - Cmm1[0], D_e, D_o, B_int - Cp[-1] + Cm[-1])

    xkk = _dtridgl(Af, Bf, Cf, Df)
    # Two-stream downward flux / pi at the bottom
    F_down_bot = xkk[-2] * E3[-1] + xkk[-1] * E4[-1] + Cm[-1]
    # Coefficients of the growing and decaying solutions
    xk1 = xkk[0::2] + xkk[1::2]
    xk2 = xkk[0::2] - xkk[1::2]
    xk2 = jnp.where(jnp.abs(xk2) < 1.0e-30 * jnp.abs(xkk[0::2]), 0.0, xk2)

    # Source-function coefficients, pure absorption below w0 = 1e-4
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
        # lam mu = 1 is a removable singularity
        return jnp.where(jnp.abs(x) > 1.0e-12, x, 1.0e-12)

    # Upward sweep, (nlay, nmu, nwl)
    mu = jnp.asarray(_MU_NODES, dtype=dtype)[None, :, None]
    wuarr = 0.5 * jnp.asarray(_MU_WEIGHTS, dtype=dtype)
    c = lambda x: x[:, None]
    em2 = jnp.exp(-c(dtau) / mu)
    lp, lm = c(lam) * mu + 1.0, _safe(c(lam) * mu - 1.0)
    src_up = ((c(g) / lm) * (c(Ep) * em2 - 1.0) + (c(h) / lp) * (1.0 - c(Em) * em2)
              + c(alpha1) * (1.0 - em2) + c(alpha2) * (mu - (c(dtau) + mu) * em2))
    # Isotropic intensity from the lower boundary
    I_bot = twopi * jnp.broadcast_to(F_down_bot + B_int, src_up[0].shape)
    olr = wuarr @ _sweep(I_bot, em2, src_up, reverse=True)

    if return_layer_contrib:
        return olr, _layer_contrib(wuarr, src_up, dtau, mu)[::-1]
    return olr, jnp.zeros((nlay, be.shape[1]), dtype=dtype)


# Four-stream discrete ordinates adding (dda)

# Double-Gauss quadrature, flux = 2 pi sum(w mu I)
_MU = (0.2113248654051871, 0.7886751345948129)
_W = (0.5, 0.5)
_NMOM = 4
_W_MAX = 1.0 - 1.0e-6
_DTAU_MIN = 1.0e-10
# float32: thinner layers are isothermal in Eu - Ed
_DTAU_SLOPE_F32 = 3.0e-4
# float32: optical depth of the slowest mode above which T uses the product form
_KTAU_THICK = 1.0


def _phase_products() -> Tuple[np.ndarray, np.ndarray]:
    """PP[l, i, j] = w_j (2l+1) P_l(mu_i) P_l(mu_j) / 2, and the version for opposite hemispheres."""
    mu, w = np.array(_MU), np.array(_W)
    P = np.stack([np.ones(2), mu, 0.5 * (3.0 * mu**2 - 1.0), 0.5 * (5.0 * mu**3 - 3.0 * mu)])
    c2l = 2.0 * np.arange(_NMOM) + 1.0
    PP = 0.5 * w[None, None, :] * c2l[:, None, None] * P[:, :, None] * P[:, None, :]
    return PP, PP * ((-1.0) ** np.arange(_NMOM))[:, None, None]  # P_l(-mu) = (-1)^l P_l(mu)


_PP_S, _PP_D = _phase_products()


# 2x2 algebra, M = (m00, m01, m10, m11) and v = (v0, v1), each element an array over wavelength
def _mm(A, B):
    """Matrix times matrix."""
    return (A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
            A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3])


def _mv(A, v):
    """Matrix times vector."""
    return (A[0] * v[0] + A[1] * v[1], A[2] * v[0] + A[3] * v[1])


def _inv(A):
    """Matrix inverse."""
    rdet = 1.0 / (A[0] * A[3] - A[1] * A[2])
    return (A[3] * rdet, -A[1] * rdet, -A[2] * rdet, A[0] * rdet)


def _add(A, B):
    return tuple(a + b for a, b in zip(A, B))


def _sub(A, B):
    return tuple(a - b for a, b in zip(A, B))


def _phase_matrix(chi, PP):
    """Phase matrix with the quadrature weights, sum_l chi_l PP[l, i, j]."""
    return tuple(sum(chi[l] * float(PP[l, i, j]) for l in range(_NMOM)) for i in range(2) for j in range(2))


def _scale_cols(A, a, b):
    """A diag(a, b)"""
    return (A[0] * a, A[1] * b, A[2] * a, A[3] * b)


def _thick_T(Gm, Gp, e1, e2):
    """Layer transmission (Gm - Gp Gm^-1 Gp) E (Gm - Gp E Gm^-1 Gp E)^-1, E = diag(e1, e2), for thick layers."""
    GG = _mm(_inv(Gm), Gp)
    GpE = _scale_cols(Gp, e1, e2)
    return _mm(_scale_cols(_sub(Gm, _mm(Gp, GG)), e1, e2),
               _inv(_sub(Gm, _mm(GpE, _scale_cols(GG, e1, e2)))))


def _layer_rt(dtau, w0, B_top, B_bot, chi):
    """Four-stream solution of each homogeneous layer (Exo-FMS layer_RT).

    Returns R, T (2x2), the same from both sides, and the thermal sources Eu (up at the top) and Ed (down at the
    bottom) (2,).

    With X = Gp + Gm, Y = Gm - Gp, E = exp(-k dtau) and F = 1 - E, no small differences are taken in thin layers:
      S1 = 1 - (R + T) = Y F (Gm + Gp E)^-1,   S2 = 1 + (R - T) = X F (Gm F + Y E)^-1
      Eu + Ed = (B_top + B_bot) S1 1,          Eu - Ed = dB (2 S2 d / dtau - 2 + S2 1)
    In float32 thick layers use T from ``_thick_T``, so that opaque layers transmit nothing, and
      Eu = B_top (1 - R 1) - B_bot T 1 + dB S2 d / dtau,  Ed with B_top and B_bot swapped.
    """
    # Very thin layers use dtau = 1 here, and are replaced at the end
    tiny = jnp.finfo(dtau.dtype).tiny
    thin = dtau <= _DTAU_MIN
    dtau = jnp.where(thin, 1.0, dtau)
    # Phase matrices, same (Ws) and opposite (Wd) hemispheres
    r0, r1 = 1.0 / _MU[0], 1.0 / _MU[1]
    Ws, Wd = _phase_matrix(chi, _PP_S), _phase_matrix(chi, _PP_D)
    al = ((1.0 - w0 * Ws[0]) * r0, -w0 * Ws[1] * r0, -w0 * Ws[2] * r1, (1.0 - w0 * Ws[3]) * r1)
    bt = (w0 * Wd[0] * r0, w0 * Wd[1] * r0, w0 * Wd[2] * r1, w0 * Wd[3] * r1)
    # mu dI+/dtau = alpha I+ - beta I-,  dI-/dtau = beta I+ - alpha I-
    amb, apb = _sub(al, bt), _add(al, bt)
    Q = _mm(apb, amb)
    tr = Q[0] + Q[3]
    det = Q[0] * Q[3] - Q[1] * Q[2]
    # Eigenvalues k^2 of Q, the smaller one from det / lam1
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
    # Columns are the decaying modes, I+ = Gp e^{-k tau}, I- = Gm e^{-k tau}
    X = (x1[0], x2[0], x1[1], x2[1])
    Y = (y1[0], y2[0], y1[1], y2[1])
    Gp = tuple(0.5 * (a - b) for a, b in zip(X, Y))
    Gm = tuple(0.5 * (a + b) for a, b in zip(X, Y))
    # Layer operators from S1 and S2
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

    # Thermal particular solution for B linear in tau: I+/- = B(tau) +/- d dB/dtau, (E - w (Ws - Wd)) d = mu
    Wm = _sub(Ws, Wd)
    d = _mv(_inv((1.0 - w0 * Wm[0], -w0 * Wm[1], -w0 * Wm[2], 1.0 - w0 * Wm[3])), _MU)
    S2d = _mv(S2, d)
    dB = B_bot - B_top
    if low:
        dB = jnp.where(dtau < _DTAU_SLOPE_F32, 0.0, dB)
    # Thermal sources of both streams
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
    # Very thin layers are transparent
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
    """Four-stream discrete ordinates adding (Zhang et al. 2013; Exo-FMS lw_DDA)."""
    # Limit the albedo below 1
    be = jnp.asarray(be_levels)
    dtype = be.dtype
    dtau = jnp.asarray(dtau_layers, dtype=dtype)
    g = jnp.asarray(g_phase, dtype=dtype)
    w0 = jnp.clip(jnp.asarray(ssa, dtype=dtype), 0.0, _W_MAX)

    # Henyey-Greenstein moments g^l, delta-M scaled with f = g^4
    f = (g * g) ** 2
    f = jnp.where((w0 > 0.0) & (f > 1.0e-12) & (f < 1.0 - 1.0e-12), f, 0.0)
    rf = 1.0 / (1.0 - f)
    chi = (jnp.ones_like(g), (g - f) * rf, (g * g - f) * rf, (g * g * g - f) * rf)
    dtau = (1.0 - w0 * f) * dtau
    w0 = w0 * (1.0 - f) / (1.0 - w0 * f)

    # The top of layer k is level k + 1
    R, T, Eu, Ed = _layer_rt(dtau, w0, be[1:], be[:-1], chi)

    # Add the layers from the bottom, starting from I_up = I_down + B_int in every stream.
    # Rb: reflection of the layers below, Su: upward intensity from them
    def add(carry, x):
        Rb, Su = carry
        R_k, T_k, Eu_k, Ed_k = x
        I_RR = _mm(Rb, R_k)
        A = _mm(T_k, _inv((1.0 - I_RR[0], -I_RR[1], -I_RR[2], 1.0 - I_RR[3])))
        src = _add(Eu_k, _mv(A, _mv(Rb, Ed_k)))
        carry = (_add(R_k, _mm(A, _mm(Rb, T_k))), _add(src, _mv(A, Su)))
        return carry, ((A, src) if return_layer_contrib else None)

    # Lower boundary: reflects all, emits B_int
    one, zero = jnp.ones_like(be[0]), jnp.zeros_like(be[0])
    b_int = jnp.broadcast_to(jnp.asarray(be_internal, dtype=dtype), be[0].shape)
    (_, Su_top), per_layer = lax.scan(add, ((one, zero, zero, one), (b_int, b_int)), (R, T, Eu, Ed))

    # Nothing comes in at the top, so I_up = Su_top
    wmu = tuple(2.0 * np.pi * w * m for w, m in zip(_W, _MU))
    olr = wmu[0] * Su_top[0] + wmu[1] * Su_top[1]

    if not return_layer_contrib:
        return olr, jnp.zeros_like(dtau)

    # Emission of each layer, carried to the top through the layers above
    def to_top(u, x):
        A_k, s_k = x
        return (u[0] * A_k[0] + u[1] * A_k[2], u[0] * A_k[1] + u[1] * A_k[3]), u[0] * s_k[0] + u[1] * s_k[1]

    _, layer_contrib = lax.scan(to_top, (wmu[0] * one, wmu[1] * one), per_layer, reverse=True)
    return olr, layer_contrib


# Adding-doubling (adding_doubling, ad)
#
# Matrix operator method: N Gauss-Legendre points per hemisphere, Henyey-Greenstein phase function with 2N Legendre
# moments and delta-M scaling, source linear in optical depth. The layer operators come from doubling a thin layer
# (Plass, Hansen & Kattawar 1973), and the layers are added from the bottom.
#
# Ported from AddingDoublingRT by Daniel Kitzmann (GPL-3; src_jax/doubling.py and batch_solver.py).
#
# The N x N matrices are lists of wavelength arrays with unrolled products, as matmul fails with XLA on ROCm.

_TWO_PI = 2.0 * np.pi


# Static tables: quadrature and Legendre products

@lru_cache(maxsize=None)
def _ad_quadrature(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1], ascending; sum(w) = 1, sum(w mu) = 1/2."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


@lru_cache(maxsize=None)
def _ad_phase_tables(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """PP[l, i, j] = (2l+1) P_l(mu_i) P_l(mu_j) / (2 pi) for l < 2n, and the version for opposite hemispheres."""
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


# N x N algebra on lists of arrays, M[i][j] and v[i] are wavelength arrays

Mat = List[List[jnp.ndarray]]
Vec = List[jnp.ndarray]


def _ad_mm(A: Mat, B: Mat) -> Mat:
    """Matrix times matrix."""
    n = len(A)
    return [[sum(A[i][p] * B[p][j] for p in range(n)) for j in range(n)] for i in range(n)]


def _ad_mv(A: Mat, v: Vec) -> Vec:
    """Matrix times vector."""
    n = len(A)
    return [sum(A[i][p] * v[p] for p in range(n)) for i in range(n)]


def _ad_madd(A: Mat, B: Mat) -> Mat:
    """Sum of two matrices."""
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def _ad_i_minus(A: Mat) -> Mat:
    """Identity minus a matrix."""
    n = len(A)
    return [[(1.0 if i == j else 0.0) - A[i][j] for j in range(n)] for i in range(n)]


def _ad_lu(A: Mat):
    """LU factorisation without pivoting; returns (L multipliers, U, 1/diag(U))."""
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
    """X with X A = B."""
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
    """Rescale the rows of R and T to conserve energy, sum_j (R + T)_ij + y_i = 1."""
    Rn, Tn = [], []
    for i in range(len(R)):
        rows = sum(R[i]) + sum(T[i])
        ok = rows > 1e-6
        f = jnp.where(ok, jnp.maximum(1.0 - y[i], 0.0) / jnp.where(ok, rows, 1.0), 1.0)
        Rn.append([f * r for r in R[i]])
        Tn.append([f * t for t in T[i]])
    return Rn, Tn


# Doubling of one layer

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
    """R, T and thermal sources y, z of a thin layer (AddingDoublingRT ``doubling_start``).

    Exact extinction and single scattering, second order from a Taylor expansion.
    """
    # Extinction in each stream
    n = len(mu)
    inv_mu = 1.0 / mu
    x = [tau0 * inv_mu[i] for i in range(n)]
    e = [jnp.exp(-xi) for xi in x]
    a = [-jnp.expm1(-xi) for xi in x]
    # Second order scattering terms
    h = 0.5 * tau0 * tau0
    SS_T = _ad_madd(_ad_mm(Spp, Spp), _ad_mm(Spm, Spm))
    SS_R = _ad_madd(_ad_mm(Spp, Spm), _ad_mm(Spm, Spp))
    # int_T and int_R are symmetric in (i, j)
    int_T = [[None] * n for _ in range(n)]
    int_R = [[None] * n for _ in range(n)]
    for i in range(n):
        int_T[i][i] = tau0 * e[i]
        for j in range(i, n):
            int_R[i][j] = int_R[j][i] = tau0 * _ad_phi(-tau0 * (inv_mu[i] + inv_mu[j]))
            if j > i:
                int_T[i][j] = int_T[j][i] = _ad_path_integral(tau0, inv_mu[i] - inv_mu[j], e[i], e[j])
    # Transmission and reflection: direct, single and second order scattering
    T = [[(e[i] if i == j else 0.0) + Spp[i][j] * int_T[i][j] + h * SS_T[i][j] for j in range(n)] for i in range(n)]
    R = [[Spm[i][j] * int_R[i][j] + h * SS_R[i][j] for j in range(n)] for i in range(n)]
    # Thermal sources: y for the mean, z for the slope of the Planck function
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
    """One doubling of R, T and the thermal sources y and z, g is half the optical depth."""
    R, T, y, z, g = c
    TG = _ad_right_solve(_ad_i_minus(_ad_mm(R, R)), T)            # T (I - R^2)^-1
    TGR = _ad_mm(TG, R)
    # Reflection and transmission of the two layers
    R_new = _ad_madd(R, _ad_mm(TGR, T))
    T_new = _ad_mm(TG, T)
    # Thermal sources of the two layers
    zpgy = [zi + g * yi for zi, yi in zip(z, y)]
    a, b = _ad_mv(TG, zpgy), _ad_mv(TGR, zpgy)
    tg_y, tgr_y = _ad_mv(TG, y), _ad_mv(TGR, y)
    z_new = [ai - bi + zi - g * yi for ai, bi, zi, yi in zip(a, b, z, y)]
    y_new = [p + q + yi for p, q, yi in zip(tg_y, tgr_y, y)]
    R_new, T_new = _ad_renormalize(R_new, T_new, y_new)
    return R_new, T_new, y_new, z_new, 2.0 * g


def _ad_transpose(A: Mat) -> Mat:
    """Transpose of a matrix."""
    return [list(r) for r in zip(*A)]


def _ad_left_solve(A: Mat, B: Mat) -> Mat:
    """X with A X = B."""
    return _ad_transpose(_ad_right_solve(_ad_transpose(A), _ad_transpose(B)))


def _ad_scale(s, A: Mat) -> Mat:
    """Matrix times a scalar."""
    return [[s * a for a in r] for r in A]


def _ad_series_start(tau0, Spp: Mat, Spm: Mat, mu: np.ndarray, n_terms: int):
    """R, T of a homogeneous layer with tau0 up to about mu_min, without the thermal source.

    With alpha = D - S++, beta = S+-, P = alpha + beta, Q = alpha - beta, U = I+ + I- and V = I+ - I-, the equations
    are U' = P V, V' = Q U. The propagator is a series in Z = tau0^2 P Q: g(Z) = sum Z^k / (2k+1)! and
    h(Z) = sum Z^k / (2k+2)!, with n_terms terms. The numerator of R is O(tau0), so thin layers keep their precision.
    """
    from math import factorial
    # Matrices P and Q of the equations
    n = len(mu)
    inv_mu = 1.0 / mu
    alpha = [[(inv_mu[i] if i == j else 0.0) - Spp[i][j] for j in range(n)] for i in range(n)]
    P = _ad_madd(alpha, Spm)
    Q = [[alpha[i][j] - Spm[i][j] for j in range(n)] for i in range(n)]
    t2 = tau0 * tau0
    PQ = _ad_mm(P, Q)
    Z = _ad_scale(t2, PQ)

    # Paterson-Stockmeyer: powers up to Z^s, then Horner in Z^s
    s = max(1, int(np.ceil(np.sqrt(n_terms))))
    pw = [None, Z]
    for _ in range(2, s + 1):
        pw.append(_ad_mm(pw[-1], Z))

    def series(off):
        """Series with coefficients 1 / (2k + off)!, off = 1 for g(Z) and 2 for h(Z)."""
        cs = [1.0 / factorial(2 * k + off) for k in range(n_terms)]
        chunks = [cs[i:i + s] for i in range(0, n_terms, s)]

        def comb(ch):          # sum_m ch[m] Z^m, m < s
            return [[(ch[0] if i == j else 0.0) + sum(ch[m] * pw[m][i][j] for m in range(1, len(ch)))
                     for j in range(n)] for i in range(n)]
        S = comb(chunks[-1])
        for ch in reversed(chunks[:-1]):
            S = _ad_madd(comb(ch), _ad_mm(pw[s], S))
        return S

    # Propagator of the layer
    gZ, hZ = series(1), series(2)
    Qh = _ad_mm(Q, hZ)
    QhP = _ad_mm(Qh, P)
    Cu = _ad_madd(_ad_mm(Z, hZ), [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])
    Su = _ad_scale(tau0, _ad_mm(gZ, P))
    Sv = _ad_scale(tau0, _ad_mm(Q, gZ))
    Cv = [[(1.0 if i == j else 0.0) + t2 * QhP[i][j] for j in range(n)] for i in range(n)]
    # R and T from the propagator
    PQh = _ad_mm(PQ, hZ)
    num = [[-(t2 * (PQh[i][j] - QhP[i][j]) + Sv[i][j] - Su[i][j]) for j in range(n)] for i in range(n)]
    M = _ad_madd(_ad_madd(Cu, Su), _ad_madd(Sv, Cv))
    R = _ad_left_solve(M, num)
    CS = _ad_madd(Cu, Su)
    CSR = _ad_mm(CS, R)
    T = [[Cu[i][j] - Su[i][j] + CSR[i][j] for j in range(n)] for i in range(n)]
    return R, T, P


def _ad_doubling_step_rt(R: Mat, T: Mat):
    """One doubling of R and T only."""
    TG = _ad_right_solve(_ad_i_minus(_ad_mm(R, R)), T)            # T (I - R^2)^-1
    return _ad_madd(R, _ad_mm(_ad_mm(TG, R), T)), _ad_mm(TG, T)


def _ad_thermal_sources(R: Mat, T: Mat, P: Mat, tau, n: int):
    """y, z for a source linear in tau, from the particular solution I+/- = B(tau) 1 +/- B_d c, c = P^-1 1:
    s_up = y B_bar + z B_d, s_dn = y B_bar - z B_d."""
    # Particular solution c
    one = jnp.ones_like(tau)
    c = _ad_left_solve(P, [[one] for _ in range(n)])
    c = [ci[0] for ci in c]
    # Apply R and T to the constant and linear parts
    rR = [sum(R[i]) for i in range(n)]
    rT = [sum(T[i]) for i in range(n)]
    Rc, Tc = _ad_mv(R, c), _ad_mv(T, c)
    y = [1.0 - rR[i] - rT[i] for i in range(n)]
    z = [c[i] + Rc[i] - Tc[i] - 0.5 * tau * (1.0 - rR[i] + rT[i]) for i in range(n)]
    return y, z


def _ad_doubling_count(tau, omega, mu_min: float, f64: bool, weak_floor: bool = True, extra: int = 0):
    """Doubling count of each element (AddingDoublingRT rule), 1 without scattering.

    ``weak_floor=False`` drops the lower limit log2(tau) + ipow0 for omega < 0.01.
    """
    # Without scattering the placeholders keep the logarithms finite
    scat = (omega > 0.0) & (tau > 0.0)
    tau_s = jnp.where(scat, tau, 1.0)
    w_s = jnp.maximum(omega, 1e-8)
    log2tau = jnp.floor(jnp.log2(tau_s))
    # Count needed for scattering (ipow0) and extinction (n_ext)
    if f64:
        ipow0 = jnp.where(omega < 0.01, 4, jnp.where(omega < 0.1, 10, 16))
        n_ext = jnp.ceil(jnp.log2(tau_s / mu_min) + 0.5 * jnp.log2(w_s) + 7.6)
    else:
        ipow0 = jnp.where(omega < 0.01, 2, jnp.where(omega < 0.1, 8, 12))
        n_ext = jnp.minimum(jnp.ceil(jnp.log2(tau_s / mu_min) + 0.5 * jnp.log2(w_s) + 6.6), log2tau + 12)
    # Largest of the two counts
    floor = log2tau + ipow0
    if not weak_floor:
        floor = jnp.where(omega < 0.01, 1, floor)
    nn = jnp.maximum(1, jnp.maximum(floor, n_ext)) + extra
    return jnp.where(scat, nn, 1).astype(jnp.int32)


# Solver

def _ad_solve_block(be, dtau, w0, g, b_int, *, n_quad, max_doublings, lambertian, contrib,
                 thick_cap, weak_floor, extra_doublings, series_start=True, use_series=True, loop="mask"):
    """Adding-doubling for one wavelength block: be (nlev, nb), dtau, w0, g (nlay, nb), b_int (nb,)."""
    # Quadrature and phase function tables
    dtype = be.dtype
    f64 = dtype == jnp.float64
    n = n_quad
    L = 2 * n
    mu, wt = _ad_quadrature(n)
    PP, PPd = _ad_phase_tables(n)

    # Henyey-Greenstein moments g^l, delta-M scaled with f = g^L
    f = g ** L
    f = jnp.where((w0 > 0.0) & (f > 1e-12) & (f < 1.0 - 1e-12), f, 0.0)
    w0f = w0 * f
    dtau = (1.0 - w0f) * dtau
    w0 = jnp.where(f > 0.0, w0 * (1.0 - f) / (1.0 - w0f), w0)

    # Thick layers: double only up to tau_cap, where T < exp(-40) for the slowest mode, taken as 1/mu_max without
    # scattering and half the two-stream diffusion rate with it
    if thick_cap:
        chi1 = (g - f) / (1.0 - f)
        k_diff = jnp.sqrt(3.0 * jnp.maximum(1.0 - w0, 0.0) * jnp.maximum(1.0 - w0 * chi1, 0.0))
        k_slow = jnp.minimum(0.5 * k_diff, 1.0 / float(mu[-1]))
        tau_cap = 40.0 / jnp.maximum(k_slow, 1e-30)
        tau_d = jnp.minimum(dtau, tau_cap)
    else:
        tau_d = dtau

    if series_start:
        # Series start for tau0 <= mu_min, or the Taylor start if it needs fewer doublings. The layer uses the largest
        # count of its elements. Elements with almost no scattering use the exact solution and are not counted
        tau_sg, w_sg = lax.stop_gradient(tau_d), lax.stop_gradient(w0)
        scat = w_sg * tau_sg > 1e-10
        nn_ser = jnp.clip(jnp.ceil(jnp.log2(jnp.where(scat, tau_sg, 1.0) / float(mu[0]))), 0, None).astype(jnp.int32)
        nn_tay = _ad_doubling_count(tau_sg, w_sg, float(mu[0]), f64, weak_floor, 0)
        use_ser = scat & (nn_ser < nn_tay) & use_series
        nn_el = jnp.where(scat, jnp.where(use_ser, nn_ser, nn_tay) + extra_doublings, 0)
        nn_lay = jnp.minimum(jnp.max(nn_el, axis=1), max_doublings)
    else:
        # One doubling count per layer and block
        nn_el = _ad_doubling_count(lax.stop_gradient(tau_d), lax.stop_gradient(w0), float(mu[0]), f64,
                                weak_floor, extra_doublings)
        nn_lay = jnp.minimum(jnp.max(nn_el, axis=1), max_doublings)
    n_terms = 6 if f64 else 4

    def scattering_matrices(w0_l, g_l, f_l):
        """Scattering matrices S++ and S+- of a layer, from the Legendre moments."""
        rf = 1.0 / (1.0 - f_l)
        chi = [jnp.ones_like(g_l)] + [(g_l ** l - f_l) * rf for l in range(1, L)]   # integer powers
        Ppp = [[sum(chi[l] * PP[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Ppm = [[sum(chi[l] * PPd[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Spp, Spm = [[None] * n for _ in range(n)], [[None] * n for _ in range(n)]
        for j in range(n):  # Hansen normalisation of each column
            col = sum((Ppp[i][j] + Ppm[i][j]) * wt[i] for i in range(n))
            cj = _TWO_PI * w0_l * wt[j] * jnp.where(col > 0.0, 1.0 / (_TWO_PI * jnp.where(col > 0.0, col, 1.0)), 1.0)
            for i in range(n):
                Spp[i][j] = cj * Ppp[i][j] / mu[i]
                Spm[i][j] = cj * Ppm[i][j] / mu[i]
        return Spp, Spm

    def layer_rt_series(dtau_l, tau_d_l, w0_l, g_l, f_l, B_top, B_bot, nn_lay_l, use_ser_l):
        """Layer operators, from the series start or the Taylor start."""
        # Starting layer, 2^nn times thinner
        Spp, Spm = scattering_matrices(w0_l, g_l, f_l)
        sc = w0_l * tau_d_l > 1e-10
        tau0 = tau_d_l / jnp.exp2(nn_lay_l.astype(dtype))
        R, T, _, _ = _ad_doubling_start(tau0, w0_l, Spp, Spm, mu)

        def with_series(RT):
            t0 = jnp.where(use_ser_l, tau0, jnp.minimum(tau0, float(mu[0])))  # keeps the unused elements finite
            Rs, Ts, _ = _ad_series_start(t0, Spp, Spm, mu, n_terms)
            pick = lambda A, B: [[jnp.where(use_ser_l, a, b) for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]
            return pick(Rs, RT[0]), pick(Ts, RT[1])

        R, T = lax.cond(jnp.any(use_ser_l), with_series, lambda RT: RT, (R, T))
        P = [[(1.0 / mu[i] if i == j else 0.0) - Spp[i][j] + Spm[i][j] for j in range(n)] for i in range(n)]

        # Double R and T
        if loop == "while":  # not differentiable in reverse mode
            R, T = lax.fori_loop(0, nn_lay_l, lambda k, c: _ad_doubling_step_rt(*c), (R, T))
        elif loop == "mask":  # fixed length, later steps are masked
            def body(k, c):
                Rn, Tn = _ad_doubling_step_rt(*c)
                m = k < nn_lay_l
                return ([[jnp.where(m, a, b) for a, b in zip(ra, rb)] for ra, rb in zip(Rn, c[0])],
                        [[jnp.where(m, a, b) for a, b in zip(ra, rb)] for ra, rb in zip(Tn, c[1])])
            R, T = lax.fori_loop(0, max_doublings, body, (R, T))
        else:  # fixed length, a conditional in each step
            def body(k, c):
                return lax.cond(k < nn_lay_l, lambda c: _ad_doubling_step_rt(*c), lambda c: c, c)
            R, T = lax.fori_loop(0, max_doublings, body, (R, T))
        # Opaque layers transmit nothing
        capped = tau_d_l < dtau_l
        T = [[jnp.where(capped, 0.0, t) for t in row] for row in T]
        y, z = _ad_thermal_sources(R, T, P, dtau_l, n)

        # Layer without scattering: R = 0, T = diag(exp(-tau/mu))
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

        # Thermal emission, from the mean and slope of the Planck function
        B_bar = 0.5 * (B_top + B_bot)
        B_d = jnp.where(dtau_l > 0.0, (B_bot - B_top) / jnp.where(dtau_l > 0.0, dtau_l, 1.0), 0.0)
        Eu = [yi * B_bar + zi * B_d for yi, zi in zip(y, z)]
        Ed = [yi * B_bar - zi * B_d for yi, zi in zip(y, z)]
        return R, T, Eu, Ed

    def layer_rt(dtau_l, tau_d_l, w0_l, g_l, f_l, B_top, B_bot, nn_l):
        """Layer operators, from the Taylor start with doubled thermal sources."""
        # Legendre moments and phase matrices
        rf = 1.0 / (1.0 - f_l)
        chi = [jnp.ones_like(g_l)] + [(g_l ** l - f_l) * rf for l in range(1, L)]   # integer powers
        Ppp = [[sum(chi[l] * PP[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Ppm = [[sum(chi[l] * PPd[l, i, j] for l in range(L)) for j in range(n)] for i in range(n)]
        Spp, Spm = [[None] * n for _ in range(n)], [[None] * n for _ in range(n)]
        for j in range(n):  # Hansen normalisation of each column
            col = sum((Ppp[i][j] + Ppm[i][j]) * wt[i] for i in range(n))
            cj = _TWO_PI * w0_l * wt[j] * jnp.where(col > 0.0, 1.0 / (_TWO_PI * jnp.where(col > 0.0, col, 1.0)), 1.0)
            for i in range(n):
                Spp[i][j] = cj * Ppp[i][j] / mu[i]
                Spm[i][j] = cj * Ppm[i][j] / mu[i]

        # Starting layer, then double
        tau0 = tau_d_l / jnp.exp2(nn_l.astype(dtype))
        R, T, y, z = _ad_doubling_start(tau0, w0_l, Spp, Spm, mu)

        def body(k, c):
            return lax.cond(k < nn_l, _ad_doubling_step, lambda c: c, c)

        R, T, y, z, _ = lax.fori_loop(0, max_doublings, body, (R, T, y, z, 0.5 * tau0))
        # Opaque layers: T = 0, and s = y B_bar +/- z B_d needs y tau/2 + z fixed
        capped = tau_d_l < dtau_l
        T = [[jnp.where(capped, 0.0, t) for t in row] for row in T]
        z = [jnp.where(capped, zi + 0.5 * yi * (tau_d_l - dtau_l), zi) for zi, yi in zip(z, y)]

        # Thermal emission, from the mean and slope of the Planck function
        B_bar = 0.5 * (B_top + B_bot)
        B_d = jnp.where(dtau_l > 0.0, (B_bot - B_top) / jnp.where(dtau_l > 0.0, dtau_l, 1.0), 0.0)
        Eu = [yi * B_bar + zi * B_d for yi, zi in zip(y, z)]
        Ed = [yi * B_bar - zi * B_d for yi, zi in zip(y, z)]
        return R, T, Eu, Ed

    @jax.checkpoint
    def add_layer(carry, x):
        """Put layer x on top of the layers below: Rb is their reflection, Su their upward emission."""
        Rb, Su = carry
        R, T, Eu, Ed = layer_rt_series(*x) if series_start else layer_rt(*x)
        A = _ad_right_solve(_ad_i_minus(_ad_mm(Rb, R)), T)             # T (I - Rb R)^-1
        src = [e + a for e, a in zip(Eu, _ad_mv(A, _ad_mv(Rb, Ed)))]
        carry = (_ad_madd(R, _ad_mm(A, _ad_mm(Rb, T))), [s + a for s, a in zip(src, _ad_mv(A, Su))])
        return carry, ((A, src) if contrib else None)

    # Lower boundary
    zero, one = jnp.zeros_like(b_int), jnp.ones_like(b_int)
    if lambertian:  # Lambertian surface with albedo 1, to compare with AddingDoublingRT
        Rb0 = [[2.0 * mu[j] * wt[j] * one for j in range(n)] for _ in range(n)]
    else:  # I_up = I_down + B_int in every stream
        Rb0 = [[one if i == j else zero for j in range(n)] for i in range(n)]
    Su0 = [b_int for _ in range(n)]

    # Layer k goes from level k to level k + 1
    xs = (dtau, tau_d, w0, g, f, be[1:], be[:-1], nn_lay) + ((use_ser,) if series_start else ())
    (_, Su_top), per_layer = lax.scan(add_layer, (Rb0, Su0), xs)

    # Flux at the top, from the intensities of all streams
    wmu = [_TWO_PI * wt[i] * mu[i] for i in range(n)]
    olr = sum(wmu[i] * Su_top[i] for i in range(n))
    if not contrib:
        return olr, None

    # Emission of each layer, carried to the top through the layers above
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
    """Adding-doubling (matrix operator) solver, ported from AddingDoublingRT (GPL-3).

    ``n_quad``: Gauss-Legendre points per hemisphere, 2 n_quad streams.
    ``max_doublings``: largest doubling count, 24 with the series start and 40 without.
    ``wl_block``: wavelengths per block on a CPU.
    ``lambertian_bottom``: Lambertian lower boundary with albedo 1, to compare with AddingDoublingRT.
    ``series_start``: exact start of the doubling, False for the Taylor start of AddingDoublingRT.
    ``loop``: "while" uses the count of each layer (GPU default) and has no reverse-mode gradient. "cond" (CPU default)
    and "mask" have a fixed length and are differentiable.
    """
    # Defaults and input arrays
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

    # CPU: blocks of wl_block wavelengths, spread over the CPU devices. GPU: one batch
    on_cpu = jax.default_backend() == "cpu"
    if loop is None:
        loop = "cond" if on_cpu else "while"
    ndev = jax.local_device_count() if on_cpu else 1
    nb = int(min(wl_block, -(-nwl // ndev))) if (on_cpu and wl_block) else -(-nwl // ndev)
    nblk = -(-nwl // (nb * ndev))
    pad = nblk * nb * ndev - nwl

    # Fix the options of the block solver
    run = partial(_ad_solve_block, n_quad=int(n_quad), max_doublings=int(max_doublings),
                  lambertian=bool(lambertian_bottom), contrib=contrib, thick_cap=bool(thick_cap),
                  weak_floor=bool(weak_floor), extra_doublings=int(extra_doublings),
                  series_start=bool(series_start), loop=str(loop))

    def solve_local(be, dtau, w0, g, b_int):
        """Blocks of the local wavelength slice: (..., nwl_local) -> (nblk, ..., nb)."""
        def blocks(x):
            return jnp.moveaxis(x.reshape(x.shape[:-1] + (-1, nb)), -2, 0)
        # Solve the blocks one after another
        olr, cf = lax.map(lambda a: run(*a), (blocks(be), blocks(dtau), blocks(w0), blocks(g), blocks(b_int)))
        olr = olr.reshape(-1)
        # Join the blocks again
        cf = jnp.moveaxis(cf, 0, 1).reshape(nlay, -1) if contrib else jnp.zeros((nlay, olr.shape[0]), dtype)
        return olr, cf

    def padded(x):  # dtau = 0, transparent
        return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])

    # Pad, share between the devices and solve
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
    """``solve_adding_doubling`` with fixed options."""
    return partial(solve_adding_doubling, n_quad=int(n_quad), max_doublings=max_doublings,
                   wl_block=int(wl_block), series_start=bool(series_start), loop=loop)


# Four-stream spherical harmonics (sh4)
#
# SH4 of Rooney et al. (2024), from PICASO and Exo-FMS lw_SH4_mod.f90. Henyey-Greenstein phase function with delta-M
# scaling, Planck function linear in tau. The modes are scaled at opposite layer edges (Stamnes & Conklin 1984). The
# mode coefficients come from the delta-4SDA layer operators (Wu et al. 2016) by adding, or from the block-tridiagonal
# system ("thomas"). The fluxes use the source-function technique on Gauss-Jacobi-5 angles (Hogan 2024).

# 2x2 matrices as row-major tuples
def _sh4_mm2(A, B):
    """Matrix times matrix."""
    return ((A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
             A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]))


def _sh4_mv2(A, v):
    """Matrix times vector."""
    return (A[0] * v[0] + A[1] * v[1], A[2] * v[0] + A[3] * v[1])


def _sh4_inv2(A):
    """Matrix inverse."""
    rd = 1.0 / (A[0] * A[3] - A[1] * A[2])
    return (A[3] * rd, -A[1] * rd, -A[2] * rd, A[0] * rd)


# Thinner layers are isothermal
_SH4_DTAU_ISO = 1.0e-6

# Gauss-Jacobi-5 quadrature (Hogan 2024), weights for 2 mu dmu, the intensities carry 2 pi
_SH4_U = np.array([0.0454586727, 0.2322334416, 0.5740198775, 0.9030775973])
_SH4_WQ = 0.5 * np.array([0.0092068785, 0.1285704278, 0.4323381850, 0.4298845087])


def _sh4_solve_pivot(A: List[list], B: List[list]):
    """Solve A X = B for small A (n x n lists of arrays) and B (n x m), with partial pivoting."""
    n, m = len(A), len(B[0])
    A = [row[:] for row in A]
    B = [row[:] for row in B]
    # Elimination
    for j in range(n):
        for r in range(j + 1, n):
            # Swap rows for the largest pivot
            sw = jnp.abs(A[r][j]) > jnp.abs(A[j][j])
            for c in range(j, n):
                A[j][c], A[r][c] = jnp.where(sw, A[r][c], A[j][c]), jnp.where(sw, A[j][c], A[r][c])
            for c in range(m):
                B[j][c], B[r][c] = jnp.where(sw, B[r][c], B[j][c]), jnp.where(sw, B[j][c], B[r][c])
        # Remove column j from the rows below
        rp = 1.0 / A[j][j]
        for i in range(j + 1, n):
            fac = A[i][j] * rp
            for c in range(j + 1, n):
                A[i][c] = A[i][c] - fac * A[j][c]
            for c in range(m):
                B[i][c] = B[i][c] - fac * B[j][c]
    # Back substitution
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
    """R, T (2x2, on the hemispheric flux and second Marshak moment) and the emission up at the top (Eu) and down at
    the bottom (Ed) of each layer (Wu et al. 2016). T, R = (X +/- Y) / 2 with X = S2 S1^-1, Y = D2 D1^-1."""
    # Moments of the modes, downward (Am) and upward (Ap)
    Am = (F[0][0], F[0][2], F[1][0], F[1][2])  # downward moments of the modes
    Ap = (F[0][1], F[0][3], F[1][1], F[1][3])
    ee = (e1, e2, e1, e2)
    # Sums and differences at both edges
    S1 = tuple(a + b * e for a, b, e in zip(Am, Ap, ee))
    D1 = tuple(a - b * e for a, b, e in zip(Am, Ap, ee))
    S2 = tuple(a * e + b for a, b, e in zip(Am, Ap, ee))
    D2 = tuple(a * e - b for a, b, e in zip(Am, Ap, ee))
    # Transmission and reflection
    S1i, D1i = _sh4_inv2(S1), _sh4_inv2(D1)
    Xm = _sh4_mm2(S2, S1i)
    Ym = _sh4_mm2(D2, D1i)
    T = tuple(0.5 * (x + y) for x, y in zip(Xm, Ym))
    R = tuple(0.5 * (x - y) for x, y in zip(Xm, Ym))
    # Thermal emission
    zs = (zd[0] + zu[2], zd[1] + zu[3])
    zdf = (zd[0] - zu[2], zd[1] - zu[3])
    sv, dv = _sh4_mv2(Xm, zs), _sh4_mv2(Ym, zdf)
    Ed = (zu[0] - 0.5 * (sv[0] + dv[0]), zu[1] - 0.5 * (sv[1] + dv[1]))
    Eu = (zd[2] - 0.5 * (sv[0] - dv[0]), zd[3] - 0.5 * (sv[1] - dv[1]))
    return R, T, Eu, Ed, (S1i, D1i)


def _sh4_coeffs_adding(F, e1, e2, zd, zu, dtau_in, w_in, g_in, be, b_int, Btop):
    """Mode coefficients from the moments at the interfaces, layers from the top.

    Upward pass: reflection Rb and upward emission Su of everything below each interface. Downward pass: the downward
    moments d, and the upward moments u = Su + Rb d.
    """
    # Operators of every layer
    R, T, Eu, Ed, inv = _sh4_layer_rt(F, e1, e2, zd, zu)
    one, zero = jnp.ones_like(be[0]), jnp.zeros_like(be[0])
    pi = np.pi

    def up(carry, x):
        """Add layer k on top of the layers below."""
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
        """Downward moments at the bottom of layer k, from those at its top."""
        R_k, T_k, Ed_k, Rb_k, Su_k = x
        RR = _sh4_mm2(R_k, Rb_k)
        Td, RS = _sh4_mv2(T_k, d), _sh4_mv2(R_k, Su_k)
        d_bot = _sh4_mv2(_sh4_inv2((1.0 - RR[0], -RR[1], -RR[2], 1.0 - RR[3])),
                     (Td[0] + RS[0] + Ed_k[0], Td[1] + RS[1] + Ed_k[1]))
        return d_bot, d

    # Moments at the top and bottom of every layer
    d_end, d_top = lax.scan(down, (pi * Btop, -0.25 * pi * Btop), (R, T, Ed, Rb, Su))
    d_bot = tuple(jnp.concatenate([x[1:], y[None]], axis=0) for x, y in zip(d_top, d_end))
    Rd = _sh4_mv2(Rb, d_bot)
    u_bot = (Su[0] + Rd[0], Su[1] + Rd[1])
    return _sh4_coeffs_from_moments(inv, zd, zu, d_top, u_bot)


def _sh4_coeffs_from_moments(inv, zd, zu, d_top, u_bot):
    """Mode coefficients from the downward moments at the top and the upward moments at the bottom of each layer.

    With a = (X1, X3) decaying from the top and b = (X2, X4): Am a + Ap E b = r_t and Ap E a + Am b = r_b, so
    S1 (a + b) = r_t + r_b and D1 (a - b) = r_t - r_b.
    """
    # Remove the thermal part, then solve for a + b and a - b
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
    """Four-stream spherical harmonics (Rooney et al. 2024; Exo-FMS lw_SH4).

    ``method``: "adding" for the 2x2 adding method, "thomas" for the block-tridiagonal system as in Exo-FMS.
    ``top_iso``: isothermal layer above the model top, as in ``toon89``. float32 inputs use ``_solve_sh4_f32``.
    """
    # Separate solver for float32
    if jnp.asarray(be_levels).dtype == jnp.float32:
        if top_iso or method != "adding":
            raise ValueError("solve_sh4 in float32 supports only method='adding' with top_iso=False")
        be32 = jnp.asarray(be_levels)
        bi32 = jnp.broadcast_to(jnp.asarray(be_internal, jnp.float32), be32[0].shape)
        return _solve_sh4_f32(be32, *(jnp.asarray(x, jnp.float32) for x in (dtau_layers, ssa, g_phase)),
                              bi32, return_layer_contrib)
    # Order from the top
    be = jnp.asarray(be_levels)[::-1]
    dtype = be.dtype
    nlay = be.shape[0] - 1
    dtau_in = jnp.asarray(dtau_layers, dtype=dtype)[::-1]
    w_in = jnp.clip(jnp.asarray(ssa, dtype=dtype)[::-1], 0.0, 1.0)
    g_in = jnp.asarray(g_phase, dtype=dtype)[::-1]
    b_int = jnp.broadcast_to(jnp.asarray(be_internal, dtype=dtype), be[0].shape)

    # Delta-M scaling, f = g^4
    ff = (g_in * g_in) ** 2
    ff = jnp.where((w_in > 0.0) & (ff > 1.0e-12) & (ff < 1.0 - 1.0e-12), ff, 0.0)
    rf = 1.0 / (1.0 - ff)
    w0 = jnp.minimum(w_in * (1.0 - ff) / (1.0 - w_in * ff), _W_MAX)
    dtau = dtau_in * (1.0 - w_in * ff)
    # Phase function moments, wm_l = (2l + 1) chi_l
    wm1 = 3.0 * (g_in - ff) * rf
    wm2 = 5.0 * (g_in ** 2 - ff) * rf
    wm3 = 7.0 * (g_in ** 3 - ff) * rf
    # a_l = (2l + 1) - w0 wm_l
    a0 = 1.0 - w0
    a1 = 3.0 - w0 * wm1
    a2 = 5.0 - w0 * wm2
    a3 = 7.0 - w0 * wm3

    # Planck function linear in tau, isothermal for thin layers
    iso = dtau <= _SH4_DTAU_ISO
    B1 = jnp.where(iso, 0.0, (be[1:] - be[:-1]) / jnp.where(iso, 1.0, dtau))
    B0 = jnp.where(iso, 0.5 * (be[1:] + be[:-1]), be[:-1])

    # Eigenvalues
    beta = a0 * a1 + 4.0 * a0 * a3 / 9.0 + a2 * a3 / 9.0
    gama = a0 * a1 * a2 * a3 / 9.0
    disc = jnp.sqrt(jnp.maximum(beta ** 2 - 4.0 * gama, 0.0))
    lam1 = jnp.sqrt(0.5 * (beta + disc))
    lam2 = jnp.sqrt(2.0 * gama / (beta + disc))
    # Decay of the modes across the layer, limited
    el1 = jnp.exp(-lam1 * dtau)
    el2 = jnp.exp(-lam2 * dtau)
    e1 = jnp.maximum(el1, np.exp(-35.0))  # as in Exo-FMS
    e2 = jnp.maximum(el2, np.exp(-35.0))

    # Moments of the homogeneous modes
    R1, R2 = -a0 / lam1, -a0 / lam2
    Q1 = 0.5 * (a0 * a1 / lam1 ** 2 - 1.0)
    Q2 = 0.5 * (a0 * a1 / lam2 ** 2 - 1.0)
    S1 = -1.5 / a3 * (a0 * a1 / lam1 - lam1)
    S2 = -1.5 / a3 * (a0 * a1 / lam2 - lam2)
    # Hemispheric moments of the modes, up (pl) and down (mn)
    p1pl = _TWO_PI * (0.5 + R1 + 0.625 * Q1)
    p2pl = _TWO_PI * (0.5 + R2 + 0.625 * Q2)
    q1pl = _TWO_PI * (-0.125 + 0.625 * Q1 + S1)
    q2pl = _TWO_PI * (-0.125 + 0.625 * Q2 + S2)
    p1mn = _TWO_PI * (0.5 - R1 + 0.625 * Q1)
    p2mn = _TWO_PI * (0.5 - R2 + 0.625 * Q2)
    q1mn = _TWO_PI * (-0.125 + 0.625 * Q1 - S1)
    q2mn = _TWO_PI * (-0.125 + 0.625 * Q2 - S2)

    # Rows: down 1st, down 2nd, up 1st, up 2nd. Columns: e^-lam1 t, e^+lam1 t, e^-lam2 t, e^+lam2 t
    F = [[p1mn, p1pl, p2mn, p2pl],
         [q1mn, q1pl, q2mn, q2pl],
         [p1pl, p1mn, p2pl, p2mn],
         [q1pl, q1mn, q2pl, q2mn]]

    # Moments of the particular solution at the top (zd) and bottom (zu) of the layer
    fa = _TWO_PI * (1.0 - w0) / a0
    zd = [fa * (0.5 * B0 - B1 / a1), -0.125 * fa * B0, fa * (0.5 * B0 + B1 / a1), -0.125 * fa * B0]
    Bb = B0 + B1 * dtau
    zu = [fa * (0.5 * Bb - B1 / a1), -0.125 * fa * Bb, fa * (0.5 * Bb + B1 / a1), -0.125 * fa * Bb]

    # Upper boundary, with or without an isothermal layer above
    if top_iso:
        tautop = dtau[0] * np.exp(-1.0)
        Btop = (1.0 - jnp.exp(-tautop / 0.5)) * be[0]
    else:
        tautop = jnp.zeros_like(dtau[0])
        Btop = jnp.zeros_like(be[0])

    # Mode coefficients X1 to X4
    zero = jnp.zeros_like(be[0])
    one = jnp.ones_like(be[0])
    pi = np.pi
    if method == "adding":
        X1, X2, X3, X4 = _sh4_coeffs_adding(F, e1, e2, zd, zu, dtau_in, w_in, g_in, be, b_int, Btop)
    elif method == "thomas":
        # Block-tridiagonal Thomas solve (Exo-FMS sh4_block)
        def shift(x):  # layer k + 1 at step k
            return jnp.concatenate([x[1:], jnp.zeros_like(x[:1])], axis=0)

        is_first = jnp.arange(nlay) == 0
        is_last = jnp.arange(nlay) == nlay - 1
        xs = dict(F=F, e1=e1, e2=e2, zd=zd, zu=zu,
                  F3n=[shift(F[2][c]) for c in range(4)], F4n=[shift(F[3][c]) for c in range(4)],
                  e1n=shift(e1), e2n=shift(e2), zd3n=shift(zd[2]), zd4n=shift(zd[3]),
                  first=is_first, last=is_last)

        def fwd(carry, x):
            """Eliminate layer k, the unknowns are the four mode coefficients."""
            Lr, Cm, Ur, wv, zu1p, zu2p = carry          # from layer k - 1
            Fk, e1k, e2k = x["F"], x["e1"], x["e2"]
            sc_t = [one, e1k, one, e2k]  # scaling at the top and bottom of the layer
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
            """Back substitution, from the bottom."""
            wv_k, Cm_k, Ur_k = x
            v = [sum(Ur_k[i][p] * y_next[p] for p in range(4)) for i in range(2)]
            y = [wv_k[i] - Cm_k[i][0] * v[0] - Cm_k[i][1] * v[1] for i in range(4)]
            return y, y

        _, Y = lax.scan(back, [zero] * 4, (wv, Cm, Ur), reverse=True)
        X1, X2, X3, X4 = Y
    else:
        raise ValueError(f"unknown SH4 method {method!r}")

    # Source-function technique, sums of the layer sources attenuated to the bottom or top
    w0X = [w0 * X for X in (X1, X2, X3, X4)]
    q1, q2 = wm2 * Q1, wm2 * Q2                      # ev = 1 + P2(u) q
    r1, r2 = wm1 * R1, wm1 * R2                      # od = u r + P3(u) s
    s1, s2 = wm3 * S1, wm3 * S2
    cT = w0 * (1.0 - w0) / a0 + (1.0 - w0)  # thermal term
    cc = w0 * wm1 * (1.0 - w0) / (a0 * a1) * B1  # correction for a linear Planck function
    # Optical depth below, and above, each layer
    tau_cum = jnp.cumsum(dtau, axis=0)
    tau_tot = tau_cum[-1]
    tau_above = tau_cum - dtau

    def e_alp(ex, ru, lam, el):
        """Integral of a mode that decays in the same direction as the ray, 1 / (ru + lam)."""
        return (1.0 - ex * el) / (ru + lam)

    def e_bet(ex, ru, lam, el):
        """Integral of a mode that decays in the opposite direction, regular at ru = lam."""
        bet = ru - lam
        xx = bet * dtau
        small = jnp.abs(xx) < 1.0e-6
        return jnp.where(small, dtau * ex * (1.0 + 0.5 * xx + xx * xx / 6.0),
                         (el - ex) / jnp.where(small, 1.0, bet))

    olr = jnp.zeros_like(be[0])
    contrib = jnp.zeros_like(dtau) if return_layer_contrib else None
    for m in range(4):
        # Angle and Legendre polynomials
        u = float(_SH4_U[m]); ru = 1.0 / u
        P2u = 0.5 * (3.0 * u * u - 1.0)
        P3u = 0.5 * (5.0 * u ** 3 - 3.0 * u)
        ex = jnp.exp(-dtau * ru)
        # Integrals of the modes along the ray
        ea1, eb1 = e_alp(ex, ru, lam1, el1), e_bet(ex, ru, lam1, el1)
        ea2, eb2 = e_alp(ex, ru, lam2, el2), e_bet(ex, ru, lam2, el2)
        # Even and odd parts of the phase function sum
        ev1, od1 = 1.0 + P2u * q1, u * r1 + P3u * s1
        ev2, od2 = 1.0 + P2u * q2, u * r2 + P3u * s2
        # Thermal source, up and down
        omx = 1.0 - ex
        T_up = u * (B0 * omx + B1 * (u - (dtau + u) * ex))
        T_dn = u * (B0 * omx + B1 * (dtau - u + u * ex))
        lin = cc * (u * u) * omx
        # Scattered source, up and down
        Aup = (w0X[0] * (ev1 + od1) * ea1 + w0X[1] * (ev1 - od1) * eb1
               + w0X[2] * (ev2 + od2) * ea2 + w0X[3] * (ev2 - od2) * eb2)
        Adn = (w0X[0] * (ev1 - od1) * eb1 + w0X[1] * (ev1 + od1) * ea1
               + w0X[2] * (ev2 - od2) * eb2 + w0X[3] * (ev2 + od2) * ea2)
        # Total source of each layer
        src_up = (_TWO_PI * ru) * (Aup + cT * T_up + lin)
        src_dn = (_TWO_PI * ru) * (Adn + cT * T_dn - lin)
        # Downward intensity at the bottom, and the lower boundary
        ex_tot = jnp.exp(-tau_tot * ru)
        if top_iso:
            I_top = _TWO_PI * (1.0 - jnp.exp(-tautop * ru)) * be[0]
        else:
            I_top = jnp.zeros_like(be[0])
        I_bot = (I_top * ex_tot + jnp.sum(src_dn * jnp.exp(-(tau_tot - tau_cum) * ru), axis=0)
                 + _TWO_PI * b_int)
        # Upward intensity at the top, add to the flux
        up_toa = src_up * jnp.exp(-tau_above * ru)
        olr = olr + float(_SH4_WQ[m]) * (I_bot * ex_tot + jnp.sum(up_toa, axis=0))
        if return_layer_contrib:
            contrib = contrib + float(_SH4_WQ[m]) * up_toa

    if not return_layer_contrib:
        return olr, jnp.zeros((nlay, be.shape[1]), dtype=dtype)
    return olr, contrib[::-1]


def _sh4_slope(be, dtau):
    """B0, B1 and dB for levels from the top."""
    # Thin layers are isothermal
    iso = dtau <= _DTAU_SLOPE_F32
    dB = jnp.where(iso, 0.0, be[1:] - be[:-1])
    return jnp.where(iso, 0.5 * (be[1:] + be[:-1]), be[:-1]), dB / jnp.where(iso, 1.0, dtau), dB


def _sh4_h_up(x):
    """1 - (1 + x) exp(-x)"""
    # Series for small x
    s = x < 0.3
    y = jnp.where(s, x, 0.0)
    ser = y * y * (1/2 + y * (-1/3 + y * (1/8 + y * (-1/30 + y * (1/144 - y / 840)))))
    z = jnp.where(s, 1.0, x)
    return jnp.where(s, ser, 1.0 - (1.0 + z) * jnp.exp(-z))


def _sh4_h_dn(x):
    """x - 1 + exp(-x)"""
    # Series for small x
    s = x < 0.3
    y = jnp.where(s, x, 0.0)
    ser = y * y * (1/2 + y * (-1/6 + y * (1/24 + y * (-1/120 + y * (1/720 - y / 5040)))))
    z = jnp.where(s, 1.0, x)
    return jnp.where(s, ser, z - 1.0 + jnp.exp(-z))


def _sh4_exp_diff(lam, ru, dtau):
    """(exp(-lam dtau) - exp(-ru dtau)) / (ru - lam), regular at lam = ru"""
    # Factor out the slower decay, series for close exponents
    x = jnp.abs(ru - lam) * dtau
    s = x < 1.0e-3
    xs = jnp.where(s, 1.0, x)
    phi = jnp.where(s, 1.0 - 0.5 * x + x * x / 6.0, -jnp.expm1(-xs) / xs)
    return dtau * jnp.exp(-jnp.minimum(lam, ru) * dtau) * phi


def _solve_sh4_f32(be_levels, dtau_layers, ssa, g_phase, be_internal, return_layer_contrib=False):
    """``solve_sh4`` (adding, cold top) without small differences, for float32.

    The layer operators use S1 = 1 - (T + R) and S2 = 1 - (T - R) from expm1, as in ``_layer_rt``.
    """
    pi = float(np.pi)
    mm, mv, inv = _sh4_mm2, _sh4_mv2, _sh4_inv2
    # Order from the top
    be = be_levels[::-1]
    w_in, g = jnp.clip(ssa[::-1], 0.0, 1.0), g_phase[::-1]
    # Delta-M scaling, f = g^4
    ff = (g * g) ** 2
    ff = jnp.where((w_in > 0.0) & (ff > 1.0e-12) & (ff < 1.0 - 1.0e-12), ff, 0.0)
    rf = 1.0 / (1.0 - ff)
    w0 = jnp.minimum(w_in * (1.0 - ff) / (1.0 - w_in * ff), _W_MAX)
    dtau = dtau_layers[::-1] * (1.0 - w_in * ff)
    # Phase function moments
    wm1, wm2, wm3 = 3.0 * (g - ff) * rf, 5.0 * (g**2 - ff) * rf, 7.0 * (g**3 - ff) * rf
    a0, a1, a2, a3 = 1.0 - w0, 3.0 - w0 * wm1, 5.0 - w0 * wm2, 7.0 - w0 * wm3
    # Planck function linear in tau
    B0, B1, dB = _sh4_slope(be, dtau)

    # Eigenvalues
    beta = a0 * a1 + 4.0 * a0 * a3 / 9.0 + a2 * a3 / 9.0
    gama = a0 * a1 * a2 * a3 / 9.0
    disc = jnp.sqrt(jnp.maximum(beta**2 - 4.0 * gama, 0.0))
    lam1, lam2 = jnp.sqrt(0.5 * (beta + disc)), jnp.sqrt(2.0 * gama / (beta + disc))
    # Moments of the modes
    R1, R2 = -a0 / lam1, -a0 / lam2
    Q1, Q2 = 0.5 * (a0 * a1 / lam1**2 - 1.0), 0.5 * (a0 * a1 / lam2**2 - 1.0)
    L1, L2 = -1.5 / a3 * (a0 * a1 / lam1 - lam1), -1.5 / a3 * (a0 * a1 / lam2 - lam2)
    # Even and odd parts of the mode moments: Ap = ev + od (up), Am = ev - od (down)
    ev = tuple(_TWO_PI * x for x in (0.5 + 0.625 * Q1, 0.5 + 0.625 * Q2, -0.125 + 0.625 * Q1, -0.125 + 0.625 * Q2))
    od = tuple(_TWO_PI * x for x in (R1, R2, L1, L2))
    Ap, Am = tuple(a + b for a, b in zip(ev, od)), tuple(a - b for a, b in zip(ev, od))
    # Layer operators
    F1, F2 = -jnp.expm1(-lam1 * dtau), -jnp.expm1(-lam2 * dtau)
    F, E = (F1, F2, F1, F2), (1.0 - F1, 1.0 - F2, 1.0 - F1, 1.0 - F2)
    Si = inv(tuple(a + b * e for a, b, e in zip(Am, Ap, E)))
    Di = inv(tuple(-2.0 * o + b * f for o, b, f in zip(od, Ap, F)))           # Am - Ap E
    S1 = mm(tuple(-2.0 * o * f for o, f in zip(od, F)), Si)                    # 1 - (R + T)
    S2 = mm(tuple(2.0 * e * f for e, f in zip(ev, F)), Di)
    # T + R = 1 - S1, T - R = 1 - S2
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
    # Thick layers: Eu = (1 - R) P_top - T P_bot + S2 v, Ed with top and bottom swapped
    Bt, Bb = B0, B0 + dB
    r1 = [cP[i] - R[2*i] * cP[0] - R[2*i+1] * cP[1] for i in range(2)]
    t1 = [T[2*i] * cP[0] + T[2*i+1] * cP[1] for i in range(2)]
    sl = [S2[2*i] * vt * B1 for i in range(2)]
    Eu = tuple(jnp.where(thick, Bt * r - Bb * t + v, 0.5 * (a + b)) for r, t, v, a, b in zip(r1, t1, sl, sm, df))
    Ed = tuple(jnp.where(thick, Bb * r - Bt * t - v, 0.5 * (a - b)) for r, t, v, a, b in zip(r1, t1, sl, sm, df))

    # Lower boundary and small matrix functions
    one, zero = jnp.ones_like(be[0]), jnp.zeros_like(be[0])
    ImI = lambda M: inv((1.0 - M[0], -M[1], -M[2], 1.0 - M[3]))
    add2 = lambda a, b: tuple(x + y for x, y in zip(a, b))

    def up(c, x):
        """Add layer k on top of the layers below."""
        Rb, Su = c
        Rk, Tk, Euk, Edk = x
        A = mm(Tk, ImI(mm(Rb, Rk)))
        return (add2(Rk, mm(A, mm(Rb, Tk))), add2(Euk, mv(A, add2(Su, mv(Rb, Edk))))), (Rb, Su)
    _, (Rb, Su) = lax.scan(up, ((one, zero, zero, one), (pi * be_internal, -0.25 * pi * be_internal)),
                           (R, T, Eu, Ed), reverse=True)

    def down(d, x):
        """Downward moments at the bottom of layer k, from those at its top."""
        Rk, Tk, Edk, Rbk, Suk = x
        db = mv(ImI(mm(Rk, Rbk)), add2(add2(mv(Tk, d), mv(Rk, Suk)), Edk))
        return db, (d, db)
    _, (dt, db) = lax.scan(down, (zero, zero), (R, T, Ed, Rb, Su))
    # Mode coefficients, from the sums and differences
    ub = add2(Su, mv(Rb, db))
    s = mv(Si, tuple(dt[i] + ub[i] - cP[i] * Bs for i in range(2)))
    q = mv(Di, tuple(dt[i] - ub[i] + cP[i] * dB + (2.0 * vt * B1 if i == 0 else 0.0) for i in range(2)))
    # Thick layers: a = Am^-1 (r_top - Ap E b), b = Am^-1 (r_bot - Ap E a)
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

    # Source-function technique
    cc = w0 * wm1 / a1 * B1
    above, below, tot = _tau_above(dtau), _tau_above(dtau[::-1])[::-1], jnp.sum(dtau, axis=0)
    olr = zero
    contrib = jnp.zeros_like(dtau)
    for u, wq in zip(_SH4_U.tolist(), _SH4_WQ.tolist()):
        # Angle, Legendre polynomials and layer transmission
        ru = 1.0 / u
        P2, P3 = 0.5 * (3 * u * u - 1), 0.5 * (5 * u**3 - 3 * u)
        x = dtau * ru
        om = -jnp.expm1(-x)
        # Integrals of the modes along the ray
        ea = [-jnp.expm1(-(ru + l) * dtau) / (ru + l) for l in (lam1, lam2)]
        eb = [_sh4_exp_diff(l, ru, dtau) for l in (lam1, lam2)]
        # Even and odd parts of the phase function sum
        e = [1.0 + P2 * wm2 * q_ for q_ in (Q1, Q2)]
        o = [u * wm1 * r + P3 * wm3 * l for r, l in ((R1, L1), (R2, L2))]
        lin = cc * u * u * om
        # Scattered source, up and down
        Au = w0 * (X1*(e[0]+o[0])*ea[0] + X2*(e[0]-o[0])*eb[0] + X3*(e[1]+o[1])*ea[1] + X4*(e[1]-o[1])*eb[1])
        Ad = w0 * (X1*(e[0]-o[0])*eb[0] + X2*(e[0]+o[0])*ea[0] + X3*(e[1]-o[1])*eb[1] + X4*(e[1]+o[1])*ea[1])
        # Total source of each layer
        su = _TWO_PI * ru * (Au + u * (B0 * om + B1 * u * _sh4_h_up(x)) + lin)
        sd = _TWO_PI * ru * (Ad + u * (B0 * om + B1 * u * _sh4_h_dn(x)) - lin)
        # Intensity at the bottom, then at the top, add to the flux
        Ib = jnp.sum(sd * jnp.exp(-below * ru), axis=0) + _TWO_PI * be_internal
        up_toa = su * jnp.exp(-above * ru)
        olr = olr + wq * (Ib * jnp.exp(-tot * ru) + jnp.sum(up_toa, axis=0))
        if return_layer_contrib:
            contrib = contrib + wq * up_toa
    return olr, contrib[::-1]


# Solver selection

solve_toon89_picaso = solve_toon89  # former name


# Solvers that can run in float32 (physics.rt_precision)
FLOAT32_EM_SCHEMES = ("eaa", "alpha_eaa", "dda", "4dda", "sh4")


def get_emission_solver(name: str):
    """Solver for ``physics.em_scheme``, see the module docstring for the names and the signature."""
    name = str(name).lower().strip()
    if name in ("eaa", "alpha_eaa"):
        return solve_alpha_eaa
    elif name in ("toon89", "toon89_picaso"):
        return solve_toon89
    elif name in ("dda", "4dda"):
        return solve_dda
    elif name in ("adding_doubling", "ad"):
        return make_adding_doubling_solver(n_quad=4)  # 8 streams
    elif name == "sh4":
        return solve_sh4
    raise NotImplementedError(f"Unknown emission scheme '{name}'")
