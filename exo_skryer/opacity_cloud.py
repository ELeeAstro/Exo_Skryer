"""Cloud opacity, single scattering albedo and asymmetry parameter."""

from typing import Dict, Tuple, Optional
import jax
import jax.numpy as jnp

from .aux_functions import opac_dtype, pchip_1d, pchip_node_slopes, interp_table_axis, cloud_interp_scheme
from .data_constants import bar
from .mie_schemes import rayleigh, madt
from .lxmie_mod import lxmie_jax

__all__ = [
    "compute_cloud_efficiencies",
    "compute_cloud_opacity",
    "zero_cloud_opacity",
    "grey_const_cloud",
    "grey_profile_cloud",
    "deck_and_powerlaw",
    "poseidon_deck_haze",
    "poseidon_haze",
    "poseidon_deck",
    "F18_cloud",
    "direct_nk",
    "nk_f18_blend",
    "f18_skew_cloud",
    "optics_grid_cloud",
]

_LXMIE_NMAX = 2000
_LXMIE_CF_MAX_TERMS = 2000
_LXMIE_CF_EPS = 1e-10
_DIV_EPS = 1e-30
_QC_EPS = 1e-30
_LN10 = 2.302585092994046  # exp(_LN10 * x) is faster than 10.0 ** x
_Q_EXT_MAX = 2.0
_LOGNORMAL_N_NODES = 41
_LOGNORMAL_Z_MAX = 5.0


def _safe_div(num: jnp.ndarray, den: jnp.ndarray) -> jnp.ndarray:
    """num / den, 0 where den = 0, with finite gradients."""
    ok = den != 0
    return jnp.where(ok, num / jnp.where(ok, den, 1.0), 0.0)


def _lognormal_cloud(
    wl: jnp.ndarray,
    q_c: jnp.ndarray,
    rho_d: jnp.ndarray,
    r_cm: jnp.ndarray,
    sig_g: jnp.ndarray,
    efficiencies,
    batch_size: int = _LOGNORMAL_N_NODES,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Cloud opacity of a lognormal size distribution.

    Trapezoid rule in z on [-5, 5], with r = exp(ln r_g + sqrt(2) ln(sig_g) z), so the nodes follow the
    distribution and sig_g = 1 gives a single size (as in gCMCRT optools).

    Parameters
    ----------
    wl : `~jax.numpy.ndarray`, shape (nwl,)
        Wavelength [um].
    q_c : `~jax.numpy.ndarray`, shape (nlay,)
        Condensate mass mixing ratio [g g-1].
    rho_d : `~jax.numpy.ndarray`
        Condensate bulk density [g cm-3].
    r_cm : `~jax.numpy.ndarray`
        Median radius [cm].
    sig_g : `~jax.numpy.ndarray`
        Geometric standard deviation.
    efficiencies : callable
        Function r [cm] -> (Q_ext, Q_sca, g) on the wavelength grid.
    batch_size : int
        Number of radii calculated at once, 1 for the full Mie theory to save memory.

    Returns
    -------
    k_ext, ssa, g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass extinction [cm2 g-1], single scattering albedo and asymmetry parameter.
    """
    # Radius nodes and weights in log radius
    ln_sigma = jnp.log(sig_g)
    z = jnp.linspace(-_LOGNORMAL_Z_MAX, _LOGNORMAL_Z_MAX, _LOGNORMAL_N_NODES)
    r_nodes = jnp.exp(jnp.log(r_cm) + jnp.sqrt(2.0) * ln_sigma * z)
    weights = jnp.exp(-(z**2)) * (z[1] - z[0]) / jnp.sqrt(jnp.pi)
    weights = weights.at[jnp.array([0, -1])].multiply(0.5)

    # All radii at once, in batches
    if batch_size > 1:
        Q_ext_n, Q_sca_n, g_n = jax.lax.map(efficiencies, r_nodes, batch_size=batch_size)  # (n_nodes, nwl)
        dA = weights * jnp.pi * r_nodes**2  # [cm2]
        sigma_ext = dA @ Q_ext_n
        sigma_sca = dA @ Q_sca_n
        sigma_sca_g = dA @ (Q_sca_n * g_n)
    else:
        def _accum(carry, r_w):
            """Add one radius."""
            sigma_ext, sigma_sca, sigma_sca_g = carry
            r_i, w_i = r_w
            Q_ext_i, Q_sca_i, g_i = efficiencies(r_i)
            dA = w_i * jnp.pi * r_i**2  # [cm2]
            return (sigma_ext + dA * Q_ext_i, sigma_sca + dA * Q_sca_i, sigma_sca_g + dA * Q_sca_i * g_i), None

        zeros = jnp.zeros_like(wl)
        (sigma_ext, sigma_sca, sigma_sca_g), _ = jax.lax.scan(_accum, (zeros, zeros, zeros), (r_nodes, weights))

    # Particles per gram of atmosphere
    n_per_gram = (3.0 * q_c) / (4.0 * jnp.pi * rho_d * r_cm**3) * jnp.exp(-4.5 * ln_sigma**2)  # (nlay,)
    k_ext = n_per_gram[:, None] * sigma_ext[None, :]
    q_mask = (q_c > 0)[:, None]
    ssa = jnp.where(q_mask, _safe_div(sigma_sca, sigma_ext)[None, :], 0.0)
    g = jnp.where(q_mask, _safe_div(sigma_sca_g, sigma_sca)[None, :], 0.0)
    return k_ext, ssa, g

def compute_cloud_efficiencies(
    wl: jnp.ndarray,
    r_cm: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    *,
    eff_scheme: str,
    n: Optional[jnp.ndarray] = None,
    k: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Q_ext, Q_sca and g, shape (nr, nwl), or (nwl,) for one radius.

    Parameters
    ----------
    wl : `~jax.numpy.ndarray`, shape (nwl,)
        Wavelength [um].
    r_cm : `~jax.numpy.ndarray`
        Particle radius [cm].
    params : dict
        Parameters of the scheme.
    eff_scheme : str
        "f18", "mie_madt" (Rayleigh and MADT) or "lxmie" (full Mie theory).
    n, k : `~jax.numpy.ndarray`, shape (nwl,)
        Refractive index, for "mie_madt" and "lxmie".
    """
    scheme = eff_scheme.lower().strip()

    # Fisher & Heng (2018)
    if scheme in ("f18", "fisher18", "fisher_heng"):
        return F18_cloud(wl, r_cm, params)

    # Mie schemes need n and k
    if n is None or k is None:
        raise ValueError(
            "compute_cloud_efficiencies: n and k must be provided for nk-based schemes "
            "(use cached n,k from the registry/opac_cache)."
        )
    wl_support_mask = jnp.ones_like(wl, dtype=bool)

    # Mie scheme
    if scheme in ("mie_madt", "madt", "rayleigh_madt"):
        return _efficiencies_mie_madt(wl, r_cm, n, k, wl_support_mask)

    if scheme in ("lxmie", "mie", "mie_full", "full_mie"):
        return _efficiencies_lxmie(
            wl,
            r_cm,
            n,
            k,
            wl_support_mask,
            nmax=_LXMIE_NMAX,
            cf_max_terms=_LXMIE_CF_MAX_TERMS,
            cf_eps=_LXMIE_CF_EPS,
        )

    raise ValueError(
        f"Unknown eff_scheme='{eff_scheme}'. "
        "Valid options: f18, mie_madt, lxmie."
    )


def _efficiencies_mie_madt(
    wl: jnp.ndarray,
    r_cm: jnp.ndarray,
    n: jnp.ndarray,
    k: jnp.ndarray,
    wl_support_mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Rayleigh and MADT efficiencies, blended between x = 1 and 3."""
    r_um = r_cm * 1e4

    # Size parameter
    if r_um.ndim == 0:
        x = 2.0 * jnp.pi * r_um / wl
    else:
        x = 2.0 * jnp.pi * r_um[:, None] / wl[None, :]

    # Both limits
    Q_ext_ray, Q_sca_ray, g_ray = rayleigh(n, k, x)
    Q_ext_madt, Q_sca_madt, g_madt = madt(n, k, x)

    # Smooth blend between Rayleigh (x = 1) and MADT (x = 3)
    t = jnp.clip((x - 1.0) / 2.0, 0.0, 1.0)
    w = 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3
    Q_ext = (1.0 - w) * Q_ext_ray + w * Q_ext_madt
    Q_sca = (1.0 - w) * Q_sca_ray + w * Q_sca_madt
    g = (1.0 - w) * g_ray + w * g_madt

    # Zero outside the wavelength range of the refractive index
    if r_um.ndim == 0:
        Q_ext = jnp.where(wl_support_mask, Q_ext, 0.0)
        Q_sca = jnp.where(wl_support_mask, Q_sca, 0.0)
        g = jnp.where(wl_support_mask, g, 0.0)
    else:
        Q_ext = jnp.where(wl_support_mask[None, :], Q_ext, 0.0)
        Q_sca = jnp.where(wl_support_mask[None, :], Q_sca, 0.0)
        g = jnp.where(wl_support_mask[None, :], g, 0.0)

    return Q_ext, Q_sca, g


def _efficiencies_lxmie(
    wl: jnp.ndarray,
    r_cm: jnp.ndarray,
    n: jnp.ndarray,
    k: jnp.ndarray,
    wl_support_mask: jnp.ndarray,
    *,
    nmax: int,
    cf_max_terms: int,
    cf_eps: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Full Mie theory efficiencies with LX-MIE."""
    r_um = r_cm * 1e4
    ri = (n - 1.0j * k).astype(jnp.complex128)  # LX-MIE uses m = n - ik

    def _one_radius(r_um_val: jnp.ndarray):
        """Efficiencies at all wavelengths for one radius."""
        x_wl = (2.0 * jnp.pi * r_um_val) / wl

        def _one_wl(x_val, ri_val, in_support):
            """Mie theory at one wavelength, skipped outside the range."""
            def do():
                q_ext, q_sca, _q_abs, g = lxmie_jax(
                    ri_val, x_val, nmax=nmax, cf_max_terms=cf_max_terms, cf_eps=cf_eps
                )
                return q_ext, q_sca, g

            def skip():
                z = jnp.zeros_like(x_val)
                return z, z, z

            return jax.lax.cond(in_support, do, skip)

        Q_ext, Q_sca, g = jax.vmap(_one_wl, in_axes=(0, 0, 0))(x_wl, ri, wl_support_mask)
        return Q_ext, Q_sca, g

    # One or several radii
    if r_um.ndim == 0:
        return _one_radius(r_um)

    Q_ext, Q_sca, g = jax.vmap(_one_radius, in_axes=(0,))(r_um)
    return Q_ext, Q_sca, g


def _compute_mie_madt_efficiencies(
    wl_val: jnp.ndarray,
    n_val: jnp.ndarray,
    k_val: jnp.ndarray,
    r_eff: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Rayleigh and MADT efficiencies at one wavelength [um] and radius [um]."""
    x = 2.0 * jnp.pi * r_eff / jnp.maximum(wl_val, 1e-12)

    Q_ext_ray, Q_sca_ray, g_ray = rayleigh(n_val, k_val, x)
    Q_ext_madt, Q_sca_madt, g_madt = madt(n_val, k_val, x)

    # Smooth blend between Rayleigh (x = 1) and MADT (x = 3)
    t = jnp.clip((x - 1.0) / 2.0, 0.0, 1.0)
    w = 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3

    Q_ext = (1.0 - w) * Q_ext_ray + w * Q_ext_madt
    Q_sca = (1.0 - w) * Q_sca_ray + w * Q_sca_madt
    g = (1.0 - w) * g_ray + w * g_madt

    return Q_ext, Q_sca, g


def _compute_mie_or_zero(
    wl_val: jnp.ndarray,
    n_val: jnp.ndarray,
    k_val: jnp.ndarray,
    r_eff: jnp.ndarray,
    is_in_support: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """As _compute_mie_madt_efficiencies, zero outside the wavelength range of the refractive index."""
    def compute():
        return _compute_mie_madt_efficiencies(wl_val, n_val, k_val, r_eff)

    def skip():
        return (jnp.zeros_like(wl_val), jnp.zeros_like(wl_val), jnp.zeros_like(wl_val))

    return jax.lax.cond(is_in_support, compute, skip)


def _compute_mie_madt_efficiencies_masked(
    wl: jnp.ndarray,
    n: jnp.ndarray,
    k: jnp.ndarray,
    r_eff: jnp.ndarray,
    wl_support_mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """_compute_mie_or_zero on the wavelength grid."""
    return jax.vmap(_compute_mie_or_zero, in_axes=(0, 0, 0, None, 0))(
        wl, n, k, r_eff, wl_support_mask
    )


def compute_cloud_efficiencies_cached_nk(
    wl: jnp.ndarray,
    r_cm: jnp.ndarray,
    n: jnp.ndarray,
    k: jnp.ndarray,
    *,
    eff_scheme: str = "mie_madt",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """compute_cloud_efficiencies with given n and k."""
    return compute_cloud_efficiencies(wl, r_cm, {}, eff_scheme=eff_scheme, n=n, k=k)


def compute_cloud_opacity(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    opacity_scheme: str = "none",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Cloud opacity of the chosen scheme.

    Parameters
    ----------
    state : dict
        wl [um], rho_lay [g cm-3], q_c_lay [g g-1], nlay and nwl.
    params : dict
        Parameters of the scheme.
    opacity_scheme : str
        Name of the scheme, as physics.opac_cloud.

    Returns
    -------
    k_cld, ssa, g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass extinction [cm2 g-1], single scattering albedo and asymmetry parameter.
    """
    scheme_lower = opacity_scheme.lower().strip()

    # Choose the scheme by name
    if scheme_lower in ("none", "zero", "off", "no_cloud"):
        return zero_cloud_opacity(state, params)
    elif scheme_lower == "grey_const":
        return grey_const_cloud(state, params)
    elif scheme_lower in ("grey_profile", "grey_slab"):
        return grey_profile_cloud(state, params)
    elif scheme_lower in ("grey_qc", "grey_decay"):
        return grey_qc_cloud(state, params)
    elif scheme_lower in ("powerlaw", "power_law", "deck_and_powerlaw"):
        return deck_and_powerlaw(state, params)
    elif scheme_lower in ("direct_nk", "nk"):
        return direct_nk(state, params)
    elif scheme_lower in ("madt_rayleigh", "madt-rayleigh", "mie_madt"):
        return _cached_nk_mie_cloud(state, params, eff_scheme="mie_madt")
    elif scheme_lower in ("lxmie", "mie_full", "full_mie"):
        return _cached_nk_mie_cloud(state, params, eff_scheme="lxmie")
    elif scheme_lower not in ("f18", "fisher18", "fisher_heng"):
        raise ValueError(
            f"Unknown cloud opacity scheme: '{opacity_scheme}'. "
            "Valid options: none, grey_const, grey_profile, grey_qc, powerlaw, direct_nk, f18, madt_rayleigh, lxmie"
        )

    # Fisher & Heng (2018) cloud
    wl = state["wl"]  # [um]
    rho_a = state["rho_lay"]  # [g cm-3]
    q_c = state["q_c_lay"]  # [g g-1]
    q_c = jnp.where(q_c > _QC_EPS, q_c, 0.0)
    rho_d = params["cld_rho"]  # [g cm-3]

    # 1 = single size, 2 = lognormal distribution
    cloud_dist_code = jnp.asarray(params.get("cloud_dist", 1), dtype=jnp.int32)

    eff_scheme = "f18"

    # Radius parameter is in um
    r_um = 10.0 ** params["log_10_cld_r"]
    r_cm = r_um * 1e-4

    def _poly_case(_):
        """Lognormal size distribution."""
        # Both branches of lax.cond are traced, so cld_sigma needs a default
        sig_g = params.get("cld_sigma", jnp.asarray(1.0))
        return _lognormal_cloud(
            wl, q_c, rho_d, r_cm, sig_g,
            lambda r: compute_cloud_efficiencies(wl, r, params, eff_scheme=eff_scheme),
        )

    def _mono_case(_):
        """Single particle size."""
        # Number density from the condensate mass
        N0 = (3.0 * rho_a * q_c) / (4.0 * jnp.pi * rho_d * r_cm**3)  # [cm-3]
        Q_ext_wl, Q_sca_wl, g_wl = compute_cloud_efficiencies(wl, r_cm, params, eff_scheme=eff_scheme)  # (nwl,)

        alpha_ext = N0[:, None] * Q_ext_wl[None, :] * (jnp.pi * r_cm**2)  # [cm-1]
        alpha_sca = N0[:, None] * Q_sca_wl[None, :] * (jnp.pi * r_cm**2)  # [cm-1]
        # Opacity per gram of atmosphere
        k_ext = alpha_ext / rho_a[:, None]
        k_sca = alpha_sca / rho_a[:, None]
        ssa = _safe_div(k_sca, k_ext)
        g = g_wl[None, :] + jnp.zeros_like(rho_a[:, None])
        # Zero without cloud
        q_mask = (q_c > 0)[:, None]
        k_ext = jnp.where(q_mask, k_ext, 0.0)
        ssa = jnp.where(q_mask, ssa, 0.0)
        g = jnp.where(q_mask, g, 0.0)
        return k_ext, ssa, g

    return jax.lax.cond(cloud_dist_code == 2, _poly_case, _mono_case, operand=None)


def _cached_nk_mie_cloud(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    *,
    eff_scheme: str,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Cloud opacity from the n, k table, for one size or a lognormal distribution."""
    wl = state["wl"]  # [um]
    rho_a = state["rho_lay"]  # [g cm-3]
    q_c = state["q_c_lay"]  # [g g-1]
    q_c = jnp.where(q_c > _QC_EPS, q_c, 0.0)
    rho_d = params["cld_rho"]  # [g cm-3]

    n = state["cloud_nk_n"]        # (nwl,)
    k = state["cloud_nk_k"]        # (nwl,)

    cloud_dist_code = jnp.asarray(params.get("cloud_dist", 1), dtype=jnp.int32)

    r_um = 10.0 ** params["log_10_cld_r"]
    r_cm = r_um * 1e-4

    has_cloud_any = jnp.any(q_c > 0)

    def _mono_case(_):
        N0 = (3.0 * rho_a * q_c) / (4.0 * jnp.pi * rho_d * r_cm**3)  # [cm-3]
        # Efficiencies and extinction
        Q_ext_wl, Q_sca_wl, g_wl = compute_cloud_efficiencies(wl, r_cm, params, eff_scheme=eff_scheme, n=n, k=k)
        alpha_ext = N0[:, None] * Q_ext_wl[None, :] * (jnp.pi * r_cm**2)
        alpha_sca = N0[:, None] * Q_sca_wl[None, :] * (jnp.pi * r_cm**2)
        # Opacity per gram of atmosphere
        k_ext = alpha_ext / rho_a[:, None]
        k_sca = alpha_sca / rho_a[:, None]
        ssa = _safe_div(k_sca, k_ext)
        g = g_wl[None, :] + jnp.zeros_like(rho_a[:, None])
        # Zero without cloud
        q_mask = (q_c > 0)[:, None]
        k_ext = jnp.where(q_mask, k_ext, 0.0)
        ssa = jnp.where(q_mask, ssa, 0.0)
        g = jnp.where(q_mask, g, 0.0)
        return k_ext, ssa, g

    def _poly_case(_):
        """Lognormal size distribution."""
        sig_g = params.get("cld_sigma", jnp.asarray(1.0))
        # Full Mie theory does one radius at a time to save memory
        full_mie = eff_scheme.lower().strip() in ("lxmie", "mie", "mie_full", "full_mie")
        return _lognormal_cloud(
            wl, q_c, rho_d, r_cm, sig_g,
            lambda r: compute_cloud_efficiencies(wl, r, params, eff_scheme=eff_scheme, n=n, k=k),
            batch_size=1 if full_mie else _LOGNORMAL_N_NODES,
        )

    def _do_cloud(_):
        return jax.lax.cond(cloud_dist_code == 2, _poly_case, _mono_case, operand=None)

    def _skip_cloud(_):
        zeros = jnp.zeros((q_c.shape[0], wl.shape[0]), dtype=wl.dtype)
        return zeros, zeros, zeros

    # Skip the Mie calculation if there is no cloud
    return jax.lax.cond(has_cloud_any, _do_cloud, _skip_cloud, operand=None)


def _bracket(axis: jnp.ndarray, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Left index and linear weight of x on an increasing axis, limited to its ends."""
    i = jnp.clip(jnp.searchsorted(axis, x, side="right", method="compare_all") - 1, 0, axis.shape[0] - 2)
    w = jnp.clip((x - axis[i]) / (axis[i + 1] - axis[i]), 0.0, 1.0)
    return i, w


def _cloud_log10_r_g(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    sig: jnp.ndarray,
) -> jnp.ndarray:
    """log10 median radius r_g [um], scalar, or (nlay,) with cld_r_gamma.

    From log_10_cld_r (median) or log_10_cld_r_eff (effective), r_g = r_eff exp(-2.5 ln^2 sigma_g).
    With cld_r_gamma, r = r_base (q_c / q_c,base)^gamma, with q_c,base = 10^log_10_q_c.
    gamma = 0 is a constant radius, gamma = 1/3 a constant number of particles per gas mass.
    """
    if "cld_r_alpha" in params:
        raise KeyError("cld_r_alpha (radius vs pressure) was removed; use cld_r_gamma (radius vs q_c) instead.")

    # Effective or median radius
    if "log_10_cld_r_eff" in params:
        log_r = jnp.asarray(params["log_10_cld_r_eff"])
        is_r_eff = True
    else:
        log_r = jnp.asarray(params["log_10_cld_r"])
        is_r_eff = False

    # Radius changes with the condensate
    if "cld_r_gamma" in params:
        if "log_10_q_c" not in params:
            raise KeyError("cld_r_gamma (radius vs q_c) needs log_10_q_c, the condensate mixing ratio at the base.")
        lq = jnp.log10(jnp.maximum(state["q_c_lay"], 1e-300)) - params["log_10_q_c"]
        log_r = log_r + params["cld_r_gamma"] * lq

    # Effective to median radius
    if is_r_eff:
        log_r = log_r - 2.5 * jnp.log(sig) ** 2 / jnp.log(10.0)
    return log_r


def optics_grid_cloud(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Cloud opacity from a table of size-averaged optical properties.

    The table is in median radius r_g, sigma_g and wavelength, and is interpolated in this order.
    k_ext = q_c (C_ext / <V>) / rho_d. Values outside the table are limited to its edges.
    opac.cloud_interp is "pchip" (default) or "linear".

    Parameters
    ----------
    state : dict
        q_c_lay [g g-1] and the cloud_optics_* arrays.
    params : dict
        log_10_cld_r_eff or log_10_cld_r [um], cld_rho [g cm-3], cld_sigma (with cloud_dist: log_normal)
        and cld_r_gamma (optional, needs log_10_q_c).

    Returns
    -------
    k_ext, ssa, g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass extinction [cm2 g-1], single scattering albedo and asymmetry parameter.
    """
    q_c = state["q_c_lay"]
    q_c = jnp.where(q_c > _QC_EPS, q_c, 0.0)
    table = state["cloud_optics_table"]  # (3, nr, ns, nwl_tab)

    # Median radius and width, inside the grid
    lognormal = jnp.asarray(params.get("cloud_dist", 1)) == 2
    sig = jnp.where(lognormal, jnp.asarray(params.get("cld_sigma", 1.0), dtype=table.dtype), 1.0)
    log_r = _cloud_log10_r_g(state, params, sig).astype(table.dtype)
    lr_grid = state["cloud_optics_log10_r_g"]
    log_r = jnp.clip(log_r, lr_grid[0], lr_grid[-1])

    # Interpolate in radius and width
    scheme = cloud_interp_scheme(state)
    idx = state["cloud_optics_wl_idx"]
    low = opac_dtype(state) == jnp.float32
    if scheme == "linear":
        ir, wr = _bracket(state["cloud_optics_log10_r_g"], log_r)
        js, ws = _bracket(state["cloud_optics_sigma_g"], sig)
        wr = wr[..., None]
        # (3, nwl_tab), or (3, nlay, nwl_tab) with a radius profile
        tab = ((1.0 - wr) * ((1.0 - ws) * table[:, ir, js] + ws * table[:, ir, js + 1])
               + wr * ((1.0 - ws) * table[:, ir + 1, js] + ws * table[:, ir + 1, js + 1]))
        # Do the table lookup once, not for every model wavelength
        tab = jax.lax.optimization_barrier(tab)
        w = state["cloud_optics_wl_w"]
        if low:
            tab, w = tab.astype(jnp.float32), w.astype(jnp.float32)
        vals = (1.0 - w) * tab[..., idx] + w * tab[..., idx + 1]  # (3, nwl) or (3, nlay, nwl)
    else:
        # PCHIP in log10 r_g, then in sigma_g
        t_rs = jnp.moveaxis(table, 0, 2)
        lr_ax, s_ax = state["cloud_optics_log10_r_g"], state["cloud_optics_sigma_g"]
        tab = interp_table_axis(
            sig, s_ax, lambda j: interp_table_axis(log_r, lr_ax, lambda i: t_rs[i, j], "pchip"), "pchip")
        tab = jnp.moveaxis(tab, -2, 0)  # (3, [nlay,] nwl_tab)
        # PCHIP in log wavelength, with the weights calculated at load time
        slope = pchip_node_slopes(state["cloud_optics_log10_wl"].astype(tab.dtype), tab)
        tab, slope = jax.lax.optimization_barrier((tab, slope))
        W = state["cloud_optics_wl_herm"]
        if low:
            tab, slope, W = tab.astype(jnp.float32), slope.astype(jnp.float32), W.astype(jnp.float32)
        vals = W[0] * tab[..., idx] + W[1] * tab[..., idx + 1] + W[2] * slope[..., idx] + W[3] * slope[..., idx + 1]

    # Extinction per gram of condensate, ssa and asymmetry
    ext_per_mass = jnp.exp(_LN10 * vals[0]) / jnp.asarray(params["cld_rho"], vals.dtype)  # [cm2 g-1 condensate]
    ssa_wl = jnp.clip(jnp.exp(_LN10 * (vals[1] - vals[0])), 0.0, 1.0)
    g_wl = vals[2]

    # Opacity per gram of atmosphere
    has_cloud = (q_c > 0.0)[:, None]
    k_ext = q_c[:, None].astype(vals.dtype) * ext_per_mass
    ssa = jnp.where(has_cloud, ssa_wl, 0.0)
    g = jnp.where(has_cloud, g_wl, 0.0)
    return k_ext, ssa, g


def zero_cloud_opacity(
    state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Zero cloud opacity, ssa and g (nlay, nwl), when clouds are off."""
    del params
    shape = (state["nlay"], state["nwl"])
    k_cld = jnp.zeros(shape)
    ssa = jnp.zeros(shape)
    g = jnp.zeros(shape)
    return k_cld, ssa, g


def grey_const_cloud(
    state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Grey opacity in every layer, pure absorption.

    Parameters
    ----------
    state : dict
        nlay and nwl.
    params : dict
        log_10_k_cld_grey [cm2 g-1].
    """
    # Same opacity everywhere
    shape = (state["nlay"], state["nwl"])
    opacity_value = 10.0**params["log_10_k_cld_grey"]
    k_cld = jnp.full(shape, opacity_value)
    ssa = jnp.zeros(shape)
    g = jnp.zeros(shape)
    return k_cld, ssa, g


def grey_profile_cloud(
    state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Grey opacity inside the vertical cloud profile.

    Parameters
    ----------
    state : dict
        cloud_cover_lay, fraction of each layer inside the cloud (or q_c_lay > 0 if not given).
    params : dict
        log_10_k_cld_grey [cm2 g-1 atmosphere], cld_ssa and cld_g (optional, default 0).
    """
    # Opacity inside the cloud, partly in the edge layers
    shape = (state["nlay"], state["nwl"])
    opacity_value = 10.0**params["log_10_k_cld_grey"]
    cover = state.get("cloud_cover_lay")
    if cover is None:
        cover = (state["q_c_lay"] > 0.0).astype(jnp.float64)

    k_cld = cover[:, None] * opacity_value + jnp.zeros(shape)
    # Scattering properties inside the cloud
    inside = (cover > 0.0)[:, None]
    ssa = jnp.where(inside, params.get("cld_ssa", 0.0), 0.0) + jnp.zeros(shape)
    g = jnp.where(inside, params.get("cld_g", 0.0), 0.0) + jnp.zeros(shape)
    return k_cld, ssa, g


def grey_qc_cloud(
    state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Grey opacity that follows the condensate profile, k_cld = 10^log_10_k_cld_grey q_c.

    The opacity and q_c are degenerate, so fix one of them.

    Parameters
    ----------
    state : dict
        q_c_lay [g g-1].
    params : dict
        log_10_k_cld_grey [cm2 g-1 condensate], cld_ssa and cld_g (optional, default 0).
    """
    # Opacity follows the condensate
    shape = (state["nlay"], state["nwl"])
    q_c_lay = state["q_c_lay"]
    k_cld = (10.0 ** params["log_10_k_cld_grey"]) * q_c_lay[:, None] + jnp.zeros(shape)
    # Scattering properties inside the cloud
    inside = (q_c_lay > 0.0)[:, None]
    ssa = jnp.where(inside, params.get("cld_ssa", 0.0), 0.0) + jnp.zeros(shape)
    g = jnp.where(inside, params.get("cld_g", 0.0), 0.0) + jnp.zeros(shape)
    return k_cld, ssa, g


def deck_and_powerlaw(
    state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Grey opacity plus a power law in wavelength in every layer, pure absorption.

    k = 10^log_10_k_cld_grey + 10^log_10_k_cld_Ray (wl / wl_ref_cld)^-alpha_cld [cm2 g-1]
    """
    wl = state["wl"]
    nlay = state["nlay"]

    k_grey = 10.0**params["log_10_k_cld_grey"]

    k_powerlaw = 10.0**params["log_10_k_cld_Ray"]

    # alpha = 4 is a Rayleigh slope
    alpha = params["alpha_cld"]

    wl_ref = params["wl_ref_cld"]

    # Grey plus power law
    k_wl = k_grey + k_powerlaw * (wl / wl_ref)**(-alpha)

    k_cld = jnp.zeros((nlay, 1)) + k_wl[None, :]

    ssa = jnp.zeros_like(k_cld)
    g = jnp.zeros_like(k_cld)

    return k_cld, ssa, g


# POSEIDON deck and haze (MacDonald & Madhusudhan 2017)
POSEIDON_SIGMA_0 = 5.31e-27  # H2 Rayleigh cross section at 0.35 um [cm2]
POSEIDON_WL_0 = 0.35  # haze reference wavelength [um]
DECK_TAU_LAYER = 1.0e10  # optical depth of each deck layer


def _poseidon_haze_deck(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray],
                        haze: bool, deck: bool) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """POSEIDON haze and deck [cm2 g-1], pure extinction.

    Haze, every layer: k rho = n a sigma_0 (wl / 0.35 um)^gamma, a = 10^log_10_a_haze, gamma = gamma_haze.
    Deck: opaque in every layer with p_lay > 10^log_10_p_deck bar.
    """
    wl = state["wl"]
    rho = state["rho_lay"]
    k = jnp.zeros((state["nlay"], wl.shape[0]), dtype=rho.dtype)
    # Haze, power law relative to H2 Rayleigh scattering
    if haze:
        a = 10.0 ** params["log_10_a_haze"]
        slope = (wl / POSEIDON_WL_0) ** params["gamma_haze"]
        k = k + (state["nd_lay"] * a * POSEIDON_SIGMA_0 / rho)[:, None] * slope[None, :]
    # Opaque deck below its top pressure
    if deck:
        in_deck = state["p_lay"] > 10.0 ** params["log_10_p_deck"] * bar
        k_deck = jnp.where(in_deck, DECK_TAU_LAYER / (rho * state["dz"]), 0.0)
        k = k + k_deck[:, None]
    zeros = jnp.zeros_like(k)
    return k, zeros, zeros


PRT_WL_0 = 0.35  # petitRADTRANS power-law reference wavelength [um]


def prt_deck_powerlaw(
    state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """petitRADTRANS power law and opaque deck [cm2 g-1], pure extinction.

    Power law, every layer: k = 10^log_10_kappa_0 (wl / 0.35 um)^gamma_scat.
    Deck: opaque in every layer with p_lay > 10^log_10_p_cloud bar.
    """
    wl = state["wl"]
    rho = state["rho_lay"]
    slope = (wl / PRT_WL_0) ** params["gamma_scat"]
    k = (10.0 ** params["log_10_kappa_0"]) * slope[None, :] + jnp.zeros((state["nlay"], wl.shape[0]), dtype=rho.dtype)
    in_deck = state["p_lay"] > 10.0 ** params["log_10_p_cloud"] * bar
    k = k + jnp.where(in_deck, DECK_TAU_LAYER / (rho * state["dz"]), 0.0)[:, None]
    zeros = jnp.zeros_like(k)
    return k, zeros, zeros


def poseidon_deck_haze(state, params):
    """POSEIDON haze and deck: log_10_a_haze, gamma_haze, log_10_p_deck [bar]."""
    return _poseidon_haze_deck(state, params, haze=True, deck=True)


def poseidon_haze(state, params):
    """POSEIDON haze: log_10_a_haze, gamma_haze."""
    return _poseidon_haze_deck(state, params, haze=True, deck=False)


def poseidon_deck(state, params):
    """POSEIDON deck: log_10_p_deck [bar]."""
    return _poseidon_haze_deck(state, params, haze=False, deck=True)


def F18_cloud(
    wl: jnp.ndarray,
    r_cm: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fisher & Heng (2018) extinction efficiency, Q1 / (Q0 x^-a + x^0.2), no scattering.

    Parameters
    ----------
    wl : `~jax.numpy.ndarray`, shape (nwl,)
        Wavelength [um].
    r_cm : `~jax.numpy.ndarray`
        Particle radius [cm].
    params : dict
        cld_Q0, cld_Q1 and cld_a.

    Returns
    -------
    Q_ext, Q_sca, g : `~jax.numpy.ndarray`, shape (nr, nwl), or (nwl,) for one radius
        Efficiencies and asymmetry parameter.
    """
    # Fit parameters
    Q0 = params["cld_Q0"]
    Q1 = params["cld_Q1"]
    a = params["cld_a"]

    r_um = r_cm * 1e4

    # Size parameter
    if r_um.ndim == 0:
        x = (2.0 * jnp.pi * r_um) / jnp.maximum(wl, 1e-30)
    else:
        x = (2.0 * jnp.pi * r_um[:, None]) / jnp.maximum(wl[None, :], 1e-30)

    # Extinction efficiency, no scattering
    x = jnp.maximum(x, 1e-30)
    Q_ext = Q1 / (Q0 * x ** (-a) + x**0.2)

    Q_sca = jnp.zeros_like(Q_ext)
    g = jnp.zeros_like(Q_ext)
    return Q_ext, Q_sca, g

def direct_nk(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Cloud opacity from retrieved refractive index nodes, with Rayleigh and MADT efficiencies.

    n and log10 k are interpolated (PCHIP) between 13 wavelength nodes, no opacity outside them.

    Parameters
    ----------
    state : dict
        wl [um] and q_c_lay [g g-1].
    params : dict
        wl_node_0..12 [um], n_0..12, log_10_k_0..12, log_10_cld_r [um] and cld_rho [g cm-3].
    """
    wl = state["wl"]  # [um]
    q_c_lay = state["q_c_lay"]
    q_c_lay = jnp.where(q_c_lay > _QC_EPS, q_c_lay, 0.0)
    has_cloud_any = jnp.any(q_c_lay > 0)

    r_eff = 10.0 ** params["log_10_cld_r"]  # [um]
    cld_rho = params["cld_rho"]  # [g cm-3]

    # Keep n positive
    n_floor = 1e-6

    wl_nodes = jnp.stack([params[f"wl_node_{i}"] for i in range(13)])
    # No opacity outside the wavelength range of the nodes
    wl_support_min = jnp.min(wl_nodes)
    wl_support_max = jnp.max(wl_nodes)
    wl_support_mask = jnp.logical_and(wl >= wl_support_min, wl <= wl_support_max)

    # Interpolate n and log10 k between the nodes
    n_nodes = jnp.stack([params[f"n_{i}"] for i in range(13)])
    log10_k_nodes = jnp.stack([params[f"log_10_k_{i}"] for i in range(13)])

    n_interp = pchip_1d(wl, wl_nodes, n_nodes)
    log10_k_interp = pchip_1d(wl, wl_nodes, log10_k_nodes)
    n = jnp.maximum(n_interp, n_floor)
    k = jnp.maximum(10.0 ** log10_k_interp, 1e-12)
    n = jnp.where(wl_support_mask, n, n_floor)
    k = jnp.where(wl_support_mask, k, 1e-12)

    def _do_cloud(_):
        """Opacity from Mie theory."""
        Q_ext_vals, Q_sca_vals, g_vals = jax.vmap(_compute_mie_or_zero, in_axes=(0, 0, 0, None, 0))(
            wl, n, k, r_eff, wl_support_mask
        )

        # Opacity per gram of atmosphere
        k_cld = (
            (3.0 * q_c_lay[:, None] * Q_ext_vals[None, :])
            / (4.0 * cld_rho * (r_eff * 1e-4))
        )

        # ssa and asymmetry, zero without cloud
        ssa_wl = jnp.clip(Q_sca_vals / jnp.maximum(Q_ext_vals, 1e-30), 0.0, 1.0)
        ssa = ssa_wl[None, :] + jnp.zeros_like(q_c_lay[:, None])
        g = g_vals[None, :] + jnp.zeros_like(q_c_lay[:, None])
        q_mask = (q_c_lay > 0)[:, None]
        k_cld = jnp.where(q_mask, k_cld, 0.0)
        ssa = jnp.where(q_mask, ssa, 0.0)
        g = jnp.where(q_mask, g, 0.0)
        return k_cld, ssa, g

    def _skip_cloud(_):
        zeros = jnp.zeros((q_c_lay.shape[0], wl.shape[0]), dtype=wl.dtype)
        return zeros, zeros, zeros

    # Skip the Mie calculation if there is no cloud
    return jax.lax.cond(has_cloud_any, _do_cloud, _skip_cloud, operand=None)


def nk_f18_blend(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sum of the direct_nk and Fisher & Heng (2018) opacity, with the same vertical profile.

    ssa and g are weighted by the opacity and scattering opacity of each part.

    Parameters
    ----------
    state : dict
        wl [um] and q_c_lay [g g-1].
    params : dict
        Parameters of direct_nk, and log_10_cld_r_f18 [um], cld_rho_f18 [g cm-3], cld_Q0, cld_Q1, cld_a.
    """
    # direct_nk part
    k_nk, ssa_nk, g_nk = direct_nk(state, params)

    # Fisher & Heng (2018) part
    wl = state["wl"]
    q_c_lay = state["q_c_lay"]
    q_c_lay = jnp.where(q_c_lay > _QC_EPS, q_c_lay, 0.0)

    # Particle radius and density
    r_um_f18 = 10.0 ** params["log_10_cld_r_f18"]
    r_cm_f18 = r_um_f18 * 1e-4
    cld_rho_f18 = params["cld_rho_f18"]

    # Fisher & Heng (2018) opacity
    Q_ext_f18, Q_sca_f18, g_eff_f18 = F18_cloud(wl, r_cm_f18, params)

    # k = 3 q_c Q_ext / (4 rho r) [cm2 g-1]
    k_f18_wl = (3.0 * Q_ext_f18) / (4.0 * cld_rho_f18 * r_cm_f18)
    k_f18 = q_c_lay[:, None] * k_f18_wl[None, :]

    # ssa and asymmetry, zero without cloud
    ssa_f18_wl = jnp.clip(
        Q_sca_f18 / jnp.maximum(Q_ext_f18, _DIV_EPS), 0.0, 1.0
    )
    ssa_f18 = ssa_f18_wl[None, :] + jnp.zeros_like(k_f18)
    g_f18 = g_eff_f18[None, :] + jnp.zeros_like(k_f18)

    q_mask = (q_c_lay > 0)[:, None]
    k_f18 = jnp.where(q_mask, k_f18, 0.0)
    ssa_f18 = jnp.where(q_mask, ssa_f18, 0.0)
    g_f18 = jnp.where(q_mask, g_f18, 0.0)

    # Sum of both opacities
    k_total = k_nk + k_f18

    # Weighted ssa and g
    sca_nk = ssa_nk * k_nk
    sca_f18 = ssa_f18 * k_f18
    sca_total = sca_nk + sca_f18
    ssa_total = _safe_div(sca_total, k_total)
    g_total = _safe_div(
        g_nk * sca_nk + g_f18 * sca_f18,
        jnp.maximum(sca_total, _DIV_EPS),
    )

    return k_total, ssa_total, g_total


def f18_skew_cloud(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fisher & Heng (2018) continuum plus a skew-normal feature, pure absorption.

    Q_ext = Q1 / (Q0 x^-a + x^0.2) + exp(-x / x0) 2 A exp(-z^2 / 2) Phi(xi z), limited to 0 to 2
    x = 2 pi r / wl, z = (wl - lam0) / omega, Phi is the normal CDF.

    Parameters
    ----------
    state : dict
        wl [um] and q_c_lay [g g-1].
    params : dict
        log_10_cld_r [um], cld_rho [g cm-3], cld_Q0, cld_Q1, cld_a, cld_amp (A), cld_lam0 [um],
        cld_omega [um], cld_xi and cld_x0.
    """
    wl = state["wl"]  # [um]
    # Condensate
    q_c_lay = state["q_c_lay"]
    q_c_lay = jnp.where(q_c_lay > _QC_EPS, q_c_lay, 0.0)

    # Cloud parameters
    r_um  = 10.0 ** params["log_10_cld_r"]
    r_cm  = r_um * 1e-4
    rho   = params["cld_rho"]
    Q0    = params["cld_Q0"]
    Q1    = params["cld_Q1"]
    a     = params["cld_a"]
    amp   = params["cld_amp"]
    lam0  = params["cld_lam0"]
    omega = params["cld_omega"]
    xi    = params["cld_xi"]
    x0    = params["cld_x0"]

    # Size parameter
    x = (2.0 * jnp.pi * r_um) / jnp.maximum(wl, _DIV_EPS)

    # Continuum
    Q_cont = Q1 / (Q0 * x ** (-a) + x ** 0.2)

    # Skew-normal feature
    z = (wl - lam0) / jnp.maximum(omega, _DIV_EPS)
    Phi_xi_z = 0.5 * (1.0 + jax.scipy.special.erf(xi * z / jnp.sqrt(2.0)))
    Q_feat = 2.0 * amp * jnp.exp(-0.5 * z ** 2) * Phi_xi_z

    # Reduce the feature for large particles
    W = jnp.exp(-x / jnp.maximum(x0, _DIV_EPS))

    Q_ext = jnp.clip(Q_cont + W * Q_feat, 0.0, _Q_EXT_MAX)

    k_wl  = (3.0 * Q_ext) / (4.0 * rho * r_cm)
    k_cld = q_c_lay[:, None] * k_wl[None, :]
    zeros = jnp.zeros_like(k_cld)
    return k_cld, zeros, zeros
